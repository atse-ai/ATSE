"""Run settings fitted to this machine: which GPU, how much of the model sits in VRAM vs system RAM, context length,
KV-cache format, users for `serve`, CPU threads for experts in RAM; plus which catalog models suit the machine.

Everything here is arithmetic on the hardware report (hw.report()) and the model file's config: nothing is loaded on
the GPU. The engine still checks memory itself when it loads.
"""
from __future__ import annotations

import os

from . import catalog as K

RESERVE_MIB = 768           # CUDA context and engine scratch (prompt chunks, attention); measured 35B-A3B at 8K
RAM_RESERVE_MIB = 3072      # the OS and other programs keep this much RAM when experts move there
LADDER = (131072, 65536, 32768, 16384, 8192, 4096, 2048)
CHAT_CONTEXT_CAP = 32768    # default ceiling for chat (larger with an explicit context)
SERVE_CONTEXT = 8192        # per-user context `serve` plans for
MAX_USERS = 8
PORTABLE_CONTEXT_CAP = 8192  # the any-GPU engine reads prompts more slowly: default ceiling for chat there


def model_facts(path: str) -> dict:
    """Size and shape of an .atse model: what memory planning needs."""
    import atse
    from atse.chat import _flat_config
    m = atse.load(path)
    c = _flat_config(m.config()) or {}
    layers = int(c.get("num_hidden_layers") or 0)
    types = c.get("layer_types")
    full = sum(1 for t in types if t == "full_attention") if isinstance(types, list) else layers
    heads = int(c.get("num_attention_heads") or 1)
    emb = next((k for k in m.keys() if k.endswith("embed_tokens.weight")), None)
    emb_mib = (int(m.tensor_info(emb).get("raw_size") or 0) >> 20) if emb else 0
    # R (12-18): a sharded model (index .json or a folder) counts every shard; bf16 experts = the lossless files
    from atse import _atse
    size = sum(os.path.getsize(f_) for f_ in _atse.resolve_shards(os.fspath(path)))
    exp = next((k for k in m.keys() if ".experts." in k and k.endswith("_proj.weight")), None)
    bf16_experts = bool(exp) and m.tensor_info(exp).get("encoding") == "dense"
    return {
        "embed_mib": emb_mib,
        "path": path,
        "size_mib": size >> 20,
        "bf16_experts": bf16_experts,
        "layers": layers,
        "kv_layers": full,
        "kv_heads": int(c.get("num_key_value_heads") or heads),
        "head_dim": int(c.get("head_dim") or (int(c.get("hidden_size") or 0) // heads)),
        "native_context": int(c.get("max_position_embeddings") or 0) or None,
        "moe": int(c.get("num_experts") or c.get("n_routed_experts") or 0) > 0,
        "experts": int(c.get("num_experts") or c.get("n_routed_experts") or 0),
        "mtp": any(k.startswith("mtp.") for k in m.keys()),
    }


def kv_mib(f: dict, context: int, users: int = 1, portable: bool = False) -> int:
    """KV cache of `users` sequences of `context` tokens: 8-bit from 4K tokens (the engine default), else f16 (the
    any-GPU engine: always f16)."""
    per = 2 * f["kv_layers"] * f["kv_heads"] * f["head_dim"]          # K and V values per token
    b = per * (1.07 if context >= 4096 and not portable else 2.0) * context * users
    return int(b) >> 20


# MTP drafts (2026-12-17): on by default for a model with an MTP head when one user decodes and most of the weights
# sit on the GPU. Measured 12-16 on the 35B MoE: 16 GB card (~63% of the weights in VRAM) 1.35-1.4x decode, exact;
# 6 GB card (~13%) no decode gain (35-46 vs 37.5 tok/s) and the head's memory costs GPU experts (prompt 110 vs 139).
MTP_DRAFTS = 3
MTP_MIN_GPU_SHARE = 0.4


def mtp_choice(f: dict, p: dict) -> int:
    """Drafts per verify step for plan `p` of model facts `f`: MTP_DRAFTS or 0 (off)."""
    if not f.get("mtp") or p.get("users", 1) != 1 or p.get("placement") not in ("gpu", "split"):
        return 0
    if p["placement"] == "split":
        share = p["gpu_mib"] / max(1, p["gpu_mib"] + p["ram_mib"])
        if share < MTP_MIN_GPU_SHARE:
            return 0
    return MTP_DRAFTS


def _place(f: dict, vram_free: int | None, ram_free: int | None, context: int, users: int) -> dict:
    """Where the weights go for this context: all in VRAM, split VRAM / RAM (MoE), or no fit. The input embedding
    (a table lookup, one row per token) moves to system RAM whenever VRAM is short: same output, speed within 1%."""
    kv = kv_mib(f, context, users)
    room = (vram_free or 0) - RESERVE_MIB - kv
    emb = f.get("embed_mib", 0)
    for host_embed in (False, True):
        size = f["size_mib"] - (emb if host_embed else 0)
        if vram_free is not None and size <= room:
            return {"placement": "gpu", "gpu_mib": size, "ram_mib": emb if host_embed else 0, "kv_mib": kv,
                    "host_embed": host_embed}
    size = f["size_mib"] - emb
    if f["moe"] and vram_free is not None and room > 1024:
        in_ram = size - room
        if ram_free is not None and in_ram + emb <= ram_free - RAM_RESERVE_MIB:
            return {"placement": "split", "gpu_mib": room, "ram_mib": in_ram + emb, "kv_mib": kv, "host_embed": emb > 0}
    return {"placement": "none", "gpu_mib": 0, "ram_mib": 0, "kv_mib": kv, "host_embed": False}


def engine_of(p: dict) -> str:
    """The model server's --engine for a plan."""
    return "portable" if p.get("backend") == "portable" else "cuda"


def _fit_portable(f: dict, rep: dict, context: int | None, device: int | None) -> dict:
    """fit() for the any-GPU engine: one user, the whole model in the card's memory, no mixture-of-experts models."""
    gpus = [g for g in rep.get("gpus") or [] if g.get("engine") == "portable" and (device is None or g["index"] == device)]
    cap = min(f["native_context"] or PORTABLE_CONTEXT_CAP, PORTABLE_CONTEXT_CAP)
    best = None
    for g in gpus:
        free = g.get("free_mib")
        def room(c: int, free=free) -> bool:
            return free is None or f["size_mib"] + kv_mib(f, c, 1, True) + RESERVE_MIB <= free
        ctx = context or next((c for c in LADDER if c <= cap and room(c)), 2048)
        ok = not f["moe"] and room(ctx)
        cand = {"backend": "portable", "device": g["index"], "gpu_name": g["name"], "vram_free_mib": free,
                "context": ctx, "users": 1, "placement": "gpu" if ok else "none", "gpu_mib": f["size_mib"] if ok else 0,
                "ram_mib": 0, "kv_mib": kv_mib(f, ctx, 1, True), "host_embed": False, "memory_known": free is not None}
        rank = (ok, not g.get("shared"), free or 0, -g["index"])      # a card of its own before processor graphics
        if best is None or rank > best[0]:
            best = (rank, cand)
    if best is not None:
        return best[1]
    ctx = context or 4096
    return {"backend": "portable", "device": None, "gpu_name": None, "vram_free_mib": None, "context": ctx, "users": 1,
            "placement": "none", "gpu_mib": 0, "ram_mib": 0, "kv_mib": kv_mib(f, ctx, 1, True), "host_embed": False}


def fit(f: dict, rep: dict, *, purpose: str = "chat", context: int | None = None, users: int | None = None,
        device: int | None = None) -> dict:
    """The run settings for model facts `f` on this machine (hw.report() `rep`).

    purpose "chat": one user, the longest context up to 32K that keeps the model where it is fastest;
    purpose "serve": as many users (up to 8) at 8K context each as memory allows.
    An explicit context / users / device is kept and only checked."""
    gpus = [g for g in rep.get("gpus") or [] if device is None or g["index"] == device]
    cuda = (rep.get("backends") or {}).get("cuda")
    ram_free = (rep.get("ram") or {}).get("free_mib")
    threads = (rep.get("cpu") or {}).get("expert_threads")
    cap = min(f["native_context"] or CHAT_CONTEXT_CAP, CHAT_CONTEXT_CAP)
    want_users = users or 1
    best = None
    for g in (gpus if cuda else []):
        vram = g["free_mib"]
        if purpose == "serve" and users is None:
            ctx = context or SERVE_CONTEXT
            n = MAX_USERS
            while n > 1 and _place(f, vram, ram_free, ctx, n)["placement"] != "gpu":
                n -= 1
            if f["moe"] and _place(f, vram, ram_free, ctx, n)["placement"] != "gpu":
                n = 1
            want = n
        else:
            want = want_users
            ctx = context
            if ctx is None:
                # longest context that keeps the placement of the shortest one (never push weights out of VRAM)
                base = _place(f, vram, ram_free, 4096, want)["placement"]
                ctx = next((c for c in LADDER if c <= cap and _place(f, vram, ram_free, c, want)["placement"] == base
                            and (base != "split" or kv_mib(f, c, want) <= max(512, vram // 16))), 2048)
        p = _place(f, vram, ram_free, ctx, want)
        cand = {"backend": "cuda", "device": g["index"], "gpu_name": g["name"], "vram_free_mib": vram,
                "context": ctx, "users": want, **p}
        rank = ({"gpu": 2, "split": 1, "none": 0}[p["placement"]], ctx * want, vram)
        if best is None or rank > best[0]:
            best = (rank, cand)
    if best is None and (rep.get("backends") or {}).get("portable"):
        out = _fit_portable(f, rep, context, device)
    elif best is None:
        out = {"backend": "cpu", "device": None, "gpu_name": None,
               "vram_free_mib": None, "context": context or 4096, "users": want_users, "placement": "none",
               "gpu_mib": 0, "ram_mib": 0, "kv_mib": kv_mib(f, context or 4096, want_users), "host_embed": False}
    else:
        out = best[1]
    out["kv"] = "8-bit" if out["context"] >= 4096 and out["backend"] != "portable" else "16-bit"
    out["cpu_threads"] = threads if out["placement"] == "split" else None
    out["fits"] = out["placement"] != "none"
    out["mtp"] = mtp_choice(f, out)
    out["notes"] = notes(f, out, rep)
    return out


def notes(f: dict, p: dict, rep: dict) -> list[str]:
    """Plain-language reasons for the settings."""
    gb = lambda m: f"{m / 1024:.1f} GB"  # noqa: E731
    out = []
    if p["backend"] == "portable":
        if p["placement"] == "gpu":
            out.append(f"whole model on {p['gpu_name']} (any-GPU engine)")
            if not p.get("memory_known", True):
                out.append("the memory of this GPU is not known: the engine says so if the model does not fit")
        elif p["device"] is None:
            out.append("no GPU found: install the graphics driver of this computer's maker, then try again")
        elif f["moe"]:
            out.append("mixture-of-experts models need an NVIDIA card (GTX 16 or newer) for now: pick another model")
        else:
            out.append(f"does not fit {p['gpu_name']}: needs ~{gb(f['size_mib'] + p['kv_mib'] + RESERVE_MIB)}, about "
                       f"{gb(p['vram_free_mib'] or 0)} free: pick a smaller file")
        out.append(f"context {p['context']:,} tokens ({p['kv']} KV cache, {gb(max(p['kv_mib'], 1))})")
        return out
    if p["placement"] == "gpu":
        out.append(f"whole model in VRAM on GPU {p['device']} ({p['gpu_name']}): fastest")
    elif p["placement"] == "split":
        out.append(f"{gb(p['gpu_mib'])} on GPU {p['device']}, {gb(p['ram_mib'])} in system RAM (experts run by "
                   f"{p.get('cpu_threads') or 'the'} CPU threads): slower than all-GPU; free VRAM or a smaller file is faster")
    elif p["backend"] == "cuda" or rep.get("gpus"):
        need = f["size_mib"] + p.get("kv_mib", 0) + RESERVE_MIB + RAM_RESERVE_MIB
        have = (p.get("vram_free_mib") or 0) + ((rep.get("ram") or {}).get("free_mib") or 0)
        out.append(f"does not fit this machine's free VRAM + RAM (needs ~{gb(need)}, {gb(have)} free): "
                   + ("this is the lossless bf16 copy; the compressed files run the same model in a fraction of the "
                      "memory" if f.get("bf16_experts") else "pick a smaller file, or close programs using the GPU"))
    else:
        out.append("no NVIDIA GPU, and the any-GPU engine (AMD, Intel, Apple) is not installed: reinstall ATSE")
    if f.get("bf16_experts") and p["placement"] == "split":
        out.append("experts kept as bf16 (the lossless copy): correct but slow (about 3x the bytes of the 5-bit "
                   "files per token); for speed use a compressed file")
    if p.get("host_embed") and p["placement"] == "gpu":
        out.append(f"input embedding ({gb(f.get('embed_mib', 0))}) kept in system RAM to fit the GPU (same speed)")
    out.append(f"context {p['context']:,} tokens ({p['kv']} KV cache, {gb(max(p['kv_mib'], 1))})"
               + (f" x {p['users']} users" if p["users"] > 1 else ""))
    if f.get("mtp") and p.get("fits", p["placement"] != "none"):
        out.append(f"MTP drafts on ({p['mtp']} per step): same output, ~1.4x faster decoding" if p.get("mtp") else
                   "MTP drafts off: " + ("more than one user" if p.get("users", 1) > 1 else
                                         "few experts fit the GPU, so drafts would not pay (the head's memory goes to experts)"))
    others = [g for g in rep.get("gpus") or [] if g["index"] not in (p.get("device"), p.get("peer"))]
    if p.get("peer") is not None:
        out.append(f"GPU {p['peer']} holds experts that would otherwise run on the CPU (multi-GPU overflow)")
    for g in others:
        out.append(f"GPU {g['index']} ({g['name']}, {gb(g['free_mib'])} free) not used: the chosen GPU has more room")
    return out


# Multi-GPU (2026-12-16). How several GPUs are used: the user picks the GPUs (`--gpus auto|0,1,...`) and the mode
# (`--gpu-mode`), or leaves both on auto and the planner picks. Implemented: single, overflow; split and replicas are
# planned (named here so the settings and the app can show them, refused with a clear message until they exist).
GPU_MODES = ("auto", "single", "overflow", "split", "replicas")
GPU_MODES_READY = ("single", "overflow")
GPU_MODE_HELP = {
    "auto": "pick the best use of the GPUs for this model and machine (recommended)",
    "single": "one GPU runs the model (the one with the most free memory, or --device)",
    "overflow": "MoE models split GPU / RAM: a second GPU holds the experts that would otherwise run on the CPU",
    "split": "the model's layers divided across the GPUs (planned)",
    "replicas": "one copy of the model per GPU, each serving its own users (planned)",
}
PEER_MIN_FREE_MIB = 1536     # a second GPU with less free memory than this is not worth its copies
PEER_RESERVE_MIB = 640       # its CUDA context, expert tables and decode scratch (engine: 384 + context)
PEER_MIN_LINK_GBS = 0.9      # an explicit --gpu-mode overflow is accepted down to a PCIe 3 x1 slot (~1 GB/s)
# auto uses a second GPU only on a fast link: measured 2026-12-16 (35B, 32K, RTX 5070 Ti + GTX 1660 Ti on PCIe 3 x1):
# decode 34-75 tok/s with the overflow GPU vs 88 with the CPU (a round trip per layer and token over the slow link).
# Links between 1 and 7 GB/s are not measured yet, so auto stays off there.
PEER_AUTO_MIN_LINK_GBS = 7.0


def parse_gpus(s: str | None) -> list[int] | None:
    """`--gpus` value: None / "auto" = every GPU; "0,1" = these indices (in this order: the first is the main GPU)."""
    if s is None or str(s).strip().lower() in ("", "auto", "all"):
        return None
    try:
        out = [int(x) for x in str(s).replace(" ", "").split(",") if x != ""]
    except ValueError:
        raise ValueError(f"--gpus {s!r}: auto, or GPU indices like 0,1") from None
    if not out or len(set(out)) != len(out) or min(out) < 0:
        raise ValueError(f"--gpus {s!r}: auto, or distinct GPU indices like 0,1")
    return out


def gpu_layout(f: dict, rep: dict, p: dict, *, gpus: list[int] | None = None, mode: str = "auto") -> dict:
    """How the GPUs are used for model facts `f`, given fit()'s single-GPU plan `p` (its main device).

    Returns {"mode", "main", "peer", "why", "notes"}. auto: overflow when the model is a MoE split between the main
    GPU and RAM and another GPU has room and a usable link; else single. An explicit mode is checked and explained."""
    mode = (mode or "auto").lower()
    if mode not in GPU_MODES:
        raise ValueError(f"--gpu-mode {mode!r}: one of {', '.join(GPU_MODES)}")
    allg = {g["index"]: g for g in rep.get("gpus") or []}
    if gpus is not None:
        missing = [i for i in gpus if i not in allg]
        if missing:
            raise ValueError(f"--gpus: no GPU {missing[0]} on this machine (have {sorted(allg) or 'none'})")
    pool = [allg[i] for i in (gpus if gpus is not None else sorted(allg))]
    main = p.get("device")
    out = {"mode": "single", "main": main, "peer": None, "why": "", "notes": []}
    if mode in ("split", "replicas"):
        raise ValueError(f"--gpu-mode {mode}: {GPU_MODE_HELP[mode]}; not available yet: use auto, single or overflow")
    others = [g for g in pool if g["index"] != main]
    if mode == "single" or main is None or not others:
        out["why"] = ("one GPU chosen" if mode == "single" else
                      "only one GPU" if not others else "no GPU plan") + (f": GPU {main}" if main is not None else "")
        return out
    if not f.get("moe") or p.get("placement") != "split":
        if mode == "overflow":
            raise ValueError("--gpu-mode overflow: only for MoE models whose experts do not all fit the main GPU "
                             f"(this one {'fits the GPU' if p.get('placement') == 'gpu' else 'is not a split MoE'})")
        out["why"] = f"the model fits GPU {main} alone: a second GPU would only add copies"
        return out

    min_link = PEER_MIN_LINK_GBS if mode == "overflow" else PEER_AUTO_MIN_LINK_GBS

    def usable(g: dict) -> tuple[bool, str]:
        if g["free_mib"] < PEER_MIN_FREE_MIB:
            return False, f"GPU {g['index']} has {g['free_mib']} MiB free (< {PEER_MIN_FREE_MIB})"
        if g.get("link_gbs") is not None and g["link_gbs"] < min_link:
            return False, (f"GPU {g['index']}'s PCIe link ({g['link_gbs']} GB/s) is too slow"
                           + (" for automatic use (the CPU was faster on such a link; --gpu-mode overflow forces it)"
                              if mode != "overflow" and g["link_gbs"] >= PEER_MIN_LINK_GBS else ""))
        try:
            cc = float(g.get("compute_cap") or 0) or None
        except ValueError:      # "[N/A]" from some drivers / OSes: not known, not refused
            cc = None
        if cc is not None and cc < 6.1:
            return False, f"GPU {g['index']} (compute {cc}) lacks the int8 dot products the expert kernels use"
        return True, ""

    cands = []
    for g in others:
        ok, why = usable(g)
        if ok:
            cands.append(g)
        else:
            out["notes"].append(why + ": not used")
    if not cands:
        if mode == "overflow":
            raise ValueError("--gpu-mode overflow: no second GPU qualifies (" + "; ".join(out["notes"]) + ")")
        out["why"] = "no second GPU used: " + "; ".join(n.removesuffix(": not used") for n in out["notes"])
        return out
    peer = max(cands, key=lambda g: g["free_mib"])
    room = peer["free_mib"] - PEER_RESERVE_MIB
    in_ram = max(0, p.get("ram_mib", 0) - f.get("embed_mib", 0))
    moved = min(room, in_ram)
    out.update(mode="overflow", peer=peer["index"])
    out["why"] = (f"GPU {main} ({p.get('gpu_name')}) runs the model; GPU {peer['index']} ({peer['name']}) holds "
                  f"~{moved / 1024:.1f} GB of the experts that would run on the CPU"
                  + (f" ({in_ram - moved} MiB stay in RAM)" if in_ram > moved else " (none stay on the CPU)"))
    if peer.get("link_gbs") is not None and peer["link_gbs"] < PEER_AUTO_MIN_LINK_GBS:
        out["notes"].append(f"GPU {peer['index']} sits on a slow PCIe link ({peer['link_gbs']} GB/s): measured "
                            "slower than leaving these experts on the CPU (PCIe 3 x1: 34-75 vs 88 tok/s)")
    return out


def fit_gpus(f: dict, rep: dict, *, purpose: str = "chat", context: int | None = None, users: int | None = None,
             device: int | None = None, gpus: str | list[int] | None = None, mode: str | None = None) -> dict:
    """fit() over the GPUs the user allows (`gpus`: "auto" / None = all, or indices, the first being the main GPU
    unless `device` names it), then gpu_layout() for `mode` (auto by default). The plan gains "gpu_mode", "peer" (the
    overflow GPU or None), "gpu_why"; its notes are rebuilt to say what each GPU does. Raises ValueError for a choice
    this machine or model cannot take."""
    sel = parse_gpus(gpus) if not isinstance(gpus, list) else gpus
    r = rep
    if sel is not None:
        have = {g["index"] for g in rep.get("gpus") or []}
        missing = [i for i in sel if i not in have]
        if missing:
            raise ValueError(f"GPU {missing[0]} is not on this machine (have {sorted(have) or 'none'})")
        r = {**rep, "gpus": [g for g in rep.get("gpus") or [] if g["index"] in sel]}
        if device is None and len(sel) > 0 and (mode or "auto") != "auto":
            device = sel[0]                    # an explicit list with a mode: its first GPU is the main one
    p = fit(f, r, purpose=purpose, context=context, users=users, device=device)
    lay = gpu_layout(f, r, p, gpus=sel, mode=mode or "auto")
    p.update(gpu_mode=lay["mode"], peer=lay["peer"], gpu_why=lay["why"])
    p["notes"] = notes(f, p, r) + lay["notes"]
    return p


def recommend(cat: dict, rep: dict) -> list[dict]:
    """Catalog models ranked for this machine: the file each would use, whether it fits wholly in VRAM, in VRAM + RAM,
    or not at all ("unknown": no size known yet). Best first: fits on the GPU, then fits with RAM, then larger
    models; unknown sizes last."""
    gpus = sorted(rep.get("gpus") or [], key=lambda g: g["free_mib"] or 0, reverse=True)
    back = rep.get("backends") or {}
    portable = bool(back.get("portable")) and not back.get("cuda")
    vram = gpus[0]["free_mib"] if gpus and (back.get("cuda") or portable) else None
    ram = (rep.get("ram") or {}).get("free_mib")
    out = []
    for m in cat["models"]:
        quant, ok = K.pick(m, vram, ram)
        e = m["quants"][quant]
        if not K.size_mib(e) and not e.get("min_vram_mib") and not e.get("gpu_mib"):
            where = "unknown"                       # not built yet: size unknown, so no claim that it fits
        else:
            where = "gpu" if K.fits_gpu(e, vram) or (ok and not e.get("split")) else "split" if ok else "none"
        if portable and ("moe" in (m.get("tags") or []) or where == "split"):
            where = "none"                          # the any-GPU engine: dense models, whole in the card's memory
        out.append({"model": m["name"], "quant": quant, "title": m["title"], "size_mib": K.size_mib(e), "label": e.get("label"),
                    "where": where, "published": bool(m.get("published", True)), "desc": m.get("desc", "")})
    out.sort(key=lambda o: ({"gpu": 0, "split": 1, "none": 2, "unknown": 3}[o["where"]], -o["size_mib"]))
    return out
