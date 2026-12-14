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
    return {
        "embed_mib": emb_mib,
        "path": path,
        "size_mib": os.path.getsize(path) >> 20,
        "layers": layers,
        "kv_layers": full,
        "kv_heads": int(c.get("num_key_value_heads") or heads),
        "head_dim": int(c.get("head_dim") or (int(c.get("hidden_size") or 0) // heads)),
        "native_context": int(c.get("max_position_embeddings") or 0) or None,
        "moe": int(c.get("num_experts") or c.get("n_routed_experts") or 0) > 0,
        "experts": int(c.get("num_experts") or c.get("n_routed_experts") or 0),
    }


def kv_mib(f: dict, context: int, users: int = 1) -> int:
    """KV cache of `users` sequences of `context` tokens: 8-bit from 4K tokens (the engine default), else f16."""
    per = 2 * f["kv_layers"] * f["kv_heads"] * f["head_dim"]          # K and V values per token
    b = per * (1.07 if context >= 4096 else 2.0) * context * users
    return int(b) >> 20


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
    if best is None:
        backend = "portable" if (rep.get("backends") or {}).get("portable") else "cpu"
        out = {"backend": backend, "device": 0 if backend == "portable" else None, "gpu_name": None,
               "vram_free_mib": None, "context": context or 4096, "users": want_users, "placement": "none",
               "gpu_mib": 0, "ram_mib": 0, "kv_mib": kv_mib(f, context or 4096, want_users), "host_embed": False}
    else:
        out = best[1]
    out["kv"] = "8-bit" if out["context"] >= 4096 else "16-bit"
    out["cpu_threads"] = threads if out["placement"] == "split" else None
    out["fits"] = out["placement"] != "none"
    out["notes"] = notes(f, out, rep)
    return out


def notes(f: dict, p: dict, rep: dict) -> list[str]:
    """Plain-language reasons for the settings."""
    gb = lambda m: f"{m / 1024:.1f} GB"  # noqa: E731
    out = []
    if p["placement"] == "gpu":
        out.append(f"whole model in VRAM on GPU {p['device']} ({p['gpu_name']}): fastest")
    elif p["placement"] == "split":
        out.append(f"{gb(p['gpu_mib'])} on GPU {p['device']}, {gb(p['ram_mib'])} in system RAM (experts run by "
                   f"{p.get('cpu_threads') or 'the'} CPU threads): slower than all-GPU; free VRAM or a smaller file is faster")
    elif p["backend"] == "cuda" or rep.get("gpus"):
        out.append("does not fit this machine's free VRAM + RAM: pick a smaller file, or close programs using the GPU")
    else:
        out.append("no NVIDIA GPU: runs on the any-GPU engine if installed")
    if p.get("host_embed") and p["placement"] == "gpu":
        out.append(f"input embedding ({gb(f.get('embed_mib', 0))}) kept in system RAM to fit the GPU (same speed)")
    out.append(f"context {p['context']:,} tokens ({p['kv']} KV cache, {gb(max(p['kv_mib'], 1))})"
               + (f" x {p['users']} users" if p["users"] > 1 else ""))
    others = [g for g in rep.get("gpus") or [] if g["index"] != p.get("device")]
    for g in others:
        out.append(f"GPU {g['index']} ({g['name']}, {gb(g['free_mib'])} free) not used: the chosen GPU has more room")
    return out


def recommend(cat: dict, rep: dict) -> list[dict]:
    """Catalog models ranked for this machine: the file each would use, whether it fits wholly in VRAM, in VRAM + RAM,
    or not at all ("unknown": no size known yet). Best first: fits on the GPU, then fits with RAM, then larger
    models; unknown sizes last."""
    gpus = sorted(rep.get("gpus") or [], key=lambda g: g["free_mib"], reverse=True)
    vram = gpus[0]["free_mib"] if gpus and (rep.get("backends") or {}).get("cuda") else None
    ram = (rep.get("ram") or {}).get("free_mib")
    out = []
    for m in cat["models"]:
        quant, ok = K.pick(m, vram, ram)
        e = m["quants"][quant]
        if not K.size_mib(e) and not e.get("min_vram_mib") and not e.get("gpu_mib"):
            where = "unknown"                       # not built yet: size unknown, so no claim that it fits
        else:
            where = "gpu" if K.fits_gpu(e, vram) or (ok and not e.get("split")) else "split" if ok else "none"
        out.append({"model": m["name"], "quant": quant, "title": m["title"], "size_mib": K.size_mib(e),
                    "where": where, "published": bool(m.get("published", True)), "desc": m.get("desc", "")})
    out.sort(key=lambda o: ({"gpu": 0, "split": 1, "none": 2, "unknown": 3}[o["where"]], -o["size_mib"]))
    return out
