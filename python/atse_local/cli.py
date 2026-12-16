"""`atse-local` (also `atse`): download, convert and run open models with the ATSE engine.

  atse                                       the interactive terminal app (chat, models, settings; /help)
  atse-local doctor                          what this machine has and what it can run
  atse-local models                          ready ATSE models in the catalog
  atse-local pull qwen3-8b:b4                download a ready model (resumes, checks sha256)
  atse-local quants Qwen/Qwen4-8B            size and memory of each quant for a Hugging Face model
  atse-local convert Qwen/Qwen4-8B --quant int4-g64   convert any Hugging Face model (default quant: fits your GPU)
  atse-local list | rm <model>               local models
  atse-local run <model>                     chat in the terminal
  atse-local serve <model> --port 8080       OpenAI-compatible API on localhost
  atse-local app                             the desktop app (models, convert, chat) in a window or the browser
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys

from . import __version__
from . import catalog as K
from . import hw
from . import plan as P
from . import quants as Q
from . import store


def _mib(x) -> str:
    return "?" if x is None else f"{x:,} MiB" if x < 10240 else f"{x / 1024:,.1f} GiB"


def _table(rows: list[list[str]], head: list[str]) -> str:
    w = [max(len(str(r[i])) for r in rows + [head]) for i in range(len(head))]
    line = lambda r: "  ".join(str(c).ljust(w[i]) for i, c in enumerate(r)).rstrip()  # noqa: E731
    return "\n".join([line(head), line(["-" * x for x in w])] + [line(r) for r in rows])


def best_device(rep: dict) -> tuple[str, int | None, int | None]:
    """(backend, device index, free memory MiB) the models will run on."""
    gpus = sorted(rep["gpus"], key=lambda g: g["free_mib"], reverse=True)
    if gpus and rep["backends"]["cuda"]:
        return "cuda", gpus[0]["index"], gpus[0]["free_mib"]
    if rep["backends"]["portable"]:
        return "portable", 0, None
    return "cpu", None, rep["ram"].get("free_mib")


def cmd_doctor(a) -> int:
    rep = hw.report()
    if a.json:
        print(json.dumps(rep, indent=1))
        return 0
    print(f"atse-local {__version__}  |  {rep['os']} {rep['machine']}  |  Python {rep['python']}")
    print(f"RAM: {_mib(rep['ram']['total_mib'])} total, {_mib(rep['ram']['free_mib'])} free")
    c = rep.get("cpu") or {}
    simd = [x for x in ("avx2", "avx512f", "avx512vnni") if c.get(x) is True]
    print(f"CPU: {c.get('name') or '?'}, {c.get('logical_cpus') or '?'} threads"
          + (f", {'/'.join(simd).upper()}" if simd else "")
          + (f"; MoE experts beyond VRAM run on {c['expert_threads']} CPU threads ({c['expert_kernel']} kernel)"
             if c.get("expert_kernel") else ""))
    if rep["gpus"]:
        for g in rep["gpus"]:
            print(f"GPU {g['index']}: {g['name']}  {_mib(g['vram_mib'])} VRAM, {_mib(g['free_mib'])} free"
                  + (f"  (compute {g['compute_cap']})" if g.get("compute_cap") else "")
                  + (f"  PCIe {g['pcie_gen']} x{g['pcie_width']} ~{g['link_gbs']} GB/s" if g.get("link_gbs") else ""))
        if len(rep["gpus"]) > 1:
            print("several GPUs: --gpus auto|0,1 and --gpu-mode " + "|".join(P.GPU_MODES) + " (run, serve, /set in "
                  "`atse`); auto picks per model: " + P.GPU_MODE_HELP["overflow"] + f" (auto: only on a PCIe link of {P.PEER_AUTO_MIN_LINK_GBS:g}+ GB/s; slower links lost to the CPU)")
    else:
        print("GPU: no NVIDIA GPU found (AMD / Intel / Apple GPUs run on the any-GPU engine)")
    b = rep["backends"]
    print("engines: " + ", ".join(f"{k} {'yes' if v else 'no'}" for k, v in b.items()))
    backend, dev, free = best_device(rep)
    print(f"models will run on: {backend}" + (f" (device {dev})" if dev is not None else ""))
    if not (b["cuda"] or b["portable"] or b["cpu"]):
        print("no engine is installed: reinstall atse-local for your platform")
        return 1
    try:
        recs = P.recommend(K.load(), rep)
    except Exception:  # noqa: BLE001 - no catalog: skip this part
        recs = []
    if recs:
        mark = {"gpu": "fits the GPU", "split": "GPU + RAM (slower)", "none": "too big", "unknown": "size unknown"}
        print("\nready models for this machine, best first:")
        print(_table([[f"{r['model']}:{r['quant']}", _mib(r["size_mib"]) if r["size_mib"] else "-", mark[r["where"]],
                       "" if r["published"] else "coming soon"] for r in recs], ["model", "size", "runs", ""]))
    if free:
        print("\nwhat fits (weights + 4K context), for typical model sizes:")
        rows = []
        for label, cfg in EXAMPLES.items():
            shape = Q.model_shape(cfg)
            rows.append([label, Q.recommend(shape, free, can_calibrate=backend == "cuda")])
        print(_table(rows, ["model size", "recommended quant"]))
    return 0


# typical shapes for the doctor's table (only sizes matter)
EXAMPLES = {
    "~1.7B": {"hidden_size": 2048, "num_hidden_layers": 28, "vocab_size": 151936, "intermediate_size": 6144,
              "num_attention_heads": 16, "num_key_value_heads": 8, "head_dim": 128, "tie_word_embeddings": True},
    "~4B": {"hidden_size": 2560, "num_hidden_layers": 36, "vocab_size": 151936, "intermediate_size": 9728,
            "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128, "tie_word_embeddings": True},
    "~8B": {"hidden_size": 4096, "num_hidden_layers": 36, "vocab_size": 151936, "intermediate_size": 12288,
            "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128},
    "~14B": {"hidden_size": 5120, "num_hidden_layers": 40, "vocab_size": 151936, "intermediate_size": 17408,
             "num_attention_heads": 40, "num_key_value_heads": 8, "head_dim": 128},
    "~32B": {"hidden_size": 5120, "num_hidden_layers": 64, "vocab_size": 151936, "intermediate_size": 25600,
             "num_attention_heads": 64, "num_key_value_heads": 8, "head_dim": 128},
}


def cmd_models(a) -> int:
    cat = K.load(a.catalog)
    rows = [[r["ref"], r["title"], _mib(r["size_mib"]) if r["size_mib"] else "-",
             _mib(r["min_vram_mib"]) + (" + RAM" if r["split"] else ""),
             r["license"] or "?", "yes" if r["available"] else f"needs {r['requires']}" if r["requires"] else "soon"]
            for r in K.rows(cat)]
    print(_table(rows, ["model", "name", "size", "min VRAM", "license", "available"]))
    print("\nany Hugging Face model: atse-local convert <org/repo> --quant <" + "|".join(Q.QUANTS) + ">")
    return 0


def cmd_pull(a) -> int:
    from . import download
    cat = K.load(a.catalog)
    name, quant = store.parse_ref(a.model)
    if quant is None:                                  # no quant named: the best file this machine runs
        rep = hw.report()
        m, _, _ = K.find(cat, name, None)
        quant, ok = K.pick(m, best_device(rep)[2] if rep["gpus"] else None, rep["ram"].get("free_mib"))
        print(f"no quant given: {quant}" + (" fits this machine" if ok else
                                            " (the smallest; it may not fit this machine's free VRAM + RAM)"))
    m, quant, e = K.find(cat, name, quant)
    if not m.get("published", True):
        raise SystemExit(f"{name}:{quant} is not published yet")
    need = e.get("min_atse")                           # 0.1.4: files in a newer format (5-bit experts) name the engine
    if need and K.version_tuple(__version__) < K.version_tuple(need):
        raise SystemExit(f"{name}:{quant} needs atse {need} or newer (installed: {__version__}); update atse first")
    dst = store.model_path(name, quant)
    print(f"{m['title']} {quant}: {_mib((e.get('bytes') or 0) >> 20)} from huggingface.co/{e['repo']}")
    download.fetch(download.hf_url(e["repo"], e["file"], e.get("revision", "main")), dst, e.get("sha256"),
                   e.get("bytes"))
    r = e.get("route")                                 # MoE: routing statistics, so the GPU keeps the most-used experts
    if r:
        download.fetch(download.hf_url(e["repo"], r["file"], e.get("revision", "main")),
                       os.path.join(os.path.dirname(dst), "route.json"), r.get("sha256"), r.get("bytes"))
    store.write_meta(name, quant, {"kind": "catalog", "repo": e["repo"], "file": e["file"], "sha256": e.get("sha256"),
                                   "license": m.get("license"), "title": m["title"]})
    print(f"ready: atse-local run {name}:{quant}")
    return 0


def cmd_quants(a) -> int:
    from .convert import fetch_source
    src = a.model if os.path.isdir(a.model) else None
    if src is None:
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as e:
            raise SystemExit("needs huggingface_hub: pip install huggingface_hub") from e
        cfg_path = hf_hub_download(a.model, "config.json", token=os.environ.get("HF_TOKEN") or None)
        src = os.path.dirname(cfg_path)
    else:
        src = fetch_source(src)
    shape = Q.model_shape(Q.read_config(src))
    _, _, free = best_device(hw.report())
    rec = Q.recommend(shape, free, a.context)
    rows = [[r["quant"] + (" *" if r["quant"] == rec else ""), _mib(r["weights_mib"]), _mib(r["need_mib"]),
             "GPU" if r["needs_gpu_to_make"] else "CPU", r["desc"]] for r in Q.table(shape, a.context)]
    print(f"{a.model}: ~{shape['params'] / 1e9:.1f}B parameters; memory at {a.context:,} context"
          + (f"; free on this machine: {_mib(free)}" if free else ""))
    print(_table(rows, ["quant", "weights", "to run", "made on", "what it is"]))
    print("* recommended for this machine")
    return 0


def cmd_convert(a) -> int:
    from . import convert as C
    quant = a.quant
    if quant is None:
        src = C.fetch_source(a.model)
        backend, _, free = best_device(hw.report())
        quant = Q.recommend(Q.model_shape(Q.read_config(src)), free, can_calibrate=False)
        print(f"no --quant given: {quant} fits this machine ({_mib(free)} free)")
    if quant in Q.NEEDS_GPU and not hw.nvidia_gpus():
        raise SystemExit(f"{quant} needs an NVIDIA GPU to make; pick int4-g64, int4 or mixed-4.5")
    dst = C.run(a.model, quant, a.name, revision=a.revision, force=a.force)
    name = os.path.basename(os.path.dirname(os.path.dirname(dst)))
    print(f"ready: atse-local run {name}:{quant}")
    return 0


def cmd_list(a) -> int:
    have = store.installed()
    if not have:
        print(f"no models in {store.models_dir()}: atse-local models / pull / convert")
        return 0
    rows = [[f"{m['name']}:{m['quant']}", _mib(m["bytes"] >> 20), m.get("kind", "?"), m.get("source") or m.get("repo")
             or "", m.get("added", "")] for m in have]
    print(_table(rows, ["model", "size", "from", "source", "added"]))
    return 0


def cmd_rm(a) -> int:
    gone = store.remove(a.model)
    print("removed " + ", ".join(gone) if gone else f"{a.model} is not installed")
    return 0 if gone else 1


def run_command(path: str, a, rep: dict) -> list[str]:
    backend, dev, _ = best_device(rep)
    if a.backend != "auto":
        backend = a.backend
    if backend == "cuda":
        cmd = [sys.executable, "-m", "atse", "chat", path, "--device", str(a.device if a.device is not None else dev)]
        if a.context:
            cmd += ["--context", str(a.context)]
        if a.thinking:
            cmd += ["--thinking", a.thinking]
        return cmd
    if backend == "portable":
        exe = shutil.which("atse-anygpu")
        if not exe:
            raise SystemExit("the any-GPU engine (atse-anygpu) is not installed")
        cmd = [exe, "chat", path, "--device", str(a.device or 0)]
        if a.context:
            cmd += ["--ctx", str(a.context)]
        if a.thinking == "on":
            cmd.append("--think")
        return cmd
    raise SystemExit("no GPU engine found (atse-local doctor); CPU chat is not available yet")


def cmd_run(a) -> int:
    path = store.resolve(a.model)
    rep = hw.report()
    if best_device(rep)[0] == "cuda" and a.backend in ("auto", "cuda"):
        # the interactive app, with this model open and the settings fitted to this machine
        from .shell import Shell, main as _  # noqa: F401
        from . import shell as S
        if os.name == "nt":
            os.system("")
        sh = S.Shell()
        if a.context:
            sh.over["context"] = a.context
        if a.device is not None:
            sh.over["device"] = a.device
        if a.thinking:
            sh.over["thinking"] = a.thinking
        if a.gpus:
            sh.over["gpus"] = a.gpus
        if a.gpu_mode and a.gpu_mode != "auto":
            sh.over["gpu_mode"] = a.gpu_mode
        sh.banner()
        if not sh.open(path if os.path.isfile(a.model) else a.model):
            return 1
        return sh.loop()
    return subprocess.call(run_command(path, a, rep))


def cmd_serve(a) -> int:
    path = store.resolve(a.model)
    alias = a.alias or (a.model if not os.path.isfile(a.model) else os.path.splitext(os.path.basename(path))[0])
    # settings fitted to this machine where not given: GPU(s), context per user, users, embedding in RAM
    # the GPU choice: the flags, else what /set saved in the `atse` app, else automatic
    from .shell import saved_gpu_choice
    sg, sm = saved_gpu_choice()
    gpus, mode = a.gpus or sg, a.gpu_mode or sm
    try:
        p = P.fit_gpus(P.model_facts(path), hw.report(), purpose="serve", context=a.context, users=a.parallel,
                       device=a.device, gpus=gpus, mode=mode)
    except ValueError as e:
        raise SystemExit(str(e)) from None
    if p.get("gpu_why"):
        print(f"- GPUs ({p['gpu_mode']}): {p['gpu_why']}")
    for n in p["notes"]:
        print(f"- {n}")
    if not p["fits"]:
        print("warning: the fitted settings do not fit this machine; the engine will try anyway")
    cmd = [sys.executable, "-m", "atse_local.server.server", "--model", path, "--alias", alias, "--host", a.host,
           "--port", str(a.port), "--ctx", str(p["context"]), "--device", str(p["device"] or 0)]
    if p.get("host_embed"):
        cmd.append("--host-embed")
    if p.get("peer") is not None:
        cmd += ["--peer-device", str(p["peer"])]
    if p["users"] > 1:
        cmd += ["--parallel", str(p["users"])]
        if a.prefix_cache is not None:
            cmd += ["--prefix-cache", str(a.prefix_cache)]
    if getattr(a, "mtp", 0):
        cmd += ["--mtp", str(a.mtp)]
    if getattr(a, "draft_vocab", None):
        cmd += ["--draft-vocab", a.draft_vocab]
    if a.host not in ("127.0.0.1", "localhost", "::1"):
        print(f"warning: listening on {a.host} with no authentication: anyone on the network can use the model")
    print(f"OpenAI-compatible API: http://{a.host}:{a.port}/v1  (model id {alias!r})")
    return subprocess.call(cmd)


def cmd_app(a) -> int:
    from .app.server import main as app_main
    argv = ["--serve-port", str(a.serve_port)] + (["--browser"] if a.browser else []) + \
        (["--catalog", a.catalog] if a.catalog else []) + (["--port", str(a.port)] if a.port else [])
    return app_main(argv)


def cmd_shell(a) -> int:
    from .shell import main as shell_main
    return shell_main(getattr(a, "catalog", None))


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="atse-local", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", action="version", version=f"atse-local {__version__}")
    sub = ap.add_subparsers(dest="cmd")
    s = sub.add_parser("shell", help="the interactive terminal app (also: no command)")
    s.add_argument("--catalog", default=None)
    s.set_defaults(fn=cmd_shell)
    s = sub.add_parser("doctor", help="what this machine has and can run")
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=cmd_doctor)
    s = sub.add_parser("models", help="ready ATSE models in the catalog")
    s.add_argument("--catalog", default=None, help="catalog file or URL (default: built in, or $ATSE_CATALOG_URL)")
    s.set_defaults(fn=cmd_models)
    s = sub.add_parser("pull", help="download a ready model: name[:quant]")
    s.add_argument("model")
    s.add_argument("--catalog", default=None)
    s.set_defaults(fn=cmd_pull)
    s = sub.add_parser("quants", help="size and memory of each quant for a Hugging Face model or local folder")
    s.add_argument("model")
    s.add_argument("--context", type=int, default=4096)
    s.set_defaults(fn=cmd_quants)
    s = sub.add_parser("convert", help="convert a Hugging Face model (org/repo or a local folder) to ATSE")
    s.add_argument("model")
    s.add_argument("--quant", choices=list(Q.QUANTS), default=None, help="default: the best that fits this machine")
    s.add_argument("--name", default=None, help="local name (default from the repo name)")
    s.add_argument("--revision", default=None)
    s.add_argument("--force", action="store_true")
    s.set_defaults(fn=cmd_convert)
    s = sub.add_parser("app", help="the desktop app: models, convert and chat in one window")
    s.add_argument("--browser", action="store_true", help="open in the web browser instead of an app window")
    s.add_argument("--port", type=int, default=0)
    s.add_argument("--serve-port", type=int, default=8080)
    s.add_argument("--catalog", default=None)
    s.set_defaults(fn=cmd_app)
    s = sub.add_parser("list", help="local models")
    s.set_defaults(fn=cmd_list)
    s = sub.add_parser("rm", help="delete a local model: name[:quant]")
    s.add_argument("model")
    s.set_defaults(fn=cmd_rm)
    for nm, fn, hlp in (("run", cmd_run, "chat in the terminal"), ("serve", cmd_serve, "OpenAI-compatible API")):
        s = sub.add_parser(nm, help=hlp)
        s.add_argument("model", help="name[:quant] from `list`, or a .atse file")
        s.add_argument("--context", type=int, default=None, help="default: fitted to this machine")
        s.add_argument("--device", type=int, default=None, help="default: the GPU with the most free memory")
        s.add_argument("--gpus", default=None,
                       help="GPUs to use: auto (default: every GPU, chosen per model) or indices like 0,1")
        s.add_argument("--gpu-mode", default=None, choices=list(P.GPU_MODES),
                       help="how several GPUs are used: auto (default), single, overflow (a second GPU holds MoE experts "
                            "that would run on the CPU); split and replicas are planned")
        if nm == "run":
            s.add_argument("--thinking", choices=["on", "off"], default=None)
            s.add_argument("--backend", choices=["auto", "cuda", "portable"], default="auto")
        else:
            s.add_argument("--host", default="127.0.0.1")
            s.add_argument("--port", type=int, default=8080)
            s.add_argument("--alias", default=None)
            s.add_argument("--parallel", type=int, default=None,
                           help="users generating at once (1-32; default: as many as fit this machine, up to 8); each "
                                "needs its own KV cache of --context tokens")
            s.add_argument("--prefix-cache", type=int, default=None,
                           help="with --parallel: prompt states kept for reuse by later requests (default 8, 0 = off)")
            s.add_argument("--mtp", type=int, default=0,
                           help="speculative decoding with the model's MTP head (models that have one): drafts per round "
                                "while one request generates (1-3, e.g. 2; 0 = off); same output, faster for one user")
            s.add_argument("--draft-vocab", default=None,
                           help="with --mtp: frequency-ranked token ids (scripts/draft_vocab.py) for cheaper drafts")
        s.set_defaults(fn=fn)
    return ap


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    a = build_parser().parse_args(argv)
    if a.cmd is None:                                  # no command: the interactive app
        return cmd_shell(a)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
