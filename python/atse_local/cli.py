"""`atse-local` (also `atse`): download and run ready ATSE models with the ATSE engine.

  atse                                       the interactive terminal app (chat, models, settings; /help)
  atse-local doctor                          what this machine has and what it can run
  atse-local models                          ready ATSE models in the catalog
  atse-local pull qwen3-8b:b4                download a ready model (resumes, checks sha256)
  atse-local pull <user>/<repo>[:file]       any Hugging Face repo with ATSE files (the file is picked for this PC)
  atse-local list | rm <model>               local models
  atse-local config | move-models <folder>   where models go (and move the ones you have)
  atse-local run <model>                     chat in the terminal
  atse-local serve <model> --port 8080       OpenAI-compatible API on localhost
  atse-local app                             the desktop app (models, downloads, chat) in a window or the browser
  atse-local compare <model> <folder>        check an ATSE model against the original SafeTensors, byte for byte
  atse-local desktop install|remove|status   the app as a program (Start menu / app menu / Applications, its icon)
  atse-local app --port 8800 --browser       the app in the browser on localhost (--no-open: only serve it)
  atse-local link install|remove|status      let atse:// links on web pages open the app (it asks before downloading)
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
from . import store


def _mib(x) -> str:
    return "?" if x is None else f"{x:,} MiB" if x < 10240 else f"{x / 1024:,.1f} GiB"


def _table(rows: list[list[str]], head: list[str]) -> str:
    w = [max(len(str(r[i])) for r in rows + [head]) for i in range(len(head))]
    line = lambda r: "  ".join(str(c).ljust(w[i]) for i, c in enumerate(r)).rstrip()  # noqa: E731
    return "\n".join([line(head), line(["-" * x for x in w])] + [line(r) for r in rows])


def best_device(rep: dict) -> tuple[str, int | None, int | None]:
    """(backend, device index, free memory MiB) the models will run on."""
    gpus = sorted(rep["gpus"], key=lambda g: g["free_mib"] or 0, reverse=True)
    if gpus and rep["backends"]["cuda"]:
        return "cuda", gpus[0]["index"], gpus[0]["free_mib"]
    if rep["backends"]["portable"]:
        own = [g for g in gpus if not g.get("shared")] or gpus      # a card of its own before processor graphics
        return "portable", own[0]["index"] if own else 0, own[0]["free_mib"] if own else None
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
            if g.get("engine") == "portable":
                mem = "shares the system RAM" if g["shared"] else f"{_mib(g['vram_mib'])} VRAM" if g["vram_mib"] else "memory size unknown"
                print(f"GPU {g['index']}: {g['name']}  {mem}  ({g['api']})")
                continue
            print(f"GPU {g['index']}: {g['name']}  {_mib(g['vram_mib'])} VRAM, {_mib(g['free_mib'])} free"
                  + (f"  (compute {g['compute_cap']})" if g.get("compute_cap") else "")
                  + (f"  PCIe {g['pcie_gen']} x{g['pcie_width']} ~{g['link_gbs']} GB/s" if g.get("link_gbs") else ""))
        if len(rep["gpus"]) > 1 and rep["backends"]["cuda"]:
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
    return 0


def cmd_models(a) -> int:
    cat = K.load(a.catalog)
    rows = [[r["ref"], f"{r['title']}, {r['label']}" if r["label"] else r["title"], _mib(r["size_mib"]) if r["size_mib"] else "-",
             _mib(r["min_vram_mib"]) + (" + RAM" if r["split"] else ""),
             r["license"] or "?", "yes" if r["available"] else f"needs {r['requires']}" if r["requires"] else "soon"]
            for r in K.rows(cat)]
    print(_table(rows, ["model", "name", "size", "min VRAM", "license", "available"]))
    return 0


def cmd_pull(a) -> int:
    from . import pull
    cat = K.load(a.catalog)

    def free():                                        # no file named: the best file this machine runs
        rep = hw.report()
        return (best_device(rep)[2] if rep["gpus"] else None), rep["ram"].get("free_mib")
    name, quant, m, e, note = pull.choose(a.model, cat, free)
    if note:
        print(note)
    if m.get("hub") and len(m["quants"]) > 1:
        from .hub import describe
        print(f"files in {e['repo']} (another one: atse pull {e['repo']}:<file>):\n{describe(m)}")
    print(f"{m['title']} {quant}: {_mib((e.get('bytes') or 0) >> 20)} from huggingface.co/{e['repo']}")
    pull.fetch(name, quant, m, e)
    print(f"ready: atse run {e['repo'] + ':' + quant if m.get('hub') else name + ':' + quant}")
    return 0


def cmd_list(a) -> int:
    have = store.installed()
    if not have:
        print(f"no models in {store.models_dir()}: atse models / pull (another folder: atse config)")
        return 0
    rows = [[f"{m['name']}:{m['quant']}", _mib(m["bytes"] >> 20), m.get("kind", "?"), m.get("source") or m.get("repo")
             or "", m.get("added", "")] for m in have]
    print(_table(rows, ["model", "size", "from", "source", "added"]))
    md = store.models_dir()
    print(f"\nin {md} ({store.fmt_gb(store.free_bytes(md))} free); another folder: atse config models-dir <folder>")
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
        from atse import anygpu
        exe = anygpu.find()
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
    if a.backend == "portable":                         # also on a computer whose NVIDIA card would be picked
        os.environ["ATSE_BACKEND"] = "portable"
        rep = hw.report()
    if best_device(rep)[0] in ("cuda", "portable"):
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
           "--port", str(a.port), "--ctx", str(p["context"]), "--device", str(p["device"] or 0), "--engine", P.engine_of(p)]
    if p.get("host_embed"):
        cmd.append("--host-embed")
    if p.get("peer") is not None:
        cmd += ["--peer-device", str(p["peer"])]
    if p["users"] > 1:
        cmd += ["--parallel", str(p["users"])]
        if a.prefix_cache is not None:
            cmd += ["--prefix-cache", str(a.prefix_cache)]
    mtp = a.mtp if getattr(a, "mtp", None) is not None else p.get("mtp", 0)   # 12-17: the plan decides unless given
    if mtp:
        cmd += ["--mtp", str(mtp)]
    if getattr(a, "draft_vocab", None):
        cmd += ["--draft-vocab", a.draft_vocab]
    if a.host not in ("127.0.0.1", "localhost", "::1"):
        print(f"warning: listening on {a.host} with no authentication: anyone on the network can use the model")
    print(f"OpenAI-compatible API: http://{a.host}:{a.port}/v1  (model id {alias!r})", flush=True)
    return subprocess.call(cmd)


def cmd_app(a) -> int:
    from .app.server import main as app_main
    argv = ["--serve-port", str(a.serve_port)] + (["--browser"] if a.browser else []) + \
        (["--catalog", a.catalog] if a.catalog else []) + (["--port", str(a.port)] if a.port else []) + \
        (["--open", a.open] if getattr(a, "open", None) else []) + (["--no-open"] if getattr(a, "no_open", False) else [])
    return app_main(argv)


def show_config() -> list[tuple[str, str]]:
    """The folder settings as (label, value) rows, for `atse config`, the terminal app and the desktop app."""
    md = store.models_dir()
    src = {"env": " (from $ATSE_MODELS_DIR)", "config": "", "default": " (default)"}[store.models_dir_source()]
    have = store.installed()
    return [("models folder", f"{md}{src}"),
            ("  models there", f"{len(have)}, {store.fmt_gb(sum(m['bytes'] for m in have))}"),
            ("  free on that drive", store.fmt_gb(store.free_bytes(md))),
            ("settings file", store.config_path())]


def cmd_config(a) -> int:
    key, value = a.key, a.value
    if key is None:
        for k, v in show_config():
            print(f"{k:28s} {v}")
        print("\nchange: atse config models-dir <folder> (`default` resets it); move the models you have: "
              "atse move-models <folder>")
        return 0
    if value is None:
        raise SystemExit(f"usage: atse config {key} <value>")
    if key == "models-dir":
        old = store.models_dir()
        new = store.set_models_dir(None if value == "default" else value)
        print(f"models folder: {new}")
        if store.models_dir_source() == "env":
            print("note: $ATSE_MODELS_DIR is set and overrides this setting")
        left = [d for d in (os.listdir(old) if os.path.isdir(old) else []) if os.path.isdir(os.path.join(old, d))]
        if left and os.path.normcase(old) != os.path.normcase(new):
            print(f"the models in {old} stay there and are not listed now; to bring them: "
                  f"atse config models-dir {old} && atse move-models {new}")
    else:
        raise SystemExit(f"unknown setting {key!r}: models-dir")
    return 0


def cmd_move_models(a) -> int:
    moved = store.move_models(a.folder)
    print(f"moved {len(moved)} model(s); models folder: {store.models_dir()}" if moved else
          f"no models to move; models folder: {store.models_dir()}")
    return 0


def cmd_compare(a) -> int:
    from atse import _atse
    if not os.path.isdir(a.original):
        print(f"not a folder: {a.original}", file=sys.stderr)
        return 2
    model = a.model if os.path.exists(a.model) else store.resolve(a.model)
    print(f"comparing {model}\n     with {a.original} (every tensor, byte for byte; reads both in full)", flush=True)
    r = _atse.compare_model(model, a.original)
    print(f"{r['tensors']:,} tensors in {r['st_files']} SafeTensors files, {r['bytes'] / 1e9:,.2f} GB equal")
    for name, eq in r["aux_files"]:
        print(f"  {name}: {'same' if eq else 'DIFFERENT'}")
    for d in r["differences"]:
        print(f"  {d}")
    if r["n_differences"] > len(r["differences"]):
        print(f"  ... {r['n_differences'] - len(r['differences'])} more")
    print("IDENTICAL: same tensors, same bytes" if r["identical"] else f"DIFFERENT: {r['n_differences']} difference(s)")
    return 0 if r["identical"] else 1


def cmd_link(a) -> int:
    from . import deeplink
    print({"install": deeplink.install, "remove": deeplink.remove, "status": deeplink.status}[a.action]())
    return 0


def cmd_desktop(a) -> int:
    from . import desktop
    fn = {"install": lambda: desktop.install(a.desktop_shortcut), "remove": desktop.remove,
          "status": desktop.status}[a.action]
    for line in fn():
        print(line)
    return 0


def cmd_open_url(a) -> int:
    from . import deeplink
    return deeplink.open_url(a.url)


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
    s = sub.add_parser("pull", help="download a ready model: name[:quant], or any Hugging Face repo with ATSE files: "
                                    "user/repo[:file]")
    s.add_argument("model", help="a catalog name (qwen3-8b:b4) or a Hugging Face repo id or link "
                                 "(atse-ai/qwen3.6-35b-a3b-atse, hf.co/user/repo:file)")
    s.add_argument("--catalog", default=None)
    s.set_defaults(fn=cmd_pull)
    s = sub.add_parser("app", help="the desktop app: models, downloads and chat in one window")
    s.add_argument("--browser", action="store_true", help="open in the web browser instead of an app window")
    s.add_argument("--port", type=int, default=0)
    s.add_argument("--serve-port", type=int, default=8080)
    s.add_argument("--catalog", default=None)
    s.add_argument("--open", default=None, help="propose a model, as an atse:// link does (the app asks first)")
    s.add_argument("--no-open", action="store_true",
                   help="only serve the app on http://127.0.0.1:<port> (no window, no browser)")
    s.set_defaults(fn=cmd_app)
    s = sub.add_parser("config", help="where models go (no args: show the folder and its free space)")
    s.add_argument("key", nargs="?", choices=["models-dir"], default=None)
    s.add_argument("value", nargs="?", default=None, help="a folder, or `default`")
    s.set_defaults(fn=cmd_config)
    s = sub.add_parser("move-models", help="move your models to another folder (and use it from now on)")
    s.add_argument("folder")
    s.set_defaults(fn=cmd_move_models)
    s = sub.add_parser("compare", help="check an ATSE model against the original SafeTensors folder, byte for byte")
    s.add_argument("model", help="a .atse file, shard manifest or folder, or name[:quant] from `list`")
    s.add_argument("original", help="the original model's folder (*.safetensors)")
    s.set_defaults(fn=cmd_compare)
    s = sub.add_parser("link", help="atse:// links on web pages open the app: install | remove | status")
    s.add_argument("action", choices=["install", "remove", "status"], nargs="?", default="status")
    s.set_defaults(fn=cmd_link)
    s = sub.add_parser("desktop", help="the desktop app as a program: Start menu / app menu / Applications entry, "
                                       "atse:// links (install | remove | status)")
    s.add_argument("action", choices=["install", "remove", "status"], nargs="?", default="status")
    s.add_argument("--desktop-shortcut", action="store_true", help="Windows: also a shortcut on the desktop")
    s.set_defaults(fn=cmd_desktop)
    s = sub.add_parser("open-url", help=argparse.SUPPRESS)     # what the OS runs for an atse:// link
    s.add_argument("url")
    s.set_defaults(fn=cmd_open_url)
    s = sub.add_parser("agent", help="a model that works in a folder: reads, searches and changes files, with helpers")
    s.add_argument("model", nargs="?", default=None, help="name[:quant] or a .atse file; not needed with --url")
    s.add_argument("--folder", default=".", help="the only folder it can use (default: this one)")
    s.add_argument("-m", "--message", default=None, help="one job, then end (default: a conversation)")
    s.add_argument("--url", default=None, help="use a running server, for example http://127.0.0.1:8080/v1")
    s.add_argument("--helpers", type=int, default=0, help="off unless you ask: on one card the model alone, with drafts, is faster; how many helpers work at the same time, 0-6 (fewer when memory is short)")
    s.add_argument("--context", type=int, default=None, help="tokens the model can keep in view (default: up to 32768)")
    s.add_argument("--read-only", action="store_true", help="no changes and no commands")
    s.add_argument("--allow-edits", action="store_true", help="change files without asking (/undo puts them back); commands still ask")
    s.set_defaults(fn=lambda a: __import__("atse_local.agent.cli", fromlist=["main"]).main(a))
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
                           help="users generating at once (1-8; default: as many as fit this machine); each "
                                "needs its own KV cache of --context tokens")
            s.add_argument("--prefix-cache", type=int, default=None,
                           help="with --parallel: prompt states kept for reuse by later requests (default 8, 0 = off)")
            s.add_argument("--mtp", type=int, default=None,
                           help="speculative decoding with the model's MTP head (models that have one): drafts per round "
                                "while one request generates (1-3; 0 = off); same output, faster for one user. "
                                "Default: on (3) when most of the model fits the GPU, off on small cards")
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
