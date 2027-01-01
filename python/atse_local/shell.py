"""`atse`: the interactive terminal app. Chat with a local model, and manage models and settings with /commands.

Started by `atse` (or `atse-local`) with no arguments. On start it reads the machine (GPUs, RAM, CPU), shows what it
recommends for it, and opens the last model used; settings (GPU, VRAM / RAM split, context, users for the API) come
from atse_local.plan and can be changed with /set.
"""
from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time

from . import __version__
from . import catalog as K
from . import hw
from . import plan as P
from . import store

COMMANDS = {
    "help": "this list",
    "models": "models for this PC, best first (download with /pull)",
    "pull": "<model>[:file] or <user>/<repo>[:file]  download a model (the file is picked for this PC when not named)",
    "list": "models on this PC",
    "use": "<model>  open a model for chat",
    "setup": "the settings fitted to this PC for the open model, and why",
    "set": "context <n> | device <n> | gpus auto|0,1 | gpu-mode auto|single|overflow | users <n> | thinking on|off | "
           "system <text> | models-dir <folder> | auto  change a setting",
    "folders": "where models go, and the free space there",
    "move-models": "<folder>  move your models to another folder (and use it from now on)",
    "doctor": "this PC's GPUs, RAM, CPU and engines",
    "picture": "<file>  show the model a picture with your next message (/picture off: none)",
    "new": "start a new conversation",
    "undo": "remove the last exchange",
    "stats": "speed and memory of the last reply",
    "serve": "[port]  OpenAI-compatible API for other apps, with the settings for this PC",
    "stop": "stop the API",
    "agent": "<folder>  the open model works in a folder: reads, searches and changes files (asks first)",
    "rm": "<model>  delete a model from this PC",
    "app": "open the desktop app",
    "quit": "leave (also /exit, Ctrl+D)",
}

STATE_FILE = "shell.json"


def saved_gpu_choice() -> tuple[str | None, str | None]:
    """The multi-GPU choice saved by `/set gpus` and `/set gpu-mode` (gpus, gpu_mode; None = automatic). `atse serve`,
    `atse run` and the app use it when no flag / selector names one, so the choice holds in every front end."""
    try:
        with open(os.path.join(store.home(), STATE_FILE), encoding="utf-8") as f:
            o = json.load(f).get("settings") or {}
    except (OSError, ValueError, AttributeError):
        return None, None
    return o.get("gpus") or None, o.get("gpu_mode") or None


def _c(code: str, text: str) -> str:
    return f"\x1b[{code}m{text}\x1b[0m" if _COLOR else text


_COLOR = sys.stdout.isatty() and os.environ.get("NO_COLOR") is None
dim = lambda t: _c("2", t)        # noqa: E731
bold = lambda t: _c("1", t)       # noqa: E731
accent = lambda t: _c("36", t)    # noqa: E731
good = lambda t: _c("32", t)      # noqa: E731
warn = lambda t: _c("33", t)      # noqa: E731
bad = lambda t: _c("31", t)       # noqa: E731


def gb(mib) -> str:
    return "?" if mib is None else f"{mib / 1024:.1f} GB"


def box(lines: list[str], width: int | None = None) -> str:
    import re
    plain = lambda s: re.sub(r"\x1b\[[0-9;]*m", "", s)  # noqa: E731
    w = width or max(len(plain(x)) for x in lines)
    top, bot = "╭" + "─" * (w + 2) + "╮", "╰" + "─" * (w + 2) + "╯"
    return "\n".join([dim(top)] + [dim("│ ") + x + " " * (w - len(plain(x))) + dim(" │") for x in lines] + [dim(bot)])


class Shell:
    def __init__(self, catalog: str | None = None):
        self.catalog_src = catalog
        self.rep = hw.report()
        try:
            self.cat = K.load(catalog)
        except Exception as e:  # noqa: BLE001 - the shell still runs without a catalog
            print(warn(f"catalog not loaded: {e}"))
            self.cat = {"models": []}
        self.state = self._load_state()
        self.chat = None
        self.ref: str | None = None
        self.path: str | None = None
        self.facts: dict | None = None
        self.plan: dict | None = None
        self.over: dict = dict(self.state.get("settings") or {})
        self.server: subprocess.Popen | None = None
        self.last = None
        self._stop = threading.Event()
        self.pics: list[str] = []            # shown with the next message (/picture)

    # ---- state ----
    def _state_path(self) -> str:
        return os.path.join(store.home(), STATE_FILE)

    def _load_state(self) -> dict:
        try:
            with open(self._state_path(), encoding="utf-8") as f:
                return json.load(f)
        except (OSError, ValueError):
            return {}

    def _save_state(self) -> None:
        self.state["settings"] = self.over
        os.makedirs(store.home(), exist_ok=True)
        with open(self._state_path(), "w", encoding="utf-8") as f:
            json.dump(self.state, f, indent=1)

    # ---- screens ----
    def banner(self) -> None:
        r = self.rep
        lines = [bold(accent("ATSE")) + bold(" Local ") + dim(f"v{__version__}") + "   big models on your own PC", ""]
        gpus = r.get("gpus") or []
        for g in gpus:
            mem = ("shares the system RAM" if g.get("shared") else "memory size unknown" if not g["vram_mib"] else
                   f"{gb(g['vram_mib'])} VRAM" + (f", {gb(g['free_mib'])} free" if g.get("engine") != "portable" else ""))
            lines.append(f"GPU {g['index']}  {g['name']}  " + dim(mem))
        if not gpus:
            lines.append(warn("no usable GPU found") + dim("  (is its driver installed?)"))
        ram, c = r.get("ram") or {}, r.get("cpu") or {}
        lines.append(f"RAM    {gb(ram.get('total_mib'))} " + dim(f"({gb(ram.get('free_mib'))} free)") +
                     f"   CPU  {c.get('logical_cpus') or '?'} threads")
        print(box(lines))
        recs = [x for x in P.recommend(self.cat, self.rep) if x["where"] in ("gpu", "split")]
        installed = store.installed()
        if not installed and recs:
            top = next((x for x in recs if x["published"]), recs[0])
            where = "whole model on the GPU" if top["where"] == "gpu" else "GPU + system RAM"
            print(f"\n Recommended for this PC: {bold(top['model'])} ({top['quant']}"
                  + (f", {gb(top['size_mib'])}" if top["size_mib"] else "") + f", {where})"
                  + ("" if top["published"] else dim("  coming soon")))
            print(dim("   /models for the full list, /pull <model> to download"))
        last = self.state.get("model")
        if last and any(f"{m['name']}:{m['quant']}" == last or m["name"] == last for m in installed):
            print(f"\n Model: {bold(last)} " + dim("(opens with your first message; /setup for its settings)"))
            self.ref = last
        elif installed:
            print("\n Models on this PC: " + ", ".join(f"{m['name']}:{m['quant']}" for m in installed)
                  + dim("   /use <model> to open one"))
        print(dim("\n Type a message to chat. /help for commands. Ctrl+C stops a reply.\n"))

    def help(self) -> None:
        w = max(len(k) for k in COMMANDS) + 1
        for k, v in COMMANDS.items():
            print(f"  {accent('/' + k):<{w + 10 if _COLOR else w + 1}} {v}")

    def doctor(self) -> None:
        from .cli import cmd_doctor
        import argparse
        cmd_doctor(argparse.Namespace(json=False))

    def models(self) -> None:
        recs = P.recommend(self.cat, self.rep)
        have = {m["name"] for m in store.installed()}
        mark = {"gpu": good("● GPU"), "split": warn("◐ GPU+RAM"), "none": bad("○ too big"), "unknown": dim("? size unknown")}
        print(dim("  ● fits the GPU (fastest)   ◐ GPU + system RAM (slower)   ○ does not fit this PC\n"))
        for i, x in enumerate(recs):
            tag = mark[x["where"]]
            state = good("on this PC") if x["model"] in have else ("" if x["published"] else dim("coming soon"))
            star = accent(" ★ best for this PC") if i == 0 and x["where"] in ("gpu", "split") else ""
            print(f"  {tag}  {bold(x['model'])}:{x['quant']}{dim('  ' + x['label']) if x.get('label') else ''}  {dim(gb(x['size_mib']) if x['size_mib'] else '')}  "
                  f"{state}{star}")
            if x["desc"]:
                print(dim(f"       {x['desc']}"))

    def list(self) -> None:
        have = store.installed()
        if not have:
            print("no models yet: /models to see what fits, /pull <model> to download")
            return
        for m in have:
            ref = f"{m['name']}:{m['quant']}"
            print(f"  {bold(ref)}  {dim(gb(m['bytes'] >> 20))}" + (accent("  (open)") if ref == self.ref else ""))

    # ---- model and settings ----
    def _resolve(self, ref: str) -> str:
        return store.resolve(ref)

    def fit(self, purpose: str = "chat") -> dict:
        self.rep = hw.report()               # free VRAM / RAM change while the shell runs
        o = self.over
        rep = self.rep
        if self.chat is not None and self.plan is not None:
            # the open model's own memory counts as free (it is what the settings decide about)
            p = self.plan
            rep = {**rep, "gpus": [{**g, "free_mib": (g["free_mib"] or 0) + p["gpu_mib"] + p["kv_mib"] + P.RESERVE_MIB // 2}
                                   if g["index"] == p["device"] and g.get("engine") != "portable" else g for g in rep.get("gpus") or []],
                   "ram": {**rep.get("ram", {}), "free_mib": (rep.get("ram", {}).get("free_mib") or 0) + p["ram_mib"]}}
        # multi-GPU (2026-12-16): the GPUs and mode the user set (/set gpus, /set gpu-mode), else automatic
        try:
            return P.fit_gpus(self.facts, rep, purpose=purpose, context=o.get("context"),
                              users=o.get("users") if purpose == "serve" else None, device=o.get("device"),
                              gpus=o.get("gpus"), mode=o.get("gpu_mode"))
        except ValueError as e:
            print(warn(f"GPU setting not usable here ({e}): automatic instead"))
            return P.fit_gpus(self.facts, rep, purpose=purpose, context=o.get("context"),
                              users=o.get("users") if purpose == "serve" else None, device=o.get("device"))

    def open(self, ref: str) -> bool:
        try:
            path = self._resolve(ref)
        except (ValueError, SystemExit, FileNotFoundError) as e:
            print(bad(str(e)))
            return False
        self.close()
        self.ref, self.path = ref, path
        self.facts = P.model_facts(path)
        self.plan = self.fit()
        if not self.plan["fits"]:
            print(bad("this model does not fit this PC right now: ") + "; ".join(self.plan["notes"]))
            return False
        p = self.plan
        print(dim(f"opening {ref}: " + p["notes"][0]))
        from atse.chat import Chat
        t0 = time.time()
        th = self.over.get("thinking")
        opts = {"embedding_on_host": True} if p.get("host_embed") else {}
        if P.engine_of(p) == "portable":
            opts["backend"] = "portable"
        if p.get("peer") is not None:
            opts["peer_device"] = p["peer"]
            print(dim(p["gpu_why"]))
        if self.facts and self.facts.get("mtp"):
            # 12-17: the head (and its verify buffers) is loaded only when the plan drafts with it
            if p.get("mtp"):
                os.environ.pop("ATSE_MTP", None)
            else:
                os.environ["ATSE_MTP"] = "0"
        try:
            self.chat = Chat(path, context=p["context"], device=p["device"] or 0, system=self.over.get("system"),
                             thinking=None if th is None else th == "on", **opts)
        except Exception as e:  # noqa: BLE001 - shown, the shell stays up
            print(bad(f"could not open {ref}: {e}"))
            self.chat = None
            return False
        print(dim(f"ready in {time.time() - t0:.0f} s, context {p['context']:,} tokens"
                  + (", thinking on" if self.chat.thinking else "")))
        self.state["model"] = ref
        self._save_state()
        return True

    def close(self) -> None:
        if self.chat is not None:
            self.chat = None
            import gc
            gc.collect()

    def setup(self) -> None:
        if self.facts is None:
            if self.ref:
                self.facts = P.model_facts(self._resolve(self.ref))
            else:
                print("no model open: /use <model>; /models for what fits this PC")
                return
        for purpose in ("chat", "serve"):
            p = self.fit(purpose)
            print(bold(f"  {purpose}: ") + ("" if p["fits"] else bad("does not fit ")) +
                  f"GPU {p['device']}" + (f" + GPU {p['peer']} (overflow)" if p.get("peer") is not None else "") +
                  f", context {p['context']:,}" + (f", {p['users']} users" if purpose == "serve" else ""))
            if p.get("gpu_why"):
                print(dim(f"    - GPUs ({p['gpu_mode']}): {p['gpu_why']}"))
            for n in p["notes"]:
                print(dim(f"    - {n}"))
        if self.over:
            print(dim("  your changes: " + ", ".join(f"{k} {v}" for k, v in self.over.items()) + "  (/set auto clears)"))

    def set(self, arg: str) -> None:
        k, _, v = arg.partition(" ")
        v = v.strip()
        if k == "models-dir":                                       # saved for every front end (config.json)
            from .cli import cmd_config
            import argparse
            if not v:
                print(bad("usage: /set models-dir <folder> | default"))
                return
            cmd_config(argparse.Namespace(key=k, value=v))
            return
        if k == "auto":
            self.over = {}
        elif k in ("context", "device", "users") and v.isdigit():
            self.over[k] = int(v)
        elif k == "gpus" and v:
            try:
                sel = P.parse_gpus(v)
            except ValueError as e:
                print(bad(str(e)))
                return
            if sel is None:
                self.over.pop("gpus", None)
            else:
                self.over["gpus"] = ",".join(map(str, sel))
        elif k == "gpu-mode" and v in P.GPU_MODES:
            if v not in P.GPU_MODES_READY and v != "auto":
                print(warn(f"{v}: {P.GPU_MODE_HELP[v]}; not available yet"))
                return
            if v == "auto":
                self.over.pop("gpu_mode", None)
            else:
                self.over["gpu_mode"] = v
        elif k == "thinking" and v in ("on", "off"):
            self.over[k] = v
            if self.chat is not None:
                if v == "on" and not self.chat.thinking_supported:
                    print(warn("this model has no thinking mode"))
                else:
                    self.chat.thinking = v == "on"
                self._save_state()
                return
        elif k == "system":
            self.over[k] = v or None
            if self.chat is not None:
                self.chat.reset(system=v or None)
                self._save_state()
                print(dim("system prompt set; conversation restarted"))
                return
        else:
            print("usage: /set " + COMMANDS["set"].split("  ")[0])
            return
        self._save_state()
        if self.chat is not None and k in ("context", "device", "auto", "gpus", "gpu-mode"):
            print(dim("reopening the model with the new settings"))
            self.open(self.ref)

    # ---- chat ----
    def send(self, text: str) -> None:
        if self.chat is None:
            if not self.ref:
                have = store.installed()
                if len(have) == 1:
                    self.ref = f"{have[0]['name']}:{have[0]['quant']}"
                else:
                    print("no model open: /use <model>" + ("" if have else "; /models to find one for this PC"))
                    return
            if not self.open(self.ref):
                return
        shown = {"kind": None}

        def on_text(kind: str, piece: str) -> None:
            if shown["kind"] is None and not piece.strip():
                return                         # leading blank lines (an empty thinking block)
            if kind == "reasoning" and shown["kind"] != "reasoning" and not piece.strip():
                return
            if kind == "answer" and shown["kind"] == "reasoning" and not piece.strip():
                return
            if kind != shown["kind"]:
                if kind == "reasoning":
                    print(dim("thinking: "), end="")
                    print("\x1b[2m" if _COLOR else "", end="")
                elif shown["kind"] == "reasoning":
                    print("\x1b[0m\n" if _COLOR else "\n", end="")
                shown["kind"] = kind
            print(piece, end="", flush=True)

        self._stop.clear()
        old = signal.signal(signal.SIGINT, lambda *_: self._stop.set())
        try:
            r = self.chat.send(text, on_text=on_text, should_stop=self._stop.is_set, **({"pictures": self.pics} if self.pics else {}))
            self.pics = []
        finally:
            signal.signal(signal.SIGINT, old)
        print("\x1b[0m" if _COLOR else "")
        self.last = r.stats
        st = r.stats
        tail = " (stopped)" if self._stop.is_set() else ""
        print(dim(f"  {st['generated_tokens']} tokens, {st['decode_tokens_per_s']:.0f} tok/s, first word "
                  f"{st['time_to_first_token_s'] * 1000:.0f} ms{tail}"))

    def picture(self, path: str) -> None:
        if path == "off":
            self.pics = []
            print(dim("no pictures with the next message"))
            return
        path = os.path.expanduser(path)
        if self.chat is not None and not getattr(self.chat, "pictures", False):
            print(bad("the open model reads text only"))
        elif not os.path.isfile(path):
            print(bad(f"no such file: {path}"))
        else:
            self.pics.append(path)
            print(dim(f"{os.path.basename(path)} goes with your next message"))

    def stats(self) -> None:
        if self.last is None:
            print("no reply yet")
            return
        print(json.dumps({k: v for k, v in self.last.items() if not isinstance(v, (list, dict))}, indent=1))
        if self.chat is not None:
            print(json.dumps(self.chat.usage(), indent=1))

    # ---- API server ----
    def serve(self, arg: str) -> None:
        if self.server is not None and self.server.poll() is None:
            print("the API is already running: /stop first")
            return
        ref = self.ref
        if not ref:
            print("no model: /use <model> first")
            return
        port = int(arg) if arg.isdigit() else 8080
        path = self._resolve(ref)
        self.facts = self.facts or P.model_facts(path)
        if self.chat is not None:
            print(dim("closing the chat model so the API can use the GPU"))
            self.close()
        p = self.fit("serve")
        if not p["fits"]:
            print(bad("does not fit: ") + "; ".join(p["notes"]))
            return
        cmd = [sys.executable, "-m", "atse_local.server.server", "--model", path, "--alias", ref.split(":")[0],
               "--port", str(port), "--ctx", str(p["context"]), "--device", str(p["device"] or 0), "--engine", P.engine_of(p)]
        if p["users"] > 1:
            cmd += ["--parallel", str(p["users"])]
        if p.get("host_embed"):
            cmd.append("--host-embed")
        if p.get("peer") is not None:
            cmd += ["--peer-device", str(p["peer"])]
        if p.get("mtp"):
            cmd += ["--mtp", str(p["mtp"])]
        log = open(os.path.join(store.home(), "serve.log"), "w", encoding="utf-8")
        self.server = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        print(good(f"API starting: http://127.0.0.1:{port}/v1") + dim(f"  (model id {ref.split(':')[0]!r}, "
              f"{p['users']} users x {p['context']:,} tokens; log {log.name})"))

    def stop_server(self) -> None:
        if self.server is None or self.server.poll() is not None:
            print("the API is not running")
            return
        self.server.terminate()
        self.server.wait(10)
        self.server = None
        print("API stopped")

    def agent(self, folder: str) -> None:
        import argparse

        from .agent import cli as agent_cli
        if not self.ref:
            print("no model: /use <model> first")
            return
        if self.server is not None and self.server.poll() is None:
            self.stop_server()
        self.close()                         # the agent loads the model on a server of its own
        agent_cli.main(argparse.Namespace(model=self.ref, url=None, folder=folder, message=None, helpers=0, context=self.over.get("context"),
                                          read_only=False, allow_edits=False))
        print(dim("back in the chat (the model opens again with your next message)"))

    # ---- loop ----
    def run_command(self, line: str) -> bool:
        """Runs a /command; False = leave."""
        cmd, _, arg = line[1:].partition(" ")
        arg = arg.strip()
        if cmd in ("quit", "exit", "q"):
            return False
        try:
            if cmd == "help":
                self.help()
            elif cmd == "models":
                self.models()
            elif cmd == "list":
                self.list()
            elif cmd == "doctor":
                self.doctor()
            elif cmd == "use" and arg:
                self.open(arg)
            elif cmd == "setup":
                self.setup()
            elif cmd == "set":
                self.set(arg)
            elif cmd == "picture" and arg:
                self.picture(arg.strip('"'))
            elif cmd in ("new", "clear"):
                if self.chat is not None:
                    self.chat.reset(system=self.over.get("system"))
                print(dim("new conversation"))
            elif cmd == "undo":
                if self.chat is not None and self.chat.messages:
                    self.chat.undo()
                    print(dim("last exchange removed"))
            elif cmd == "stats":
                self.stats()
            elif cmd == "folders":
                from .cli import show_config
                for k, v in show_config():
                    print(f"  {k:28s} {v}")
                print(dim("  change: /set models-dir <folder>; /move-models <folder> moves the models you have"))
            elif cmd == "move-models" and arg:
                if self.server is not None and self.server.poll() is None:
                    self.stop_server()           # the API holds the model file open (Windows cannot move it)
                if self.ref:                     # the open model's file moves: close it first
                    self.close()
                    self.ref = None
                moved = store.move_models(arg)
                print(f"moved {len(moved)} model(s); models folder: {store.models_dir()}")
            elif cmd == "pull" and arg:
                from .cli import cmd_pull
                import argparse
                cmd_pull(argparse.Namespace(model=arg, catalog=self.catalog_src))
            elif cmd == "rm" and arg:
                if self.ref and arg in (self.ref, self.ref.split(":")[0]):
                    self.close()
                    self.ref = None
                gone = store.remove(arg)
                print("removed " + ", ".join(gone) if gone else f"{arg} is not on this PC")
            elif cmd == "serve":
                self.serve(arg)
            elif cmd == "stop":
                self.stop_server()
            elif cmd == "agent" and arg:
                self.agent(arg.strip('"'))
            elif cmd == "app":
                subprocess.Popen([sys.executable, "-m", "atse_local", "app"])
                print(dim("the app is opening in its own window"))
            else:
                print(f"unknown command /{cmd}" + (" (needs an argument)" if cmd in COMMANDS else "") + ": /help")
        except SystemExit as e:              # the CLI helpers report problems with SystemExit
            if e.code not in (None, 0):
                print(bad(str(e.code)))
        return True

    def loop(self) -> int:
        read = _reader()
        while True:
            try:
                line = read(accent("> ") if _COLOR else "> ").strip()
            except EOFError:
                print()
                break
            except KeyboardInterrupt:
                print(dim("\n(Ctrl+D or /quit to leave)"))
                continue
            if not line:
                continue
            if line.startswith("/"):
                if not self.run_command(line):
                    break
                continue
            try:
                self.send(line)
            except Exception as e:  # noqa: BLE001 - one failed reply does not end the session
                print(bad(f"\nerror: {e}"))
        if self.server is not None and self.server.poll() is None:
            self.stop_server()
        return 0


def _reader():
    """input() with history and Tab completion of /commands when prompt_toolkit is installed."""
    if not sys.stdin.isatty():
        return input
    try:
        from prompt_toolkit import PromptSession
        from prompt_toolkit.completion import WordCompleter
        from prompt_toolkit.formatted_text import ANSI
        from prompt_toolkit.history import FileHistory
        os.makedirs(store.home(), exist_ok=True)
        s = PromptSession(history=FileHistory(os.path.join(store.home(), "shell_history")),
                          completer=WordCompleter(["/" + k for k in COMMANDS], sentence=True))
        return lambda p: s.prompt(ANSI(p))
    except Exception:  # noqa: BLE001 - plain input() works everywhere
        return input


def main(catalog: str | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    if os.name == "nt":
        os.system("")                      # turns on ANSI colours in the Windows console
    sh = Shell(catalog)
    sh.banner()
    return sh.loop()


if __name__ == "__main__":
    sys.exit(main())
