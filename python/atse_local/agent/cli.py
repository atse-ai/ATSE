"""`atse agent`: the agent in the terminal."""
from __future__ import annotations

import os
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.parse

from .. import hw, plan as P, store
from ..shell import accent, bad, dim, good, saved_gpu_choice, warn
from .client import Client, ModelError
from .helpers import MOST, helper_tool
from .loop import Agent, Events, Result
from .tools import COMMAND, EDIT, READ, Changes, Folder, Tool, ToolError, difference, planned

WORDS = "/undo puts back every file of the last job, /new starts over, /quit ends. Ctrl+C stops the work."


def _start_server(model: str, places: int, context: int | None) -> tuple[subprocess.Popen, str]:
    """ATSE's own server for this model on a free port of this computer, seen by nobody else."""
    path = store.resolve(model)
    facts, rep, (gpus, mode) = P.model_facts(path), hw.report(), saved_gpu_choice()
    want = min(context or 32768, facts.get("native_context") or 32768)
    p = None
    for users in dict.fromkeys((places, 1)):                    # helpers one after the other rather than not at all
        for ctx in dict.fromkeys((want, 16384, 8192)):
            if ctx <= want:
                p = P.fit_gpus(facts, rep, purpose="serve", context=ctx, users=users, gpus=gpus, mode=mode)
                if p["fits"]:
                    break
        if p["fits"]:
            break
    if not p["fits"]:
        raise SystemExit("the model does not fit this computer right now: " + "; ".join(p["notes"]))
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    cmd = [sys.executable, "-m", "atse_local.server.server", "--model", path, "--alias", os.path.splitext(os.path.basename(path))[0],
           "--port", str(port), "--ctx", str(p["context"]), "--device", str(p["device"] or 0), "--engine", P.engine_of(p),
           "--parallel", str(p["users"])]
    if p.get("host_embed"):
        cmd.append("--host-embed")
    if p.get("peer") is not None:
        cmd += ["--peer-device", str(p["peer"])]
    if p.get("mtp"):
        cmd += ["--mtp", str(p["mtp"])]
    os.makedirs(store.home(), exist_ok=True)
    log = os.path.join(store.home(), "agent-server.log")
    # Ctrl+C is for the agent: the server must not get it too
    own = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {"start_new_session": True}
    with open(log, "w", encoding="utf-8") as out:
        proc = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, **own)
    print(dim(f"loading {model} ({p['context']:,} tokens, {p['users']} at the same time) ..."))
    client = Client(f"http://127.0.0.1:{port}/v1")
    while True:
        if proc.poll() is not None:
            raise SystemExit(f"the server ended while it loaded the model: see {log}")
        try:
            client._get("/health")
            return proc, f"http://127.0.0.1:{port}/v1"
        except ModelError:
            time.sleep(0.5)
        except KeyboardInterrupt:
            proc.terminate()
            raise


def _short(name: str, args: dict) -> str:
    if name == "ask_helpers":
        return f"{len(args.get('parts') or [])} helpers"
    what = args.get("command") or args.get("path") or args.get("pattern") or args.get("text") or ""
    return f"{name.replace('_', ' ')} {str(what).splitlines()[0][:100] if what else ''}".strip()


class Terminal:
    def __init__(self, client: Client, folder: Folder, *, helpers: int, read_only: bool, allow_edits: bool, ask: bool):
        self.folder, self.edits, self.ask = folder, allow_edits, ask
        self.lock, self.stop = threading.Lock(), threading.Event()
        self.jobs: list[Changes] = []
        tools = list(READ) + ([] if read_only else [*EDIT, COMMAND])
        if helpers:
            client.places = min(client.places, helpers)
            tools.append(helper_tool(client, self.on_helper))
        self.open = False                                       # a line of the model's text is on the screen
        events = Events(self.on_text, lambda n, a: self.line(accent("· ") + _short(n, a)), self.on_result, lambda t: self.line(dim(t)), self.allow)
        self.agent = Agent(client, folder, tools, events, stop=self.stop)

    # ---- the screen; helpers write from threads of their own
    def line(self, text: str) -> None:
        with self.lock:
            print(("\n" if self.open else "") + text, flush=True)
            self.open = False

    def on_text(self, t: str) -> None:
        with self.lock:
            print(t, end="", flush=True)
            self.open = not t.endswith("\n")

    def on_helper(self, n: int, title: str, what: str) -> None:
        self.line(dim(f"  helper {n} ({title}): {what[:90]}"))

    def on_result(self, name: str, text: str, wrong: bool) -> None:
        if wrong:
            self.line("  " + warn(text.splitlines()[0][:200] if text else "failed"))
        elif name == "run_command":
            self.line(dim("  " + "\n  ".join(text.splitlines()[-8:])))

    def allow(self, tool: Tool, args: dict) -> bool | str:
        if tool.kind == "edit":
            try:
                p, old, new = planned(self.folder, tool.name, args)
            except ToolError:
                return True                                     # it fails by itself, with the reason
            self.line("\n".join(good(x) if x.startswith("+") else bad(x) if x.startswith("-") else dim(x)
                                for x in difference(old, new, self.folder.name(p)).splitlines()[:60]))
            if self.edits:
                return True
        if not self.ask:
            return "nobody is here to say yes"
        question = "run this command? (what it does cannot be undone)" if tool.kind == "command" else "make this change?"
        if tool.kind == "command":
            self.line(warn("  " + str(args["command"])))
        try:
            a = input(f"  {question} [y]es / [n]o" + ("" if tool.kind == "command" else " / [a]ll changes") + " / or say what to do instead: ").strip()
        except EOFError:
            return False
        if a.lower() in ("a", "all") and tool.kind == "edit":
            self.edits = True
            return True
        return a.lower() in ("y", "yes") or (False if a.lower() in ("", "n", "no") else a)

    # ---- the work
    def job(self, text: str) -> Result:
        self.stop.clear()
        self.folder.changes = Changes()
        old = signal.signal(signal.SIGINT, lambda *_: self.stop.set())
        began = time.monotonic()
        try:
            r = self.agent.run(text)
        finally:
            signal.signal(signal.SIGINT, old)
        if self.folder.changes.before:
            self.jobs.append(self.folder.changes)
            self.line(dim("changed: " + ", ".join(self.folder.name(p) for p in self.folder.changes.before) + "  (/undo puts them back)"))
        why = {"steps": "all steps were used", "time": "the time was used up", "repeats": "it repeated itself", "stopped": "stopped",
               "error": r.error}.get(r.ended)
        self.line(dim(f"{r.steps} steps, {time.monotonic() - began:.0f} s" + (f"; {why}" if why else "")))
        return r

    def undo(self) -> None:
        if not self.jobs:
            print("nothing to undo")
            return
        c = self.jobs[-1]
        since = c.edited_since()
        if since:
            print(warn("changed again since then: " + ", ".join(self.folder.name(p) for p in since)))
            if not self.ask or input("put back the old text anyway? [y/N] ").strip().lower() not in ("y", "yes"):
                return
        print("put back: " + ", ".join(self.folder.name(p) for p in c.undo()))
        self.jobs.pop()
        self.folder.read.clear()
        self.agent.messages.append({"role": "user", "content": "[I put back every file you changed in that job. Read a file again before you use it.]"})

    def talk(self) -> None:
        print(dim(WORDS))
        while True:
            try:
                text = input(accent("> ")).strip()
            except (EOFError, KeyboardInterrupt):
                print()
                return
            if text in ("/quit", "/exit", "/q"):
                return
            if text == "/undo":
                self.undo()
            elif text == "/new":
                self.agent.messages.clear()
                print(dim("new conversation"))
            elif text.startswith("/"):
                print(WORDS)
            elif text:
                self.job(text)


def main(a) -> int:
    if os.name == "nt":
        os.system("")                                           # colours in the Windows console
    if not a.model and not a.url:
        raise SystemExit("which model? atse agent MODEL, or --url for a running server (`atse list` shows your models)")
    try:
        folder = Folder(a.folder)
    except OSError as e:
        raise SystemExit(f"--folder: {e}") from None
    helpers = min(max(a.helpers, 0), MOST)
    if a.url and urllib.parse.urlsplit(a.url if "://" in a.url else "http://" + a.url).hostname not in ("127.0.0.1", "localhost", "::1"):
        print(warn("this server is not on this computer: it gets the text of the files the agent reads"))
    server, url = None, a.url
    try:
        if not url:
            server, url = _start_server(a.model, max(1, helpers), a.context)
        client = Client(url, a.model if a.url and a.model else "", os.environ.get("ATSE_API_KEY", ""))
        try:
            client.look()
        except ModelError as e:
            raise SystemExit(str(e)) from None
        if a.context:
            client.context = min(client.context, a.context)
        t = Terminal(client, folder, helpers=helpers, read_only=a.read_only, allow_edits=a.allow_edits, ask=sys.stdin.isatty())
        print(dim(f"{client.model} works in {folder.root}" + (", read only" if a.read_only else "")
                  + (f", up to {client.places} helpers at the same time" if helpers else "")))
        if a.message:
            return 0 if t.job(a.message).ended == "done" else 1
        t.talk()
        return 0
    finally:
        if server is not None:
            server.terminate()
            try:
                server.wait(15)
            except subprocess.TimeoutExpired:
                server.kill()
