"""ATSE Local app: a local web UI (in its own window with pywebview, else the browser) over the atse-local CLI code.

  atse-local app [--port 0] [--browser]

The page talks to a small JSON API on 127.0.0.1:
  GET  /api/doctor | /api/catalog | /api/installed | /api/jobs | /api/serve | /api/settings
  POST /api/pull {ref} | /api/rm {ref} | /api/settings {models_dir} | /api/move-models {folder}
       /api/serve {ref, context, gpus, gpu_mode} | /api/serve/stop | /api/chat {messages, ...} (streams from the model server)
       /api/open {ref}: an atse:// link proposes a model (deeplink.py); GET /api/open hands the page the next one, which
       asks the user before anything is downloaded or loaded
Every request must carry the per-run token (X-ATSE-Token header, put in the page when it is served) and a local
Host header, so other web sites open in the same browser cannot drive the app.
"""
from __future__ import annotations

import argparse
import http.server
import json
import os
import secrets
import socket
import socketserver
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid

from .. import catalog as K
from .. import hw, store

# Local calls (the model server on 127.0.0.1) never go through a proxy: urllib follows the system proxy settings
# (macOS network preferences, $HTTP_PROXY), which would send them elsewhere and the model would never look ready.
_LOCAL = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class LocalHTTPServer(http.server.ThreadingHTTPServer):
    """http.server without the reverse-DNS lookup at start: HTTPServer.server_bind calls socket.getfqdn(host), which
    can take tens of seconds on macOS (and on some networks elsewhere) before the window can open."""

    daemon_threads = True
    # Windows: SO_REUSEADDR (http.server's default) lets a second program bind a port already in use, so two apps
    # would share one address; take the port exclusively there instead
    allow_reuse_address = os.name != "nt"

    def server_bind(self) -> None:
        if os.name == "nt" and hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        socketserver.TCPServer.server_bind(self)
        host, port = self.server_address[:2]
        self.server_name, self.server_port = str(host), port

HERE = os.path.dirname(os.path.abspath(__file__))
LOCAL_HOSTS = {"127.0.0.1", "localhost", "[::1]"}
STATIC = {"sg.woff2": "font/woff2", "inter.woff2": "font/woff2", "FONTS_LICENSE.txt": "text/plain; charset=utf-8",
          "atse-256.png": "image/png", "atse.ico": "image/x-icon"}


class Job:
    def __init__(self, kind: str, title: str):
        self.id = uuid.uuid4().hex[:12]
        self.kind, self.title = kind, title
        self.status = "running"
        self.progress = ""
        self.log: list[str] = []
        self.started = time.time()
        self.ended: float | None = None

    def say(self, *parts) -> None:
        line = " ".join(str(p) for p in parts)
        self.log = (self.log + [line])[-50:]

    def view(self) -> dict:
        return {"id": self.id, "kind": self.kind, "title": self.title, "status": self.status,
                "progress": self.progress, "log": self.log[-8:], "seconds": round((self.ended or time.time())
                                                                                  - self.started, 1)}


class _Progress:
    """A file-like sink for download.fetch's progress line."""

    def __init__(self, job: Job):
        self.job = job

    def write(self, s: str) -> None:
        s = s.strip("\r\n ")
        if s:
            self.job.progress = s

    def flush(self) -> None:
        pass


class App:
    def __init__(self, catalog_source: str | None = None, serve_port: int = 8080):
        self.token = secrets.token_urlsafe(24)
        self.catalog_source = catalog_source
        self.jobs: dict[str, Job] = {}
        self.lock = threading.Lock()
        self.serve_port = serve_port
        self.served: dict | None = None          # {"ref", "proc", "port", "started"}
        self.opens: list[str] = []
        self.window = None                       # the pywebview window, when there is one               # 12-18: models proposed by atse:// links, waiting for the user

    # ------------------------------------------------------------ jobs
    def start_job(self, kind: str, title: str, fn) -> Job:
        job = Job(kind, title)
        with self.lock:
            if any(j.status == "running" and j.title == title for j in self.jobs.values()):
                raise ValueError(f"{title} is already running")
            self.jobs[job.id] = job

        def body():
            try:
                fn(job)
                job.status = "done"
            except SystemExit as e:           # the CLI code reports user errors this way
                job.status, job.progress = "failed", str(e)
            except Exception as e:  # noqa: BLE001 - shown in the UI
                job.status, job.progress = "failed", f"{type(e).__name__}: {e}"
            job.ended = time.time()

        threading.Thread(target=body, name=f"job-{job.id}", daemon=True).start()
        return job

    def settings(self) -> dict:
        """The folder settings (0.1.5): where models and downloaded sources go, and the free space there."""
        from ..cli import show_config
        md = store.models_dir()
        return {"rows": show_config(), "models_dir": md, "models_dir_source": store.models_dir_source(),
                "default_models_dir": store.default_models_dir(), "models_free_bytes": store.free_bytes(md)}

    def set_settings(self, b: dict) -> dict:
        if "models_dir" in b:
            v = (b["models_dir"] or "").strip()
            store.set_models_dir(None if v in ("", "default") else v)
        return self.settings()

    def move_models(self, folder: str) -> Job:
        if not (folder or "").strip():
            raise ValueError("choose a folder")
        if any(j.status == "running" and j.kind == "pull" for j in self.jobs.values()):
            raise ValueError("wait for the downloads to finish first")

        def fn(job):
            self.stop_serve()                          # the model server holds the file open
            moved = store.move_models(folder, log=lambda *p: setattr(job, "progress", " ".join(map(str, p))))
            job.progress = f"moved {len(moved)} model(s) to {store.models_dir()}"
        return self.start_job("move", "move models", fn)

    def pull(self, ref: str) -> Job:
        from .. import pull
        cat = K.load(self.catalog_source)

        def free():                                    # no quant named: the best file this machine runs (VRAM + RAM)
            rep = hw.report()
            gpus = sorted(rep["gpus"], key=lambda g: g["free_mib"] or 0, reverse=True)
            return (gpus[0]["free_mib"] if gpus else None), rep["ram"].get("free_mib")
        try:                                           # catalog name or (12-18) any Hub repo with ATSE files;
            name, quant, m, e, _ = pull.choose(ref, cat, free)   # too old an engine: said now, not after 20 GB
        except SystemExit as x:
            raise ValueError(str(x)) from None

        def fn(job):
            # the same download as `atse pull`: the file, the MoE routing statistics (route.json), the store entry
            pull.fetch(name, quant, m, e, out=_Progress(job))
            job.progress = "ready"
        return self.start_job("pull", f"{name}:{quant}", fn)

    def propose(self, ref: str) -> None:
        """An atse:// link (or --open) proposes `ref`; the page asks the user (GET /api/open)."""
        from .. import deeplink
        ref = deeplink.parse(f"atse://open?model={urllib.parse.quote(ref, safe='/:')}")    # same checks as a link
        with self.lock:
            if ref not in self.opens:
                self.opens = (self.opens + [ref])[-8:]

    def next_open(self) -> dict:
        """The next proposed model with what the page shows before asking: installed, or what it would download."""
        from .. import pull
        with self.lock:
            if not self.opens:
                return {}
            ref = self.opens.pop(0)
        have = store._matching(ref)
        if have:
            m = have[0]
            return {"ref": ref, "installed": True, "local": f"{m['name']}:{m['quant']}", "title": m.get("title") or ref,
                    "bytes": m.get("bytes")}

        def free():
            rep = hw.report()
            gpus = sorted(rep["gpus"], key=lambda g: g["free_mib"] or 0, reverse=True)
            return (gpus[0]["free_mib"] if gpus else None), rep["ram"].get("free_mib")
        try:
            name, quant, m, e, note = pull.choose(ref, K.load(self.catalog_source), free)
        except (SystemExit, ValueError) as x:
            return {"ref": ref, "error": str(x)}
        return {"ref": ref, "installed": False, "title": m["title"], "quant": quant, "repo": e.get("repo"),
                "file": e.get("file"), "bytes": e.get("bytes"), "note": note,
                "fits": not (note and "may not fit" in note),
                "pull_ref": f"{e['repo']}:{quant}" if m.get("hub") else f"{name}:{quant}"}

    # ------------------------------------------------------------ model server
    def serve_status(self) -> dict:
        s = self.served
        if not s:
            return {"running": False}
        code = s["proc"].poll()
        if code is not None:
            self.served = None
            return {"running": False, "exited": code, "ref": s["ref"], "log": s.get("log"),
                    "last_lines": tail(s.get("log"))}
        ready = vision = False
        try:
            with _LOCAL.open(f"http://127.0.0.1:{s['port']}/health", timeout=2) as r:
                ready = r.status == 200
                vision = bool(json.loads(r.read()).get("vision"))
        except (urllib.error.URLError, OSError, ValueError):
            pass
        return {"running": True, "ready": ready, "vision": vision, "ref": s["ref"], "port": s["port"],
                "url": f"http://127.0.0.1:{s['port']}/v1", "seconds": round(time.time() - s["started"])}

    def serve(self, ref: str, context: int = 0, command: list[str] | None = None, gpus: str | None = None,
              gpu_mode: str | None = None) -> dict:
        """Starts the model. context 0 = fitted to this machine (atse_local.plan: GPU, context, embedding in RAM).
        gpus / gpu_mode: the multi-GPU choice (None / "auto": picked for this model and machine)."""
        from .. import plan as P
        self.stop_serve()
        path = store.resolve(ref)
        notes: list[str] = []
        cmd = command
        if cmd is None:
            if not gpus and not gpu_mode:
                from ..shell import saved_gpu_choice      # the `atse` app's saved /set choice, else automatic
                gpus, gpu_mode = saved_gpu_choice()
            p = P.fit_gpus(P.model_facts(path), hw.report(), purpose="chat", context=int(context) or None,
                           gpus=gpus or None, mode=gpu_mode or None)
            notes = ([f"GPUs ({p['gpu_mode']}): {p['gpu_why']}"] if p.get("gpu_why") else []) + p["notes"]
            cmd = [sys.executable, "-m", "atse_local.server.server", "--model", path, "--alias", ref,
                   "--port", str(self.serve_port), "--ctx", str(p["context"]), "--device", str(p["device"] or 0),
                   "--engine", P.engine_of(p)]
            if p.get("host_embed"):
                cmd.append("--host-embed")
            if p.get("peer") is not None:
                cmd += ["--peer-device", str(p["peer"])]
            if p.get("mtp"):                              # 12-17: MTP drafts where the plan says they pay
                cmd += ["--mtp", str(p["mtp"])]
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        log = server_log_path()
        os.makedirs(os.path.dirname(log), exist_ok=True)
        with open(log, "wb") as out:               # the model server's messages: why it stopped, if it does
            proc = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, creationflags=flags)
        self.served = {"ref": ref, "proc": proc, "port": self.serve_port, "started": time.time(), "notes": notes,
                       "log": log, "path": path}
        return {**self.serve_status(), "notes": notes}

    def stop_serve(self) -> None:
        s, self.served = self.served, None
        if s and s["proc"].poll() is None:
            s["proc"].terminate()
            try:
                s["proc"].wait(15)
            except subprocess.TimeoutExpired:
                s["proc"].kill()


def make_handler(app: App):
    with open(os.path.join(HERE, "index.html"), encoding="utf-8") as f:
        page = f.read().replace("__ATSE_TOKEN__", app.token).encode("utf-8")

    class H(http.server.BaseHTTPRequestHandler):
        server_version = "atse-local-app"

        def log_message(self, *a):
            pass

        def _local(self) -> bool:
            host = (self.headers.get("Host") or "").rsplit(":", 1)[0]
            return host in LOCAL_HOSTS

        def _json(self, obj, code: int = 200) -> None:
            b = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(b)

        def _authorised(self) -> bool:
            if not self._local():
                self._json({"error": "not a local request"}, 403)
                return False
            if not secrets.compare_digest(self.headers.get("X-ATSE-Token", ""), app.token):
                self._json({"error": "missing or wrong token"}, 403)
                return False
            return True

        def _body(self) -> dict:
            n = int(self.headers.get("Content-Length") or 0)
            if n > (1 << 28 if self.path == "/api/chat" else 1 << 22):      # a chat carries its pictures
                raise ValueError("request too large")
            return json.loads(self.rfile.read(n) or b"{}")

        def do_GET(self):  # noqa: N802
            if self.path in ("/", "/index.html"):
                if not self._local():
                    return self._json({"error": "not a local request"}, 403)
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(page)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'self' 'unsafe-inline'; "
                                 "script-src 'self' 'unsafe-inline'; connect-src 'self'; font-src 'self'; "
                                 "img-src 'self' data:")
                self.end_headers()
                self.wfile.write(page)
                return
            if self.path.startswith("/static/"):
                name = self.path[len("/static/"):]
                if name not in STATIC or not self._local():
                    return self._json({"error": "not found"}, 404)
                with open(os.path.join(HERE, "static", name), "rb") as f:
                    data = f.read()
                self.send_response(200)
                self.send_header("Content-Type", STATIC[name])
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "max-age=86400")
                self.end_headers()
                self.wfile.write(data)
                return
            if not self._authorised():
                return
            try:
                if self.path == "/api/doctor":
                    rep = hw.report()
                    from ..cli import best_device
                    backend, dev, free = best_device(rep)
                    return self._json({**rep, "run_on": {"backend": backend, "device": dev, "free_mib": free},
                                       "models_dir": store.models_dir()})
                if self.path == "/api/catalog":
                    return self._json({"models": K.rows(K.load(app.catalog_source))})
                if self.path == "/api/installed":
                    return self._json({"models": [{k: m.get(k) for k in ("name", "quant", "bytes", "kind", "source",
                                                                         "repo", "added", "title", "license")}
                                                  for m in store.installed()]})
                if self.path == "/api/jobs":
                    return self._json({"jobs": [j.view() for j in sorted(app.jobs.values(), key=lambda j: -j.started)]})
                if self.path == "/api/serve":
                    return self._json(app.serve_status())
                if self.path == "/api/settings":
                    return self._json(app.settings())
                if self.path == "/api/open":
                    return self._json(app.next_open())
            except Exception as e:  # noqa: BLE001
                return self._json({"error": str(e)}, 500)
            self._json({"error": "not found"}, 404)

        def do_POST(self):  # noqa: N802
            if not self._authorised():
                return
            try:
                b = self._body()
                if self.path == "/api/pull":
                    return self._json(app.pull(b["ref"]).view())
                if self.path == "/api/settings":
                    return self._json(app.set_settings(b))
                if self.path == "/api/open":
                    app.propose(str(b["ref"]))
                    if app.window is not None:             # bring the window forward (best effort)
                        try:
                            app.window.restore()
                            app.window.show()
                        except Exception:  # noqa: BLE001
                            pass
                    return self._json({"queued": True})
                if self.path == "/api/move-models":
                    return self._json(app.move_models(b.get("folder") or "").view())
                if self.path == "/api/rm":
                    s = app.served
                    gone = {os.path.dirname(m["path"]) for m in store._matching(b["ref"])}
                    if s and os.path.dirname(s.get("path") or "") in gone:
                        app.stop_serve()                    # the model server holds the file open
                    return self._json({"removed": store.remove(b["ref"])})
                if self.path == "/api/serve":
                    gm = b.get("gpu_mode") or None
                    try:
                        return self._json(app.serve(b["ref"], int(b.get("context") or 0), gpus=b.get("gpus") or None,
                                                    gpu_mode=gm if gm in (None, "auto", "single", "overflow") else None))
                    except ValueError as e:
                        return self._json({"error": str(e)}, 400)
                if self.path == "/api/serve/stop":
                    app.stop_serve()
                    return self._json({"running": False})
                if self.path == "/api/chat":
                    return self._chat(b)
            except (KeyError, ValueError, SystemExit) as e:
                return self._json({"error": str(e) or type(e).__name__}, 400)
            except Exception as e:  # noqa: BLE001
                return self._json({"error": f"{type(e).__name__}: {e}"}, 500)
            self._json({"error": "not found"}, 404)

        def _chat(self, b: dict) -> None:
            st = app.serve_status()
            if not st.get("ready"):
                return self._json({"error": "no model is loaded yet"}, 409)
            body = {"model": st["ref"], "messages": b["messages"], "stream": True,
                    "max_tokens": int(b.get("max_tokens") or 2048)}
            if b.get("thinking") is not None:
                body["chat_template_kwargs"] = {"enable_thinking": bool(b["thinking"])}
            if b.get("temperature") is not None:
                body["temperature"] = float(b["temperature"])
            req = urllib.request.Request(st["url"] + "/chat/completions", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            with _LOCAL.open(req, timeout=3600) as r:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                for line in r:                         # pass the SSE lines through as they arrive
                    self.wfile.write(line)
                    self.wfile.flush()

    return H


def make_server(app: App, port: int = 0) -> http.server.ThreadingHTTPServer:
    srv = LocalHTTPServer(("127.0.0.1", port), make_handler(app))
    srv.daemon_threads = True
    return srv


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="atse-local app", description=__doc__.split("\n\n")[0])
    ap.add_argument("--port", type=int, default=0, help="port of the app page (default: any free port)")
    ap.add_argument("--serve-port", type=int, default=8080, help="port of the model server it starts")
    ap.add_argument("--catalog", default=None)
    ap.add_argument("--browser", action="store_true", help="open in the web browser instead of an app window")
    ap.add_argument("--no-open", action="store_true",
                    help="only serve the app on http://127.0.0.1:<port> (no window, no browser): open the address in "
                         "any browser on this PC; Ctrl+C stops it")
    ap.add_argument("--open", default=None, help="propose a model (what an atse:// link does): the app asks first")
    a = ap.parse_args(argv)
    from .. import deeplink
    app = App(a.catalog, a.serve_port)
    if a.open:
        try:
            app.propose(a.open)
        except ValueError as e:
            print(f"--open ignored: {e}", file=sys.stderr)
    try:
        srv = make_server(app, a.port)
    except OSError as e:
        print(f"cannot use port {a.port} on 127.0.0.1: {e.strerror or e} (another program has it? pick another "
              f"--port, or leave it out for any free one)", file=sys.stderr)
        return 1
    url = f"http://127.0.0.1:{srv.server_address[1]}/"
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    deeplink.write_app_state(srv.server_address[1], app.token)     # later atse:// links come to this window
    print(f"ATSE Local: {url}", flush=True)
    try:
        if a.no_open:
            print("serving only (--no-open): open the address above in a browser on this PC; Ctrl+C stops it",
                  flush=True)
            while True:
                time.sleep(3600)
        if not a.browser:
            try:
                import webview  # pywebview: a native window
            except ImportError:
                a.browser = True
        if a.browser:
            import webbrowser
            webbrowser.open(url)
            while True:
                time.sleep(3600)
        else:
            set_app_id()
            app.window = webview.create_window("ATSE Local", url, width=1180, height=800, min_size=(760, 520))
            app.window.events.shown += lambda: set_window_icon("ATSE Local")
            # the window icon: Windows (WinForms) takes only an .ico, GTK / Qt a png
            webview.start(icon=icon_path("atse.ico" if os.name == "nt" else "atse-256.png"))
    except KeyboardInterrupt:
        pass
    finally:
        deeplink.clear_app_state(app.token)
        app.stop_serve()
        srv.shutdown()
    return 0


def icon_path(name: str) -> str:
    return os.path.join(HERE, "static", name)


def set_app_id() -> None:
    """Windows: the app's own taskbar identity, so it shows the ATSE icon and groups with the ATSE shortcut instead
    of Python's (best effort)."""
    if os.name != "nt":
        return
    try:
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("atse-ai.ATSELocal")
    except (AttributeError, OSError):
        pass


def set_window_icon(title: str) -> None:
    """Windows: the ATSE icon on the window and its taskbar button (pywebview's window takes the icon of
    pythonw.exe otherwise). Best effort."""
    if os.name != "nt":
        return
    try:
        import ctypes
        u = ctypes.windll.user32
        u.FindWindowW.restype = ctypes.c_void_p
        u.LoadImageW.restype = ctypes.c_void_p
        u.SendMessageW.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_size_t, ctypes.c_void_p]
        hwnd = u.FindWindowW(None, title)
        if not hwnd:
            return
        ico = icon_path("atse.ico")
        for which, size in ((1, 48), (0, 16)):                      # ICON_BIG, ICON_SMALL
            h = u.LoadImageW(None, ico, 1, size, size, 0x10)       # IMAGE_ICON, LR_LOADFROMFILE
            if h:
                u.SendMessageW(hwnd, 0x80, which, h)               # WM_SETICON
    except (AttributeError, OSError):
        pass


def server_log_path() -> str:
    return os.path.join(store.home(), "logs", "model-server.log")


def tail(path: str | None, n: int = 20) -> str:
    """The last lines of a log file ('' if none)."""
    try:
        with open(path, "rb") as f:
            f.seek(max(0, os.path.getsize(path) - 8192))
            return "\n".join(f.read().decode("utf-8", "replace").splitlines()[-n:])
    except (OSError, TypeError):
        return ""


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


if __name__ == "__main__":
    sys.exit(main())
