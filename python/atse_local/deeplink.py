"""`atse://` links (12-18): a web page (a Hugging Face model page's "Use this model" button, a model card) opens the
ATSE app on a model.

  atse://open?model=atse-ai/qwen3.6-35b-a3b-atse[&file=quality]      also atse://pull?... (same meaning)
  atse://open?model=qwen3.6-35b-a3b:quality                           a catalog name works too

A link only *proposes*: the app shows what it would download (repo, file, size) and waits for the user to say yes;
nothing is downloaded or run by the link itself. The model reference is checked as strictly as on the command line
(hub.parse_repo / store.parse_ref); anything else in the link is ignored.

  atse link install | remove | status     register the atse:// scheme for this user (Windows: HKCU registry;
                                          Linux: a .desktop handler + xdg-mime). macOS needs an app bundle to
                                          receive links: not available yet (says so, never fails silently).
  atse open-url <link>                    what the OS runs for a link: hands it to the running app (the address and
                                          token in ~/.atse/app.json, written by the app while it runs), else starts
                                          the app with --open <model>.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request

from . import store

SCHEME = "atse"
MAX_LEN = 512
ACTIONS = ("open", "pull")
DESKTOP = "atse-url-handler.desktop"


def parse(url: str) -> str:
    """An atse:// link -> the model reference to propose (raises ValueError for anything not understood)."""
    from . import hub
    u = (url or "").strip()
    if len(u) > MAX_LEN:
        raise ValueError("link too long")
    p = urllib.parse.urlsplit(u)
    if p.scheme.lower() != SCHEME:
        raise ValueError(f"not an {SCHEME}:// link")
    action = (p.netloc or p.path.strip("/")).lower()        # atse://open?.. (netloc) or atse:open?.. (path)
    if action not in ACTIONS:
        raise ValueError(f"unknown action {action!r} (open)")
    q = urllib.parse.parse_qs(p.query, max_num_fields=8)
    model = (q.get("model") or [""])[0].strip()
    file = (q.get("file") or q.get("quant") or [""])[0].strip()
    if not model:
        raise ValueError("the link names no model (?model=user/repo)")
    if ":" in model and file:
        raise ValueError("give the file either in the model (repo:file) or as file=, not both")
    ref = f"{model}:{file}" if file else model
    if os.path.exists(ref):
        raise ValueError("a link cannot name a local file")
    if hub.parse_repo(ref) is None:
        store.parse_ref(ref)                                 # a catalog name, checked; raises ValueError if bad
    return ref


# ---------------------------------------------------------------------------------------------- registration
def _python_gui() -> str:
    """The interpreter for the handler: pythonw.exe on Windows (no console window flashes), else this one."""
    exe = sys.executable
    if os.name == "nt":
        w = os.path.join(os.path.dirname(exe), "pythonw.exe")
        if os.path.isfile(w):
            return w
    return exe


def command() -> list[str]:
    """What the OS runs for a link (the link is added after it): the desktop launcher when the package has one
    (ATSE.exe / atse-app: it maps an atse: argument to open-url), else python -m atse_local open-url."""
    from .desktop import launcher
    exe = launcher()
    return [exe] if exe else [_python_gui(), "-m", "atse_local", "open-url"]


def _win_key():
    import winreg
    return winreg, r"Software\Classes\atse"


def status() -> str:
    if os.name == "nt":
        winreg, key = _win_key()
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, key + r"\shell\open\command") as k:
                return f"registered: {winreg.QueryValueEx(k, '')[0]}"
        except OSError:
            return "not registered (atse link install)"
    if sys.platform == "darwin":
        return "not available on macOS yet (it needs an app bundle); use `atse pull <user>/<repo>`"
    for name in ("atse.desktop", DESKTOP):          # the app's menu entry (atse desktop install) handles links too
        path = os.path.join(_xdg_apps(), name)
        if os.path.isfile(path) and "x-scheme-handler/atse" in open(path, encoding="utf-8").read():
            return f"registered: {path}"
    return "not registered (atse link install)"


def _xdg_apps() -> str:
    base = os.environ.get("XDG_DATA_HOME") or os.path.join(os.path.expanduser("~"), ".local", "share")
    return os.path.join(base, "applications")


def install() -> str:
    """Register atse:// for this user (no administrator rights needed); returns what was done."""
    cmd = command()
    if os.name == "nt":
        winreg, key = _win_key()
        line = " ".join(f'"{c}"' if " " in c or c.endswith(".exe") else c for c in cmd) + ' "%1"'
        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, key) as k:
            winreg.SetValueEx(k, "", 0, winreg.REG_SZ, "URL:ATSE")
            winreg.SetValueEx(k, "URL Protocol", 0, winreg.REG_SZ, "")
        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, key + r"\shell\open\command") as k:
            winreg.SetValueEx(k, "", 0, winreg.REG_SZ, line)
        return f"atse:// links now open ATSE ({line})"
    if sys.platform == "darwin":
        raise SystemExit("atse:// links are not available on macOS yet (they need an app bundle); "
                         "use `atse pull <user>/<repo>` instead")
    d = _xdg_apps()
    os.makedirs(d, exist_ok=True)
    exec_line = " ".join(_desktop_quote(c) for c in cmd) + " %u"
    body = ("[Desktop Entry]\nType=Application\nName=ATSE link handler\nNoDisplay=true\nTerminal=false\n"
            f"Exec={exec_line}\nMimeType=x-scheme-handler/{SCHEME};\n")
    path = os.path.join(d, DESKTOP)
    with open(path, "w", encoding="utf-8") as f:
        f.write(body)
    done = [f"wrote {path}"]
    if shutil.which("xdg-mime"):
        r = subprocess.run(["xdg-mime", "default", DESKTOP, f"x-scheme-handler/{SCHEME}"], capture_output=True)
        done.append("xdg-mime: default handler set" if r.returncode == 0 else "xdg-mime failed: set the handler by hand")
    else:
        done.append("xdg-mime not found: your desktop may need a log out / in to see the handler")
    if shutil.which("update-desktop-database"):
        subprocess.run(["update-desktop-database", d], capture_output=True)
    return "; ".join(done)


def _desktop_quote(s: str) -> str:
    """Quote an argument for a .desktop Exec line (spec: double quotes; \\ " ` $ escaped)."""
    if not any(c in s for c in ' \t\n"\'\\><~|&;$*?#()`'):
        return s
    return '"' + "".join("\\" + c if c in '"`$\\' else c for c in s) + '"'


def remove() -> str:
    if os.name == "nt":
        winreg, key = _win_key()
        for sub in (r"\shell\open\command", r"\shell\open", r"\shell", ""):
            try:
                winreg.DeleteKey(winreg.HKEY_CURRENT_USER, key + sub)
            except OSError:
                pass
        return "atse:// links unregistered"
    if sys.platform == "darwin":
        return "nothing to remove on macOS"
    path = os.path.join(_xdg_apps(), DESKTOP)
    if os.path.isfile(path):
        os.remove(path)
        return f"removed {path}"
    return "not registered"


# ---------------------------------------------------------------------------------------------- handing a link over
def app_state_path() -> str:
    return os.path.join(store.home(), "app.json")


def write_app_state(port: int, token: str) -> None:
    """Called by the app while it runs: where a later `atse open-url` finds it. Readable by this user only."""
    p = app_state_path()
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = p + ".tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump({"port": port, "token": token, "pid": os.getpid()}, f)
    os.replace(tmp, p)


def clear_app_state(token: str) -> None:
    try:
        with open(app_state_path(), encoding="utf-8") as f:
            mine = json.load(f).get("token") == token
        if mine:                                  # closed first: Windows cannot delete an open file
            os.remove(app_state_path())
    except (OSError, ValueError):
        pass


def _send_to_running_app(ref: str) -> bool:
    try:
        with open(app_state_path(), encoding="utf-8") as f:
            st = json.load(f)
        port, token = int(st["port"]), str(st["token"])
    except (OSError, ValueError, KeyError, TypeError):
        return False
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(f"http://127.0.0.1:{port}/api/open", data=json.dumps({"ref": ref}).encode(),
                                 headers={"Content-Type": "application/json", "X-ATSE-Token": token})
    try:
        with opener.open(req, timeout=5) as r:
            return r.status == 200
    except (urllib.error.URLError, OSError):
        return False


def open_url(url: str) -> int:
    """What the OS runs for an atse:// link."""
    try:
        ref = parse(url)
    except ValueError as e:
        print(f"atse: ignored link ({e})", file=sys.stderr)
        return 2
    if _send_to_running_app(ref):
        return 0
    flags = {}
    if os.name == "nt":
        flags["creationflags"] = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        flags["start_new_session"] = True
    subprocess.Popen([_python_gui(), "-m", "atse_local", "app", "--open", ref], stdin=subprocess.DEVNULL,
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **flags)
    return 0
