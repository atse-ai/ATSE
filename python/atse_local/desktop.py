"""The desktop app as a program of its own (12-18): `atse desktop install | remove | status`.

The package carries a native launcher (crates/atse-launcher, built by scripts/build_launcher.py and the release
workflow) in atse_local/app/bin/: ATSE.exe on Windows, atse-app on Linux and macOS. `install` puts it where people
look for programs:

  Windows   Start menu "ATSE Local" (and with --desktop-shortcut, one on the desktop) -> ATSE.exe, its icon;
            atse:// links -> ATSE.exe (HKCU, no administrator rights)
  Linux     ~/.local/share/applications/atse.desktop: the app menu entry with the icon, and the atse:// handler
  macOS     ~/Applications/ATSE.app (an app bundle: Info.plist, the launcher, atse.icns); atse:// links on macOS
            are not handled yet (they need Apple-event code in the launcher)

The launcher starts `python -m atse_local app` in this environment. The app still runs on localhost with a port for
anyone who prefers the browser: `atse app --port 8800 --browser`, or `--no-open` to only serve it.
"""
from __future__ import annotations

import os
import plistlib
import shutil
import subprocess
import sys

from . import __version__

HERE = os.path.dirname(os.path.abspath(__file__))
BIN = os.path.join(HERE, "app", "bin")
STATIC = os.path.join(HERE, "app", "static")
LINUX_DESKTOP = "atse.desktop"
SHORTCUT = "ATSE Local.lnk"
BUNDLE_ID = "ai.atse.local"


def launcher() -> str | None:
    """The launcher shipped in this package for this OS, or None (a source checkout before build_launcher.py)."""
    p = os.path.join(BIN, "ATSE.exe" if os.name == "nt" else "atse-app")
    return p if os.path.isfile(p) else None


def python_gui() -> str:
    """This environment's interpreter for a windowed program (pythonw.exe on Windows: no console)."""
    exe = sys.executable
    if os.name == "nt":
        w = os.path.join(os.path.dirname(exe), "pythonw.exe")
        if os.path.isfile(w):
            return w
    return exe


# ---------------------------------------------------------------------------------------------- Windows
def _win_shortcut(path: str, target: str, icon: str) -> None:
    """A .lnk through the Windows Script Host (no pywin32); paths go in as environment variables, never quoted into
    the script."""
    ps = ("$s=(New-Object -ComObject WScript.Shell).CreateShortcut($env:ATSE_LNK);$s.TargetPath=$env:ATSE_TARGET;"
          "$s.IconLocation=$env:ATSE_ICON;$s.Description='ATSE Local: run AI models on this PC';"
          "$s.WorkingDirectory=$env:USERPROFILE;$s.Save()")
    env = {**os.environ, "ATSE_LNK": path, "ATSE_TARGET": target, "ATSE_ICON": icon + ",0"}
    r = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", ps], env=env, capture_output=True,
                       text=True)
    if r.returncode != 0 or not os.path.isfile(path):
        raise SystemExit(f"could not create {path}: {r.stderr.strip()[-300:]}")


def _win_dirs() -> tuple[str, str]:
    """(Start menu Programs, Desktop) of this user."""
    appdata = os.environ.get("APPDATA") or os.path.join(os.path.expanduser("~"), "AppData", "Roaming")
    programs = os.path.join(appdata, "Microsoft", "Windows", "Start Menu", "Programs")
    desktop = os.path.join(os.environ.get("USERPROFILE") or os.path.expanduser("~"), "Desktop")
    return programs, desktop


# ---------------------------------------------------------------------------------------------- Linux
def _xdg_apps() -> str:
    base = os.environ.get("XDG_DATA_HOME") or os.path.join(os.path.expanduser("~"), ".local", "share")
    return os.path.join(base, "applications")


def linux_entry(exe: str) -> str:
    from .deeplink import _desktop_quote
    return ("[Desktop Entry]\nType=Application\nName=ATSE Local\nGenericName=Local AI models\n"
            "Comment=Download and run AI models on this PC\n"
            f"Exec={_desktop_quote(exe)} %u\nIcon={os.path.join(STATIC, 'atse-512.png')}\nTerminal=false\n"
            "Categories=Utility;Development;\nKeywords=AI;LLM;chat;model;\nStartupWMClass=ATSE Local\n"
            "MimeType=x-scheme-handler/atse;\n")


# ---------------------------------------------------------------------------------------------- macOS
def mac_bundle(dst_app: str, exe: str, python: str) -> str:
    """Write an .app bundle at dst_app: Contents/Info.plist, MacOS/ATSE (the launcher), Resources/atse.icns and
    atse-python.txt (this environment's python: a bundle in ~/Applications cannot find it by going up)."""
    c = os.path.join(dst_app, "Contents")
    tmp = dst_app + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    ct = os.path.join(tmp, "Contents")
    os.makedirs(os.path.join(ct, "MacOS"))
    os.makedirs(os.path.join(ct, "Resources"))
    shutil.copy2(exe, os.path.join(ct, "MacOS", "ATSE"))
    os.chmod(os.path.join(ct, "MacOS", "ATSE"), 0o755)
    shutil.copy2(os.path.join(STATIC, "atse.icns"), os.path.join(ct, "Resources", "atse.icns"))
    with open(os.path.join(ct, "Resources", "atse-python.txt"), "w", encoding="utf-8") as f:
        f.write(python + "\n")
    info = {"CFBundleName": "ATSE Local", "CFBundleDisplayName": "ATSE Local", "CFBundleIdentifier": BUNDLE_ID,
            "CFBundleExecutable": "ATSE", "CFBundleIconFile": "atse", "CFBundlePackageType": "APPL",
            "CFBundleShortVersionString": __version__, "CFBundleVersion": __version__,
            "LSMinimumSystemVersion": "11.0", "NSHighResolutionCapable": True,
            "LSApplicationCategoryType": "public.app-category.developer-tools"}
    with open(os.path.join(ct, "Info.plist"), "wb") as f:
        plistlib.dump(info, f)
    shutil.rmtree(dst_app, ignore_errors=True)
    os.replace(tmp, dst_app)
    return c


def _mac_app() -> str:
    return os.path.join(os.path.expanduser("~"), "Applications", "ATSE.app")


# ---------------------------------------------------------------------------------------------- commands
def install(desktop_shortcut: bool = False) -> list[str]:
    """Make the app a program of its own on this OS; returns what was done."""
    from . import deeplink
    exe = launcher()
    if exe is None:
        raise SystemExit("this ATSE has no desktop launcher (a source checkout: run scripts/build_launcher.py, or "
                         "install the release with the desktop app)")
    done = []
    if os.name == "nt":
        programs, desktop = _win_dirs()
        os.makedirs(programs, exist_ok=True)
        _win_shortcut(os.path.join(programs, SHORTCUT), exe, exe)
        done.append(f"Start menu: ATSE Local -> {exe}")
        if desktop_shortcut and os.path.isdir(desktop):
            _win_shortcut(os.path.join(desktop, SHORTCUT), exe, exe)
            done.append("desktop shortcut: ATSE Local")
        done.append(deeplink.install())
    elif sys.platform == "darwin":
        app = _mac_app()
        os.makedirs(os.path.dirname(app), exist_ok=True)
        mac_bundle(app, exe, sys.executable)
        done.append(f"app: {app} (Launchpad / Finder > Applications > ATSE Local)")
        done.append("atse:// links: not on macOS yet")
    else:
        os.chmod(exe, 0o755)
        d = _xdg_apps()
        os.makedirs(d, exist_ok=True)
        path = os.path.join(d, LINUX_DESKTOP)
        with open(path, "w", encoding="utf-8") as f:
            f.write(linux_entry(exe))
        old = os.path.join(d, deeplink.DESKTOP)          # the link-only handler of `atse link install`
        if os.path.isfile(old):
            os.remove(old)
        done.append(f"app menu: ATSE Local ({path})")
        if shutil.which("xdg-mime"):
            r = subprocess.run(["xdg-mime", "default", LINUX_DESKTOP, "x-scheme-handler/atse"], capture_output=True)
            done.append("atse:// links -> ATSE Local" if r.returncode == 0 else "xdg-mime failed: links not set")
        if shutil.which("update-desktop-database"):
            subprocess.run(["update-desktop-database", d], capture_output=True)
    return done


def remove() -> list[str]:
    from . import deeplink
    done = []
    if os.name == "nt":
        for d in _win_dirs():
            p = os.path.join(d, SHORTCUT)
            if os.path.isfile(p):
                os.remove(p)
                done.append(f"removed {p}")
        done.append(deeplink.remove())
    elif sys.platform == "darwin":
        if os.path.isdir(_mac_app()):
            shutil.rmtree(_mac_app())
            done.append(f"removed {_mac_app()}")
    else:
        p = os.path.join(_xdg_apps(), LINUX_DESKTOP)
        if os.path.isfile(p):
            os.remove(p)
            done.append(f"removed {p}")
        done.append(deeplink.remove())
    return done or ["nothing to remove"]


def status() -> list[str]:
    from . import deeplink
    exe = launcher()
    out = [f"launcher: {exe or 'not in this package'}"]
    if os.name == "nt":
        out += [f"{'present' if os.path.isfile(os.path.join(d, SHORTCUT)) else 'missing'}: {os.path.join(d, SHORTCUT)}"
                for d in _win_dirs()]
    elif sys.platform == "darwin":
        out.append(f"{'present' if os.path.isdir(_mac_app()) else 'missing'}: {_mac_app()}")
    else:
        p = os.path.join(_xdg_apps(), LINUX_DESKTOP)
        out.append(f"{'present' if os.path.isfile(p) else 'missing'}: {p}")
    out.append(f"atse:// links: {deeplink.status()}")
    out.append("in the browser instead: atse app --port 8800 --browser (or --no-open to only serve it)")
    return out
