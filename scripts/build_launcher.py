"""12-18: build the desktop launcher (crates/atse-launcher) for this OS and put it in the package:
python/atse_local/app/bin/ATSE.exe (Windows) or atse-app (Linux / macOS). The release workflow runs it before the
wheel build; `atse desktop install` then places it (Start menu / app menu / ~/Applications/ATSE.app).
    python scripts/build_launcher.py [--target-dir DIR]
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-dir", default=None, help="cargo target folder (default: the workspace's)")
    a = ap.parse_args()
    cmd = ["cargo", "build", "--release", "-p", "atse-launcher"]
    if a.target_dir:
        cmd += ["--target-dir", a.target_dir]
    subprocess.run(cmd, cwd=ROOT, check=True)
    exe = "atse-app.exe" if os.name == "nt" else "atse-app"
    src = os.path.join(a.target_dir or os.path.join(ROOT, "target"), "release", exe)
    dst_dir = os.path.join(ROOT, "python", "atse_local", "app", "bin")
    os.makedirs(dst_dir, exist_ok=True)
    dst = os.path.join(dst_dir, "ATSE.exe" if os.name == "nt" else "atse-app")
    shutil.copy2(src, dst)
    if os.name != "nt":
        os.chmod(dst, 0o755)
        if shutil.which("strip"):                    # debug symbols: 4.5 MB -> under 1 MB
            subprocess.run(["strip", dst], check=False)
    print(f"{dst} ({os.path.getsize(dst):,} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
