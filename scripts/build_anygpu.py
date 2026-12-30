"""12-24: build the any-GPU engine (portable/: AMD, Intel, Apple, older NVIDIA cards) for this OS and put it in the
package: python/atse/lib/atse-anygpu(.exe), where atse.anygpu.find() looks first. The release workflow runs it before
the wheel build; a source tree does not need it (the program is also found in portable/target/release).
    python scripts/build_anygpu.py
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def main() -> int:
    subprocess.run(["cargo", "build", "--release", "--locked", "--manifest-path", os.path.join(ROOT, "portable", "Cargo.toml")],
                   check=True)
    exe = "atse-anygpu.exe" if os.name == "nt" else "atse-anygpu"
    dst = os.path.join(ROOT, "python", "atse", "lib", exe)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy2(os.path.join(ROOT, "portable", "target", "release", exe), dst)
    if os.name != "nt":
        os.chmod(dst, 0o755)
        if shutil.which("strip"):                    # debug symbols
            subprocess.run(["strip", dst], check=False)
    subprocess.run([dst, "help"], check=True, stdout=subprocess.DEVNULL)
    print(f"{dst} ({os.path.getsize(dst):,} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
