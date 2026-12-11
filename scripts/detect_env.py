"""Detect the ATSE development / runtime environment and report capabilities.

Standard library only. Usage:  python scripts/detect_env.py [--json]

Nothing here is assumed: each tool is probed, and anything not found is
reported as missing. GPU *execution* is only reported as verified if the
CUDA probe built from cuda/ has run its self-test successfully.
"""
from __future__ import annotations

import glob
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def run(cmd: list[str], timeout: int = 30) -> str | None:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return (p.stdout + p.stderr).strip() if p.returncode == 0 else None


def find(name: str, extra: list[str] = ()) -> str | None:
    hit = shutil.which(name)
    if hit:
        return hit
    for pattern in extra:
        matches = sorted(glob.glob(pattern))
        if matches:
            return matches[-1]
    return None


def first_line(s: str | None) -> str | None:
    return s.splitlines()[0] if s else None


def detect() -> dict:
    home = Path.home()
    r: dict = {"os": platform.platform(), "machine": platform.machine(),
               "cpu": platform.processor(), "logical_cpus": os.cpu_count()}

    try:  # Total RAM without third-party packages.
        if sys.platform == "win32":
            import ctypes

            class MS(ctypes.Structure):
                _fields_ = [("len", ctypes.c_ulong), ("load", ctypes.c_ulong)] + \
                           [(n, ctypes.c_ulonglong) for n in
                            ("total", "avail", "tpage", "apage", "tvirt", "avirt", "aext")]
            m = MS(); m.len = ctypes.sizeof(MS)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            r["ram_gib"] = round(m.total / 2**30, 1)
        else:
            r["ram_gib"] = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1)
    except Exception:  # noqa: BLE001 - best effort
        r["ram_gib"] = None

    r["python"] = f"{platform.python_version()} ({platform.architecture()[0]})"
    cargo = find("cargo", [str(home / ".cargo/bin/cargo*")])
    rustc = find("rustc", [str(home / ".cargo/bin/rustc*")])
    r["rustc"] = first_line(run([rustc, "--version"])) if rustc else None
    r["cargo"] = first_line(run([cargo, "--version"])) if cargo else None
    r["cmake"] = first_line(run(["cmake", "--version"])) if shutil.which("cmake") else None
    venv_bin = REPO / ".venv" / ("Scripts" if sys.platform == "win32" else "bin")
    maturin = find("maturin", [str(venv_bin / "maturin*")])
    r["maturin"] = first_line(run([maturin, "--version"])) if maturin else None

    if sys.platform == "win32":
        vswhere = os.path.expandvars(r"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe")
        out = run([vswhere, "-all", "-products", "*", "-requires",
                   "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                   "-format", "json"]) if os.path.exists(vswhere) else None
        r["msvc"] = [f'{v["displayName"]} {v["installationVersion"]}' for v in json.loads(out)] if out else []
    else:
        r["cxx"] = first_line(run(["c++", "--version"]))

    smi = shutil.which("nvidia-smi")
    gpus = []
    if smi:
        out = run([smi, "--query-gpu=index,name,driver_version,memory.total,compute_cap",
                   "--format=csv,noheader,nounits"])
        for line in (out or "").splitlines():
            idx, name, drv, mem, cc = [x.strip() for x in line.split(",")]
            gpus.append({"index": int(idx), "name": name, "driver": drv,
                         "vram_mib": int(mem), "compute_capability": cc})
    r["gpus"] = gpus

    toolkits = []
    roots = [os.environ.get("CUDA_PATH", "")]
    roots += glob.glob(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v*") + glob.glob("/usr/local/cuda*")
    for root in sorted({x for x in roots if x}):
        nvcc = Path(root, "bin", "nvcc.exe" if sys.platform == "win32" else "nvcc")
        if not nvcc.exists():
            continue
        ver = run([str(nvcc), "--version"])
        archs = run([str(nvcc), "--list-gpu-arch"]) or ""
        m = re.search(r"release ([\d.]+)", ver or "")
        toolkits.append({"path": root, "version": m.group(1) if m else None,
                         "archs": sorted({int(a.split("_")[1]) for a in archs.split()}, key=int)})
    r["cuda_toolkits"] = toolkits

    # Which toolkits can target each GPU natively?
    for g in gpus:
        major, minor = g["compute_capability"].split(".")
        cc = int(major) * 10 + int(minor)
        g["native_toolkits"] = [t["version"] for t in toolkits if cc in t["archs"]]

    probe = next(iter(glob.glob(str(REPO / "cuda/build/atse_cuda_probe*"))), None)
    if probe and not probe.endswith((".ilk", ".pdb")):
        out = run([probe, "--selftest"], timeout=120)
        r["atse_cuda_selftest"] = "PASS" if out and "FAIL" not in out else "FAIL or not runnable"
        r["atse_cuda_probe_output"] = out
    else:
        r["atse_cuda_selftest"] = "not built (run scripts/build_cuda.ps1)"
    return r


def report(r: dict) -> str:
    ok = lambda v: v if v else "NOT FOUND"  # noqa: E731
    lines = [
        f"OS            : {r['os']} ({r['machine']})",
        f"CPU           : {r['cpu']}, {r['logical_cpus']} logical",
        f"RAM           : {r['ram_gib']} GiB",
        f"Python        : {r['python']}",
        f"rustc / cargo : {ok(r['rustc'])} / {ok(r['cargo'])}",
        f"CMake         : {ok(r['cmake'])}",
        f"maturin       : {ok(r['maturin'])}",
    ]
    if "msvc" in r:
        lines.append(f"MSVC          : {', '.join(r['msvc']) or 'NOT FOUND'}")
    for t in r["cuda_toolkits"]:
        lines.append(f"CUDA toolkit  : {t['version']} at {t['path']} (sm {min(t['archs'])}..{max(t['archs'])})")
    if not r["cuda_toolkits"]:
        lines.append("CUDA toolkit  : NOT FOUND -> CPU-only build")
    for g in r["gpus"]:
        native = ", ".join(g["native_toolkits"]) or "none installed -> GPU unsupported by local toolkits"
        lines.append(f"GPU {g['index']}         : {g['name']}, {g['vram_mib']} MiB, cc {g['compute_capability']}, "
                     f"driver {g['driver']}; native toolkits: {native}")
    if not r["gpus"]:
        lines.append("GPU           : no NVIDIA GPU detected")
    lines.append(f"ATSE CUDA test: {r['atse_cuda_selftest']}")
    lines.append("")
    lines.append("Capabilities:")
    lines.append(f"  Rust core build      : {'yes' if r['cargo'] else 'NO (install rustup)'}")
    lines.append(f"  CUDA backend build   : {'yes' if r['cuda_toolkits'] and (r.get('msvc') or r.get('cxx')) else 'no'}")
    lines.append(f"  GPU execution        : {'verified' if r['atse_cuda_selftest'] == 'PASS' else 'unverified'}")
    lines.append(f"  Python bindings      : {'ready' if r['maturin'] else 'needs `pip install maturin` (Phase 2)'}")
    return "\n".join(lines)


if __name__ == "__main__":
    info = detect()
    print(json.dumps(info, indent=2) if "--json" in sys.argv else report(info))
