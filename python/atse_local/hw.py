"""What this machine has: GPUs (name, VRAM total/free), system RAM, the engine backends that load.

GPU facts come from `nvidia-smi` (a query only; nothing is loaded on the GPU). Other vendors are listed by the
any-GPU (wgpu) engine when it is installed; without either, the CPU backend is used.
"""
from __future__ import annotations

import ctypes
import os
import platform
import shutil
import subprocess


def nvidia_gpus(timeout: float = 10.0) -> list[dict]:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return []
    try:
        r = subprocess.run([exe, "--query-gpu=index,name,memory.total,memory.free,compute_cap",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired):
        return []
    return parse_nvidia_smi(r.stdout) if r.returncode == 0 else []


def parse_nvidia_smi(text: str) -> list[dict]:
    out = []
    for line in text.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            continue
        try:
            out.append({"index": int(parts[0]), "name": parts[1], "vendor": "nvidia",
                        "vram_mib": int(float(parts[2])), "free_mib": int(float(parts[3])),
                        "compute_cap": parts[4] if len(parts) > 4 else None})
        except ValueError:
            continue
    return out


def ram_mib() -> dict:
    """{"total_mib", "free_mib"} of system RAM (None when unknown)."""
    if platform.system() == "Windows":
        class MS(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        m = MS()
        m.dwLength = ctypes.sizeof(MS)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
            return {"total_mib": m.ullTotalPhys >> 20, "free_mib": m.ullAvailPhys >> 20}
        return {"total_mib": None, "free_mib": None}
    try:
        info = {}
        with open("/proc/meminfo", encoding="ascii") as f:
            for line in f:
                k, _, v = line.partition(":")
                info[k] = int(v.split()[0]) >> 10
        return {"total_mib": info.get("MemTotal"), "free_mib": info.get("MemAvailable")}
    except OSError:
        try:
            pages, size = os.sysconf("SC_PHYS_PAGES"), os.sysconf("SC_PAGE_SIZE")
            return {"total_mib": pages * size >> 20, "free_mib": None}
        except (ValueError, OSError, AttributeError):
            return {"total_mib": None, "free_mib": None}


def backends() -> dict:
    """Which engines import (no model is loaded): cuda (native ATSE CUDA engine), portable (any-GPU wgpu), cpu."""
    out = {"cuda": False, "portable": False, "cpu": False}
    try:
        from atse import _atse  # noqa: F401
        out["cpu"] = True
        # built with the CUDA engine (whether a GPU is present comes from nvidia_gpus(); CUDA is not initialised here)
        out["cuda"] = hasattr(_atse, "cuda_devices")
    except Exception:  # noqa: BLE001 - a missing or broken build is reported, not raised
        pass
    out["portable"] = shutil.which("atse-anygpu") is not None    # the any-GPU (wgpu) engine binary
    return out


def cpu() -> dict:
    """CPU facts for the MoE expert kernels (X5: experts that do not fit in VRAM run on the CPU from system RAM)."""
    out = {"logical_cpus": os.cpu_count(), "name": platform.processor() or None}
    try:
        from atse import _atse
        f = getattr(_atse, "cpu_features", None)
        if f:
            out.update({k: (v == "true" if v in ("true", "false") else int(v) if v.isdigit() else v)
                        for k, v in f().items()})
    except Exception:  # noqa: BLE001 - reported as unknown
        pass
    return out


def report() -> dict:
    return {"os": f"{platform.system()} {platform.release()}", "machine": platform.machine(),
            "python": platform.python_version(), "gpus": nvidia_gpus(), "ram": ram_mib(), "cpu": cpu(),
            "backends": backends()}
