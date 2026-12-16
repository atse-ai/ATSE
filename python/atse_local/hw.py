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
    base = "index,name,memory.total,memory.free,compute_cap"
    # the PCIe fields first; an older driver that rejects a field gets the query without them (no link facts)
    for fields in (base + ",pcie.link.gen.max,pcie.link.width.current", base):
        try:
            r = subprocess.run([exe, f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, timeout=timeout)
        except (OSError, subprocess.TimeoutExpired):
            return []
        if r.returncode == 0:
            return parse_nvidia_smi(r.stdout)
    return []


# PCIe GB/s per lane by generation (after encoding overhead)
_LANE_GBS = {1: 0.25, 2: 0.5, 3: 0.985, 4: 1.97, 5: 3.94, 6: 7.88}


def parse_nvidia_smi(text: str) -> list[dict]:
    out = []
    for line in text.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            continue
        try:
            g = {"index": int(parts[0]), "name": parts[1], "vendor": "nvidia",
                 "vram_mib": int(float(parts[2])), "free_mib": int(float(parts[3])),
                 "compute_cap": parts[4] if len(parts) > 4 else None}
        except ValueError:
            continue
        # multi-GPU planning (2026-12-16): the link decides what a second card can take (a x1 slot moves ~1 GB/s)
        gen, width = (_int(parts[5]) if len(parts) > 5 else None), (_int(parts[6]) if len(parts) > 6 else None)
        g["pcie_gen"], g["pcie_width"] = gen, width
        g["link_gbs"] = round(_LANE_GBS[gen] * width, 1) if gen in _LANE_GBS and width else None
        out.append(g)
    return out


def _int(s: str) -> int | None:
    try:
        return int(float(s))
    except ValueError:
        return None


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
        pass
    total = None
    try:
        total = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") >> 20
    except (ValueError, OSError, AttributeError):
        pass
    if platform.system() == "Darwin":
        # macOS: no /proc; total from sysctl, free = free + inactive + speculative pages from vm_stat
        try:
            r = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, timeout=5)
            if r.returncode == 0:
                total = int(r.stdout.strip()) >> 20
        except (OSError, ValueError, subprocess.TimeoutExpired):
            pass
        try:
            r = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=5)
            if r.returncode == 0:
                return {"total_mib": total, "free_mib": parse_vm_stat(r.stdout)}
        except (OSError, subprocess.TimeoutExpired):
            pass
    return {"total_mib": total, "free_mib": None}


def parse_vm_stat(text: str) -> int | None:
    """Free MiB from macOS `vm_stat` output (free + inactive + speculative pages; page size from its first line)."""
    lines = text.strip().splitlines()
    if not lines:
        return None
    page = 4096
    head = lines[0]
    if "page size of" in head:
        try:
            page = int(head.split("page size of")[1].split()[0])
        except (IndexError, ValueError):
            pass
    pages = 0
    seen = False
    for line in lines[1:]:
        k, _, v = line.partition(":")
        if k.strip() in ("Pages free", "Pages inactive", "Pages speculative"):
            try:
                pages += int(v.strip().rstrip("."))
                seen = True
            except ValueError:
                pass
    return pages * page >> 20 if seen else None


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
