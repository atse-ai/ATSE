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


# The CUDA engine is built for Turing (compute capability 7.5: GTX 16, RTX 20) and newer.
MIN_CUDA_CAP = 7.5


def cuda_ok(g: dict) -> bool:
    """Whether the CUDA engine runs on this NVIDIA card (an unknown capability is not refused)."""
    try:
        return float(g.get("compute_cap") or MIN_CUDA_CAP) >= MIN_CUDA_CAP
    except ValueError:                       # "[N/A]" from some drivers
        return True


def _windows_vram() -> dict[str, int]:
    """Dedicated memory in MiB by adapter name, from the display drivers' registry entries."""
    import winreg
    out: dict[str, int] = {}
    root = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, root) as k:
            subs = [winreg.EnumKey(k, i) for i in range(winreg.QueryInfoKey(k)[0])]
    except OSError:
        return out
    for sub in subs:
        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, root + "\\" + sub) as k:
                name = winreg.QueryValueEx(k, "DriverDesc")[0]
                size = winreg.QueryValueEx(k, "HardwareInformation.qwMemorySize")[0]
        except OSError:                      # no such value, or a key only administrators read
            continue
        if isinstance(size, int):
            out[name] = max(out.get(name, 0), size >> 20)
    return out


def _linux_vram() -> list[int]:
    """Dedicated memory in MiB of the AMD cards (the amdgpu driver reports it), largest first."""
    import glob
    out = []
    for f in glob.glob("/sys/class/drm/card*/device/mem_info_vram_total"):
        try:
            with open(f, encoding="ascii") as h:
                out.append(int(h.read()) >> 20)
        except (OSError, ValueError):
            pass
    return sorted(out, reverse=True)


def portable_gpus(ram: dict, adapters: list[dict] | None = None, vram: dict[str, int] | None = None) -> list[dict]:
    """The adapters of the any-GPU engine as GPU entries like nvidia_gpus()'s, with "engine": "portable". The graphics
    APIs do not say how much memory is free, so `free_mib` is an estimate: a card of its own keeps 1 GiB for the
    desktop; graphics inside the processor (and Apple's) share the system RAM and may take half of what is free."""
    if adapters is None:
        from atse import anygpu
        adapters = anygpu.devices()
    system = platform.system()
    if vram is None:
        vram = _windows_vram() if system == "Windows" else {}
    amd = _linux_vram() if system == "Linux" and any(a["kind"] == "DiscreteGpu" for a in adapters) else []
    out, names = [], {}
    for a in adapters:
        # not software drawing, nor the same card through a second API (two equal cards have the same API)
        if a["kind"] == "Cpu" or names.setdefault(a["name"], a["backend"]) != a["backend"]:
            continue
        low = a["name"].lower()
        vendor = next((v for v, keys in (("nvidia", ("nvidia", "geforce", "quadro")), ("amd", ("amd", "radeon")),
                                         ("intel", ("intel",)), ("apple", ("apple",))) if any(k in low for k in keys)), None)
        shared = a["kind"] == "IntegratedGpu"
        if shared:
            total = ram.get("total_mib")
            free = ram["free_mib"] // 2 if ram.get("free_mib") else None
        else:
            total = vram.get(a["name"]) or (amd.pop(0) if amd and vendor == "amd" else None)
            free = max(0, total - 1024) if total else None
        out.append({"index": a["index"], "name": a["name"], "vendor": vendor, "vram_mib": total, "free_mib": free,
                    "compute_cap": None, "link_gbs": None, "engine": "portable", "api": a["backend"], "shared": shared})
    return out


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
    try:
        from atse import anygpu
        out["portable"] = anygpu.find() is not None      # the any-GPU (wgpu) engine program
    except Exception:  # noqa: BLE001 - as above
        pass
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
    """The machine. `gpus` are the NVIDIA cards the CUDA engine runs on; without one, the cards of the any-GPU engine
    (AMD, Intel, Apple, older NVIDIA). $ATSE_BACKEND=portable picks the any-GPU engine on a machine that has both."""
    ram, back = ram_mib(), backends()
    gpus = [] if os.environ.get("ATSE_BACKEND", "").strip().lower() == "portable" else [g for g in nvidia_gpus() if cuda_ok(g)]
    if not (gpus and back["cuda"]) and back["portable"]:
        gpus, back["cuda"] = portable_gpus(ram), False
    return {"os": f"{platform.system()} {platform.release()}", "machine": platform.machine(),
            "python": platform.python_version(), "gpus": gpus, "ram": ram, "cpu": cpu(), "backends": back}
