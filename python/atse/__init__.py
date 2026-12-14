"""ATSE — Adaptive Tensor Storage & Execution.

>>> import atse
>>> model = atse.load("model.atse")
>>> print(model.info())
>>> model.verify()
>>> model.benchmark()
"""
import os as _os


def _use_bundled_cuda() -> None:
    """Release wheels ship the CUDA engine as atse/lib/atse_cuda.dll (libatse_cuda.so) and take cuBLAS from NVIDIA's
    nvidia-cublas package (the `cuda` extra): point the engine at both. A source build (cuda/build) or an explicit
    $ATSE_CUDA_LIB is left alone."""
    lib = _os.path.join(_os.path.dirname(__file__), "lib", "atse_cuda.dll" if _os.name == "nt" else "libatse_cuda.so")
    if _os.environ.get("ATSE_CUDA_LIB") or not _os.path.exists(lib):
        return
    _os.environ["ATSE_CUDA_LIB"] = lib
    import ctypes
    import glob
    import importlib.util
    try:
        spec = importlib.util.find_spec("nvidia")
        roots = list(spec.submodule_search_locations or []) if spec else []
    except Exception:  # noqa: BLE001 - no nvidia packages: cuBLAS from the system / CUDA toolkit instead
        roots = []
    # NVIDIA's wheels: nvidia/cu13/bin/x86_64/cublas64_13.dll (CUDA 13, Windows), nvidia/cu13/lib/libcublas.so.13,
    # older nvidia/cublas/{bin,lib}: found by name, then loaded by full path before the engine needs them
    names = ("cublasLt64_*.dll", "cublas64_*.dll") if _os.name == "nt" else ("libcublasLt.so.*", "libcublas.so.*")
    for pat in names:
        hits = sorted(f for r in roots for f in glob.glob(_os.path.join(r, "**", pat), recursive=True))
        if not hits:
            return
        if _os.name == "nt":
            d = _os.path.dirname(hits[0])
            _os.environ["PATH"] = d + _os.pathsep + _os.environ.get("PATH", "")
            ctypes.WinDLL(hits[0])
        else:
            ctypes.CDLL(hits[0], mode=ctypes.RTLD_GLOBAL)


_use_bundled_cuda()

from . import _atse  # noqa: E402
from .model import (AtseError, CorruptFileError, Model, ModelInfo, Writer, convert, export_safetensors,
                    load, save)

__version__ = _atse.__version__
FORMAT_VERSION = _atse.FORMAT_VERSION

__all__ = [
    "AtseError", "CorruptFileError", "Model", "ModelInfo", "Writer", "convert", "export_safetensors",
    "load", "save",
    "FORMAT_VERSION", "__version__",
]
