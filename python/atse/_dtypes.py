"""Mapping between ATSE dtype names and NumPy / PyTorch dtypes."""
from __future__ import annotations

import numpy as np

try:  # Optional: real bfloat16 / float8 support in NumPy.
    import ml_dtypes as _mld
except ImportError:  # pragma: no cover - depends on environment
    _mld = None

ATSE_DTYPES = (
    "bool", "u8", "i8", "u16", "i16", "u32", "i32", "u64", "i64",
    "f16", "bf16", "f32", "f64", "f8_e4m3", "f8_e5m2",
)

_NUMPY = {
    "bool": np.bool_, "u8": np.uint8, "i8": np.int8, "u16": np.uint16, "i16": np.int16,
    "u32": np.uint32, "i32": np.int32, "u64": np.uint64, "i64": np.int64,
    "f16": np.float16, "f32": np.float32, "f64": np.float64,
}
if _mld is not None:
    _NUMPY.update({"bf16": _mld.bfloat16, "f8_e4m3": _mld.float8_e4m3fn, "f8_e5m2": _mld.float8_e5m2})

# Same-width integer stand-ins for types NumPy lacks natively.
_NUMPY_BITS = {"bf16": np.uint16, "f8_e4m3": np.uint8, "f8_e5m2": np.uint8}


def numpy_dtype(name: str, allow_bits: bool = False):
    """NumPy dtype for an ATSE dtype. With ``allow_bits``, bf16/f8 map to the
    same-width unsigned integer (bit pattern) when ml_dtypes is unavailable."""
    if name in _NUMPY:
        return np.dtype(_NUMPY[name])
    if allow_bits and name in _NUMPY_BITS:
        return np.dtype(_NUMPY_BITS[name])
    raise TypeError(
        f"NumPy has no native '{name}' dtype; install `ml_dtypes`, use framework='torch', "
        "or pass bits=True to get the raw bit pattern"
    )


def from_numpy(dtype) -> str:
    dt = np.dtype(dtype)
    for name, t in _NUMPY.items():
        if np.dtype(t) == dt:
            return name
    raise TypeError(f"unsupported NumPy dtype {dt}")


def torch_dtype(name: str):
    import torch

    table = {
        "bool": torch.bool, "u8": torch.uint8, "i8": torch.int8, "i16": torch.int16,
        "i32": torch.int32, "i64": torch.int64, "f16": torch.float16, "bf16": torch.bfloat16,
        "f32": torch.float32, "f64": torch.float64,
    }
    for atse_name, attr in (("u16", "uint16"), ("u32", "uint32"), ("u64", "uint64"),
                            ("f8_e4m3", "float8_e4m3fn"), ("f8_e5m2", "float8_e5m2")):
        if hasattr(torch, attr):
            table[atse_name] = getattr(torch, attr)
    if name not in table:
        raise TypeError(f"this PyTorch build has no dtype for '{name}'")
    return table[name]


def from_torch(dtype) -> str:
    for name in ATSE_DTYPES:
        try:
            if torch_dtype(name) == dtype:
                return name
        except TypeError:
            continue
    raise TypeError(f"unsupported torch dtype {dtype}")
