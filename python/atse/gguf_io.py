"""GGUF import / export (tensor level), using the reference `gguf` package (llama.cpp).

    atse.gguf_io.export_gguf("model.atse", "model.gguf")
    atse.gguf_io.import_gguf("model.gguf", "model.atse")

Exact mappings (lossless in both directions, verified by tests):

| ATSE                                   | GGUF  |
|----------------------------------------|-------|
| dense f32 / f16 / bf16                 | F32 / F16 / BF16 |
| Quant 8-bit symmetric, group 32        | Q8_0  (x = d · q) |
| Quant 4-bit symmetric, group 32        | Q4_0  (x = d · (q − 8)) |

Other GGUF types (k-quants, IQ, …) are imported by dequantizing with the
reference implementation (`gguf.quants.dequantize`) into dense f32; the import
report lists them as `dequantized` (the stored values are exactly what that
reference decoder produces, but the original packed form is not kept).
Other ATSE encodings (VQ, asymmetric / other group sizes) have no GGUF
equivalent: export refuses them unless `lossy_fallback="f16" | "f32"`.

Scope: tensor names, shapes, dtypes and metadata are preserved. Converting
*model layouts* (e.g. llama.cpp's renamed tensors and permuted q/k rows for
RoPE) is model-specific and not attempted; a GGUF produced from an HF model
by llama.cpp keeps llama.cpp's layout after import.
"""
from __future__ import annotations

import json
import os
from typing import Any

import numpy as np

from .model import AtseError, Writer, load

_RESERVED_FILE = "atse.file/"


def _gguf():
    try:
        import gguf
    except ImportError as e:  # pragma: no cover
        raise AtseError("GGUF support needs the `gguf` package (pip install gguf)") from e
    return gguf


# ---- Q8_0 / Q4_0 relayout -------------------------------------------------------
def _atse_q_to_ggml(info: dict, payload: bytes):
    """ATSE Quant payload -> (GGML type, uint8 [rows, row_bytes]) or None."""
    g = _gguf()
    q = info["quant"]
    rows = int(np.prod(info["shape"][:-1])) if len(info["shape"]) > 1 else 1
    cols = info["shape"][-1]
    if not q["symmetric"] or q["group_size"] != 32 or cols % 32:
        return None
    nb = cols // 32
    if q["bits"] == 8:
        codes = np.frombuffer(payload, np.int8, rows * cols).reshape(rows, nb, 32)
        d = np.frombuffer(payload, np.float16, rows * nb, offset=rows * cols).reshape(rows, nb, 1)
        blocks = np.concatenate([d.view(np.uint8), codes.view(np.uint8)], axis=2)  # [rows, nb, 2 + 32]
        return g.GGMLQuantizationType.Q8_0, blocks.reshape(rows, nb * 34)
    if q["bits"] == 4:
        packed = np.frombuffer(payload, np.uint8, rows * cols // 2).reshape(rows, cols // 2)
        codes = np.empty((rows, cols), np.uint8)
        codes[:, 0::2] = packed & 0xF
        codes[:, 1::2] = packed >> 4
        codes = codes.reshape(rows, nb, 32)
        qs = (codes[:, :, :16] | (codes[:, :, 16:] << 4)).astype(np.uint8)  # GGML: elem i low, i+16 high
        d = np.frombuffer(payload, np.float16, rows * nb, offset=rows * cols // 2).reshape(rows, nb, 1)
        blocks = np.concatenate([d.view(np.uint8), qs], axis=2)  # [rows, nb, 2 + 16]
        return g.GGMLQuantizationType.Q4_0, blocks.reshape(rows, nb * 18)
    return None


def _ggml_to_atse_q(kind: str, data: np.ndarray, rows: int, cols: int) -> bytes:
    nb = cols // 32
    if kind == "Q8_0":
        b = np.asarray(data, np.uint8).reshape(rows, nb, 34)
        d = b[:, :, :2].copy().view(np.float16).reshape(rows, nb)
        codes = b[:, :, 2:].reshape(rows, cols)
        return codes.tobytes() + d.tobytes()
    b = np.asarray(data, np.uint8).reshape(rows, nb, 18)  # Q4_0
    d = b[:, :, :2].copy().view(np.float16).reshape(rows, nb)
    qs = b[:, :, 2:]
    codes = np.concatenate([qs & 0xF, qs >> 4], axis=2).reshape(rows, cols)
    packed = (codes[:, 0::2] | (codes[:, 1::2] << 4)).astype(np.uint8)
    return packed.tobytes() + d.tobytes()


# ---- export -------------------------------------------------------------------
def export_gguf(src: str | os.PathLike, dst: str | os.PathLike, *, arch: str = "atse",
                lossy_fallback: str | None = None) -> dict[str, Any]:
    g = _gguf()
    m = load(src)
    w = g.GGUFWriter(os.fspath(dst), arch)
    report = {"exact": [], "fallback": []}
    w.add_string("atse.metadata", json.dumps(m.metadata))
    for f in m.files():
        data = m.read_file(f)
        try:
            w.add_string(f"atse.file.{f}", data.decode("utf-8"))
        except UnicodeDecodeError:
            w.add_array(f"atse.file_bytes.{f}", list(data))
    for name in m.keys():
        info = m.tensor_info(name)
        dt, enc = info["dtype"], info["encoding"]
        if enc == "dense" and dt in ("f32", "f16"):
            w.add_tensor(name, m.numpy(name))
        elif enc == "dense" and dt == "bf16":
            raw = np.frombuffer(bytes(m.raw(name)), np.uint8).reshape(-1, info["shape"][-1] * 2) if info["shape"] \
                else np.frombuffer(bytes(m.raw(name)), np.uint8).reshape(1, 2)
            w.add_tensor(name, raw, raw_shape=raw.shape, raw_dtype=g.GGMLQuantizationType.BF16)
        elif enc == "quant" and (conv := _atse_q_to_ggml(info, bytes(m._f(name).tensor_buffer(name)))):
            kind, blocks = conv
            w.add_tensor(name, blocks, raw_shape=blocks.shape, raw_dtype=kind)
        elif lossy_fallback in ("f16", "f32"):
            arr = m.torch(name).float().numpy().astype(np.float16 if lossy_fallback == "f16" else np.float32)
            w.add_tensor(name, arr)
            report["fallback"].append(name)
            continue
        else:
            raise AtseError(f"tensor '{name}' ({enc}, {dt}) has no exact GGUF type; pass lossy_fallback='f16' or 'f32'")
        report["exact"].append(name)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return report


# ---- import -------------------------------------------------------------------
def _field_value(f):
    try:
        v = f.contents()
    except Exception:  # noqa: BLE001 - older gguf versions
        v = [p.tolist() for p in (f.parts[i] for i in f.data)]
    if isinstance(v, (bytes, bytearray)):
        v = v.decode("utf-8", "replace")
    if isinstance(v, np.generic):
        v = v.item()
    return v


def import_gguf(src: str | os.PathLike, dst: str | os.PathLike) -> dict[str, Any]:
    g = _gguf()
    r = g.GGUFReader(os.fspath(src))
    report = {"exact": [], "dequantized": []}
    kv = {}
    files = {}
    atse_meta = None
    for name, f in r.fields.items():
        if name.startswith("GGUF."):
            continue
        v = _field_value(f)
        if name == "atse.metadata":
            atse_meta = json.loads(v)
        elif name.startswith("atse.file."):
            files[name[len("atse.file."):]] = v.encode("utf-8")
        elif name.startswith("atse.file_bytes."):
            files[name[len("atse.file_bytes."):]] = bytes(v)
        else:
            kv[name] = v if isinstance(v, (str, int, float, bool, list)) else str(v)
    with Writer(dst) as w:
        if atse_meta is not None:
            for k, v in atse_meta.items():
                w.add_metadata(k, v)
        else:
            w.add_metadata("atse.source.format", "gguf")
        w.add_metadata("atse.gguf.kv", json.dumps(kv, default=str))
        for fname, data in files.items():
            w.add_raw(_RESERVED_FILE + fname, "u8", [len(data)], data)
        for t in r.tensors:
            shape = [int(x) for x in reversed(t.shape.tolist())]  # GGUF ne is innermost-first
            kind = t.tensor_type.name
            if kind == "F32":
                w.add_raw(t.name, "f32", shape, np.ascontiguousarray(t.data, np.float32).reshape(-1).view(np.uint8))
            elif kind == "F16":
                w.add_raw(t.name, "f16", shape, np.ascontiguousarray(t.data, np.float16).reshape(-1).view(np.uint8))
            elif kind == "BF16":
                w.add_raw(t.name, "bf16", shape, np.ascontiguousarray(t.data).reshape(-1).view(np.uint8))
            elif kind in ("Q8_0", "Q4_0"):
                rows = int(np.prod(shape[:-1])) if len(shape) > 1 else 1
                payload = _ggml_to_atse_q(kind, t.data, rows, shape[-1])
                w.add_quant(t.name, "f16", shape, bits=8 if kind == "Q8_0" else 4, symmetric=True, group=32,
                            payload=np.frombuffer(payload, np.uint8))
            else:
                arr = g.quants.dequantize(t.data, t.tensor_type).astype(np.float32).reshape(shape)
                w.add_raw(t.name, "f32", shape, np.ascontiguousarray(arr).reshape(-1).view(np.uint8))
                report["dequantized"].append((t.name, kind))
                continue
            report["exact"].append(t.name)
    return report
