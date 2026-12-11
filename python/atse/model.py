"""High-level Python API over the native ATSE storage engine."""
from __future__ import annotations

import os
import time
import warnings
from dataclasses import dataclass, field
from math import prod
from typing import Any, Iterator, Mapping

import numpy as np

from . import _atse
from ._dtypes import from_numpy, from_torch, numpy_dtype, torch_dtype

AtseError = _atse.AtseError
CorruptFileError = _atse.CorruptFileError


@dataclass
class ModelInfo:
    path: str
    format_version: tuple[int, int]
    file_size: int
    num_tensors: int
    num_parameters: int
    raw_bytes: int
    stored_bytes: int
    dtypes: dict[str, int] = field(default_factory=dict)  # dtype -> tensor count
    encodings: dict[str, int] = field(default_factory=dict)
    metadata_keys: list[str] = field(default_factory=list)

    def __str__(self) -> str:
        ratio = self.raw_bytes / self.stored_bytes if self.stored_bytes else 1.0
        lines = [
            f"ATSE v{self.format_version[0]}.{self.format_version[1]}  {self.path}",
            f"  file size   : {self.file_size / 2**20:,.1f} MiB",
            f"  tensors     : {self.num_tensors}",
            f"  parameters  : {self.num_parameters:,}",
            f"  raw / stored: {self.raw_bytes / 2**20:,.1f} / {self.stored_bytes / 2**20:,.1f} MiB (x{ratio:.3f})",
            f"  dtypes      : {', '.join(f'{k}={v}' for k, v in sorted(self.dtypes.items()))}",
            f"  encodings   : {', '.join(f'{k}={v}' for k, v in sorted(self.encodings.items()))}",
            f"  metadata    : {', '.join(self.metadata_keys) or '(none)'}",
        ]
        return "\n".join(lines)


class Model:
    """A read-only, memory-mapped ATSE file.

    Tensors returned by :meth:`numpy` and :meth:`torch` alias the file mapping
    whenever possible (no copy). NumPy arrays are marked read-only. PyTorch
    cannot mark tensors read-only: **do not modify** a zero-copy torch tensor
    in place (the mapping is read-only; writing raises an access violation).
    Pass ``copy=True`` or call ``.clone()`` when mutation is needed.
    """

    def __init__(self, path: str | os.PathLike):
        self._path = os.fspath(path)
        self._files = [_atse.File(p) for p in _atse.resolve_shards(self._path)]
        self._where: dict[str, Any] = {}
        for f in self._files:
            for n in f.tensor_names():
                if n in self._where:
                    raise CorruptFileError(f"tensor '{n}' appears in more than one shard")
                self._where[n] = f
        self._weights = [n for n in self._where if not _atse.is_reserved_tensor(n)]
        self._metadata: dict[str, str] | None = None

    def _f(self, name: str):
        try:
            return self._where[name]
        except KeyError:
            raise KeyError(name) from None

    # -- mapping-like access ------------------------------------------------
    @property
    def path(self) -> str:
        return self._path

    @property
    def shard_paths(self) -> list[str]:
        return [f.path for f in self._files]

    @property
    def metadata(self) -> dict[str, str]:
        """Model-level metadata (stored in the first shard)."""
        if self._metadata is None:
            self._metadata = self._files[0].metadata()
        return self._metadata

    def keys(self) -> list[str]:
        """Model weight names (excludes reserved ``atse.*`` entries such as embedded files)."""
        return list(self._weights)

    def __iter__(self) -> Iterator[str]:
        return iter(self.keys())

    def __len__(self) -> int:
        return len(self._weights)

    def __contains__(self, name: str) -> bool:
        return name in self._where and not _atse.is_reserved_tensor(name)

    def files(self) -> list[str]:
        """Names of embedded auxiliary files (config.json, tokenizer.json, ...)."""
        p = _atse.FILE_TENSOR_PREFIX
        return [n[len(p):] for n in self._where if n.startswith(p)]

    def read_file(self, name: str) -> bytes:
        key = _atse.FILE_TENSOR_PREFIX + name
        return bytes(self._f(key).tensor_buffer(key))

    def config(self) -> dict[str, Any] | None:
        """The embedded Hugging Face ``config.json``, if any."""
        import json

        return json.loads(self.read_file("config.json")) if "config.json" in self.files() else None

    def __getitem__(self, name: str) -> np.ndarray:
        return self.numpy(name)

    def __repr__(self) -> str:
        return f"<atse.Model {self.path!r} tensors={len(self)}>"

    def tensor_info(self, name: str) -> dict[str, Any]:
        return self._f(name).tensor_info(name)

    # -- data access -------------------------------------------------------
    def raw(self, name: str) -> memoryview:
        """Raw little-endian bytes of a tensor as a read-only memoryview."""
        return memoryview(self._f(name).tensor_buffer(name))

    def read_range(self, name: str, offset: int, length: int) -> bytes:
        """Copy of bytes ``[offset, offset+length)`` of a tensor."""
        return self._f(name).read_range(name, offset, length)

    def numpy(self, name: str, *, copy: bool = False, bits: bool = False) -> np.ndarray:
        """Tensor as a NumPy array in its logical dtype. Zero-copy and
        read-only for raw dense tensors; compressed tensors are decoded and
        quantized tensors dequantized (lossy) into a new array."""
        f = self._f(name)
        info = f.tensor_info(name)
        dt = numpy_dtype(info["dtype"], allow_bits=bits)
        arr = np.frombuffer(f.dense_buffer(name), dtype=dt).reshape(info["shape"])
        return arr.copy() if copy else arr

    def torch(self, name: str, *, device: Any = None, copy: bool = False):
        import torch

        f = self._f(name)
        info = f.tensor_info(name)
        dt = torch_dtype(info["dtype"])
        buf = f.dense_buffer(name)
        if len(buf) == 0:
            t = torch.empty(info["shape"], dtype=dt)
        else:
            with warnings.catch_warnings():
                # torch warns that the buffer is not writable; that is intended.
                warnings.simplefilter("ignore", UserWarning)
                t = torch.frombuffer(buf, dtype=dt).reshape(info["shape"])
        if device is not None:
            return t.to(device)
        return t.clone() if copy else t

    def state_dict(self, *, device: Any = None, copy: bool = False) -> dict[str, Any]:
        return {k: self.torch(k, device=device, copy=copy) for k in self.keys()}

    def quantization(self) -> dict[str, Any] | None:
        """Quantization summary recorded at conversion (scheme and per-tensor error)."""
        import json

        text = self.metadata.get("atse.quantization")
        return json.loads(text) if text else None

    # -- inspection / integrity --------------------------------------------
    def info(self) -> ModelInfo:
        dtypes: dict[str, int] = {}
        encodings: dict[str, int] = {}
        params = raw = stored = 0
        for name in self.keys():
            ti = self._f(name).tensor_info(name)
            dtypes[ti["dtype"]] = dtypes.get(ti["dtype"], 0) + 1
            encodings[ti["encoding"]] = encodings.get(ti["encoding"], 0) + 1
            params += prod(ti["shape"])
            raw += ti["raw_size"]
            stored += ti["stored_size"]
        return ModelInfo(
            path=self.path, format_version=self._files[0].version,
            file_size=sum(f.file_size for f in self._files),
            num_tensors=len(self), num_parameters=params, raw_bytes=raw, stored_bytes=stored,
            dtypes=dtypes, encodings=encodings, metadata_keys=list(self.metadata) + [f"file:{f}" for f in self.files()],
        )

    def verify(self, *, raise_on_error: bool = True) -> dict[str, Any]:
        """Hash every block. Raises :class:`CorruptFileError` on mismatch unless
        ``raise_on_error`` is false. Returns the report dict."""
        rep: dict[str, Any] = {"ok": True, "hashes_present": True, "tensors_checked": 0,
                               "blocks_checked": 0, "bytes_checked": 0, "failures": []}
        for f in self._files:
            r = f.verify()
            rep["ok"] &= r["ok"]
            rep["hashes_present"] &= r["hashes_present"]
            for k in ("tensors_checked", "blocks_checked", "bytes_checked", "failures"):
                rep[k] += r[k]
        if raise_on_error and not rep["ok"]:
            raise CorruptFileError(f"{len(rep['failures'])} corrupted block(s): {rep['failures'][:5]}")
        return rep

    def benchmark(self, *, random_reads: int = 2000, read_size: int = 4096) -> dict[str, float]:
        """Measure open latency, page-touch throughput, verify throughput and
        random partial-read latency on this machine. Results reflect the OS
        page cache state at call time (warm after the first run)."""
        out: dict[str, float] = {}
        t0 = time.perf_counter()
        bench = Model(self.path)
        out["open_ms"] = (time.perf_counter() - t0) * 1e3

        names = bench.keys()
        total = 0
        t0 = time.perf_counter()
        for n in names:
            b = np.frombuffer(bench._f(n).tensor_buffer(n), dtype=np.uint8)
            if b.size:
                int(b[::4096].sum())  # touch every page
            total += b.size
        dt = time.perf_counter() - t0
        out["touch_gib_s"] = total / 2**30 / dt if dt > 0 else float("inf")

        t0 = time.perf_counter()
        rep = bench.verify(raise_on_error=False)
        dt = time.perf_counter() - t0
        out["verify_gib_s"] = rep["bytes_checked"] / 2**30 / dt if dt > 0 and rep["bytes_checked"] else float("nan")

        sizes = {n: bench.tensor_info(n)["raw_size"] for n in names}
        big = [n for n in names if sizes[n] >= read_size]
        if big and random_reads:
            rng = np.random.default_rng(0)
            t0 = time.perf_counter()
            for _ in range(random_reads):
                n = big[int(rng.integers(len(big)))]
                bench._f(n).read_range(n, int(rng.integers(sizes[n] - read_size + 1)), read_size)
            out["random_read_us"] = (time.perf_counter() - t0) / random_reads * 1e6
        out["total_gib"] = total / 2**30
        return out


def load(path: str | os.PathLike) -> Model:
    """Open and validate an ATSE model: a ``.atse`` file, a shard manifest
    (``*.atse.index.json``) or a directory containing one. Only headers and
    indexes are read; tensor data stays on disk until accessed."""
    return Model(path)


def convert(src: str | os.PathLike, dst: str | os.PathLike, *, alignment: int = 4096,
            block_size: int = 16 << 20, block_hashes: bool = True, include_aux_files: bool = True,
            max_shard_bytes: int | None = None, codec: str = "raw", zstd_level: int = 3,
            quant: str | None = None, quant_skip: list[str] | None = None,
            quant_min_numel: int | None = None, quant_plan: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Convert a ``.safetensors`` file or Hugging Face model directory to ATSE.

    Streams tensor by tensor; embeds config/tokenizer files; records the
    original SafeTensors headers so :func:`export_safetensors` can reproduce
    the source byte for byte. With ``max_shard_bytes`` the output is split and
    a ``<stem>.atse.index.json`` manifest is written next to ``dst``.

    ``codec`` (lossless): ``raw`` (default, zero-copy reads), ``zstd``, ``lz4``,
    ``shuffle-zstd``, ``auto`` (shuffle-zstd per block when it saves >= 5%),
    ``exp-rans`` (ATSE-NF Exact: float exponents entropy-coded; best ratio on
    float weights) or ``auto-exact`` (exp-rans when it saves >= 2%).

    ``quant`` (**lossy**, opt-in): e.g. ``"int8"`` (symmetric, groups of 128),
    ``"int4"`` (asymmetric, groups of 128), ``"int4-g64"``, ``"int8-channel"``.
    Only 2-D float weights are quantized; names containing any ``quant_skip``
    substring (default: embed, lm_head, norm, bias) stay dense, as do tensors
    with fewer than ``quant_min_numel`` elements (default 65536). Per-tensor
    error is returned in the report and stored in the file.

    ``quant_plan`` maps tensor names to schemes (e.g. from
    :func:`atse.optimize.plan_mixed_precision`); when given, exactly those
    tensors are quantized and ``quant`` is ignored.
    """
    return _atse.convert_safetensors(os.fspath(src), os.fspath(dst), alignment, block_size,
                                     block_hashes, include_aux_files, max_shard_bytes, codec,
                                     zstd_level, quant, quant_skip, quant_min_numel,
                                     dict(quant_plan) if quant_plan is not None else None)


def export_safetensors(src: str | os.PathLike, out_dir: str | os.PathLike) -> list[str]:
    """Write an ATSE model back to SafeTensors plus its embedded files."""
    return _atse.export_safetensors(os.fspath(src), os.fspath(out_dir))


class Writer:
    """Context-manager wrapper over the native streaming writer.

    The file only appears at ``path`` when the ``with`` block exits without an
    exception (or :meth:`finish` is called); otherwise nothing is written.
    """

    def __init__(self, path: str | os.PathLike, *, alignment: int = 4096,
                 block_size: int = 16 << 20, block_hashes: bool = True, codec: str = "raw",
                 zstd_level: int = 3):
        self._w = _atse.Writer(os.fspath(path), alignment, block_size, block_hashes, codec, zstd_level)

    def add_metadata(self, key: str, value: str) -> None:
        self._w.add_metadata(key, value)

    def add(self, name: str, tensor: Any) -> None:
        """Add a NumPy array or PyTorch tensor (copied to CPU if needed)."""
        dtype, shape, buf = _as_bytes(tensor)
        self._w.add_tensor(name, dtype, list(shape), buf)

    def add_raw(self, name: str, dtype: str, shape: list[int], data: Any) -> None:
        self._w.add_tensor(name, dtype, list(shape), data)

    def add_quant(self, name: str, dtype: str, shape: list[int], *, bits: int, symmetric: bool, group: int,
                  payload: Any) -> None:
        """Add a group-quantized tensor (lossy; see FORMAT_SPEC §4.5.2)."""
        self._w.add_quant_tensor(name, dtype, list(shape), bits, symmetric, group, payload)

    def add_vq(self, name: str, dtype: str, shape: list[int], *, dim: int, index_bits: int, group: int,
               payload: Any, stages: int = 1) -> None:
        """Add a vector-codebook tensor (lossy; see FORMAT_SPEC §4.5.3).
        stages > 1: residual VQ, x = scale * sum of one codeword per stage."""
        self._w.add_vq_tensor(name, dtype, list(shape), dim, index_bits, group, payload, stages)

    def add_nra(self, name: str, dtype: str, shape: list[int], *, kind: int, bits: int, table: int = 0,
                group: int = 0, row_block: int = 0, payload: Any, lanes: int = 0) -> None:
        """Add an ATSE-NRA tensor (lossy; docs/formats/NRA_BINARY_FORMAT.md, research draft v0.1).
        kind: 1 SSF, 2 SSFG, 3 SBE, 4 ECSQ. The payload is validated before writing."""
        self._w.add_nra_tensor(name, dtype, list(shape), kind, bits, table, group, row_block, payload, lanes)

    def finish(self) -> str:
        return self._w.finish()

    def abort(self) -> None:
        self._w.abort()

    def __enter__(self) -> "Writer":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is None:
            self.finish()
        else:
            self.abort()


def _as_bytes(tensor: Any) -> tuple[str, tuple[int, ...], Any]:
    mod = type(tensor).__module__
    if mod.startswith("torch"):
        t = tensor.detach().to("cpu").contiguous()
        dtype = from_torch(t.dtype)
        flat = t.reshape(-1)
        raw = flat.view(__import__("torch").uint8) if flat.numel() else flat.to(__import__("torch").uint8)
        return dtype, tuple(t.shape), raw.numpy()
    arr = np.asarray(tensor)
    if not arr.flags.c_contiguous:  # (np.ascontiguousarray would turn 0-d into 1-d)
        arr = arr.copy(order="C")
    return from_numpy(arr.dtype), arr.shape, arr.reshape(-1).view(np.uint8)


def save(path: str | os.PathLike, tensors: Mapping[str, Any], metadata: Mapping[str, str] | None = None,
         **writer_options: Any) -> str:
    """Write a dict of NumPy arrays / torch tensors to an ATSE file."""
    with Writer(path, **writer_options) as w:
        for k, v in (metadata or {}).items():
            w.add_metadata(k, v)
        for name, t in tensors.items():
            w.add(name, t)
    return os.fspath(path)
