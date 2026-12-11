# ATSE Architecture

ATSE (Adaptive Tensor Storage & Execution) is a layered tensor infrastructure:
a storage format and engine at the bottom, memory and execution management
above it, and a thin Python surface on top.

```text
            Python API (atse)          ← PyO3 / maturin, thin
                   │
     ┌─────────── Runtime ───────────┐  ← backend selection, scheduling
     │        Optimizer (policy)     │  ← chooses precision/placement from measurements
     │                               │
  Memory Engine ──── GPU Backend (C ABI → C++/CUDA)
     │   (budgets, cache, prefetch,   (VRAM pools, streams, kernels)
     │    residency, transfers)
  Shard Manager
     │
  Storage Engine  ←──  Compression Engine (codecs, quantization)
     │
  Format (pure encode/decode/validate)
     │
  Core types (DType, shape math)
```

## Subsystems and status

| # | Subsystem | Location | Status |
|---|-----------|----------|--------|
| 1 | Format | `crates/atse-format` | **Implemented & tested** (v1.0) |
| 2 | Storage Engine | `crates/atse-storage` | **Implemented & tested**: streaming writer, mmap reader, partial reads, verify. No async I/O or prefetch yet. |
| 3 | Compression Engine | `crates/atse-compression` | **Implemented & tested**: zstd / lz4 / shuffle-zstd block codecs, adaptive policy, RTN INT8/INT4 group quantization + error metrics |
| 4 | Shard Manager | `crates/atse-shards` | **Implemented & tested**: JSON manifest, path resolution, unified tensor lookup across shards |
| – | Converters | `crates/atse-convert` | **Implemented & tested**: SafeTensors / HF directory → ATSE (streaming, sharded output, embedded config/tokenizer), ATSE → SafeTensors byte-identical |
| 5 | Memory Engine | `crates/atse-memory` | **Implemented & tested**: budgets, LRU/SLRU block cache, loader + prefetch, double-buffered streaming, VRAM placement planner, RAM monitoring |
| 6 | GPU Backend | `cuda/` + `crates/atse-cuda` | **Implemented & tested**: C ABI v2 (contexts, VRAM pool, pinned memory, cuBLAS BF16 GEMM, transformer ops, INT8/INT4 dequant + fused qgemv); runtime-loaded safe Rust bindings; tested on sm_120 and sm_75 |
| 7 | Runtime | `crates/atse-runtime` | **Implemented & tested**: native Llama/Mistral/Qwen3 engine on CUDA (BF16/INT8/INT4 weights as stored), sampling, scoring; validated token-for-token against transformers |
| 8 | Optimizer | `crates/atse-optimizer` + `python/atse/optimize.py` | **Implemented & tested**: budgeted per-tensor scheme selection from measured error (multiple-choice knapsack); measured on Qwen3-0.6B |
| 9 | Python API | `crates/atse-python` (PyO3) + `python/atse` | **Implemented & tested**: load/info/verify/benchmark, zero-copy NumPy/PyTorch views via the buffer protocol, streaming writer, CLI |
| – | Core types | `crates/atse-core` | Implemented |

Stub crates exist so the dependency graph and boundaries are fixed early;
each contains only a doc comment stating its phase.

## Dependency rules

- `atse-core` depends on nothing.
- `atse-format` depends only on `atse-core`; it performs **no I/O**. That keeps
  it fuzzable and reusable (e.g. by a future reader over HTTP ranges).
- Conversion (`atse-convert`) is a separate crate on top of storage + shards;
  the core engine knows nothing about SafeTensors or Hugging Face.
- `atse-storage` owns all file I/O. It depends on format, never on
  compression *implementations* (it will call them through a codec trait), and
  never on CUDA.
- The format is **independent of execution backends**: nothing in a file
  refers to a device, kernel, or library.
- `cuda/` is a separate CMake project exposing a C ABI (`cuda/include/atse_cuda.h`).
  Rust will load it through a thin `-sys` style module behind a cargo feature
  (Phase 6). CPU-only builds never touch it.
- Python bindings only wrap Rust APIs; no storage logic in Python.

## Key design decisions

See `docs/decisions/` (ADR format). Summary:

- **ADR-0001** Index at file end, header written last; atomic temp-file + rename.
- **ADR-0002** Fixed-size blocks per tensor (offset → block by division), blocks
  aligned and contiguous for zero-copy, per-block codec.
- **ADR-0003** BLAKE3 per block (optional) + BLAKE3 of index + CRC32 of header.
- **ADR-0004** Memory-mapped reads as the default access path; the single
  `unsafe` call is isolated in `atse-storage/src/reader.rs::map_file`.
- **ADR-0005** CUDA ≥ 12.8 required for Blackwell (sm_120); default build
  uses the newest local toolkit and a C ABI boundary.
- **ADR-0008** CUDA-graph decode, cuBLAS prefill attention, fused projections
  (each kept because profiling showed the bottleneck and the change measured faster).
- **ADR-0007** Per-block lossless codecs (shuffle-zstd best on BF16) and RTN
  group quantization; measured quality decides defaults (quantization opt-in).
- **ADR-0006** Auxiliary model files are embedded as reserved `atse.file/*`
  `u8` tensors, not metadata, so the index (read on every open) stays small.

## Unsafe code inventory

| Location | Why | Invariant |
|----------|-----|-----------|
| `atse-storage/src/reader.rs` `map_file` | `memmap2::Mmap::map` | `.atse` files are immutable while open (FORMAT_SPEC §7). Mapping is read-only. |
| `atse-convert/src/safetensors.rs` `StFile::open` | `Mmap::map` of the *source* SafeTensors file | Source must not be modified during conversion (same contract as the `safetensors` library's mmap loader). Read-only. |
| `atse-memory/src/sys.rs` `imp::query` (Windows) | `GlobalMemoryStatusEx` FFI | Struct zero-initialized with `dwLength` set as required; the call only writes into it. |
| `atse-cuda/src/ffi.rs` `Api::load`, `open` | Loading the DLL and resolving C symbols | Symbols declared with the exact C signatures of `atse_cuda.h`; ABI version checked before use. |
| `atse-cuda/src/lib.rs` (FFI calls, `PinnedBuffer`, `bytemuck_f32`) | Calling the C ABI; pinned host memory | Every launch is preceded by size checks of all device views against the shapes; host buffers outlive synchronous copies; pinned buffers block writes until in-flight copies finish. |
| `atse-python/src/lib.rs` `TensorBuffer::__getbuffer__` | Buffer-protocol export for zero-copy NumPy/PyTorch views | `view.obj` holds a strong ref to the buffer object, which owns an `Arc<AtseFile>` keeping the mapping alive; export is read-only and writable requests are refused. |
| `atse-python/src/lib.rs` `Writer::add_tensor` | Read the bytes of a Python buffer | `PyBuffer<u8>` guarantees item size 1 and keeps the exporter alive; C-contiguity is checked; bytes are only read. The GIL is released while writing, so a caller mutating the same array from another thread concurrently gets an unspecified (but memory-safe for `u8`) snapshot. |

## Memory model (planned, Phases 5–7)

The SSD → RAM → VRAM hierarchy is driven by one principle: autoregressive
decoding touches every weight on every token, so **weights must be resident in
VRAM for interactive speeds**; streaming from RAM/SSD per token is a
last-resort fallback (it is bounded by PCIe/NVMe bandwidth, i.e. tens of GB/s
at best versus hundreds of GB/s of VRAM bandwidth). The memory engine therefore
plans placement up front from a budget that explicitly reserves VRAM for KV
cache, activations, workspace and the CUDA context, and uses quantization to
fit more of the model inside that budget. Prefetch/double-buffering matters
for load time and for layer offload, not for the steady-state fast path.
