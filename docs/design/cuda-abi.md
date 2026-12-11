# CUDA backend C ABI (v5)

Header: `cuda/include/atse_cuda.h`. Library: `atse_cuda.dll` / `libatse_cuda.so`.

Principles:
- **C types only** across the boundary. C++ classes (RAII `DeviceBuffer`,
  `Stream`) stay in `cuda/src`.
- Every call returns `atse_cuda_status`. A human-readable message is in
  `atse_cuda_last_error()`, which is thread-local.
- `atse_cuda_abi_version()` lets the Rust side refuse a mismatched library at load time.
- No hidden synchronization. Functions that synchronize say so in the header.
- CUDA runtime is linked statically (`cudart_static`), so the DLL depends
  only on the NVIDIA driver.

## v2 surface

- **Context** (`atse_cuda_ctx`): one device, one non-blocking stream, one
  cuBLAS handle, one caching allocator. Every op is enqueued on that stream,
  so pool reuse needs no events: a block freed by the caller is ordered after
  all earlier work.
- **Memory**: pool malloc/free (size classes with ≤ 12.5% waste, trimmed and
  retried once on OOM), pinned host memory, async H2D/D2H/D2D, memset,
  `mem_info`, pool statistics.
- **Timing**: event record / elapsed.
- **Dense ops**: cuBLAS BF16 GEMM (f32 accumulate, f32 out), f32↔bf16,
  RMSNorm, RoPE (rotate-half), KV-cache store, causal GQA attention (scores,
  softmax, weighted sum), SiLU·mul, add, embedding gather, argmax.
- **Quantized ops**: dequantize a FORMAT_SPEC §4.5 payload to BF16; fused
  quantized GEMV (`qgemv`) reading INT8 / INT4 codes directly.

cuBLAS ships as DLLs (no static cuBLAS on Windows). The build copies
`cublas64_13.dll` / `cublasLt64_13.dll` next to `atse_cuda.dll`. The Rust
loader resolves dependencies from that directory (`LOAD_WITH_ALTERED_SEARCH_PATH`).

## v3 additions (Phase 8)

- **CUDA graphs**: `graph_begin` / `graph_end` / `graph_abort` / `graph_launch` /
  `graph_destroy`. A process-wide recursive lock is held from begin to
  end/abort and taken by device-wide operations (malloc/free/trim, context
  create/destroy, pinned alloc). Those calls on other threads otherwise
  invalidate captures even in thread-local mode; this was observed in
  parallel tests before the lock was added.
- **Fixed cuBLAS workspace** (32 MiB per context), so cuBLAS never
  allocates during capture.
- **Attention** reads per-row context length from the device positions
  buffer. `n_ctx` is only an upper bound (graph mode passes `max_tokens`).
  Scratch is `heads·tokens·(n_ctx + 2·head_dim)` f32. ≥ 16 tokens use
  cuBLAS strided-batched SGEMMs.
- **`gemv_bf16`**: small-m BF16 matrix-vector product with f32 input.

## Rust side: `crates/atse-cuda`

- Runtime loading via `libloading`. Search order: `$ATSE_CUDA_LIB`,
  `cuda/build/`, the executable's directory, then the system path. The ABI version is
  checked first. The workspace never links CUDA; without the library,
  `Cuda::load()` returns an error and callers use the CPU.
- `DeviceBuffer` (RAII, back to pool on drop), `DView` (bounds-checked
  window), `PinnedBuffer` (async upload; writes blocked until the copy finishes).
- Every op wrapper checks each view's size against the shapes before
  launching. Positions and token ids are validated on the host.

Tested on RTX 5070 Ti (sm_120) and GTX 1660 Ti (sm_75):
`cargo test -p atse-cuda --release` (skips cleanly when no GPU or library is present).


## v4 → v5 (Phase 10)

- `vq_dequant_bf16` and `vq_gemv` take a `stages` argument (residual VQ,
  1..4 stages). The fused kernels cover dim 4 and 8 with 8-bit indices.
  Codebooks of all stages live in shared memory as f32, and each thread
  handles one 32-bit index word per stage.
- `dequant_bf16` (INT4 / INT8) has a word-per-thread fast path. Values are
  identical to the generic kernel.
- `lse_update`: online log-sum-exp over a logits tile, for perplexity
  scoring without a [tokens, vocab] buffer.
- `pool_reserve`: one exact up-front device allocation that serves later
  requests ≥ 1 MiB (64 KiB granularity). The driver rounds each large
  `cudaMalloc` to 2 MiB (measured: 300 × 3 MiB → +1,200 MiB), which cost
  about 1 MiB per weight tensor.
- Pool size classes: requests ≥ 1 MiB are rounded to 64 KiB, not to 1/8 of
  the next power of two.
- `atse_cuda_pool_stats` gains `arena_bytes` and `arena_used_bytes`.

## v6 → v11 (ATSE-NRA)

- v6: `nra_gemv`, `nra_dequant_bf16` (SSF / SSFG / SBE). v7: ECSQ v1 (`ecsq_decode_i8`,
  `ecsq_gemv_i8`, `ecsq_i8_to_bf16`). v8: ECSQ-IL `ecsq_il_decode_i8`.
- **v9 (Phase 3):** `ecsq_il_decode_i8_fast`, `ecsq_il_gemv`, `ecsq_il_decode_bf16`.
  - Variant 0 is register-fused; variant 1 uses an on-chip row tile.
  - The ECSQ-IL device table gains `u32 packed[4096]` (22,528 bytes in total).
  - Stream buffers must be readable up to their length rounded to a multiple of 4.
- **v10 (Phase 3):** `ecsq_il_gemv_group`. It takes an array of `atse_cuda_ecsq_il_part`, 1–4
  matrices sharing x, and runs them in one launch.
- SSF / SSFG v3 kernels (Phase 3) use the v6 entry points.
- **v11 (Phase 4):** `nra_gemv_xc(ctx, x, xc, words, aux, y, n, k, kind, bits, group)`, single-token SSF / SSFG GEMV.
  - The caller passes a device scratch `xc` of at least k floats; the engine owns it (`Work::nra_xc`).
  - A pre-kernel writes xc = x · c once; the GEMV then reads xc instead of re-reading x and c for every row.
  - It falls back to `nra_gemv` (m = 1) for b5, for unaligned or unvectorizable shapes, and when another kernel is selected.
- `ATSE_NRA_KERNEL=generic|v2|v3|v4|v5|v6` selects the implementation, read once per process.
  - Unset means v6 for single-token SSF / SSFG b2–b4 and v3 elsewhere.
  - v4 and v5 are negative Phase 4 experiments, kept for reproducibility.
