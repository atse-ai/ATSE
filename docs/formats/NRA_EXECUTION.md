# ATSE-NRA execution (Module F) — v0.1

Status: implemented and compiled. **Not yet tested** (correctness tests and
benchmarks are written but have not been run).

## Paths

| Path | Kinds | How a linear is computed | Where |
|---|---|---|---|
| GPU decode (m ≤ `fused_max_m`) | SSF, SSFG, SBE | `atse_cuda_nra_gemv` (see below) | `cuda/kernels/nra.cu`, `crates/atse-runtime` (`Weights::Nra`) |
| GPU prefill (large m) | SSF, SSFG, SBE | `atse_cuda_nra_dequant_bf16` writes bf16 row tiles into the dequant scratch, then cuBLAS | same |
| CPU | all, including ECSQ | `atse_nra::arith` (bucket accumulation, sign tables, integer states) | `crates/atse-nra/src/arith.rs` |
| Reader decode | all | `File.dense_data` → `atse_nra::decode_dense` | for tools; an explicit conversion |

**GPU decode (`atse_cuda_nra_gemv`).**
- One warp per output row.
- Each weight is evaluated from its stored state in registers, in the
  canonical order, and multiplied with x.
- No Ŵ is written to memory.

**GPU prefill.** The bf16 tile is a materialized conversion, the same
approach the engine uses for INT4 and VQ.

**CPU.** No Ŵ is built for these products.

**Reader decode.** `File.dense_data` reconstructs to the logical dtype.

ECSQ is **not executed on the GPU** in v0.1. The engine refuses it with a
clear error instead of silently decoding it to a dense format. Executing it
on the GPU needs an rANS decoder kernel (interleaved lanes per row block);
that is the next step for ECSQ.

## What "native" means here, and what it does not

- **GPU decode.**
  - Weights stay packed in VRAM: codes, modifiers and planes exactly as
    stored.
  - The loader decodes only the small LS16 fields to f32 (`aux`):
    r, c, the state table, the modifier table and α. That is
    (rows + cols + 2ᵇ (+16)) floats per tensor for SSF/SSFG, and
    cols + rows·K for SBE.
  - Each weight is turned into its f32 value inside the kernel, from a
    table lookup and the scale fields, and multiplied with an f32
    activation.
  - So there is **no dense weight matrix**, but the multiply–accumulate
    happens in f32 FMA units. It is not integer or add-only arithmetic on
    the GPU.
- **GPU prefill.** Each tile *is* converted to bf16 before cuBLAS. The
  engine profile reports it as `dequant*`.
- **CPU.** The products use the arithmetic of MATHEMATICAL_SPEC §6:
  - SSF: one signed add per weight into L/2 buckets, then L/2 multiplies
    per row (per group for SSFG);
  - SBE: sign-sum table lookups, K/8 per weight;
  - ECSQ: integer-state dot products after rANS decoding of the row block.
  - Activations and accumulators are f32.

## VRAM

`Linear::bytes` for an NRA weight is the stored bit fields plus the f32
`aux` fields. The arena is sized from the same formula (`nra_device_bytes`),
so the exact-arena guarantee of Phase 10 still holds. VRAM for NRA models
has **not been measured yet**.

## CUDA ABI

ABI version 6 adds two functions: `atse_cuda_nra_dequant_bf16` and
`atse_cuda_nra_gemv` (`cuda/include/atse_cuda.h`). Version-5 libraries are
rejected by the version check. The kernels are built for sm_75, sm_86,
sm_89 and sm_120 with CUDA 13.2 (`cuda/CMakeLists.txt`). They compiled
without errors on 2026-11-21; the CUDA self-tests were not run.

## Open performance work (not started)

- The kernels decode any bit width with a generic straddling bit read.
  Specializations for b = 2, 3, 4 and vectorized word loads are expected to
  matter.
- There is no shared-memory staging of x for m > 1.
- ECSQ GPU decoding.
- Fused NRA prefill without bf16 tiles.
- None of these has been benchmarked against the INT4 / VQ kernels or
  llama.cpp.
