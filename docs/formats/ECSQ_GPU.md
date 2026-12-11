# ECSQ on the GPU (ABI v7)

The stored format is unchanged: BINARY_FORMAT v0.1, params version 1. This
page specifies how the GPU executes it.

## Device data per ECSQ linear

| Buffer | Content |
|---|---|
| `streams` | the payload's `streams` section, byte for byte (4 zero bytes if empty) |
| `offsets` | the payload's u64 offsets, `[n_blocks + 1]` |
| `aux` | f32 `r[rows]`, `c[cols]`, `Δ`: LS16 decoded in f64, then rounded to f32 (as the reference) |

## Decoding

`ecsq_decode_i8(block0, nblocks)` decodes row blocks
[block0, block0 + nblocks) into an int8 tile `out[(rows of those blocks)][cols]`:
- **Grid.** One CUDA block per stream, 128 threads.
- **Header** (thread 0):
  - `n_syms` must be in 1..256 and 2 + 3·n_syms + 4 ≤ stream length;
  - frequencies are read and their sum must equal 4096;
  - symbol 0 must have frequency 0, because state −128 is invalid.
- **Slot table.** All threads fill `slot[4096]` in shared memory, one symbol
  range per thread.
- **Decode** (thread 0): the exact inverse of `atse_nf::rans::encode`:
  - x = st & 4095, s = slot[x];
  - st = f_s · (st >> 12) + x − cum_s;
  - renormalize byte-wise while st < 2²³;
  - the end requires st == 2²³ and that all bytes were consumed.
- **Errors.** Any violation sets `*err = 1`; the kernel never reads outside
  the stream.

## Products

- **Decode (m ≤ `fused_max_m`).** In row tiles of the int8 scratch:
  decode the tile's blocks, then `ecsq_gemv_i8`:
  y = r_i · Δ · Σ_j q_ij (c_j x_j), f32 accumulate.
- **Prefill.** `dequant_into` decodes the blocks covering the requested rows
  and writes canonical bf16 values (q · (r_i c_j)) · Δ, which cuBLAS then
  consumes. This is a per-tile conversion, as for INT4 and VQ.

## Compatibility

- ABI v7 adds the three entry points. v6 libraries are rejected by the
  version check.
- Files written for v0.1 need no conversion.
- A faster layout (interleaved lanes) will be a new params version with its
  own decoder; v1 streams will remain decodable.
