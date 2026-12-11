# ECSQ-IL: interleaved-lane ECSQ streams (params version 2)

Same mathematical representation as ECSQ v1: ŵ = (q · (r_i · c_j)) · Δ,
with q ∈ [−127, 127]. Only the entropy-coded stream layout changes.

## Params (16 bytes)

| Byte | v1 | ECSQ-IL |
|---|---|---|
| 0 | version 1 | **version 2** |
| 1 | kind 4 | kind 4 (only ECSQ may use version 2) |
| 2 | bits 8 | bits 8 |
| 3 | table 0 | table 0 |
| 4–7 | group 0 | group 0 |
| 8–11 | row_block | row_block (≥ 1; any value; not assumed to divide rows) |
| 12 | 0 | **32** (lanes) |
| 13–15 | 0 | 0 |

## Payload (little-endian)

| Section | Content |
|---|---|
| header | `n_blocks u32`, `Δ u16` (LS16), `table_n u16` |
| table | `table_n × (symbol u8, freq u16)`, zero-padded to a multiple of 4; frequencies sum to 4096, symbol 0 absent |
| offsets | `u64 × (n_blocks + 1)` into *streams*; [0] = 0, last = streams length, non-decreasing |
| scales | `r u16 × rows`, `c u16 × cols` (LS16) |
| padding | zeros to a multiple of 8 |
| streams | one block after another (blocks are not aligned) |

**Block:** `state u32 × 32`, then `len u32 × 32`, then lane 0 bytes, …,
lane 31 bytes.

**Symbols.** A block of R = min(row_block, rows − r0) rows has n = R·cols
symbols, s = q + 128, in row-major order. Element e belongs to lane
e mod 32 as that lane's ⌊e/32⌋-th symbol. Lane l has ⌈(n − l)/32⌉ symbols
(0 if n ≤ l).

**Lane coding.** Each lane is the static rANS coder of
`crates/atse-nf/src/rans.rs` (12-bit probabilities, 32-bit state, L = 2²³,
byte-wise renormalization) applied to that lane's symbol sequence with the
shared table:
- the final encoder state is stored in the header;
- the bytes are stored in decode order.

**Decoding lane l:**
1. st = state[l].
2. For each of its symbols: x = st & 4095, s = slot[x],
   st = f_s·(st >> 12) + x − cum_s, then while st < 2²³:
   st = (st << 8) | next byte.
3. Valid only if, at the end, st = 2²³ and exactly len[l] bytes were
   consumed.

## Validation

- **Writer:** parses the table (sum 4096, no symbol 0, no duplicates),
  checks the offsets, and decodes every block.
- **GPU decoder:** sets an error flag on a header or length mismatch, a
  truncated lane, or a final-state mismatch. It never reads outside the
  block.

## Compatibility

- v1 files: unchanged, decoded by the v1 path. Version 1 readers reject
  version 2 files with an unknown-version error.
- Conversion either way is lossless: the relayout tool decodes the states,
  re-encodes them and verifies tensor by tensor.
- GPU: `atse_cuda_ecsq_il_decode_i8` (ABI v8) uses one warp per block and
  one thread per lane. The shared table goes to shared memory: u32
  freq[256], u32 cum[256], u8 slot[4096], built by the loader.

## Phase 3 (2026-11-22): no format change

The stored payload, params and validation rules above are unchanged. Phase 3 adds:

- **Per-tensor row blocks chosen by a planner.** `row_block` was already a per-tensor
  parameter. The relayout tool (`--target-depth D`) sets
  `row_block = clamp(round(32·D / cols), 1, rows)` for each ECSQ tensor. It records the
  decisions in the file metadata key `atse.nra.layout_plan` (JSON: planner version, target
  depth, rule, per-tensor row_block and lane depth) and in `DST.layout.json`. The key is
  informative: readers do not need it, and every tensor's params still carry its row_block.
- **GPU execution (ABI v9, runtime only).**
  - The fused kernels (`atse_cuda_ecsq_il_gemv`, `_decode_bf16`, `_decode_i8_fast`) take the
    v8 device table followed by `u32 packed[4096]`. Each entry is
    `packed[x] = sym | (freq−1) << 8 | (x − cum[sym]) << 20`. The table is 22,528 bytes and is
    built by the loader (`Context::ecsq_il_packed_table`).
  - The device stream buffer must be readable up to its length rounded up to a multiple of 4.
    The engine pads 4 zero bytes. This is a runtime buffer rule; the stored payload is not padded.
  - The kernels flag a lane that would need a third renormalization byte for one symbol.
    Valid streams never do: the state stays ≥ 2²³ before each step.
- **Header cost.** A block header is 256 bytes (32 states and 32 lengths), plus an 8-byte offset.
  For a lane depth d = row_block·cols/32 symbols, that is ≈ 2,112 / (32·d) ≈ 66/d bits per weight.
  More lanes per block with fewer rows, or fewer lanes with more rows, give the same overhead
  at the same depth. A 64- or 128-lane variant would therefore change nothing but granularity,
  and none was added.
