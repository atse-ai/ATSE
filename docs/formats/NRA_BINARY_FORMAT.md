# ATSE-NRA binary format — v0.1 (research draft)

NRA tensors are stored inside the standard `.atse` container
(`FORMAT_SPEC.md`) as tensor encoding **code 3 (`nra`)**. The container
supplies everything else: alignment, blocks, BLAKE3 integrity per block,
mmap, partial reads and the atomic writer. A file with at least one NRA
tensor declares minimum minor version **3**. Older readers reject it with an
unknown-encoding error; they do not misread it.

Implementation:
- `crates/atse-format/src/nra.rs`: parameters and layout, pure.
- `crates/atse-nra/src/tensor.rs`: build, serialize, parse, validate and
  reconstruct.
- The Python compiler calls the same Rust packer (`_atse.nra_pack`), so
  there is exactly one implementation of the layout.

## 1. Tensor entry

| Field | Value |
|---|---|
| `encoding` | 3 |
| `dtype` | the logical (reconstruction) dtype: BF16, F16 or F32 |
| `shape` | any rank ≥ 1, viewed as `[rows, cols]` with `cols` = last dimension; **cols % 32 == 0** |
| `encoding_params` | 16 bytes, §2 |
| `raw_size` | payload bytes: exact for the fixed-rate kinds, ≥ the fixed part for ECSQ |

## 2. Parameters (16 bytes, little-endian)

| Offset | Size | Field | Meaning |
|---:|---:|---|---|
| 0 | 1 | version | 1 |
| 1 | 1 | kind | 1 SSF · 2 SSFG · 3 SBE · 4 ECSQ |
| 2 | 1 | bits | SSF/SSFG code width b ∈ 1..8 · SBE planes K ∈ 1..8 · ECSQ 8 |
| 3 | 1 | table | SSF/SSFG: 1 gauss, 2 laplace, 3 t4 (frozen tables), 0 = stored; else 0 |
| 4 | 4 | group | SSFG: columns per modifier (multiple of 32, divides cols); else 0 |
| 8 | 4 | row_block | ECSQ: rows per entropy-coded block (≥ 1); else 0 |
| 12 | 4 | reserved | 0 |

Readers reject any other combination.

## 3. Bit packing

Bit fields are packed **LSB-first** into u32 words (little-endian). Element j
of a row occupies bits [j·b, j·b + b) of that row's word sequence. An element
may straddle two words; there are no padding bits inside a row. Every row
starts on a new word:

    words_per_row(cols, b) = ⌈cols·b / 32⌉.

With cols % 32 == 0, rows never end mid-word for any b, so the stored cost
is exactly b bits per element.

## 4. Payload layouts

### SSF (1) and SSFG (2)

| Section | Size (bytes) | Content |
|---|---|---|
| codes | rows · ⌈cols·b/32⌉ · 4 | state indices q ∈ [0, 2ᵇ) |
| modifiers (SSFG) | rows · ⌈(cols/group)·4/32⌉ · 4 | 4-bit codes e + 8, one per (row, group) |
| r | 2 · rows | LS16 row scales |
| c | 2 · cols | LS16 column scales |
| table (table = 0) | 2 · 2^(b−1) | LS16 positive half of the state map, ascending |
| padding | to a multiple of 4 | zeros |

Value: `ŵ = (r_i · c_j [· m_e]) · φ[q]`.
m_e = f32(2^((e − 8)/4)).

### SBE (3)

| Section | Size (bytes) | Content |
|---|---|---|
| planes | K · rows · (cols/32) · 4 | plane-major; bit j of row i in plane t; 1 = +1, 0 = −1 |
| α | 2 · rows · K | LS16 plane gains, row-major [rows][K] |
| c | 2 · cols | LS16 column scales |

Value: `ŵ = c_j · Σ_{t=0..K−1} (±α_it)`, summed in order t.

### ECSQ (4)

| Section | Size | Content |
|---|---|---|
| n_blocks | u32 | ⌈rows / row_block⌉ |
| Δ | u16 | LS16 step |
| reserved | u16 | 0 |
| offsets | u64 × (n_blocks + 1) | stream offsets relative to the start of *streams*; [0] = 0, last = stream length, non-decreasing |
| r | u16 × rows | LS16 |
| c | u16 × cols | LS16 |
| padding | to a multiple of 8 | zeros |
| streams | variable | one static-rANS stream per row block (`crates/atse-nf/src/rans.rs`: own frequency table, 12-bit precision) |

Each stream encodes the block's rows × cols symbols in row-major order.
Symbol s ∈ 1..255 means state q = s − 128; symbol 0 is invalid. Value:
`ŵ = (q · (r_i · c_j)) · Δ`.

Random access is per row block (default 16 rows). The writer decodes every
stream before publishing the file, so a file with a corrupt stream is never
written.

## 5. Effective cost

The effective bits per weight of a tensor is `raw_size · 8 / numel`. This
counts every field, the padding, and for ECSQ the per-block frequency tables
and coder states. The conversion report prints exactly this number. Nominal bits (b, K) are never reported alone.

## 6. Validation

- **Writer** (`AtseWriter::add_nra_tensor`): parameters, exact or minimum
  size, code ranges (by construction), table monotonicity, offsets, and a
  full ECSQ stream decode.
- **Reader**:
  - container validation checks the parameters and the size;
  - `atse_nra::NraTensor::parse` checks the section structure;
  - decoding checks each stream.

## 7. Compatibility

- This draft may change before v1.0: kinds, packing, ECSQ framing.
- A change to the layout bumps the params version (byte 0).
- A change to a frozen table bumps the spec version and needs a new table id.
