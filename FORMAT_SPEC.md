# ATSE Binary Format Specification — v1.3

Status: **implemented** in `crates/atse-format` (encoding/decoding/validation) and
`crates/atse-storage` (writer/reader). This document is normative; where it and
the code disagree, that is a bug.

## 1. Conventions

- All integers are **little-endian**, unsigned unless stated.
- "String" = `u32` byte length followed by that many bytes of UTF-8 (no NUL).
- Offsets are **absolute** byte offsets from the start of the file.
- Hashes are BLAKE3, 32 bytes. The header checksum is CRC-32 (IEEE, as in zlib).

## 2. File layout

```text
offset 0                      data_offset                      index_offset
| header (128 B) | zero pad | data region: aligned blocks ... | index |
```

Mandatory ordering in v1: `128 <= data_offset`,
`data_offset + data_size <= index_offset`, `index_offset + index_size <= file_len`.
Bytes between regions, and between blocks, are padding (writers emit zeros;
readers ignore them). Bytes after the index are permitted and ignored.

The index sits at the end so a writer can stream tensor data without knowing
the final index size, then write the header last.

## 3. Header (128 bytes, fixed)

| Offset | Size | Field          | Description |
|-------:|-----:|----------------|-------------|
| 0      | 8    | `magic`        | `89 41 54 53 45 0D 0A 1A` (`\x89ATSE\r\n\x1a`) |
| 8      | 2    | `version_major`| `1`. Readers reject any other major version. |
| 10     | 2    | `version_minor`| Lowest minor version able to read the file: `3` if it uses a v1.3 code, `2` if a v1.2 code, `1` if a v1.1 code, else `0` (§4.5–4.6). Readers accept any minor version of a known major. |
| 12     | 4    | `header_size`  | `128` |
| 16     | 8    | `flags`        | Feature flags, see §3.1 |
| 24     | 4    | `alignment`    | Power of two, 1 ≤ `alignment` ≤ 2^20. Every block offset is a multiple of it. |
| 28     | 4    | reserved       | Zero |
| 32     | 8    | `data_offset`  | Start of the data region |
| 40     | 8    | `data_size`    | Length of the data region |
| 48     | 8    | `index_offset` | Start of the index |
| 56     | 8    | `index_size`   | Length of the index |
| 64     | 32   | `index_hash`   | BLAKE3 of the `index_size` bytes at `index_offset` |
| 96     | 28   | reserved       | Zero |
| 124    | 4    | `header_crc32` | CRC-32 of bytes `0..124` |

The magic is checked first, then the major version (so that a future major
version with a different header layout is reported as *unsupported*, not
*corrupt*), then the CRC.

### 3.1 Flags

- Bits 0–31: **compatible** features. Readers ignore unknown bits.
- Bits 32–63: **incompatible** features. Readers must reject unknown bits.

| Bit | Name           | Meaning |
|----:|----------------|---------|
| 0   | `BLOCK_HASHES` | Every block record carries a 32-byte BLAKE3 hash of its stored bytes. |

## 4. Index

```text
magic            [4]  "ATIX"
metadata_count   u32
metadata[]       { key: String, value: String }       // keys unique
tensor_count     u32
tensors[]        { entry_len: u32, entry: [entry_len] }
```

The index must end exactly after the last tensor entry (no trailing bytes).
`tensor_count` and `metadata_count` are rejected if they could not possibly fit
in the remaining bytes (prevents allocation attacks from forged counts).

### 4.1 Metadata

Ordered key/value pairs of UTF-8 strings. Structured values are stored as
JSON text by convention. Keys starting with `atse.` are reserved for ATSE.
Limits: key ≤ 64 KiB, value ≤ 256 MiB. The index is hashed and decoded on
every open, so large payloads belong in tensors, not metadata (§4.7).

Keys written by the SafeTensors converter:

| Key | Value |
|-----|-------|
| `atse.source.format` | `"safetensors"` |
| `atse.source.safetensors` | JSON `{file: {"header": <exact original header text>, "tensors": [names in file order]}}` |
| `atse.source.skipped_files` | JSON list of directory entries not embedded (with reason) |

### 4.2 Tensor entry

| Field             | Type                | Description |
|-------------------|---------------------|-------------|
| `name`            | String (≤ 64 KiB)   | Unique, non-empty |
| `dtype`           | u8                  | §4.4 |
| `encoding`        | u8                  | §4.5 |
| `rank`            | u8                  | 0–255; rank 0 = scalar |
| reserved          | u8                  | Zero |
| `shape`           | u64 × rank          | Row-major dimensions |
| `raw_size`        | u64                 | Bytes of the tensor's raw representation |
| `block_size`      | u64                 | Nominal raw bytes per block |
| `params_len`      | u32                 | |
| `encoding_params` | [params_len]        | Encoding-specific; empty for `Dense` |
| `block_count`     | u32                 | |
| `blocks`          | block record × count| §4.3 |
| *extension*       | rest of `entry_len` | Ignored by v1.0 readers; reserved for future minor versions |

Because every entry is length-prefixed, a later minor version can append
fields to tensor entries without breaking older readers.

### 4.3 Block record (32 bytes, +32 if `BLOCK_HASHES`)

| Field         | Type  | Description |
|---------------|-------|-------------|
| `offset`      | u64   | Absolute offset of stored bytes; multiple of `alignment` |
| `stored_size` | u64   | Bytes on disk |
| `raw_size`    | u64   | Raw bytes this block decodes to |
| `codec`       | u8    | §4.6 |
| reserved      | [7]   | Zero |
| `hash`        | [32]  | Only if `BLOCK_HASHES`: BLAKE3 of the stored bytes |

Block *i* holds raw bytes `[i * block_size, i * block_size + raw_size)` of the
tensor. Every block except the last has `raw_size == block_size`; the last has
the remainder; `block_count == ceil(raw_size / block_size)` (0 for empty
tensors). A logical tensor may therefore span any number of physical blocks,
and any raw byte range maps to its blocks by division, with no search.

The hash covers **stored** bytes so integrity can be checked without decoding.

### 4.4 DType codes

| Code | DType | Bytes | | Code | DType | Bytes |
|-----:|-------|------:|-|-----:|-------|------:|
| 0  | bool | 1 | | 8  | i64     | 8 |
| 1  | u8   | 1 | | 9  | f16     | 2 |
| 2  | i8   | 1 | | 10 | bf16    | 2 |
| 3  | u16  | 2 | | 11 | f32     | 4 |
| 4  | i16  | 2 | | 12 | f64     | 8 |
| 5  | u32  | 4 | | 13 | f8_e4m3 | 1 |
| 6  | i32  | 4 | | 14 | f8_e5m2 | 1 |
| 7  | u64  | 8 | |    |         |   |

Codes are permanent. Unknown codes are rejected.

### 4.5 Encoding codes (tensor level: how elements are represented)

| Code | Name    | Since | Meaning |
|-----:|---------|-------|---------|
| 0    | `Dense` | 1.0 | Row-major little-endian elements of `dtype`; `raw_size = numel × dtype_size` |
| 1    | `Quant` | 1.1 | Group-wise affine quantization (**lossy**). `dtype` is the logical (reconstruction) dtype and must be f16, bf16 or f32 |
| 2    | `Vq` | 1.2 | Vector codebook with per-group scales (**lossy**), ATSE-NF Adaptive; residual multi-codebook variant via params version 2 (Phase 10). Parameters, payload and reconstruction: docs/formats/NF_FORMAT_SPEC.md §2 |
| 3    | `Nra` | 1.3 | ATSE-NRA representation (**lossy**, research draft v0.1): separable LS16 scale fields with frozen state tables (SSF / SSFG), signed binary planes (SBE) or entropy-coded integer states (ECSQ). 16-byte params; payload and reconstruction: docs/formats/NRA_BINARY_FORMAT.md. Writers set `version_minor = 3` only when such a tensor is present |

Unknown encodings are rejected.

#### 4.5.1 `Quant` parameters (`encoding_params`, 8 bytes)

| Offset | Size | Field | Values |
|-------:|-----:|-------|--------|
| 0 | 1 | version | `1` |
| 1 | 1 | bits | `4`, `5` (symmetric only, since 2026-12-15), `6` (symmetric only, since 2026-12-14) or `8` |
| 2 | 1 | symmetric | `0` or `1` |
| 3 | 1 | scale dtype | `9` (f16), the only value in v1.1 |
| 4 | 4 | group_size (u32) | elements per group along the last dimension; `0` = whole row (per-channel) |

#### 4.5.2 `Quant` payload

The tensor is viewed as `[rows, cols]`: `cols` is the last dimension and
`rows` is the product of the others (rank ≥ 1, non-empty). `group = group_size`
(or `cols` if 0) must divide `cols`, and must be even for 4-bit, a multiple of
32 for 5-bit and a multiple of 16 for 6-bit.
`G = cols / group` groups per row. The payload (`raw_size` bytes) is:

1. **codes**, row-major: 8-bit = one byte per element (`i8` if symmetric, `u8`
   if asymmetric); 4-bit = two elements per byte, element `2j` in the low
   nibble and `2j+1` in the high nibble, unsigned 0..15; 6-bit = four elements
   per 3 bytes, elements `4j..4j+3` forming the little-endian 24-bit value
   `c0 | c1 << 6 | c2 << 12 | c3 << 18` (unsigned 0..63); 5-bit = 20 bytes per
   32 elements `c0..c31` (unsigned 0..31): 16 bytes `(c[j] & 15) | (c[j+16] & 15) << 4`
   (j = 0..15), then the little-endian u32 of high bits, bit j = `c[j] >> 4`. Size
   `rows·cols` (8-bit), `rows·cols·3/4` (6-bit), `rows·cols·5/8` (5-bit) or `rows·cols/2` (4-bit).
2. **scales**: `rows × G` f16. With scale dtype code `0xE6` (two-level scales; 5- / 6-bit symmetric, `group` 32 or 64,
   `cols` a multiple of 256): `rows × G` 6-bit codes (four per 3 bytes, packed as 6-bit element codes), then
   `rows × cols/256` f16 super scales; the scale of group `g` is `f16(code[g] · super[g·group / 256])`.
   Codes `0xE7` (one f16 per group) and `0xE8` (two-level scales) mean **uneven 5-bit levels** (5-bit symmetric only; 12-21):
   per 32 weights 16 bytes of 4-bit level indices `j`, two per byte in order (even weight in the low half), then a
   little-endian u32 of signs (bit i set = weight i negative). Value = ±`L[j]` × scale, with
   `L` = 3, 8, 13, 18, 24, 30, 36, 43, 51, 59, 68, 77, 88, 100, 113, 127. No code stands for zero.
3. **mins** (asymmetric only): `rows × G` f16.

Reconstruction of element `x` in group `(r, g)` with scale `s` and min `m`:

| Scheme | Formula |
|--------|---------|
| 8-bit symmetric | `x = q · s`, `q ∈ [−127, 127]` |
| 4-bit symmetric | `x = (q − 8) · s`, stored `q ∈ [1, 15]` |
| 6-bit symmetric | `x = (q − 32) · s`, stored `q ∈ [0, 63]` |
| 5-bit symmetric | `x = (q − 16) · s`, stored `q ∈ [0, 31]` |
| asymmetric | `x = q · s + m`, `q ∈ [0, 2^bits − 1]` |

`raw_size` must equal the payload size implied by the shape and parameters.
Quantized tensors cannot be exported to SafeTensors losslessly.

### 4.6 Codec codes (block level: lossless byte transform)

| Code | Name  | Since | Meaning |
|-----:|-------|-------|---------|
| 0    | `Raw` | 1.0 | Stored bytes = raw bytes; `stored_size == raw_size` |
| 1    | `Zstd` | 1.1 | One Zstandard frame of the raw bytes |
| 2    | `Lz4` | 1.1 | `u32` LE raw length, then an LZ4 *block* of the raw bytes |
| 4    | `ExpRans` | 1.2 | ATSE-NF Exact: float exponent field rANS-coded, sign + mantissa raw; dense f16/bf16/f32 only. Layout: docs/formats/NF_FORMAT_SPEC.md §1 |
| 3    | `ShuffleZstd` | 1.1 | Byte-plane shuffle by the tensor's element size (`out[k·n + i] = raw[i·e + k]`), then one Zstandard frame. Only for `Dense` tensors with element size ≥ 2; `raw_size` must be a multiple of the element size |

Unknown codecs are rejected. Codecs are per block, so incompressible blocks
can stay `Raw` (and zero-copy). A decoded block whose length differs from its
`raw_size` is corruption. All codecs are lossless.

### 4.7 Reserved tensor names

Tensor names beginning with `atse.` are reserved and are not model weights.

| Prefix | Meaning |
|--------|---------|
| `atse.file/<name>` | An embedded auxiliary file (e.g. `config.json`, `tokenizer.json`), stored as a 1-D `u8` dense tensor containing the file's exact bytes |

Converters reject source weights whose names use the reserved prefix.

## 5. Writer guarantees (v1 reference writer)

Not required by the format, but relied on for performance:

- `block_size` is a multiple of `alignment`, so the blocks of one raw tensor
  are **physically contiguous** and can be served as one zero-copy slice.
- Default `alignment` = 4096 (page/sector aligned), `block_size` = 16 MiB,
  `BLOCK_HASHES` on.
- Output is written to `<path>.tmp`, fsynced, then atomically renamed.

## 6. Validation (performed on every open)

A reader must reject the file if any of these fail:

1. Magic, major version, header CRC, `header_size`, unknown incompatible flags,
   `alignment` range.
2. Region ordering and bounds (§2), with overflow-checked arithmetic.
3. `index_hash` matches the index bytes.
4. Index decodes completely: no truncation, no trailing bytes, valid UTF-8,
   known dtype/encoding/codec codes, plausible counts.
5. Metadata keys unique; tensor names unique and non-empty.
6. For `Dense`: `raw_size == numel(shape) × dtype_size` (overflow = invalid)
   and `encoding_params` empty.
7. Block count and every block's `raw_size` match §4.3; `Raw` blocks have
   `stored_size == raw_size`; `ShuffleZstd` only on eligible tensors (§4.6).
   For `Quant`: valid parameters, float logical dtype, and `raw_size` equal to the payload size (§4.5).
8. Every block is aligned and lies within the data region.
9. No two non-empty blocks overlap (across all tensors).

Data hashes are **not** checked on open (that would read the whole file);
`verify()` checks them on demand.

## 7. Integrity and immutability

A published `.atse` file is immutable. Readers memory-map it read-only;
modifying or truncating a file while it is open is unsupported and may crash
the reader. Tools that "edit" a file must write a new file and rename it.

## 8. Compatibility policy

- **Major** version bump: incompatible layout change. Old readers refuse.
- **Minor** version bump: additions only, via compatible flags, reserved
  header bytes, or the tensor-entry extension area. Old readers still read the
  file correctly, ignoring what they don't understand.
- Anything that changes how existing data must be interpreted uses an
  incompatible flag bit, not a minor bump.
- New encoding / codec **codes** are additive: a reader that does not know a
  code rejects the file with an explicit "unknown code" error instead of
  misreading it. v1.1 introduced codes `Quant` and `Zstd`/`Lz4`/`ShuffleZstd`;
  writers set `version_minor = 1` only when such a code is used, so files
  without them remain readable by v1.0 readers.
