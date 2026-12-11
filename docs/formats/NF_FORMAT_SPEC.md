# ATSE-NF Format Specification (v1.2 additions)

ATSE-NF is **not a separate container**. It is a set of additive codes in the
existing ATSE container (FORMAT_SPEC.md), introduced in format v1.2. All the
container's properties carry over unchanged:
- versioned 128-byte header with CRC-32;
- index with BLAKE3 hash;
- metadata;
- tensor index with name, dtype and shape;
- block index with offsets, sizes and per-block BLAKE3;
- alignment;
- random and partial access;
- structural validation.

This keeps the logical tensor (name, logical dtype, shape) separate from its
physical encoding (the tensor-level *encoding*) and its storage (block
*codecs*). No field depends on a GPU or an execution backend.

| Code | Kind | Name | Lossless | Since | Defined in |
|---:|---|---|:-:|---|---|
| codec 4 | block codec | `ExpRans` (ATSE-NF Exact) | ✅ | 1.2 | §1 |
| encoding 2 | tensor encoding | `Vq` (ATSE-NF Adaptive, vector codebook) | ❌ | 1.2 | §2 |

Existing codes (codec 0–3, encoding 0–1) are unchanged.

## 1. Codec 4 — `ExpRans` (exact)

**Applies to:** blocks of `Dense` tensors with dtype f16, bf16 or f32. A
writer must not use it for other tensors; readers reject such blocks.

Each block is self-contained (random access per block):

```text
mode: u8
  0 -> raw: the block's raw bytes follow verbatim (used when coding would not shrink the block)
  1 -> coded:
       exponent stream (§1.1)
       remainder bytes (§1.2)
```

### 1.1 Exponent stream (static rANS)

```text
n_syms: u16                      number of distinct exponent symbols present
(sym: u8, freq: u16) × n_syms    frequencies sum to 4096 (12-bit precision)
state: u32 (LE)                  final encoder state
bytes…                           renormalization bytes, read forwards
```

Symbols are the exponent fields: 8 bits for bf16 and f32, 5 bits for f16. The
decoder is standard rANS with `L = 2^23` and byte-wise renormalization. A
decoder must reject:
- frequencies that do not sum to 4096;
- a stream that ends early;
- a final state ≠ `L`.

### 1.2 Remainder

Everything except the exponent, per element, in element order:

| dtype | remainder | layout |
|---|---|---|
| bf16 | sign (1) + mantissa (7) | 1 byte: `sign << 7 | mantissa` |
| f16 | sign (1) + mantissa (10) | 11-bit values, bit-packed LSB-first: value = `mantissa | sign << 10` |
| f32 | sign (1) + mantissa (23) | 3 bytes LE: value = `mantissa | sign << 23` |

Reconstruction reassembles sign, exponent and mantissa bit-exactly. NaN
payloads, infinities, signed zeros and subnormals are preserved.

## 2. Encoding 2 — `Vq` (adaptive, lossy)

`dtype` is the **logical** (reconstruction) dtype: f16, bf16 or f32.
`encoding_params` is 8 bytes:

| Offset | Size | Field | Constraint |
|---:|---:|---|---|
| 0 | 1 | version | `1` (single codebook) or `2` (residual, Phase 10) |
| 1 | 1 | `dim` | 1..16 elements per vector |
| 2 | 1 | `index_bits` | 1..16; codebook size `K = 2^index_bits` |
| 3 | 1 | version 1: reserved, `0`; version 2: `stages` S | version 2: 2..4 |
| 4 | 4 | `group` (u32) | > 0, multiple of `dim`; elements per scale |

Version 1 means S = 1. Writers use version 1 whenever S = 1, so files
without residual tensors stay readable by v1.2 readers. A version-2 tensor
is rejected by readers that predate it (unknown params version), never
misread.

The tensor is viewed as `[rows, cols]`: `cols` is the last dimension and
`rows` the product of the others. `cols % group == 0` is required.

Payload (the tensor's raw byte stream, `raw_size` bytes):
1. **indices**: for each stage s = 0..S−1 in order, `rows × cols/dim`,
   row-major. u8 if `index_bits ≤ 8`, else u16 LE.
2. **scales**: `rows × cols/group`, f16.
3. **codebooks**: for each stage, `K × dim` f16 (row `c` is codeword `c`).

Reconstruction of element `(r, j)`, with `v = j / dim`:
`x = (Σ_{s=0}^{S−1} codebook_s[idx_s[r, v]][j mod dim]) · scale[r, j / group]`.
The sum runs over the stages in order, in f32, then is multiplied by the
scale and rounded to the logical dtype. The CPU decoder and the GPU kernels
are bit-identical under this rule.

Validation:
- `raw_size` must equal `indices + scales + codebooks` bytes.
- Writers must reject indices ≥ K; decoders must report them as corruption.

**Bits per element**: `S·index_bits / dim + 16 / group + 16·S·K·dim / (rows·cols)`.

Fused execution in the reference CUDA backend (ABI v5): `index_bits = 8`,
`dim ∈ {4, 8}`, S ≤ 4, `cols` and `group` multiples of `4·dim`. Other
parameters use the generic dequantize-then-GEMM path.

The encoding fixes only how values are *reconstructed*. How indices and
codebooks are *chosen* (k-means, GPTQ-style error feedback, fine-tuning) is
up to the producer, and is recorded in the `atse.quantization` metadata.

## 3. Metadata

Producers of lossy encodings write `atse.quantization` (JSON). Its keys:
- `method` (string)
- parameters
- `calibration` (dataset, sample count, length, seed)
- `quantized_bits_per_weight`
- `tensors` (per-tensor error statistics)

Readers must not depend on it to decode.

## 4. Versioning

A file uses `version_minor = 2` exactly when it contains codec 4 or
encoding 2. Files without them keep their earlier minor version, so older
readers can still read them.
