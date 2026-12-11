# ADR-0007: Compression: per-block lossless codecs, RTN group quantization

**Status:** accepted (Phase 4)

**Lossless.** Block codecs are chosen per block: `zstd`, `lz4`, and
`shuffle-zstd`. Shuffle-zstd splits each element into byte planes before zstd,
the same idea as Blosc's shuffle filter and recent float-weight compressors
such as ZipNN. The `auto` policy uses shuffle-zstd and falls back to raw when a
block saves less than 5%. Measured on Qwen3-0.6B BF16
(docs/benchmarks/2026-11-19-compression-qwen3-0.6b.md):

- shuffle-zstd ×1.405 (−28.8%), zstd ×1.279, lz4 ×0.999.
- LZ4 has no entropy coder and can't exploit the skewed exponent byte, so it
  is not useful for float weights. It stays available for other data.
- Raw stays the default because it is the only zero-copy path. Decoding costs
  about 1 s/GB in our first implementation.

**Lossy.** Round-to-nearest (RTN) affine quantization with f16 scales and
mins per group along the input dimension. This is the common baseline behind
GGUF Q8_0/Q4_1-style formats and the "RTN g128" rows in GPTQ/AWQ papers. The
payload layout is independent of how codes are *chosen*, so calibrated
methods (GPTQ, AWQ) can later produce the same layout without format changes.

**Measured quality** (Qwen3-0.6B-Base, WikiText-2 test, 16k tokens, ctx 1024):

- BF16 baseline ppl 12.886.
- int8 g128: 12.945 (+0.46%).
- int4 g128 asym: 17.48 (+35.7%).
- int4 g32: 15.00 (+16.4%).
- int4 per-channel: 26.74 (+107.5%).

INT8 is close to lossless in effect. RTN INT4 hurts a model this small badly;
before INT4 is a recommended default, it needs calibration (GPTQ/AWQ),
evaluation on 7B-class models, or both. Both are open roadmap items.

**Defaults.** Quantization is opt-in only. The default policy quantizes 2-D
linear weights and keeps embeddings, the (often tied) output head, norms and
biases dense. Per-tensor errors are stored in `atse.quantization` metadata.
