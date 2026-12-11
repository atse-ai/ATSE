# ADR-0003: Integrity: CRC32 header, BLAKE3 index, optional BLAKE3 per block

**Status:** accepted (Phase 1)

**Decision.**
- Header: CRC-32. It is cheap, catches accidental damage and is checked on every open.
- Index: BLAKE3 stored in the header and checked on every open. Every offset is
  trusted only after this passes, plus full structural validation.
- Blocks: optional BLAKE3 of the stored bytes (default on), checked by
  `verify()`. It is not checked on open, because that would read the whole model.

**Why BLAKE3:** fast (2.9 GiB/s single-thread measured here; it parallelizes
if needed), cryptographic strength, and a small, well-maintained crate.

**Note:** these hashes detect corruption. They do not authenticate the file.
Signatures would be a separate, future feature.
