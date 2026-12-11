# ADR-0002: Fixed-size, aligned, contiguous blocks with per-block codec

**Status:** accepted (Phase 1)

**Context.** Partial loading, block-level compression, block-level caching
(Phase 5) and integrity checks all need a physical unit smaller than a tensor.

**Decision.** Each tensor is split into blocks of `block_size` raw bytes (the
last one shorter). Block *i* covers raw bytes `[i·block_size, …)`, so locating
a byte is a division. Blocks start at `alignment` (default 4 KiB) and the
writer keeps `block_size` a multiple of it, so the blocks of a raw tensor are
contiguous. Each block has its own codec.

**Consequences.** Zero-copy slices for uncompressed tensors. With compression,
offset lookup is still O(1). Incompressible blocks can stay raw. The cost is
up to `alignment − 1` bytes of padding per tensor (under 1.2 MB for 300 tensors
at 4 KiB), plus a 32 or 64-byte index record per block.

Default 16 MiB blocks: big enough that per-block overhead and hashing calls
don't matter, small enough to be a sensible cache, prefetch and compression
unit. To be revisited with Phase 4 and 5 measurements.
