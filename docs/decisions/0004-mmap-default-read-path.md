# ADR-0004: Memory-mapped reading as the default access path

**Status:** accepted (Phase 1)

**Decision.** `AtseFile::open` maps the file read-only via `memmap2`. Raw
tensors are returned as `Cow::Borrowed` slices of the mapping, and partial reads
touch only the pages they need.

**Consequences.** Opening is O(index) (about 4 ms measured), not O(model). The OS
page cache handles caching and eviction until the Phase 5 memory engine takes
over. `Mmap::map` is the only `unsafe` call in the workspace and is isolated in
`reader.rs::map_file`. Its invariant is that files are immutable while open
(FORMAT_SPEC §7). Files over the address space are rejected, which is not a
practical limit on 64-bit hosts. An explicit pread-based reader stays on the
roadmap for direct I/O (`FILE_FLAG_NO_BUFFERING` / `O_DIRECT`) and GPU-direct
paths.
