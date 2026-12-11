# ADR-0001: Index at end of file, header written last, atomic publish

**Status:** accepted (Phase 1)

**Context.** A converter must handle tensors larger than RAM, and the index size
(names, block lists) is unknown until every tensor is written.

**Decision.** Layout is `header | data | index`. The writer writes a zeroed
header, streams blocks, appends the index, then seeks back and writes the real
header (with index hash and CRC). Output goes to `<path>.tmp`, is fsynced, and
renamed over the target.

**Consequences.** Constant writer memory (one block). A crash never leaves a
plausible-but-wrong file at the final path: the temp file has a zero header,
which fails the magic check. Reading the index needs one extra seek, which is
negligible next to model data.
