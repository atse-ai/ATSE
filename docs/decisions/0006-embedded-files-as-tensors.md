# ADR-0006: Embed auxiliary model files as reserved tensors, not metadata

**Status:** accepted (Phase 3)

**Context.** A Hugging Face model directory has ~10 MB of non-weight files
(`tokenizer.json`, `vocab.json`, `merges.txt`, ...). The first implementation
stored them as metadata strings (base64 for binary files). Measured on
Qwen3-0.6B: `File()` open took 10.6 ms, almost all spent hashing and decoding
those 10 MB inside the index, making ATSE open 3x slower than SafeTensors
(17.9 ms vs 5.6 ms).

**Decision.** Store each file as a 1-D `u8` tensor named `atse.file/<name>`
(reserved `atse.` namespace, FORMAT_SPEC §4.7). The Python `Model.keys()`
hides reserved tensors; `Model.files()` / `read_file()` expose them.

**Consequences.** Open dropped to 7.3 ms (median of 4 warm runs; SafeTensors
5.6 ms). Embedded files get per-block BLAKE3 like weights, are read lazily,
and binary files need no base64. Tensor enumeration in tools must skip the
reserved prefix (`is_reserved_tensor`).
