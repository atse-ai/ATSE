# Contributing

Thanks for helping. Issues and pull requests are welcome.

- **Bugs:** open an issue with your OS, GPU, driver / CUDA version, the command you ran and its full output
  (`atse-local doctor` shows most of this).
- **Pull requests:** keep them focused on one change, add or update tests, and run `cargo test --workspace` and
  `python -m pytest python/tests` before sending.
- **Hot paths** (kernels, decode loops, file parsing) belong in Rust / CUDA; Python orchestrates.
- **Licensing:** contributions are accepted under Apache-2.0 (see LICENSE). Only add model weights, data or code you
  have the right to share.
