# ADR-0008: CUDA-graph decode, cuBLAS prefill attention, fused projections

**Status:** accepted (Phase 8)

**Context.** Profiling (docs/benchmarks/2026-11-20-optimization.md) showed
that decode was launch-bound: the CPU took 6.8 ms/token to enqueue about 600
launches, against 7.4 ms of wall time. Prefill was attention-bound: 82% of a
512-token prefill.

**Decision.**
- Capture the single-token decode step once in a CUDA graph and replay it.
  Kernels take sequence-dependent sizes from device memory, and attention
  gets a fixed upper bound. cuBLAS gets a fixed workspace. Capture is
  serialized against device-wide operations by a process-wide lock. A failed
  capture disables graphs for that engine (eager fallback) instead of failing
  inference.
- Use cuBLAS strided-batched SGEMM for attention at ≥ 16 tokens, and keep the
  direct kernels for decode, where they are graph-friendly and the problem is tiny.
- Fuse q/k/v and gate/up when they share an encoding. Load them separately
  otherwise, so mixed-precision files always run. The planner ties these
  groups by default.
- Add a BF16 GEMV for m ≤ 4 to avoid the f32→bf16 conversion launch.

**Consequences.** BF16 decode ×1.6–1.9, INT4 ×1.4–1.65; prefill ×3.8–4.2
(measured). The decode graph must be recaptured if the engine's buffers
change; they are fixed for an engine's lifetime. Kernel fusion is the next
lever.
