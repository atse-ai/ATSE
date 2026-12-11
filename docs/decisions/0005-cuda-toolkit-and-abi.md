# ADR-0005: CUDA toolkit selection and C ABI boundary

**Status:** accepted (Phase 0)

**Context.** The primary GPU is an RTX 5070 Ti (sm_120). CUDA 12.4 cannot
compile for sm_120, and CUDA 13.x dropped sm_50–sm_72. The build machine has
VS Build Tools without CUDA MSBuild integration.

**Decision.**
- The default toolkit is the newest one installed (13.2 here), configurable
  via `-CudaRoot`.
- Default `ATSE_CUDA_ARCHS = 75-real;86-real;89-real;120`.
- Build with CMake + Ninja under vcvars64.
- Rust talks to CUDA only through `atse_cuda.h` (C ABI, versioned). CUDA is
  never a build dependency of the Rust workspace.

**Consequences.** CPU-only builds need no NVIDIA software. Supporting pre-Turing
GPUs would require a separate CUDA 12.x build, which is out of scope for now.
