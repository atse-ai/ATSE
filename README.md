<p align="center">
  <img src="docs/brand/atse-ai-logo.svg" alt="ATSE AI" width="360">
</p>

<p align="center"><b>Run powerful models on your own computer.</b><br>
A model format and engine built for consumer GPUs, with a desktop app and a CLI.</p>

<p align="center">
  <a href="LICENSE"><img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-1240e0"></a>
</p>

---

ATSE stores and runs large language models on the GPU you already have. It is three things:

- **A model format (`.atse`)**: a versioned container with aligned blocks, per-block codecs, BLAKE3 hashes, and the
  model's config, tokenizer and license files embedded.
- **Engines that run models in that format directly**: a native CUDA engine for NVIDIA, a portable engine for AMD,
  Intel, NVIDIA and Apple GPUs, a Rust core and a Python API.
- **ATSE Local**: a desktop app and a CLI to download ready models, convert any Hugging Face model with the quant
  type you pick, chat with it, and serve it as a local OpenAI-compatible API.

Most stacks expand a model into another representation when they load it. ATSE keeps each weight matrix in the form
it was stored in and executes it in that form, so what is on disk is what is in GPU memory.

<p align="center"><img src="docs/images/atse_local/app_home.png" alt="ATSE Local: chat home" width="820"></p>

## Quick start

Install (no cloning, no admin rights). Windows and Linux use the CUDA engine (NVIDIA GPU, driver 580 or newer);
macOS (Apple Silicon) uses the CPU engine:

```
# Windows (PowerShell)
irm https://raw.githubusercontent.com/atse-ai/ATSE/main/install.ps1 | iex

# Linux and macOS
curl -fsSL https://raw.githubusercontent.com/atse-ai/ATSE/main/install.sh | sh
```

For the desktop app as well: `& ([scriptblock]::Create((irm https://raw.githubusercontent.com/atse-ai/ATSE/main/install.ps1))) -App`
on Windows (adds a Start menu entry), `... | sh -s -- --app` on Linux and macOS. The installer puts everything in one folder
(`%LOCALAPPDATA%\atse` or `~/.local/share/atse`, with its own Python) and adds `atse` to your PATH.

Then open a new terminal and type:

```
atse
```

`atse` reads your PC (GPUs, free VRAM, RAM, CPU), recommends the models that suit it, and opens a chat. Commands
start with `/`: `/models` (best for this PC first), `/pull <model>`, `/use <model>`, `/setup` (the settings chosen for
this PC and why), `/set context 65536`, `/serve` (OpenAI-compatible API), `/help`.

Settings are fitted to the machine: the GPU with the most room, the whole model in VRAM when it fits, otherwise (for
mixture-of-experts models) the most-used experts on the GPU and the rest in system RAM run by the CPU, the longest
context that keeps that placement, and as many API users as fit.

One-off commands work too:

```
atse app                                       # the desktop app: models, convert, chat
atse doctor                                    # your GPU, memory, and which models suit this PC
atse quants Qwen/Qwen3-8B                      # the size of each quant for any Hugging Face model
atse-local convert Qwen/Qwen3-8B --quant int4-g64
atse run qwen3-8b:int4-g64                     # the terminal app with this model open
atse serve qwen3-8b:int4-g64                   # OpenAI-compatible API at http://127.0.0.1:8080/v1
```

No account and no cloud: models are stored in `~/.atse/models/` (set `ATSE_HOME` to move it). Ready-made ATSE models
on Hugging Face (`/models`, `/pull`) are being prepared.

> **Status: early.** Developers can also build from source (below); `pip install "atse[local,app]"` from a source
> checkout gives the same commands.

| Models | Convert | This computer |
|---|---|---|
| <img src="docs/images/atse_local/app_models.png" alt="Models" width="270"> | <img src="docs/images/atse_local/app_convert.png" alt="Convert" width="270"> | <img src="docs/images/atse_local/app_this_computer.png" alt="This computer" width="270"> |

## Quant types

Smaller quants use less memory and run faster; larger ones answer better. `convert` without `--quant` picks the best
one that fits your GPU.

| Quant | Bits / weight | Notes |
|---|---|---|
| `bf16` | 16 | original weights, lossless |
| `int8` | ~8.3 | close to lossless |
| `int4-g32` | ~5 | best plain 4-bit |
| `int4-g64` | ~4.5 | good default |
| `mixed-4.5` | ~4.5 | 4/8-bit per tensor, chosen by measured error |
| `gptq-int4` | ~4.25 | calibrated 4-bit (GPTQ; made on an NVIDIA GPU) |
| `int4` | ~4.25 | smallest plain 4-bit |
| `vq2` | ~2.25 | 2-bit vector quantization for low memory (made on an NVIDIA GPU) |

## What the engine does

- **Formats run as stored:** bf16, int8 / int4 group quantization, vector codebooks, and the NRA family (learned
  2–8-bit state tables with group modifiers, sign-bit planes, entropy-coded states decoded on the GPU).
- **Lossless compression:** shuffle-zstd and an exponent-rANS codec, bit-exact.
- **CUDA engine:**
  - int8-activation kernels for decode and int8 tensor-core matrix kernels for prompts;
  - flash attention on tensor cores;
  - an 8-bit KV cache for long contexts;
  - CUDA graphs for decode;
  - YaRN context extension;
  - speculative decoding;
  - several chat sequences batched together.
- **Model families:** Llama, Mistral, Qwen3, and hybrid linear-attention models (Gated DeltaNet + gated attention).
- **Memory is checked before loading:** a model either fits in GPU memory or loading stops with a clear message,
  instead of silently spilling to system RAM.
- **Portable engine (`portable/`):** the same files on AMD, Intel, NVIDIA and Apple GPUs through wgpu (Vulkan, DX12,
  Metal).
- **Interoperability:** SafeTensors and Hugging Face folders in, byte-identical SafeTensors out; GGUF import / export.

## Build from source

Requirements: Rust (stable), Python 3.10+, and for NVIDIA GPUs the CUDA toolkit (12.8 or newer for RTX 50 cards).

**Windows**

```powershell
# CUDA engine (builds cuda\build\atse_cuda.dll)
powershell -ExecutionPolicy Bypass -File scripts\build_cuda.ps1

# Python package and CLI
py -m venv .venv
.venv\Scripts\pip install maturin pytest
cd python; ..\.venv\Scripts\maturin develop --release --extras local,app

# Portable engine (no CUDA needed)
cd portable; cargo build --release; .\target\release\atse-anygpu devices
```

**Linux**

```bash
scripts/build_linux.sh      # CUDA engine + Python package in .venv-linux
```

Tests: `cargo test --workspace` (CPU) and `python -m pytest python/tests`. GPU tests skip themselves when no CUDA
engine is found.

## Repository layout

| Path | Contents |
|---|---|
| `crates/atse-core`, `atse-format` | Types; encode / decode / validate of the format |
| `crates/atse-storage`, `atse-shards` | Writer, memory-mapped reader, verification; multi-file models |
| `crates/atse-convert` | SafeTensors / Hugging Face folders to and from ATSE |
| `crates/atse-compression`, `atse-nf` | Lossless codecs, group quantization, exponent-rANS |
| `crates/atse-nra` | NRA payloads: parse, validate, reconstruct, CPU arithmetic |
| `crates/atse-memory`, `atse-optimizer` | Memory budgets, VRAM planner, mixed-precision planning |
| `crates/atse-cuda`, `cuda/` | CUDA backend: C ABI, kernels, Rust bindings |
| `crates/atse-runtime` | CUDA inference engine, sampling, speculative decoding |
| `crates/atse-python`, `python/atse` | Python bindings, package and `atse` CLI |
| `python/atse_local` | ATSE Local: CLI, desktop app, model store, catalog, local server |
| `portable/` | Any-GPU engine (wgpu), separate Cargo workspace |
| `docs/` | Design decisions, brand files, screenshots |

The file format is specified in [FORMAT_SPEC.md](FORMAT_SPEC.md); the design is in [ARCHITECTURE.md](ARCHITECTURE.md).

## Security

`atse-local serve` and the model server listen on 127.0.0.1 and have no authentication: do not expose them to a
network you do not trust. To report a vulnerability, see [SECURITY.md](SECURITY.md).

## License

Apache-2.0, see [LICENSE](LICENSE). Each model keeps its own license (shown by `atse-local models`). The bundled
fonts (Space Grotesk, Inter) are under the SIL Open Font License, see
[python/atse_local/app/static/FONTS_LICENSE.txt](python/atse_local/app/static/FONTS_LICENSE.txt).
