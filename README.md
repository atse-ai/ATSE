<p align="center">
  <img src="docs/brand/atse-ai-logo.svg" alt="ATSE AI" width="360">
</p>

<p align="center"><b>Run powerful models on your own computer.</b><br>
A model format and engine built for consumer GPUs, with a desktop app and a CLI.</p>

<p align="center">
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-1240e0"></a>
</p>

---

ATSE stores and runs large language models on the GPU you already have. It is three things:

- **A model format (`.atse`)**: a versioned container with aligned blocks, per-block codecs, BLAKE3 hashes, and the
  model's config, tokenizer and license files embedded.
- **Engines that run models in that format directly**: a native CUDA engine for NVIDIA, a portable engine for AMD,
  Intel, NVIDIA and Apple GPUs, a Rust core and a Python API.
- **ATSE Local**: a desktop app and a CLI to download ready ATSE models, chat with them, and serve them as a local
  OpenAI-compatible API.

Most stacks expand a model into another representation when they load it. ATSE keeps each weight matrix in the form
it was stored in and executes it in that form, so what is on disk is what is in GPU memory.

<p align="center"><img src="docs/images/atse_local/app_home.png" alt="ATSE Local: chat home" width="820"></p>

## Quick start

Install (no cloning, no admin rights). NVIDIA cards from GTX 16 / RTX 20 on use the CUDA engine (driver 580 or
newer). AMD, Intel, Apple and older NVIDIA graphics use the portable engine: one user at a time, no mixture-of-experts
models yet:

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
atse app                                       # the desktop app: models, downloads, chat
atse doctor                                    # your GPU, memory, and which models suit this PC
atse models                                    # the ready ATSE models
atse pull qwen3.6-35b-a3b:quality              # download one (resumes, checks the SHA-256)
atse run qwen3.6-35b-a3b:quality               # the terminal app with this model open
atse serve qwen3.6-35b-a3b:quality             # OpenAI-compatible API at http://127.0.0.1:8080/v1
```

No account and no cloud. Ready-made ATSE models come from [huggingface.co/atse-ai](https://huggingface.co/atse-ai)
(`/models`, `/pull`); downloads resume when interrupted and are checked (SHA-256) before use.

**Where models go.** By default `~/.atse/models/`. Big models need tens of GB, so you can pick another drive:

```
atse config                              # the folders in use and the free space on each
atse config models-dir D:\AI\models    # new downloads go here
atse move-models D:\AI\models          # move the models you have (copied, checked, then deleted) and use the folder
```

Inside `atse`: `/folders`, `/set models-dir <folder>`, `/move-models <folder>`; in the desktop app: This computer >
Storage. At install time: `-ModelsDir D:\AI\models` (Windows) or `--models-dir <folder>` (Linux, macOS). Every
download checks the free space first. `ATSE_MODELS_DIR` (the models folder) and `ATSE_HOME` (settings
and the default models folder) override the settings.

> **Status: early.** Developers can also build from source (below); `pip install "atse[local,app]"` from a source
> checkout gives the same commands.

| Models | This computer |
|---|---|
| <img src="docs/images/atse_local/app_models.png" alt="Models" width="270"> | <img src="docs/images/atse_local/app_this_computer.png" alt="This computer" width="270"> |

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
- **Model families:** Llama, Mistral, Qwen3, hybrid linear-attention models (Gated DeltaNet + gated attention, such as Qwen3.6)
  and Qwen4 (experts split between GPU and RAM, its word table read from the SSD).
- **Memory is checked before loading:** a model either fits in GPU memory or loading stops with a clear message,
  instead of silently spilling to system RAM.
- **Portable engine (`portable/`):** the same files on AMD, Intel, NVIDIA and Apple GPUs through wgpu (Vulkan, DX12,
  Metal).
- **Ready-made models only:** ATSE runs ATSE model files downloaded from the
  [atse-ai Hugging Face page](https://huggingface.co/atse-ai); there is no converter in this package.

## In your own program

Python, JavaScript, C, C++, Rust and C# can run a model directly, without a server: [libraries/README.md](libraries/README.md). Free for up to 8 requests
at the same time, also for companies. NVIDIA cards, Windows and Linux.

```python
from atse_engine import Model

with Model("model.atse") as model:
    print(model.complete(messages=[{"role": "user", "content": "Hello"}]).text)
```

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
| `crates/atse-compression`, `atse-nf` | Lossless codecs, group quantization, exponent-rANS |
| `crates/atse-nra` | NRA payloads: parse, validate, reconstruct, CPU arithmetic |
| `crates/atse-memory`, `atse-optimizer` | Memory budgets, VRAM planner, mixed-precision planning |
| `crates/atse-cuda`, `cuda/` | CUDA backend: C ABI, kernels, Rust bindings |
| `crates/atse-runtime` | CUDA inference engine, sampling, speculative decoding |
| `crates/atse-python`, `python/atse` | Python bindings, package and `atse` CLI |
| `python/atse_local` | ATSE Local: CLI, desktop app, model store, catalog, local server |
| `libraries/` | The engine for your own programs: Python, JavaScript, C, C++, Rust, C# |
| `portable/` | Any-GPU engine (wgpu), separate Cargo workspace |
| `docs/` | Design decisions, brand files, screenshots |

The file format is specified in [FORMAT_SPEC.md](FORMAT_SPEC.md); the design is in [ARCHITECTURE.md](ARCHITECTURE.md).

## Security

`atse-local serve` and the model server listen on 127.0.0.1 and have no authentication: do not expose them to a
network you do not trust. To report a vulnerability, see [SECURITY.md](SECURITY.md).

## License

MIT, see [LICENSE](LICENSE). Versions up to 0.1.10 were released under Apache-2.0. Each model keeps its own license (shown by `atse-local models`). The bundled
fonts (Space Grotesk, Inter) are under the SIL Open Font License, see
[python/atse_local/app/static/FONTS_LICENSE.txt](python/atse_local/app/static/FONTS_LICENSE.txt).
