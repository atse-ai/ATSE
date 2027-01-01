# ATSE Local

Run open-weight models on your own computer with the ATSE engine: no account, no cloud.

```
pip install "atse[local,app]"
atse                                           # the terminal app: chat, models and settings (/help)
```

`atse` reads your PC (GPUs, free VRAM, RAM, CPU), recommends the models that suit it, and opens the last model you
used. Type to chat; commands start with `/`:

```
/models            models for this PC, best first (fits the GPU / GPU + RAM / too big)
/pull <model>      download one (the file is picked for your VRAM + RAM)
/use <model>       open a model          /setup   the settings chosen for this PC, and why
/set context 65536 | device 1 | users 4 | thinking on | system <text> | auto
/serve [port]      OpenAI-compatible API with the fitted settings      /stop
/picture <file>    show the model a picture with your next message (models with a picture network)
/new  /undo  /stats  /doctor  /list  /rm <model>  /app  /quit
```

Settings are fitted to the machine: the GPU with the most room, the whole model in VRAM when it fits (the input
embedding moves to system RAM when that makes it fit), else for MoE models the most-used experts on the GPU and the
rest in RAM run by the CPU, the longest context up to 32K that keeps that placement, and for `/serve` as many users
as fit (up to 8). Anything you `/set` is kept for next time.

The same things as one-off commands:

```
atse app                                       # the desktop app: models, convert, chat
atse doctor                                    # your GPU, memory, what fits and which models suit it
atse models                                    # ready ATSE models
atse pull qwen3-8b:b4                          # download one (resumes, checks sha256)
atse pull someone/some-model-atse[:file]       # any Hugging Face repo with .atse files (atse.json: memory facts)
atse link install                              # atse:// links on web pages open the app (it asks first)
atse quants Qwen/Qwen3-8B                      # sizes of each quant for any Hugging Face model
atse-local convert Qwen/Qwen3-8B --quant int4-g64
atse run qwen3-8b:int4-g64                     # the terminal app with this model open
atse serve qwen3-8b:int4-g64                   # OpenAI-compatible API at http://127.0.0.1:8080/v1
```

## An agent in your folder

```
atse agent qwen3.6-35b-a3b --folder ./my-project
```

The model lists, searches and reads the files of that one folder, and changes them after you said yes to each change; `/undo` puts a whole job back. Commands run
only when you say yes to that command. `--helpers 3` lets it hand parts of a question to helpers that read at the same time; on one card the model alone was faster on the reading job we timed, so this is off unless you ask for it. `--read-only` takes changes and commands away.

## Quant types

Smaller quants use less memory and run faster; larger ones answer better. `convert` without `--quant` picks the
best one that fits your GPU.

| Quant | Bits / weight | Notes |
|---|---|---|
| `bf16` | 16 | original weights, lossless |
| `int8` | ~8.3 | close to lossless |
| `int4-g32` | ~5 | best plain 4-bit |
| `int4-g64` | ~4.5 | good default |
| `mixed-4.5` | ~4.5 | 4/8-bit per tensor, chosen by measured error |
| `gptq-int4` | ~4.25 | calibrated 4-bit (made on an NVIDIA GPU) |
| `int4` | ~4.25 | smallest plain 4-bit |
| `vq2` | ~2.25 | 2-bit vector quantization, for low memory (made on an NVIDIA GPU) |

Ready models in the catalog use ATSE's own 4-bit grid (`b4`), which gives the best quality per byte.

## Where things go

Models are stored in `~/.atse/models/<name>/<quant>/` (set `ATSE_HOME` to move it). `HF_TOKEN` is used for gated
Hugging Face models; `HF_ENDPOINT` selects a mirror; `ATSE_CATALOG_URL` points to a newer catalog.

## Engines

- **NVIDIA:** the native CUDA engine.
- **AMD, Intel and Apple GPUs:** the any-GPU engine (`atse-anygpu`, Vulkan / DX12 / Metal), used by itself when there is no
  NVIDIA card the CUDA engine runs on (GTX 16 / RTX 20 and newer). Same app, chat and API; one user at a time, no
  mixture-of-experts models, no fixed JSON answers. To try it next to an NVIDIA card: `atse run <model> --backend portable`,
  or `ATSE_BACKEND=portable` for every command.
- **No GPU:** chat on the CPU is not available yet.

`serve` answers one request at a time and listens on 127.0.0.1 by default. There is no authentication, so do not
expose it to a network you do not trust.

License: MIT. Each model keeps its own license (shown by `atse-local models`).
