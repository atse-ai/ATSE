# ATSE Local

Run open-weight models on your own computer with the ATSE engine: no account, no cloud.

```
pip install "atse[local,app]"
atse-local app                                 # the desktop app: models, convert, chat
atse-local doctor                              # your GPU, memory and what fits
atse-local models                              # ready ATSE models
atse-local pull qwen3-8b:b4                    # download one (resumes, checks sha256)
atse-local quants Qwen/Qwen3-8B                # sizes of each quant for any Hugging Face model
atse-local convert Qwen/Qwen3-8B --quant int4-g64
atse-local run qwen3-8b:int4-g64               # chat in the terminal
atse-local serve qwen3-8b:int4-g64             # OpenAI-compatible API at http://127.0.0.1:8080/v1
```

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
- **AMD, Intel and Apple GPUs:** the any-GPU engine (`atse-anygpu`, Vulkan / DX12 / Metal).
- **No GPU:** chat on the CPU is not available yet.

`serve` answers one request at a time and listens on 127.0.0.1 by default. There is no authentication, so do not
expose it to a network you do not trust.

License: Apache-2.0. Each model keeps its own license (shown by `atse-local models`).
