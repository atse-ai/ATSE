"""Memory budgeting helpers (thin wrappers over the Rust memory engine)."""
from __future__ import annotations

import re
from typing import Any

from . import _atse

_LAYER = re.compile(r"(?:^|\.)layers\.(\d+)\.")


def system_memory() -> dict[str, int] | None:
    """Physical RAM in bytes: ``{"total": ..., "available": ...}``."""
    m = _atse.system_memory()
    return None if m is None else {"total": m[0], "available": m[1]}


def plan(model, *, device_total_bytes: int, max_tokens: int = 4096, batch: int = 1,
         kv_bytes_per_elem: int = 2, prefill_chunk: int = 512, reserved_bytes: int = 600 << 20,
         safety_fraction: float = 0.05, embedding_on_host: bool = True) -> dict[str, Any]:
    """Plan VRAM placement for an :class:`atse.Model` with a Hugging Face config.

    Weight sizes are the bytes *as stored* (quantized payloads stay quantized
    on the GPU when executed by the quantized kernels). KV cache, activations
    and a fixed reserve for the CUDA context / cuBLAS workspace are budgeted
    first. Returns the plan dict; ``notes`` explains any offloading.
    """
    cfg = model.config()
    if not cfg:
        raise ValueError("model has no embedded config.json")
    heads = cfg["num_attention_heads"]
    head_dim = cfg.get("head_dim") or cfg["hidden_size"] // heads
    n_layers = cfg["num_hidden_layers"]
    layer_bytes = [0] * n_layers
    global_bytes = 0
    for name in model.keys():
        size = model.tensor_info(name)["raw_size"]
        m = _LAYER.search(name)
        if m and int(m.group(1)) < n_layers:
            layer_bytes[int(m.group(1))] += size
        elif embedding_on_host and "embed_tokens" in name:
            continue  # gathered on the host, only selected rows are uploaded
        else:
            global_bytes += size
    if embedding_on_host and cfg.get("tie_word_embeddings") and not any("lm_head" in n for n in model.keys()):
        # Tied output head: the embedding matrix is still needed on the GPU for logits.
        global_bytes += sum(model.tensor_info(n)["raw_size"] for n in model.keys() if "embed_tokens" in n)
    return _atse.plan_placement(
        n_layers, cfg["hidden_size"], cfg["intermediate_size"], heads,
        cfg.get("num_key_value_heads", heads), head_dim, cfg["vocab_size"], max_tokens, batch,
        kv_bytes_per_elem, prefill_chunk, device_total_bytes, reserved_bytes, safety_fraction,
        layer_bytes, global_bytes)
