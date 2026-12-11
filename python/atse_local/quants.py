"""The quant menu for converting a Hugging Face model, size estimates, and the default choice for this machine.

Smaller quants use less memory and run faster; larger ones answer better. Sizes are estimates from the model's
config (parameter count, vocabulary, tied head); the real size is printed after the conversion.
"""
from __future__ import annotations

import json
import os

# name -> how it is made and bits per quantized weight (scales included). Order: best quality first.
QUANTS: dict[str, dict] = {
    "bf16": {"bits": 16.0, "how": "lossless", "desc": "original weights, lossless (largest)"},
    "int8": {"bits": 8.25, "how": "convert", "quant": "int8", "desc": "8-bit, close to lossless"},
    "int4-g32": {"bits": 5.0, "how": "convert", "quant": "int4-g32", "desc": "4-bit, small groups: best 4-bit RTN"},
    "int4-g64": {"bits": 4.5, "how": "convert", "quant": "int4-g64", "desc": "4-bit, groups of 64 (good default)"},
    "mixed-4.5": {"bits": 4.5, "how": "mixed", "target_bits": 4.5,
                  "desc": "per-tensor 4/8-bit mix chosen by measured error at 4.5 bits on average"},
    "gptq-int4": {"bits": 4.25, "how": "gptq", "method": "gptq-int4",
                  "desc": "4-bit GPTQ with calibration (better than int4, needs a GPU and time)"},
    "int4": {"bits": 4.25, "how": "convert", "quant": "int4", "desc": "4-bit, groups of 128 (smallest plain 4-bit)"},
    "vq2": {"bits": 2.25, "how": "gptq", "method": "gptq-vq", "vq_bits": 2,
            "desc": "2-bit vector quantization: smallest, for low-memory machines, lower quality"},
}
NEEDS_GPU = {"gptq-int4", "vq2"}
MARGIN_MIB = 768          # engine workspace, CUDA context and the desktop


def model_shape(config: dict) -> dict:
    """Parameter counts from a HF config.json (text part; nested text_config is followed)."""
    c = config.get("text_config") or config
    h = int(c.get("hidden_size") or 0)
    layers = int(c.get("num_hidden_layers") or 0)
    vocab = int(c.get("vocab_size") or config.get("vocab_size") or 0)
    inter = int(c.get("intermediate_size") or 4 * h)
    heads = int(c.get("num_attention_heads") or 1)
    kv_heads = int(c.get("num_key_value_heads") or heads)
    hd = int(c.get("head_dim") or (h // max(1, heads)))
    experts = int(c.get("num_experts") or c.get("n_routed_experts") or 1)
    moe_inter = int(c.get("moe_intermediate_size") or inter)
    attn = h * hd * (heads * 2 + kv_heads * 2)
    mlp = 3 * h * (moe_inter * experts if experts > 1 else inter)
    body = layers * (attn + mlp)
    tied = bool(config.get("tie_word_embeddings", c.get("tie_word_embeddings", False)))
    embed = vocab * h
    return {"body_params": body, "embed_params": embed, "tied": tied, "layers": layers, "hidden": h,
            "kv_heads": kv_heads, "head_dim": hd, "params": body + embed * (1 if tied else 2)}


def estimate_bytes(shape: dict, quant: str) -> int:
    """Weights on disk / in VRAM: the body at the quant's bits; embedding and head stay 16-bit (as the converter
    keeps them dense)."""
    bits = QUANTS[quant]["bits"]
    dense = shape["embed_params"] * (1 if shape["tied"] else 2) * 2
    return int(shape["body_params"] * bits / 8 + dense)


def kv_bytes(shape: dict, context: int, kv_bits: int = 16) -> int:
    """KV cache for every layer as full attention (an upper bound for hybrid models)."""
    return int(2 * shape["layers"] * shape["kv_heads"] * shape["head_dim"] * context * kv_bits / 8)


def table(shape: dict, context: int = 4096) -> list[dict]:
    kv = kv_bytes(shape, context, 8 if context >= 4096 else 16)
    return [{"quant": q, "desc": v["desc"], "weights_mib": estimate_bytes(shape, q) >> 20,
             "need_mib": (estimate_bytes(shape, q) + kv >> 20) + MARGIN_MIB, "needs_gpu_to_make": q in NEEDS_GPU}
            for q, v in QUANTS.items()]


def recommend(shape: dict, free_mib: int | None, context: int = 4096, can_calibrate: bool = False) -> str:
    """The best-quality quant that fits `free_mib` (VRAM, or RAM for the CPU backend); bf16 is only picked when it
    fits with room to spare, since int8 is nearly as good at half the memory."""
    rows = table(shape, context)
    if free_mib is None:
        return "int4-g64"
    for r in rows:
        if r["needs_gpu_to_make"] and not can_calibrate:
            continue
        if r["quant"] == "bf16" and r["need_mib"] * 1.5 > free_mib:
            continue
        if r["need_mib"] <= free_mib:
            return r["quant"]
    return "vq2" if can_calibrate else "int4"


def read_config(model_dir: str) -> dict:
    with open(os.path.join(model_dir, "config.json"), encoding="utf-8") as f:
        return json.load(f)
