import json

import numpy as np
import pytest

import atse
from atse import memory
from tiny_model import write_atse

torch = pytest.importorskip("torch")
st_torch = pytest.importorskip("safetensors.torch")


def test_system_memory():
    m = memory.system_memory()
    assert m is not None and 0 < m["available"] <= m["total"]


def _toy(tmp_path, layers=4, hidden=64, inter=128, vocab=1000):
    t = {"model.embed_tokens.weight": torch.zeros(vocab, hidden, dtype=torch.bfloat16),
         "model.norm.weight": torch.ones(hidden, dtype=torch.bfloat16)}
    for i in range(layers):
        for n, shape in [("self_attn.q_proj", (hidden, hidden)), ("self_attn.k_proj", (hidden // 2, hidden)),
                         ("self_attn.v_proj", (hidden // 2, hidden)), ("self_attn.o_proj", (hidden, hidden)),
                         ("mlp.gate_proj", (inter, hidden)), ("mlp.up_proj", (inter, hidden)),
                         ("mlp.down_proj", (hidden, inter))]:
            t[f"model.layers.{i}.{n}.weight"] = torch.zeros(shape, dtype=torch.bfloat16)
    d = tmp_path / "hf"
    d.mkdir()
    st_torch.save_file(t, d / "model.safetensors")
    (d / "config.json").write_text(json.dumps({
        "num_attention_heads": 4, "num_key_value_heads": 2, "hidden_size": hidden, "intermediate_size": inter,
        "num_hidden_layers": layers, "vocab_size": vocab, "tie_word_embeddings": True}))
    write_atse(d, tmp_path / "m.atse")
    return atse.load(tmp_path / "m.atse")


def test_plan_fits_and_offloads(tmp_path):
    m = _toy(tmp_path)
    layer = 2 * (64 * 64 * 2 + 2 * 32 * 64 + 3 * 128 * 64)
    p = memory.plan(m, device_total_bytes=1 << 30, max_tokens=256, reserved_bytes=0, safety_fraction=0)
    assert p["fits_entirely"] and p["gpu_layers"] == 4 and p["per_token_transfer_bytes"] == 0
    assert p["kv_cache_bytes"] == 2 * 4 * 2 * 16 * 256 * 2
    # Budget that leaves room for ~2 layers after fixed costs.
    fixed = p["kv_cache_bytes"] + p["activation_bytes"] + p["resident_global_bytes"]
    p2 = memory.plan(m, device_total_bytes=fixed + 2 * layer + 10, max_tokens=256, reserved_bytes=0, safety_fraction=0)
    assert (p2["gpu_layers"], p2["cpu_layers"]) == (2, 2)
    assert p2["per_token_transfer_bytes"] == 2 * layer and p2["notes"]
