import json

import numpy as np
import pytest

import atse

torch = pytest.importorskip("torch")
st_torch = pytest.importorskip("safetensors.torch")


def _model_dir(tmp_path):
    g = torch.Generator().manual_seed(1)
    tensors = {
        "model.embed_tokens.weight": (torch.randn(256, 128, generator=g) * 0.02).to(torch.bfloat16),
        "model.layers.0.self_attn.q_proj.weight": (torch.randn(512, 256, generator=g) * 0.02).to(torch.bfloat16),
        "model.layers.0.mlp.down_proj.weight": (torch.randn(256, 512, generator=g) * 0.02).half(),
        "model.layers.0.input_layernorm.weight": torch.ones(128, dtype=torch.bfloat16),
        "odd.weight": (torch.randn(1000, 100, generator=g)).to(torch.float32),  # 100 % 128 != 0, >= min_numel
    }
    d = tmp_path / "hf"
    d.mkdir()
    st_torch.save_file(tensors, d / "model.safetensors")
    (d / "config.json").write_text("{}")
    return d, tensors


@pytest.mark.parametrize("codec", ["zstd", "lz4", "shuffle-zstd", "auto"])
def test_lossless_codecs_are_bit_exact(tmp_path, codec):
    d, tensors = _model_dir(tmp_path)
    rep = atse.convert(d, tmp_path / "m.atse", codec=codec, block_size=64 << 10)
    m = atse.load(rep["output"])
    for k, t in tensors.items():
        assert torch.equal(m.torch(k), t), k
    assert m.verify()["ok"]
    assert not rep["quantized"]
    if codec != "lz4":
        assert rep["stored_bytes"] < rep["tensor_bytes"]
    back = tmp_path / "back"
    atse.export_safetensors(rep["output"], back)
    assert (back / "model.safetensors").read_bytes() == (d / "model.safetensors").read_bytes()


@pytest.mark.parametrize("scheme,max_rel", [("int8", 0.02), ("int8-channel", 0.03), ("int4", 0.15), ("int4-g32", 0.12)])
def test_quantization_policy_and_error(tmp_path, scheme, max_rel):
    d, tensors = _model_dir(tmp_path)
    rep = atse.convert(d, tmp_path / "q.atse", quant=scheme)
    names = {q["name"] for q in rep["quantized"]}
    # Default policy: only 2-D linear weights; embeddings and norms stay dense.
    assert names == {"model.layers.0.self_attn.q_proj.weight", "model.layers.0.mlp.down_proj.weight"} | (
        {"odd.weight"} if scheme.endswith("channel") else set())
    if not scheme.endswith("channel"):
        assert [n for n, _ in rep["quant_skipped"]] == ["odd.weight"]
    assert all(q["rel_l2"] < max_rel for q in rep["quantized"]), rep["quantized"]
    assert rep["stored_bytes"] < rep["tensor_bytes"]

    m = atse.load(rep["output"])
    for k, t in tensors.items():
        got = m.torch(k)
        assert got.dtype == t.dtype and got.shape == t.shape
        if k in names:
            info = m.tensor_info(k)
            assert info["encoding"] == "quant" and info["quant"]["bits"] in (4, 8)
            rel = float((got.float() - t.float()).norm() / t.float().norm())
            assert 0 < rel < max_rel, (k, rel)
        else:
            assert torch.equal(got, t), k
    q = m.quantization()
    assert q["method"] == "rtn" and set(q["tensors"]) == names
    with pytest.raises(atse.AtseError):
        atse.export_safetensors(rep["output"], tmp_path / "nope")


def test_bad_options(tmp_path):
    d, _ = _model_dir(tmp_path)
    with pytest.raises(ValueError):
        atse.convert(d, tmp_path / "x.atse", codec="brotli")
    with pytest.raises(ValueError):
        atse.convert(d, tmp_path / "x.atse", quant="int3")
    assert not (tmp_path / "x.atse").exists()


def test_writer_codec(tmp_path):
    a = np.zeros((1024, 64), np.float32)
    p = atse.save(tmp_path / "z.atse", {"a": a}, codec="zstd")
    m = atse.load(p)
    assert m.tensor_info("a")["codecs"] == ["zstd"]
    assert m.tensor_info("a")["stored_size"] < a.nbytes / 50
    np.testing.assert_array_equal(m["a"], a)
