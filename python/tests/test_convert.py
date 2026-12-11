import json
import os
from pathlib import Path

import numpy as np
import pytest

import atse

torch = pytest.importorskip("torch")
st_torch = pytest.importorskip("safetensors.torch")

QWEN = "Qwen/Qwen3-0.6B-Base"


def _make_hf_dir(d: Path) -> dict:
    g = torch.Generator().manual_seed(0)
    shard1 = {"model.embed_tokens.weight": torch.randn(128, 16, generator=g).to(torch.bfloat16),
              "model.layers.0.mlp.up_proj.weight": torch.randn(32, 16, generator=g).to(torch.bfloat16)}
    shard2 = {"model.norm.weight": torch.ones(16, dtype=torch.float32),
              "lm_head.weight": torch.randn(128, 16, generator=g).half()}
    st_torch.save_file(shard1, d / "model-00001-of-00002.safetensors", metadata={"format": "pt"})
    st_torch.save_file(shard2, d / "model-00002-of-00002.safetensors", metadata={"format": "pt"})
    wm = {k: "model-00001-of-00002.safetensors" for k in shard1} | {k: "model-00002-of-00002.safetensors" for k in shard2}
    (d / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": wm}))
    (d / "config.json").write_text(json.dumps({"model_type": "toy", "hidden_size": 16}))
    (d / "tokenizer.model").write_bytes(bytes(range(256)))
    return shard1 | shard2


@pytest.mark.parametrize("max_shard", [None, 6000])
def test_convert_hf_dir_and_export_byte_identical(tmp_path, max_shard):
    src = tmp_path / "hf"
    src.mkdir()
    tensors = _make_hf_dir(src)
    out = tmp_path / "out"
    out.mkdir()
    rep = atse.convert(src, out / "model.atse", block_size=4096, max_shard_bytes=max_shard)
    assert rep["tensors"] == 4
    assert "tokenizer.model" in rep["aux_files"]

    m = atse.load(rep["output"])
    if max_shard:
        assert len(m.shard_paths) > 1
    assert m.config() == {"model_type": "toy", "hidden_size": 16}
    assert m.read_file("tokenizer.model") == bytes(range(256))
    assert sorted(m.keys()) == sorted(tensors)
    for k, t in tensors.items():
        assert torch.equal(m.torch(k), t), k
    assert m.verify()["ok"]
    assert m.info().num_tensors == 4

    back = tmp_path / "back"
    atse.export_safetensors(rep["output"], back)
    for f in src.iterdir():
        assert (back / f.name).read_bytes() == f.read_bytes(), f.name


def test_cli_convert(tmp_path, capsys):
    from atse.cli import main

    st = tmp_path / "x.safetensors"
    st_torch.save_file({"w": torch.arange(10, dtype=torch.int32)}, st)
    assert main(["convert", os.fspath(st), os.fspath(tmp_path / "x.atse")]) == 0
    assert "converted 1 tensors" in capsys.readouterr().out
    np.testing.assert_array_equal(atse.load(tmp_path / "x.atse")["w"], np.arange(10, dtype=np.int32))


def _qwen_dir():
    try:
        from atse.hf import resolve_model_dir
        return resolve_model_dir(QWEN)
    except Exception:
        return None


@pytest.mark.skipif(os.environ.get("ATSE_REAL_MODEL") != "1", reason="set ATSE_REAL_MODEL=1 (needs Qwen3-0.6B-Base in the HF cache)")
def test_real_model_roundtrip(tmp_path):
    d = _qwen_dir()
    if d is None:
        pytest.skip("model not cached")
    rep = atse.convert(d, tmp_path / "qwen.atse")
    m = atse.load(rep["output"])
    ref = st_torch.load_file(os.path.join(d, "model.safetensors"))
    assert set(ref) == set(m.keys())
    for k, t in ref.items():
        assert torch.equal(m.torch(k), t), k
    assert m.config()["model_type"] == "qwen3"
    back = tmp_path / "back"
    atse.export_safetensors(rep["output"], back)
    assert (back / "model.safetensors").read_bytes() == Path(d, "model.safetensors").read_bytes()
