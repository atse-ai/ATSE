"""GGUF interop, validated against the reference `gguf` package (llama.cpp)."""
import numpy as np
import pytest

import atse

gguf = pytest.importorskip("gguf")
from atse import gguf_io  # noqa: E402


def _src(tmp_path):
    rng = np.random.default_rng(0)
    with atse.Writer(tmp_path / "src.atse") as w:
        w.add_metadata("note", "hello")
        w.add("f32", rng.standard_normal((4, 64)).astype(np.float32))
        w.add("f16", rng.standard_normal((3, 32)).astype(np.float16))
        bf = rng.standard_normal(2 * 96).astype(np.float32).view(np.uint32) >> 16
        w.add_raw("bf16", "bf16", [2, 96], bf.astype(np.uint16).view(np.uint8))
        w.add_raw("atse.file/config.json", "u8", [9], b'{"a": 1}\n')
    # Quantized tensors in the two GGUF-compatible layouts, via the converter's quantizer.
    import torch
    from safetensors.torch import save_file

    d = tmp_path / "hf"
    d.mkdir()
    save_file({"layers.q8.weight": torch.randn(96, 256), "layers.q4.weight": torch.randn(64, 256)}, d / "model.safetensors")
    rep8 = atse.convert(d, tmp_path / "q8.atse", quant="int8-sym-g32", quant_min_numel=0)
    rep4 = atse.convert(d, tmp_path / "q4.atse", quant="int4-sym-g32", quant_min_numel=0)
    assert rep8["quantized"] and rep4["quantized"]
    return tmp_path / "src.atse", tmp_path / "q8.atse", tmp_path / "q4.atse"


def test_dense_roundtrip_and_reference_reader(tmp_path):
    src, _, _ = _src(tmp_path)
    rep = gguf_io.export_gguf(src, tmp_path / "x.gguf")
    assert set(rep["exact"]) == {"f32", "f16", "bf16"}
    r = gguf.GGUFReader(str(tmp_path / "x.gguf"))
    tens = {t.name: t for t in r.tensors}
    m = atse.load(src)
    np.testing.assert_array_equal(np.asarray(tens["f32"].data).reshape(4, 64), m.numpy("f32"))
    np.testing.assert_array_equal(np.asarray(tens["f16"].data).reshape(3, 32), m.numpy("f16"))
    back = tmp_path / "back.atse"
    gguf_io.import_gguf(tmp_path / "x.gguf", back)
    b = atse.load(back)
    for k in ("f32", "f16", "bf16"):
        assert bytes(b.raw(k)) == bytes(m.raw(k)), k
        assert b.tensor_info(k)["shape"] == m.tensor_info(k)["shape"]
    assert b.metadata["note"] == "hello"
    assert b.read_file("config.json") == b'{"a": 1}\n'


@pytest.mark.parametrize("which", ["q8", "q4"])
def test_q8_0_and_q4_0_are_exact_both_ways(tmp_path, which):
    _, q8, q4 = _src(tmp_path)
    src = q8 if which == "q8" else q4
    name = f"layers.{which}.weight"
    rep = gguf_io.export_gguf(src, tmp_path / f"{which}.gguf")
    assert name in rep["exact"]
    r = gguf.GGUFReader(str(tmp_path / f"{which}.gguf"))
    t = next(t for t in r.tensors if t.name == name)
    assert t.tensor_type.name == ("Q8_0" if which == "q8" else "Q4_0")
    # The reference decoder must reproduce ATSE's reconstruction exactly.
    ref = gguf.quants.dequantize(t.data, t.tensor_type).reshape(atse.load(src).tensor_info(name)["shape"])
    ours = atse.load(src).torch(name).float().numpy()
    np.testing.assert_array_equal(ref.astype(np.float32), ours)
    back = tmp_path / f"{which}.back.atse"
    gguf_io.import_gguf(tmp_path / f"{which}.gguf", back)
    a, b = atse.load(src), atse.load(back)
    assert bytes(a._f(name).tensor_buffer(name)) == bytes(b._f(name).tensor_buffer(name)), "payload must be bit-identical"


def test_vq_needs_explicit_lossy_fallback(tmp_path):
    with atse.Writer(tmp_path / "v.atse") as w:
        import struct

        payload = bytes([0, 1]) + struct.pack("<e", 1.0) + b"".join(struct.pack("<e", float(i)) for i in range(8))
        w.add_vq("w", "f32", [1, 8], dim=4, index_bits=1, group=8, payload=payload)
    with pytest.raises(atse.AtseError):
        gguf_io.export_gguf(tmp_path / "v.atse", tmp_path / "v.gguf")
    rep = gguf_io.export_gguf(tmp_path / "v.atse", tmp_path / "v.gguf", lossy_fallback="f32")
    assert rep["fallback"] == ["w"]
