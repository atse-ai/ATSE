import os

import numpy as np
import pytest

import atse
from atse import _atse

NUMPY_TYPES = [np.bool_, np.uint8, np.int8, np.uint16, np.int16, np.uint32, np.int32,
               np.uint64, np.int64, np.float16, np.float32, np.float64]


def _arrays(rng):
    out = {}
    for i, t in enumerate(NUMPY_TYPES):
        shape = [(3, 5), (7,), (), (2, 0, 4), (130, 17)][i % 5]
        a = rng.integers(0, 100, size=shape).astype(t)
        out[f"t{i}.{np.dtype(t).name}"] = a
    return out


def test_roundtrip_numpy_all_dtypes(tmp_path):
    rng = np.random.default_rng(0)
    arrays = _arrays(rng)
    path = atse.save(tmp_path / "a.atse", arrays, metadata={"config.json": '{"x": 1}'}, alignment=64, block_size=256)
    m = atse.load(path)
    assert m.keys() == list(arrays)
    assert m.metadata == {"config.json": '{"x": 1}'}
    for k, a in arrays.items():
        got = m[k]
        assert got.dtype == a.dtype and got.shape == a.shape
        np.testing.assert_array_equal(got, a)
        assert not got.flags.writeable
    assert m.verify()["ok"]


def test_zero_copy_and_readonly(tmp_path):
    a = np.arange(1 << 16, dtype=np.float32)
    m = atse.load(atse.save(tmp_path / "z.atse", {"a": a}))
    buf = m._f("a").tensor_buffer("a")
    assert buf.zero_copy
    with pytest.raises(TypeError):  # exported read-only
        memoryview(buf).cast("B")[0:1] = b"\0"  # read-only export
    arr = m.numpy("a")
    with pytest.raises(ValueError):
        arr[0] = 1
    assert m.numpy("a", copy=True).flags.writeable


def test_torch_roundtrip_including_bf16(tmp_path):
    torch = pytest.importorskip("torch")
    tensors = {
        "bf16": torch.randn(33, 65).to(torch.bfloat16),
        "f16": torch.randn(4, 4).half(),
        "f32": torch.randn(10),
        "i64": torch.arange(12).reshape(3, 4),
        "scalar": torch.tensor(3.5),
        "empty": torch.empty(0, 3),
        "noncontig": torch.randn(8, 6).t(),
    }
    m = atse.load(atse.save(tmp_path / "t.atse", tensors))
    for k, t in tensors.items():
        got = m.torch(k)
        assert got.dtype == t.dtype and tuple(got.shape) == tuple(t.shape)
        assert torch.equal(got, t.contiguous()), k
    assert m.info().dtypes["bf16"] == 1


def test_bf16_numpy_needs_ml_dtypes_or_bits(tmp_path):
    torch = pytest.importorskip("torch")
    t = torch.randn(5).to(torch.bfloat16)
    m = atse.load(atse.save(tmp_path / "b.atse", {"w": t}))
    bits = m.numpy("w", bits=True)
    assert bits.dtype == np.uint16
    assert np.array_equal(bits, t.view(torch.uint16).numpy())


def test_partial_reads(tmp_path):
    a = np.arange(10_000, dtype=np.int32)
    m = atse.load(atse.save(tmp_path / "p.atse", {"a": a}, alignment=64, block_size=1024))
    raw = a.tobytes()
    for off, n in [(0, 4), (1020, 8), (4000, 30_000), (39_996, 4)]:
        assert m.read_range("a", off, n) == raw[off:off + n]
    with pytest.raises(ValueError):
        m.read_range("a", 39_999, 2)
    with pytest.raises(KeyError):
        m.numpy("missing")


def test_corruption_detection(tmp_path):
    p = tmp_path / "c.atse"
    atse.save(p, {"a": np.ones(5000, np.float32)}, alignment=64, block_size=1024)
    off = 128 + 1024 * 2 + 5  # inside block 2 (data starts at align_up(128, 64) = 128)
    b = bytearray(p.read_bytes())
    b[off] ^= 0xFF
    p.write_bytes(bytes(b))
    m = atse.load(p)
    rep = m.verify(raise_on_error=False)
    assert rep["failures"] == [("a", 2)]
    with pytest.raises(atse.CorruptFileError):
        m.verify()
    del m  # Windows refuses to overwrite a file that is still mapped

    b[1] = 0
    p.write_bytes(bytes(b))
    with pytest.raises(atse.CorruptFileError):
        atse.load(p)


def test_writer_abort_leaves_nothing(tmp_path):
    p = tmp_path / "w.atse"
    with pytest.raises(RuntimeError):
        with atse.Writer(p) as w:
            w.add("a", np.zeros(3))
            raise RuntimeError("boom")
    assert not p.exists() and not (tmp_path / "w.atse.tmp").exists()
    with pytest.raises(ValueError):
        with atse.Writer(p) as w:
            w.add("a", np.zeros(3))
            w.add("a", np.zeros(3))  # duplicate
    assert not p.exists()


def test_info_benchmark_cli(tmp_path, capsys):
    p = atse.save(tmp_path / "i.atse", {"w": np.zeros((256, 256), np.float32)})
    m = atse.load(p)
    info = m.info()
    assert info.num_parameters == 65536 and info.num_tensors == 1
    assert "parameters" in str(info)
    bench = m.benchmark(random_reads=50)
    assert bench["open_ms"] >= 0 and bench["total_gib"] > 0
    from atse.cli import main
    assert main(["info", os.fspath(p), "--tensors"]) == 0
    assert main(["verify", os.fspath(p)]) == 0
    assert "w" in capsys.readouterr().out


def test_dtype_size():
    assert _atse.dtype_size("bf16") == 2
    with pytest.raises(ValueError):
        _atse.dtype_size("complex")
