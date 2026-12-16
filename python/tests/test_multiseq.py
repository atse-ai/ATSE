"""Multi-user step 2 (2026-12-11): several sequences on one engine (Engine.new_seq / swap_seq).

Two users served in turns on one engine, with their states swapped in and out, must get exactly the tokens each
gets alone on a fresh engine (greedy). Tiny random Llama / Qwen3 models here; the hybrid models are
checked by scripts/multiseq_check.py on a real file.
"""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

try:
    from atse import runtime

    HAVE_CUDA = bool(runtime.cuda_devices())
except Exception:  # noqa: BLE001 - any failure means "no backend"
    HAVE_CUDA = False

pytestmark = pytest.mark.skipif(not HAVE_CUDA, reason="ATSE CUDA backend not available")

from test_runtime import _tiny  # noqa: E402
from tiny_model import write_atse  # noqa: E402

STOP: list = []


def cont(e, keep, toks, n):
    out, st = e._e.continue_generate(keep, list(map(int, toks)), n, stop=STOP)   # greedy (temperature 0)
    return list(out), dict(st)


def turns(e, prompt, steps, n):
    """One user's conversation: the prompt, then `steps` continuations of `n` tokens each. Returns every generated
    piece. Each continuation feeds the tokens the cache does not hold yet (as the chat server does)."""
    pieces = []
    hist = list(prompt)
    out, st = cont(e, 0, prompt, n)
    pieces.append(out)
    hist += out
    for _ in range(steps):
        keep = st["seq_len"]
        out, st = cont(e, keep, hist[keep:], n)
        pieces.append(out)
        hist += out
    return pieces


@pytest.mark.parametrize("kind", ["qwen3", "llama"])
def test_two_users_in_turns_match_alone(tmp_path, kind):
    d, _ = _tiny(tmp_path, kind)
    write_atse(d, tmp_path / f"{kind}.atse")
    path = tmp_path / f"{kind}.atse"
    rng = np.random.default_rng(3)
    p1 = list(rng.integers(0, 512, size=37))
    p2 = list(rng.integers(0, 512, size=21))

    ref = runtime.Engine(path, max_tokens=256, prefill_chunk=16)
    r1 = turns(ref, p1, 3, 9)
    # keep=0 starts a new sequence (no reset call needed)
    r2 = turns(ref, p2, 3, 9)
    del ref

    e = runtime.Engine(path, max_tokens=256, prefill_chunk=16)
    assert e._e.seq_bytes() > 0
    s = e._e.new_seq()                       # user 2's state; user 1 starts in the engine
    h1, h2 = list(p1), list(p2)
    a1, a2 = [], []
    o, st1 = cont(e, 0, p1, 9); a1.append(o); h1 += o
    e._e.swap_seq(s)                         # engine: user 2; s: user 1
    o, st2 = cont(e, 0, p2, 9); a2.append(o); h2 += o
    for _ in range(3):
        e._e.swap_seq(s)                     # back to user 1
        assert e._e.seq_len() == st1["seq_len"]
        o, st1 = cont(e, st1["seq_len"], h1[st1["seq_len"]:], 9); a1.append(o); h1 += o
        e._e.swap_seq(s)                     # user 2
        assert e._e.seq_len() == st2["seq_len"]
        o, st2 = cont(e, st2["seq_len"], h2[st2["seq_len"]:], 9); a2.append(o); h2 += o
    assert a1 == r1
    assert a2 == r2
    assert s.nbytes() > 0 and s.seq_len() == st1["seq_len"]


def test_swap_rejects_foreign_sequence(tmp_path):
    d, _ = _tiny(tmp_path, "llama")
    write_atse(d, tmp_path / "l.atse")
    a = runtime.Engine(tmp_path / "l.atse", max_tokens=256, prefill_chunk=16)
    b = runtime.Engine(tmp_path / "l.atse", max_tokens=128, prefill_chunk=16)   # other cache size
    s = b._e.new_seq()
    with pytest.raises(ValueError):
        a._e.swap_seq(s)
