"""Native engine vs Hugging Face transformers on tiny random models.

Skipped when the ATSE CUDA backend (scripts/build_cuda.ps1) or a GPU is unavailable.
"""
import numpy as np
import pytest

import atse
from tiny_model import write_atse

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

try:
    from atse import runtime

    HAVE_CUDA = bool(runtime.cuda_devices())
except Exception:  # noqa: BLE001 - any failure means "no backend"
    HAVE_CUDA = False

pytestmark = pytest.mark.skipif(not HAVE_CUDA, reason="ATSE CUDA backend not available")


def _tiny(tmp_path, kind):
    torch.manual_seed(0)
    common = dict(hidden_size=64, intermediate_size=160, num_hidden_layers=3, num_attention_heads=4,
                  num_key_value_heads=2, vocab_size=512, max_position_embeddings=512, rms_norm_eps=1e-6)
    if kind == "qwen3":
        cfg = transformers.Qwen3Config(head_dim=16, tie_word_embeddings=True, rope_theta=1e6, **common)
        model = transformers.Qwen3ForCausalLM(cfg)
    else:
        cfg = transformers.LlamaConfig(tie_word_embeddings=False, rope_theta=1e4, **common)
        model = transformers.LlamaForCausalLM(cfg)
    with torch.no_grad():  # random init is tiny; scale up so logits are informative
        for p in model.parameters():
            if p.dim() == 2:
                p.mul_(8.0)
    model = model.to(torch.bfloat16).eval()
    d = tmp_path / kind
    model.save_pretrained(d)
    return d, model.float()


@pytest.mark.parametrize("kind", ["qwen3", "llama"])
def test_engine_matches_transformers(tmp_path, kind):
    d, ref = _tiny(tmp_path, kind)
    write_atse(d, tmp_path / f"{kind}.atse")
    eng = runtime.Engine(tmp_path / f"{kind}.atse", max_tokens=256, prefill_chunk=16)
    ids = list(np.random.default_rng(1).integers(0, 512, size=40))  # > prefill_chunk: multi-chunk prefill
    with torch.inference_mode():
        lh = ref(torch.tensor([ids])).logits[0].numpy()
    la = eng.logits(ids)
    scale = np.abs(lh[-1]).max()
    assert np.abs(la - lh[-1]).max() / scale < 0.02, np.abs(la - lh[-1]).max() / scale
    assert la.argmax() == lh[-1].argmax()

    # Per-position log-probs vs transformers.
    lp = np.array(eng.score(ids))
    ref_lp = torch.log_softmax(torch.tensor(lh), -1)[np.arange(len(ids) - 1), ids[1:]].numpy()
    assert np.abs(lp - ref_lp).max() < 0.05

    # Greedy generation: token-by-token decode must follow transformers.
    out, stats = eng.generate(ids[:5], 20, stop=[])
    with torch.inference_mode():
        hf = ref.generate(torch.tensor([ids[:5]]), max_new_tokens=20, do_sample=False,
                          eos_token_id=None, pad_token_id=0)[0, 5:].tolist()
    agree = next((i for i, (a, b) in enumerate(zip(out, hf)) if a != b), len(out))
    assert agree >= 15, (out, hf)
    assert stats["generated_tokens"] == 20 and stats["decode_tokens_per_s"] > 0



def test_engine_rejects_bad_input(tmp_path):
    d, _ = _tiny(tmp_path, "qwen3")
    write_atse(d, tmp_path / "m.atse")
    eng = runtime.Engine(tmp_path / "m.atse", max_tokens=32)
    with pytest.raises(ValueError):
        eng.generate([1, 2, 3], 40)  # exceeds max_tokens
    with pytest.raises(ValueError):
        eng.logits([600])  # >= vocab
    with pytest.raises(ValueError):
        eng.logits([])
    with pytest.raises(atse.AtseError):
        st = tmp_path / "plain"
        st.mkdir()
        atse.save(st / "x.atse", {"w": np.zeros(4, np.float32)})
        runtime.Engine(st / "x.atse")  # no config.json



def test_f32_and_f16_kv_cache_agree(tmp_path):
    d, _ = _tiny(tmp_path, "qwen3")
    write_atse(d, tmp_path / "m.atse")
    ids = list(range(10, 50))
    a = runtime.Engine(tmp_path / "m.atse", max_tokens=128, kv_half=True).logits(ids)
    b = runtime.Engine(tmp_path / "m.atse", max_tokens=128, kv_half=False).logits(ids)
    assert np.abs(a - b).max() / np.abs(b).max() < 1e-2
