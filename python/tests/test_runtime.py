"""Native engine vs Hugging Face transformers on tiny random models.

Skipped when the ATSE CUDA backend (scripts/build_cuda.ps1) or a GPU is unavailable.
"""
import os

import numpy as np
import pytest

import atse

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
    atse.convert(d, tmp_path / f"{kind}.atse")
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


@pytest.mark.parametrize("scheme", ["int8-g32", "int4-g32"])  # tiny dims (64) need groups <= 64
def test_quantized_fused_decode_matches_dequant_path(tmp_path, scheme):
    d, _ = _tiny(tmp_path, "llama")
    rep = atse.convert(d, tmp_path / "q.atse", quant=scheme, quant_skip=["embed", "norm"], quant_min_numel=0)
    assert len(rep["quantized"]) == 3 * 7 + 1, [q["name"] for q in rep["quantized"]]  # all linears + lm_head
    ids = list(range(10, 30))
    fused = runtime.Engine(tmp_path / "q.atse", max_tokens=128, fused_max_m=4)
    unfused = runtime.Engine(tmp_path / "q.atse", max_tokens=128, fused_max_m=0)
    a, _ = fused.generate(ids, 12, stop=[])
    b, _ = unfused.generate(ids, 12, stop=[])
    assert a == b
    single = [7]  # one-token prompt: fused qgemv path for the whole step
    la, lb = fused.logits(single), unfused.logits(single)
    # ATSE_DECODE=q8 (a BEST_DEFAULTS switch since 11-30): int8 activations in the fused GEMVs, 2-8% off the f32
    # dequant path on this random 64-wide model (12-13); exact activations: 0.8-1.1%
    tol = 0.1 if os.environ.get("ATSE_DECODE") == "q8" else 2e-2
    assert np.abs(la - lb).max() / np.abs(lb).max() < tol
    assert la.argmax() == lb.argmax()


def test_mixed_precision_plan_with_unfusable_projections(tmp_path):
    """q/k/v (and gate/up) with different schemes must load unfused and agree with the dense model closely."""
    d, ref = _tiny(tmp_path, "llama")
    plan = {}
    for i in range(3):
        p = f"model.layers.{i}."
        plan.update({p + "self_attn.q_proj.weight": "int8-g32", p + "self_attn.k_proj.weight": "int4-g32",
                     p + "self_attn.v_proj.weight": "int8-g32", p + "mlp.gate_proj.weight": "int8-g32",
                     p + "mlp.up_proj.weight": "int4-g32"})
    rep = atse.convert(d, tmp_path / "mix.atse", quant_plan=plan)
    assert {q["name"] for q in rep["quantized"]} == set(plan)
    assert atse.load(tmp_path / "mix.atse").quantization()["method"] == "rtn-mixed"
    eng = runtime.Engine(tmp_path / "mix.atse", max_tokens=128)
    ids = list(range(20, 50))
    # Reference: transformers with the *same* dequantized weights, so any
    # difference is an engine error, not quantization error.
    m = atse.load(tmp_path / "mix.atse")
    with torch.no_grad():
        for k, p in ref.state_dict().items():
            if k in m:
                p.copy_(m.torch(k).float())
    with torch.inference_mode():
        lh = ref(torch.tensor([ids])).logits[0, -1].numpy()
    la = eng.logits(ids)
    assert np.abs(la - lh).max() / np.abs(lh).max() < 0.02
    # Decode-path kernels (GEMV, f32 activations) vs dequant + cuBLAS (bf16 activations).
    la1 = eng.logits([7])
    lb1 = runtime.Engine(tmp_path / "mix.atse", max_tokens=128, fused_max_m=0).logits([7])
    assert np.abs(la1 - lb1).max() / np.abs(lb1).max() < 2e-2
    with pytest.raises(atse.AtseError):
        atse.convert(d, tmp_path / "bad.atse", quant_plan={"no.such.tensor": "int8"})


def test_engine_rejects_bad_input(tmp_path):
    d, _ = _tiny(tmp_path, "qwen3")
    atse.convert(d, tmp_path / "m.atse")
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


@pytest.mark.skipif(os.environ.get("ATSE_REAL_MODEL") != "1", reason="set ATSE_REAL_MODEL=1")
def test_real_qwen3_greedy_matches_transformers(tmp_path):
    from atse.hf import resolve_model_dir
    from transformers import AutoModelForCausalLM

    src = resolve_model_dir("Qwen/Qwen3-0.6B-Base")
    atse.convert(src, tmp_path / "q.atse")
    g = runtime.Generator(tmp_path / "q.atse", max_tokens=512)
    ids = g.encode("The history of the Roman Empire begins with")
    out, _ = g.engine.generate(ids, 32, stop=[])
    hf = AutoModelForCausalLM.from_pretrained(src, dtype=torch.float32).eval()
    with torch.inference_mode():
        ref = hf.generate(torch.tensor([ids]), max_new_tokens=32, do_sample=False)[0, len(ids):].tolist()
    assert out == ref


def test_vq_model_from_research_quantizer_runs_directly(tmp_path):
    """GPTQ-VQ file (atse.quantize_model) executes with the fused VQ GEMV,
    agrees with transformers on the same dequantized weights, and host-resident
    embeddings give identical results."""
    pytest.importorskip("pyarrow")
    from atse.quantize_model import quantize

    d, ref = _tiny(tmp_path, "llama")
    out = tmp_path / "vq.atse"
    rng = np.random.default_rng(0)
    calib = [list(rng.integers(0, 512, size=64)) for _ in range(8)]
    meta = quantize(str(d), str(out), bits=2, dim=4, group=32, quantize_head=True, log=lambda *_: None,
                    calib_ids=calib)
    m = atse.load(out)
    # Tiny matrices: the fixed 4 KiB codebook dominates, so bpw is high here; check the
    # reported figure matches what is actually stored.
    q = m.quantization()["tensors"]
    for name, info in q.items():
        assert abs(info["bits_per_weight"] - m.tensor_info(name)["vq"]["bits_per_element"]) < 1e-9, name
    assert meta["quantized_bits_per_weight"] > 2.0
    assert m.tensor_info("model.layers.0.mlp.down_proj.weight")["encoding"] == "vq"
    assert m.tensor_info("lm_head.weight")["encoding"] == "vq"
    assert m.verify()["ok"]
    with torch.no_grad():
        for k, p in ref.state_dict().items():
            if k in m:
                p.copy_(m.torch(k).float())
    ids = list(range(30, 60))
    with torch.inference_mode():
        lh = ref(torch.tensor([ids])).logits[0, -1].numpy()
    for host in (False, True):
        eng = runtime.Engine(out, max_tokens=128, embedding_on_host=host)
        la = eng.logits(ids)
        assert np.abs(la - lh).max() / np.abs(lh).max() < 0.02, host
    # Bounded dequant scratch forces row tiling in prefill: same result.
    tiled = runtime.Engine(out, max_tokens=128, dequant_scratch_bytes=8192).logits(ids)
    full = runtime.Engine(out, max_tokens=128).logits(ids)
    assert np.abs(tiled - full).max() / np.abs(full).max() < 1e-4
    fused = runtime.Engine(out, max_tokens=128).logits([5])
    unfused = runtime.Engine(out, max_tokens=128, fused_max_m=0).logits([5])
    assert np.abs(fused - unfused).max() / np.abs(unfused).max() < 2e-2
    a, _ = runtime.Engine(out, max_tokens=128).generate(ids[:4], 10, stop=[])
    b, _ = runtime.Engine(out, max_tokens=128, embedding_on_host=True).generate(ids[:4], 10, stop=[])
    assert a == b


def test_f32_and_f16_kv_cache_agree(tmp_path):
    d, _ = _tiny(tmp_path, "qwen3")
    atse.convert(d, tmp_path / "m.atse")
    ids = list(range(10, 50))
    a = runtime.Engine(tmp_path / "m.atse", max_tokens=128, kv_half=True).logits(ids)
    b = runtime.Engine(tmp_path / "m.atse", max_tokens=128, kv_half=False).logits(ids)
    assert np.abs(a - b).max() / np.abs(b).max() < 1e-2


def test_gptq_int4_export_runs_with_fused_qgemv(tmp_path):
    from atse.quantize_model import quantize

    d, ref = _tiny(tmp_path, "llama")
    out = tmp_path / "g4.atse"
    rng = np.random.default_rng(1)
    calib = [list(rng.integers(0, 512, size=64)) for _ in range(8)]
    quantize(str(d), str(out), group=32, method="gptq-int4", log=lambda *_: None, calib_ids=calib)
    m = atse.load(out)
    info = m.tensor_info("model.layers.1.self_attn.q_proj.weight")
    assert info["encoding"] == "quant" and info["quant"]["bits"] == 4
    with torch.no_grad():
        for k, p in ref.state_dict().items():
            if k in m:
                p.copy_(m.torch(k).float())
    ids = list(range(40, 70))
    with torch.inference_mode():
        lh = ref(torch.tensor([ids])).logits[0, -1].numpy()
    la = runtime.Engine(out, max_tokens=128).logits(ids)
    assert np.abs(la - lh).max() / np.abs(lh).max() < 0.02



def test_cpu_reference_engine_matches_native(tmp_path):
    d, _ = _tiny(tmp_path, "qwen3")
    atse.convert(d, tmp_path / "m.atse", quant="int8-g32", quant_min_numel=0)
    cpu = runtime.ReferenceEngine(tmp_path / "m.atse")
    gpu = runtime.Engine(tmp_path / "m.atse", max_tokens=128)
    ids = list(range(5, 35))
    lc, lg = cpu.logits(ids), gpu.logits(ids)
    assert np.abs(lc - lg).max() / np.abs(lc).max() < 0.02
    a, _ = cpu.generate(ids[:4], 8, stop=[])
    b, _ = gpu.generate(ids[:4], 8, stop=[])
    assert len(a) == 8 and sum(x == y for x, y in zip(a, b)) >= 6
    ppl, n = cpu.perplexity(ids, window=16)
    assert n == len(ids) - 1 and ppl > 1
    assert isinstance(runtime.best_engine(tmp_path / "m.atse", backend="cpu"), runtime.ReferenceEngine)
    assert isinstance(runtime.best_engine(tmp_path / "m.atse", max_tokens=64), runtime.Engine)
