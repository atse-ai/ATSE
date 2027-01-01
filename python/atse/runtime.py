"""Native inference on the ATSE CUDA backend.

>>> from atse.runtime import Generator
>>> g = Generator("qwen3-0.6b.atse")            # weights uploaded as stored (bf16 / int8 / int4)
>>> text, stats = g.generate("The capital of France is", max_new_tokens=32)
>>> stats["decode_tokens_per_s"]

Requires the CUDA backend (``scripts/build_cuda.ps1``) and the ``tokenizers``
package; the tokenizer is read from the ``tokenizer.json`` embedded in the
ATSE file at conversion time.
"""
from __future__ import annotations

import math
import os
from typing import Any, Optional, Sequence

from . import _atse
from .model import load

# The best configuration as the default (2026-11-30, user decision: "fastest, low VRAM, without sacrificing too much
# quality"). These are the switches of the measured best 8B configuration (results/gen1/data_1128t/RUNBOOK.md); each
# was checked bit-identical or passed its rule when it was added. They are process-wide and read by the engine and the
# CUDA library when the first engine loads, so they are set here, before any engine exists, and only where the
# environment does not already name them (an explicit value always wins). ATSE_DEFAULTS=0 turns the whole set off
# (the engine's own defaults then apply). Switches a model cannot use are ignored by the engine (e.g. the q8 decode
# path on a bf16 model).
BEST_DEFAULTS: dict[str, str] = {
    "ATSE_DECODE": "q8", "ATSE_DECODE_ATTN": "split", "ATSE_DECODE_SMALL": "1", "ATSE_DECODE_FUSE": "1",
    "ATSE_B5_PLANAR": "1", "ATSE_DECODE_FUSE_MIXED": "1", "ATSE_DECODE_QKR": "1",
    "ATSE_PREFILL": "mmq", "ATSE_MMQ_WM": "2c", "ATSE_MMQ_RES": "5", "ATSE_MMQ_RES_ROLES": "gate,up",
    "ATSE_MMQ_RES_LOOP": "s", "ATSE_MMQ_ACTRES": "0", "ATSE_MMQ_ACTRES_ROLES": "down", "ATSE_MMQ_ACTRES_LAYERS": "0-7",
}


def _apply_best_defaults() -> None:
    if os.environ.get("ATSE_DEFAULTS", "1") == "0":
        return
    for k, v in BEST_DEFAULTS.items():
        os.environ.setdefault(k, v)


_apply_best_defaults()


def cuda_devices() -> list[dict[str, Any]]:
    """CUDA devices visible to the ATSE backend (raises AtseError if unavailable)."""
    return _atse.cuda_devices()


class Engine:
    """Thin wrapper over the native engine (token ids in, token ids out)."""

    def __init__(self, path: str | os.PathLike, *, device: int = 0, max_tokens: int = 4096,
                 prefill_chunk: int = 512, fused_max_m: int = 4, cuda_graphs: bool = True,
                 kv_half: bool = True, embedding_on_host: bool = False, dequant_scratch_bytes: int = 64 << 20,
                 attention_block: int = 64, ecsq_exec: str | None = None, verify: bool = False,
                 rope_yarn: dict[str, Any] | None = None, peer_device: int | None = None):
        """kv_half: f16 KV cache (default; half the memory of f32).
        embedding_on_host: keep the input embedding in host RAM (models with
        an untied output head), uploading only the rows each step needs.
        dequant_scratch_bytes: bound on the scratch used to dequantize weights
        for multi-token steps (larger matrices are processed in row tiles).
        attention_block: queries per attention launch (bounds the attention
        scratch independently of prefill_chunk).
        ecsq_exec: ECSQ execution strategy, tile | tile_fast | fused | fused_rows | cached | auto (default: the
        ATSE_ECSQ_EXEC environment variable, else auto; see PHASE_3_ECSQ_FUSED_EXECUTION.md).
        verify: hash every block at load and refuse a corrupt file (off by default: ~6 s per 3.3 GiB; the default
        load checks only the header and index hashes).
        rope_yarn: YaRN RoPE scaling overriding config.json's, to run past the trained context, e.g.
        {"factor": 4.0, "original_max_position_embeddings": 32768} (optional beta_fast, beta_slow, attention_factor,
        mscale, mscale_all_dim, truncate; transformers' formulas). Needs a CUDA backend built 2026-11-28 or later.
        peer_device: multi-GPU "overflow" (2026-12-16): a second CUDA device that holds the best-ranked cold experts
        of a MoE file split between GPU and RAM; decode steps run them there instead of on the CPU. None = off
        (the ATSE_MOE_PEER environment variable sets it when this is None)."""
        args = (os.fspath(path), device, max_tokens, prefill_chunk, fused_max_m, cuda_graphs, kv_half,
                embedding_on_host, dequant_scratch_bytes, attention_block, ecsq_exec, verify, rope_yarn)
        # an engine module older than 0.1.5 has no peer_device: pass it only when asked for
        self._e = _atse.Engine(*args, peer_device) if peer_device is not None else _atse.Engine(*args)

    def info(self) -> dict[str, Any]:
        return self._e.info()

    def generate(self, prompt_ids: Sequence[int], max_new_tokens: int, *, temperature: float = 0.0,
                 top_k: int = 0, seed: int = 0, stop: Sequence[int] | None = None):
        if stop is None:
            stop = self.info()["eos_token_ids"]
        return self._e.generate(list(prompt_ids), max_new_tokens, temperature, top_k, seed, list(stop))

    def generate_spec(self, prompt_ids: Sequence[int], max_new_tokens: int, *, k: int = 4, ngram_max: int = 3,
                      ngram_min: int = 1, stop: Sequence[int] | None = None, draft: "Engine | None" = None):
        """Track 2 (UNTESTED): greedy generation with speculative decoding (n-gram drafts, or `draft`: another Engine
        with the same tokenizer). Returns (tokens, stats incl. verify_calls / drafted / accepted)."""
        if stop is None:
            stop = self.info()["eos_token_ids"]
        return self._e.generate_spec(list(prompt_ids), max_new_tokens, k, ngram_max, ngram_min, list(stop),
                                     draft._e if draft is not None else None)

    def seq_len(self) -> int:
        """Tokens currently in the KV cache."""
        return self._e.seq_len()

    def rewind_target(self, common: int) -> int:
        """Longest prefix of the current sequence a request sharing `common` tokens with it can keep (hybrid: the
        largest of 0, a state-snapshot position and the whole sequence that is <= common; ATSE_HYB_SNAPSHOTS)."""
        return self._e.rewind_target(common)

    def snapshot_info(self) -> dict[str, Any]:
        """Hybrid state snapshots: capacity, bytes_each, positions."""
        return self._e.snapshot_info()

    def continue_generate(self, keep: int, tokens: Sequence[int], max_new_tokens: int, *, temperature: float = 0.0,
                          top_k: int = 0, top_p: float = 1.0, min_p: float = 0.0, presence_penalty: float = 0.0,
                          seed: int = 0, stop: Sequence[int] | None = None, think_end: int | None = None,
                          think_budget: int | None = None, think_force: Sequence[int] | None = None,
                          think_start: int | None = None, think_open: bool = False, on_token=None):
        """Continue the current sequence: keep its first `keep` tokens (KV reuse), feed `tokens`, generate (see
        atse.chat for the thinking budget). Returns (tokens, stats incl. seq_len, think_tokens, think_forced)."""
        if stop is None:
            stop = self.info()["eos_token_ids"]
        return self._e.continue_generate(keep, list(tokens), max_new_tokens, temperature, top_k, top_p, min_p,
                                         presence_penalty, seed, list(stop), think_end, think_budget,
                                         list(think_force) if think_force is not None else None, think_start,
                                         think_open, on_token)

    # ---- continuous batching (many users on one engine; docs/SERVING_PLAN.md step 4)
    def batch_submit(self, prompt_ids: Sequence[int], max_new_tokens: int = 256, *, temperature: float = 0.0,
                     top_k: int = 0, top_p: float = 1.0, min_p: float = 0.0, presence_penalty: float = 0.0,
                     seed: int = 0, stop: Sequence[int] | None = None, schema: Optional[str] = None,
                     schema_after: Optional[int] = None) -> int:
        """Queue a request; returns its id. Tokens arrive from `batch_step`. `stop` defaults to the EOS ids. `schema`:
        the answer is JSON that follows this JSON schema, from the first token or from token `schema_after` on."""
        return self._e.batch_submit(list(prompt_ids), max_new_tokens, temperature, top_k, top_p, min_p,
                                    presence_penalty, seed, list(stop) if stop is not None else None, schema, schema_after)

    def set_tokenizer(self, tokenizer_json: str, stop: Sequence[int]) -> None:
        """The model's tokenizer.json and the tokens that end an answer: needed once, before `schema` is used."""
        self._e.set_tokenizer(tokenizer_json, list(stop))

    def check_schema(self, schema: str) -> None:
        """Raises ValueError when this JSON schema cannot be used."""
        self._e.check_schema(schema)

    def batch_step(self) -> list[tuple[int, int | None, str | None]]:
        """One step for every active request: [(id, new token or None, "stop" / "length" or None)]."""
        return self._e.batch_step()

    def batch_cancel(self, request_id: int) -> bool:
        return self._e.batch_cancel(request_id)

    def batch_force(self, request_id: int, tokens: list[int]) -> bool:
        """Make the request emit `tokens` next, one per step, instead of sampling (a thinking budget's close)."""
        return self._e.batch_force(request_id, list(tokens))

    def batch_active(self) -> int:
        return self._e.batch_active()

    def batch_prefix_cache(self, cap: Optional[int] = None, min_len: Optional[int] = None,
                           turn_token: Optional[int] = None) -> tuple:
        """Prompt-prefix cache: states kept at most (0 = off), the shortest shared prefix kept, and the token that opens
        a chat turn (a chat's state is then kept where its next turn continues). Returns
        (cap, min_len, states kept, prompt tokens served from the cache so far)."""
        return self._e.batch_prefix_cache(cap, min_len, turn_token)

    def batch_spec(self, k: Optional[int] = None, max_users: Optional[int] = None) -> tuple:
        """A7: MTP speculative decoding in the scheduler (k drafts per user and step, 0 = off; drafting while at most
        max_users generate). Returns (k, max_users, drafted, accepted)."""
        return self._e.batch_spec(k, max_users)

    def set_draft_vocab(self, ids: Sequence[int]) -> int:
        """MTP drafts only from these token ids (frequency-ranked draft vocabulary, e.g.
        the N most frequent tokens of the model's replies; empty = full head). Output unchanged; returns the size."""
        return self._e.set_draft_vocab(list(ids))

    def batch_prefix_clear(self) -> None:
        self._e.batch_prefix_clear()

    def batch_cached(self, request_id: int) -> Optional[int]:
        """Prompt tokens of a running request that came from the prefix cache."""
        return self._e.batch_cached(request_id)

    def batch_config(self, *, prefill_budget: int | None = None, max_batch: int | None = None) -> tuple[int, int]:
        """Prompt tokens read per step (all waiting users together) and rows per batched decode launch."""
        return self._e.batch_config(prefill_budget, max_batch)

    def logits(self, prompt_ids: Sequence[int]):
        """Last-token logits as a NumPy float32 array (fresh sequence)."""
        import numpy as np

        return np.frombuffer(self._e.prefill(list(prompt_ids)), dtype=np.float32)

    def score(self, ids: Sequence[int]) -> list[float]:
        """log p(ids[j+1] | ids[:j+1]) for every position (fresh sequence)."""
        return self._e.score(list(ids))

    def teacher_scores(self, ids: Sequence[int], k: int = 32):
        """For every token of a fresh text the k most likely next tokens: (ids uint32 [n, k], log-probabilities
        float32 [n, k]), most likely first. What a small model can learn from."""
        import numpy as np

        top, logp = self._e.teacher_scores(list(ids), k)
        return (np.frombuffer(top, dtype=np.uint32).reshape(-1, k), np.frombuffer(logp, dtype=np.float32).reshape(-1, k))

    def perplexity(self, ids: Sequence[int], *, window: int = 1024) -> tuple[float, int]:
        """Perplexity over non-overlapping windows of ``window`` tokens
        (same protocol as benchmarks/bench_compression.py)."""
        nll, count = 0.0, 0
        ids = list(ids)
        for s in range(0, len(ids) - 1, window):
            chunk = ids[s:s + window + 1]
            if len(chunk) < 2:
                break
            lp = self.score(chunk)
            nll -= sum(lp)
            count += len(lp)
        return math.exp(nll / count), count


class ReferenceEngine:
    """CPU (or any PyTorch device) fallback with the same interface as
    :class:`Engine`. It builds the Hugging Face model from the embedded
    config.json and loads every weight from the ATSE file (quantized and VQ
    tensors are dequantized to their logical dtype). Slower than the native
    engine, but runs anywhere PyTorch runs."""

    def __init__(self, path: str | os.PathLike, *, device: str = "cpu", dtype: Any = None, max_tokens: int = 4096):
        import torch
        from transformers import AutoConfig, AutoModelForCausalLM

        self._m = load(path)
        cfg = self._m.config()
        if not cfg:
            raise ValueError("model has no embedded config.json")
        config = AutoConfig.for_model(**cfg)
        dtype = dtype or torch.float32
        self.model = AutoModelForCausalLM.from_config(config, dtype=dtype)
        sd = {k: self._m.torch(k).to(dtype) for k in self._m.keys()}
        missing, unexpected = self.model.load_state_dict(sd, strict=False)
        tied = bool(getattr(config, "tie_word_embeddings", False))
        missing = [k for k in missing if not (tied and k == "lm_head.weight")]
        if missing or unexpected:
            raise ValueError(f"weights do not match the config: missing {missing[:5]}, unexpected {unexpected[:5]}")
        if tied:
            self.model.tie_weights()
        self.model.to(device).eval()
        self.device = device
        self.max_tokens = max_tokens
        eos = cfg.get("eos_token_id")
        self._eos = eos if isinstance(eos, list) else ([eos] if eos is not None else [])

    def info(self) -> dict[str, Any]:
        return {"backend": "pytorch", "device": self.device, "eos_token_ids": self._eos}

    def _forward(self, ids):
        import torch

        with torch.inference_mode():
            return self.model(torch.tensor([list(ids)], device=self.device)).logits[0].float()

    def logits(self, prompt_ids: Sequence[int]):
        return self._forward(prompt_ids)[-1].cpu().numpy()

    def score(self, ids: Sequence[int]) -> list[float]:
        import torch

        ids = list(ids)
        lp = torch.log_softmax(self._forward(ids[:-1]), -1).cpu()
        return lp[torch.arange(len(ids) - 1), torch.tensor(ids[1:])].double().tolist()

    def perplexity(self, ids: Sequence[int], *, window: int = 1024) -> tuple[float, int]:
        nll, count = 0.0, 0
        ids = list(ids)
        for s in range(0, len(ids) - 1, window):
            chunk = ids[s:s + window + 1]
            if len(chunk) < 2:
                break
            lp = self.score(chunk)
            nll -= sum(lp)
            count += len(lp)
        return math.exp(nll / count), count

    def generate(self, prompt_ids: Sequence[int], max_new_tokens: int, *, temperature: float = 0.0,
                 top_k: int = 0, seed: int = 0, stop: Sequence[int] | None = None):
        import time

        import torch

        stop = self._eos if stop is None else list(stop)
        if len(prompt_ids) + max_new_tokens > self.max_tokens:
            raise ValueError("prompt + max_new_tokens exceeds max_tokens")
        gen = torch.Generator().manual_seed(seed)
        t0 = time.perf_counter()
        out, past, first = [], None, None
        x = torch.tensor([list(prompt_ids)], device=self.device)
        with torch.inference_mode():
            for _ in range(max_new_tokens):
                o = self.model(x, past_key_values=past, use_cache=True)
                past = o.past_key_values
                lg = o.logits[0, -1].float().cpu()
                if temperature <= 0:
                    tok = int(lg.argmax())
                elif top_k:
                    v, i = (lg / temperature).topk(top_k)
                    tok = int(i[torch.multinomial(v.softmax(-1), 1, generator=gen)])
                else:
                    tok = int(torch.multinomial((lg / temperature).softmax(-1), 1, generator=gen))
                out.append(tok)
                if first is None:
                    first = time.perf_counter() - t0
                if tok in stop:
                    break
                x = torch.tensor([[tok]], device=self.device)
        total = time.perf_counter() - t0
        n = len(out)
        dec = total - (first or 0.0)
        return out, {"prompt_tokens": len(prompt_ids), "generated_tokens": n, "time_to_first_token_s": first or 0.0,
                     "decode_s": dec, "decode_tokens_per_s": (n - 1) / dec if n > 1 and dec > 0 else 0.0,
                     "stopped_on_eos": bool(out and out[-1] in stop)}


def best_engine(path: str | os.PathLike, *, backend: str = "auto", **options: Any):
    """`auto`: the native CUDA engine when the backend and a GPU are available,
    otherwise the PyTorch CPU reference engine. `cuda` / `cpu` force one."""
    if backend in ("auto", "cuda"):
        try:
            if cuda_devices():
                return Engine(path, **options)
        except Exception:  # noqa: BLE001 - backend missing or no driver
            if backend == "cuda":
                raise
    if backend == "cuda":
        raise RuntimeError("no CUDA device available")
    return ReferenceEngine(path, **{k: v for k, v in options.items() if k == "max_tokens"})


class Generator:
    """Text in, text out, using the tokenizer embedded in the ATSE file.
    Uses the native CUDA engine when available, else the CPU reference engine
    (`backend="auto" | "cuda" | "cpu"`)."""

    def __init__(self, path: str | os.PathLike, *, backend: str = "auto", **engine_options: Any):
        from tokenizers import Tokenizer

        model = load(path)
        if "tokenizer.json" not in model.files():
            raise ValueError("model file has no embedded tokenizer.json")
        self.tokenizer = Tokenizer.from_str(model.read_file("tokenizer.json").decode("utf-8"))
        self.engine = best_engine(path, backend=backend, **engine_options)

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def decode(self, ids: Sequence[int]) -> str:
        return self.tokenizer.decode(list(ids), skip_special_tokens=True)

    def generate(self, prompt: str, max_new_tokens: int = 64, **kw: Any) -> tuple[str, dict[str, Any]]:
        ids, stats = self.engine.generate(self.encode(prompt), max_new_tokens, **kw)
        return self.decode(ids), stats
