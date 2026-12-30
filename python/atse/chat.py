"""Chat sessions on the native engine: context size, thinking mode and effort levels.

>>> from atse.chat import Chat
>>> chat = Chat("qwen3-0.6b.atse", context=131072)          # YaRN switched on past the native 32K
>>> r = chat.send("What is 17 * 23?", effort="low")          # thinking on, short budget
>>> r.reasoning, r.answer, r.stats["think_tokens"]
>>> chat.send("And divided by 7?", thinking=False)           # no thinking for this turn

How the three controls work:

- **Context.** ``context`` is the KV-cache capacity in tokens; any size is allowed. Past the model's native window
  (``profile.context.native``), RoPE is switched to YaRN with factor ``context / native`` (the engine's scaled-RoPE
  table). Earlier turns stay in the KV cache: each turn feeds only the tokens after the longest common prefix of the
  new prompt and the cache. When the conversation outgrows the context, the oldest turns are dropped (the system
  prompt stays).
- **Thinking.** On / off per session or per turn (Qwen3's ``enable_thinking`` chat-template switch; off = an empty
  ``<think></think>`` block). The reasoning of earlier turns is dropped from the prompt, as the template does, which
  saves context.
- **Effort.** Named levels (``low`` / ``medium`` / ``high`` by default), each a thinking-token budget and an output
  cap. When the budget runs out, the engine appends the profile's closing text (``force_close``, ending with
  ``</think>``) inside the same generate call, and the model writes its answer.

The settings come from ``atse_chat.json`` embedded in the model file (written when the model is built) or, without
one, from :func:`default_profile` (Qwen3 values from the model card for templates with ``enable_thinking``).
"""
from __future__ import annotations

import copy
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

from .model import load

PROFILE_FILE = "atse_chat.json"
PROFILE_FORMAT = "atse-chat/1"

# Qwen3 (model card): thinking 0.6 / 0.95 / 20 / 0, non-thinking 0.7 / 0.8 / 20 / 0; 32,768 native positions, YaRN
# beyond. The closing text is the one in Qwen3's technical report's thinking-budget section. The effort budgets are
# ATSE choices (2026-11-28) and can be changed per file or per call.
QWEN3_PROFILE: dict[str, Any] = {
    "format": PROFILE_FORMAT,
    "stop": ["<|im_end|>", "<|endoftext|>"],
    "thinking": {
        "supported": True,
        "default": True,
        "start": "<think>",
        "end": "</think>",
        "template_switch": "enable_thinking",
        "force_close": "\n\nConsidering the limited time, I have to give the solution based on the thinking directly "
                       "now.\n</think>\n\n",
    },
    "effort": {
        "default": "medium",
        "levels": {
            "low": {"think_budget": 512, "max_new_tokens": 2048},
            "medium": {"think_budget": 2048, "max_new_tokens": 6144},
            "high": {"think_budget": 8192, "max_new_tokens": 16384},
        },
    },
    "sampling": {
        "thinking": {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0},
        "non_thinking": {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0},
        "presence_penalty": 0.0,
    },
    "context": {"native": 32768, "default": 32768, "max": 131072,
                "rope_scaling": {"type": "yarn", "original_max_position_embeddings": 32768}},
    "non_thinking_max_new_tokens": 4096,
    # 2026-12-09: loop detector on, DRY off (DRY derailed thinking: 12/24 runs finished
    # vs 19/24 without it). A thinking loop closes the block; outside thinking the 3rd loop stops the reply.
    "anti_loop": {"detect_len": 48, "detect_long": 160, "max_strikes": 3},
}

PLAIN_PROFILE: dict[str, Any] = {
    "format": PROFILE_FORMAT,
    "stop": [],
    "thinking": {"supported": False, "default": False},
    "effort": {"default": "medium", "levels": {"low": {"max_new_tokens": 512}, "medium": {"max_new_tokens": 2048},
                                               "high": {"max_new_tokens": 8192}}},
    "sampling": {"non_thinking": {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0},
                 "presence_penalty": 0.0},
    "context": {"native": None, "default": 4096, "max": None, "rope_scaling": None},
    "non_thinking_max_new_tokens": 2048,
    "anti_loop": {"detect_len": 48, "detect_long": 160, "max_strikes": 3},
}


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def default_profile(tokenizer_config: dict | None, config: dict | None) -> dict:
    """Profile for a model without an embedded ``atse_chat.json``: the Qwen3 hybrid-thinking profile when the chat
    template has the ``enable_thinking`` switch, else a plain chat profile. The native context is the config's
    ``max_position_embeddings`` unless the Qwen3 value applies."""
    tmpl = (tokenizer_config or {}).get("chat_template") or ""
    if isinstance(tmpl, list):  # named templates
        tmpl = next((t.get("template", "") for t in tmpl if t.get("name") == "default"), "")
    hybrid = "enable_thinking" in tmpl
    prof = copy.deepcopy(QWEN3_PROFILE if hybrid else PLAIN_PROFILE)
    if not hybrid and config:
        n = config.get("max_position_embeddings")
        prof["context"].update(native=n, default=min(n or 4096, 32768), max=n)
        if n:
            prof["context"]["rope_scaling"] = {"type": "yarn", "original_max_position_embeddings": n}
    return prof


def _flat_config(config: dict | None) -> dict:
    """The text-model config fields at the top level. A vision/omni config nests the language model
    under ``text_config``; the chat math (layers, heads, positions) needs those fields. The nested values win."""
    if not config:
        return config or {}
    if "num_hidden_layers" in config or "text_config" not in config:
        return config
    return {**config, **config["text_config"]}


def _template_source(model, tcfg: dict | None):
    """The chat template: chat_template.jinja (newer Hugging Face models keep it there) or tokenizer_config.json."""
    if "chat_template.jinja" in model.files():
        return model.read_file("chat_template.jinja").decode("utf-8")
    return (tcfg or {}).get("chat_template")


def read_profile(model) -> dict:
    """The model's chat profile: the embedded ``atse_chat.json`` over :func:`default_profile`."""
    files = model.files()
    tcfg = json.loads(model.read_file("tokenizer_config.json")) if "tokenizer_config.json" in files else None
    tmpl = _template_source(model, tcfg)
    if tmpl is not None:
        tcfg = {**(tcfg or {}), "chat_template": tmpl}
    prof = default_profile(tcfg, _flat_config(model.config()))
    if PROFILE_FILE in files:
        emb = json.loads(model.read_file(PROFILE_FILE))
        if emb.get("format") != PROFILE_FORMAT:
            raise ValueError(f"{PROFILE_FILE}: format {emb.get('format')!r}, expected {PROFILE_FORMAT!r}")
        prof = _merge(prof, emb)
    return prof


def kv_cache_bytes(config: dict, context: int, kv: str = "f16") -> int:
    """KV-cache bytes of the native engine for ``context`` tokens: f16; ``int8`` (codes + one f32 scale per head and
    position); ``kvc8`` (ATSE_KVC8: codes, f32 lo / scale per K channel and 128-position group, f16 ring of the open K
    group, both buffers at the K size; plus the one-layer f16 copy that multi-token attention reads)."""
    layers = config["num_hidden_layers"]
    kvh = config.get("num_key_value_heads", config["num_attention_heads"])
    d = config.get("head_dim") or config["hidden_size"] // config["num_attention_heads"]
    if kv == "kvc8":
        buf = kvh * (context * d + 2 * (-(-context // 128)) * d * 4 + 128 * d * 2)
        # 2026-11-30 (opt-in ATSE_KVC8_V=4): 4-bit V = 64 code bytes + 4 f16 (lo, s) pairs per row
        vbuf = kvh * context * (d // 2 + (d // 32) * 4) if os.environ.get("ATSE_KVC8_V") == "4" else buf
        return layers * (buf + vbuf) + 2 * kvh * context * d * 2
    per = d * 2 if kv == "f16" else d + 4
    return 2 * layers * kvh * per * context


@dataclass
class Reply:
    answer: str
    reasoning: str | None
    tokens: list[int]
    thinking: bool
    effort: str
    stats: dict[str, Any] = field(default_factory=dict)

    def __str__(self) -> str:
        return self.answer


class _Streamer:
    """Incremental detokenizer: emits text for complete UTF-8 / word pieces only."""

    def __init__(self, decode: Callable[[list[int]], str], emit: Callable[[str, str], None]):
        self.decode, self.emit = decode, emit
        self.ids: list[int] = []
        self.sent = 0
        self.kind = "answer"

    def push(self, tok: int, kind: str) -> None:
        if kind != self.kind:
            self.flush()
            self.kind = kind
        self.ids.append(tok)
        text = self.decode(self.ids)
        if text.endswith("�"):
            return
        if text.endswith("\n"):
            self.emit(self.kind, text[self.sent:])
            self.ids, self.sent = [], 0
            return
        cut = text.rfind(" ") + 1
        if cut > self.sent:
            self.emit(self.kind, text[self.sent:cut])
            self.sent = cut

    def flush(self) -> None:
        if self.ids:
            text = self.decode(self.ids)
            if len(text) > self.sent:
                self.emit(self.kind, text[self.sent:])
        self.ids, self.sent = [], 0


class Chat:
    """A multi-turn chat session on one native engine (see the module docstring).

    ``context``: KV capacity in tokens (default: the profile's default). ``thinking`` / ``effort``: session defaults
    (per-turn overrides in :meth:`send`). ``kv``: ``"auto"`` (default since 2026-11-29: the engine's default, the 8-bit per-channel-K cache for
    contexts >= 4,096 tokens and the f16 cache below), ``"f16"``, ``"kvc8"`` (ATSE_KVC8: 8 bits with per-channel K
    scales, ~53% of f16 plus one layer of f16 scratch; faster decode from 4K, ppl within +0.03% at 8B) or ``"int8"``
    (the older ATSE_KV8 cache, experimental). Prefill attention is the engine's default (the tensor-core flash kernel
    since 2026-11-29) unless ATSE_PREFILL_ATTN is set. ``fast_attention`` (default True): split-K decode attention
    (ATSE_DECODE_ATTN=split), whose cost grows with the tokens in the cache only;
    the default direct attention loops over positions serially, which is slow at long contexts. Both are process-wide
    switches read when the first engine loads; already-set variables are left alone. ``profile``: overrides merged into
    the model's profile. Other keyword arguments go to :class:`atse.runtime.Engine`.
    """

    def __init__(self, model: str | os.PathLike, *, context: int | None = None, thinking: bool | None = None,
                 effort: str | None = None, system: str | None = None, kv: str = "auto", fast_attention: bool = True,
                 profile: dict | None = None, device: int = 0, seed: int = 0, speculative: int | None = 4,
                 backend: str = "cuda", **engine_options: Any):
        from tokenizers import Tokenizer

        if backend == "portable":            # 12-24: AMD, Intel, Apple, older NVIDIA cards
            from .anygpu import Engine
            engine_options.setdefault("snapshots", 4)
            speculative = None
        elif backend == "cuda":
            from .runtime import Engine
        else:
            raise ValueError("backend must be 'cuda' or 'portable'")

        m = load(model)
        files = m.files()
        if "tokenizer.json" not in files:
            raise ValueError("model file has no embedded tokenizer.json")
        self.config = _flat_config(m.config())
        self.tokenizer = Tokenizer.from_str(m.read_file("tokenizer.json").decode("utf-8"))
        tcfg = json.loads(m.read_file("tokenizer_config.json")) if "tokenizer_config.json" in files else {}
        self.profile = _merge(read_profile(m), profile or {})
        self._template = self._compile_template(_template_source(m, tcfg))
        self._bos = tcfg.get("bos_token")
        self._picture_pad = (m.config() or {}).get("image_token_id")
        p = self.profile
        th = p["thinking"]
        self.thinking_supported = bool(th.get("supported"))
        self.thinking = bool(th.get("default")) if thinking is None else bool(thinking)
        if self.thinking and not self.thinking_supported:
            raise ValueError("this model's profile has no thinking mode")
        self.effort = effort or p["effort"]["default"]
        self._level(self.effort)
        self.system = system
        self.seed = seed
        # 2026-11-29 (default since the user's decision; speculative=None or 0 turns it off): speculative decoding with
        # n-gram drafts, up to `speculative` drafts per verify step (exact speculative sampling: the same output
        # distribution; greedy: the same tokens). Models without a verify step fall back to plain decoding.
        self.speculative = speculative

        # ---- context: size, RoPE scaling, memory ----
        ctx = p["context"]
        self.context = int(context or ctx.get("default") or 4096)
        if self.context < 64:
            raise ValueError("context must be >= 64 tokens")
        native = ctx.get("native")
        rope = None
        if native and self.context > native:
            rs = ctx.get("rope_scaling") or {}
            if rs.get("type") != "yarn":
                raise ValueError(f"context {self.context} > native {native} and the profile has no yarn rope_scaling")
            rope = {k: v for k, v in rs.items() if k != "type"}
            rope.setdefault("original_max_position_embeddings", native)
            rope["factor"] = max(1.0, self.context / rope["original_max_position_embeddings"])
        self.rope_yarn = rope
        if kv not in ("auto", "f16", "int8", "kvc8"):
            raise ValueError("kv must be 'auto', 'f16', 'int8' or 'kvc8'")
        self.kv = kv
        if kv == "int8":
            os.environ["ATSE_KV8"] = "1"
            os.environ["ATSE_KVC8"] = "0"
        elif kv == "kvc8":
            os.environ["ATSE_KVC8"] = "1"
        elif kv == "f16":
            os.environ["ATSE_KVC8"] = "0"
        if fast_attention:
            os.environ.setdefault("ATSE_DECODE_ATTN", "split")
        heads = self.config.get("num_attention_heads", 16)
        hd = self.config.get("head_dim") or self.config.get("hidden_size", 1024) // heads
        # the cache the engine will use (for the memory check before loading): "auto" follows its default
        self._kv_kind = kv if kv != "auto" else ("kvc8" if self.context >= 4096 and hd == 128 else "f16")
        # direct-attention scratch = heads x block x (2 context + 2 head_dim) f32: bound it to ~256 MiB
        # 2026-11-29 (user decision): 2,048-token prefill chunks from an 8K context (32K prompt 9.8 s instead of
        # 10.7 s with the f16 Q tc kernel, +331 MiB at 32K); 512 below. prefill_chunk= overrides.
        engine_options.setdefault("prefill_chunk", 2048 if self.context >= 8192 else 512)
        block = max(1, min(64, (256 << 20) // (heads * (2 * self.context + 2 * hd) * 4)))
        engine_options.setdefault("attention_block", block)
        if backend == "cuda":
            self._check_memory(device)
        self.engine = Engine(model, device=device, max_tokens=self.context, rope_yarn=rope, **engine_options)
        # S6 (2026-12-15): a model with an MTP head drafts with it (3 drafts per verify step: 1.45-1.57x decode on the
        # split 35B MoE file, same tokens), others with n-grams
        try:
            self._mtp = bool(self.engine.info().get("mtp"))
        except Exception:
            self._mtp = False

        # ---- token ids of the control strings ----
        self._stop = [i for i in (self._single_id(s) for s in p.get("stop", [])) if i is not None]
        self._stop = sorted(set(self._stop) | set(self.engine.info()["eos_token_ids"]))
        if self.thinking_supported:
            self._think_start = self._single_id(th["start"])
            self._think_end = self._single_id(th["end"])
            if self._think_end is None:
                raise ValueError(f"thinking end marker {th['end']!r} is not a single token")
            self._force = self.encode(th["force_close"])
            if self._think_end not in self._force:
                raise ValueError("force_close must contain the thinking end marker")
        self.messages: list[dict[str, Any]] = []
        self._kv: list[int] = []
        self.last_prompt_tokens = 0

    # ---- helpers ----
    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def decode(self, ids: Sequence[int]) -> str:
        return self.tokenizer.decode(list(ids), skip_special_tokens=False)

    def _single_id(self, s: str) -> int | None:
        i = self.tokenizer.token_to_id(s)
        if i is not None:
            return i
        ids = self.encode(s)
        return ids[0] if len(ids) == 1 else None

    def _level(self, effort: str) -> dict:
        levels = self.profile["effort"]["levels"]
        if effort not in levels:
            raise ValueError(f"effort {effort!r}: levels are {', '.join(levels)}")
        return levels[effort]

    def _check_memory(self, device: int) -> None:
        from .runtime import cuda_devices

        if not self.config:
            return
        need = kv_cache_bytes(self.config, self.context, self._kv_kind)
        try:
            free = next(d["free_mem_bytes"] for d in cuda_devices() if d["index"] == device)
        except Exception:  # noqa: BLE001 - leave the error to the engine
            return
        if need > free:
            alt = kv_cache_bytes(self.config, self.context, "int8")
            fit = int(self.context * free / need * 0.9)
            hint = f"kv='int8' needs {alt / 2**30:.1f} GiB; " if self._kv_kind == "f16" else ""
            raise MemoryError(f"context {self.context}: the KV cache needs {need / 2**30:.1f} GiB, device {device} has "
                              f"{free / 2**30:.1f} GiB free ({hint}about {fit} tokens fit)")

    @staticmethod
    def _compile_template(src):
        if not src:
            return None
        if isinstance(src, list):
            src = next(t["template"] for t in src if t.get("name") == "default")
        import jinja2
        from jinja2.sandbox import ImmutableSandboxedEnvironment

        def raise_exception(msg):
            raise jinja2.exceptions.TemplateError(msg)

        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
        env.filters["tojson"] = lambda x, indent=None, ensure_ascii=False: json.dumps(x, indent=indent,
                                                                                      ensure_ascii=ensure_ascii)
        env.globals["raise_exception"] = raise_exception
        # {% generation %} / {% endgeneration %} (transformers' assistant-token mask for training) render nothing
        import re
        src = re.sub(r"\{%-?\s*(end)?generation\s*-?%\}", "", src)
        return env.from_string(src)

    def render(self, messages: list[dict[str, Any]], *, thinking: bool) -> str:
        """The prompt text for ``messages`` plus the assistant generation prompt."""
        if self._template is None:  # plain transcript
            text = "".join(f"{m['role']}: {m['content']}\n" for m in messages)
            return text + "assistant:"
        kw: dict[str, Any] = {"messages": messages, "add_generation_prompt": True, "bos_token": self._bos or ""}
        if self.thinking_supported:
            kw[self.profile["thinking"].get("template_switch", "enable_thinking")] = thinking
        return self._template.render(**kw)

    @property
    def pictures(self) -> bool:
        """The model can read pictures (``send(..., pictures=[...])``)."""
        return bool(self.engine.info().get("pictures"))

    def _with_pictures(self, ids: list[int], turns: list[dict[str, Any]]) -> list[int]:
        """The template wrote one placeholder per picture: the picture's own tokens in its place."""
        files = [p["file"] for m in turns if isinstance(m["content"], list) for p in m["content"] if p["type"] == "image"]
        if not files:
            return ids
        if ids.count(self._picture_pad) != len(files):
            raise ValueError("the chat template did not write one place per picture")
        out, left = [], iter(files)
        for t in ids:
            out.extend(self.engine._e.add_picture(next(left))[0] if t == self._picture_pad else [t])
        return out

    def _conversation(self, extra: list[dict[str, Any]]) -> list[dict[str, Any]]:
        sys_ = [{"role": "system", "content": self.system}] if self.system else []
        return sys_ + self.messages + extra

    # ---- state ----
    @property
    def tokens_in_cache(self) -> int:
        return len(self._kv)

    def reset(self, *, system: str | None = None) -> None:
        """Forget the conversation (the KV cache is reused only for a shared prefix, e.g. the system prompt)."""
        self.messages = []
        if system is not None:
            self.system = system

    def undo(self) -> None:
        """Drop the last user / assistant exchange."""
        while self.messages and self.messages[-1]["role"] != "user":
            self.messages.pop()
        if self.messages:
            self.messages.pop()

    def usage(self) -> dict[str, Any]:
        info = self.engine.info()
        return {"context": self.context, "tokens_in_cache": len(self._kv), "last_prompt_tokens": self.last_prompt_tokens,
                "kv": "kvc8" if info.get("kvc8") else ("int8" if self.kv == "int8" else "f16"),
                "kv_bytes": info["kv_bytes"], "prefill_tc": info.get("prefill_tc"), "rope_scaling": info["rope_scaling"],
                "thinking": self.thinking, "effort": self.effort, "messages": len(self.messages)}

    # ---- one turn ----
    def send(self, content: str, *, thinking: bool | None = None, effort: str | None = None,
             max_new_tokens: int | None = None, think_budget: int | None | str = "level",
             sampling: dict | None = None, on_text: Callable[[str, str], None] | None = None,
             seed: int | None = None, anti_loop: dict | None = None,
             should_stop: Callable[[], bool] | None = None, pictures: Sequence[str | os.PathLike | bytes] = ()) -> Reply:
        """Add a user message, generate the reply, and add it to the conversation.

        ``pictures``: files (or their bytes) shown before the text (models with a picture network: ``self.pictures``).
        ``thinking`` / ``effort``: this turn only. ``think_budget``: override the level's budget (None = unlimited).
        ``sampling``: overrides of temperature / top_p / top_k / min_p / presence_penalty. ``on_text(kind, text)``
        streams text pieces as they are generated, kind = "reasoning" or "answer". ``anti_loop``: overrides of the
        profile's ``anti_loop`` (DRY + loop detector, see :meth:`_set_anti_loop`; ``{}`` keeps the profile's).
        ``should_stop()``: polled per token; True ends the reply there (kept in the conversation, e.g. Ctrl+C)."""
        thinking = self.thinking if thinking is None else bool(thinking)
        if thinking and not self.thinking_supported:
            raise ValueError("this model's profile has no thinking mode")
        effort = effort or self.effort
        level = self._level(effort)
        p = self.profile
        if thinking:
            cap = level.get("max_new_tokens", 4096)
            budget = level.get("think_budget") if think_budget == "level" else think_budget
        else:
            cap = p.get("non_thinking_max_new_tokens") or level.get("max_new_tokens", 2048)
            budget = None
        if max_new_tokens is not None:
            cap = max_new_tokens
        samp = dict(p["sampling"]["thinking" if thinking else "non_thinking"])
        samp.setdefault("presence_penalty", p["sampling"].get("presence_penalty", 0.0))
        samp.update(sampling or {})

        user = {"role": "user", "content": content}
        if pictures:
            if not self.pictures:
                raise ValueError("this model reads text only")
            files = [p if isinstance(p, bytes) else Path(p).read_bytes() for p in pictures]
            for f in files:
                self.engine._e.add_picture(f)      # refused here, before the conversation changes
            user["content"] = [*({"type": "image", "file": f} for f in files), {"type": "text", "text": content}]
        force_len = len(self._force) if thinking else 0
        min_room = min(cap, 256) + force_len
        dropped = 0
        while True:
            turns = self._conversation([user])
            ids = self._with_pictures(self.encode(self.render(turns, thinking=thinking)), turns)
            room = self.context - len(ids) + 1 - force_len
            if room >= min_room or not self.messages:
                break
            # drop the oldest exchange (user message + its reply)
            self.messages.pop(0)
            while self.messages and self.messages[0]["role"] != "user":
                self.messages.pop(0)
            dropped += 1
        if room < 1:
            raise ValueError(f"prompt of {len(ids)} tokens does not fit the context of {self.context}")
        max_new = max(1, min(cap, room))

        keep = 0
        lim = min(len(self._kv), len(ids) - 1)
        while keep < lim and self._kv[keep] == ids[keep]:
            keep += 1
        # hybrid models can only go back to 0, a state snapshot or the whole sequence (2026-12-09: after reset() a
        # shared system prefix made continue_generate refuse the turn)
        keep = self.engine._e.rewind_target(keep)

        # 2026-12-09: templates that open the block in the prompt (e.g. the prompt ends with "<think>" and a newline)
        # start generation inside it; without think_open the engine never counted thinking tokens, so the budget (and the loop
        # detector's close) never fired and thinking ran to max_new
        think_open = False
        if thinking and getattr(self, "_think_start", None) is not None:
            ls = max((j for j, t in enumerate(ids) if t == self._think_start), default=-1)
            le = max((j for j, t in enumerate(ids) if t == self._think_end), default=-1)
            think_open = ls > le

        streamer = None
        cb = None
        if on_text is None and should_stop is not None:
            def cb(tok: int, forced: bool) -> bool:
                return not should_stop()
        if on_text is not None:
            streamer = _Streamer(self.decode_visible, on_text)
            state = {"in_think": think_open}
            end, start = getattr(self, "_think_end", None), getattr(self, "_think_start", None)

            def cb(tok: int, forced: bool) -> bool:
                if should_stop is not None and should_stop():
                    return False
                if tok in self._stop:
                    return True
                # thinking off: some templates still let the model open an (empty) block: never shown as answer
                if start is not None and tok == start:
                    state["in_think"] = True
                    return True
                if end is not None and tok == end:
                    streamer.flush()
                    state["in_think"] = False
                    return True
                streamer.push(tok, "reasoning" if state["in_think"] else "answer")
                return True

        kw: dict[str, Any] = {}
        if thinking:
            kw = dict(think_end=self._think_end, think_start=self._think_start, think_force=self._force,
                      think_budget=budget, think_open=think_open)
        seed_ = self.seed if seed is None else seed
        self.seed += 1
        self._set_anti_loop({**(p.get("anti_loop") or {}), **(anti_loop or {})})
        out, stats = self.engine._e.continue_generate(
            keep, ids[keep:], max_new, samp.get("temperature", 0.0), samp.get("top_k", 0), samp.get("top_p", 1.0),
            samp.get("min_p", 0.0), samp.get("presence_penalty", 0.0), seed_, self._stop, on_token=cb,
            **(self._spec_kw(ids) if self.speculative else {}), **kw)
        if streamer is not None:
            streamer.flush()
        fed = stats["seq_len"] - len(ids)
        self._kv = ids + out[:fed]
        self.last_prompt_tokens = len(ids)

        body = [t for t in out if t not in self._stop]
        reasoning = None
        answer_ids = body
        tend = getattr(self, "_think_end", None)
        if tend is not None and tend in body and (thinking or getattr(self, "_think_start", None) in body):
            j = body.index(tend)
            r_ids = [t for t in body[:j] if t != self._think_start]
            reasoning = self.decode_visible(r_ids).strip()
            answer_ids = body[j + 1:]
        elif thinking and (think_open or self._think_start in body):  # still thinking when max_new ran out
            reasoning = self.decode_visible([t for t in body if t != self._think_start]).strip()
            answer_ids = []
        answer = self.decode_visible(answer_ids).strip()
        stats = dict(stats)
        stats.update(dropped_turns=dropped, think_budget=budget, max_new_tokens=max_new, prompt_total=len(ids))
        self.messages.append(user)
        msg: dict[str, Any] = {"role": "assistant", "content": answer}
        if reasoning is not None:
            msg["reasoning_content"] = reasoning
        self.messages.append(msg)
        return Reply(answer=answer, reasoning=reasoning, tokens=out, thinking=thinking, effort=effort, stats=stats)

    def _spec_kw(self, ids) -> dict:
        if self._mtp:
            return dict(speculative=min(int(self.speculative), 3), history=list(ids), drafter="mtp")
        return dict(speculative=self.speculative, history=list(ids), ngram_min=2)

    def _set_anti_loop(self, al: dict) -> None:
        """2026-12-09: DRY penalty and loop detector of the engine (Engine.set_anti_loop). Keys: dry_multiplier
        (0 = off), dry_base, dry_allowed_length, dry_range, dry_breakers (strings; every single token made of 1-4
        copies of one counts), detect_len (0 = off), detect_long, boost, max_strikes."""
        kw = {k: v for k, v in al.items() if k != "dry_breakers"}
        ids: set[int] = set()
        for b in al.get("dry_breakers") or []:
            for n in range(1, 5):
                i = self._single_id(b * n)
                if i is not None:
                    ids.add(i)
        self.engine._e.set_anti_loop(dry_breakers=sorted(ids), **kw)

    def decode_visible(self, ids: Sequence[int]) -> str:
        return self.tokenizer.decode(list(ids), skip_special_tokens=True)


def write_profile_dir(src_dir: str | os.PathLike, profile: dict | str | os.PathLike, out_dir: str | os.PathLike) -> str:
    """A staging copy of a HF model directory with ``atse_chat.json`` added (hard links where possible), for
    the model build to embed."""
    import shutil

    if not isinstance(profile, dict):
        with open(profile, encoding="utf-8") as f:
            profile = json.load(f)
    if profile.get("format") != PROFILE_FORMAT:
        raise ValueError(f"profile format must be {PROFILE_FORMAT!r}")
    os.makedirs(out_dir, exist_ok=True)
    for name in os.listdir(src_dir):
        s, d = os.path.join(src_dir, name), os.path.join(out_dir, name)
        if os.path.isfile(s) and not os.path.exists(d) and name != PROFILE_FILE:
            try:
                os.link(os.path.realpath(s), d)
            except OSError:
                shutil.copyfile(s, d)
    with open(os.path.join(out_dir, PROFILE_FILE), "w", encoding="utf-8") as f:
        json.dump(profile, f, indent=1)
    return os.fspath(out_dir)


__all__ = ["Chat", "Reply", "QWEN3_PROFILE", "PROFILE_FILE", "default_profile", "read_profile", "kv_cache_bytes",
           "write_profile_dir"]
