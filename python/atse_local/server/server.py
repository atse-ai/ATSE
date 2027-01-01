"""ATSE Local model server (`atse-local serve`): one .atse model on the native ATSE CUDA engine, behind an
OpenAI-compatible /v1 API (the subset llama-server offers), so editors, agents and chat apps can use it.

Routes: POST /v1/chat/completions (SSE streaming and not; tools, n), POST /v1/responses (nothing is stored), POST /v1/completions, GET /v1/models, GET /health, GET /props, POST /tokenize,
POST /detokenize, GET /notice (the model's embedded NOTICE and LICENSE). While the model loads every route answers
503 "Loading model" (as llama-server does); if loading fails, every route answers 500 with the engine's error.

How it differs from llama-server, by design of the engine and these models:
  * Images (PNG, JPEG, WebP, GIF, BMP inside the request as data: URLs) are read when the model has its picture network,
    in the file or in <model>-vision.atse next to it; web addresses are not fetched. No audio or video.
  * One request at a time by default. With --parallel N, up to N requests generate together (continuous batching:
    one batched decode step for every generating request; prompts are read in chunks between steps), each with its
    own KV cache and sampling; --prefix-cache keeps the states of chats and shared beginnings, so a chat's next turn
    reads only what is new. --speculative / --snapshots are not available in that mode.
    Requests queue in arrival order; past --max-queue waiting, HTTP 503.
  * One request at a time: the KV cache is reused when a prompt extends the previous sequence exactly. The linear-attention
    state of hybrid models cannot be rewound: for a chat's next turn after thinking they need --snapshots.
  * `stop` strings are applied to the answer text. `response_format` (json_object, with or without a schema, and
    json_schema) is enforced while the answer is written, without drafts; `repeat_penalty`, `frequency_penalty` and DRY are ignored; `logprobs` and `logit_bias` are refused (presence_penalty is supported).
  * The engine refuses to load a model that does not fit the GPU instead of spilling into system RAM; that error is
    reported, never retried with offload.

Run it with `atse-local serve <model>` or `python -m atse_local.server.server --model <file.atse>`.
It listens on 127.0.0.1 by default: there is no authentication.
"""

import argparse
import asyncio
import collections
import concurrent.futures
import dataclasses
import queue
import json
import logging
import os
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any, AsyncIterator, Dict, List, Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from protocol import (  # noqa: E402
    answer_count, answer_schema, encode_long, OutputSplitter, place_pictures, refuse_unsupported,
    RequestError, reuse_prefix, sampling_for, snapshot_cuts, splits_words, stop_strings, text_messages,
    thinking_for,
)
import responses  # noqa: E402
from tool_calls import CLOSE, OPEN, ToolSplitter, decode_with_marks, forced_call, forced_schema, request_tools, template_messages  # noqa: E402

log = logging.getLogger("atse-server")
MAX_PARALLEL = 8


def check_limit(req: Dict[str, Any]) -> None:
    """A negative word limit is a mistake of the caller; -1 means none, as in llama.cpp."""
    for k in ("max_tokens", "max_completion_tokens"):
        if req.get(k) is not None and int(req[k]) < -1:
            raise RequestError(f"'{k}' must not be negative (-1: no limit)")


class Cancelled(Exception):
    """The client went away before its request reached the engine."""


class AtseBackend:
    """The loaded model, its tokenizer and chat template, and the one worker thread that runs the engine."""

    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.status = "loading"
        self.error: Optional[str] = None
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="atse-engine")
        self.waiting = 0
        self.kv: List[int] = []          # the token sequence in the engine's cache (worker thread only)
        self.told_frequency = False
        self.tool_marks: Dict[int, str] = {}
        self.turn_open: Optional[int] = None   # <|im_start|> id when --snapshots is on (snapshot_cuts)
        self.seed = int(args.seed)
        self.loaded_at = 0.0
        self.notice = ""
        self.batch: Optional["BatchRunner"] = None   # --parallel > 1
        self.fit: Optional[int] = None                # users whose caches fit in free VRAM after loading
        self.seq_bytes = 0                            # one user's cache (--parallel)
        self.seq_bytes_1k = 0                         # one user's cache at 1K tokens (paged KV), 0 = not growable
        self.fit_1k: Optional[int] = None

    def full(self) -> bool:
        """No room for another request: --max-queue waiting beyond the --parallel slots (counted from arrival, so
        requests arriving together are not refused before the engine thread takes them)."""
        return self.waiting >= self.args.max_queue + (self.args.parallel if self.batch is not None else 0)

    def queued(self) -> int:
        """Requests waiting for the engine (in parallel mode the running ones are not counted)."""
        return max(0, self.waiting - self.batch.active()) if self.batch is not None else self.waiting

    # ---- loading ----
    def load(self) -> None:
        try:
            self._load()
            self.status = "ok"
            mtp = (f"MTP {min(self.args.mtp, 3)} drafts" if getattr(self, "mtp_single", False)
                   else "MTP (users share drafts)" if getattr(self, "mtp", False) else "MTP off")
            log.info("ready: %s (%s), context %d, %s, load %.1f s", self.args.alias, self.args.model, self.ctx, mtp,
                     time.time() - self.loaded_at)
        except Exception as exc:  # noqa: BLE001 - reported on every route
            self.status, self.error = "failed", f"{type(exc).__name__}: {exc}"
            log.error("load failed: %s", self.error)

    def _load(self) -> None:
        self.loaded_at = time.time()
        if self.args.atse_python and self.args.atse_python not in sys.path:
            sys.path.insert(0, self.args.atse_python)
        import atse  # noqa: F401 - imported first so a missing package fails with a clear message
        from atse.chat import Chat, read_profile
        from atse.runtime import cuda_devices
        from tokenizers import Tokenizer
        portable = self.args.engine == "portable"        # 12-24: AMD, Intel, Apple, older NVIDIA (atse.anygpu)
        if portable:
            from atse.anygpu import Engine
        else:
            from atse.runtime import Engine

        path = self.args.model
        if not os.path.isfile(path):
            raise FileNotFoundError(f"model file not found: {path}")
        m = atse.load(path)
        files = m.files()
        if "tokenizer.json" not in files:
            raise ValueError("the model file has no embedded tokenizer.json")
        self.tokenizer = Tokenizer.from_str(m.read_file("tokenizer.json").decode("utf-8"))
        self.split_words = splits_words(self.tokenizer)
        # some models (Qwen4) list the marks around a tool call as special tokens, which decoding leaves out
        self.tool_marks = {i: t for t in (OPEN, CLOSE) for i in [self.tokenizer.token_to_id(t)]
                           if i is not None and not self.tokenizer.decode([i], skip_special_tokens=True)}
        tcfg = json.loads(m.read_file("tokenizer_config.json")) if "tokenizer_config.json" in files else {}
        template_src = (m.read_file("chat_template.jinja").decode("utf-8") if "chat_template.jinja" in files
                        else tcfg.get("chat_template"))
        if not template_src:
            raise ValueError("the model file has no chat template")
        self.template = Chat._compile_template(template_src)
        self.bos = tcfg.get("bos_token") or ""
        self.notice = "\n\n".join(m.read_file(n).decode("utf-8", "replace") for n in ("NOTICE", "LICENSE")
                                  if n in files)

        config = m.config() or {}
        text_cfg = config.get("text_config") or config     # Qwen3.5 nests the language model's config
        self.profile = read_profile(m)
        native = text_cfg.get("max_position_embeddings") or self.profile["context"].get("native")
        self.ctx = int(self.args.ctx)
        if native and self.ctx > native:
            raise ValueError(f"--ctx {self.ctx} is larger than the model's native context ({native})")
        th = self.profile["thinking"]

        # Engine sizing as atse.chat.Chat does it (Chat itself expects a flat config, which Qwen3.5 does not have).
        heads = text_cfg.get("num_attention_heads", 16)
        hd = text_cfg.get("head_dim") or text_cfg.get("hidden_size", 1024) // heads
        block = max(1, min(64, (256 << 20) // (heads * (2 * self.ctx + 2 * hd) * 4)))
        free, cc = None, (0, 0)
        try:
            if portable:
                raise LookupError("the graphics APIs do not report free memory")
            free, cc = next((d["free_mem_bytes"], d["compute_capability"]) for d in cuda_devices()
                            if d["index"] == self.args.device)
        except Exception:  # noqa: BLE001 - the engine reports device problems itself
            pass
        log.info("loading %s on GPU %d (%s GiB free), context %d", path, self.args.device,
                 f"{free / 2**30:.1f}" if free is not None else "?", self.ctx)
        # 2048-token prompt chunks are faster at long contexts, but their work buffers need more memory than the
        # engine's load check allows for: a model that fills the card (a 27B b4 model at 12K) runs out there,
        # so fall back to 512.
        chunks = [2048, 512] if self.ctx >= 8192 else [512]
        # 12-20: an MoE model split between GPU and RAM copies its RAM experts to the card once per chunk: chunks of 4,096
        # read prompts ~12% faster (cards with tensor cores; older ones run those experts on the CPU)
        if (self.ctx >= 8192 and int(text_cfg.get("num_experts") or 0) > 0 and cc[0] >= 8
                and free is not None and os.path.getsize(path) > free):
            # 12-31: cards up to ~10 GB read prompts layer by layer, which needs no large pieces: at 8 GB pieces of 2,048 leave room for
            # ~240 more experts (answers +5 %, 12K prompts -5 %, 4K prompts +9 %)
            kept = sum(int(os.environ.get(k) or 0) for k in ("ATSE_VRAM_RESERVE_MIB",)) << 20
            if free - kept > 9 << 30:
                chunks = [4096] + chunks
            # 12-20: more VRAM kept free than a running desktop needs now, lent to experts after the warm-up and handed
            # back when a browser or a video takes it (with 300 MiB free and nothing to hand back the speed halved)
            if self.args.parallel <= 1 and os.environ.get("ATSE_MOE_LOANS", "1").strip() != "0":
                os.environ.setdefault("ATSE_VRAM_ROOM_MIB", "900")
                self.lend = True
        # T1 (2026-12-16): without --mtp the MTP head is not loaded (its weights and snapshot buffers go to experts)
        if not getattr(self.args, "mtp", 0):
            os.environ.setdefault("ATSE_MTP", "0")
        # 12-19: with --parallel N the split plan of a MoE model leaves room for the users' caches and the batched steps'
        # buffers (it filled the card with experts and the second user's cache was refused); dense models ignore it
        if self.args.parallel > 1:
            os.environ.setdefault("ATSE_VRAM_RESERVE_MIB", str(900 + 100 * min(self.args.parallel, 16)))
        if self.args.prefill_chunk:
            chunks = [int(self.args.prefill_chunk)]
        for n, chunk in enumerate(chunks):
            try:
                self.engine = Engine(path, device=self.args.device, max_tokens=self.ctx, prefill_chunk=chunk,
                                     attention_block=block, embedding_on_host=bool(self.args.host_embed),
                                     **({"peer_device": self.args.peer_device}
                                        if getattr(self.args, "peer_device", None) is not None else {}))
                break
            except Exception as exc:
                if n + 1 < len(chunks) and "out of device memory" in str(exc):
                    log.warning("prefill chunk %d does not fit (%s); retrying with %d", chunk, exc, chunks[n + 1])
                    continue
                where = f" (GPU {self.args.device} had {free / 2**30:.1f} GiB free)" if free is not None else ""
                raise RuntimeError(f"the ATSE engine refused to load {os.path.basename(path)}{where}: {exc}") from exc
        info = self.engine.info()
        self.engine_info = {k: info.get(k) for k in ("arch", "layers", "weight_bytes", "kv_bytes", "device",
                                                     "max_tokens", "kvc8", "max_position_embeddings",
                                                     "moe_peer_device", "moe_peer_experts")}
        if info.get("moe_peer_device") is not None:
            log.info("multi-GPU overflow: GPU %s holds %s experts", info["moe_peer_device"], info.get("moe_peer_experts"))

        self.pictures = bool(info.get("pictures"))
        self.picture_pad = config.get("image_token_id")

        def single(s: str) -> Optional[int]:
            i = self.tokenizer.token_to_id(s)
            if i is not None:
                return i
            ids = self.encode(s)
            return ids[0] if len(ids) == 1 else None

        self.stop_ids = sorted({i for i in (single(s) for s in self.profile.get("stop", [])) if i is not None}
                               | set(info["eos_token_ids"]))
        self.think_supported = bool(th.get("supported"))
        self.think_start = single(th["start"]) if self.think_supported else None
        self.think_end = single(th["end"]) if self.think_supported else None
        self.force = self.encode(th["force_close"]) if self.think_supported else []
        self.think_start_text = th.get("start", "<think>")
        # --mtp: speculative decoding with the model's own multi-token-prediction head (hybrid checkpoints with mtp.*)
        # one request at a time: N drafts per round in the single-sequence loop (S2, 2026-12-12: rejected drafts roll
        # back from per-token snapshots; 9B hybrid model, temperature 0.6: 117 -> 159 tok/s at N = 2); --parallel 2+: the
        # scheduler drafts 1 token while 1 user generates (plain batching is faster from 2 users)
        self.mtp = bool(self.args.mtp) and bool(info.get("mtp")) and self.args.parallel > 1
        self.mtp_single = bool(self.args.mtp) and bool(info.get("mtp")) and self.args.parallel <= 1
        if self.args.mtp and not info.get("mtp"):
            log.warning("--mtp: this model has no MTP head; decoding without drafts")
        if self.args.draft_vocab and info.get("mtp"):
            ids = [int(x) for x in open(self.args.draft_vocab, encoding="utf-8").read().split()][: self.args.draft_vocab_size]
            log.info("MTP draft vocabulary: %d tokens (%s)", self.engine.set_draft_vocab(ids), self.args.draft_vocab)
        turn_token = single("<|im_start|>")
        self.turn_open = turn_token if self.args.snapshots > 0 else None
        self.engine.set_tokenizer(self.tokenizer.to_str(), self.stop_ids)      # for response_format
        # A short sampled reply through the engine, as a request would run: the first call captures CUDA graphs and
        # sets up the sampler (~2.5 s), better here than in the first user's request.
        t0 = time.perf_counter()
        warm = self.encode("<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>\n")
        kw = dict(think_end=self.think_end, think_start=self.think_start, think_force=self.force, think_budget=4,
                  think_open=True) if self.think_supported else {}
        self.engine._e.continue_generate(0, warm, 8, 0.6, 20, 0.95, 0.0, 0.0, 0, self.stop_ids, **kw)
        if getattr(self, "lend", False) and hasattr(self.engine._e, "moe_loans"):
            # the buffers of drafts and of longer prompts exist before the rest of the VRAM is lent (12-28: a prompt long
            # enough for the staged path, ATSE_WARM_LONG=1, off until tested; before, ~120 MiB came with the first real question, over the limit of a 6 GB card)
            long_warm = (warm * (600 // len(warm) + 1))[:max(len(warm), min(600, self.ctx // 2))]
            for p in ([warm, long_warm] if os.environ.get("ATSE_WARM_LONG", "0") == "1" else [warm]):
                kd = dict(history=list(p), speculative=min(self.args.mtp, 3), drafter="mtp") if self.mtp_single else {}
                self.engine._e.continue_generate(0, p, 12, 0.0, 0, 1.0, 0.0, 0.0, 0, [], **kd)
            n_ex, n_by = self.engine._e.moe_loans(True, True)
            if n_ex:
                log.info("%d more experts (%.0f MiB) in the free VRAM, handed back when other programs need it",
                         n_ex, n_by / 2**20)
        log.info("warm-up %.1f s", time.perf_counter() - t0)
        self.kv = []
        self.batch: Optional[BatchRunner] = None
        if self.args.parallel > 1:
            t0 = time.perf_counter()
            self.engine.batch_config(max_batch=self.args.parallel)
            if self.mtp:
                # before any request: sequences made from now on get their own MTP cache
                k, mu, _, _ = self.engine.batch_spec(min(self.args.mtp, 3), 1)
                log.info("MTP drafts: %d per step while at most %d users generate", k, mu)
            rid = self.engine.batch_submit(warm, 8, temperature=0.6, top_k=20, top_p=0.95, seed=0,
                                           stop=self.stop_ids)
            while self.engine.batch_active():
                self.engine.batch_step()
            # every batch size once (each has its own CUDA graph) and a long prompt (its kernels load on first use:
            # 12 s for the first users of a cold 9B server, 2026-12-12): user i stops after i + 2 tokens, so the
            # batch shrinks from --parallel to 1 one step at a time
            long_warm = (warm * (600 // max(1, len(warm)) + 1))[:600]
            for i in range(self.args.parallel):
                self.engine.batch_submit(long_warm if i == 0 else warm, i + 2, stop=[])
            while self.engine.batch_active():
                self.engine.batch_step()
            log.info("batched warm-up %.1f s (request %d); %d parallel slots", time.perf_counter() - t0, rid,
                     self.args.parallel)
            if self.args.prefix_cache > 0:
                # prompt states kept across requests (after the warm-up, so its prompt is not one of them)
                self.engine.batch_prefix_cache(self.args.prefix_cache, 64, turn_token)
                log.info("prompt-prefix cache: up to %d prompt states kept (dropped first when VRAM runs short)",
                         self.args.prefix_cache)
            if hasattr(self.engine._e, "trim_memory"):
                self.engine._e.trim_memory()      # the warm-up's freed buffers back to the driver: true free VRAM
            # VRAM admission: each user needs its own cache; new_seq keeps a 768 MiB margin (ATSE_VRAM_MARGIN_MIB).
            # Hybrid models: a user's cache starts at its prompt's length and grows (paged KV), so short chats take
            # far less than a whole context. Users past what fits wait for a running request to end.
            info = self.engine.info()
            per = int(info.get("seq_bytes") or 0)
            self.seq_bytes = per
            self.seq_bytes_1k = int(info.get("seq_bytes_1k") or 0) if info.get("kv_growable") else 0
            try:
                free_now = next(d["free_mem_bytes"] for d in cuda_devices() if d["index"] == self.args.device)
            except Exception:  # noqa: BLE001
                free_now = None
            margin = int(os.environ.get("ATSE_VRAM_MARGIN_MIB", "768")) << 20
            self.fit = max(0, (free_now - margin) // per) if per and free_now is not None else None
            if self.seq_bytes_1k and free_now is not None:
                self.fit_1k = max(0, (free_now - margin) // self.seq_bytes_1k)
                log.info("user caches grow with use: %.0f MiB for 1K tokens, %.0f MiB for the whole context; %.1f GiB "
                         "free -> %d users at 1K tokens, %d at the whole context", self.seq_bytes_1k / 2**20,
                         per / 2**20, free_now / 2**30, self.fit_1k, self.fit)
            elif self.fit is not None:
                log.info("one user's cache: %.0f MiB; %.1f GiB free -> %d users fit at once%s", per / 2**20,
                         free_now / 2**30, self.fit,
                         "" if self.fit >= self.args.parallel else
                         f" (fewer than --parallel {self.args.parallel}: the others wait for a free cache; "
                         f"lower --ctx to fit more)")
            if hasattr(self.engine._e, "moe_loans"):
                n_ex, n_by = self.engine._e.moe_loans(True)      # a split MoE model: the caches' unused room to experts
                if n_ex:
                    log.info("%d more experts (%.0f MiB) in the room kept for user caches, handed back as caches grow",
                             n_ex, n_by / 2**20)
            self.batch = BatchRunner(self, self.args.parallel)

    # ---- text ----
    def encode(self, text: str) -> List[int]:
        return encode_long(self.tokenizer, text, self.split_words)

    def decode(self, ids: List[int]) -> str:
        return decode_with_marks(lambda x: self.tokenizer.decode(x, skip_special_tokens=True), ids, self.tool_marks)

    def render(self, messages: List[Dict[str, Any]], tools: Any, thinking: bool) -> str:
        import jinja2

        kw: Dict[str, Any] = {"messages": messages, "add_generation_prompt": True, "bos_token": self.bos}
        if tools:
            kw["tools"] = tools
        if self.think_supported:
            kw[self.profile["thinking"].get("template_switch", "enable_thinking")] = thinking
        try:
            return self.template.render(**kw)
        except jinja2.exceptions.TemplateError as exc:
            raise RequestError(f"chat template: {exc}") from exc

    # ---- one request ----
    def prepare(self, req: Dict[str, Any]) -> Dict[str, Any]:
        """Parses and tokenizes a request (raises RequestError for a bad one). Runs off the event loop."""
        try:
            return self._prepare_text(req) if "messages" not in req and "prompt" in req else self._prepare_chat(req)
        except RequestError:
            raise
        except (TypeError, ValueError, AttributeError, KeyError) as exc:      # a value of the wrong kind
            raise RequestError(f"the request has a value of the wrong kind: {exc}") from exc

    def _prepare_text(self, req: Dict[str, Any]) -> Dict[str, Any]:
        """/v1/completions: the prompt goes on as it is, without the chat template."""
        refuse_unsupported(req)
        for key in ("suffix", "echo"):
            if req.get(key):
                raise RequestError(f"'{key}' is not supported by this server")
        prompt = req["prompt"]
        if isinstance(prompt, list) and len(prompt) == 1 and isinstance(prompt[0], (str, list)):
            prompt = prompt[0]
        if isinstance(prompt, str) and prompt:
            ids = self.encode(prompt)
        elif isinstance(prompt, list) and prompt and all(isinstance(t, int) and not isinstance(t, bool) for t in prompt):
            ids = list(prompt)
            if not all(0 <= t < self.tokenizer.get_vocab_size() for t in ids):
                raise RequestError("'prompt' has a token id outside the vocabulary")
        else:
            raise RequestError("'prompt' must be one text or one list of token ids")
        room = self.ctx - len(ids)
        if room < 1:
            raise RequestError(f"request ({len(ids)} tokens) exceeds the available context size ({self.ctx} "
                               f"tokens), try increasing it")
        check_limit(req)
        want = 16 if req.get("max_tokens") is None else int(req["max_tokens"])       # 16: OpenAI's default here
        schema = self._schema(answer_schema(req))
        self.seed += 1
        return {"schema": schema, "ids": ids, "thinking": False, "opened": False, "budget": None,
                "max_new": room if want == -1 else max(1, min(want, room)), "raw": True, "tools": [], "choice": "auto",
                "sampling": sampling_for(req, False, self.profile, self.seed), "stops": stop_strings(req)}

    def _schema(self, schema: Optional[str], what: str = "response_format") -> Optional[str]:
        if schema is not None:
            try:
                self.engine.check_schema(schema)
            except ValueError as exc:
                raise RequestError(f"{what}: {exc}") from None
        return schema

    def _prepare_chat(self, req: Dict[str, Any]) -> Dict[str, Any]:
        refuse_unsupported(req)
        if req.get("frequency_penalty") and not self.told_frequency:
            self.told_frequency = True
            log.warning("'frequency_penalty' has no effect in this server ('presence_penalty' has); said once")
        files: Optional[List[bytes]] = [] if self.pictures else None
        tools, choice = request_tools(req)
        messages = template_messages(text_messages(req.get("messages"), files))
        thinking, budget = thinking_for(req, self.profile, self.args.reasoning_budget)
        if not self.think_supported:
            thinking, budget = False, None
        prompt = self.render(messages, tools, thinking)
        ids = self.encode(prompt)
        if files:
            try:
                ids = place_pictures(ids, self.picture_pad, [self.engine._e.add_picture(f)[0] for f in files])
            except ValueError as exc:
                raise RequestError(str(exc)) from None
        # The template opens <think> in the prompt when thinking is on (Qwen3.5); the output then starts inside it.
        opened = thinking and prompt.rstrip().endswith(self.think_start_text)
        reserve = len(self.force) if thinking else 0
        room = self.ctx - len(ids) - reserve
        if room < 1:
            # llama-server's wording: the backend recognizes it and tells the user to shorten the message.
            raise RequestError(f"request ({len(ids)} tokens) exceeds the available context size ({self.ctx} "
                               f"tokens), try increasing it")
        check_limit(req)
        want = req.get("max_completion_tokens") or req.get("max_tokens")
        max_new = room if want in (None, -1) else max(1, min(int(want), room))
        forced = forced_schema(tools, choice)
        schema = self._schema(forced, "tools") if forced else self._schema(answer_schema(req))
        self.seed += 1
        return {"tools": tools, "choice": choice, "one_call": req.get("parallel_tool_calls") is False, "raw": False,
                "schema": schema, "ids": ids, "thinking": thinking, "opened": opened, "budget": budget, "max_new": max_new,
                "sampling": sampling_for(req, thinking, self.profile, self.seed), "stops": stop_strings(req)}

    def run(self, job: Dict[str, Any], splitter: OutputSplitter, cancel: threading.Event) -> Dict[str, Any]:
        """Generates one reply. Worker thread only (the engine and self.kv are never touched elsewhere)."""
        if cancel.is_set():
            raise Cancelled()
        ids, s = job["ids"], job["sampling"]
        keep = reuse_prefix(self.kv, ids, getattr(self.engine._e, "rewind_target", None))

        def on_token(tok: int, forced: bool) -> bool:
            if cancel.is_set():
                return False
            return splitter.push(tok, forced)

        kw: Dict[str, Any] = {}
        if job["thinking"]:
            kw = dict(think_end=self.think_end, think_start=self.think_start, think_force=self.force,
                      think_budget=job["budget"], think_open=job["opened"])
        # T2 (2026-12-16): the async callback sends tokens to on_token through a native dispatcher thread. Measured at
        # 32K on the split 35B (12-16 server runs): with MTP drafts + host embedding async 154-159
        # tok/s vs sync 102-111; without drafts async 32-34 vs sync 109-112 (the thread waking per token competes with
        # the 11 CPU-expert threads). So: async with drafts, sync without. ATSE_ASYNC_CB=1 / 0 forces one.
        # 12-29: answers with a schema draft too, same text as without (9B, Qwen4); ATSE_SCHEMA_DRAFTS=0 = off
        plain = job["schema"] is not None and os.environ.get("ATSE_SCHEMA_DRAFTS", "1") != "1"
        drafts = (bool(self.args.speculative) or self.mtp_single) and not plain
        if os.environ.get("ATSE_ASYNC_CB", "1" if drafts else "0") == "1":
            kw["async_callback"] = True
        if job["schema"] is not None:
            kw.update(schema=job["schema"], schema_after=self.think_end if job["opened"] else None)
        if plain:
            pass
        elif self.args.speculative:
            kw.update(speculative=self.args.speculative, history=list(ids), ngram_min=2)
        elif self.mtp_single:
            kw.update(speculative=min(self.args.mtp, 3), history=list(ids), drafter="mtp")
        t0 = time.perf_counter()
        self.kv = []      # unknown until the call returns: a failure must not leave a stale cache behind
        cached, pos = keep, keep
        cuts = snapshot_cuts(ids, keep, self.turn_open)
        if cuts:
            # Feed up to each turn opener and snapshot there, so the next turn / an edit can resume (see snapshot_cuts).
            self.engine._e.truncate(keep)
            for cut in cuts:
                self.engine._e.feed(list(ids[pos:cut]))
                self.engine._e.snapshot()
                pos = cut
            keep = pos
        t_feed = time.perf_counter() - t0
        out, stats = self.engine._e.continue_generate(
            keep, ids[keep:], job["max_new"], s.temperature, s.top_k, s.top_p, s.min_p, s.presence_penalty,
            s.seed, self.stop_ids, on_token=on_token, **kw)
        wall = time.perf_counter() - t0
        fed = stats["seq_len"] - len(ids)
        self.kv = list(ids) + list(out[:max(0, fed)])
        splitter.finish()
        keep = cached     # what came from the cache; the segments fed above count as prompt
        stats = dict(stats, wall_s=wall, keep=keep)
        if splitter.stopped or stats.get("stopped_on_eos"):
            finish = "stop"
        elif stats.get("cancelled"):
            finish = "stop"
        else:
            finish = "length"
        prompt_s = (stats.get("time_to_first_token_s") or 0.0) + t_feed
        n_prefill = len(ids) - keep
        gen = stats.get("generated_tokens", len(out))
        timings = {
            "prompt_n": n_prefill, "cache_n": keep,
            "prompt_ms": round(prompt_s * 1000, 1),
            "prompt_per_second": round(n_prefill / prompt_s, 1) if prompt_s > 0 else None,
            "predicted_n": gen,
            "predicted_ms": round((stats.get("decode_s") or 0.0) * 1000, 1),
            "predicted_per_second": round(stats.get("decode_tokens_per_s") or 0.0, 1),
            "think_tokens": stats.get("think_tokens", 0), "think_forced": bool(stats.get("think_forced")),
        }
        log.info("request: prompt %d (cached %d) at %s tok/s, %d generated at %.1f tok/s, think %d%s, %s, %.2f s",
                 len(ids), keep, timings["prompt_per_second"], gen, timings["predicted_per_second"],
                 timings["think_tokens"], " (budget hit)" if timings["think_forced"] else "", finish, wall)
        usage = {"prompt_tokens": len(ids), "completion_tokens": gen, "total_tokens": len(ids) + gen,
                 "prompt_tokens_details": {"cached_tokens": keep}}
        return {"finish_reason": finish, "usage": usage, "timings": timings,
                "cut_off_thinking": job["thinking"] and job["opened"] and not splitter.think_closed}


def _no_vram(exc: Exception) -> bool:
    """The engine had no GPU memory for another user's cache (new_seq's check, or a failed allocation)."""
    m = str(exc)
    return "not enough GPU memory" in m or "out of device memory" in m


GATHER_S = max(0.0, float(os.environ.get("ATSE_SERVER_GATHER_MS", "2"))) / 1000.0


class _Live:
    """One request in the batched engine (BatchRunner's thread only)."""

    def __init__(self, job: Dict[str, Any], splitter: OutputSplitter, cancel: threading.Event,
                 fut: "concurrent.futures.Future", queued_at: float):
        self.job, self.splitter, self.cancel, self.fut = job, splitter, cancel, fut
        self.queued_at, self.started = queued_at, time.perf_counter()
        self.first: Optional[float] = None
        self.n = 0
        self.forced_left = 0
        self.in_think = bool(job["thinking"] and job["opened"])
        self.think_done = False
        self.think_tokens = 0
        self.think_forced = False
        self.cached = 0                  # prompt tokens copied from the prefix cache


class BatchRunner:
    """--parallel N: one engine thread drives the continuous-batching scheduler (Engine.batch_*); up to N requests
    are in the engine at once, the rest wait here in arrival order."""

    def __init__(self, backend: AtseBackend, slots: int):
        self.b, self.e, self.slots = backend, backend.engine, slots
        self.inbox: "queue.Queue[tuple]" = queue.Queue()
        self.waiting: "collections.deque[tuple]" = collections.deque()
        self.live: Dict[int, _Live] = {}
        self.busy = [0, 0.0, 0.0]                          # steps, engine s, host s since the batch went busy
        threading.Thread(target=self._loop, name="atse-batch", daemon=True).start()

    def submit(self, job: Dict[str, Any], splitter: OutputSplitter, cancel: threading.Event
               ) -> "concurrent.futures.Future":
        fut: "concurrent.futures.Future" = concurrent.futures.Future()
        self.inbox.put((job, splitter, cancel, fut, time.perf_counter()))
        return fut

    def active(self) -> int:
        return len(self.live)

    # ---- engine thread ----
    def _loop(self) -> None:
        while True:
            try:
                self._tick()
            except Exception as exc:  # noqa: BLE001 - an engine failure ends every request in it, not the server
                log.exception("batched step failed")
                for rid, st in list(self.live.items()):
                    try:
                        self.e.batch_cancel(rid)
                    except Exception:  # noqa: BLE001
                        pass
                    if not st.fut.done():
                        st.fut.set_exception(exc)
                self.live.clear()

    def _tick(self) -> None:
        if not self.live and not self.waiting:
            self.waiting.append(self.inbox.get())          # idle: block until a request comes
            # P1 (2026-12-13): requests sent together arrive a few ms apart; gather them so their prompts are read in
            # one packed pass (ATSE_SERVER_GATHER_MS, default 2; 0 = off)
            end = time.perf_counter() + GATHER_S
            while True:
                left = end - time.perf_counter()
                if left <= 0:
                    break
                try:
                    self.waiting.append(self.inbox.get(timeout=left))
                except queue.Empty:
                    break
        while True:
            try:
                self.waiting.append(self.inbox.get_nowait())
            except queue.Empty:
                break
        self._admit()
        for rid, st in list(self.live.items()):
            if st.cancel.is_set():                         # client gone
                self.e.batch_cancel(rid)
                self._finish(rid, "cancelled")
        if not self.live:
            return
        t0 = time.perf_counter()
        out = self.e.batch_step()
        t1 = time.perf_counter()
        for rid, tok, fin in out:
            st = self.live.get(rid)
            if st is None:
                continue
            if tok is not None and not self._token(rid, st, tok):
                self.e.batch_cancel(rid)                   # a stop string matched
                self._finish(rid, "stop")
                continue
            if fin is not None:
                self._finish(rid, fin)
        busy = self.busy
        busy[0] += 1
        busy[1] += t1 - t0
        busy[2] += time.perf_counter() - t1
        if not self.live and busy[0]:
            log.info("batch idle: %d steps, engine %.2f ms/step, server %.2f ms/step", busy[0],
                     busy[1] * 1000 / busy[0], busy[2] * 1000 / busy[0])
            self.busy = [0, 0.0, 0.0]

    def _admit(self) -> None:
        b = self.b
        while self.waiting and len(self.live) < self.slots:
            job, splitter, cancel, fut, queued_at = self.waiting.popleft()
            if cancel.is_set():
                fut.set_exception(Cancelled())
                continue
            s = job["sampling"]
            try:
                rid = self.e.batch_submit(job["ids"], job["max_new"], temperature=s.temperature, top_k=s.top_k,
                                          top_p=s.top_p, min_p=s.min_p, presence_penalty=s.presence_penalty,
                                          seed=s.seed, stop=b.stop_ids, schema=job.get("schema"),
                                          schema_after=b.think_end if job["opened"] else None)
            except Exception as exc:  # noqa: BLE001
                if _no_vram(exc) and self.live:
                    # no VRAM for another KV cache now: wait for a running request to end
                    self.waiting.appendleft((job, splitter, cancel, fut, queued_at))
                    return
                fut.set_exception(exc)
                continue
            st = self.live[rid] = _Live(job, splitter, cancel, fut, queued_at)
            st.cached = self.e.batch_cached(rid) or 0

    def _token(self, rid: int, st: _Live, tok: int) -> bool:
        """One generated token of request `rid`: thinking budget (as continue_generate), then the splitter."""
        b = self.b
        if st.first is None:
            st.first = time.perf_counter()
        st.n += 1
        forced = st.forced_left > 0
        if forced:
            st.forced_left -= 1
        elif st.job["thinking"]:
            if st.in_think:
                if tok == b.think_end:
                    st.in_think, st.think_done = False, True
                else:
                    st.think_tokens += 1
            elif not st.think_done and tok == b.think_start:
                st.in_think = True
                st.think_tokens += 1
            budget = st.job["budget"]
            if (st.in_think and budget is not None and st.think_tokens >= budget and tok not in b.stop_ids
                    and st.n < st.job["max_new"] and b.force):
                if self.e.batch_force(rid, b.force):
                    st.forced_left = len(b.force)
                    st.in_think, st.think_done, st.think_forced = False, True, True
        return st.splitter.push(tok, forced)

    def _finish(self, rid: int, reason: str) -> None:
        st = self.live.pop(rid)
        st.splitter.finish()
        end = time.perf_counter()
        job = st.job
        n_prompt = len(job["ids"])
        n_read = n_prompt - st.cached
        first = st.first or end
        prompt_s = first - st.started
        dec_s = end - first
        dec_n = max(0, st.n - 1)
        finish = "length" if reason == "length" and not st.splitter.stopped else "stop"
        timings = {
            "prompt_n": n_read, "cache_n": st.cached,
            "prompt_ms": round(prompt_s * 1000, 1),
            "prompt_per_second": round(n_read / prompt_s, 1) if prompt_s > 0 else None,
            "predicted_n": st.n,
            "predicted_ms": round(dec_s * 1000, 1),
            "predicted_per_second": round(dec_n / dec_s, 1) if dec_s > 0 else 0.0,
            "think_tokens": st.think_tokens, "think_forced": st.think_forced,
            "queue_ms": round((st.started - st.queued_at) * 1000, 1), "batched_with": len(self.live),
        }
        log.info("request %d: prompt %d (%d from cache), queued %.0f ms, first token %.0f ms, %d generated at %.1f tok/s, think %d%s, "
                 "%s (%s), %d still running", rid, n_prompt, st.cached, timings["queue_ms"], timings["prompt_ms"], st.n,
                 timings["predicted_per_second"], st.think_tokens, " (budget hit)" if st.think_forced else "", finish,
                 reason, len(self.live))
        usage = {"prompt_tokens": n_prompt, "completion_tokens": st.n, "total_tokens": n_prompt + st.n,
                 "prompt_tokens_details": {"cached_tokens": st.cached}}
        st.fut.set_result({"finish_reason": finish, "usage": usage, "timings": timings,
                           "cut_off_thinking": job["thinking"] and job["opened"] and not st.splitter.think_closed})


# ---- HTTP ----

def oai_error(message: str, code: int, type_: str = "invalid_request_error") -> Dict[str, Any]:
    return {"error": {"code": code, "message": message, "type": type_}}


def build_app(backend: AtseBackend):
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse

    app = FastAPI(title="ATSE Local model server", docs_url=None, redoc_url=None)
    alias = backend.args.alias

    @app.middleware("http")
    async def loading_gate(request: Request, call_next):
        if backend.status == "loading":
            return JSONResponse(oai_error("Loading model", 503, "unavailable_error"), status_code=503)
        if backend.status == "failed":
            return JSONResponse(oai_error(f"{alias} failed to load: {backend.error}", 500, "server_error"),
                                status_code=500)
        return await call_next(request)

    @app.get("/health")
    @app.get("/v1/health")
    async def health():
        return {"status": "ok", "engine": "atse", "model": alias, "queue": backend.queued(),
                "slots": backend.args.parallel, "active": backend.batch.active() if backend.batch else None,
                "vram_fits": backend.fit, "vision": backend.pictures}

    @app.get("/v1/models")
    @app.get("/models")
    async def models():
        return {"object": "list", "data": [{
            "id": alias, "object": "model", "created": int(backend.loaded_at), "owned_by": "atse",
            "meta": {"engine": "atse", "file": os.path.basename(backend.args.model), "n_ctx": backend.ctx,
                     "vision": backend.pictures, **backend.engine_info},
        }]}

    @app.get("/props")
    async def props():
        return {"model_alias": alias, "model_path": backend.args.model, "total_slots": backend.args.parallel,
                "vram": {"cache_per_user_mib": round(backend.seq_bytes / 2**20, 1) if backend.seq_bytes else None,
                         "users_fit": backend.fit,
                         "cache_grows": bool(backend.seq_bytes_1k),
                         "cache_per_user_1k_tokens_mib":
                             round(backend.seq_bytes_1k / 2**20, 1) if backend.seq_bytes_1k else None,
                         "users_fit_1k_tokens": backend.fit_1k},
                "mtp": {"on": backend.mtp or backend.mtp_single, "max_users": 1 if (backend.mtp or backend.mtp_single) else 0,
                        "drafts_per_round": (min(backend.args.mtp, 3) if backend.mtp_single else 1 if backend.mtp else 0),
                        **(dict(zip(("drafted", "accepted"), backend.engine.batch_spec()[2:]))
                           if backend.mtp and backend.batch is not None else {})},
                "modalities": {"vision": backend.pictures, "audio": False},
                "default_generation_settings": {"n_ctx": backend.ctx}, "engine": "atse"}

    @app.get("/notice", response_class=PlainTextResponse)
    async def notice():
        return backend.notice or "No NOTICE or LICENSE is embedded in this model file."

    @app.post("/tokenize")
    async def tokenize(request: Request):
        body = await request.json()
        text = body.get("content") or ""
        ids = backend.tokenizer.encode(text, add_special_tokens=bool(body.get("add_special"))).ids
        return {"tokens": ids}

    @app.post("/detokenize")
    async def detokenize(request: Request):
        body = await request.json()
        return {"content": backend.tokenizer.decode(list(body.get("tokens") or []), skip_special_tokens=False)}

    @app.get("/v1/models/{model_id:path}")
    async def one_model(model_id: str):
        entry = (await models())["data"][0]
        if model_id != entry["id"]:
            return JSONResponse(oai_error(f"the model '{model_id}' does not exist here (loaded: {entry['id']})", 404), status_code=404)
        return entry

    @app.post("/v1/embeddings")
    async def embeddings():
        return JSONResponse(oai_error("this server writes text; it does not make embeddings", 400), status_code=400)

    @app.exception_handler(404)
    async def no_such_address(request: Request, exc: Exception):
        return JSONResponse(oai_error(f"no such address: {request.method} {request.url.path}", 404), status_code=404)

    @app.post("/v1/chat/completions")
    @app.post("/chat/completions")
    async def chat_completions(request: Request):
        return await _answer(request, chat=True)

    @app.post("/v1/responses")
    async def responses_(request: Request):
        try:
            req = await request.json()
            if not isinstance(req, dict):
                raise RequestError("the body must be a JSON object")
            chat_req = responses.chat_request(req)
        except RequestError as exc:
            return JSONResponse(oai_error(str(exc), 400), status_code=400)
        except (TypeError, ValueError, AttributeError) as exc:
            return JSONResponse(oai_error(f"the body has a value of the wrong kind: {exc}", 400), status_code=400)
        jobs = await _jobs(chat_req)
        if not isinstance(jobs, list):
            return jobs
        resp = responses.shell(req, alias)
        if req.get("stream"):
            return StreamingResponse(responses.events(resp, _stream(jobs, resp["id"], resp["created_at"], True, True)),
                                     media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
        done = await _complete(jobs, resp["id"], resp["created_at"], True)
        return responses.from_chat(resp, done) if isinstance(done, dict) else done

    @app.post("/v1/completions")
    async def completions(request: Request):
        return await _answer(request, chat=False)

    async def _answer(request: Request, chat: bool):
        try:
            req = await request.json()
        except ValueError:
            return JSONResponse(oai_error("the body is not JSON", 400), status_code=400)
        need = "messages" if chat else "prompt"
        if not isinstance(req, dict) or need not in req or ("messages" in req) != chat:
            return JSONResponse(oai_error(f"'{need}' is missing or belongs to the other address "
                                          "(/v1/chat/completions: 'messages', /v1/completions: 'prompt')", 400), status_code=400)
        jobs = await _jobs(req)
        if not isinstance(jobs, list):
            return jobs
        cid = f"{'chatcmpl' if chat else 'cmpl'}-{uuid.uuid4().hex[:24]}"
        created = int(time.time())
        if req.get("stream"):
            include_usage = bool((req.get("stream_options") or {}).get("include_usage"))
            return StreamingResponse(_stream(jobs, cid, created, include_usage, chat), media_type="text/event-stream",
                                     headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
        return await _complete(jobs, cid, created, chat)

    async def _jobs(req: Dict[str, Any]) -> Any:
        """The request's answers to generate, or the refusal to send back."""
        try:
            n = answer_count(req)
            job = await asyncio.to_thread(backend.prepare, req)
        except RequestError as exc:
            return JSONResponse(oai_error(str(exc), 400), status_code=400)
        if backend.full():
            return JSONResponse(oai_error(f"{alias} is busy ({backend.queued()} requests waiting); try again shortly",
                                          503, "unavailable_error"), status_code=503)
        # n answers: the same prompt with one seed each
        return [job] + [{**job, "sampling": dataclasses.replace(job["sampling"], seed=job["sampling"].seed + 7919 * i)}
                        for i in range(1, n)]

    def _splitter(job: Dict[str, Any], emit=None) -> OutputSplitter:
        raw = job["raw"]
        return OutputSplitter(decode=backend.decode, stop_ids=backend.stop_ids, think_start=None if raw else backend.think_start,
                              think_end=None if raw else backend.think_end, in_think=job["opened"], stops=job["stops"],
                              emit=emit, keep_space=raw)

    async def _submit(job: Dict[str, Any], splitter: OutputSplitter, cancel: threading.Event):
        backend.waiting += 1
        if backend.batch is not None:
            fut = asyncio.wrap_future(backend.batch.submit(job, splitter, cancel))
        else:
            fut = asyncio.get_running_loop().run_in_executor(backend.pool, backend.run, job, splitter, cancel)
        fut.add_done_callback(lambda _f: setattr(backend, "waiting", backend.waiting - 1))
        return fut

    def _usage(results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """The prompt counts once, the answers all count."""
        first = results[0]["usage"]
        made = sum(r["usage"]["completion_tokens"] for r in results)
        return {**first, "completion_tokens": made, "total_tokens": first["prompt_tokens"] + made}

    def _finish_reason(res: Dict[str, Any], calls: Any) -> str:
        return "tool_calls" if calls and res["finish_reason"] == "stop" else res["finish_reason"]

    async def _complete(jobs: List[Dict[str, Any]], cid: str, created: int, chat: bool):
        cancel = threading.Event()
        splitters = [_splitter(j) for j in jobs]
        futs = [await _submit(j, s, cancel) for j, s in zip(jobs, splitters)]
        try:
            results = await asyncio.gather(*futs)
        except asyncio.CancelledError:
            cancel.set()
            raise
        except Exception as exc:  # noqa: BLE001
            cancel.set()                 # the other answers of this request
            await asyncio.gather(*futs, return_exceptions=True)
            log.exception("generation failed")
            return JSONResponse(oai_error(f"generation failed: {exc}", 500, "server_error"), status_code=500)
        choices = []
        for i, (job, splitter, res) in enumerate(zip(jobs, splitters, results)):
            if not chat:
                choices.append({"index": i, "text": splitter.content, "logprobs": None, "finish_reason": res["finish_reason"]})
                continue
            text, calls = splitter.content, []
            if job["choice"] != "auto":
                call = forced_call(text)
                text, calls = ("", [call]) if call else (text, [])
            elif job["tools"]:
                ts = ToolSplitter(job["tools"], only_one=job["one_call"])
                ts.push(text)
                ts.finish(res["finish_reason"] == "length")
                text, calls = ts.text, ts.calls
            message: Dict[str, Any] = {"role": "assistant", "content": text if text or not calls else None}
            if splitter.reasoning:
                message["reasoning_content"] = splitter.reasoning
            if calls:
                message["tool_calls"] = calls
            choices.append({"index": i, "message": message, "finish_reason": _finish_reason(res, calls)})
        return {"id": cid, "object": "chat.completion" if chat else "text_completion", "created": created, "model": alias,
                "choices": choices, "usage": _usage(results), "timings": results[0]["timings"]}

    async def _stream(jobs: List[Dict[str, Any]], cid: str, created: int, include_usage: bool, chat: bool) -> AsyncIterator[str]:
        loop = asyncio.get_running_loop()
        q: "asyncio.Queue[tuple]" = asyncio.Queue()
        cancel = threading.Event()

        def chunk(i: int, delta: Dict[str, Any], finish: Optional[str] = None, **extra: Any) -> str:
            choice = ({"index": i, "delta": delta, "finish_reason": finish} if chat else
                      {"index": i, "text": delta.get("content", ""), "logprobs": None, "finish_reason": finish})
            body = {"id": cid, "object": "chat.completion.chunk" if chat else "text_completion", "created": created,
                    "model": alias, "choices": [choice], **extra}
            return f"data: {json.dumps(body, ensure_ascii=False)}\n\n"

        def emitter(i: int):                          # engine thread -> event loop
            return lambda kind, text: loop.call_soon_threadsafe(q.put_nowait, (i, kind, text))

        ready: List[str] = []                         # what the tool splitters hand out, in order

        def tool_splitter(i: int, job: Dict[str, Any]) -> Optional[ToolSplitter]:
            if not job["tools"] or job["choice"] != "auto":
                return None
            return ToolSplitter(job["tools"], lambda t: ready.append(chunk(i, {"content": t})),
                                lambda k, c: ready.append(chunk(i, {"tool_calls": [{"index": k, **c}]})), job["one_call"])

        splitters = [_splitter(j, emitter(i)) for i, j in enumerate(jobs)]
        tools = [tool_splitter(i, j) for i, j in enumerate(jobs)]
        results: List[Any] = [None] * len(jobs)
        futs: List[Any] = []
        try:
            for i, j in enumerate(jobs):
                futs.append(await _submit(j, splitters[i], cancel))
                futs[i].add_done_callback(lambda _f, i=i: q.put_nowait((i, "done", "")))
            if chat:
                for i in range(len(jobs)):
                    yield chunk(i, {"role": "assistant", "content": None})
            left = len(jobs)
            while left:
                i, kind, text = await q.get()
                job, ts = jobs[i], tools[i]
                if kind == "reasoning":
                    yield chunk(i, {"reasoning_content": text})
                    continue
                if kind == "content":
                    if ts is not None:
                        ts.push(text)
                        for part in ready:
                            yield part
                        ready.clear()
                    elif job["choice"] == "auto":     # a forced call is one piece of JSON: it goes out whole at the end
                        yield chunk(i, {"content": text})
                    continue
                left -= 1
                try:
                    res = results[i] = futs[i].result()
                except (Cancelled, asyncio.CancelledError):
                    return
                except Exception as exc:  # noqa: BLE001 - llama-server reports failures as an in-stream error event
                    log.exception("generation failed")
                    yield f"data: {json.dumps(oai_error(f'generation failed: {exc}', 500, 'server_error'))}\n\n"
                    return
                calls: Any = None
                if ts is not None:
                    ts.finish(res["finish_reason"] == "length")
                    for part in ready:
                        yield part
                    ready.clear()
                    calls = ts.calls
                elif job["choice"] != "auto":
                    call = forced_call(splitters[i].content)
                    calls = [call] if call else None
                    yield chunk(i, {"tool_calls": [{"index": 0, **call}]} if call else {"content": splitters[i].content})
                yield chunk(i, {}, _finish_reason(res, calls), timings=res["timings"])
            if include_usage:
                last = {"id": cid, "object": "chat.completion.chunk" if chat else "text_completion", "created": created,
                        "model": alias, "choices": [], "usage": _usage(results), "timings": results[0]["timings"]}
                yield f"data: {json.dumps(last)}\n\n"
            yield "data: [DONE]\n\n"
        finally:
            cancel.set()    # client gone: the engine stops at its next token and frees the GPU for the queue

    return app


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True, help="path of the .atse file")
    ap.add_argument("--alias", default=None, help="model id reported by /v1/models (default: the file name)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--ctx", type=int, default=4096, help="context (KV-cache) size in tokens")
    ap.add_argument("--prefill-chunk", type=int, default=0,
                    help="prompt tokens per engine step (default: 2048 at --ctx >= 8192, 4096 for MoE models split between GPU and RAM, less if it does not fit)")
    ap.add_argument("--host-embed", action="store_true",
                    help="keep the token-embedding table in host RAM (saves ~1 GB of GPU memory on big-vocab models; "
                         "lookups are a host copy per step, measured within 1%% of decode speed)")
    ap.add_argument("--device", type=int, default=0, help="CUDA device index (--engine portable: `atse-anygpu devices`)")
    ap.add_argument("--engine", choices=["cuda", "portable"], default="cuda",
                    help="portable: the any-GPU engine (AMD, Intel, Apple, older NVIDIA cards)")
    ap.add_argument("--peer-device", type=int, default=None,
                    help="multi-GPU overflow: a second CUDA device that holds the MoE experts which would otherwise run "
                         "on the CPU (MoE files split between GPU and RAM; atse-local picks it with --gpu-mode auto)")
    ap.add_argument("--reasoning-budget", type=int, default=1024,
                    help="thinking tokens when a request names no budget (-1 = unlimited); as llama-server's flag")
    ap.add_argument("--speculative", type=int, default=0,
                    help="n-gram speculative decoding, drafts per step (0 = off)")
    ap.add_argument("--mtp", type=int, default=0,
                    help="speculative decoding with the model's own MTP head (models that have one), output unchanged: "
                         "drafts per round while one request generates (1-3; 2 measured best; 0 = off); with "
                         "--parallel 2+ the scheduler drafts 1 token while a single user generates")
    ap.add_argument("--draft-vocab", default=None,
                    help="with --mtp: token ids most frequent first (scripts/draft_vocab.py); drafts score only the top "
                         "--draft-vocab-size of them (cheaper drafts, same output)")
    ap.add_argument("--draft-vocab-size", type=int, default=32768)
    ap.add_argument("--snapshots", type=int, default=None,
                    help="states of the model kept so that a chat's next turn, an edit or a request with the same system message reads "
                         "only what is new (hybrid models, one request at a time; default 4 in system RAM, 0 = off; "
                         "sets ATSE_HYB_SNAPSHOTS before the engine loads)")
    ap.add_argument("--snapshots-in-ram", action="store_true",
                    help="keep those snapshots in system RAM: no GPU memory, for models that fill the card")
    ap.add_argument("--parallel", type=int, default=1,
                    help=f"requests generating at once (continuous batching, 1-{MAX_PARALLEL}); each needs its own KV cache in "
                         "VRAM (hybrid models: it grows with the conversation up to --ctx tokens; others: --ctx tokens)")
    ap.add_argument("--prefix-cache", type=int, default=8,
                    help="with --parallel: prompt states kept for later requests that start the same way (a shared "
                         "system prompt, a chat's next turn), each the size of one user's cache; dropped first when "
                         "VRAM runs short; 0 = off")
    ap.add_argument("--max-queue", type=int, default=16, help="requests allowed to wait for the engine")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--atse-python", default=os.environ.get("ATSE_PYTHON"),
                    help="folder that contains the atse package")
    args = ap.parse_args(argv)
    if not 1 <= args.parallel <= MAX_PARALLEL:
        ap.error(f"--parallel must be 1-{MAX_PARALLEL}")
    if args.snapshots is None:      # 12-31: Qwen4 at 8 GB, questions with one system message: first word 0.44 -> 0.21 s, same speed
        args.snapshots = 4 if args.parallel == 1 and args.engine != "portable" else 0
        args.snapshots_in_ram = args.snapshots_in_ram or args.snapshots > 0
    if args.parallel > 1 and (args.speculative or args.snapshots):
        ap.error("--parallel > 1 does not support --speculative or --snapshots (use --mtp)")
    if args.mtp and args.speculative:
        ap.error("--mtp and --speculative: choose one")
    if args.reasoning_budget is not None and args.reasoning_budget < 0:
        args.reasoning_budget = None
    if args.engine == "portable":
        if args.parallel > 1:
            ap.error("--engine portable runs one request at a time (no --parallel)")
        args.mtp = args.speculative = 0
        args.snapshots = args.snapshots or 4     # small there, and without them a chat's every turn is read from the start
    args.alias = args.alias or os.path.splitext(os.path.basename(args.model))[0]
    args.model = os.path.abspath(args.model)
    if args.snapshots > 0:
        os.environ["ATSE_HYB_SNAPSHOTS"] = str(args.snapshots)
        os.environ["ATSE_HYB_SNAPSHOTS_HOST"] = "1" if args.snapshots_in_ram else "0"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    import uvicorn

    backend = AtseBackend(args)
    threading.Thread(target=backend.load, name="atse-load", daemon=True).start()
    uvicorn.run(build_app(backend), host=args.host, port=args.port, log_level="warning", access_log=False,
                http="h11")      # 12-31: with httptools the body of a request that offers HTTP/2 is lost (every Java HttpClient does by default)
    return 0


if __name__ == "__main__":
    sys.exit(main())
