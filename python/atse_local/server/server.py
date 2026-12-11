"""ATSE Local model server (`atse-local serve`): one .atse model on the native ATSE CUDA engine, behind an
OpenAI-compatible /v1 API (the subset llama-server offers), so editors, agents and chat apps can use it.

Routes: POST /v1/chat/completions (SSE streaming and not), GET /v1/models, GET /health, GET /props, POST /tokenize,
POST /detokenize, GET /notice (the model's embedded NOTICE and LICENSE). While the model loads every route answers
503 "Loading model" (as llama-server does); if loading fails, every route answers 500 with the engine's error.

How it differs from llama-server, by design of the engine and these models:
  * Text only. The vision encoder in the file is not loaded: a request with an image is refused (HTTP 400).
  * One request at a time (no batching). Requests queue in arrival order; past --max-queue waiting, HTTP 503.
  * The KV cache is reused only when a prompt extends the previous sequence exactly. Qwen3.5's linear-attention
    state cannot be rewound, so anything else is a fresh prefill of the whole conversation.
  * `stop` strings are applied to the answer text; `response_format` is accepted but not enforced (no grammar
    sampler); `repeat_penalty`, `frequency_penalty` and DRY are ignored (presence_penalty is supported).
  * The engine refuses to load a model that does not fit the GPU instead of spilling into system RAM; that error is
    reported, never retried with offload.

Run it with `atse-local serve <model>` or `python -m atse_local.server.server --model <file.atse>`.
It listens on 127.0.0.1 by default: there is no authentication.
"""

import argparse
import asyncio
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
    OutputSplitter, RequestError, reuse_prefix, sampling_for, snapshot_cuts, stop_strings, text_messages, thinking_for,
)

log = logging.getLogger("atse-server")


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
        self.turn_open: Optional[int] = None   # <|im_start|> id when --snapshots is on (snapshot_cuts)
        self.seed = int(args.seed)
        self.loaded_at = 0.0
        self.notice = ""

    # ---- loading ----
    def load(self) -> None:
        try:
            self._load()
            self.status = "ok"
            log.info("ready: %s (%s), context %d, load %.1f s", self.args.alias, self.args.model, self.ctx,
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
        from atse.runtime import Engine, cuda_devices
        from tokenizers import Tokenizer

        path = self.args.model
        if not os.path.isfile(path):
            raise FileNotFoundError(f"model file not found: {path}")
        m = atse.load(path)
        files = m.files()
        if "tokenizer.json" not in files:
            raise ValueError("the model file has no embedded tokenizer.json")
        self.tokenizer = Tokenizer.from_str(m.read_file("tokenizer.json").decode("utf-8"))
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
        free = None
        try:
            free = next(d["free_mem_bytes"] for d in cuda_devices() if d["index"] == self.args.device)
        except Exception:  # noqa: BLE001 - the engine reports device problems itself
            pass
        log.info("loading %s on GPU %d (%s GiB free), context %d", path, self.args.device,
                 f"{free / 2**30:.1f}" if free is not None else "?", self.ctx)
        # 2048-token prompt chunks are faster at long contexts, but their work buffers need more memory than the
        # engine's load check allows for: a model that fills the card (a 27B b4 model at 12K) runs out there,
        # so fall back to 512.
        chunks = [2048, 512] if self.ctx >= 8192 else [512]
        for n, chunk in enumerate(chunks):
            try:
                self.engine = Engine(path, device=self.args.device, max_tokens=self.ctx, prefill_chunk=chunk,
                                     attention_block=block)
                break
            except Exception as exc:
                if n + 1 < len(chunks) and "out of device memory" in str(exc):
                    log.warning("prefill chunk %d does not fit (%s); retrying with %d", chunk, exc, chunks[n + 1])
                    continue
                where = f" (GPU {self.args.device} had {free / 2**30:.1f} GiB free)" if free is not None else ""
                raise RuntimeError(f"the ATSE engine refused to load {os.path.basename(path)}{where}: {exc}") from exc
        info = self.engine.info()
        self.engine_info = {k: info.get(k) for k in ("arch", "layers", "weight_bytes", "kv_bytes", "device",
                                                     "max_tokens", "kvc8", "max_position_embeddings")}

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
        self.turn_open = single("<|im_start|>") if self.args.snapshots > 0 else None
        # A short sampled reply through the engine, as a request would run: the first call captures CUDA graphs and
        # sets up the sampler (~2.5 s), better here than in the first user's request.
        t0 = time.perf_counter()
        warm = self.encode("<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>\n")
        kw = dict(think_end=self.think_end, think_start=self.think_start, think_force=self.force, think_budget=4,
                  think_open=True) if self.think_supported else {}
        self.engine._e.continue_generate(0, warm, 8, 0.6, 20, 0.95, 0.0, 0.0, 0, self.stop_ids, **kw)
        log.info("warm-up %.1f s", time.perf_counter() - t0)
        self.kv = []

    # ---- text ----
    def encode(self, text: str) -> List[int]:
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def decode(self, ids: List[int]) -> str:
        return self.tokenizer.decode(list(ids), skip_special_tokens=True)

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
        messages = text_messages(req.get("messages"))
        thinking, budget = thinking_for(req, self.profile, self.args.reasoning_budget)
        if not self.think_supported:
            thinking, budget = False, None
        prompt = self.render(messages, req.get("tools"), thinking)
        ids = self.encode(prompt)
        # The template opens <think> in the prompt when thinking is on (Qwen3.5); the output then starts inside it.
        opened = thinking and prompt.rstrip().endswith(self.think_start_text)
        reserve = len(self.force) if thinking else 0
        room = self.ctx - len(ids) - reserve
        if room < 1:
            # llama-server's wording: the backend recognizes it and tells the user to shorten the message.
            raise RequestError(f"request ({len(ids)} tokens) exceeds the available context size ({self.ctx} "
                               f"tokens), try increasing it")
        want = req.get("max_completion_tokens") or req.get("max_tokens")
        max_new = room if want in (None, -1) else max(1, min(int(want), room))
        self.seed += 1
        return {"ids": ids, "thinking": thinking, "opened": opened, "budget": budget, "max_new": max_new,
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
        if self.args.speculative:
            kw.update(speculative=self.args.speculative, history=list(ids), ngram_min=2)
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
        return {"status": "ok", "engine": "atse", "model": alias, "queue": backend.waiting}

    @app.get("/v1/models")
    @app.get("/models")
    async def models():
        return {"object": "list", "data": [{
            "id": alias, "object": "model", "created": int(backend.loaded_at), "owned_by": "atse",
            "meta": {"engine": "atse", "file": os.path.basename(backend.args.model), "n_ctx": backend.ctx,
                     "vision": False, **backend.engine_info},
        }]}

    @app.get("/props")
    async def props():
        return {"model_alias": alias, "model_path": backend.args.model, "total_slots": 1,
                "modalities": {"vision": False, "audio": False},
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

    @app.post("/v1/chat/completions")
    @app.post("/chat/completions")
    async def chat_completions(request: Request):
        try:
            req = await request.json()
        except ValueError:
            return JSONResponse(oai_error("the body is not JSON", 400), status_code=400)
        try:
            job = await asyncio.to_thread(backend.prepare, req)
        except RequestError as exc:
            return JSONResponse(oai_error(str(exc), 400), status_code=400)
        if backend.waiting >= backend.args.max_queue:
            return JSONResponse(oai_error(f"{alias} is busy ({backend.waiting} requests waiting); try again shortly",
                                          503, "unavailable_error"), status_code=503)
        cid = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())
        if req.get("stream"):
            include_usage = bool((req.get("stream_options") or {}).get("include_usage"))
            return StreamingResponse(_stream(job, cid, created, include_usage), media_type="text/event-stream",
                                     headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
        return await _complete(job, cid, created)

    def _splitter(job: Dict[str, Any], emit=None) -> OutputSplitter:
        return OutputSplitter(decode=backend.decode, stop_ids=backend.stop_ids, think_start=backend.think_start,
                              think_end=backend.think_end, in_think=job["opened"], stops=job["stops"], emit=emit)

    async def _submit(job: Dict[str, Any], splitter: OutputSplitter, cancel: threading.Event):
        backend.waiting += 1
        loop = asyncio.get_running_loop()
        fut = loop.run_in_executor(backend.pool, backend.run, job, splitter, cancel)
        fut.add_done_callback(lambda _f: setattr(backend, "waiting", backend.waiting - 1))
        return fut

    async def _complete(job: Dict[str, Any], cid: str, created: int):
        splitter = _splitter(job)
        cancel = threading.Event()
        try:
            res = await (await _submit(job, splitter, cancel))
        except asyncio.CancelledError:
            cancel.set()
            raise
        except Exception as exc:  # noqa: BLE001
            log.exception("generation failed")
            return JSONResponse(oai_error(f"generation failed: {exc}", 500, "server_error"), status_code=500)
        message: Dict[str, Any] = {"role": "assistant", "content": splitter.content}
        if splitter.reasoning:
            message["reasoning_content"] = splitter.reasoning
        return {"id": cid, "object": "chat.completion", "created": created, "model": alias,
                "choices": [{"index": 0, "message": message, "finish_reason": res["finish_reason"]}],
                "usage": res["usage"], "timings": res["timings"]}

    async def _stream(job: Dict[str, Any], cid: str, created: int, include_usage: bool) -> AsyncIterator[str]:
        loop = asyncio.get_running_loop()
        q: "asyncio.Queue[tuple]" = asyncio.Queue()
        cancel = threading.Event()

        def emit(kind: str, text: str) -> None:       # engine thread -> event loop
            loop.call_soon_threadsafe(q.put_nowait, (kind, text))

        def chunk(delta: Dict[str, Any], finish: Optional[str] = None, **extra: Any) -> str:
            body = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": alias,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": finish}], **extra}
            return f"data: {json.dumps(body, ensure_ascii=False)}\n\n"

        splitter = _splitter(job, emit)
        fut = await _submit(job, splitter, cancel)
        fut.add_done_callback(lambda _f: q.put_nowait(("done", "")))
        try:
            yield chunk({"role": "assistant", "content": None})
            while True:
                kind, text = await q.get()
                if kind == "done":
                    break
                yield chunk({"reasoning_content": text} if kind == "reasoning" else {"content": text})
            try:
                res = fut.result()
            except Cancelled:
                return
            except Exception as exc:  # noqa: BLE001 - llama-server reports failures as an in-stream error event
                log.exception("generation failed")
                yield f"data: {json.dumps(oai_error(f'generation failed: {exc}', 500, 'server_error'))}\n\n"
                return
            yield chunk({}, res["finish_reason"], timings=res["timings"])
            if include_usage:
                last = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": alias,
                        "choices": [], "usage": res["usage"], "timings": res["timings"]}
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
    ap.add_argument("--device", type=int, default=0, help="CUDA device index")
    ap.add_argument("--reasoning-budget", type=int, default=1024,
                    help="thinking tokens when a request names no budget (-1 = unlimited); as llama-server's flag")
    ap.add_argument("--speculative", type=int, default=0,
                    help="n-gram speculative decoding, drafts per step (0 = off)")
    ap.add_argument("--snapshots", type=int, default=0,
                    help="Qwen3.5 recurrent-state snapshots kept for chat reuse (edits / regeneration); 0 = off "
                         "(sets ATSE_HYB_SNAPSHOTS before the engine loads)")
    ap.add_argument("--max-queue", type=int, default=16, help="requests allowed to wait for the engine")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--atse-python", default=os.environ.get("ATSE_PYTHON"),
                    help="folder that contains the atse package")
    args = ap.parse_args(argv)
    if args.reasoning_budget is not None and args.reasoning_budget < 0:
        args.reasoning_budget = None
    args.alias = args.alias or os.path.splitext(os.path.basename(args.model))[0]
    args.model = os.path.abspath(args.model)
    if args.snapshots > 0:
        os.environ["ATSE_HYB_SNAPSHOTS"] = str(args.snapshots)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    import uvicorn

    backend = AtseBackend(args)
    threading.Thread(target=backend.load, name="atse-load", daemon=True).start()
    uvicorn.run(build_app(backend), host=args.host, port=args.port, log_level="warning", access_log=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
