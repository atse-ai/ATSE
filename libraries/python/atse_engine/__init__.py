"""Run .atse language models on an NVIDIA card.

    from atse_engine import Model

    with Model("model.atse", parallel=2) as model:
        for piece in model.send(messages=[{"role": "user", "content": "Hello"}]):
            if piece.kind == "text":
                print(piece.text, end="", flush=True)

`async for` works the same way, and `model.complete(...)` waits for the whole answer. Any number of threads may use one model;
other Python threads go on while one waits. Free up to 8 requests at once, all models of a program together.
"""
from __future__ import annotations

import asyncio
import ctypes as C
import importlib.util
import json
import os
import sys
import threading
import weakref
from pathlib import Path
from typing import Any, AsyncIterator, Iterable, Iterator, NamedTuple

__all__ = ["Answer", "AtseError", "Busy", "EngineError", "InvalidRequest", "LicenseError", "Model", "Piece", "Stream", "devices",
           "prepare", "version"]
ABI = 1
END, TEXT, THINKING = 0, 1, 2


class AtseError(Exception):
    """Every error of this package."""


class InvalidRequest(AtseError, ValueError):
    """The request or an option is wrong: trying again does not help."""


class LicenseError(AtseError):
    """More requests at once than the free version allows (8)."""


class Busy(AtseError):
    """Too many requests are waiting: try again later."""


class EngineError(AtseError, RuntimeError):
    """The model, the card or the engine failed, or the engine's library was not found."""


ERRORS = {-1: InvalidRequest, -2: LicenseError, -3: Busy}
# the functions of atse_engine.h: result, arguments. Texts to be freed are void pointers: c_char_p would lose the address.
FUNCTIONS: dict[str, tuple[Any, list[Any]]] = {
    "atse_engine_version": (C.c_char_p, []),
    "atse_last_error": (C.c_char_p, []),
    "atse_free": (None, [C.c_void_p]),
    "atse_devices": (C.c_void_p, []),
    "atse_prepare": (C.c_int, []),
    "atse_load": (C.c_int, [C.c_char_p, C.c_char_p, C.POINTER(C.c_void_p)]),
    "atse_model_free": (None, [C.c_void_p]),
    "atse_info": (C.c_void_p, [C.c_void_p]),
    "atse_tokenize": (C.c_int64, [C.c_void_p, C.c_char_p, C.POINTER(C.c_uint32), C.c_size_t]),
    "atse_detokenize": (C.c_void_p, [C.c_void_p, C.POINTER(C.c_uint32), C.c_size_t]),
    "atse_send": (C.c_int, [C.c_void_p, C.c_char_p, C.POINTER(C.c_void_p)]),
    "atse_next": (C.c_int, [C.c_void_p, C.c_int32, C.POINTER(C.c_char_p)]),
    "atse_result": (C.c_void_p, [C.c_void_p]),
    "atse_cancel": (None, [C.c_void_p]),
    "atse_stream_free": (None, [C.c_void_p]),
}
_lib: C.CDLL | None = None
_lock = threading.Lock()


def _find_cublas() -> None:
    """NVIDIA's cuBLAS comes with NVIDIA's own package (nvidia-cublas): tell the engine where that is."""
    if os.environ.get("ATSE_CUBLAS_DIR"):
        return
    spec = importlib.util.find_spec("nvidia")
    name = "cublas64_13.dll" if sys.platform == "win32" else "libcublas.so.13"
    for root in (spec.submodule_search_locations or []) if spec else []:
        hit = next(Path(root).rglob(name), None)
        if hit is not None:
            os.environ["ATSE_CUBLAS_DIR"] = str(hit.parent)
            return


def _open() -> C.CDLL:
    name = "atse_engine.dll" if sys.platform == "win32" else "libatse_engine.so"
    own = Path(__file__).parent / "lib" / name
    path = os.environ.get("ATSE_ENGINE_LIB") or (str(own) if own.is_file() else name)
    _find_cublas()
    try:
        lib = C.CDLL(path)
        lib.atse_engine_abi.restype = C.c_uint32
        abi = lib.atse_engine_abi()
        if abi != ABI:
            raise EngineError(f"{path} has interface {abi}, this package needs {ABI}")
        for f, (result, args) in FUNCTIONS.items():
            getattr(lib, f).restype, getattr(lib, f).argtypes = result, args
    except (OSError, AttributeError) as e:
        raise EngineError(f"cannot load the engine ({path}): {e}. Set ATSE_ENGINE_LIB to its path.") from None
    return lib


def _engine() -> C.CDLL:
    global _lib
    with _lock:
        if _lib is None:
            _lib = _open()
        return _lib


def _check(code: int) -> int:
    if code < 0:
        raise ERRORS.get(code, EngineError)(_engine().atse_last_error().decode("utf-8", "replace"))
    return code


def _take(p: int | None) -> str | None:
    """Copy a text the engine returned and give it back; None = it returned NULL."""
    if not p:
        return None
    try:
        return C.string_at(p).decode("utf-8", "replace")
    finally:
        _engine().atse_free(p)


def _text(p: int | None) -> str:
    s = _take(p)
    if s is None:
        _check(-4)
    return s  # type: ignore[return-value]


def _c(s: str) -> bytes:
    b = s.encode("utf-8", "surrogatepass")
    if b"\0" in b:
        raise InvalidRequest("the text contains a zero byte")
    return b


def _json(v: Any) -> bytes:
    try:
        return json.dumps(v, allow_nan=False).encode()
    except (TypeError, ValueError) as e:
        raise InvalidRequest(str(e)) from None


def version() -> str:
    return _engine().atse_engine_version().decode()


def prepare() -> None:
    """Only without NVIDIA's package (pip install --no-deps): fetch cuBLAS from it, about 380 MB, once per user to ~/.atse/lib."""
    _check(_engine().atse_prepare())


def devices() -> list[dict[str, Any]]:
    """The NVIDIA cards: index, name, memory and free_memory in bytes."""
    return json.loads(_text(_engine().atse_devices()))


class Piece(NamedTuple):
    kind: str
    """"text", or "thinking": what the model thinks before it answers"""
    text: str


class Answer(NamedTuple):
    text: str
    thinking: str
    finish_reason: str
    """"stop", "length" or "cancelled\""""
    usage: dict[str, int]
    timings: dict[str, float]


class Model:
    """A loaded model. Loading takes seconds: do it once and keep the model."""

    def __init__(self, path: str | os.PathLike[str], *, device: int = 0, context: int = 0, parallel: int = 1, queue: int = 64,
                 prefix_cache: int = 8, drafts: int = 0, embedding_in_ram: bool = False) -> None:
        """device: which card, as devices() lists them.
        context: tokens a conversation can have, prompt and answer together (0 = 8192, or the model's own limit when smaller).
        parallel: requests generating at the same time, 1-32; more need more memory on the card.
        queue: requests that may wait; one more raises Busy.
        prefix_cache: beginnings of prompts kept, so the next turn of a chat is read faster.
        drafts: 0-3 tokens guessed ahead while one request runs; same answers (models with a draft head).
        embedding_in_ram: about 1 GB less on the card for models with a large vocabulary."""
        options = {"device": device, "context": context, "parallel": parallel, "queue": queue, "prefix_cache": prefix_cache,
                   "drafts": drafts, "embedding_in_ram": embedding_in_ram}
        lib, p = _engine(), C.c_void_p()
        _check(lib.atse_load(_c(os.fspath(path)), _json(options), C.byref(p)))
        self._p = p
        # streams keep the model alive, so it is freed after the last of them
        self._free = weakref.finalize(self, lib.atse_model_free, p)
        self._free.atexit = False           # when the program ends, the system frees everything; a thread may still be reading
        self._streams: weakref.WeakSet[Stream] = weakref.WeakSet()
        self._lock = threading.Lock()

    def _ptr(self) -> C.c_void_p:
        if not self._free.alive:
            raise InvalidRequest("the model is closed")
        return self._p

    @property
    def info(self) -> dict[str, Any]:
        return json.loads(_text(_engine().atse_info(self._ptr())))

    def tokenize(self, text: str) -> list[int]:
        b = _c(text)
        room = len(b) + 16
        while True:
            ids = (C.c_uint32 * room)()
            n = _check(_engine().atse_tokenize(self._ptr(), b, ids, room))
            if n <= room:
                return ids[:n]
            room = n

    def detokenize(self, ids: Iterable[int]) -> str:
        a = list(ids)
        return _text(_engine().atse_detokenize(self._ptr(), (C.c_uint32 * len(a))(*a), len(a)))

    def send(self, messages: list[dict[str, Any]] | None = None, **request: Any) -> Stream:
        """Start a request and return at once. `messages` as for OpenAI's chat completions, or prompt="text to continue"; and any
        of max_tokens, temperature, top_p, top_k, min_p, presence_penalty, seed, stop, tools, thinking, thinking_budget,
        reasoning_effort. An unknown name raises InvalidRequest."""
        if messages is not None:
            request["messages"] = messages
        p = C.c_void_p()
        with self._lock:
            _check(_engine().atse_send(self._ptr(), _json({k: v for k, v in request.items() if v is not None}), C.byref(p)))
            s = Stream(self, p)
            self._streams.add(s)
        return s

    def complete(self, messages: list[dict[str, Any]] | None = None, **request: Any) -> Answer:
        """Send a request and wait for the whole answer."""
        s = self.send(messages, **request)
        return s._answer(list(s))

    async def acomplete(self, messages: list[dict[str, Any]] | None = None, **request: Any) -> Answer:
        s = self.send(messages, **request)
        return s._answer([p async for p in s])

    def close(self) -> None:
        """End the running requests and free the card's memory. No other thread may be using the model itself."""
        with self._lock:
            for s in list(self._streams):
                s.cancel()
            self._free()

    def __enter__(self) -> Model:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


class Stream:
    """An answer on its way: read it once, with `for` or `async for`. Leaving it unread or dropping it cancels the request."""

    def __init__(self, model: Model, p: C.c_void_p) -> None:
        self._model, self._p = model, p
        self._free = weakref.finalize(self, _engine().atse_stream_free, p)
        self._free.atexit = False
        self._reading = threading.Lock()
        self._over = False
        self.result: dict[str, Any] | None = None
        """after the end: finish_reason, usage, timings"""

    def __iter__(self) -> Iterator[Piece]:
        return self

    def __next__(self) -> Piece:
        with self._reading:
            if self._over:
                raise StopIteration
            lib, text = _engine(), C.c_char_p()
            while True:
                # short waits, so that Ctrl+C works
                kind = lib.atse_next(self._p, 200, C.byref(text))
                if kind in (TEXT, THINKING):
                    return Piece("text" if kind == TEXT else "thinking", (text.value or b"").decode("utf-8", "replace"))
                if kind <= END:
                    self._over = True
                    _check(kind)
                    self.result = json.loads(_take(lib.atse_result(self._p)) or "{}")
                    raise StopIteration

    async def __aiter__(self) -> AsyncIterator[Piece]:
        loop, out = asyncio.get_running_loop(), asyncio.Queue()  # type: ignore[var-annotated]

        def read() -> None:
            def give(x: Any) -> None:
                try:
                    loop.call_soon_threadsafe(out.put_nowait, x)
                except RuntimeError:        # the loop has been closed: nobody reads any more
                    self.cancel()
            try:
                for piece in self:
                    give(piece)
                give(None)
            except BaseException as e:
                give(e)

        # a thread of its own: waiting requests would fill asyncio's shared pool
        threading.Thread(target=read, name="atse-stream", daemon=True).start()
        try:
            while (x := await out.get()) is not None:
                if isinstance(x, BaseException):
                    raise x
                yield x
        finally:
            if not self._over:
                self.cancel()

    def _answer(self, pieces: list[Piece]) -> Answer:
        r = self.result or {}
        return Answer("".join(p.text for p in pieces if p.kind == "text"), "".join(p.text for p in pieces if p.kind == "thinking"),
                      r.get("finish_reason", ""), r.get("usage", {}), r.get("timings", {}))

    def cancel(self) -> None:
        """End the request early, from any thread; what was written until then can still be read."""
        _engine().atse_cancel(self._p)
