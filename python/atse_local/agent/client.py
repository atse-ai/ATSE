"""The model behind /v1/chat/completions, as a stream. Standard library only; any number of threads may use one client."""
from __future__ import annotations

import http.client
import json
import re
import threading
import time
import urllib.parse
from dataclasses import dataclass, field
from typing import Any, Callable

RETRY = {429, 502, 503, 504}                    # 503: every place is taken, or the model is still loading
_TOO_LONG = re.compile(r"exceeds? the available context|exceed_context_size|context size has been exceeded", re.I)


class ModelError(Exception):
    def __init__(self, message: str, status: int = 0):
        super().__init__(message)
        self.status = status
        self.too_long = bool(_TOO_LONG.search(message))


class Stopped(Exception):
    """The user stopped the work."""


@dataclass
class Reply:
    text: str = ""
    calls: list[dict[str, Any]] = field(default_factory=list)
    finish: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0


class Client:
    def __init__(self, url: str = "http://127.0.0.1:8080/v1", model: str = "", key: str = "", wait: float = 600.0):
        u = urllib.parse.urlsplit(url if "://" in url else "http://" + url)
        self.secure, self.address, self.path = u.scheme == "https", u.netloc, u.path.rstrip("/") or "/v1"
        self.model, self.key, self.wait = model, key, wait
        self.context, self.places = 8192, 1

    def _open(self, timeout: float) -> http.client.HTTPConnection:
        return (http.client.HTTPSConnection if self.secure else http.client.HTTPConnection)(self.address, timeout=timeout)

    def _headers(self) -> dict[str, str]:
        return {"Content-Type": "application/json", **({"Authorization": f"Bearer {self.key}"} if self.key else {})}

    def _get(self, path: str) -> Any:
        c = self._open(10)
        try:
            c.request("GET", path, headers=self._headers())
            r = c.getresponse()
            body = r.read()
            if r.status != 200:
                raise ModelError(f"{self.address}{path}: HTTP {r.status}", r.status)
            return json.loads(body)
        except (OSError, http.client.HTTPException, ValueError) as e:
            raise ModelError(f"no answer from {self.address}: {e}") from None
        finally:
            c.close()

    def look(self) -> None:
        """The served model's name, its context, and how many requests run at the same time."""
        m = (self._get(self.path + "/models").get("data") or [{}])[0]
        self.model = self.model or m.get("id", "")
        self.context = int((m.get("meta") or {}).get("n_ctx") or m.get("context_length") or self.context)
        try:
            self.places = max(1, int(self._get("/props").get("total_slots") or 1))
        except (ModelError, TypeError, ValueError):         # another server: one at a time is always right
            self.places = 1

    def chat(self, messages: list[dict], tools: list[dict] | None = None, *, max_tokens: int = 4096, thinking: bool | None = None,
             on_text: Callable[[str], None] = lambda t: None, stop: threading.Event | None = None) -> Reply:
        body: dict[str, Any] = {"model": self.model, "messages": messages, "stream": True, "max_tokens": max_tokens,
                                "stream_options": {"include_usage": True}}
        if tools:
            body["tools"] = tools
        if thinking is not None:
            body["chat_template_kwargs"] = {"enable_thinking": thinking}
        data, stop = json.dumps(body, ensure_ascii=False).encode("utf-8", "replace"), stop or threading.Event()
        until, pause = time.monotonic() + self.wait, 1.0
        while True:
            shown = [False]

            def text(t: str) -> None:
                shown[0] = True
                on_text(t)

            try:
                return self._once(data, text, stop)
            except ModelError as e:
                # busy is normal: wait for a place. Never after text was shown, or it would appear twice
                if shown[0] or e.status not in RETRY or time.monotonic() > until:
                    raise
            if stop.wait(pause):
                raise Stopped
            pause = min(pause * 1.5, 10.0)

    def _once(self, data: bytes, on_text: Callable[[str], None], stop: threading.Event) -> Reply:
        out, calls = Reply(), {}
        c = self._open(self.wait)
        try:
            c.request("POST", self.path + "/chat/completions", body=data, headers=self._headers())
            r = c.getresponse()
            if r.status != 200:
                raw = r.read().decode("utf-8", "replace")
                try:
                    err = json.loads(raw).get("error")
                    raw = err.get("message") if isinstance(err, dict) else str(err)
                except (ValueError, AttributeError):
                    pass
                raise ModelError(str(raw)[:500], r.status)
            for line in r:
                if stop.is_set():                           # closing the connection makes the server stop too
                    raise Stopped
                if not line.startswith(b"data:"):
                    continue
                line = line[5:].strip()
                if line == b"[DONE]":
                    break
                d = json.loads(line)
                if "error" in d:
                    err = d["error"]
                    raise ModelError(str((err.get("message") if isinstance(err, dict) else err) or "the model failed"))
                u = d.get("usage") or {}
                out.prompt_tokens = u.get("prompt_tokens") or out.prompt_tokens
                out.completion_tokens = u.get("completion_tokens") or out.completion_tokens
                for ch in d.get("choices") or []:
                    delta = ch.get("delta") or {}
                    if delta.get("content"):
                        out.text += delta["content"]
                        on_text(delta["content"])
                    for i, tc in enumerate(delta.get("tool_calls") or []):       # id, name and arguments may come in pieces
                        s = calls.setdefault(tc.get("index", i), {"id": "", "name": "", "arguments": ""})
                        f = tc.get("function") or {}
                        s["id"] = tc.get("id") or s["id"]
                        s["name"] += f.get("name") or ""
                        s["arguments"] += f.get("arguments") or ""
                    out.finish = ch.get("finish_reason") or out.finish
        except (OSError, http.client.HTTPException, ValueError) as e:
            raise ModelError(f"no answer from {self.address}: {e}") from None
        finally:
            c.close()
        out.calls = [{"id": s["id"] or f"call_{i}", "type": "function", "function": {"name": s["name"], "arguments": s["arguments"] or "{}"}}
                     for i, s in sorted(calls.items())]
        return out
