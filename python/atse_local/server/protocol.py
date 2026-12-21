"""Engine-free parts of the ATSE server: request parsing, output splitting, cache reuse.

Kept apart from server.py (which needs the native engine and a GPU) so the backend's test suite can check them.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple


class RequestError(ValueError):
    """A request this server refuses (HTTP 400). The message is shown to the caller as is."""


_IMAGE_PART_TYPES = {"image_url", "input_image", "image", "video", "video_url", "input_audio", "audio"}


def text_messages(messages: Any) -> List[Dict[str, Any]]:
    """OpenAI chat messages -> the template's messages, text only.

    Content-part lists are joined into one string. Image, audio and video parts are refused: the vision encoder in an
    .atse file is not loaded by the engine, and silently dropping a picture would let the model answer about a picture
    it never saw."""
    if not isinstance(messages, list) or not messages:
        raise RequestError("'messages' must be a non-empty list")
    out: List[Dict[str, Any]] = []
    for i, m in enumerate(messages):
        if not isinstance(m, dict) or not m.get("role"):
            raise RequestError(f"messages[{i}] needs a 'role'")
        content = m.get("content")
        if isinstance(content, list):
            parts = []
            for p in content:
                kind = p.get("type") if isinstance(p, dict) else None
                if kind in _IMAGE_PART_TYPES:
                    raise RequestError("This model runs on the ATSE engine, which reads text only: images, audio and "
                                       "video are not supported. Use the GGUF model for images.")
                if kind in ("text", "input_text"):
                    parts.append(str(p.get("text") or ""))
                elif isinstance(p, str):
                    parts.append(p)
            content = "".join(parts)
        elif content is None:
            content = ""
        elif not isinstance(content, str):
            content = str(content)
        msg = dict(m)
        msg["content"] = content
        out.append(msg)
    return out


@dataclass
class Sampling:
    temperature: float
    top_p: float
    top_k: int
    min_p: float
    presence_penalty: float
    seed: int


def sampling_for(req: Dict[str, Any], thinking: bool, profile: Dict[str, Any], seed: int) -> Sampling:
    """Request values over the model profile's defaults (Qwen's recommended thinking / non-thinking settings)."""
    d = dict(profile.get("sampling", {}).get("thinking" if thinking else "non_thinking", {}))

    def pick(name: str, default: Any, cast: Callable[[Any], Any]) -> Any:
        v = req.get(name)
        return cast(v) if v is not None else cast(d.get(name, default))

    return Sampling(
        temperature=max(0.0, pick("temperature", 0.7, float)),
        top_p=min(1.0, max(0.0, pick("top_p", 1.0, float))) or 1.0,
        top_k=max(0, pick("top_k", 0, int)),
        min_p=max(0.0, pick("min_p", 0.0, float)),
        presence_penalty=float(req.get("presence_penalty") if req.get("presence_penalty") is not None
                               else profile.get("sampling", {}).get("presence_penalty", 0.0)),
        seed=int(req["seed"]) if req.get("seed") is not None else seed,
    )


def thinking_for(req: Dict[str, Any], profile: Dict[str, Any], default_budget: Optional[int]
                 ) -> Tuple[bool, Optional[int]]:
    """-> (thinking on, thinking budget in tokens or None for unlimited).

    Accepts llama-server's controls, which chat front ends send (chat_template_kwargs.enable_thinking and
    thinking_budget_tokens, 0 = no thinking), and OpenAI's reasoning_effort (the profile's effort levels)."""
    th = profile.get("thinking", {})
    if not th.get("supported"):
        return False, None
    kwargs = req.get("chat_template_kwargs") or {}
    thinking = bool(th.get("default", True))
    if "enable_thinking" in kwargs:
        thinking = bool(kwargs["enable_thinking"])
    budget = default_budget
    effort = req.get("reasoning_effort")
    if isinstance(effort, str) and effort:
        if effort in ("none", "off"):
            thinking = False
        else:
            level = profile.get("effort", {}).get("levels", {}).get(effort)
            if level is None:
                raise RequestError(f"reasoning_effort {effort!r}: use none, "
                                   + ", ".join(profile.get("effort", {}).get("levels", {})))
            budget = level.get("think_budget", budget)
    for key in ("thinking_budget_tokens", "reasoning_budget"):
        if req.get(key) is not None:
            b = int(req[key])
            if b == 0:
                thinking = False
            budget = None if b < 0 else b
    return thinking, (budget if thinking else None)


def stop_strings(req: Dict[str, Any]) -> List[str]:
    stop = req.get("stop")
    if stop is None:
        return []
    if isinstance(stop, str):
        stop = [stop]
    if not isinstance(stop, list) or not all(isinstance(s, str) for s in stop):
        raise RequestError("'stop' must be a string or a list of strings")
    return [s for s in stop if s][:16]


def answer_schema(req: Dict[str, Any]) -> Optional[str]:
    """The JSON schema the answer must follow (JSON text), from `response_format`; None = free text. Takes OpenAI's forms
    and llama-server's {"type": "json_object", "schema": {...}}."""
    rf = req.get("response_format")
    if rf is None:
        return None
    kind = rf.get("type") if isinstance(rf, dict) else None
    if kind == "text":
        return None
    if kind == "json_object":
        schema = rf.get("schema")
        schema = {"type": "object"} if schema is None else schema
    elif kind == "json_schema":
        js = rf.get("json_schema")
        schema = js.get("schema") if isinstance(js, dict) else None
    else:
        raise RequestError("'response_format' must have the type text, json_object or json_schema")
    if not isinstance(schema, dict):
        raise RequestError("'response_format': the schema must be an object")
    return json.dumps(schema, ensure_ascii=False)


def reuse_prefix(cached: Sequence[int], ids: Sequence[int],
                 rewind_target: Optional[Callable[[int], int]] = None) -> int:
    """How many cached tokens a new prompt may keep.

    All of them when the prompt extends the cache exactly. Otherwise, with `rewind_target` (the engine's, ATSE
    2026-12-05: Qwen3.5 state snapshots, ATSE_HYB_SNAPSHOTS), the longest prefix shared with the cache that the engine
    can rewind to (a regenerated reply or an edited last message); without it 0. These models carry linear-attention
    (recurrent) state, so only positions the engine holds a snapshot for are safe; never cut back anywhere else.
    At least one prompt token is always left to feed."""
    n = len(cached)
    if 0 < n < len(ids) and list(ids[:n]) == list(cached):
        return n
    if rewind_target is None or n == 0:
        return 0
    common, lim = 0, min(n, len(ids) - 1)
    while common < lim and cached[common] == ids[common]:
        common += 1
    if common == 0:
        return 0
    keep = int(rewind_target(common))
    return keep if 0 <= keep <= common else 0


def snapshot_cuts(ids: Sequence[int], keep: int, boundary: Optional[int], last: int = 2) -> List[int]:
    """Where to take extra state snapshots while feeding `ids[keep:]` (ATSE Qwen3.5, --snapshots): right before each
    chat-turn opener (`boundary`, Qwen's <|im_start|>) after `keep`, the last `last` of them.

    The engine's own snapshots (start of a turn, before its last token) do not cover the follow-up turn: the chat
    template drops the empty <think></think> block from earlier assistant replies, so the next prompt leaves the cached
    one inside the assistant header. A snapshot before that header's <|im_start|> is shared by the next turn (and by a
    regenerated reply); one before the last user message's <|im_start|> serves an edited message."""
    if boundary is None or last <= 0:
        return []
    cuts = [p for p in range(keep + 1, len(ids)) if ids[p] == boundary]
    return cuts[-last:]


class IncrementalDecoder:
    """Token ids -> text pieces, never splitting a multi-byte character (vLLM's prefix/read offsets)."""

    def __init__(self, decode: Callable[[List[int]], str]):
        self.decode = decode
        self.ids: List[int] = []
        self.prefix = 0
        self.read = 0

    def push(self, tok: int) -> str:
        self.ids.append(tok)
        prev = self.decode(self.ids[self.prefix:self.read])
        new = self.decode(self.ids[self.prefix:])
        if len(new) > len(prev) and not new.endswith("�"):
            self.prefix, self.read = self.read, len(self.ids)
            return new[len(prev):]
        return ""

    def flush(self) -> str:
        prev = self.decode(self.ids[self.prefix:self.read])
        new = self.decode(self.ids[self.prefix:])
        self.prefix = self.read = len(self.ids)
        return new[len(prev):] if len(new) > len(prev) else ""


@dataclass
class OutputSplitter:
    """Sorts generated tokens into reasoning and answer text, the way llama-server returns them
    (`reasoning_content` / `content`), and applies the request's stop strings to the answer.

    `in_think`: the prompt already opened `<think>` (Qwen3.5's template does when thinking is on). Tokens the engine
    forced in when the thinking budget ran out (its "considering the limited time" closing text) are not shown;
    their `</think>` still ends the reasoning."""

    decode: Callable[[List[int]], str]
    stop_ids: Sequence[int]
    think_start: Optional[int]
    think_end: Optional[int]
    in_think: bool
    stops: List[str] = field(default_factory=list)
    emit: Optional[Callable[[str, str], None]] = None   # (kind, text), kind = "reasoning" | "content"
    reasoning: str = ""
    content: str = ""
    stopped: bool = False        # a stop string matched: generation should end
    think_closed: bool = False

    def __post_init__(self):
        self._dec = IncrementalDecoder(self.decode)
        self._kind = "reasoning" if self.in_think else "content"
        self._sent = 0           # content chars already emitted (the rest is held back for stop strings)
        self._hold = max((len(s) for s in self.stops), default=1) - 1

    def _switch(self, kind: str) -> None:
        if kind != self._kind:
            self._add(self._dec.flush())
            self._dec = IncrementalDecoder(self.decode)
            self._kind = kind

    def _add(self, text: str) -> None:
        # Like llama-server: no leading blank lines in either part ("<think>\n", "</think>\n\n").
        if (self._kind == "reasoning" and not self.reasoning) or (self._kind == "content" and not self.content):
            text = text.lstrip()
        if not text:
            return
        if self._kind == "reasoning":
            self.reasoning += text
            if self.emit:
                self.emit("reasoning", text)
            return
        self.content += text
        if self.stops:
            hits = [i for i in (self.content.find(s) for s in self.stops) if i != -1]
            if hits:
                self.content = self.content[:min(hits)]
                self.stopped = True
        end = len(self.content) if self.stopped else max(self._sent, len(self.content) - self._hold)
        if end > self._sent and self.emit:
            self.emit("content", self.content[self._sent:end])
        self._sent = max(self._sent, end)

    def push(self, tok: int, forced: bool = False) -> bool:
        """Feed one generated token. Returns False once a stop string has matched (end generation)."""
        if self.stopped:
            return False
        if tok in self.stop_ids:
            return True
        if tok == self.think_start and self.think_start is not None:
            self._switch("reasoning")
            return True
        if tok == self.think_end and self.think_end is not None:
            self._switch("content")
            self.think_closed = True
            return True
        if forced:
            return True
        self._add(self._dec.push(tok))
        return not self.stopped

    def finish(self) -> None:
        if not self.stopped:
            self._add(self._dec.flush())
        if self._kind == "content" and self.emit and len(self.content) > self._sent:
            self.emit("content", self.content[self._sent:])
            self._sent = len(self.content)
