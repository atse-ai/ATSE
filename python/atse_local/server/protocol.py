"""Engine-free parts of the ATSE server: request parsing, output splitting, cache reuse.

Kept apart from server.py (which needs the native engine and a GPU) so the backend's test suite can check them.
"""
from __future__ import annotations

import base64
import binascii
import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple


class RequestError(ValueError):
    """A request this server refuses (HTTP 400). The message is shown to the caller as is."""


_PICTURE_PARTS = {"image_url", "input_image", "image"}
_OTHER_PARTS = {"video", "video_url", "input_audio", "audio"}
MAX_PICTURE_BYTES = 32 << 20


def picture_bytes(part: Dict[str, Any]) -> bytes:
    """The file inside an image part: a data: URL or bare base64. Web addresses are not fetched (a request could make this
    computer read pages of its own network)."""
    src = part.get("image_url") or part.get("image") or part.get("url")
    if isinstance(src, dict):
        src = src.get("url")
    if not isinstance(src, str) or not src:
        raise RequestError("an image part needs 'image_url': {'url': 'data:image/...;base64,...'}")
    if src[:5].lower() == "data:":
        head, _, src = src.partition(",")
        if not head.lower().endswith(";base64"):
            raise RequestError("image data URLs must be base64")
    elif "://" in src[:12]:
        raise RequestError("images must be sent inside the request (data:image/...;base64,...): web addresses are not fetched")
    if len(src) > MAX_PICTURE_BYTES * 4 // 3 + 4:
        raise RequestError(f"image larger than {MAX_PICTURE_BYTES >> 20} MiB")
    try:
        return base64.b64decode("".join(src.split()), validate=True)
    except (binascii.Error, ValueError):
        raise RequestError("image data is not valid base64") from None


def place_pictures(ids: Sequence[int], pad: Optional[int], pictures: Sequence[Sequence[int]]) -> List[int]:
    """The prompt with each picture's token ids in place of the one placeholder the chat template wrote for it."""
    if not pictures:
        return list(ids)
    if sum(i == pad for i in ids) != len(pictures):
        raise RequestError("the chat template did not write one place per image")
    out: List[int] = []
    nxt = iter(pictures)
    for i in ids:
        if i == pad:
            out.extend(next(nxt))
        else:
            out.append(i)
    return out


def text_messages(messages: Any, pictures: Optional[List[bytes]] = None) -> List[Dict[str, Any]]:
    """OpenAI chat messages -> the template's messages.

    Content-part lists are joined into one string. Pictures are added to `pictures` in order and stay in the content as
    image parts; without that list (a model without a picture network) they are refused, as are audio and video: silently
    dropping one would let the model answer about something it never saw."""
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
                if kind in _OTHER_PARTS or (kind in _PICTURE_PARTS and pictures is None):
                    raise RequestError("This model reads text only here: images need a model with a picture network, "
                                       "audio and video are not supported.")
                if kind in _PICTURE_PARTS:
                    pictures.append(picture_bytes(p))
                    parts.append({"type": "image"})
                elif kind in ("text", "input_text"):
                    parts.append({"type": "text", "text": str(p.get("text") or "")})
                elif isinstance(p, str):
                    parts.append({"type": "text", "text": p})
            if any(p["type"] == "image" for p in parts):
                content = parts
            else:
                content = "".join(p["text"] for p in parts)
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


def refuse_unsupported(req: Dict[str, Any]) -> None:
    """Options that change the answer and that this server does not have: refused, not silently left out."""
    if req.get("logprobs") not in (None, False) or req.get("top_logprobs"):
        raise RequestError("'logprobs' is not supported by this server")
    if req.get("logit_bias"):
        raise RequestError("'logit_bias' is not supported by this server")


def answer_count(req: Dict[str, Any], most: int = 8) -> int:
    n = req.get("n")
    if n is None:
        return 1
    if isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= most:
        raise RequestError(f"'n' must be a whole number from 1 to {most}")
    return n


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


_CUT = re.compile(r"(?<=[A-Za-z]{2}) (?=[A-Za-z]{2})")


def encode_long(tokenizer: Any, text: str, split: bool, part: int = 8192) -> List[int]:
    """The tokens of `text`; a long one in parts side by side (12-29: 12,000 words 18 -> 5 ms). It is cut only at a space between two
    letters: there these tokenizers start a new word anyway, so the tokens are those of the whole text (`split`: splits_words)."""
    if not split or len(text) < 2 * part:
        return tokenizer.encode(text, add_special_tokens=False).ids
    cuts = [0]
    while cuts[-1] + 2 * part < len(text):
        m = _CUT.search(text, cuts[-1] + part)
        if m is None:
            break
        cuts.append(m.start())
    parts = [text[a:b] for a, b in zip(cuts, cuts[1:] + [len(text)])]
    out: List[int] = []
    for e in tokenizer.encode_batch(parts, add_special_tokens=False):
        out += e.ids
    return out


def splits_words(tokenizer: Any) -> bool:
    """Whether the tokenizer cuts its text into words first, each with the space before it, so that a long text may be read in
    parts: a "Split" step before byte-level BPE, no step that treats a text's start as special, no added token with a space."""
    try:
        d = json.loads(tokenizer.to_str())
        pre, norm = d.get("pre_tokenizer") or {}, d.get("normalizer") or {}
        steps = pre.get("pretokenizers") or [pre]
        return (steps[0].get("type") in ("Split", "ByteLevel") and not any(x.get("add_prefix_space") for x in steps)
                and norm.get("type") in (None, "NFC") and (d.get("model") or {}).get("type") == "BPE"
                and not any(" " in (t.get("content") or "") for t in d.get("added_tokens") or []))
    except (ValueError, AttributeError, IndexError):
        return False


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
    keep_space: bool = False     # text completion: the answer continues the prompt, its first space belongs to it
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
        if not self.keep_space and ((self._kind == "reasoning" and not self.reasoning)
                                    or (self._kind == "content" and not self.content)):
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
