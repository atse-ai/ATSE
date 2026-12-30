"""Tools ("function calling") for the chat endpoint: OpenAI's request and answer form <-> the text the models write.

The chat template shows the tools to the model, which answers with
    <tool_call>\\n<function=NAME>\\n<parameter=KEY>\\nVALUE\\n</parameter>\\n</function>\\n</tool_call>
(or, older models, with {"name": ..., "arguments": {...}} between the same marks). Engine-free, like protocol.py.
"""
from __future__ import annotations

import json
import re
import uuid
from typing import Any, Callable, Dict, List, Optional, Tuple

try:
    from .protocol import RequestError
except ImportError:                    # started as a script or loaded by path
    from protocol import RequestError

OPEN, CLOSE = "<tool_call>", "</tool_call>"
_FUNCTION = re.compile(r"\s*<function=([^>\n]+)>(.*?)(?:</function>\s*)?\Z", re.S)
_PARAMETER = re.compile(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>", re.S)


def decode_with_marks(decode: Callable[[List[int]], str], ids: Any, marks: Dict[int, str]) -> str:
    """`decode`, with the text of `marks` (token id -> text) kept in its place."""
    ids = list(ids)
    if not marks or not any(i in marks for i in ids):
        return decode(ids)
    out, start = [], 0
    for at, i in enumerate(ids):
        if i in marks:
            out += [decode(ids[start:at]) if at > start else "", marks[i]]
            start = at + 1
    return "".join(out) + (decode(ids[start:]) if start < len(ids) else "")


def request_tools(req: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], Any]:
    """-> (the tools the model sees, the choice: "auto", "required" or a tool's name). No tools: ([], "auto")."""
    tools = req.get("tools") or []
    if not isinstance(tools, list):
        raise RequestError("'tools' must be a list")
    names = []
    for i, t in enumerate(tools):
        f = t.get("function") if isinstance(t, dict) and t.get("type", "function") == "function" else None
        if not isinstance(f, dict) or not isinstance(f.get("name"), str) or not f["name"]:
            raise RequestError(f"tools[{i}]: only {{'type': 'function', 'function': {{'name': ...}}}} is supported")
        if not isinstance(f.get("parameters") or {}, dict):
            raise RequestError(f"tools[{i}]: 'parameters' must be a JSON schema")
        names.append(f["name"])
    choice = req.get("tool_choice")
    if choice is None or choice == "auto":
        return tools, "auto"
    if choice == "none":
        return [], "auto"
    if choice == "required":
        if not tools:
            raise RequestError("'tool_choice' is 'required' but there are no 'tools'")
        return tools, "required"
    name = (choice.get("function") or {}).get("name") if isinstance(choice, dict) else None
    if name not in names:
        raise RequestError("'tool_choice' must be none, auto, required or {'type': 'function', 'function': {'name': one of 'tools'}}")
    return tools, {"name": name}


def forced_schema(tools: List[Dict[str, Any]], choice: Any) -> Optional[str]:
    """The JSON schema of an answer that must be a tool call (read back by `forced_call`); None: the model decides."""
    if choice == "auto":
        return None
    fs = [t["function"] for t in tools if choice == "required" or t["function"]["name"] == choice["name"]]
    one = [{"type": "object", "properties": {"name": {"const": f["name"]}, "arguments": f.get("parameters") or {"type": "object"}},
            "required": ["name", "arguments"], "additionalProperties": False} for f in fs]
    return json.dumps(one[0] if len(one) == 1 else {"anyOf": one}, ensure_ascii=False)


def _call(name: str, arguments: Any) -> Dict[str, Any]:
    return {"id": f"call_{uuid.uuid4().hex[:24]}", "type": "function",
            "function": {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False)}}


def forced_call(text: str) -> Optional[Dict[str, Any]]:
    try:
        d = json.loads(text)
        return _call(d["name"], d["arguments"])
    except (ValueError, KeyError, TypeError):       # cut off by the token limit
        return None


def _types(schema: Any) -> set:
    if not isinstance(schema, dict):
        return set()
    t = schema.get("type")
    out = {t} if isinstance(t, str) else set(t) if isinstance(t, list) else set()
    for key in ("anyOf", "oneOf"):
        for s in schema.get(key) or []:
            out |= _types(s)
    return out


def _value(text: str, schema: Any) -> Any:
    """A parameter's text as the type its schema asks for (the model writes strings without quotes)."""
    kinds = _types(schema)
    if kinds == {"string"} or (not kinds and isinstance(schema, dict) and any(isinstance(x, str) for x in schema.get("enum") or [])):
        return text
    if "boolean" in kinds and text.strip().lower() in ("true", "false"):      # also Python's True / False
        return text.strip().lower() == "true"
    if "null" in kinds and text.strip().lower() in ("null", "none"):
        return None
    try:
        v = json.loads(text)
    except ValueError:
        return text
    if "string" in kinds:                       # several types: only what really is one of the others
        fits = {"integer": isinstance(v, int) and not isinstance(v, bool), "number": isinstance(v, (int, float)) and not isinstance(v, bool),
                "object": isinstance(v, dict), "array": isinstance(v, list)}
        return v if any(fits.get(k) for k in kinds) else text
    return int(v) if "integer" in kinds and isinstance(v, float) and v.is_integer() else v


def parse_call(body: str, tools: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """The text between the two marks as a call; None when it is not a call of one of `tools` (it then stays text)."""
    known = {t["function"]["name"]: (t["function"].get("parameters") or {}).get("properties") or {} for t in tools}
    m = _FUNCTION.match(body)
    if m:
        name = m.group(1).strip()
        if name not in known:
            return None
        return _call(name, {k.strip(): _value(v, known[name].get(k.strip()) if isinstance(known[name], dict) else None)
                            for k, v in _PARAMETER.findall(m.group(2))})
    try:
        d = json.loads(body)
    except ValueError:
        return None
    if not isinstance(d, dict) or d.get("name") not in known:
        return None
    a = d.get("arguments", d.get("parameters", {}))
    return _call(d["name"], a) if isinstance(a, dict) else None


class ToolSplitter:
    """Answer text in pieces -> plain text and calls, each call as soon as it is complete. Text that may be the start of a
    mark is held back; the blank lines between text and calls are dropped. `on_text(str)`, `on_call(index, call)`."""

    def __init__(self, tools: List[Dict[str, Any]], on_text: Callable[[str], None] = lambda t: None,
                 on_call: Callable[[int, Dict[str, Any]], None] = lambda i, c: None, only_one: bool = False):
        self.tools, self.on_text, self.on_call, self.only_one = tools, on_text, on_call, only_one
        self.buf, self.space, self.text = "", "", ""
        self.calls: List[Dict[str, Any]] = []

    def _plain(self, s: str) -> None:
        s = self.space + s
        cut = len(s.rstrip())
        s, self.space = s[:cut], s[cut:]          # white space waits: it is dropped when a call or the end follows
        if self.calls and not self.text:
            s = s.lstrip()
        if s:
            self.text += s
            self.on_text(s)

    def push(self, s: str) -> None:
        self.buf += s
        while True:
            i = self.buf.find(OPEN)
            if i < 0:
                hold = next((n for n in range(min(len(OPEN) - 1, len(self.buf)), 0, -1) if OPEN.startswith(self.buf[-n:])), 0)
                self._plain(self.buf[:len(self.buf) - hold])
                self.buf = self.buf[len(self.buf) - hold:]
                return
            j = self.buf.find(CLOSE, i)
            if j < 0:
                self._plain(self.buf[:i])
                self.buf = self.buf[i:]
                return
            self._plain(self.buf[:i])
            self._take(self.buf[i:j + len(CLOSE)], self.buf[i + len(OPEN):j])
            self.buf = self.buf[j + len(CLOSE):]

    def _take(self, whole: str, body: str) -> None:
        call = parse_call(body, self.tools)
        if call is None:
            self._plain(whole)
            return
        self.space = ""
        if self.only_one and self.calls:
            return
        self.calls.append(call)
        self.on_call(len(self.calls) - 1, call)

    def finish(self, cut_off: bool = False) -> None:
        """`cut_off`: the token limit ended the answer, so an open call is not complete and stays text."""
        rest, self.buf = self.buf, ""
        if rest.startswith(OPEN) and not cut_off and rest.rstrip().endswith("</function>"):
            self._take(rest, rest[len(OPEN):])
        elif rest:
            self._plain(rest)
        if self.space and not self.calls:
            self.text += self.space
            self.on_text(self.space)
        self.space = ""


def template_messages(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """What OpenAI's clients send and the chat templates do not know: `developer` is `system` (several at the start become
    one), and a call's arguments are JSON text there, an object in the template."""
    out: List[Dict[str, Any]] = []
    for i, m in enumerate(messages):
        m = dict(m)
        if m["role"] == "developer":
            m["role"] = "system"
        if m["role"] == "system" and len(out) == 1 and out[0]["role"] == "system" \
                and isinstance(m["content"], str) and isinstance(out[0]["content"], str):
            out[0]["content"] = "\n\n".join(x for x in (out[0]["content"], m["content"]) if x)
            continue
        if m.get("tool_calls"):
            calls = []
            for c in m["tool_calls"]:
                f = c.get("function") if isinstance(c, dict) else None
                if not isinstance(f, dict) or not isinstance(f.get("name"), str):
                    raise RequestError(f"messages[{i}]: a tool call needs 'function': {{'name': ..., 'arguments': ...}}")
                a = f.get("arguments")
                try:
                    a = json.loads(a) if isinstance(a, str) and a.strip() else a or {}
                except ValueError:
                    raise RequestError(f"messages[{i}]: the tool call's 'arguments' are not valid JSON") from None
                if not isinstance(a, dict):
                    raise RequestError(f"messages[{i}]: the tool call's 'arguments' must be a JSON object")
                calls.append({**c, "function": {**f, "arguments": a}})
            m["tool_calls"] = calls
        out.append(m)
    return out
