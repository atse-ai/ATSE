"""OpenAI's Responses address (/v1/responses) on top of the chat endpoint: the request becomes a chat request, the chat answer
becomes a response object or its stream of events. Nothing is stored here: the caller sends the whole conversation each time
(`previous_response_id` is refused). Engine-free, like protocol.py."""
from __future__ import annotations

import json
import time
import uuid
from typing import Any, AsyncIterator, Dict, List, Optional

try:
    from .protocol import RequestError
except ImportError:                    # started as a script or loaded by path
    from protocol import RequestError

_SAME = ("model", "temperature", "top_p", "parallel_tool_calls", "chat_template_kwargs", "thinking_budget_tokens", "top_k", "min_p",
         "presence_penalty", "seed", "top_logprobs")


def _new(kind: str) -> str:
    return f"{kind}_{uuid.uuid4().hex[:24]}"


def chat_request(req: Dict[str, Any]) -> Dict[str, Any]:
    """The same request for /v1/chat/completions; RequestError for what needs a memory or a hosted tool."""
    for key in ("previous_response_id", "conversation", "background", "prompt"):
        if req.get(key):
            raise RequestError(f"'{key}' is not supported: this server stores nothing, send the whole conversation as 'input'")
    out: Dict[str, Any] = {k: req[k] for k in _SAME if req.get(k) is not None}
    msgs: List[Dict[str, Any]] = []
    if req.get("instructions"):
        msgs.append({"role": "system", "content": req["instructions"]})
    given = req.get("input")
    if isinstance(given, str):
        msgs.append({"role": "user", "content": given})
    elif isinstance(given, list) and given:
        thought = None
        for i, it in enumerate(given):
            kind = (it.get("type") or "message") if isinstance(it, dict) else None
            if kind == "message":
                c = it.get("content")
                if isinstance(c, list):        # what the model wrote before comes back as output_text
                    c = [{**p, "type": "text"} if isinstance(p, dict) and p.get("type") == "output_text" else p for p in c]
                msgs.append({"role": it.get("role"), "content": c, **({"reasoning_content": thought} if thought and it.get("role") == "assistant" else {})})
                thought = None
            elif kind == "function_call":
                if not (msgs and msgs[-1]["role"] == "assistant"):
                    msgs.append({"role": "assistant", "content": "", **({"reasoning_content": thought} if thought else {})})
                    thought = None
                msgs[-1].setdefault("tool_calls", []).append({"id": it.get("call_id"), "type": "function", "function": {
                    "name": it.get("name"), "arguments": it.get("arguments")}})
            elif kind == "function_call_output":
                o = it.get("output")
                msgs.append({"role": "tool", "tool_call_id": it.get("call_id"), "content": o if isinstance(o, (str, list)) else json.dumps(o, ensure_ascii=False)})
            elif kind == "reasoning":
                thought = "".join(p.get("text") or "" for p in it.get("content") or [] if isinstance(p, dict)) or None
            else:
                raise RequestError(f"input[{i}]: the type {kind!r} is not supported")
    else:
        raise RequestError("'input' must be a text or a list of items")
    out["messages"] = msgs
    if req.get("tools"):
        out["tools"] = []
        for i, t in enumerate(req["tools"]):
            if not isinstance(t, dict) or t.get("type") != "function":
                raise RequestError(f"tools[{i}]: only the type 'function' is supported")
            out["tools"].append({"type": "function", "function": {k: t[k] for k in ("name", "description", "parameters") if t.get(k) is not None}})
    choice = req.get("tool_choice")
    if choice is not None:
        out["tool_choice"] = {"type": "function", "function": {"name": choice.get("name")}} if isinstance(choice, dict) else choice
    fmt = (req.get("text") or {}).get("format")
    if fmt:
        out["response_format"] = {"type": "json_schema", "json_schema": fmt} if fmt.get("type") == "json_schema" else fmt
    if (req.get("reasoning") or {}).get("effort"):
        out["reasoning_effort"] = req["reasoning"]["effort"]
    if req.get("max_output_tokens") is not None:
        out["max_tokens"] = req["max_output_tokens"]
    return out


def _message(text: str, status: str = "completed", id_: Optional[str] = None) -> Dict[str, Any]:
    return {"id": id_ or _new("msg"), "type": "message", "role": "assistant", "status": status, "content": [_part(text)]}


def _part(text: str) -> Dict[str, Any]:
    return {"type": "output_text", "text": text, "annotations": [], "logprobs": []}


def _thought(text: str, id_: Optional[str] = None) -> Dict[str, Any]:
    return {"id": id_ or _new("rs"), "type": "reasoning", "summary": [], "content": [{"type": "reasoning_text", "text": text}] if text else []}


def _call(c: Dict[str, Any], id_: Optional[str] = None) -> Dict[str, Any]:
    return {"id": id_ or _new("fc"), "type": "function_call", "status": "completed", "call_id": c["id"], **c["function"]}


def shell(req: Dict[str, Any], model: str) -> Dict[str, Any]:
    """The response object before anything is written."""
    return {"id": _new("resp"), "object": "response", "created_at": int(time.time()), "status": "in_progress", "model": model, "output": [],
            "error": None, "incomplete_details": None, "instructions": req.get("instructions"), "metadata": req.get("metadata") or {},
            "parallel_tool_calls": req.get("parallel_tool_calls") is not False, "previous_response_id": None, "store": False,
            "temperature": req.get("temperature"), "top_p": req.get("top_p"), "max_output_tokens": req.get("max_output_tokens"),
            "tool_choice": req.get("tool_choice") or "auto", "tools": req.get("tools") or [], "text": req.get("text") or {"format": {"type": "text"}},
            "reasoning": req.get("reasoning") or {"effort": None, "summary": None}, "truncation": "disabled", "usage": None}


def _end(resp: Dict[str, Any], output: List[Dict[str, Any]], finish: Optional[str], usage: Optional[Dict[str, Any]], timings: Any) -> Dict[str, Any]:
    cut = finish == "length"
    u = usage and {"input_tokens": usage["prompt_tokens"], "output_tokens": usage["completion_tokens"], "total_tokens": usage["total_tokens"],
                   "input_tokens_details": {"cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)},
                   "output_tokens_details": {"reasoning_tokens": (timings or {}).get("think_tokens", 0)}}
    return {**resp, "output": output, "usage": u, "status": "incomplete" if cut else "completed",
            "incomplete_details": {"reason": "max_output_tokens"} if cut else None}


def from_chat(resp: Dict[str, Any], chat: Dict[str, Any]) -> Dict[str, Any]:
    c = chat["choices"][0]
    m = c["message"]
    out = [_thought(m["reasoning_content"])] if m.get("reasoning_content") else []
    if m.get("content") or not m.get("tool_calls"):
        out.append(_message(m.get("content") or "", "incomplete" if c["finish_reason"] == "length" else "completed"))
    out += [_call(t) for t in m.get("tool_calls") or []]
    return _end(resp, out, c["finish_reason"], chat.get("usage"), chat.get("timings"))


async def events(resp: Dict[str, Any], chat_stream: Any) -> AsyncIterator[str]:
    try:
        async for e in _events(resp, chat_stream):
            yield e
    finally:
        await chat_stream.aclose()       # client gone: generation stops now, not when the memory is cleaned up


async def _events(resp: Dict[str, Any], chat_stream: AsyncIterator[str]) -> AsyncIterator[str]:
    """The chat endpoint's stream (with usage) as the events of a response."""
    seq = 0
    output: List[Dict[str, Any]] = []
    kind: Optional[str] = None           # what is open: "reasoning" | "content"
    text, item_id = "", ""
    finish = usage = timings = None

    def ev(type_: str, **kw: Any) -> str:
        nonlocal seq
        seq += 1
        return f"event: {type_}\ndata: {json.dumps({'type': type_, 'sequence_number': seq - 1, **kw}, ensure_ascii=False)}\n\n"

    def close(status: str = "completed") -> List[str]:
        nonlocal kind
        if kind is None:
            return []
        at = {"item_id": item_id, "output_index": len(output), "content_index": 0}
        if kind == "content":
            item = _message(text, status, item_id)
            done = [ev("response.output_text.done", **at, text=text, logprobs=[]), ev("response.content_part.done", **at, part=item["content"][0])]
        else:
            item = _thought(text, item_id)
            done = [ev("response.reasoning_text.done", **at, text=text)]
        done.append(ev("response.output_item.done", output_index=len(output), item=item))
        output.append(item)
        kind = None
        return done

    def open_(new: str) -> List[str]:
        nonlocal kind, text, item_id
        out = close()
        kind, text, item_id = new, "", _new("msg" if new == "content" else "rs")
        item = {**_message("", "in_progress", item_id), "content": []} if new == "content" else _thought("", item_id)
        out.append(ev("response.output_item.added", output_index=len(output), item=item))
        if new == "content":
            out.append(ev("response.content_part.added", item_id=item_id, output_index=len(output), content_index=0, part=_part("")))
        return out

    yield ev("response.created", response=resp)
    yield ev("response.in_progress", response=resp)
    async for raw in chat_stream:
        data = raw[6:].strip()
        if data == "[DONE]":
            break
        d = json.loads(data)
        if d.get("error"):
            yield ev("response.failed", response={**resp, "status": "failed", "output": output, "error": {"code": "server_error", "message": d["error"]["message"]}})
            return
        usage, timings = d.get("usage") or usage, d.get("timings") or timings
        for c in d.get("choices") or []:
            finish = c.get("finish_reason") or finish
            delta = c.get("delta") or {}
            for key, new, name in (("reasoning_content", "reasoning", "response.reasoning_text.delta"), ("content", "content", "response.output_text.delta")):
                piece = delta.get(key)
                if not piece:
                    continue
                if kind != new:
                    for e in open_(new):
                        yield e
                text += piece
                yield ev(name, item_id=item_id, output_index=len(output), content_index=0, delta=piece, **({"logprobs": []} if new == "content" else {}))
            for t in delta.get("tool_calls") or []:
                for e in close():
                    yield e
                item = _call(t)
                at = {"item_id": item["id"], "output_index": len(output)}
                yield ev("response.output_item.added", output_index=len(output), item={**item, "status": "in_progress", "arguments": ""})
                yield ev("response.function_call_arguments.delta", **at, delta=item["arguments"])
                yield ev("response.function_call_arguments.done", **at, name=item["name"], arguments=item["arguments"])
                yield ev("response.output_item.done", output_index=len(output), item=item)
                output.append(item)
    if kind is None and not any(o["type"] != "reasoning" for o in output):       # an empty answer is still a message
        for e in open_("content"):
            yield e
    for e in close("incomplete" if finish == "length" else "completed"):
        yield e
    end = _end(resp, output, finish, usage, timings)
    yield ev("response.incomplete" if finish == "length" else "response.completed", response=end)
