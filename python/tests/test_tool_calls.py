"""atse-local serve: tools, several answers (n), text completion and refusals, as OpenAI's clients use them. A stand-in for the
model writes given texts; no GPU, no model file."""
import importlib.util
import json
import os
import sys
from types import SimpleNamespace

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SRV = os.path.join(ROOT, "python", "atse_local", "server")
sys.path.insert(0, SRV)
import tool_calls as tc  # noqa: E402
from protocol import RequestError, Sampling  # noqa: E402

TOOLS = [{"type": "function", "function": {"name": "weather", "parameters": {"type": "object", "properties": {
    "city": {"type": "string"}, "days": {"type": "integer"}, "wind": {"type": "boolean"}, "tags": {"type": "array"},
    "note": {"type": ["string", "null"]}, "limit": {"anyOf": [{"type": "integer"}, {"type": "null"}]}}}}},
    {"type": "function", "function": {"name": "stop"}}]


def written(name, **kv):
    return f"<tool_call>\n<function={name}>\n" + "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in kv.items()) + "</function>\n</tool_call>"


def split(text, size, cut_off=False, **kw):
    s = tc.ToolSplitter(TOOLS, **kw)
    for i in range(0, len(text), size):
        s.push(text[i:i + size])
    s.finish(cut_off)
    return s.text, [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in s.calls]


@pytest.mark.parametrize("size", [1, 2, 7, 1000])
def test_calls_in_any_pieces(size):
    text = "I will look.\n\n" + written("weather", city="Paris", days="3") + "\n" + written("stop")
    assert split(text, size) == ("I will look.", [("weather", {"city": "Paris", "days": 3}), ("stop", {})])
    assert split(text, size, only_one=True) == ("I will look.", [("weather", {"city": "Paris", "days": 3})])


@pytest.mark.parametrize("size", [1, 5, 1000])
@pytest.mark.parametrize("text", ["plain text", "a < b and <tool", "x <tool_call> is a mark", written("unknown", a="1"), "ends with a line\n",
                                  "<tool_call>\nnonsense\n</tool_call>"])
def test_what_is_no_call_stays_text(text, size):
    assert split(text, size) == (text, [])


def test_values_follow_the_schema():
    text = written("weather", city="12", days="4.0", wind="True", tags='["a", 1]', note="null", limit="7")
    assert split(text, 3)[1] == [("weather", {"city": "12", "days": 4, "wind": True, "tags": ["a", 1], "note": None, "limit": 7})]
    assert split(written("weather", city="two\nlines", note="17", limit="null"), 3)[1] == [("weather", {"city": "two\nlines", "note": "17", "limit": None})]


def test_json_form_and_missing_end():
    assert split('<tool_call>\n{"name": "weather", "arguments": {"city": "Rome"}}\n</tool_call>', 4)[1] == [("weather", {"city": "Rome"})]
    whole = written("weather", city="Rome")
    open_end = whole[:-len("\n</tool_call>")]
    assert split(open_end, 4) == ("", [("weather", {"city": "Rome"})])
    assert split(open_end, 4, cut_off=True) == (open_end, [])           # the token limit: maybe not all of it
    assert split(whole[:40], 4) == (whole[:40], [])


def test_marks_that_decoding_leaves_out():
    """Qwen4 lists <tool_call> as a special token: it must reach the splitter, piece by piece too."""
    from protocol import OutputSplitter
    marks = {1: tc.OPEN, 2: tc.CLOSE}
    seen = []
    def plain(ids): return bytes(i for i in ids if i > 2).decode("utf-8", "replace")
    text = "\u00e9 look " + tc.OPEN + "\n<function=weather>\n<parameter=city>\nM\u00fcnchen\n</parameter>\n</function>\n" + tc.CLOSE
    a, b = text.split(tc.OPEN)
    ids = [*a.encode(), 1, *b.replace(tc.CLOSE, "").encode(), 2]
    assert tc.decode_with_marks(plain, ids, marks) == text and tc.decode_with_marks(plain, ids, {}) == text.replace(tc.OPEN, "").replace(tc.CLOSE, "")
    o = OutputSplitter(decode=lambda x: tc.decode_with_marks(plain, x, marks), stop_ids=[], think_start=None, think_end=None, in_think=False,
                       emit=lambda k, t: seen.append(t))
    for i in ids:
        o.push(i)
    o.finish()
    assert "".join(seen) == o.content == text and split(o.content, 3) == ("\u00e9 look", [("weather", {"city": "M\u00fcnchen"})])


def test_choices():
    assert tc.request_tools({}) == ([], "auto") and tc.request_tools({"tools": TOOLS, "tool_choice": "none"}) == ([], "auto")
    assert tc.forced_schema(TOOLS, "auto") is None
    assert len(json.loads(tc.forced_schema(TOOLS, "required"))["anyOf"]) == 2
    t, c = tc.request_tools({"tools": TOOLS, "tool_choice": {"type": "function", "function": {"name": "stop"}}})
    assert json.loads(tc.forced_schema(t, c))["properties"]["name"] == {"const": "stop"}
    for bad in ({"tool_choice": "required"}, {"tools": TOOLS, "tool_choice": {"type": "function", "function": {"name": "x"}}},
                {"tools": "x"}, {"tools": [{"type": "web_search"}]}, {"tools": TOOLS, "tool_choice": "always"}):
        with pytest.raises(RequestError):
            tc.request_tools(bad)


def test_messages_for_the_template():
    m = tc.template_messages([{"role": "system", "content": "A"}, {"role": "developer", "content": "B"}, {"role": "user", "content": "q"},
                              {"role": "assistant", "content": "", "tool_calls": [{"id": "1", "function": {"name": "weather", "arguments": '{"city": "Paris"}'}}]}])
    assert m[0] == {"role": "system", "content": "A\n\nB"} and m[2]["tool_calls"][0]["function"]["arguments"] == {"city": "Paris"}
    for a in ("{", "[1]"):
        with pytest.raises(RequestError):
            tc.template_messages([{"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "f", "arguments": a}}]}])


# ---- the addresses ----
fastapi = pytest.importorskip("fastapi")
pytest.importorskip("httpx")


class Backend:
    """Writes `text` (one letter = one token) for every request."""
    status, error, batch, loaded_at, ctx, pictures, engine_info, queued_ = "ready", None, None, 0, 4096, False, {}, 0
    stop_ids, think_start, think_end, waiting, pool = [], None, None, 0, None

    def __init__(self, text, finish="stop"):
        self.args = SimpleNamespace(alias="m", model="m.atse", parallel=1, mtp=0)
        self.text, self.finish, self.seeds, self.seen = text, finish, [], None

    def full(self): return False
    def queued(self): return 0
    def decode(self, ids): return "".join(map(chr, ids))

    def prepare(self, req):
        self.seen = req
        tools, choice = tc.request_tools(req)
        return {"opened": False, "stops": [], "raw": "prompt" in req, "tools": tools, "choice": choice, "one_call": False,
                "sampling": Sampling(0.7, 1.0, 0, 0.0, 0.0, 5)}

    def run(self, job, splitter, cancel):
        self.seeds.append(job["sampling"].seed)
        for ch in self.text:
            splitter.push(ord(ch))
        splitter.finish()
        n = len(self.text)
        return {"finish_reason": self.finish, "timings": {}, "usage": {"prompt_tokens": 10, "completion_tokens": n, "total_tokens": 10 + n}}


def client(b):
    from fastapi.testclient import TestClient
    spec = importlib.util.spec_from_file_location("atse_server_tools_test", os.path.join(SRV, "server.py"))
    srv = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(srv)
    return TestClient(srv.build_app(b))


def events(r):
    lines = [x[6:] for x in r.text.split("\n\n") if x.startswith("data: ")]
    assert lines[-1] == "[DONE]"
    return [json.loads(x) for x in lines[:-1]]


CHAT = {"messages": [{"role": "user", "content": "q"}]}


def test_call_over_http():
    c = client(Backend("Look:\n" + written("weather", city="Paris")))
    d = c.post("/v1/chat/completions", json={**CHAT, "tools": TOOLS}).json()["choices"][0]
    assert d["finish_reason"] == "tool_calls" and d["message"]["content"] == "Look:"
    assert json.loads(d["message"]["tool_calls"][0]["function"]["arguments"]) == {"city": "Paris"}
    ev = [e["choices"][0] for e in events(c.post("/v1/chat/completions", json={**CHAT, "tools": TOOLS, "stream": True}))]
    assert "".join(e["delta"].get("content") or "" for e in ev) == "Look:" and ev[-1]["finish_reason"] == "tool_calls"
    call, = [t for e in ev for t in e["delta"].get("tool_calls", [])]
    assert call["index"] == 0 and call["id"].startswith("call_") and call["function"]["name"] == "weather"


@pytest.mark.parametrize("stream", [False, True])
def test_forced_call(stream):
    c = client(Backend('{"name": "stop", "arguments": {}}'))
    r = c.post("/v1/chat/completions", json={**CHAT, "tools": TOOLS, "tool_choice": "required", "stream": stream})
    if stream:
        ev = [e["choices"][0] for e in events(r)]
        assert [t["function"]["name"] for e in ev for t in e["delta"].get("tool_calls", [])] == ["stop"]
        assert not any(e["delta"].get("content") for e in ev)
    else:
        assert r.json()["choices"][0]["message"]["tool_calls"][0]["function"] == {"name": "stop", "arguments": "{}"}


def test_text_is_unchanged_without_tools():
    text = written("weather", city="Paris")
    c = client(Backend(text))
    assert c.post("/v1/chat/completions", json=CHAT).json()["choices"][0]["message"] == {"role": "assistant", "content": text}


def test_several_answers():
    b = Backend("hello")
    c = client(b)
    d = c.post("/v1/chat/completions", json={**CHAT, "n": 3}).json()
    assert [x["index"] for x in d["choices"]] == [0, 1, 2] and len(set(b.seeds)) == 3
    assert d["usage"] == {"prompt_tokens": 10, "completion_tokens": 15, "total_tokens": 25}
    ev = events(c.post("/v1/chat/completions", json={**CHAT, "n": 2, "stream": True, "stream_options": {"include_usage": True}}))
    for i in (0, 1):
        assert "".join(e["choices"][0]["delta"].get("content") or "" for e in ev[:-1] if e["choices"][0]["index"] == i) == "hello"
    assert ev[-1]["choices"] == [] and ev[-1]["usage"]["completion_tokens"] == 10
    assert c.post("/v1/chat/completions", json={**CHAT, "n": 0}).status_code == 400


def test_text_completion():
    c = client(Backend(" Paris"))
    d = c.post("/v1/completions", json={"prompt": "The capital is"}).json()
    assert d["object"] == "text_completion" and d["choices"][0]["text"] == " Paris"
    assert "".join(e["choices"][0]["text"] for e in events(c.post("/v1/completions", json={"prompt": "x", "stream": True}))) == " Paris"


def test_refusals_have_the_usual_form():
    c = client(Backend("x"))
    assert c.get("/v1/models/m").json()["id"] == "m"
    for r, code in ((c.get("/v1/models/other"), 404), (c.get("/nowhere"), 404), (c.post("/v1/embeddings", json={}), 400),
                    (c.post("/v1/chat/completions", json={"prompt": "x"}), 400), (c.post("/v1/completions", json=CHAT), 400),
                    (c.post("/v1/chat/completions", json=[1]), 400)):
        assert r.status_code == code and r.json()["error"]["message"]


# ---- /v1/responses ----
def named(r):
    out = []
    for block in r.text.strip().split("\n\n"):
        name, data = block.split("\n")
        d = json.loads(data[6:])
        assert name == "event: " + d["type"] and d["sequence_number"] == len(out)
        out.append(d)
    return out


def test_responses_text_and_call():
    b = Backend("Look:\n" + written("weather", city="Paris"))
    c = client(b)
    ask = {"input": "q", "instructions": "be kind", "max_output_tokens": 50, "tools": [{**TOOLS[0]["function"], "type": "function"}]}
    d = c.post("/v1/responses", json=ask).json()
    assert b.seen["messages"] == [{"role": "system", "content": "be kind"}, {"role": "user", "content": "q"}] and b.seen["max_tokens"] == 50
    assert [o["type"] for o in d["output"]] == ["message", "function_call"] and d["status"] == "completed"
    assert d["output"][0]["content"][0]["text"] == "Look:" and json.loads(d["output"][1]["arguments"]) == {"city": "Paris"}
    ev = named(c.post("/v1/responses", json={**ask, "stream": True}))
    assert ev[0]["type"] == "response.created" and ev[-1]["type"] == "response.completed"
    assert "".join(e["delta"] for e in ev if e["type"] == "response.output_text.delta") == "Look:"
    end = ev[-1]["response"]
    assert [(o["type"], o.get("name")) for o in end["output"]] == [("message", None), ("function_call", "weather")]
    assert [e["item"] for e in ev if e["type"] == "response.output_item.done"] == end["output"] and end["usage"]["input_tokens"] == 10
    more = ask["input"], *d["output"], {"type": "function_call_output", "call_id": d["output"][1]["call_id"], "output": "rain"}
    c.post("/v1/responses", json={"input": [{"role": "user", "content": [{"type": "input_text", "text": more[0]}]}, *more[1:]]})
    seen = b.seen["messages"]
    assert [m["role"] for m in seen] == ["user", "assistant", "tool"] and seen[1]["tool_calls"][0]["function"]["name"] == "weather"


def test_responses_cut_off_empty_and_refused():
    c = client(Backend("half an ans", "length"))
    assert c.post("/v1/responses", json={"input": "q"}).json()["incomplete_details"] == {"reason": "max_output_tokens"}
    assert named(c.post("/v1/responses", json={"input": "q", "stream": True}))[-1]["type"] == "response.incomplete"
    assert client(Backend("")).post("/v1/responses", json={"input": "q"}).json()["output"][0]["content"][0]["text"] == ""
    assert named(client(Backend("")).post("/v1/responses", json={"input": "q", "stream": True}))[-1]["response"]["output"][0]["type"] == "message"
    for bad in ({}, {"input": "q", "previous_response_id": "resp_1"}, {"input": [{"type": "computer_call"}]}, {"input": "q", "tools": [{"type": "web_search"}]},
                {"input": "q", "text": "json"}, [1]):
        assert c.post("/v1/responses", json=bad).status_code == 400
