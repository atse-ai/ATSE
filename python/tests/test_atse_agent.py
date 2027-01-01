"""`atse agent` without a model: a small server plays the model. No GPU, no network. Every command run here is harmless."""
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from atse_local.agent import tools as T
from atse_local.agent.cli import Terminal
from atse_local.agent.client import Client, ModelError
from atse_local.agent.helpers import helper_tool
from atse_local.agent.loop import NOTE_HEAD, Agent, Events
from atse_local.agent.tools import EDIT, READ, Folder, ToolError, planned, run_command


def call(name, **args):
    return {"name": name, "arguments": json.dumps(args)}


class Model:
    """`answer(request)` -> text, a call, or a list of calls; an int = that HTTP error."""

    def __init__(self, answer, places=1, context=8192):
        self.answer, self.seen, self.now, self.most, lock = answer, [], 0, 0, threading.Lock()
        me = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _json(self, code, d):
                b = json.dumps(d).encode()
                self.send_response(code)
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)

            def do_GET(self):
                self._json(200, {"total_slots": places} if self.path == "/props" else {"data": [{"id": "tiny", "meta": {"n_ctx": context}}]})

            def do_POST(self):
                req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                with lock:
                    me.seen.append(req)
                    me.now += 1
                    me.most = max(me.most, me.now)
                a = me.answer(req)
                with lock:
                    me.now -= 1
                if isinstance(a, int):
                    return self._json(a, {"error": {"message": "exceeds the available context size" if a == 400 else "busy"}})
                self.send_response(200)
                self.end_headers()
                calls = [a] if isinstance(a, dict) else a if isinstance(a, list) else []
                deltas = [{"content": a[i:i + 5]} for i in range(0, len(a), 5)] if isinstance(a, str) else \
                    [{"tool_calls": [{"index": i, "id": f"c{len(me.seen)}_{i}", "function": c}]} for i, c in enumerate(calls)]
                for d in deltas:
                    self.wfile.write(f"data: {json.dumps({'choices': [{'delta': d}]})}\n\n".encode())
                end = {"choices": [{"delta": {}, "finish_reason": "tool_calls" if calls else "stop"}],
                       "usage": {"prompt_tokens": len(json.dumps(req)) // 3}}
                self.wfile.write(f"data: {json.dumps(end)}\n\ndata: [DONE]\n\n".encode())

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.client = Client(f"http://127.0.0.1:{self.server.server_port}/v1")
        self.client.look()


@pytest.fixture
def model():
    made = []

    def make(*a, **k):
        made.append(Model(*a, **k))
        return made[-1]
    yield make
    for m in made:
        m.server.shutdown()


def script(*steps):
    """The model's answers in order; then "done"."""
    left = list(steps)
    return lambda req: left.pop(0) if left else "done"


def results(agent):
    return [m["content"] for m in agent.messages if m["role"] == "tool"]


YES = Events(allow=lambda t, a: True)


# ---- tools
def test_nothing_outside_the_folder(tmp_path):
    (tmp_path / "secret.txt").write_text("s")
    root = tmp_path / "work"
    root.mkdir()
    f = Folder(root)
    for p in ("../secret.txt", str(tmp_path / "secret.txt"), "a/../../secret.txt", "~/x", "..", "\\\\server\\share\\x", "//server/x",
              "/etc/passwd", "x\0y"):
        with pytest.raises(ToolError):
            f.path(p)
    try:
        os.symlink(tmp_path, root / "link", target_is_directory=True)
    except OSError:
        pytest.skip("no right to make links here")
    with pytest.raises(ToolError):
        f.path("link/secret.txt")
    assert "secret" not in READ[2].run(f, text="s", path=".")


@pytest.mark.skipif(os.name != "nt", reason="names of Windows")
def test_windows_names(tmp_path):
    for p in ("a.txt:hidden", "NUL", "sub/con.txt", "x:y/z"):
        with pytest.raises(ToolError):
            Folder(tmp_path).path(p)


def test_change_and_undo_byte_for_byte(tmp_path):
    a, new = tmp_path / "a.txt", tmp_path / "sub" / "new.txt"
    a.write_bytes("one\r\ntwo\r\nañ\r\n".encode())
    before = a.read_bytes()
    f = Folder(tmp_path)
    edit, write = (t.run for t in EDIT)
    with pytest.raises(ToolError, match="read"):
        edit(f, path="a.txt", old_text="one", new_text="1")
    READ[3].run(f, path="a.txt")
    edit(f, path="a.txt", old_text="one\ntwo", new_text="1\n2")
    assert a.read_bytes() == "1\r\n2\r\nañ\r\n".encode()                # Windows line ends stay
    write(f, path="sub/new.txt", content="x\n")
    assert new.read_bytes() == b"x\n"
    for wrong in ({"old_text": "nope", "new_text": "x"}, {"old_text": "\r\n", "new_text": "x"}, {"old_text": "", "new_text": "x"}):
        with pytest.raises(ToolError):
            edit(f, path="a.txt", **wrong)
    assert not f.changes.edited_since()
    a.write_bytes(b"by hand")
    assert f.changes.edited_since() == [a.resolve()]
    f.changes.undo()
    assert a.read_bytes() == before and not new.exists()


def test_reading(tmp_path):
    (tmp_path / "bin").write_bytes(b"\0\1")
    (tmp_path / "t.py").write_text("a\nb = 1\nc\n")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "x.py").write_text("b = 1")
    f = Folder(tmp_path)
    with pytest.raises(ToolError, match="not a text"):
        READ[3].run(f, path="bin")
    assert READ[3].run(f, path="t.py", first_line=2, lines=1) == "    2\tb = 1\n[lines 2-2 of 3]"
    assert READ[2].run(f, text="b =") == "t.py:2: b = 1"
    assert READ[2].run(f, text="b = (") == "nothing found"               # not a regular expression: plain text
    assert READ[1].run(f, pattern="**/*.py") == "t.py"
    assert planned(f, "write_file", {"path": "n", "content": "x"})[1:] == ("", "x")


def test_commands(tmp_path):
    f = Folder(tmp_path)
    assert run_command(f, "echo hello").endswith("hello\n[exit code 0]")
    began = time.monotonic()
    assert "ended after 1 s" in run_command(f, f'& "{sys.executable}" -c "import time; time.sleep(30)"' if os.name == "nt" else "sleep 30", 1)
    assert time.monotonic() - began < 15


def test_the_filter_for_commands():
    """Reads texts only: `forbidden` runs nothing, and no text here is ever given to `run_command`."""
    for c in ("rm -rf /", "rm -rf ~", "Remove-Item C:\\ -Recurse -Force", "rmdir /s /q C:\\", "format d:"):
        assert T.forbidden(c), c
    for c in ("rm -rf build", "rm -r ./out", "Remove-Item build -Recurse", "python -m pytest", "git status", "npm run format"):
        assert not T.forbidden(c), c


def test_a_forbidden_command_is_not_started(tmp_path, monkeypatch):
    monkeypatch.setattr(T, "forbidden", lambda c: True)
    monkeypatch.setattr(T.subprocess, "Popen", lambda *a, **k: pytest.fail("it was started"))
    with pytest.raises(ToolError, match="never"):
        run_command(Folder(tmp_path), "echo hello")


# ---- the loop
def test_a_whole_job(tmp_path, model):
    (tmp_path / "a.txt").write_text("colour")
    m = model(script(call("read_file", path="a.txt"), call("edit_file", path="a.txt", old_text="colour", new_text="color"), "I changed it."))
    a = Agent(m.client, Folder(tmp_path), READ + EDIT, YES)
    r = a.run("american spelling")
    assert (r.text, r.ended, r.steps) == ("I changed it.", "done", 3) and (tmp_path / "a.txt").read_text() == "color"
    ids = [c["id"] for x in a.messages for c in x.get("tool_calls") or []]
    assert ids == [x["tool_call_id"] for x in a.messages if x["role"] == "tool"]


def test_refused_and_wrong_calls(tmp_path, model):
    m = model(script(call("write_file", path="x", content="1"), call("nothing"), {"name": "read_file", "arguments": "{broken"},
                     call("read_file"), call("read_file", path="x", foo=1), [call("list_files"), call("list_files", path="no")]))
    a = Agent(m.client, Folder(tmp_path), READ + EDIT, Events(allow=lambda t, x: "use another name"))
    assert a.run("go").text == "done" and not (tmp_path / "x").exists()
    parts = ("use another name", "no tool nothing", "not a JSON object", "'path' is missing", "no 'foo'", "(empty)", "not a folder")
    got = results(a)
    assert len(got) == len(parts)
    for text, part in zip(got, parts):
        assert part in text
    for x in a.messages:                                                  # what the server gets back must be valid
        for c in x.get("tool_calls") or []:
            json.loads(c["function"]["arguments"])


def test_going_in_circles_ends(tmp_path, model):
    m = model(lambda q: "I am stuck." if "tools are off" in str(q["messages"][-1]["content"]) else call("list_files"))
    r = Agent(m.client, Folder(tmp_path), READ).run("go")
    assert (r.ended, r.text, r.steps) == ("repeats", "I am stuck.", 5)
    n = iter(range(99))
    m = model(lambda q: "so far" if "All steps" in str(q["messages"][-1]["content"]) else call("list_files", path=f"x{next(n)}"))
    r = Agent(m.client, Folder(tmp_path), READ, steps=4).run("go")
    assert (r.ended, r.text) == ("steps", "so far")


def test_empty_and_cut_off_answers(tmp_path, model):
    m = model(script("", "<tool_call>\n<function=write_file", "fine"))
    a = Agent(m.client, Folder(tmp_path), READ)
    assert a.run("go").text == "fine"
    assert "empty" in a.messages[2]["content"] and "cut off" in a.messages[4]["content"]


def test_the_history_fits_the_context(tmp_path, model):
    for i in range(12):
        (tmp_path / f"{i}.txt").write_text(f"file {i} " + "word " * 1500)
    left = iter(range(12))

    def answer(q):
        if "tools" not in q:
            return "GOAL: read all. DONE: some files."
        i = next(left, None)
        return "all read" if i is None else call("read_file", path=f"{i}.txt")

    m = model(answer, context=8192)
    a = Agent(m.client, Folder(tmp_path), READ)
    r = a.run("Read every file. NEVER write.")
    assert (r.text, r.ended) == ("all read", "done")
    assert a.messages[0]["content"].startswith(NOTE_HEAD) and "NEVER write." in a.messages[0]["content"]
    assert max(len(json.dumps(q)) // 3 + q["max_tokens"] for q in m.seen) < 8192 * 1.1
    known = set()                                                         # every result still has its call
    for x in a.messages:
        known |= {c["id"] for c in x.get("tool_calls") or []}
        assert x["role"] != "tool" or x["tool_call_id"] in known


def test_too_long_and_busy(tmp_path, model):
    m = model(script(400, 503, "ok"))
    assert Agent(m.client, Folder(tmp_path), READ).run("go").text == "ok"
    m = model(lambda q: 500)
    assert Agent(m.client, Folder(tmp_path), READ).run("go").ended == "error"
    with pytest.raises(ModelError):
        Client("http://127.0.0.1:9/v1").look()


def test_stop(tmp_path, model):
    a = None

    def answer(q):
        a.stop.set()
        return [call("list_files"), call("find_files", pattern="*")]

    m = model(answer)
    a = Agent(m.client, Folder(tmp_path), READ)
    assert a.run("go").ended == "stopped"
    a.stop.clear()
    m.answer = lambda q: "again"
    assert a.run("go on").text == "again"


# ---- helpers
def test_helpers_work_at_the_same_time_and_only_read(tmp_path, model):
    for n in "abc":
        (tmp_path / f"{n}.txt").write_text(f"value {n}")

    def answer(q):
        ms, tools = q["messages"], {t["function"]["name"] for t in q["tools"]}
        if "ask_helpers" in tools:
            return "all known" if ms[-1]["role"] == "tool" else call("ask_helpers", parts=[{"title": n, "task": f"read {n}.txt"} for n in "abc"])
        if tools != {"list_files", "find_files", "search", "read_file"}:
            return "WRONG TOOLS"
        time.sleep(0.2)
        return "found: " + ms[-1]["content"] if ms[-1]["role"] == "tool" else call("read_file", path=ms[1]["content"].split()[1])

    m, seen = model(answer, places=3), []
    a = Agent(m.client, Folder(tmp_path), READ + EDIT + [helper_tool(m.client, lambda *x: seen.append(x))], YES)
    assert a.run("read them all").text == "all known" and m.most == 3
    text = results(a)[0]
    assert text.index("value a") < text.index("value b") < text.index("value c")
    assert (1, "a", "done") in seen and not a.folder.read             # the main agent has not read them itself
    for wrong in ([], "x", [{"title": "a"}], [{"task": "x"}] * 7):
        with pytest.raises(ToolError):
            helper_tool(m.client).run(a.folder, parts=wrong)


def test_a_failing_helper_does_not_end_the_others(tmp_path, model):
    m = model(lambda q: 500 if "bad" in q["messages"][1]["content"] else "fine", places=2)
    text = helper_tool(m.client).run(Folder(tmp_path), parts=[{"title": "one", "task": "bad"}, {"title": "two", "task": "good"}])
    assert "not finished" in text and "fine" in text


# ---- the terminal
def test_terminal_asks_and_undoes(tmp_path, model, capsys, monkeypatch):
    m = model(script([call("write_file", path="n.txt", content="new\n"), call("run_command", command="echo hi")], "made it"))
    t = Terminal(m.client, Folder(tmp_path), helpers=2, read_only=False, allow_edits=False, ask=True)
    asked = iter(["y", "use the other test"])
    monkeypatch.setattr("builtins.input", lambda q: next(asked))
    assert t.job("make it").text == "made it" and (tmp_path / "n.txt").exists()
    assert "use the other test" in results(t.agent)[1]
    t.undo()
    assert not (tmp_path / "n.txt").exists() and "+new" in capsys.readouterr().out


def test_read_only_has_no_other_tools(tmp_path, model):
    t = Terminal(model(script()).client, Folder(tmp_path), helpers=0, read_only=True, allow_edits=False, ask=False)
    assert set(t.agent.tools) == {"list_files", "find_files", "search", "read_file"}


def test_a_long_file_is_shown_from_the_start_in_whole_lines():
    from atse_local.agent.loop import first_lines
    text = "\n".join(f"{i:5}\tline {i}" for i in range(1, 501))
    part = first_lines(text, 2000)
    assert len(part) <= 2000 and part.startswith("    1\tline 1\n")
    shown, end = part.rsplit("\n", 1)
    last = int(shown.rsplit("\n", 1)[-1].split("\t")[0])
    assert end.endswith(f"first_line={last + 1}]") and shown.endswith(f"line {last}")
    assert first_lines(text, 10**6) == text


def test_many_large_reads_at_once_never_overflow_and_the_note_sees_their_text(tmp_path, model):
    for n in "abcde":
        (tmp_path / f"{n}.txt").write_text("\n".join(f"{n} line {i} " + "x" * 60 for i in range(200)) + f"\nend of {n}\n")
    notes = []

    def answer(req):
        ms = req["messages"]
        if not req.get("tools"):
            notes.append(ms[-1]["content"])
            return "LEARNED: what the files hold"
        asked = sum(NOTE_HEAD in (m.get("content") or "") for m in ms)
        if not asked and ms[-1]["role"] == "user":
            return [call("read_file", path=f"{n}.txt") for n in "abcde"]
        return "done" if asked else call("read_file", path="e.txt")

    m = model(answer)
    r = Agent(m.client, Folder(tmp_path), READ).run("read them all")
    assert r.text == "done" and notes
    assert "a line 20 " in notes[0]                                        # the text itself, not a scrap of it
    assert all(len(json.dumps(q)) // 3 < 8192 for q in m.seen)


def test_an_error_as_plain_text_in_the_stream(monkeypatch):
    import io
    from atse_local.agent import client as C
    class R(io.BytesIO):
        status = 200
    class Conn:
        def __init__(self, *a, **k): pass
        def request(self, *a, **k): pass
        def getresponse(self): return R(b'data: {"error": "out of memory"}\n\n')
        def close(self): pass
        sock = None
    monkeypatch.setattr(C.http.client, "HTTPConnection", Conn)
    with pytest.raises(ModelError, match="out of memory"):
        Client("http://127.0.0.1:1/v1").chat([{"role": "user", "content": "x"}])
