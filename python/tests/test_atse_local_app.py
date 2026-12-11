"""atse-local app: JSON API, token / host checks, jobs, model-server start/stop and chat streaming (a fake
OpenAI-style server stands in for the engine). CPU only."""
from __future__ import annotations

import hashlib
import http.client
import json
import os
import sys
import textwrap
import time

import pytest

from atse_local import store
from atse_local.app import server as S

from test_atse_local import _Range, _tiny_hf, server  # noqa: F401 - fixtures


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("ATSE_HOME", str(tmp_path / "home"))


@pytest.fixture()
def app(tmp_path):
    a = S.App(serve_port=S.free_port())
    srv = S.make_server(a, 0)
    import threading
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield a, srv.server_address[1]
    a.stop_serve()
    srv.shutdown()


def call(port, method, path, body=None, token=None, host=None, raw=False):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    h = {"Content-Type": "application/json"}
    if token:
        h["X-ATSE-Token"] = token
    if host:
        h["Host"] = host
    c.request(method, path, body=json.dumps(body) if body is not None else None, headers=h)
    r = c.getresponse()
    data = r.read()
    return r.status, (data if raw else json.loads(data or b"null"))


def wait_job(port, token, jid, t=60):
    end = time.time() + t
    while time.time() < end:
        jobs = call(port, "GET", "/api/jobs", token=token)[1]["jobs"]
        j = next(x for x in jobs if x["id"] == jid)
        if j["status"] != "running":
            return j
        time.sleep(0.1)
    raise AssertionError("job did not finish")


def test_page_and_auth(app):
    a, port = app
    st, page = call(port, "GET", "/", raw=True)
    assert st == 200 and a.token.encode() in page and b"__ATSE_TOKEN__" not in page
    assert call(port, "GET", "/api/installed")[0] == 403                          # no token
    assert call(port, "GET", "/api/installed", token="wrong")[0] == 403
    assert call(port, "GET", "/api/installed", token=a.token, host="evil.example:80")[0] == 403   # DNS rebinding
    assert call(port, "GET", "/", host="evil.example")[0] == 403
    st, d = call(port, "GET", "/api/doctor", token=a.token)
    assert st == 200 and "run_on" in d and "models_dir" in d
    st, c = call(port, "GET", "/api/catalog", token=a.token)
    assert any(m["ref"] == "qwen3-8b:b4" for m in c["models"]) and "int4-g64" in c["quants"]
    assert call(port, "POST", "/api/pull", {"ref": "qwen3-8b:b4"}, token=a.token)[0] == 400      # not published
    assert call(port, "POST", "/api/convert", {"model": "x", "quant": "nope"}, token=a.token)[0] == 400
    assert call(port, "POST", "/api/chat", {"messages": []}, token=a.token)[0] == 409        # nothing loaded


def test_pull_job(app, server, tmp_path, monkeypatch):  # noqa: F811
    a, port = app
    url, data = server
    monkeypatch.setenv("HF_ENDPOINT", url)
    cp = tmp_path / "cat.json"
    cp.write_text(json.dumps({"models": [{"name": "tiny", "title": "Tiny", "quants": {"q4": {
        "repo": "o/t", "file": "t.atse", "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}}}]}))
    a.catalog_source = str(cp)
    st, j = call(port, "POST", "/api/pull", {"ref": "tiny:q4"}, token=a.token)
    assert st == 200
    j = wait_job(port, a.token, j["id"])
    assert j["status"] == "done", j
    assert [m["name"] for m in call(port, "GET", "/api/installed", token=a.token)[1]["models"]] == ["tiny"]
    assert call(port, "POST", "/api/rm", {"ref": "tiny"}, token=a.token)[1]["removed"] == ["tiny:q4"]


def test_quants_and_convert_job(app, tmp_path):
    a, port = app
    src = _tiny_hf(tmp_path / "hf")
    st, q = call(port, "POST", "/api/quants", {"model": src}, token=a.token)
    assert st == 200 and q["recommended"] in [r["quant"] for r in q["rows"]]
    st, j = call(port, "POST", "/api/convert", {"model": src, "quant": "int4-g64", "name": "tiny"}, token=a.token)
    j = wait_job(port, a.token, j["id"])
    assert j["status"] == "done", j
    assert store.resolve("tiny:int4-g64")


FAKE = textwrap.dedent('''
    import http.server, json, sys
    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def do_GET(self):
            self.send_response(200); self.send_header("Content-Length", "2"); self.end_headers(); self.wfile.write(b"{}")
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            last = body["messages"][-1]["content"]
            self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
            for piece in ["echo: ", last]:
                d = {"choices": [{"delta": {"content": piece}}]}
                self.wfile.write(("data: " + json.dumps(d) + "\\n\\n").encode()); self.wfile.flush()
            self.wfile.write(b"data: [DONE]\\n\\n")
    http.server.HTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()
''')


def test_serve_and_chat_stream(app, tmp_path):
    a, port = app
    p = store.model_path("tiny", "q4")
    os.makedirs(os.path.dirname(p))
    open(p, "wb").write(b"x")
    store.write_meta("tiny", "q4", {"kind": "test"})
    fake = tmp_path / "fake_server.py"
    fake.write_text(FAKE)
    st = a.serve("tiny:q4", command=[sys.executable, str(fake), str(a.serve_port)])
    assert st["running"]
    end = time.time() + 20
    while not a.serve_status().get("ready"):
        assert time.time() < end, "fake server did not start"
        time.sleep(0.1)
    st, raw = call(port, "POST", "/api/chat", {"messages": [{"role": "user", "content": "hola"}]}, token=a.token,
                   raw=True)
    assert st == 200
    text = "".join(json.loads(l[5:])["choices"][0]["delta"]["content"] for l in raw.decode().splitlines()
                   if l.startswith("data:") and "[DONE]" not in l)
    assert text == "echo: hola"
    assert call(port, "POST", "/api/serve/stop", {}, token=a.token)[1] == {"running": False}
    assert not a.serve_status()["running"]


def test_static_fonts(app):
    a, port = app
    st, data = call(port, "GET", "/static/inter.woff2", raw=True)
    assert st == 200 and data[:4] == b"wOF2"
    assert call(port, "GET", "/static/../server.py", raw=True)[0] == 404
    assert call(port, "GET", "/static/sg.woff2", host="evil.example", raw=True)[0] == 404
