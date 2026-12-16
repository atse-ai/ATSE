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

from test_atse_local import _Range, server  # noqa: F401 - fixtures


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("ATSE_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("ATSE_MODELS_DIR", raising=False)     # 0.1.5 folders: the user's own settings stay out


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
    assert any(m["ref"] == "qwen3-8b:b4" for m in c["models"]) and "quants" not in c
    assert call(port, "POST", "/api/pull", {"ref": "qwen3-8b:b4"}, token=a.token)[0] == 400      # not published
    assert call(port, "POST", "/api/convert", {"model": "x", "quant": "int4"}, token=a.token)[0] == 404  # 0.1.5: no convert
    assert call(port, "POST", "/api/quants", {"model": "x"}, token=a.token)[0] == 404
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


def test_pull_job_route_and_version(app, server, tmp_path, monkeypatch):  # noqa: F811
    """0.1.5: the desktop app downloads like `atse pull`: the MoE routing statistics too, and a file that needs a
    newer engine is refused before anything is downloaded."""
    a, port = app
    url, data = server
    monkeypatch.setenv("HF_ENDPOINT", url)
    sha = hashlib.sha256(data).hexdigest()
    cp = tmp_path / "cat.json"
    cp.write_text(json.dumps({"models": [{"name": "moe", "title": "MoE", "quants": {
        "q": {"repo": "o/m", "file": "m.atse", "sha256": sha, "bytes": len(data),
              "route": {"file": "m.route.json", "sha256": sha, "bytes": len(data)}},
        "new": {"repo": "o/m", "file": "n.atse", "sha256": sha, "bytes": len(data), "min_atse": "99.0.0"}}}]}))
    a.catalog_source = str(cp)
    st, j = call(port, "POST", "/api/pull", {"ref": "moe:q"}, token=a.token)
    assert st == 200
    assert wait_job(port, a.token, j["id"])["status"] == "done"
    path = store.resolve("moe:q")
    assert open(os.path.join(os.path.dirname(path), "route.json"), "rb").read() == data
    st, err = call(port, "POST", "/api/pull", {"ref": "moe:new"}, token=a.token)
    assert st == 400 and "99.0.0" in json.dumps(err)
    assert not any(m["quant"] == "new" for m in store.installed())


def test_settings_api(app, tmp_path):
    """0.1.5: the desktop app's Storage settings: show and change the models folder, move the models."""
    a, port = app
    st, j = call(port, "GET", "/api/settings", token=a.token)
    assert st == 200 and j["models_dir"] == store.default_models_dir()
    st, j = call(port, "POST", "/api/settings", {"models_dir": str(tmp_path / "m")}, token=a.token)
    assert st == 200 and j["models_dir"] == str(tmp_path / "m") and any(r[0] == "models folder" for r in j["rows"])
    st, j = call(port, "POST", "/api/settings", {"models_dir": ""}, token=a.token)       # empty = the default
    assert st == 200 and j["models_dir"] == store.default_models_dir()
    st, j = call(port, "POST", "/api/move-models", {"folder": ""}, token=a.token)
    assert st == 400
    st, j = call(port, "POST", "/api/move-models", {"folder": str(tmp_path / "moved")}, token=a.token)
    assert st == 200 and wait_job(port, a.token, j["id"])["status"] == "done"
    assert call(port, "GET", "/api/settings", token=a.token)[1]["models_dir"] == str(tmp_path / "moved")


FAKE = textwrap.dedent('''
    import http.server, json, socketserver, sys
    class S(http.server.HTTPServer):
        def server_bind(self):          # no reverse-DNS lookup at start (socket.getfqdn: slow on macOS)
            socketserver.TCPServer.server_bind(self)
            self.server_name, self.server_port = "127.0.0.1", self.server_address[1]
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
    print("fake model server on", sys.argv[1], flush=True)
    S(("127.0.0.1", int(sys.argv[1])), H).serve_forever()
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
    end = time.time() + 60                       # CI machines (macOS runners) can be slow to start Python
    while True:
        status = a.serve_status()
        if status.get("ready"):
            break
        # stopped, or still not answering: say why (exit code and the server's own output, from its log)
        assert status.get("running") and time.time() < end, \
            f"fake server did not start: {status}\n{S.tail(S.server_log_path())}"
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
