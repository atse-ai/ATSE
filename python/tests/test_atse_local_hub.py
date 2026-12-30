"""12-18: `atse pull <user>/<repo>` for any Hugging Face repo with ATSE files, and atse:// links. CPU only; the Hub is
a local HTTP server ($HF_ENDPOINT) that answers the model-info API and file downloads."""
from __future__ import annotations

import hashlib
import http.server
import json
import os
import threading
import urllib.parse

import pytest

from atse_local import cli, deeplink, hub, pull, store
from atse_local import catalog as K


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("ATSE_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("ATSE_MODELS_DIR", raising=False)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    return tmp_path / "home"


class FakeHub(http.server.BaseHTTPRequestHandler):
    repos: dict[str, dict[str, bytes]] = {}
    commit = "c0ffee" * 6 + "abcd"
    seen: list[str] = []

    def do_GET(self):  # noqa: N802
        FakeHub.seen.append(self.path)
        u = urllib.parse.urlsplit(self.path)
        parts = u.path.strip("/").split("/")
        if parts[:2] == ["api", "models"]:
            repo = "/".join(parts[2:4])
            files = self.repos.get(repo.lower())
            if files is None:
                return self._send(404, b"{}")
            sib = []
            for name, data in files.items():
                s = {"rfilename": name, "size": len(data)}
                if not name.endswith(".json") or name.endswith(".route.json"):
                    s["lfs"] = {"sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}
                sib.append(s)
            return self._send(200, json.dumps({"id": repo, "sha": self.commit, "siblings": sib}).encode())
        # /<user>/<repo>/resolve/<rev>/<file>
        repo, rest = "/".join(parts[:2]), parts[2:]
        files = self.repos.get(repo.lower())
        if files is None or rest[:1] != ["resolve"]:
            return self._send(404, b"")
        name = urllib.parse.unquote("/".join(rest[2:]))
        if name not in files:
            return self._send(404, b"")
        self._send(200, files[name])

    def _send(self, code, body):
        self.send_response(code)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


@pytest.fixture()
def fakehub(monkeypatch):
    from atse_local.app.server import LocalHTTPServer
    FakeHub.repos, FakeHub.seen = {}, []
    srv = LocalHTTPServer(("127.0.0.1", 0), FakeHub)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setenv("HF_ENDPOINT", f"http://127.0.0.1:{srv.server_address[1]}")
    yield FakeHub
    srv.shutdown()


def _cat(tmp_path, models=()) -> str:
    p = tmp_path / "cat.json"
    p.write_text(json.dumps({"models": list(models)}))
    return str(p)


def test_parse_repo_forms():
    assert hub.parse_repo("Someone/Qwen3-8B-ATSE") == ("Someone/Qwen3-8B-ATSE", None)
    assert hub.parse_repo("someone/qwen3-8b-atse:INT4") == ("someone/qwen3-8b-atse", "int4")
    for link in ("https://huggingface.co/someone/m", "hf.co/someone/m/", "huggingface.co/someone/m/tree/main",
                 "https://www.huggingface.co/someone/m"):
        assert hub.parse_repo(link) == ("someone/m", None), link
    for not_repo in ("qwen3-8b", "qwen3-8b:b4", "https://example.com/a/b", "ftp://hf.co/a/b", "a/b/c", "../a/b"):
        assert hub.parse_repo(not_repo) is None, not_repo
    for bad in ("someone/m:..", "someone/m:"):
        with pytest.raises(ValueError):
            hub.parse_repo(bad)
    assert hub.local_name("Some.User/My_Repo") == "some.user--my_repo"
    long = hub.local_name("u" * 90 + "/" + "r" * 90)
    assert len(long) <= 64 and store.NAME.match(long)


def test_quants_from_file_list():
    f = lambda n: {"bytes": n, "sha256": "ab" * 32}  # noqa: E731
    q = hub.quants_from_files("someone/qwen3-8b-atse", {
        "qwen3-8b-int4.atse": f(4), "qwen3-8b-int8.atse": f(8), "qwen3-8b-int4.route.json": f(1),
        "model-00001-of-00002.atse": f(50), "model-00002-of-00002.atse": f(50), "model.atse.index.json": f(1),
        "README.md": f(1), "sub/extra.atse": f(3), "orphan-00001-of-00003.atse": f(9)})
    assert set(q) == {"int4", "int8", "full", "sub-extra"}
    assert q["int4"]["route"]["file"] == "qwen3-8b-int4.route.json" and "route" not in q["int8"]
    assert q["full"]["file"] == "model.atse.index.json" and len(q["full"]["shards"]) == 2 and q["full"]["bytes"] == 101


def test_pick_by_size_never_the_full_copy():
    m = {"quants": {"small": {"bytes": 2 << 30}, "big": {"bytes": 9 << 30},
                    "full": {"bytes": 70 << 30, "shards": [{}]}}}
    assert hub.pick(m, 16384, 32768) == ("big", True)
    assert hub.pick(m, 6144, 32768) == ("small", True)
    assert hub.pick(m, 1024, 32768) == ("small", False)
    assert hub.pick(m, None, None) == ("small", False)


def test_pull_any_repo_then_run_and_rm_by_repo_id(tmp_path, fakehub, capsys):
    a, b, route = os.urandom(5000), os.urandom(9000), b'{"layers": []}'
    fakehub.repos["someone/tiny-atse"] = {"tiny-q4.atse": a, "tiny-q8.atse": b, "tiny-q4.route.json": route,
                                          "README.md": b"# card"}
    cat = _cat(tmp_path)
    assert cli.main(["pull", "Someone/tiny-atse:q4", "--catalog", cat]) == 0
    out = capsys.readouterr().out
    assert "files in Someone/tiny-atse" in out and "ready: atse run Someone/tiny-atse:q4" in out
    [m] = store.installed()
    assert (m["name"], m["quant"], m["kind"], m["repo"]) == ("someone--tiny-atse", "q4", "hub", "Someone/tiny-atse")
    assert m["revision"] == fakehub.commit                       # every file from one commit
    assert open(m["path"], "rb").read() == a
    assert open(os.path.join(os.path.dirname(m["path"]), "route.json"), "rb").read() == route
    assert any(f"/resolve/{fakehub.commit}/tiny-q4.atse" in p for p in fakehub.seen)
    # found again by the repo id (any case, link form), by the local name, and removed by the repo id
    for ref in ("someone/tiny-atse", "https://huggingface.co/Someone/tiny-atse", "someone--tiny-atse:q4"):
        assert store.resolve(ref) == m["path"], ref
    with pytest.raises(SystemExit, match="no file 'q5'"):
        cli.main(["pull", "someone/tiny-atse:q5", "--catalog", cat])
    assert store.remove("Someone/Tiny-ATSE") == ["someone--tiny-atse:q4"] and store.installed() == []


def test_pull_corrupt_download_is_refused(tmp_path, fakehub, monkeypatch):
    fakehub.repos["someone/x"] = {"x.atse": b"good" * 100}
    name, m = hub.model_for("someone/x")
    m["quants"]["x"]["sha256"] = "0" * 64                       # what the Hub says does not match the bytes
    with pytest.raises(SystemExit, match="sha256"):
        pull.fetch(name, "x", m, m["quants"]["x"], out=open(os.devnull, "w"))
    assert store.installed() == []


def test_pull_sharded_full_model(tmp_path, fakehub):
    s1, s2, idx = os.urandom(3000), os.urandom(2000), b'{"shards": 2}'
    fakehub.repos["someone/big"] = {"model-00001-of-00002.atse": s1, "model-00002-of-00002.atse": s2,
                                    "model.atse.index.json": idx, "big-q4.atse": os.urandom(100)}
    name, m = hub.model_for("someone/big")
    assert hub.pick(m, 1 << 20, 1 << 20)[0] == "q4"            # the full copy only when asked for
    path = pull.fetch(name, "full", m, m["quants"]["full"], out=open(os.devnull, "w"))
    d = os.path.dirname(path)
    assert path.endswith(store.INDEX) and open(os.path.join(d, "model-00002-of-00002.atse"), "rb").read() == s2
    [inst] = store.installed()
    assert inst["path"] == path and inst["bytes"] >= 5000 and store.resolve("someone/big:full") == path


def test_repo_without_atse_files_and_missing_repo(tmp_path, fakehub):
    fakehub.repos["someone/st"] = {"model.safetensors": b"x", "config.json": b"{}"}
    with pytest.raises(SystemExit, match="no ATSE files"):
        hub.model_for("someone/st")
    with pytest.raises(SystemExit, match="not found"):
        hub.model_for("someone/nothing")


def test_repo_manifest_atse_json(tmp_path, fakehub):
    data = os.urandom(4000)
    man = {"title": "Tiny MoE", "license": "apache-2.0", "quants": {
        "quality": {"file": "tiny-quality.atse", "min_vram_mib": 4096, "split": True, "approx_mib": 1},
        "small": {"file": "tiny-small.atse", "min_vram_mib": 2048}}}
    fakehub.repos["someone/tiny-moe"] = {"tiny-quality.atse": data, "tiny-small.atse": data[:1000],
                                         "atse.json": json.dumps(man).encode()}
    name, m = hub.model_for("someone/tiny-moe")
    assert m["title"] == "Tiny MoE" and m["quants"]["quality"]["bytes"] == 4000      # sizes filled from the Hub
    assert m["quants"]["quality"]["sha256"] == hashlib.sha256(data).hexdigest()
    assert hub.pick(m, 8192, 16384) == ("quality", True)       # memory facts: catalog rules
    man["quants"]["small"]["file"] = "missing.atse"
    fakehub.repos["someone/tiny-moe"]["atse.json"] = json.dumps(man).encode()
    with pytest.raises(SystemExit, match="not in the repo"):
        hub.model_for("someone/tiny-moe")


def test_our_repo_uses_the_catalog_entry(tmp_path, fakehub):
    data = os.urandom(3000)
    entry = {"name": "tiny", "title": "Tiny", "license": "apache-2.0", "quants": {"q4": {
        "repo": "atse-ai/tiny-atse", "file": "tiny-q4.atse", "sha256": hashlib.sha256(data).hexdigest(),
        "bytes": len(data)}}}
    fakehub.repos["atse-ai/tiny-atse"] = {"tiny-q4.atse": data}
    cat = K.load(_cat(tmp_path, [entry]))
    name, quant, m, e, _ = pull.choose("hf.co/atse-ai/tiny-atse", cat, lambda: (None, None))
    assert (name, quant) == ("tiny", "q4") and not m.get("hub")
    assert not any("/api/models/" in p for p in fakehub.seen)    # no Hub API call for a catalog repo
    # the old catalog-name forms still work
    assert pull.choose("tiny:q4", cat)[:2] == ("tiny", "q4")


def test_deeplink_parse():
    assert deeplink.parse("atse://open?model=atse-ai/qwen3.6-35b-a3b-atse") == "atse-ai/qwen3.6-35b-a3b-atse"
    assert deeplink.parse("atse://pull?model=someone%2Fm&file=q4") == "someone/m:q4"
    assert deeplink.parse("ATSE://open?model=qwen3-8b:b4&utm=x") == "qwen3-8b:b4"
    assert deeplink.parse("atse:open?model=someone/m") == "someone/m"
    for bad in ("https://hf.co/a/b", "atse://run?model=a/b", "atse://open", "atse://open?model=../../x",
                "atse://open?model=a/b:c&file=d", "atse://open?model=a/b;rm", "atse://open?model=" + "a" * 600,
                "atse://open?model=C:/Windows/x.atse"):
        with pytest.raises(ValueError):
            deeplink.parse(bad)


def test_app_open_queue_and_handover(tmp_path, fakehub, monkeypatch):
    """A link proposes, the page asks: GET /api/open says what would be downloaded; nothing is downloaded by it."""
    import urllib.request
    from atse_local.app import server as S
    fakehub.repos["someone/tiny-atse"] = {"tiny-q4.atse": os.urandom(2048)}
    app = S.App(_cat(tmp_path))
    srv = S.make_server(app)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    port = srv.server_address[1]
    deeplink.write_app_state(port, app.token)
    try:
        assert deeplink.open_url("atse://open?model=someone/tiny-atse") == 0      # handed to the running app
        assert app.opens == ["someone/tiny-atse"]
        req = urllib.request.Request(f"http://127.0.0.1:{port}/api/open", headers={"X-ATSE-Token": app.token})
        o = json.loads(urllib.request.urlopen(req).read())
        assert o["installed"] is False and o["file"] == "tiny-q4.atse" and o["bytes"] == 2048
        assert o["pull_ref"] == "someone/tiny-atse:q4" and store.installed() == [] and app.jobs == {}
        assert json.loads(urllib.request.urlopen(req).read()) == {}                # asked once
        bad = urllib.request.Request(f"http://127.0.0.1:{port}/api/open", data=b'{"ref": "x/y"}',
                                     headers={"X-ATSE-Token": "wrong"})
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(bad)
        assert deeplink.open_url("atse://open?model=../x") == 2                    # bad link: ignored
    finally:
        deeplink.clear_app_state(app.token)
        srv.shutdown()
    assert not os.path.exists(deeplink.app_state_path())


@pytest.mark.skipif(os.name != "nt", reason="Windows registry")
def test_link_register_windows(monkeypatch):
    import winreg
    key = r"Software\Classes\atse-test-12-18"
    monkeypatch.setattr(deeplink, "_win_key", lambda: (winreg, key))
    try:
        msg = deeplink.install()
        assert ("open-url" in msg or "ATSE.exe" in msg) and deeplink.status().startswith("registered")
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, key) as k:
            assert winreg.QueryValueEx(k, "URL Protocol")[0] == ""
    finally:
        deeplink.remove()
    assert deeplink.status().startswith("not registered")


@pytest.mark.skipif(os.name == "nt" or __import__("sys").platform == "darwin", reason="Linux desktop entry")
def test_link_register_linux(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    monkeypatch.setattr(deeplink.shutil, "which", lambda _: None)
    deeplink.install()
    body = (tmp_path / "applications" / deeplink.DESKTOP).read_text()
    assert "x-scheme-handler/atse" in body and "open-url %u" in body
    deeplink.remove()
    assert not (tmp_path / "applications" / deeplink.DESKTOP).exists()


def test_link_on_macos_says_so(monkeypatch):
    """macOS needs an app bundle to receive links: status and install say so clearly, remove is a no-op; pulling by
    repo id is plain Python and works the same there."""
    import sys
    monkeypatch.setattr(deeplink.os, "name", "posix")
    monkeypatch.setattr(sys, "platform", "darwin")
    assert "not available on macOS" in deeplink.status()
    with pytest.raises(SystemExit, match="not available on macOS"):
        deeplink.install()
    assert deeplink.remove() == "nothing to remove on macOS"


def test_cold_start_command_parses(monkeypatch):
    """open_url starts `python -m atse_local app --open <ref>` when no app runs: that command line must parse and
    reach the app with the model proposed (12-18: --open was missing from `atse app`, so cold starts died)."""
    from atse_local.app import server as S
    seen = {}
    monkeypatch.setattr(S, "main", lambda argv: seen.setdefault("argv", argv) and 0)
    started = {}
    monkeypatch.setattr(deeplink.subprocess, "Popen", lambda cmd, **kw: started.setdefault("cmd", cmd))
    assert deeplink.open_url("atse://open?model=someone/m&file=q4") == 0     # no app.json: cold start
    cmd = started["cmd"]
    assert cmd[1:5] == ["-m", "atse_local", "app", "--open"] and cmd[5] == "someone/m:q4"
    cli.main(cmd[3:])
    assert seen["argv"][-2:] == ["--open", "someone/m:q4"]


# ---------------------------------------------------------------------------------------------- desktop program
def test_app_serves_on_localhost_port_only(tmp_path):
    """`atse app --no-open --port N`: no window, no browser; the page answers on http://127.0.0.1:N."""
    import socket
    import subprocess
    import sys
    import time
    import urllib.request
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = {**os.environ, "ATSE_HOME": str(tmp_path / "h"), "CUDA_VISIBLE_DEVICES": "-1"}
    p = subprocess.Popen([sys.executable, "-m", "atse_local", "app", "--no-open", "--port", str(port)], env=env,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        assert f"http://127.0.0.1:{port}/" in p.stdout.readline()
        for _ in range(50):
            try:
                html = urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=2).read().decode()
                break
            except OSError:
                time.sleep(0.1)
        assert "<title>ATSE Local</title>" in html and "/static/atse-256.png" in html
        assert urllib.request.urlopen(f"http://127.0.0.1:{port}/static/atse-256.png").read()[:4] == b"\x89PNG"
        busy = subprocess.run([sys.executable, "-m", "atse_local", "app", "--no-open", "--port", str(port)], env=env,
                              capture_output=True, text=True, timeout=60)
        assert busy.returncode == 1 and "cannot use port" in busy.stderr     # the port taken: said clearly
    finally:
        p.kill()
        p.wait()


def test_mac_bundle_layout(tmp_path):
    import plistlib
    from atse_local import desktop
    exe = tmp_path / "atse-app"
    exe.write_bytes(b"#!launcher")
    app = tmp_path / "Applications" / "ATSE.app"
    desktop.mac_bundle(str(app), str(exe), "/x/venv/bin/python3")
    c = app / "Contents"
    info = plistlib.loads((c / "Info.plist").read_bytes())
    assert info["CFBundleExecutable"] == "ATSE" and info["CFBundleIconFile"] == "atse"
    assert info["CFBundleIdentifier"] == "ai.atse.local" and "CFBundleURLTypes" not in info   # links: not yet
    assert (c / "MacOS" / "ATSE").read_bytes() == b"#!launcher"
    assert (c / "Resources" / "atse.icns").read_bytes()[:4] == b"icns"
    assert (c / "Resources" / "atse-python.txt").read_text().strip() == "/x/venv/bin/python3"
    desktop.mac_bundle(str(app), str(exe), "/y/python3")                       # again: replaced, not nested
    assert (c / "Resources" / "atse-python.txt").read_text().strip() == "/y/python3"


def test_linux_menu_entry():
    from atse_local import desktop
    e = desktop.linux_entry("/home/u/.local/share/atse/venv/lib/python3.12/site-packages/atse_local/app/bin/atse-app")
    assert "Name=ATSE Local" in e and e.count("Exec=") == 1 and " %u" in e
    assert "MimeType=x-scheme-handler/atse;" in e and "atse-512.png" in e and "Terminal=false" in e
    assert 'Exec="/a b/atse-app" %u' in desktop.linux_entry("/a b/atse-app")


@pytest.mark.skipif(os.name != "nt", reason="Windows shortcuts")
def test_windows_desktop_install(tmp_path, monkeypatch):
    import winreg
    from atse_local import desktop
    if desktop.launcher() is None:
        pytest.skip("no launcher built (scripts/build_launcher.py)")
    monkeypatch.setenv("APPDATA", str(tmp_path / "roaming"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "user"))
    (tmp_path / "user" / "Desktop").mkdir(parents=True)
    key = r"Software\Classes\atse-test-desktop"
    monkeypatch.setattr(deeplink, "_win_key", lambda: (winreg, key))
    try:
        done = desktop.install(desktop_shortcut=True)
        programs, desk = desktop._win_dirs()
        assert os.path.isfile(os.path.join(programs, desktop.SHORTCUT)) and os.path.isfile(os.path.join(desk, desktop.SHORTCUT))
        assert any("ATSE.exe" in d for d in done)
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, key + r"\shell\open\command") as k:
            assert winreg.QueryValueEx(k, "")[0].endswith('ATSE.exe" "%1"')
    finally:
        desktop.remove()
    assert not os.path.isfile(os.path.join(desktop._win_dirs()[0], desktop.SHORTCUT))


def test_app_page_script_parses(tmp_path):
    """The page's script must parse: one stray bracket (0.1.5, 12-16) left every button of the app dead while the
    page still looked fine. Checked with Node when it is installed."""
    import re
    import shutil
    import subprocess
    node = shutil.which("node")
    if not node:
        pytest.skip("node not installed")
    from atse_local.app import server as S
    html = open(os.path.join(S.HERE, "index.html"), encoding="utf-8").read()
    js = tmp_path / "page.js"
    js.write_text(re.findall(r"<script[^>]*>(.*?)</script>", html, re.S)[-1], encoding="utf-8")
    r = subprocess.run([node, "--check", str(js)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-800:]


def test_companion_files_come_with_the_model_and_are_no_models():
    f = lambda n: {"bytes": n, "sha256": "0" * 64}
    files = {"m-q4.atse": f(10), "m-q6.atse": f(12), "m-vision.atse": f(3), "m-q6.ngram.atse": f(4), "m-q4.ngram.atse": f(5)}
    q = hub.quants_from_files("someone/m-atse", files)
    assert sorted(q) == ["q4", "q6"]
    assert [(x["file"], x["as"]) for x in q["q4"]["with"]] == [("m-vision.atse", "model-vision.atse"), ("m-q4.ngram.atse", "model.ngram.atse")]
    assert [x["file"] for x in q["q6"]["with"]] == ["m-vision.atse", "m-q6.ngram.atse"]
