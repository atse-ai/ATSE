"""Screenshots of the ATSE Local app and CLI with demo data (no GPU use: no engine, no model is loaded).
Usage: python scripts/atse_local_screenshots.py docs/images/atse_local"""
from __future__ import annotations

import asyncio
import base64
import html
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request

OUT = os.path.abspath(sys.argv[1])
os.makedirs(OUT, exist_ok=True)
WORK = tempfile.mkdtemp(prefix="atse_shots_")
os.environ["ATSE_HOME"] = os.path.join(WORK, "home")
PYDIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "python")
sys.path.insert(0, PYDIR)

from atse_local import store  # noqa: E402
from atse_local.app import server as S  # noqa: E402

GiB = 1 << 30
# ---------------------------------------------------------------- demo data
CATALOG = {"version": 1, "models": [
    {"name": "qwen3-8b", "title": "Qwen3 8B", "license": "apache-2.0",
     "desc": "Strong all-round chat and code model with a thinking mode, many languages.",
     "quants": {"b4": {"repo": "demo/qwen3-8b-atse", "file": "qwen3-8b-b4.atse", "sha256": "0" * 64,
                       "bytes": int(4.6 * GiB), "min_vram_mib": 7168, "desc": "Chat and code, many languages"}}},
    {"name": "qwen3-32b", "title": "Qwen3 32B", "license": "apache-2.0",
     "desc": "The large one, for 24 GB GPUs or more.",
     "quants": {"b4": {"repo": "demo/qwen3-32b-atse", "file": "qwen3-32b-b4.atse", "sha256": "0" * 64,
                       "bytes": int(17.2 * GiB), "min_vram_mib": 20480, "desc": "The large one, for 24 GB GPUs"}}},
    {"name": "mistral-7b-instruct", "title": "Mistral 7B Instruct", "license": "apache-2.0",
     "desc": "General assistant with function calling.",
     "quants": {"b4": {"repo": "demo/mistral-7b", "file": "m.atse", "sha256": "0" * 64, "bytes": int(3.9 * GiB),
                       "min_vram_mib": 6144, "desc": "General assistant with function calling"}}},
    {"name": "qwen3-1.7b", "title": "Qwen3 1.7B", "license": "apache-2.0", "published": False,
     "desc": "Tiny and quick: runs on 4 GB GPUs.",
     "quants": {"b4": {"repo": "demo/qwen3-1.7b", "file": "x.atse", "min_vram_mib": 2048,
                       "desc": "Tiny and quick, for 4 GB GPUs and laptops"}}},
]}
cat_path = os.path.join(WORK, "catalog.json")
json.dump(CATALOG, open(cat_path, "w"))

INSTALLED = {("qwen3-8b", "b4"): (int(4.6 * GiB), {"kind": "catalog", "repo": "demo/qwen3-8b-atse", "title": "Qwen3 8B"}),
             ("qwen3-4b", "int4-g64"): (int(2.6 * GiB), {"kind": "converted", "source": "Qwen/Qwen3-4B"})}
for (n, q), (_, meta) in INSTALLED.items():
    os.makedirs(store.model_dir(n, q), exist_ok=True)
    open(store.model_path(n, q), "wb").write(b"demo")
    store.write_meta(n, q, meta)
_real_installed = store.installed


def _demo_installed():
    out = _real_installed()
    for m in out:
        m["bytes"] = INSTALLED.get((m["name"], m["quant"]), (m["bytes"], None))[0]
    return out


store.installed = _demo_installed

# a real Qwen3-8B config (the quant table is computed from it)
QCFG = {"architectures": ["Qwen3ForCausalLM"], "hidden_size": 4096, "intermediate_size": 12288,
        "num_hidden_layers": 36, "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128,
        "vocab_size": 151936, "tie_word_embeddings": False, "max_position_embeddings": 40960}
qdir = os.path.join(WORK, "Qwen3-8B")
os.makedirs(qdir)
json.dump(QCFG, open(os.path.join(qdir, "config.json"), "w"))

ANSWER = ("Claro. Esta función devuelve los números primos hasta n con la criba de Eratóstenes:\n\n"
          "```python\ndef primos(n: int) -> list[int]:\n    if n < 2:\n        return []\n"
          "    es_primo = [True] * (n + 1)\n    es_primo[0] = es_primo[1] = False\n"
          "    for i in range(2, int(n ** 0.5) + 1):\n        if es_primo[i]:\n"
          "            for j in range(i * i, n + 1, i):\n                es_primo[j] = False\n"
          "    return [i for i, p in enumerate(es_primo) if p]\n```\n\n"
          "Tarda O(n log log n) y usa O(n) de memoria. Para n = 30 devuelve [2, 3, 5, 7, 11, 13, 17, 19, 23, 29].")
FAKE = r'''
import http.server, json, sys, time
ANSWER = json.loads(sys.argv[2])
class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        self.send_response(200); self.send_header("Content-Length", "2"); self.end_headers(); self.wfile.write(b"{}")
    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
        for i in range(0, len(ANSWER), 3):
            d = {"choices": [{"delta": {"content": ANSWER[i:i + 3]}}]}
            self.wfile.write(("data: " + json.dumps(d) + "\n\n").encode()); self.wfile.flush(); time.sleep(0.004)
        self.wfile.write(b"data: [DONE]\n\n")
http.server.HTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()
'''
fake_py = os.path.join(WORK, "fake_model_server.py")
open(fake_py, "w", encoding="utf-8").write(FAKE)

app = S.App(cat_path, S.free_port())
srv = S.make_server(app, 0)
threading.Thread(target=srv.serve_forever, daemon=True).start()
URL = f"http://127.0.0.1:{srv.server_address[1]}/"

# a demo convert job in progress (Jobs list)
job = S.Job("convert", "mistral-7b-instruct:int4-g64")
job.progress = "converting: 182 / 291 tensors, 2.6 GiB written"
job.started = time.time() - 74
app.jobs[job.id] = job

# ---------------------------------------------------------------- CLI outputs
PY = sys.executable
ENV = {**os.environ, "PYTHONPATH": PYDIR, "PYTHONIOENCODING": "utf-8"}


def cli(*args):
    r = subprocess.run([PY, "-c", "import sys, atse_local.store as s, json\n"
                        "import atse_local.cli as c\n"
                        f"sizes = {json.dumps({f'{n}:{q}': b for (n, q), (b, _) in INSTALLED.items()})}\n"
                        "real = s.installed\n"
                        "def demo():\n"
                        "    out = real()\n"
                        "    for m in out: m['bytes'] = sizes.get(m['name'] + ':' + m['quant'], m['bytes'])\n"
                        "    return out\n"
                        "s.installed = demo\n"
                        "sys.exit(c.main(sys.argv[1:]))", *args],
                       capture_output=True, text=True, encoding="utf-8", env=ENV)
    return (r.stdout + r.stderr).rstrip()


CLI = [
    ("cli_doctor", "atse-local doctor", cli("doctor")),
    ("cli_models", "atse-local models", cli("models", "--catalog", cat_path)),
    ("cli_quants", "atse-local quants Qwen/Qwen3-8B", cli("quants", qdir).replace(qdir, "Qwen/Qwen3-8B")),
    ("cli_list", "atse-local list", cli("list")),
    ("cli_help", "atse-local --help", cli("--help")),
]
TERM = """<!DOCTYPE html><html><head><meta charset="utf-8"><style>
body{margin:0;background:#0f1115;padding:28px;font-family:system-ui,sans-serif}
.win{background:#16181d;border:1px solid #2b2f37;border-radius:10px;box-shadow:0 12px 40px #0008;overflow:hidden;
display:inline-block;min-width:860px}
.bar{background:#1f2229;padding:9px 12px;display:flex;gap:7px;align-items:center;color:#9aa1ad;font-size:12px}
.dot{width:11px;height:11px;border-radius:50%}
pre{margin:0;padding:16px 20px 20px;color:#e3e6eb;font:13.5px/1.55 "Cascadia Mono",Consolas,monospace;white-space:pre}
.p{color:#5b8ff0}.c{color:#e8eaee;font-weight:600}
</style></head><body><div class="win"><div class="bar"><span class="dot" style="background:#ff5f57"></span>
<span class="dot" style="background:#febc2e"></span><span class="dot" style="background:#28c840"></span>
<span style="margin-left:10px">Terminal</span></div><pre><span class="p">PS C:\\&gt;</span> <span class="c">{cmd}</span>
{out}</pre></div></body></html>"""

# ---------------------------------------------------------------- browser (DevTools protocol)
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
PORT = S.free_port()
edge = subprocess.Popen([EDGE, "--headless=new", f"--remote-debugging-port={PORT}", "--no-first-run",
                         f"--user-data-dir={os.path.join(WORK, 'edge')}", "--hide-scrollbars", "about:blank"],
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


async def main():
    import websockets
    for _ in range(100):
        try:
            targets = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/json/list").read())
            page = next(t for t in targets if t["type"] == "page")
            break
        except Exception:  # noqa: BLE001
            await asyncio.sleep(0.1)
    async with websockets.connect(page["webSocketDebuggerUrl"], max_size=1 << 26) as ws:
        n = 0

        async def cdp(method, **params):
            nonlocal n
            n += 1
            my = n
            await ws.send(json.dumps({"id": my, "method": method, "params": params}))
            while True:
                m = json.loads(await ws.recv())
                if m.get("id") == my:
                    if "error" in m:
                        raise RuntimeError(m["error"])
                    return m.get("result", {})

        async def js(expr):
            r = await cdp("Runtime.evaluate", expression=expr, awaitPromise=True, returnByValue=True)
            if "exceptionDetails" in r:
                raise RuntimeError(r["exceptionDetails"])
            return r.get("result", {}).get("value")

        async def shot(name, w=1280, h=820, full=False):
            await cdp("Emulation.setDeviceMetricsOverride", width=w, height=h, deviceScaleFactor=2, mobile=False)
            await asyncio.sleep(0.4)
            params = {"format": "png"}
            if full:
                dims = await js("[document.body.scrollWidth, document.body.scrollHeight]")
                await cdp("Emulation.setDeviceMetricsOverride", width=dims[0], height=dims[1], deviceScaleFactor=2,
                          mobile=False)
                await asyncio.sleep(0.3)
            d = await cdp("Page.captureScreenshot", **params)
            open(os.path.join(OUT, name + ".png"), "wb").write(base64.b64decode(d["data"]))
            print("wrote", name)

        await cdp("Page.enable")
        await cdp("Runtime.enable")
        for dark in (False, True):
            await cdp("Emulation.setEmulatedMedia", features=[{"name": "prefers-color-scheme",
                                                               "value": "dark" if dark else "light"}])
            sfx = "_dark" if dark else ""
            app.stop_serve()
            # chat: load the demo model (a fake server stands in for the engine), then open the page
            app.serve("qwen3-8b:b4", command=[sys.executable, fake_py, str(app.serve_port), json.dumps(ANSWER)])
            for _ in range(100):
                if app.serve_status().get("ready"):
                    break
                await asyncio.sleep(0.1)
            await cdp("Emulation.setDeviceMetricsOverride", width=1280, height=820, deviceScaleFactor=2, mobile=False)
            await cdp("Page.navigate", url=URL)
            await asyncio.sleep(1.8)
            await shot("app_home" + sfx)
            await js("document.querySelector('#prompt').value='Escribe una función en Python que devuelva los números primos hasta n.';"
                     "document.querySelector('#sendBtn').click()")
            await asyncio.sleep(3)
            await js("document.querySelectorAll('.msg .meta').forEach(m => m.textContent = '')")   # no speed from the fake server
            await shot("app_chat" + sfx)
            if dark:
                continue
            await js("document.querySelector('aside nav button[data-v=models]').click()")
            await asyncio.sleep(1.2)
            await shot("app_models")
            await js("document.querySelector('aside nav button[data-v=convert]').click();"
                     f"document.querySelector('#srcModel').value={json.dumps(qdir)};"
                     "document.querySelector('#checkBtn').click()")
            await asyncio.sleep(2)
            await js("document.querySelector('#srcModel').value='Qwen/Qwen3-8B';"
                     "document.querySelector('.sum h2').textContent='Qwen/Qwen3-8B'")
            await shot("app_convert", h=1180)
            await js("document.querySelector('aside nav button[data-v=pc]').click()")
            await asyncio.sleep(1)
            await js("document.querySelectorAll('#details dd').forEach(d => { if (d.textContent.includes('.atse')) d.textContent = 'C:\\\\Users\\\\you\\\\.atse\\\\models'; })")
            await shot("app_this_computer")
        app.stop_serve()
        # CLI
        await cdp("Emulation.setEmulatedMedia", features=[{"name": "prefers-color-scheme", "value": "light"}])
        for name, cmd, out in CLI:
            out = out.replace(store.models_dir(), r"C:\Users\you\.atse\models")
            p = os.path.join(WORK, name + ".html")
            open(p, "w", encoding="utf-8").write(TERM.replace("{cmd}", html.escape(cmd))
                                                  .replace("{out}", html.escape(out)))
            await cdp("Page.navigate", url="file:///" + p.replace(os.sep, "/"))
            await asyncio.sleep(0.6)
            dims = await js("[document.querySelector('.win').offsetWidth + 56, document.querySelector('.win').offsetHeight + 56]")
            await cdp("Emulation.setDeviceMetricsOverride", width=dims[0], height=dims[1], deviceScaleFactor=2,
                      mobile=False)
            await asyncio.sleep(0.3)
            d = await cdp("Page.captureScreenshot", format="png")
            open(os.path.join(OUT, name + ".png"), "wb").write(base64.b64decode(d["data"]))
            print("wrote", name)


try:
    asyncio.run(main())
finally:
    app.stop_serve()
    edge.terminate()
    srv.shutdown()
