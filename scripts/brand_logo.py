"""ATSE AI logo set: SVG mark / logos (text converted to outlines) + PNG exports (avatar, favicon, social banner).

Usage: python scripts/brand_logo.py [out_dir]   (default docs/brand)
PNG files are rendered with headless Microsoft Edge (or Chrome) if one is installed.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile

from fontTools.pens.boundsPen import BoundsPen
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "docs", "brand"))
FONT = os.path.join(ROOT, "python", "atse_local", "app", "static", "sg.woff2")
COBALT, INK, WHITE, NIGHT = "#1240e0", "#0b0d14", "#ffffff", "#0a0d18"

# The mark: an "A" of four stacked blocks on a 100 x 100 grid (outer edges step 8 per row; legs split below the bar)
ROWS = [(40, 60), (31, 69), (22, 45, 55, 78), (13, 39, 61, 87)]
BAR_H, GAP, TOP, RX = 12, 4, 20, 6


def bars(color: str, dx: float = 0, dy: float = 0, s: float = 1) -> str:
    out = []
    for i, row in enumerate(ROWS):
        y = TOP + i * (BAR_H + GAP)
        for a, b in zip(row[::2], row[1::2]):
            out.append(f'<rect x="{dx + a * s:.2f}" y="{dy + y * s:.2f}" width="{(b - a) * s:.2f}" '
                       f'height="{BAR_H * s:.2f}" rx="{RX * s:.2f}" fill="{color}"/>')
    return "".join(out)


def tile(dx=0, dy=0, s=1, bg=COBALT, fg=WHITE) -> str:
    return (f'<rect x="{dx}" y="{dy}" width="{100 * s}" height="{100 * s}" rx="{24 * s}" fill="{bg}"/>'
            + bars(fg, dx, dy, s))


def font(weight: int) -> TTFont:
    f = TTFont(FONT)
    return instantiateVariableFont(f, {"wght": weight}) if "fvar" in f else f


def text_path(f: TTFont, text: str, size: float, x: float, baseline: float, track: float = 0) -> tuple[str, float]:
    """SVG path data for `text` with its left edge at x; returns (d, advance width)."""
    gs, cmap, hmtx = f.getGlyphSet(), f.getBestCmap(), f["hmtx"]
    scale = size / f["head"].unitsPerEm
    pen = SVGPathPen(gs)
    cur = x
    for ch in text:
        name = cmap[ord(ch)]
        gs[name].draw(TransformPen(pen, (scale, 0, 0, -scale, cur, baseline)))
        cur += hmtx[name][0] * scale + track
    return pen.getCommands(), cur - x - track


def cap_height(f: TTFont, size: float) -> float:
    gs, cmap = f.getGlyphSet(), f.getBestCmap()
    bp = BoundsPen(gs)
    gs[cmap[ord("E")]].draw(bp)
    return bp.bounds[3] * size / f["head"].unitsPerEm


def svg(w, h, body, title="ATSE AI") -> str:
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w:.0f}" height="{h:.0f}" viewBox="0 0 {w:.2f} {h:.2f}" '
            f'role="img" aria-label="{title}"><title>{title}</title>{body}</svg>\n')


def main() -> int:
    os.makedirs(OUT, exist_ok=True)
    bold, medium = font(700), font(500)
    files = {}
    files["atse-ai-mark.svg"] = svg(100, 100, tile())
    files["atse-ai-mark-mono.svg"] = svg(100, 100, bars("currentColor"))   # one colour, takes the text colour
    files["favicon.svg"] = svg(32, 32, tile(0, 0, 0.32))

    def horizontal(fg, ai, size=64, bg=None):
        mark = 100 * size / 64
        ch = cap_height(bold, size)
        base = mark / 2 + ch / 2
        x0 = mark + size * 0.34
        d1, w1 = text_path(bold, "ATSE", size, x0, base, track=-size * 0.01)
        d2, w2 = text_path(medium, "AI", size, x0 + w1 + size * 0.26, base)
        W = x0 + w1 + size * 0.26 + w2 + 2
        body = (f'<rect width="{W}" height="{mark}" fill="{bg}"/>' if bg else "") + tile(0, 0, mark / 100) + \
            f'<path d="{d1}" fill="{fg}"/><path d="{d2}" fill="{ai}"/>'
        return svg(W, mark, body)

    files["atse-ai-logo.svg"] = horizontal(INK, COBALT)
    files["atse-ai-logo-dark.svg"] = horizontal(WHITE, "#7d9bff")
    files["atse-ai-logo-white.svg"] = horizontal(WHITE, WHITE)

    # stacked: mark above the wordmark
    size = 44
    d1, w1 = text_path(bold, "ATSE", size, 0, 0)
    d2, w2 = text_path(medium, "AI", size, 0, 0)
    gap = size * 0.24
    tw = w1 + gap + w2
    W = max(tw, 120) + 8
    ch = cap_height(bold, size)
    d1, _ = text_path(bold, "ATSE", size, (W - tw) / 2, 120 + 22 + ch)
    d2, _ = text_path(medium, "AI", size, (W - tw) / 2 + w1 + gap, 120 + 22 + ch)
    files["atse-ai-logo-stacked.svg"] = svg(W, 120 + 22 + ch + 4, tile((W - 120) / 2, 0, 1.2) +
                                            f'<path d="{d1}" fill="{INK}"/><path d="{d2}" fill="{COBALT}"/>')

    # social banner 1280 x 640 (GitHub repo preview)
    s = 2.4
    ch = cap_height(bold, 96)
    tag, tw2 = text_path(medium, "Run powerful models on your own computer", 40, 0, 0)
    d1, w1 = text_path(bold, "ATSE", 96, 0, 0)
    d2, w2 = text_path(medium, "AI", 96, 0, 0)
    block_w = 100 * s + 48 + w1 + 26 + w2
    x = (1280 - block_w) / 2
    y = 150
    d1, _ = text_path(bold, "ATSE", 96, x + 100 * s + 48, y + 120 + ch / 2)
    d2, _ = text_path(medium, "AI", 96, x + 100 * s + 48 + w1 + 26, y + 120 + ch / 2)
    tag, _ = text_path(medium, "Run powerful models on your own computer", 40, (1280 - tw2) / 2, 500)
    files["atse-ai-social.svg"] = svg(1280, 640, f'<rect width="1280" height="640" fill="{COBALT}"/>' +
                                      tile(x, y, s, bg=WHITE, fg=COBALT) + f'<path d="{d1}" fill="{WHITE}"/>'
                                      f'<path d="{d2}" fill="#b9c8ff"/><path d="{tag}" fill="#dce4ff"/>')
    for name, content in files.items():
        with open(os.path.join(OUT, name), "w", encoding="utf-8") as fh:
            fh.write(content)
        print("wrote", name)
    render_pngs(files)
    return 0


def render_pngs(files: dict) -> None:
    """PNG exports through the DevTools protocol of headless Edge/Chrome (exact size, transparent background)."""
    import asyncio
    import base64
    import json
    import socket
    import time
    import urllib.request
    exe = next((p for p in (r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
                            r"C:\Program Files\Google\Chrome\Application\chrome.exe",
                            shutil.which("chromium") or "", shutil.which("google-chrome") or "") if p and os.path.exists(p)), None)
    if not exe:
        print("no Edge/Chrome found: PNGs skipped")
        return
    jobs = [("atse-ai-mark.svg", "atse-ai-avatar-512.png", 512, 512, None),
            ("atse-ai-mark.svg", "favicon-32.png", 32, 32, None),
            ("atse-ai-mark.svg", "apple-touch-icon-180.png", 180, 180, None),
            ("atse-ai-social.svg", "atse-ai-social-1280x640.png", 1280, 640, None),
            ("atse-ai-logo.svg", "atse-ai-logo-800.png", 800, None, None),
            ("atse-ai-logo-dark.svg", "atse-ai-logo-dark-800.png", 800, None, NIGHT)]
    with socket.socket() as so:
        so.bind(("127.0.0.1", 0))
        port = so.getsockname()[1]
    tmp = tempfile.mkdtemp(prefix="atse_brand_")
    proc = subprocess.Popen([exe, "--headless=new", f"--remote-debugging-port={port}", "--no-first-run",
                             f"--user-data-dir={os.path.join(tmp, 'u')}", "about:blank"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    async def run():
        import websockets
        for _ in range(100):
            try:
                page = next(t for t in json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/json/list").read())
                            if t["type"] == "page")
                break
            except Exception:  # noqa: BLE001
                time.sleep(0.1)
        async with websockets.connect(page["webSocketDebuggerUrl"], max_size=1 << 26) as ws:
            n = 0

            async def cdp(method, **params):
                nonlocal n
                n += 1
                await ws.send(json.dumps({"id": n, "method": method, "params": params}))
                while True:
                    m = json.loads(await ws.recv())
                    if m.get("id") == n:
                        return m.get("result", {})
            await cdp("Page.enable")
            await cdp("Emulation.setDefaultBackgroundColorOverride", color={"r": 0, "g": 0, "b": 0, "a": 0})
            for src, dst, w, h, bg in jobs:
                content = files[src]
                vb = [float(v) for v in content.split('viewBox="')[1].split('"')[0].split()]
                h = h or round(w * vb[3] / vb[2])
                html = (f'<!DOCTYPE html><html><head><style>html,body{{margin:0;overflow:hidden}}svg{{display:block}}'
                        f'</style></head><body style="background:{bg or "transparent"}">'
                        + content.replace(f'width="{vb[2]:.0f}" height="{vb[3]:.0f}"', f'width="{w}" height="{h}"', 1)
                        + "</body></html>")
                path = os.path.join(tmp, "p.html")
                with open(path, "w", encoding="utf-8") as fh:
                    fh.write(html)
                await cdp("Emulation.setDeviceMetricsOverride", width=w, height=h, deviceScaleFactor=1, mobile=False)
                await cdp("Page.navigate", url="file:///" + path.replace(os.sep, "/"))
                await asyncio.sleep(0.5)
                d = await cdp("Page.captureScreenshot", format="png",
                              clip={"x": 0, "y": 0, "width": w, "height": h, "scale": 1})
                with open(os.path.join(OUT, dst), "wb") as fh:
                    fh.write(base64.b64decode(d["data"]))
                print("wrote", dst)
    try:
        asyncio.run(run())
    finally:
        proc.terminate()
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
