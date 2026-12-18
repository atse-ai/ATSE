"""12-18: the desktop app's icons from the ATSE AI mark (scripts/brand_logo.py, docs/brand/atse-ai-mark.svg).

Writes python/atse_local/app/static/: atse.ico (Windows: 16-256 px), atse.icns (macOS), atse-256.png and
atse-512.png (Linux menus, the window icon). Pillow only.
    .venv/Scripts/python.exe scripts/make_icons.py
"""
from __future__ import annotations

import os
import sys

from PIL import Image, ImageDraw

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "python", "atse_local", "app", "static")
COBALT, WHITE = (0x12, 0x40, 0xE0, 255), (255, 255, 255, 255)


def mark(px: int) -> Image.Image:
    """The ATSE AI mark (scripts/brand_logo.py: tile() = an "A" of stacked white pills on a cobalt tile, 100 x 100
    grid) at px x px, drawn at 4x and scaled down (smooth edges at every size)."""
    from brand_logo import BAR_H, GAP, ROWS, RX, TOP
    s = px * 4
    u = s / 100
    im = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((0, 0, s - 1, s - 1), radius=int(24 * u), fill=COBALT)
    for i, row in enumerate(ROWS):
        y = TOP + i * (BAR_H + GAP)
        for a, b in zip(row[::2], row[1::2]):
            d.rounded_rectangle((a * u, y * u, b * u, (y + BAR_H) * u), radius=RX * u, fill=WHITE)
    return im.resize((px, px), Image.LANCZOS)


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    big = mark(1024)
    big.save(os.path.join(OUT, "atse.ico"), sizes=[(n, n) for n in (16, 20, 24, 32, 40, 48, 64, 128, 256)])
    big.save(os.path.join(OUT, "atse.icns"))
    for n in (256, 512):
        mark(n).save(os.path.join(OUT, f"atse-{n}.png"))
    for f in ("atse.ico", "atse.icns", "atse-256.png", "atse-512.png"):
        print(f, os.path.getsize(os.path.join(OUT, f)), "bytes")


if __name__ == "__main__":
    main()
