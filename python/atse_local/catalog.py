"""The catalog of ready ATSE models: a JSON file shipped with the package, optionally refreshed from a URL
($ATSE_CATALOG_URL, or `--catalog` with a path or URL)."""
from __future__ import annotations

import json
import os
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
BUILTIN = os.path.join(HERE, "catalog.json")


def load(source: str | None = None) -> dict:
    src = source or os.environ.get("ATSE_CATALOG_URL") or BUILTIN
    if src.startswith(("http://", "https://")):
        with urllib.request.urlopen(src, timeout=30) as r:
            cat = json.loads(r.read())
    else:
        with open(src, encoding="utf-8") as f:
            cat = json.load(f)
    validate(cat)
    return cat


def validate(cat: dict) -> None:
    if not isinstance(cat.get("models"), list):
        raise ValueError("catalog: 'models' must be a list")
    seen = set()
    for m in cat["models"]:
        for k in ("name", "title", "quants"):
            if k not in m:
                raise ValueError(f"catalog: model without {k!r}")
        if m["name"] in seen:
            raise ValueError(f"catalog: duplicate model {m['name']}")
        seen.add(m["name"])
        for q, e in m["quants"].items():
            if m.get("published", True):
                for k in ("repo", "file", "sha256", "bytes"):
                    if not e.get(k):
                        raise ValueError(f"catalog: {m['name']}:{q} is published but has no {k}")


def current_name(m: dict, quant: str) -> str:
    """A file's name today: an earlier one (its "was" list) still finds it (0.1.10: quality -> summa)."""
    return next((q for q, e in m["quants"].items() if quant in (e.get("was") or [])), quant)


def find(cat: dict, name: str, quant: str | None) -> tuple[dict, str, dict]:
    m = next((m for m in cat["models"] if m["name"] == name), None)
    if m is None:
        names = ", ".join(x["name"] for x in cat["models"])
        raise SystemExit(f"{name} is not in the catalog ({names}): `atse models` lists the ready models")
    if quant is None:
        quant = next(iter(m["quants"]))
    quant = current_name(m, quant)
    if quant not in m["quants"]:
        raise SystemExit(f"{name} has no quant {quant!r}: {', '.join(m['quants'])}")
    return m, quant, m["quants"][quant]


RAM_MARGIN_MIB = 2048     # the OS and the app keep this much system RAM
VRAM_MARGIN_MIB = 768     # CUDA context, engine workspace and the desktop


def version_tuple(v: str) -> tuple:
    """'0.1.4' -> (0, 1, 4); a suffix after the numbers is ignored ('0.2.0rc1' -> (0, 2, 0))."""
    import re
    return tuple(int(x) for x in re.findall(r"\d+", v.split("+")[0])[:3])


def size_mib(e: dict) -> int:
    return (e.get("bytes") or 0) >> 20 or int(e.get("approx_mib") or 0)


def fits(e: dict, vram_free: int | None, ram_free: int | None) -> bool:
    """Whether a catalog file runs here. Dense files need min_vram_mib of free VRAM. Files with "split": true (MoE:
    the engine keeps the most-used experts on the GPU and runs the rest on the CPU from system RAM, X5) need
    min_vram_mib of VRAM and the whole file in VRAM + RAM together."""
    if vram_free is None:
        return False
    if vram_free < (e.get("min_vram_mib") or 0):
        return False
    if not e.get("split"):
        return True
    room = max(0, vram_free - VRAM_MARGIN_MIB) + max(0, (ram_free or 0) - RAM_MARGIN_MIB)
    return room >= size_mib(e)


def fits_gpu(e: dict, vram_free: int | None) -> bool:
    """Whether the whole file runs in VRAM (gpu_mib: VRAM it uses at 8K context, measured), so no expert runs on the
    CPU: a split costs a CPU round trip per layer (16 GB card, 35B-A3B: 185 tok/s all on the GPU vs 73 split)."""
    return vram_free is not None and bool(e.get("gpu_mib")) and vram_free >= e["gpu_mib"] + 256


def pick(m: dict, vram_free: int | None, ram_free: int | None) -> tuple[str, bool]:
    """(quant, fits): in catalog order (best quality first), the first quant that runs wholly in VRAM, else the first
    that fits at all (split files: VRAM + RAM); when none fits, the smallest, with fits = False."""
    for q, e in m["quants"].items():
        if fits_gpu(e, vram_free):
            return q, True
    for q, e in m["quants"].items():
        if fits(e, vram_free, ram_free):
            return q, True
    return min(m["quants"].items(), key=lambda qe: size_mib(qe[1]))[0], False


def rows(cat: dict) -> list[dict]:
    out = []
    for m in cat["models"]:
        for q, e in m["quants"].items():
            out.append({"ref": f"{m['name']}:{q}", "title": m["title"], "size_mib": size_mib(e), "label": e.get("label"),
                        "min_vram_mib": e.get("min_vram_mib"), "split": bool(e.get("split")), "license": m.get("license"),
                        "available": bool(m.get("published", True)), "requires": m.get("requires"),
                        "desc": e.get("desc") or m.get("desc", "")})
    return out
