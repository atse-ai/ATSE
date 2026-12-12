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


def find(cat: dict, name: str, quant: str | None) -> tuple[dict, str, dict]:
    m = next((m for m in cat["models"] if m["name"] == name), None)
    if m is None:
        names = ", ".join(x["name"] for x in cat["models"])
        raise SystemExit(f"{name} is not in the catalog ({names}); any Hugging Face model can be converted with "
                         f"`atse-local convert <org/repo> --quant ...`")
    if quant is None:
        quant = next(iter(m["quants"]))
    if quant not in m["quants"]:
        raise SystemExit(f"{name} has no quant {quant!r}: {', '.join(m['quants'])}")
    return m, quant, m["quants"][quant]


def rows(cat: dict) -> list[dict]:
    out = []
    for m in cat["models"]:
        for q, e in m["quants"].items():
            out.append({"ref": f"{m['name']}:{q}", "title": m["title"], "size_mib": (e.get("bytes") or 0) >> 20,
                        "min_vram_mib": e.get("min_vram_mib"), "license": m.get("license"),
                        "available": bool(m.get("published", True)), "requires": m.get("requires"),
                        "desc": e.get("desc") or m.get("desc", "")})
    return out
