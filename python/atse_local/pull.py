"""Download a model from the catalog: the engine-version check, the .atse file, the MoE routing statistics, and the
store entry. One function for every way in (`atse pull`, the terminal app's /pull, the desktop app), so they cannot
drift apart (0.1.4: the desktop app skipped route.json and the version check). Files go to the models folder the user
picked (store.models_dir); the free space there is checked before downloading."""
from __future__ import annotations

import os
import sys

from . import __version__
from . import catalog as K
from . import download, store


def check_version(name: str, quant: str, e: dict) -> None:
    """Files in a newer format name the engine they need (0.1.4: 5-bit experts); stop before downloading."""
    need = e.get("min_atse")
    if need and K.version_tuple(__version__) < K.version_tuple(need):
        raise SystemExit(f"{name}:{quant} needs atse {need} or newer (installed: {__version__}); update atse first")


def fetch(name: str, quant: str, m: dict, e: dict, out=None) -> str:
    """Download catalog entry `e` of model `m` as name:quant (resuming, size + sha256 checked); returns the path."""
    check_version(name, quant, e)
    out = out if out is not None else sys.stderr       # looked up now, not at import (redirected streams)
    rev = e.get("revision", "main")
    dst = store.model_path(name, quant)
    if not os.path.exists(dst) and e.get("bytes"):     # 0.1.5: say so now, not after filling the drive
        part = dst + ".part"
        left = e["bytes"] - (os.path.getsize(part) if os.path.exists(part) else 0)
        store.check_space(dst, max(left, 0), f"{name}:{quant}")
    download.fetch(download.hf_url(e["repo"], e["file"], rev), dst, e.get("sha256"), e.get("bytes"), out=out)
    r = e.get("route")                     # MoE: routing statistics, so the GPU keeps the most-used experts
    if r:
        download.fetch(download.hf_url(e["repo"], r["file"], rev), os.path.join(os.path.dirname(dst), "route.json"),
                       r.get("sha256"), r.get("bytes"), out=out)
    store.write_meta(name, quant, {"kind": "catalog", "repo": e["repo"], "file": e["file"], "sha256": e.get("sha256"),
                                   "license": m.get("license"), "title": m["title"]})
    return dst
