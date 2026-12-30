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


def choose(ref: str, cat: dict, free=None) -> tuple[str, str, dict, dict, str | None]:
    """What `ref` downloads: (local name, quant, model entry, file entry, note). `ref` is a catalog name[:quant] or
    (12-18) any Hugging Face repo id / link with ATSE files, [:file]. With no quant named, the file is picked for this
    PC: free() -> (free VRAM MiB or None, free RAM MiB), called only then. note says what was picked and why."""
    from . import hub
    r = hub.parse_repo(ref)
    if r is not None:
        repo, quant = r
        name, m = hub.model_for(repo, cat)
        picker = K.pick if not m.get("hub") else hub.pick
    else:
        name, quant = store.parse_ref(ref)
        m = K.find(cat, name, None)[0]
        picker = K.pick
    note = None
    if quant is None:
        vram, ram = free() if free else (None, None)
        quant, ok = picker(m, vram, ram)
        note = f"no file named: {quant}" + (" fits this machine" if ok else
                                            " (the smallest; it may not fit this machine's free VRAM + RAM)")
    quant = K.current_name(m, quant)
    if quant not in m["quants"]:
        from .hub import describe
        raise SystemExit(f"{name} has no file {quant!r}; it has:\n{describe(m)}")
    e = m["quants"][quant]
    if not m.get("published", True):
        raise SystemExit(f"{name}:{quant} is not published yet")
    check_version(name, quant, e)                       # nothing to download on an old engine
    return name, quant, m, e, note


def reuse(name: str, quant: str, e: dict, out) -> None:
    """A file downloaded under an earlier name (e["was"]) takes the new one instead of being downloaded again."""
    d = store.model_dir(name, quant)
    for old in e.get("was") or []:
        o = store.model_dir(name, old)
        p = os.path.join(o, "model.atse")
        if not os.path.exists(d) and os.path.isfile(p) and os.path.getsize(p) == e.get("bytes"):
            os.rename(o, d)
            out.write(f"{name}:{old} is now {name}:{quant}: the downloaded file is kept\n")


def fetch(name: str, quant: str, m: dict, e: dict, out=None) -> str:
    """Download catalog entry `e` of model `m` as name:quant (resuming, size + sha256 checked); returns the path."""
    check_version(name, quant, e)
    out = out if out is not None else sys.stderr       # looked up now, not at import (redirected streams)
    rev = e.get("revision", "main")
    d = store.model_dir(name, quant)
    reuse(name, quant, e, out)
    # 12-18: a sharded model (the full bf16 copies): the shards keep their names, the index is the model's path
    parts = [(s["file"], os.path.join(d, os.path.basename(s["file"])), s) for s in e.get("shards") or []]
    dst = os.path.join(d, store.INDEX) if parts else store.model_path(name, quant)
    # bytes of a sharded entry is the whole model (for messages); its index file is checked on its own size
    files = parts + [(e["file"], dst, {"sha256": e.get("sha256"), "bytes": e.get("index_bytes")} if parts else e)]
    # 12-24: the picture network or n-gram table, first: the model counts as installed when its own file is there
    files = [(x["file"], os.path.join(d, os.path.basename(x["as"])), x) for x in e.get("with") or []] + files
    left = 0                                            # 0.1.5: say so now, not after filling the drive
    for _, p, x in files:
        if not os.path.exists(p) and x.get("bytes"):
            left += max(0, x["bytes"] - (os.path.getsize(p + ".part") if os.path.exists(p + ".part") else 0))
    if left:
        store.check_space(dst, left, f"{name}:{quant}")
    for i, (f, p, x) in enumerate(files):
        if len(files) > 1:
            out.write(f"file {i + 1} / {len(files)}: {os.path.basename(f)}\n")
        download.fetch(download.hf_url(e["repo"], f, rev), p, x.get("sha256"), x.get("bytes"), out=out)
    r = e.get("route")                     # MoE: routing statistics, so the GPU keeps the most-used experts
    if r:
        download.fetch(download.hf_url(e["repo"], r["file"], rev), os.path.join(d, "route.json"),
                       r.get("sha256"), r.get("bytes"), out=out)
    store.write_meta(name, quant, {"kind": "hub" if m.get("hub") else "catalog", "repo": e["repo"], "file": e["file"],
                                   "revision": rev, "sha256": e.get("sha256"), "license": m.get("license"),
                                   "title": m["title"]})
    return dst
