"""Any Hugging Face repo with ATSE files (12-18): `atse pull <user>/<repo>[:file]`, also as an hf.co / huggingface.co
link. Until 0.1.5 only names from the built-in catalog worked; the Hub's snippet for a library has to work for every
repo tagged `atse`, not only ours.

How a repo id is resolved, in order:
  1. the built-in catalog, when one of its entries lives in that repo (our own repos: sizes, SHA-256 and the memory
     each file needs are known, so the file is picked for this PC as before);
  2. the repo's own `atse.json` (same fields as a catalog model entry: title, license, quants {name: {file, sha256,
     bytes, min_vram_mib, split, gpu_mib, route, min_atse, ...}}), so a repo can describe its files;
  3. the repo's file list: every `*.atse` file (and a sharded set, `model-000NN-of-000MM.atse` + `model.atse.index.json`)
     becomes a file to choose from, named after the file (`qwen3-8b-int4.atse` in repo qwen3-8b-atse -> `int4`); sizes
     and SHA-256 come from the Hub (LFS), so the download is checked like a catalog one. A `<file stem>.route.json`
     (or `route.json`) next to a file is the MoE routing statistics and is downloaded with it.

Local name: repos found in the catalog keep the catalog name (`qwen3.6-35b-a3b`); others are stored as
`<user>--<repo>` (lowercase), so two users' repos of the same name never collide. `atse run <user>/<repo>` finds the
model again from the repo id saved in its meta.json.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request

from . import catalog as K
from . import store

# Hub repo ids: user or org (letters, digits, '-', '_', '.'; at most 96 chars) / repo name (same, at most 96)
_PART = r"[A-Za-z0-9][A-Za-z0-9._-]{0,95}"
REPO = re.compile(rf"^({_PART})/({_PART})$")
SHARD = re.compile(r"^(.*?)-?(\d{5})-of-(\d{5})\.atse$")
INDEX = "model.atse.index.json"
MANIFEST = "atse.json"


def parse_repo(ref: str) -> tuple[str, str | None] | None:
    """'user/repo[:file]', 'hf.co/user/repo', 'https://huggingface.co/user/repo[/tree/main]' -> ('user/repo', file or
    None); None when `ref` is not a repo id (a catalog name or a path). The case of the repo id is kept (the Hub's
    API is case-insensitive, but the original spelling is what users see)."""
    r = ref.strip()
    if os.path.exists(r):
        return None
    low = r.lower()
    for p in ("https://", "http://"):
        if low.startswith(p):
            r, low = r[len(p):], low[len(p):]
    for p in ("www.huggingface.co/", "huggingface.co/", "hf.co/"):
        if low.startswith(p):
            r = r[len(p):]
            break
    else:
        if "://" in ref or ref.strip().lower().startswith(("http:", "https:")):
            return None
    r = r.rstrip("/")
    for tail in ("/tree/main", "/blob/main", "/tree/master"):
        if r.lower().endswith(tail):
            r = r[: -len(tail)]
    base, colon, q = r.partition(":")
    if "/" not in base or not REPO.match(base) or ".." in base:
        return None
    if colon and (not q or not store.NAME.match(q.lower())):
        raise ValueError(f"bad file name {q!r} after {base}: use letters, digits, '.', '_' or '-'")
    return base, (q.lower() or None) if colon else None


def local_name(repo: str) -> str:
    """'User/Some.Repo' -> 'user--some.repo' (a store name: at most 64 chars; longer ones end in a short hash)."""
    n = re.sub(r"[^a-z0-9._-]", "-", repo.lower().replace("/", "--"))
    if len(n) > 64:
        n = n[:55].rstrip("-.") + "-" + hashlib.sha256(repo.lower().encode()).hexdigest()[:8]
    return n


def catalog_entry(cat: dict, repo: str) -> dict | None:
    """The catalog model whose files live in `repo` (case-insensitive), or None."""
    for m in cat["models"]:
        if any((e.get("repo") or "").lower() == repo.lower() for e in m["quants"].values()):
            return m
    return None


# ---------------------------------------------------------------------------------------------- the Hub API
def _endpoint() -> str:
    return os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")


def _get(url: str, token: str | None = None) -> bytes:
    token = token if token is not None else os.environ.get("HF_TOKEN")
    req = urllib.request.Request(url, headers={"User-Agent": "atse-local"})
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.read(8 << 20)
    except urllib.error.HTTPError as e:
        if e.code in (401, 403):                  # the Hub answers 401 for a repo that does not exist, too
            what = url.split("/api/models/")[-1].split("/revision")[0] if "/api/models/" in url else url
            raise SystemExit(f"{what}: not found on Hugging Face, or private / gated (if it is yours or you were "
                             f"given access, set HF_TOKEN)") from e
        if e.code == 404:
            raise SystemExit(f"not found on Hugging Face: {url.split('/api/models/')[-1].split('/revision')[0]}") from e
        raise SystemExit(f"{url}: HTTP {e.code}") from e
    except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
        raise SystemExit(f"cannot reach {_endpoint()}: {getattr(e, 'reason', e)}") from e


def repo_files(repo: str, revision: str = "main", token: str | None = None) -> tuple[str, dict[str, dict]]:
    """(commit sha, {path: {"bytes", "sha256"}}) of a model repo at `revision` (sha256 from LFS; None for small
    files stored in git)."""
    url = f"{_endpoint()}/api/models/{repo}/revision/{urllib.parse.quote(revision, safe='')}?blobs=true"
    info = json.loads(_get(url, token))
    files = {}
    for s in info.get("siblings") or []:
        p = s.get("rfilename") or ""
        if not p or p.startswith("/") or ".." in p.split("/") or "\\" in p:
            continue
        lfs = s.get("lfs") or {}
        files[p] = {"bytes": s.get("size") or lfs.get("size"), "sha256": lfs.get("sha256")}
    return info.get("sha") or revision, files


# ---------------------------------------------------------------------------------------------- files -> quants
def _slug(s: str) -> str:
    s = re.sub(r"[^a-z0-9._-]+", "-", s.lower()).strip("-.")
    return s[:64] or "model"


# files that belong to a model file next to them (not models themselves): the picture network, the n-gram table
COMPANIONS = ("-vision.atse", ".ngram.atse")


def companions(path: str, files: dict[str, dict]) -> list[dict]:
    """What to download with the model file `path`: its own companion (same name), else the only one in its folder."""
    out = []
    d, stem = os.path.dirname(path), path[: -len(".atse")]
    for end in COMPANIONS:
        there = [p for p in files if p.lower().endswith(end) and os.path.dirname(p) == d]
        p = stem + end if stem + end in there else there[0] if len(there) == 1 else None
        if p:
            out.append({"file": p, "as": "model" + end, "bytes": files[p]["bytes"], "sha256": files[p]["sha256"]})
    return out


def quants_from_files(repo: str, files: dict[str, dict]) -> dict[str, dict]:
    """{quant: catalog-style entry} for the .atse files of a repo (top-level and in folders). A sharded set is one
    entry with "shards" (the shard files) and "file" = its index. Quant names drop the repo's own name from the file
    name: repo 'qwen3-8b-atse', file 'qwen3-8b-int4.atse' -> 'int4'."""
    base = repo.split("/")[1].lower()
    stem_drop = [base.removesuffix("-atse") + "-", base + "-"]
    out: dict[str, dict] = {}
    groups: dict[tuple[str, str], list[str]] = {}
    for p in sorted(files):
        if not p.lower().endswith(".atse") or p.lower().endswith(COMPANIONS):
            continue
        d, name = os.path.dirname(p), os.path.basename(p)
        m = SHARD.match(name)
        if m:
            groups.setdefault((d, m.group(1)), []).append(p)
            continue
        stem = name[: -len(".atse")]
        q = stem.lower()
        for s in stem_drop:
            if q.startswith(s) and len(q) > len(s):
                q = q[len(s):]
                break
        q = _slug(q if not d else f"{d}-{q}")
        while q in out:
            q += "-2"
        e = {"repo": repo, "file": p, "bytes": files[p]["bytes"], "sha256": files[p]["sha256"]}
        for rp in (f"{p[:-len('.atse')]}.route.json", os.path.join(d, "route.json").replace("\\", "/").lstrip("/")):
            if rp in files:
                e["route"] = {"file": rp, "bytes": files[rp]["bytes"], "sha256": files[rp]["sha256"]}
                break
        extra = companions(p, files)
        if extra:
            e["with"] = extra
        out[q] = e
    for (d, prefix), shards in groups.items():
        # the index of shards <prefix>-000NN-of-000MM.atse is <prefix>.atse.index.json (model.atse.index.json for
        # model-000NN-...); the set must be complete
        idx = (f"{d}/" if d else "") + (f"{prefix}.atse.index.json" if prefix else INDEX)
        total = {int(SHARD.match(os.path.basename(x)).group(3)) for x in shards}
        if idx not in files or len(total) != 1 or len(shards) != total.pop():
            continue                                 # shards without their index, or an incomplete set
        q = _slug(f"{d}-{prefix}" if d else (prefix if prefix and prefix != "model" else "full"))
        while q in out:
            q += "-2"
        out[q] = {"repo": repo, "file": idx, "bytes": sum(files[s]["bytes"] or 0 for s in shards)
                  + (files[idx]["bytes"] or 0), "sha256": files[idx]["sha256"], "index_bytes": files[idx]["bytes"],
                  "shards": [{"file": s, "bytes": files[s]["bytes"], "sha256": files[s]["sha256"]} for s in shards],
                  "desc": f"{len(shards)} shards (the full model)"}
    return out


def _manifest(repo: str, rev: str, files: dict[str, dict], token: str | None) -> dict | None:
    """The repo's atse.json as a catalog model entry (files checked against the repo), or None."""
    if MANIFEST not in files:
        return None
    try:
        m = json.loads(_get(f"{_endpoint()}/{repo}/resolve/{rev}/{MANIFEST}", token))
    except ValueError as e:
        raise SystemExit(f"{repo}/{MANIFEST} is not valid JSON: {e}") from None
    if not isinstance(m, dict) or not isinstance(m.get("quants"), dict) or not m["quants"]:
        raise SystemExit(f"{repo}/{MANIFEST}: needs a 'quants' object (see `atse pull --help`)")
    quants = {}
    for q, e in m["quants"].items():
        if not isinstance(e, dict) or not store.NAME.match(str(q).lower()):
            raise SystemExit(f"{repo}/{MANIFEST}: bad entry {q!r}")
        f = e.get("file")
        if f not in files:
            raise SystemExit(f"{repo}/{MANIFEST}: {q} names {f!r}, which is not in the repo")
        e = {**e, "repo": repo, "bytes": e.get("bytes") or files[f]["bytes"], "sha256": e.get("sha256") or files[f]["sha256"]}
        r = e.get("route")
        if r:
            if not isinstance(r, dict) or r.get("file") not in files:
                raise SystemExit(f"{repo}/{MANIFEST}: {q}'s route file is not in the repo")
            e["route"] = {**r, "bytes": r.get("bytes") or files[r["file"]]["bytes"],
                          "sha256": r.get("sha256") or files[r["file"]]["sha256"]}
        extra = companions(f, files) if f.lower().endswith(".atse") else []
        if extra:
            e["with"] = extra
        quants[str(q).lower()] = e
    return {"title": str(m.get("title") or repo), "license": m.get("license"), "quants": quants}


def model_for(repo: str, cat: dict | None = None, revision: str = "main", token: str | None = None) -> tuple[str, dict]:
    """(local name, catalog-style model entry) for any Hub repo with ATSE files (see the module notes)."""
    if cat is not None:
        m = catalog_entry(cat, repo)
        if m is not None:
            return m["name"], m
    rev, files = repo_files(repo, revision, token)
    m = _manifest(repo, rev, files, token)
    if m is None:
        quants = quants_from_files(repo, files)
        if not quants:
            raise SystemExit(f"{repo} has no ATSE files (*.atse). ATSE runs only models in its own format; see "
                             f"https://huggingface.co/models?library=atse for repos that have them")
        m = {"title": repo, "quants": quants}
    for e in m["quants"].values():
        e["revision"] = rev                          # every file of one pull from the same commit
    return local_name(repo), {"name": local_name(repo), "published": True, "hub": True, **m}


def pick(m: dict, vram_free: int | None, ram_free: int | None) -> tuple[str, bool]:
    """The file to download when none is named. Entries with memory facts (catalog / atse.json) use catalog.pick.
    Plain file lists only know sizes: the largest single file that fits free VRAM (minus a margin) wins, else the
    smallest; a sharded full model is never picked by itself (it is the lossless copy: tens of GB)."""
    q = {k: e for k, e in m["quants"].items() if not e.get("shards")} or m["quants"]
    if any(e.get("min_vram_mib") or e.get("gpu_mib") for e in q.values()):
        return K.pick({**m, "quants": q}, vram_free, ram_free)
    room = (vram_free or 0) - K.VRAM_MARGIN_MIB - 512           # context + work buffers
    fit = [(K.size_mib(e), k) for k, e in q.items() if K.size_mib(e) and K.size_mib(e) <= room]
    if fit:
        return max(fit)[1], True
    return min(q.items(), key=lambda ke: K.size_mib(ke[1]) or 1 << 40)[0], False


def describe(m: dict) -> str:
    """One line per file, for messages."""
    return "\n".join(f"  {q:24s} {K.size_mib(e) / 1024:7.1f} GB  {e['file']}{'  ' + e['label'] if e.get('label') else ''}" for q, e in m["quants"].items())


def installed_for(repo: str, quant: str | None) -> list[dict]:
    """Installed models downloaded from `repo` (case-insensitive), optionally one quant."""
    return [x for x in store.installed() if (x.get("repo") or "").lower() == repo.lower()
            and (quant is None or x["quant"] == quant)]


def log(msg: str) -> None:
    print(msg, file=sys.stderr)
