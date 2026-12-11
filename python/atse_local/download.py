"""Download one file from Hugging Face (or any URL) with resume and a sha256 check, standard library only.

The file is written to <dst>.part and renamed only after the hash matches. $HF_TOKEN is sent for gated repos;
$HF_ENDPOINT changes the host (mirrors).
"""
from __future__ import annotations

import hashlib
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

CHUNK = 1 << 20


def hf_url(repo: str, file: str, revision: str = "main") -> str:
    host = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    return f"{host}/{repo}/resolve/{urllib.parse.quote(revision)}/{urllib.parse.quote(file)}"


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(CHUNK * 8), b""):
            h.update(b)
    return h.hexdigest()


def _progress(done: int, total: int | None, t0: float, out) -> None:
    rate = done / max(1e-6, time.time() - t0) / 2**20
    if total:
        out.write(f"\r  {done / 2**20:,.0f} / {total / 2**20:,.0f} MiB  {100 * done / total:5.1f}%  {rate:6.1f} MiB/s ")
    else:
        out.write(f"\r  {done / 2**20:,.0f} MiB  {rate:6.1f} MiB/s ")
    out.flush()


def fetch(url: str, dst: str, sha256: str | None = None, size: int | None = None, token: str | None = None,
          retries: int = 5, out=sys.stderr) -> str:
    """Download `url` to `dst` (resuming a .part file), check size and sha256, return dst."""
    if os.path.exists(dst) and (sha256 is None or sha256_file(dst) == sha256):
        return dst
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    part = dst + ".part"
    token = token if token is not None else os.environ.get("HF_TOKEN")
    for attempt in range(retries):
        have = os.path.getsize(part) if os.path.exists(part) else 0
        req = urllib.request.Request(url, headers={"User-Agent": "atse-local"})
        if token:
            req.add_header("Authorization", f"Bearer {token}")
        if have:
            req.add_header("Range", f"bytes={have}-")
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                if have and r.status != 206:              # server ignored the range: start again
                    have = 0
                length = r.headers.get("Content-Length")
                total = (have + int(length)) if length else size
                t0, done = time.time(), have
                with open(part, "ab" if have else "wb") as f:
                    while True:
                        b = r.read(CHUNK)
                        if not b:
                            break
                        f.write(b)
                        done += len(b)
                        _progress(done, total, t0, out)
            out.write("\n")
            break
        except urllib.error.HTTPError as e:
            if e.code == 416:                              # already complete
                break
            if e.code in (401, 403):
                raise SystemExit(f"{url}: HTTP {e.code} (gated or private: set HF_TOKEN)") from e
            if e.code == 404:
                raise SystemExit(f"{url}: not found") from e
            if attempt == retries - 1:
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if attempt == retries - 1:
                raise
        time.sleep(min(30, 2 ** attempt))
    got = os.path.getsize(part)
    if size and got != size:
        raise SystemExit(f"{dst}: size {got} but the catalog says {size}; run the command again to resume")
    if sha256:
        h = sha256_file(part)
        if h != sha256:
            os.remove(part)
            raise SystemExit(f"{dst}: sha256 mismatch ({h}), the download was deleted; try again")
    os.replace(part, dst)
    return dst
