"""Local model store: ~/.atse (or $ATSE_HOME)/models/<name>/<quant>/model.atse + meta.json."""
from __future__ import annotations

import json
import os
import re
import shutil
import time

NAME = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")


def home() -> str:
    return os.path.abspath(os.environ.get("ATSE_HOME") or os.path.join(os.path.expanduser("~"), ".atse"))


def models_dir() -> str:
    return os.path.join(home(), "models")


def parse_ref(ref: str) -> tuple[str, str | None]:
    """'qwen3-8b:b4' -> ('qwen3-8b', 'b4'); 'qwen3-8b' -> ('qwen3-8b', None)."""
    name, _, quant = ref.strip().lower().partition(":")
    if not NAME.match(name) or (quant and not NAME.match(quant)):
        raise ValueError(f"bad model name {ref!r}: use letters, digits, '.', '_' or '-' (e.g. qwen3-8b:b4)")
    return name, quant or None


def slug(hf_repo: str) -> str:
    """'Qwen/Qwen4-8B' -> 'qwen4-8b' (a local name for a converted model)."""
    s = re.sub(r"[^a-z0-9._-]+", "-", hf_repo.split("/")[-1].lower()).strip("-.")
    return s[:64] or "model"


def model_dir(name: str, quant: str) -> str:
    return os.path.join(models_dir(), name, quant)


def model_path(name: str, quant: str) -> str:
    return os.path.join(model_dir(name, quant), "model.atse")


def write_meta(name: str, quant: str, meta: dict) -> None:
    d = model_dir(name, quant)
    os.makedirs(d, exist_ok=True)
    meta = {"name": name, "quant": quant, "added": time.strftime("%Y-%m-%d %H:%M:%S"), **meta}
    tmp = os.path.join(d, "meta.json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    os.replace(tmp, os.path.join(d, "meta.json"))


def installed() -> list[dict]:
    """Every complete local model (a model.atse plus meta.json), sorted by name and quant."""
    out = []
    root = models_dir()
    if not os.path.isdir(root):
        return out
    for name in sorted(os.listdir(root)):
        for quant in sorted(os.listdir(os.path.join(root, name)) if os.path.isdir(os.path.join(root, name)) else []):
            d = os.path.join(root, name, quant)
            p, mp = os.path.join(d, "model.atse"), os.path.join(d, "meta.json")
            if os.path.isfile(p) and os.path.isfile(mp):
                with open(mp, encoding="utf-8") as f:
                    meta = json.load(f)
                meta.update(path=p, bytes=sum(os.path.getsize(os.path.join(d, x)) for x in os.listdir(d)))
                out.append(meta)
    return out


def resolve(ref: str) -> str:
    """A model reference -> the .atse path: an existing file path, or name[:quant] from the store (the only quant
    installed, when no quant is given)."""
    if os.path.isfile(ref):
        return os.path.abspath(ref)
    name, quant = parse_ref(ref)
    have = [m for m in installed() if m["name"] == name and (quant is None or m["quant"] == quant)]
    if not have:
        raise SystemExit(f"{ref} is not installed: see `atse-local list`, `atse-local pull` or `atse-local convert`")
    if len(have) > 1:
        raise SystemExit(f"{name} is installed as {', '.join(m['quant'] for m in have)}: say which, e.g. "
                         f"{name}:{have[0]['quant']}")
    return have[0]["path"]


def remove(ref: str) -> list[str]:
    name, quant = parse_ref(ref)
    gone = []
    for m in installed():
        if m["name"] == name and (quant is None or m["quant"] == quant):
            shutil.rmtree(os.path.dirname(m["path"]))
            gone.append(f"{m['name']}:{m['quant']}")
    parent = os.path.join(models_dir(), name)
    if os.path.isdir(parent) and not os.listdir(parent):
        os.rmdir(parent)
    return gone
