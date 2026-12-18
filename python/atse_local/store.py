"""Local model store: <models folder>/<name>/<quant>/model.atse + meta.json.

Folders (0.1.5): the models folder is ~/.atse/models unless the user picked another (`atse config models-dir`, the
terminal app's /set models-dir, the desktop app's settings, the installer's -ModelsDir / --models-dir), saved in
~/.atse/config.json; $ATSE_MODELS_DIR overrides it, $ATSE_HOME moves ~/.atse itself (settings and the default models
folder). Users get models only as ready ATSE files: from the catalog, or (12-18) from any Hugging Face repo that has
them (hub.py; stored as <user>--<repo>); there is no conversion in the app. A sharded model (the full bf16 copies) keeps
its shards and model.atse.index.json in place of model.atse.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import time

NAME = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
INDEX = "model.atse.index.json"


def home() -> str:
    return os.path.abspath(os.environ.get("ATSE_HOME") or os.path.join(os.path.expanduser("~"), ".atse"))


CONFIG = "config.json"
GB = 1 << 30
SPACE_MARGIN = 1 * GB                     # left free after a download / conversion (the OS and other programs need room)


def config_path() -> str:
    return os.path.join(home(), CONFIG)


def load_config() -> dict:
    try:
        with open(config_path(), encoding="utf-8") as f:
            c = json.load(f)
        return c if isinstance(c, dict) else {}
    except (OSError, ValueError):
        return {}


def save_config(**kv) -> dict:
    """Set keys in config.json (a value of None removes the key); returns the new config."""
    c = load_config()
    for k, v in kv.items():
        if v is None:
            c.pop(k, None)
        else:
            c[k] = v
    os.makedirs(home(), exist_ok=True)
    tmp = config_path() + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(c, f, indent=1)
    os.replace(tmp, config_path())
    return c


def default_models_dir() -> str:
    return os.path.join(home(), "models")


def models_dir() -> str:
    d = os.environ.get("ATSE_MODELS_DIR") or load_config().get("models_dir")
    return os.path.abspath(os.path.expanduser(d)) if d else default_models_dir()


def models_dir_source() -> str:
    """Where the models folder comes from: 'env' ($ATSE_MODELS_DIR), 'config' or 'default'."""
    if os.environ.get("ATSE_MODELS_DIR"):
        return "env"
    return "config" if load_config().get("models_dir") else "default"


def _existing(path: str) -> str:
    p = os.path.abspath(path)
    while not os.path.exists(p):
        parent = os.path.dirname(p)
        if parent == p:
            break
        p = parent
    return p


def free_bytes(path: str) -> int:
    """Free bytes on the drive that holds `path` (or would hold it: the nearest existing parent)."""
    return shutil.disk_usage(_existing(path)).free


def fmt_gb(n: int) -> str:
    return f"{n / GB:,.1f} GB"


def check_space(path: str, need: int, what: str) -> None:
    """Stop with a clear message when the drive of `path` lacks `need` bytes plus a margin."""
    free = free_bytes(path)
    if need + SPACE_MARGIN > free:
        raise SystemExit(f"not enough disk space for {what}: needs {fmt_gb(need)} (+{fmt_gb(SPACE_MARGIN)} to spare), "
                         f"{_existing(path)} has {fmt_gb(free)} free. Free some space or pick a folder on another "
                         f"drive: atse config models-dir <folder> (and atse move-models <folder> for the models you "
                         f"have)")


def check_folder(path: str) -> str:
    """Make `path` (absolute) if needed and check it can be written; returns it. For a user-chosen folder."""
    p = os.path.abspath(os.path.expanduser(path.strip().strip('"')))
    try:
        os.makedirs(p, exist_ok=True)
        probe = os.path.join(p, f".atse-write-test-{os.getpid()}")
        with open(probe, "w") as f:
            f.write("ok")
        os.remove(probe)
    except OSError as e:
        raise SystemExit(f"cannot use {p}: {e.strerror or e}") from e
    return p


def set_models_dir(path: str | None) -> str:
    """Save the models folder (None: back to the default); returns the folder in use. Models already in the old
    folder stay there: `move_models` moves them."""
    if path is None:
        save_config(models_dir=None)
    else:
        save_config(models_dir=check_folder(path))
    return models_dir()


def parse_ref(ref: str) -> tuple[str, str | None]:
    """'qwen3-8b:b4' -> ('qwen3-8b', 'b4'); 'qwen3-8b' -> ('qwen3-8b', None). The Hugging Face repo id works too
    (the Hub's "Use this model" button gives it): 'atse-ai/qwen3-8b-atse[:b4]', also as an hf.co / huggingface.co
    link, is 'qwen3-8b[:b4]' (our repos are named <name>-atse)."""
    ref = ref.strip().lower()
    for p in ("https://", "http://", "huggingface.co/", "hf.co/"):
        ref = ref.removeprefix(p)
    org, slash, rest = ref.rstrip("/").partition("/")
    base, colon, q = rest.partition(":")
    if slash and NAME.match(org) and base.endswith("-atse") and "/" not in base:
        ref = base.removesuffix("-atse") + colon + q
    name, _, quant = ref.partition(":")
    if not NAME.match(name) or (quant and not NAME.match(quant)):
        raise ValueError(f"bad model name {ref!r}: use letters, digits, '.', '_' or '-' (e.g. qwen3-8b:b4)")
    return name, quant or None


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
            if not os.path.isfile(p):
                p = os.path.join(d, INDEX)             # a sharded model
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
    have = _matching(ref)
    name = have[0]["name"] if have else ref
    if not have:
        raise SystemExit(f"{ref} is not installed: see `atse list` or `atse pull {ref}`")
    if len(have) > 1:
        raise SystemExit(f"{name} is installed as {', '.join(m['quant'] for m in have)}: say which, e.g. "
                         f"{name}:{have[0]['quant']}")
    return have[0]["path"]


def _matching(ref: str) -> list[dict]:
    """Installed models a reference names: name[:quant] (catalog names; also our repos' ids, parse_ref), or (12-18)
    any Hub repo id user/repo[:quant], matched by the repo saved in meta.json when it was downloaded."""
    from . import hub
    r = hub.parse_repo(ref)
    if r:
        have = hub.installed_for(*r)
        if have:
            return have
    try:
        name, quant = parse_ref(ref)
    except ValueError:
        if r:
            return []
        raise
    return [m for m in installed() if m["name"] == name and (quant is None or m["quant"] == quant)]


def remove(ref: str) -> list[str]:
    gone = []
    for m in _matching(ref):
        shutil.rmtree(os.path.dirname(m["path"]))
        gone.append(f"{m['name']}:{m['quant']}")
        parent = os.path.join(models_dir(), m["name"])
        if os.path.isdir(parent) and not os.listdir(parent):
            os.rmdir(parent)
    return gone


def _same(a: str, b: str) -> bool:
    return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


def _inside(child: str, parent: str) -> bool:
    c, p = os.path.normcase(os.path.abspath(child)), os.path.normcase(os.path.abspath(parent))
    return c.startswith(p.rstrip(os.sep) + os.sep)


def _sha256(path: str) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def move_models(dst: str, log=print, force_copy: bool = False) -> list[str]:
    """Move every installed model to the folder `dst` and make it the models folder. Same drive: renamed (instant).
    Another drive: the free space is checked first, each model is copied, the copy checked (size, and the sha256 the
    model was downloaded with when there is one), and only then the original deleted; a failure leaves the original
    in place. Returns the moved models as name:quant."""
    src = models_dir()
    dst = check_folder(dst)
    if _same(src, dst):
        raise SystemExit(f"the models are already in {dst}")
    if _inside(dst, src) or _inside(src, dst):
        raise SystemExit(f"pick a folder that is neither inside {src} nor contains it")
    have = installed()
    total = sum(m["bytes"] for m in have)
    same_drive = not force_copy and os.path.exists(src) and os.stat(src).st_dev == os.stat(dst).st_dev
    if have and not same_drive:
        check_space(dst, total, f"moving {len(have)} model(s)")
    moved: list[str] = []
    try:
        _move_each(have, dst, same_drive, moved, log)
    except (OSError, SystemExit) as e:
        if moved:
            msg = (f"{e}\n{len(moved)} model(s) were moved to {dst} before this ({', '.join(moved)}); run the same "
                   f"command again to move the rest (the folder setting changes once all are moved)")
            raise SystemExit(msg) from e
        raise
    if os.environ.get("ATSE_MODELS_DIR"):
        log("note: $ATSE_MODELS_DIR is set and overrides the saved folder; change or remove it to use " + dst)
    save_config(models_dir=None if _same(dst, default_models_dir()) else dst)
    return moved


def _move_each(have: list[dict], dst: str, same_drive: bool, moved: list[str], log) -> None:
    for m in have:
        name, quant = m["name"], m["quant"]
        a = os.path.dirname(m["path"])
        b = os.path.join(dst, name, quant)
        if os.path.exists(b):
            raise SystemExit(f"{b} already exists: remove it or pick another folder ({len(moved)} moved so far)")
        os.makedirs(os.path.dirname(b), exist_ok=True)
        log(f"moving {name}:{quant} ({fmt_gb(m['bytes'])}) to {b}")
        if same_drive:
            os.rename(a, b)
        else:
            tmp = b + ".moving"
            shutil.rmtree(tmp, ignore_errors=True)
            shutil.copytree(a, tmp)
            for f in os.listdir(a):
                if os.path.getsize(os.path.join(a, f)) != os.path.getsize(os.path.join(tmp, f)):
                    shutil.rmtree(tmp, ignore_errors=True)
                    raise SystemExit(f"copy of {name}:{quant} is incomplete ({f}); the original is unchanged")
            if m.get("sha256"):
                log("  checking the copy (sha256)...")
                if _sha256(os.path.join(tmp, os.path.basename(m["path"]))) != m["sha256"]:
                    shutil.rmtree(tmp, ignore_errors=True)
                    raise SystemExit(f"copy of {name}:{quant} does not match its sha256; the original is unchanged")
            os.rename(tmp, b)
            shutil.rmtree(a)
        parent = os.path.dirname(a)
        if os.path.isdir(parent) and not os.listdir(parent):
            os.rmdir(parent)
        moved.append(f"{name}:{quant}")
