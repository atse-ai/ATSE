"""Hugging Face model -> ATSE file in the local store, with the quant type the user picks.

Steps: download the safetensors, config and tokenizer files (huggingface_hub; $HF_TOKEN for gated models) ->
convert (atse.convert, lossless or round-to-nearest quant; measured 4/8-bit mix; or GPTQ with calibration on the
GPU) -> verify the block hashes -> store as <name>/<quant>/model.atse with meta.json.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time

from . import quants as Q
from . import store

ALLOW = ["*.safetensors", "*.safetensors.index.json", "*.json", "*.model", "*.txt", "*.jinja", "*.tiktoken",
         "LICENSE*", "NOTICE*", "README.md"]


def fetch_source(repo_or_dir: str, revision: str | None = None) -> str:
    """A local model directory for `repo_or_dir` (downloads only the files the converter reads)."""
    if os.path.isdir(repo_or_dir):
        return repo_or_dir
    try:
        from huggingface_hub import snapshot_download
    except ImportError as e:
        raise SystemExit("converting from Hugging Face needs huggingface_hub: pip install huggingface_hub") from e
    return snapshot_download(repo_or_dir, revision=revision, allow_patterns=ALLOW,
                             token=os.environ.get("HF_TOKEN") or None)


def check_source(src: str) -> None:
    files = os.listdir(src)
    if not any(f.endswith(".safetensors") for f in files):
        raise SystemExit(f"{src} has no .safetensors weights (GGUF files: `atse gguf-import`; .bin/.pt: not supported)")
    if "config.json" not in files:
        raise SystemExit(f"{src} has no config.json")


def plan(src: str, quant: str, context: int = 4096) -> dict:
    if quant not in Q.QUANTS:
        raise SystemExit(f"unknown quant {quant!r}: {', '.join(Q.QUANTS)}")
    shape = Q.model_shape(Q.read_config(src))
    row = next(r for r in Q.table(shape, context) if r["quant"] == quant)
    return {"shape": shape, **row}


def convert(src: str, dst: str, quant: str, *, python: str = sys.executable, log=print) -> dict:
    """Write `dst` from the model directory `src`. Returns the converter's report (or {} for the GPTQ path)."""
    spec = Q.QUANTS[quant]
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    tmp = dst + ".tmp"
    if spec["how"] in ("lossless", "convert", "mixed"):
        import atse
        kw = {}
        if spec["how"] == "convert":
            kw["quant"] = spec["quant"]
        elif spec["how"] == "mixed":
            from atse.optimize import plan_mixed_precision
            log(f"measuring per-tensor error for a {spec['target_bits']}-bit mix (CPU)...")
            kw["quant_plan"] = plan_mixed_precision(src, target_bits=spec["target_bits"])["plan"]
        rep = atse.convert(src, tmp, **kw)
    else:
        cmd = [python, "-m", "atse", "quantize", src, tmp, "--method", spec["method"]]
        if spec.get("vq_bits"):
            cmd += ["--bits", str(spec["vq_bits"])]
        log("calibrated quantization on the GPU: this can take a while")
        r = subprocess.run(cmd)
        if r.returncode != 0:
            raise SystemExit(f"quantization failed (exit {r.returncode})")
        rep = {}
    os.replace(tmp, dst)
    return rep if isinstance(rep, dict) else {}


def run(repo_or_dir: str, quant: str, name: str | None = None, *, revision: str | None = None,
        verify: bool = True, force: bool = False, log=print) -> str:
    name = name or store.slug(repo_or_dir)
    store.parse_ref(f"{name}:{quant}")
    dst = store.model_path(name, quant)
    if os.path.exists(dst) and not force:
        raise SystemExit(f"{name}:{quant} is already installed ({dst}); --force converts again")
    t0 = time.time()
    log(f"getting {repo_or_dir} ...")
    src = fetch_source(repo_or_dir, revision)
    check_source(src)
    p = plan(src, quant)
    log(f"{quant}: {Q.QUANTS[quant]['desc']}; about {p['weights_mib']:,} MiB of weights, "
        f"{p['need_mib']:,} MiB to run at 4K context")
    convert(src, dst, quant, log=log)
    if verify:
        import atse
        rep = atse.load(dst).verify(raise_on_error=False)
        if not rep.get("ok"):
            os.remove(dst)
            raise SystemExit(f"verification failed: {rep}")
    store.write_meta(name, quant, {"source": repo_or_dir, "revision": revision, "kind": "converted",
                                   "seconds": round(time.time() - t0, 1), "estimate_mib": p["need_mib"]})
    log(f"done: {name}:{quant} ({os.path.getsize(dst) / 2**20:,.0f} MiB) in {time.time() - t0:,.0f} s")
    return dst
