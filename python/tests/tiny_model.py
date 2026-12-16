"""Test helper: write a tiny Hugging Face model folder (``save_pretrained`` output) as an ATSE file.

Tensors are stored unchanged (bf16 stays bf16), and the folder's JSON / text files (config.json, ...) are embedded
under the reserved ``atse.file/`` prefix, the way ATSE model files carry them. Only for the tests' tiny random models.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

import atse

EMBED = (".json", ".txt", ".jinja", ".model")


def write_atse(src: str | Path, dst: str | Path) -> Path:
    from safetensors.torch import load_file

    src, dst = Path(src), Path(dst)
    with atse.Writer(dst) as w:
        for f in sorted(src.iterdir()):
            if f.suffix in EMBED and f.name != "model.safetensors.index.json":
                w.add(atse._atse.FILE_TENSOR_PREFIX + f.name, np.frombuffer(f.read_bytes(), np.uint8))
        for f in sorted(src.glob("*.safetensors")):
            for name, t in load_file(f).items():
                w.add(name, t)
    return dst
