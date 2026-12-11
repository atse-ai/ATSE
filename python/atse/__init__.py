"""ATSE — Adaptive Tensor Storage & Execution.

>>> import atse
>>> model = atse.load("model.atse")
>>> print(model.info())
>>> model.verify()
>>> model.benchmark()
"""
from . import _atse
from .model import (AtseError, CorruptFileError, Model, ModelInfo, Writer, convert, export_safetensors,
                    load, save)

__version__ = _atse.__version__
FORMAT_VERSION = _atse.FORMAT_VERSION

__all__ = [
    "AtseError", "CorruptFileError", "Model", "ModelInfo", "Writer", "convert", "export_safetensors",
    "load", "save",
    "FORMAT_VERSION", "__version__",
]
