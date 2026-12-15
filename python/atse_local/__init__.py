"""ATSE Local: run open models on your own computer with the ATSE engine.

Pick a ready ATSE model from the catalog (`atse-local pull`), or convert any Hugging Face model with the quant type
you choose (`atse-local convert`), then chat in the terminal (`run`) or serve an OpenAI-compatible API (`serve`).
`atse-local doctor` shows what your machine can run.

Licensed under the Apache License, Version 2.0.
"""
try:                                        # the installed package's version (atse-local ships in the atse wheel)
    from importlib.metadata import version as _v
    __version__ = _v("atse")
except Exception:  # noqa: BLE001 - running from a source tree without the package installed
    __version__ = "0.1.4"
