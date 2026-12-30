"""The any-GPU engine (portable/: AMD, Intel, Apple and older NVIDIA cards through Vulkan / DX12 / Metal) with the calls
that atse.chat and the model server make on the CUDA engine.

The engine is a program of its own, `atse-anygpu`; this module starts it and talks to it over its stdin / stdout
(portable/src/worker.rs). Not available here, compared with the CUDA engine: several users at once, mixture-of-experts
models, answers bound to a JSON schema, drafts.
"""
from __future__ import annotations

import collections
import json
import os
import shutil
import subprocess
import threading
from typing import Any, Callable, Sequence

from ._atse import AtseError

EXE = "atse-anygpu.exe" if os.name == "nt" else "atse-anygpu"


def find() -> str | None:
    """The engine program: $ATSE_ANYGPU, a source tree's build, the one inside the package (release wheels), or
    the PATH."""
    here = os.path.dirname(os.path.abspath(__file__))
    for p in (os.environ.get("ATSE_ANYGPU"), os.path.join(here, "..", "..", "portable", "target", "release", EXE),
              os.path.join(here, "lib", EXE)):
        if p and os.path.isfile(p):
            if os.name != "nt" and not os.access(p, os.X_OK):
                try:                                     # some unpackers drop the executable bit
                    os.chmod(p, 0o755)
                except OSError:
                    continue
            return os.path.abspath(p)
    return shutil.which("atse-anygpu")


def _flags() -> int:
    return subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0


def devices(timeout: float = 20.0) -> list[dict[str, Any]]:
    """Graphics adapters the engine can use: index, name, backend (Vulkan, Dx12, Metal), kind, driver. Empty when the
    engine is not installed or no driver answers."""
    exe = find()
    if not exe:
        return []
    try:
        r = subprocess.run([exe, "devices", "--json"], capture_output=True, text=True, encoding="utf-8",
                           timeout=timeout, creationflags=_flags())
        return json.loads(r.stdout) if r.returncode == 0 else []
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return []


class Engine:
    """One loaded model. `_e` is the object itself: chat and server call the native engine through that name."""

    def __init__(self, path: str | os.PathLike, *, device: int = 0, max_tokens: int = 4096, prefill_chunk: int = 256,
                 snapshots: int | None = None, rope_yarn: dict | None = None, **_cuda_only: Any):
        exe = find()
        if not exe:
            raise AtseError("the any-GPU engine (atse-anygpu) is not installed")
        if rope_yarn:
            raise AtseError("the any-GPU engine does not run contexts longer than the model was trained for")
        if snapshots is None:
            snapshots = int(os.environ.get("ATSE_HYB_SNAPSHOTS") or 0)
        self._id = 0
        self._lock = threading.Lock()
        self._err: collections.deque[str] = collections.deque(maxlen=20)
        self._p = subprocess.Popen(
            [exe, "worker", os.fspath(path), "--device", str(device), "--ctx", str(max_tokens),
             "--chunk", str(min(prefill_chunk, 256)), "--snapshots", str(snapshots)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=_flags())
        self._log = threading.Thread(target=self._drain, name="atse-anygpu-log", daemon=True)
        self._log.start()
        first = self._read()
        if "ready" not in first:
            self.close()
            raise AtseError(first.get("error") or "the any-GPU engine did not start")
        self._info = first["ready"]
        self._e = self

    # ---- the process
    def _drain(self) -> None:
        for line in self._p.stderr:
            self._err.append(line.decode("utf-8", "replace").rstrip())

    def _read(self) -> dict[str, Any]:
        line = self._p.stdout.readline()
        if not line:
            code = self._p.wait()
            self._log.join(2)
            said = [x for x in self._err if x.strip() and not x.startswith("note:")]
            if any("out of memory" in x.lower() for x in said):      # the driver's word for it, from any allocation
                raise AtseError("not enough GPU memory: close programs that use the GPU, or pick a smaller file or context")
            raise AtseError(f"the any-GPU engine stopped (exit code {code}): " + " | ".join(said[-3:]))
        return json.loads(line)

    def _send(self, msg: dict[str, Any]) -> None:
        try:
            self._p.stdin.write(json.dumps(msg).encode("ascii") + b"\n")
            self._p.stdin.flush()
        except OSError as e:
            raise AtseError("the any-GPU engine stopped: " + " | ".join(list(self._err)[-3:])) from e

    def _call(self, op: str, on_token: Callable[[int, bool], Any] | None = None, **args: Any) -> Any:
        with self._lock:
            self._id += 1
            rid, stopped, failed = self._id, False, None
            self._send({"id": rid, "op": op, **args})
            while True:
                m = self._read()
                if "t" in m:
                    # as the native engine: a false return ends the answer, an exception too (raised after it has ended)
                    if on_token is not None and not stopped:
                        try:
                            go = on_token(m["t"], m["f"])
                        except BaseException as e:  # noqa: BLE001
                            go, failed = False, e
                        if go is not None and not go:
                            stopped = True
                            self._send({"op": "cancel", "of": rid})
                    continue
                if failed is not None:
                    raise failed
                if "error" in m:
                    raise AtseError(m["error"])
                return m["ok"]

    def close(self) -> None:
        p = getattr(self, "_p", None)
        if p is None or p.poll() is not None:
            return
        try:
            p.stdin.close()                      # the program ends with its input
            p.wait(5)
        except (OSError, subprocess.TimeoutExpired):
            p.kill()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:  # noqa: BLE001 - interpreter shutdown
            pass

    # ---- the engine's calls
    def info(self) -> dict[str, Any]:
        return {"mtp": False, "kvc8": False, "rope_scaling": None, "max_position_embeddings": None, **self._info}

    def seq_len(self) -> int:
        return self._call("rewind_target", common=1 << 40)

    def rewind_target(self, common: int) -> int:
        return self._call("rewind_target", common=int(common))

    def truncate(self, keep: int) -> None:
        self._call("truncate", keep=int(keep))

    def feed(self, tokens: Sequence[int]) -> None:
        self._call("feed", tokens=list(tokens))

    def snapshot(self) -> bool:
        return self._call("snapshot")

    def set_anti_loop(self, **_kw: Any) -> None:
        """DRY and the loop detector belong to the CUDA engine; accepted so a chat profile that names them still runs."""

    def set_tokenizer(self, *_a: Any) -> None:
        """Only needed for JSON schemas, which this engine does not have (check_schema)."""

    def check_schema(self, _schema: str) -> None:
        raise ValueError("answers in a fixed JSON format need the CUDA engine (an NVIDIA card)")

    def continue_generate(self, keep: int, tokens: Sequence[int], max_new_tokens: int, temperature: float = 0.0,
                          top_k: int = 0, top_p: float = 1.0, min_p: float = 0.0, presence_penalty: float = 0.0,
                          seed: int = 0, stop: Sequence[int] | None = None, think_end: int | None = None,
                          think_budget: int | None = None, think_force: Sequence[int] | None = None,
                          think_start: int | None = None, think_open: bool = False, on_token=None, *,
                          schema: str | None = None, **_drafts: Any) -> tuple[list[int], dict[str, Any]]:
        """As the native engine's. Draft options are ignored: they change the speed, not the answer."""
        if schema is not None:
            self.check_schema(schema)
        think = None if think_end is None else {"start": think_start, "end": think_end, "budget": think_budget,
                                                "force": list(think_force or []), "open": bool(think_open)}
        st = self._call("generate", on_token, keep=int(keep), tokens=list(tokens), max_new=int(max_new_tokens),
                        temperature=temperature, top_k=top_k, top_p=top_p, min_p=min_p, presence_penalty=presence_penalty,
                        seed=seed, stop=list(stop or []), think=think)
        return st.pop("tokens"), st
