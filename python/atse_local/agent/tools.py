"""The agent's tools. They work in one folder and nowhere else.

- A path that leads out of the folder is refused, also through a link inside it.
- A file is changed only after it was read, and only where the old text matches exactly one place.
- Every file is remembered before its first change: Changes.undo() puts a whole job back, byte for byte.
- A command runs only when the user says yes to that command. What it changes cannot be undone, and the question says so.
"""
from __future__ import annotations

import difflib
import fnmatch
import os
import re
import shutil
import signal
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

SKIP = {".git", "node_modules", "__pycache__", ".venv", "venv", ".mypy_cache", ".pytest_cache", ".idea", "target"}
MAX_BYTES = 2_000_000
MAX_LINE = 1000

# Refused even when the user would say yes: nothing an agent does in one folder needs them.
NEVER = [re.compile(p, f) for p, f in (
    (r"\brm\s+(-[\w-]+\s+)*-\w*[rR]\w*\s+(-[\w-]+\s+)*[\"']?(/|/\*|~/?|\$HOME|[a-zA-Z]:[\\/]?)[\"']?(\s|$)", 0),
    (r"\bmkfs(\.\w+)?\b", 0),
    (r"\bdd\s+.*\bof=/dev/", 0),
    (r":\(\)\s*\{\s*:\|:&\s*\};:", 0),
    (r"\bformat\s+[a-z]:", re.I),
    (r"\b(del|erase|rd|rmdir)\b.*\s/s\b.*\s[\"']?[a-z]:\\?[\"']?\s*$", re.I),
    (r"\bRemove-Item\b(?=.*-Recurse\b).*\s[\"']?([a-z]:\\?|~|\$HOME|\$env:USERPROFILE|/)[\"']?(\s|$)", re.I),
    (r">\s*/dev/(sd|nvme|hd)", 0),
)]


class ToolError(Exception):
    """Told to the model, which can correct itself."""


@dataclass
class Changes:
    """Files as they were before the job's first change (None: there was no file)."""
    before: dict[Path, bytes | None] = field(default_factory=dict)
    after: dict[Path, bytes] = field(default_factory=dict)

    def edited_since(self) -> list[Path]:
        """Files somebody else changed after the agent wrote them: undoing would lose that."""
        return [p for p, b in self.after.items() if not p.is_file() or p.read_bytes() != b]

    def undo(self) -> list[Path]:
        for p, b in self.before.items():
            if b is None:
                p.unlink(missing_ok=True)
            else:
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b)
        done = list(self.before)
        self.before, self.after = {}, {}
        return done


class Folder:
    """The folder, what was read of it, and what was changed in it."""

    def __init__(self, root: str | os.PathLike[str]):
        self.root = Path(root).resolve(strict=True)
        if not self.root.is_dir():
            raise NotADirectoryError(str(root))
        self.read: set[Path] = set()
        self.changes = Changes()

    def path(self, given: Any) -> Path:
        s = str(given or ".").strip()
        if "\0" in s or s.startswith(("\\\\", "//")):
            raise ToolError(f"not a path in the folder: {s!r}")
        try:
            p = (self.root / os.path.expanduser(s)).resolve()       # follows links, so a link that leads out is caught
        except (OSError, RuntimeError, ValueError) as e:
            raise ToolError(f"bad path {s!r}: {e}") from None
        if p != self.root and self.root not in p.parents:
            raise ToolError(f"{s} is outside the folder. Only files inside it can be used.")
        # Windows: "file.txt:stream" and device names such as NUL are not files of the folder
        for part in p.relative_to(self.root).parts if os.name == "nt" else ():
            if ":" in part or re.fullmatch(r"(?i)(con|prn|aux|nul|com\d|lpt\d)(\..*)?", part):
                raise ToolError(f"not a file name: {part}")
        return p

    def name(self, p: Path) -> str:
        return p.relative_to(self.root).as_posix() or "."

    def write(self, p: Path, data: bytes) -> None:
        if p not in self.changes.before:
            self.changes.before[p] = p.read_bytes() if p.is_file() else None
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        self.changes.after[p] = data
        self.read.add(p)

    def files(self, top: Path):
        """Every file below `top`; links are not followed, so none leads out."""
        if top.is_file():
            yield top
            return
        for d, dirs, names in os.walk(top):
            dirs[:] = sorted(x for x in dirs if x not in SKIP)
            for n in sorted(names):
                p = Path(d) / n
                if not p.is_symlink():
                    yield p


def _text(p: Path) -> str:
    data = p.read_bytes()
    if b"\0" in data[:8192]:
        raise ToolError(f"{p.name} is not a text file")
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        raise ToolError(f"{p.name} is not UTF-8 text; it can only be used with a command") from None


def shorten(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    tail = limit * 3 // 10
    return f"{text[:limit - tail]}\n... [{len(text) - limit} characters left out] ...\n{text[-tail:]}"


def difference(old: str, new: str, name: str) -> str:
    return "".join(difflib.unified_diff(old.splitlines(True), new.splitlines(True), f"a/{name}", f"b/{name}", n=2))


# ---- the tools: (folder, arguments) -> text for the model
def list_files(f: Folder, path: str = ".") -> str:
    p = f.path(path)
    if not p.is_dir():
        raise ToolError(f"{path} is not a folder")
    rows = []
    for e in sorted(p.iterdir(), key=lambda x: (not x.is_dir(), x.name.lower())):
        if e.name not in SKIP:
            rows.append(f"{e.name}/" if e.is_dir() else f"{e.name}  ({e.lstat().st_size} bytes)")
    return "\n".join(rows[:300] + ([f"... and {len(rows) - 300} more"] if len(rows) > 300 else [])) or "(empty)"


def find_files(f: Folder, pattern: str, path: str = ".") -> str:
    hits, top = [], f.path(path)
    for p in f.files(top):
        rel = f.name(p)
        if any(fnmatch.fnmatch(x, pattern) for x in (rel, p.name)) or pattern.startswith("**/") and fnmatch.fnmatch(rel, pattern[3:]):
            hits.append(rel)
            if len(hits) == 200:
                return "\n".join(hits) + "\n... (only the first 200)"
    return "\n".join(hits) or "no file matches"


def search(f: Folder, text: str, path: str = ".", files: str = "", ignore_case: bool = False) -> str:
    try:
        rx = re.compile(text, re.I if ignore_case else 0)
    except re.error:
        rx = re.compile(re.escape(text), re.I if ignore_case else 0)     # meant as plain text
    out, until = [], time.monotonic() + 20
    for p in f.files(f.path(path)):
        if files and not fnmatch.fnmatch(p.name, files):
            continue
        if time.monotonic() > until:
            return "\n".join([*out, "... (stopped after 20 s: search a smaller folder)"])
        try:
            data = p.read_bytes() if p.stat().st_size <= MAX_BYTES else b"\0"
        except OSError:
            continue
        if b"\0" in data[:8192]:
            continue
        for n, line in enumerate(data.decode("utf-8", "replace").splitlines(), 1):
            if rx.search(line[:10_000]):
                out.append(f"{f.name(p)}:{n}: {line.strip()[:300]}")
                if len(out) == 100:
                    return "\n".join(out) + "\n... (only the first 100: search for something more exact)"
    return "\n".join(out) or "nothing found"


def read_file(f: Folder, path: str, first_line: int = 1, lines: int = 1500) -> str:
    p = f.path(path)
    if p.is_dir():
        raise ToolError(f"{path} is a folder: use list_files")
    if not p.is_file():
        raise ToolError(f"there is no file {path}")
    if p.stat().st_size > MAX_BYTES:
        raise ToolError(f"{path} is too large ({p.stat().st_size} bytes): use search")
    all_lines = _text(p).splitlines()
    a, n = max(1, int(first_line or 1)), max(1, int(lines or 1500))
    part = all_lines[a - 1:a - 1 + n]
    f.read.add(p)
    more = f"\n[lines {a}-{a + len(part) - 1} of {len(all_lines)}]" if a > 1 or a - 1 + n < len(all_lines) else ""
    return ("\n".join(f"{i:5}\t{x[:MAX_LINE]}" for i, x in enumerate(part, a)) or "(empty)") + more


def planned(f: Folder, name: str, args: dict[str, Any]) -> tuple[Path, str, str]:
    """What write_file / edit_file would do: the file, its text now, its text after."""
    p = f.path(args.get("path"))
    if p.is_dir():
        raise ToolError(f"{args.get('path')} is a folder")
    there = p.is_file()
    if there and p not in f.read:
        raise ToolError(f"read {args.get('path')} first")
    old = p.read_bytes().decode("utf-8", "replace") if there else ""
    if name == "write_file":
        return p, old, str(args.get("content") or "")
    if not there:
        raise ToolError(f"there is no file {args.get('path')}: use write_file to make one")
    old = _text(p)
    a, b = str(args.get("old_text") or ""), str(args.get("new_text") or "")
    if "\r\n" in old and "\r\n" not in a:                 # Windows line ends stay
        a, b = a.replace("\n", "\r\n"), b.replace("\n", "\r\n")
    if not a:
        raise ToolError("old_text is empty")
    n = old.count(a)
    if n == 0:
        raise ToolError("old_text is not in the file. Read it again and copy the text exactly, without the line numbers.")
    if n > 1 and not args.get("everywhere"):
        raise ToolError(f"old_text is in {n} places: add the lines around it, or set everywhere to true")
    return p, old, old.replace(a, b)


def _change(name: str) -> Callable[..., str]:
    def run(f: Folder, **args: Any) -> str:
        p, old, new = planned(f, name, args)
        made = not p.exists()
        f.write(p, new.encode("utf-8"))
        return f"{'made' if made else 'changed'} {f.name(p)} ({len(new.splitlines())} lines)"
    return run


def _shell(command: str) -> list[str]:
    if os.name == "nt":
        ps = shutil.which("pwsh") or shutil.which("powershell") or "powershell"
        utf8 = "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; "
        return [ps, "-NoProfile", "-NonInteractive", "-Command", utf8 + command]
    return [shutil.which("bash") or "/bin/sh", "-c", command]


def _end(proc: subprocess.Popen) -> None:
    """The command and everything it started."""
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True, check=False)
        else:
            os.killpg(proc.pid, signal.SIGKILL)
    except OSError:
        pass
    proc.kill()


def forbidden(command: str) -> bool:
    """Only looks at the text; nothing is run."""
    return any(rx.search(command) for rx in NEVER)


def run_command(f: Folder, command: str, seconds: int = 120, stop: threading.Event | None = None) -> str:
    if forbidden(command):
        raise ToolError("this command is never run: it could destroy the system or the user's files")
    seconds = min(max(int(seconds or 120), 1), 600)
    own = {} if os.name == "nt" else {"start_new_session": True}
    proc = subprocess.Popen(_shell(command), cwd=f.root, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, **own)
    got: list[bytes] = []
    reader = threading.Thread(target=lambda: got.append(proc.stdout.read()), daemon=True)
    reader.start()
    until, why = time.monotonic() + seconds, ""
    while proc.poll() is None:
        if stop is not None and stop.is_set():
            why = "stopped by the user"
        elif time.monotonic() > until:
            why = f"ended after {seconds} s"
        if why:
            _end(proc)
            break
        time.sleep(0.05)
    reader.join(5)
    out = b"".join(got).decode("utf-8", "replace").strip()
    return f"{out}\n[{why or f'exit code {proc.returncode}'}]".strip()


@dataclass(frozen=True)
class Tool:
    name: str
    about: str
    needs: tuple[str, ...]
    args: dict[str, dict[str, Any]]
    run: Callable[..., str]
    kind: str = "read"                      # read | edit | command | helpers

    def schema(self) -> dict[str, Any]:
        return {"type": "function", "function": {"name": self.name, "description": self.about, "parameters": {
            "type": "object", "properties": self.args, "required": list(self.needs)}}}


def _s(about: str) -> dict[str, Any]:
    return {"type": "string", "description": about}


_PATH = _s("path inside the folder")
READ = [
    Tool("list_files", "The files and folders in a folder.", (), {"path": _s("default: the whole folder's top")}, list_files),
    Tool("find_files", "Find files by name, for example '*.py' or 'src/**/*.ts'.", ("pattern",), {"pattern": _s("name pattern"), "path": _PATH}, find_files),
    Tool("search", "Find lines in files. Returns file:line: text.", ("text",),
         {"text": _s("a regular expression, or plain text"), "path": _PATH, "files": _s("only files with such a name, for example '*.py'"),
          "ignore_case": {"type": "boolean"}}, search),
    Tool("read_file", "A text file with line numbers. Read a file before changing it.", ("path",),
         {"path": _PATH, "first_line": {"type": "integer"}, "lines": {"type": "integer", "description": "how many (default 1500)"}}, read_file),
]
EDIT = [
    Tool("edit_file", "Replace a piece of text in a file. old_text must be exactly as in the file, spaces included, without line numbers, and in one place only.",
         ("path", "old_text", "new_text"), {"path": _PATH, "old_text": _s("the text now"), "new_text": _s("the text after"),
                                            "everywhere": {"type": "boolean", "description": "replace every place"}}, _change("edit_file"), "edit"),
    Tool("write_file", "Make a new file, or replace a whole one. For a small change use edit_file.", ("path", "content"),
         {"path": _PATH, "content": _s("the whole text")}, _change("write_file"), "edit"),
]
COMMAND = Tool("run_command", f"Run a {'PowerShell' if os.name == 'nt' else 'shell'} command in the folder, for example the tests. The user has to agree to it. "
               "Not for reading or changing files.", ("command",),
               {"command": _s("the command"), "seconds": {"type": "integer", "description": "time limit (default 120, at most 600)"}}, run_command, "command")
