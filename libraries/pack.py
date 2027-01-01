"""Build the packages of the code libraries.

    python libraries/pack.py build --cuda DIR                    # for the system this runs on: libraries/target/native/SYSTEM
    python libraries/pack.py pack --out DIR [--native DIR]       # packages for every system found there (win-x64, linux-x64)

DIR (new, outside the repository) then holds
    atse_engine-*.whl  atse-engine-*.tgz (npm)  AtseEngine.*.nupkg  atse-engine-{c,rust,cli}-*.zip  SHA256SUMS
npm and NuGet have one package for both systems, the others one per system.
NVIDIA's cuBLAS is in none of them (about 500 MB): the Python package asks pip for NVIDIA's own, the others have a prepare().
`build` needs cargo; `pack` needs npm, dotnet and pip's wheel command for their packages.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

LIBS = Path(__file__).resolve().parent
REPO = LIBS.parent
HERE = "win-x64" if sys.platform == "win32" else "linux-x64"
VERSION = re.search(r'^version = "(.+)"$', (LIBS / "Cargo.toml").read_text(encoding="utf-8"), re.M).group(1)
ALL = ["c", "rust", "cli", "js", "python", "csharp"]
# system: engine, GPU library, Node addon, command, its import library, wheel name, Node's name of the system
FILES = {
    "win-x64": ("atse_engine.dll", "atse_cuda.dll", "atse_engine_node.dll", "atse-engine.exe", "atse_engine.dll.lib", "win_amd64", "win32-x64"),
    # built on Ubuntu 22.04 (release.yml)
    "linux-x64": ("libatse_engine.so", "libatse_cuda.so", "libatse_engine_node.so", "atse-engine", None, "manylinux_2_35_x86_64", "linux-x64"),
}


def run(*cmd: str | Path, cwd: Path, env: dict[str, str] | None = None) -> None:
    exe = shutil.which(str(cmd[0]))         # npm is npm.cmd on Windows
    if exe is None:
        raise SystemExit(f"{cmd[0]} is not installed")
    subprocess.run([exe, *map(str, cmd[1:])], cwd=cwd, env=env, check=True)


def versions_match() -> None:
    for f, pat in {"js/package.json": r'"version": "(.+?)"', "python/pyproject.toml": r'^version = "(.+?)"',
                   "csharp/AtseEngine.csproj": r"<Version>(.+?)</Version>"}.items():
        v = re.search(pat, (LIBS / f).read_text(encoding="utf-8"), re.M).group(1)
        if v != VERSION:
            raise SystemExit(f"{f} has version {v}, Cargo.toml {VERSION}")


def put(files: list[Path], to: Path) -> None:
    to.mkdir(parents=True, exist_ok=True)
    for f in files:
        shutil.copy2(f, to / f.name)        # follows links


# ------------------------------------------------------------------------------------------------ build
def notice() -> str:
    """Every crate inside the libraries with its license text."""
    triple = "x86_64-pc-windows-msvc" if HERE == "win-x64" else "x86_64-unknown-linux-gnu"
    meta = json.loads(subprocess.run(["cargo", "metadata", "--format-version", "1", "--locked", "--filter-platform", triple],
                                     cwd=LIBS, capture_output=True, check=True).stdout)
    nodes = {n["id"]: n for n in meta["resolve"]["nodes"]}
    todo, used = list(meta["workspace_members"]), set()
    while todo:
        i = todo.pop()
        if i not in used:
            used.add(i)
            # what only builds or tests the program is not in it
            todo += [d["pkg"] for d in nodes[i]["deps"] if any(k["kind"] is None for k in d["dep_kinds"])]
    texts: dict[str, list[str]] = {}
    for p in sorted((p for p in meta["packages"] if p["id"] in used and p["source"]), key=lambda p: p["name"]):
        found = sorted(f for f in Path(p["manifest_path"]).parent.iterdir()
                       if f.is_file() and re.match(r"(?i)(licen[sc]e|copying|copyright|notice|unlicense)", f.name))
        # of "MIT or Apache" one is enough
        mit = [f for f in found if re.search(r"(?i)mit", f.name)]
        text = "\n\n".join(f.read_text(encoding="utf-8", errors="replace").strip() for f in (mit or found))
        name = f"{p['name']} {p['version']} ({p['license'] or 'see its text'}) {p['repository'] or ''}".strip()
        texts.setdefault(text or "The package has no license file of its own; its license is the one named above.", []).append(name)
    out = ["The ATSE engine (MIT, see LICENSE) contains these packages. The GPU library also contains NVIDIA's CUDA runtime (cudart),",
           "used under the CUDA Toolkit End User License Agreement. NVIDIA's cuBLAS is not included: it comes from NVIDIA, under the same terms.", ""]
    for text, names in texts.items():
        out += ["=" * 100, *names, "-" * 100, text, ""]
    return "\n".join(out)


def build(cuda: Path) -> None:
    engine, gpu, addon, command, import_lib, _, _ = FILES[HERE]
    if not (cuda / gpu).is_file():
        raise SystemExit(f"{cuda} holds no {gpu}")
    target = LIBS / "target"
    # the packages must not carry the folders, and with them the user name, of the PC that built them
    home = Path.home()
    cargo = Path(os.environ.get("CARGO_HOME", home / ".cargo"))
    # a later rule wins over an earlier one
    flags = [f"--remap-path-prefix={a}={b}" for a, b in ((home, "home"), (cargo, "cargo"), (REPO, "atse"))]
    env = {**os.environ, "CARGO_TARGET_DIR": str(target), "CARGO_ENCODED_RUSTFLAGS": "\x1f".join(flags)}
    run("cargo", "build", "--release", "--locked", "-p", "atse-engine-c", "-p", "atse-engine-cli", "-p", "atse-engine-js", cwd=LIBS, env=env)
    out = target / "native" / HERE
    shutil.rmtree(out, ignore_errors=True)
    put([target / "release" / f for f in (engine, addon, command, import_lib) if f] + [cuda / gpu], out)
    (out / "NOTICE.txt").write_text(notice(), encoding="utf-8", newline="\n")
    print(out)


# ------------------------------------------------------------------------------------------------ pack
def zipped(folder: Path, out: Path, command: str = "") -> None:
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for f in sorted(folder.rglob("*")):
            if f.is_file():
                info = zipfile.ZipInfo.from_file(f, Path(out.stem) / f.relative_to(folder))
                info.compress_type = zipfile.ZIP_DEFLATED
                # the build's files travel through places that lose the mark of a program
                info.create_system, info.external_attr = 3, (0o100755 if f.name == command else 0o100644) << 16
                with f.open("rb") as src, z.open(info, "w", force_zip64=True) as dst:
                    shutil.copyfileobj(src, dst, 1 << 20)


def rust_manifest() -> str:
    """rust/Cargo.toml without the workspace it lies in."""
    s, root = (LIBS / "rust" / "Cargo.toml").read_text(encoding="utf-8"), (LIBS / "Cargo.toml").read_text(encoding="utf-8")
    pack, deps = root.split("[workspace.package]")[1].split("[workspace.dependencies]")
    s = re.sub(r"^(\w+)\.workspace = true$", lambda m: next(
        line for part in (pack, deps) for line in part.splitlines() if line.startswith(f"{m.group(1)} = ")), s, flags=re.M)
    return s.replace("publish = false\n", "") + "\n[workspace]\n"


def pack(native: Path, out: Path, only: list[str]) -> None:
    if set(only) - set(ALL):
        raise SystemExit(f"--only takes {', '.join(ALL)}")
    if out.exists() or REPO in out.parents:
        raise SystemExit(f"{out} must be new and outside the repository")
    versions_match()
    systems = [s for s in FILES if (native / s).is_dir()]
    if not systems:
        raise SystemExit(f"{native} holds no build: run `pack.py build` first")
    missing = [str(native / s / f) for s in systems for f in (*FILES[s][:5], "NOTICE.txt") if f and not (native / s / f).is_file()]
    if missing:
        raise SystemExit(f"missing: {', '.join(missing)}")
    if len(systems) < len(FILES):
        print(f"only for {', '.join(systems)}: fine for a test, not for a release", file=sys.stderr)
    license_text = next(f for f in (REPO / "LICENSE", REPO / "public" / "LICENSE") if f.is_file())
    out.mkdir(parents=True)

    with tempfile.TemporaryDirectory(dir=out) as t:
        tmp = Path(t)

        def stage(name: str, source: Path | None, system: str) -> Path:
            d = tmp / name
            if source:
                shutil.copytree(source, d, ignore=shutil.ignore_patterns("__pycache__", "bin", "obj", "node_modules", "target", "native", "lib"))
            put([license_text, LIBS / "README.md", native / system / "NOTICE.txt"], d)
            return d

        def engine(system: str) -> list[Path]:
            return [native / system / f for f in FILES[system][:2]]

        for s in systems:
            _, _, addon, command, import_lib, wheel, _ = FILES[s]
            if "c" in only:
                d = stage(f"c-{s}", None, s)
                put(engine(s), d / ("bin" if import_lib else "lib"))
                put([LIBS / "c" / "include" / "atse_engine.h", LIBS / "cpp" / "atse_engine.hpp"], d / "include")
                put([LIBS / "c" / "examples" / "chat.c", LIBS / "cpp" / "chat.cpp"], d / "examples")
                if import_lib:
                    (d / "lib").mkdir()
                    shutil.copy2(native / s / import_lib, d / "lib" / "atse_engine.lib")
                zipped(d, out / f"atse-engine-c-{VERSION}-{s}.zip")
            if "rust" in only:
                d = stage(f"rust-{s}", LIBS / "rust", s)
                put(engine(s), d / "native")
                (d / "Cargo.toml").write_text(rust_manifest(), encoding="utf-8", newline="\n")
                zipped(d, out / f"atse-engine-rust-{VERSION}-{s}.zip")
            if "cli" in only:
                d = stage(f"cli-{s}", None, s)
                put([*engine(s), native / s / command], d)
                zipped(d, out / f"atse-engine-cli-{VERSION}-{s}.zip", command)
            if "python" in only:
                d = stage(f"python-{s}", LIBS / "python", s)
                put(engine(s), d / "atse_engine" / "lib")
                run(sys.executable, "-m", "pip", "wheel", "-q", "--no-deps", "-w", out, d, cwd=tmp, env={**os.environ, "ATSE_WHEEL_SYSTEM": wheel})
        # one package for all systems
        if "js" in only:
            d = stage("js", LIBS / "js", systems[0])
            for s in systems:
                put(engine(s), d / "native" / FILES[s][6])
                shutil.copy2(native / s / FILES[s][2], d / "native" / FILES[s][6] / "atse_engine_node.node")
            run("npm", "pack", "--silent", "--pack-destination", out, cwd=d)        # package.json lists what goes in: no Rust source
        if "csharp" in only:
            d = stage("csharp", LIBS / "csharp", systems[0])
            shutil.rmtree(d / "example")
            for s in systems:
                put(engine(s), d / "native" / s)
            run("dotnet", "pack", "AtseEngine.csproj", "-c", "Release", "-o", out, "-v", "quiet", "--nologo", cwd=d)

    def digest(f: Path) -> str:
        h = hashlib.sha256()
        with f.open("rb") as src:
            for b in iter(lambda: src.read(1 << 20), b""):
                h.update(b)
        return h.hexdigest()

    files = [f for f in sorted(out.iterdir()) if f.is_file()]
    (out / "SHA256SUMS").write_text("".join(f"{digest(f)}  {f.name}\n" for f in files), encoding="utf-8", newline="\n")
    for f in files:
        print(f"{f.stat().st_size / 1e6:7.1f} MB  {f.name}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--cuda", type=Path, default=REPO / "cuda" / "build", help="the folder of the built GPU library")
    p = sub.add_parser("pack")
    p.add_argument("--native", type=Path, default=LIBS / "target" / "native")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--only", default=",".join(ALL))
    a = ap.parse_args()
    if a.cmd == "build":
        build(a.cuda.resolve())
    else:
        pack(a.native.resolve(), a.out.resolve(), a.only.split(","))


if __name__ == "__main__":
    main()
