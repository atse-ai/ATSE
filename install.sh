#!/bin/sh
# ATSE installer for Linux x86_64: the `atse` terminal app (and, with --app, the desktop app). No cloning, no root.
#
#   curl -fsSL https://raw.githubusercontent.com/atse-ai/ATSE/main/install.sh | sh
#   curl -fsSL https://raw.githubusercontent.com/atse-ai/ATSE/main/install.sh | sh -s -- --app
#
# What it does: downloads uv (a single-file Python manager, https://github.com/astral-sh/uv) into the install folder,
# makes a private Python 3.12 environment there, installs the latest ATSE release wheel (CUDA engine inside, cuBLAS
# from NVIDIA's PyPI package) and links `atse` into ~/.local/bin. Everything lives in one folder (default
# ~/.local/share/atse; models go to ~/.atse). Uninstall: rm -rf that folder and ~/.local/bin/atse ~/.local/bin/atse-local.
#
# Options: --app (desktop app: needs GTK or Qt on the system), --version v0.1.0, --dir <folder>.
set -eu

REPO=atse-ai/ATSE
VERSION=latest
APP=0
DIR=${ATSE_INSTALL_DIR:-$HOME/.local/share/atse}
while [ $# -gt 0 ]; do
    case "$1" in
        --app) APP=1 ;;
        --version) VERSION=$2; shift ;;
        --dir) DIR=$2; shift ;;
        *) echo "unknown option $1" >&2; exit 1 ;;
    esac
    shift
done
BIN=$DIR/bin
VENV=$DIR/venv
LINKS=$HOME/.local/bin

say() { printf '  %s\n' "$*"; }
fail() { printf '  error: %s\n' "$*" >&2; exit 1; }
fetch() { if command -v curl >/dev/null 2>&1; then curl -fsSL "$@"; else wget -qO- "$@"; fi; }

printf '\n  ATSE installer\n'
[ "$(uname -s)" = Linux ] || fail "this script is for Linux (Windows: install.ps1)"
[ "$(uname -m)" = x86_64 ] || fail "x86_64 is needed"

if command -v nvidia-smi >/dev/null 2>&1; then
    drv=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1)
    say "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -1), driver $drv"
    [ "${drv%%.*}" -ge 580 ] 2>/dev/null || say "warning: driver $drv is older than 580; update it for the CUDA engine"
else
    say "warning: no NVIDIA GPU found (nvidia-smi missing): the CUDA engine needs one"
fi

if [ "$VERSION" = latest ]; then api=https://api.github.com/repos/$REPO/releases/latest
else api=https://api.github.com/repos/$REPO/releases/tags/$VERSION; fi
url=$(fetch "$api" | grep -o '"browser_download_url": *"[^"]*cp312[^"]*linux[^"]*x86_64\.whl"' | head -1 \
      | sed 's/.*"\(https[^"]*\)"$/\1/') || true
[ -n "$url" ] || fail "no Linux wheel in the ATSE release ($VERSION) at github.com/$REPO/releases"
say "ATSE $(basename "$url")"

mkdir -p "$BIN" "$LINKS"
if [ ! -x "$BIN/uv" ]; then
    say "downloading uv"
    tmp=$(mktemp -d)
    fetch https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-unknown-linux-gnu.tar.gz | tar -xz -C "$tmp"
    cp "$(find "$tmp" -name uv -type f | head -1)" "$BIN/uv"
    rm -rf "$tmp"
fi
export UV_PYTHON_INSTALL_DIR=$DIR/python UV_CACHE_DIR=$DIR/cache

say "Python 3.12 environment"
"$BIN/uv" venv --quiet --python 3.12 --allow-existing "$VENV"
extras=local,cuda
[ "$APP" = 1 ] && extras=local,cuda,app
say "installing ATSE (about 1 GB with NVIDIA cuBLAS; resumes from the cache when run again)"
"$BIN/uv" pip install --quiet --python "$VENV/bin/python" "atse[$extras] @ $url"

for n in atse atse-local; do ln -sf "$VENV/bin/$n" "$LINKS/$n"; done
case ":$PATH:" in
    *":$LINKS:"*) ;;
    *) say "add ~/.local/bin to your PATH (e.g. in ~/.bashrc: export PATH=\"\$HOME/.local/bin:\$PATH\")" ;;
esac

printf '\n  Done. Type:  atse\n'
[ "$APP" = 1 ] && printf '  The desktop app:  atse app\n'
printf '\n'
