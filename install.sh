#!/bin/sh
# ATSE installer for Linux x86_64 and macOS (Apple Silicon): the `atse` terminal app (and, with --app, the desktop app). No cloning, no root.
#
#   curl -fsSL https://raw.githubusercontent.com/atse-ai/ATSE/main/install.sh | sh
#   curl -fsSL https://raw.githubusercontent.com/atse-ai/ATSE/main/install.sh | sh -s -- --app
#
# What it does: downloads uv (a single-file Python manager, https://github.com/astral-sh/uv) into the install folder,
# makes a private Python 3.12 environment there, installs the latest ATSE release wheel (Linux: CUDA engine inside,
# cuBLAS from NVIDIA's PyPI package; macOS: the CPU engine, no CUDA) and links `atse` into ~/.local/bin. Everything lives in one folder (default
# ~/.local/share/atse; models go to ~/.atse). Uninstall: rm -rf that folder and ~/.local/bin/atse ~/.local/bin/atse-local.
#
# Options: --app (desktop app: needs GTK or Qt on the system), --version v0.1.0, --dir <folder> (the app),
# --models-dir <folder> (where models go; big models need tens of GB; change later: atse config).
set -eu

REPO=atse-ai/ATSE
VERSION=latest
APP=0
MODELS_DIR=
DIR=${ATSE_INSTALL_DIR:-$HOME/.local/share/atse}
while [ $# -gt 0 ]; do
    case "$1" in
        --app) APP=1 ;;
        --version) VERSION=$2; shift ;;
        --dir) DIR=$2; shift ;;
        --models-dir) MODELS_DIR=$2; shift ;;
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
OS=$(uname -s); ARCH=$(uname -m)
case "$OS/$ARCH" in
    Linux/x86_64) WHL='linux[^"]*x86_64'; UVPKG=uv-x86_64-unknown-linux-gnu; extras=local,cuda ;;
    Darwin/arm64) WHL='macosx[^"]*arm64'; UVPKG=uv-aarch64-apple-darwin; extras=local ;;
    Linux/*) fail "Linux on $ARCH: only x86_64 has a release wheel" ;;
    Darwin/*) fail "macOS on $ARCH: only Apple Silicon (arm64) has a release wheel" ;;
    *) fail "this script is for Linux and macOS (Windows: install.ps1)" ;;
esac

if [ "$OS" = Darwin ]; then
    say "macOS: the CPU engine (no NVIDIA GPUs on Macs); models that fit in RAM run on the CPU"
elif command -v nvidia-smi >/dev/null 2>&1; then
    drv=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1)
    say "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -1), driver $drv"
    [ "${drv%%.*}" -ge 580 ] 2>/dev/null || say "warning: driver $drv is older than 580; update it for the CUDA engine"
else
    say "warning: no NVIDIA GPU found (nvidia-smi missing): the CUDA engine needs one"
fi

if [ "$VERSION" = latest ]; then api=https://api.github.com/repos/$REPO/releases/latest
else api=https://api.github.com/repos/$REPO/releases/tags/$VERSION; fi
url=$(fetch "$api" | grep -o "\"browser_download_url\": *\"[^\"]*cp312[^\"]*${WHL}\\.whl\"" | head -1 \
      | sed 's/.*"\(https[^"]*\)"$/\1/') || true
if [ -z "$url" ]; then                  # the API allows 60 requests an hour per address (shared offices, schools): read the web page instead
    page=https://github.com/$REPO/releases; tag=$VERSION
    if [ "$tag" = latest ]; then
        tag=$(fetch "$page/latest" | grep -o 'releases/expanded_assets/v[0-9A-Za-z.-]*' | head -1 | sed 's#.*/##') || true
    fi
    f=$(fetch "$page/expanded_assets/$tag" | grep -o "$REPO/releases/download/[^\"]*cp312[^\"]*${WHL}\.whl" | head -1) || true
    [ -n "$f" ] && url=https://github.com/$f
fi
[ -n "$url" ] || fail "no $OS wheel in the ATSE release ($VERSION) at github.com/$REPO/releases"
say "ATSE $(basename "$url")"

mkdir -p "$BIN" "$LINKS"
if [ ! -x "$BIN/uv" ]; then
    say "downloading uv"
    tmp=$(mktemp -d)
    fetch "https://github.com/astral-sh/uv/releases/latest/download/$UVPKG.tar.gz" | tar -xz -C "$tmp"
    cp "$(find "$tmp" -name uv -type f | head -1)" "$BIN/uv"
    rm -rf "$tmp"
fi
export UV_PYTHON_INSTALL_DIR=$DIR/python UV_CACHE_DIR=$DIR/cache

say "Python 3.12 environment"
"$BIN/uv" venv --quiet --python 3.12 --allow-existing "$VENV"
[ "$APP" = 1 ] && extras=$extras,app
if [ "$OS" = Darwin ]; then say "installing ATSE (resumes from the cache when run again)"
else say "installing ATSE (about 1 GB with NVIDIA cuBLAS; resumes from the cache when run again)"; fi
"$BIN/uv" pip install --quiet --python "$VENV/bin/python" "atse[$extras] @ $url" "tokenizers<1"   # tokenizers 1.0 dropped functions that releases up to 0.1.7 call

for n in atse atse-local; do ln -sf "$VENV/bin/$n" "$LINKS/$n"; done
case ":$PATH:" in
    *":$LINKS:"*) ;;
    *) say "add ~/.local/bin to your PATH (e.g. in ~/.bashrc, or ~/.zshrc on macOS: export PATH=\"\$HOME/.local/bin:\$PATH\")" ;;
esac

# the models folder (saved in the settings file, as `atse config models-dir` does)
if [ -n "$MODELS_DIR" ]; then
    md=$("$VENV/bin/python" -c "import json,os,sys
d=os.path.abspath(os.path.expanduser(sys.argv[1])); os.makedirs(d, exist_ok=True)
h=os.path.abspath(os.environ.get('ATSE_HOME') or os.path.join(os.path.expanduser('~'), '.atse')); os.makedirs(h, exist_ok=True)
p=os.path.join(h, 'config.json'); c=json.load(open(p)) if os.path.exists(p) else {}; c['models_dir']=d
json.dump(c, open(p, 'w'), indent=1); print(d)" "$MODELS_DIR") || fail "cannot use $MODELS_DIR as the models folder"
    say "models folder: $md"
fi

# the desktop program (0.1.6): Linux app menu entry with the icon + atse:// links; macOS ~/Applications/ATSE.app
if [ "$APP" = 1 ] && "$VENV/bin/atse-local" desktop status 2>/dev/null | grep -q "launcher: /"; then
    "$VENV/bin/atse-local" desktop install | while IFS= read -r l; do say "$l"; done
fi

printf '\n  Done. Type:  atse\n'
if [ "$APP" = 1 ]; then
    if [ "$(uname)" = Darwin ]; then printf '  The desktop app:  Applications > ATSE Local (or: atse app)\n'
    else printf '  The desktop app:  your app menu > ATSE Local (or: atse app)\n'; fi
    printf '  In the browser instead:  atse app --port 8800 --browser\n'
fi
printf '\n'
