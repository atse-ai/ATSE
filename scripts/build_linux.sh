#!/bin/bash
# Build and test the ATSE engine on Linux (the Linux counterpart of scripts/build_cuda.ps1 + the pyd build).
#
#   bash scripts/build_linux.sh                 # CUDA backend + Python extension + tests
#   STEP=cuda bash scripts/build_linux.sh       # only libatse_cuda.so (+ ctest)
#   STEP=py   bash scripts/build_linux.sh       # only the Python extension (maturin develop into $VENV)
#
# Environment (all optional):
#   CUDA_ROOT  CUDA toolkit with nvcc and cuBLAS (default: newest /usr/local/cuda-*). Blackwell (sm_120) needs >= 12.8.
#   ARCHS      CUDA architectures (default: cuda/CMakeLists.txt's list)
#   BUILD      CMake build dir (default: cuda/build_linux). On WSL a dir on the Linux disk builds faster than /mnt/*.
#   VENV       Python venv for the extension (default: .venv-linux in the repo); needs pip.
#   CARGO_TARGET_DIR  Rust build dir (default: target-linux in the repo, so it never mixes with the Windows target/)
#
# Output: $BUILD/libatse_cuda.so with the cuBLAS libraries copied next to it (RPATH $ORIGIN, so it loads without
# LD_LIBRARY_PATH), and the `atse` package installed in $VENV. The engine finds the backend through ATSE_CUDA_LIB;
# the script prints the export line.
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
STEP=${STEP:-all}
if [ -z "${CUDA_ROOT:-}" ]; then
    CUDA_ROOT=$(ls -d /usr/local/cuda-[0-9]* 2>/dev/null | sort -V | tail -1)
fi
[ -x "$CUDA_ROOT/bin/nvcc" ] || { echo "nvcc not found under CUDA_ROOT=$CUDA_ROOT"; exit 2; }
BUILD=${BUILD:-$REPO/cuda/build_linux}
VENV=${VENV:-$REPO/.venv-linux}
export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-$REPO/target-linux}
export PATH="$CUDA_ROOT/bin:$VENV/bin:$PATH"
echo "CUDA toolkit: $CUDA_ROOT ($(nvcc --version | tail -1))"

if [ ! -x "$VENV/bin/python" ]; then
    python3 -m venv "$VENV"
fi
"$VENV/bin/pip" install -q --upgrade pip >/dev/null
"$VENV/bin/pip" install -q cmake ninja "maturin>=1.7,<2" numpy pytest >/dev/null

if [ "$STEP" = all ] || [ "$STEP" = cuda ]; then
    cfg=(-S "$REPO/cuda" -B "$BUILD" -G Ninja -DCMAKE_BUILD_TYPE=Release
         -DCMAKE_CUDA_COMPILER="$CUDA_ROOT/bin/nvcc" -DCUDAToolkit_ROOT="$CUDA_ROOT")
    [ -n "${ARCHS:-}" ] && cfg+=(-DATSE_CUDA_ARCHS="$ARCHS")
    cmake "${cfg[@]}"
    cmake --build "$BUILD"
    ctest --test-dir "$BUILD" --output-on-failure
fi

if [ "$STEP" = all ] || [ "$STEP" = py ]; then
    ( cd "$REPO/python" && VIRTUAL_ENV="$VENV" maturin develop --release )
fi

echo
echo "export ATSE_CUDA_LIB=$BUILD/libatse_cuda.so"
