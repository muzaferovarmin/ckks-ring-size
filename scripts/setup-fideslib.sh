#!/usr/bin/env bash
# Run on the Linux GPU host; installs only under the selected user prefix.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PREFIX="${FIDES_PREFIX:-$HOME/.local/heferl-fides}"
SOURCE="${FIDES_SOURCE:-$REPO/build/FIDESlib}"
JOBS="${JOBS:-4}"
CUDA_PATH="${CUDA_PATH:-/usr/local/cuda}"
REF=593ad73c4df1b9998a22fc64b47362760d4c5a01
command -v git >/dev/null
command -v cmake >/dev/null
command -v g++ >/dev/null
test -x "$CUDA_PATH/bin/nvcc"
nvidia-smi
mkdir -p "$(dirname "$SOURCE")" "$PREFIX"
if [ ! -d "$SOURCE" ]; then
    git clone https://github.com/CAPS-UMU/FIDESlib.git "$SOURCE"
fi
test -z "$(git -C "$SOURCE" status --porcelain)" || {
    echo "FIDES_SOURCE has local changes; choose a fresh directory." >&2; exit 1;
}
git -C "$SOURCE" checkout "$REF"

# Build the upstream patched OpenFHE in isolation, without upstream build.sh's
# recursive deletion or fixed twelve-way build.
OPENFHE="$REPO/build/fides-openfhe-src"
if [ ! -d "$OPENFHE" ]; then
    git clone --branch fideslib-ref-v1.5.1.1 https://github.com/openfheorg/openfhe-development.git "$OPENFHE"
fi
PATCH="$SOURCE/deps/fideslib-ref-1.5.1.1.patch"
if ! git -C "$OPENFHE" apply --reverse --check "$PATCH" 2>/dev/null; then
    git -C "$OPENFHE" apply --check "$PATCH"
    git -C "$OPENFHE" apply "$PATCH"
fi
cmake -S "$OPENFHE" -B "$REPO/build/fides-openfhe" \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$PREFIX" \
    -DBUILD_STATIC=ON -DBUILD_SHARED=ON -DBUILD_UNITTESTS=OFF -DBUILD_EXAMPLES=OFF -DBUILD_BENCHMARKS=OFF
cmake --build "$REPO/build/fides-openfhe" --parallel "$JOBS"
cmake --install "$REPO/build/fides-openfhe"
# FIDESlib's H100 target is sm_90; overriding the defaults also avoids
# unsupported Blackwell targets when using a CUDA 12 toolkit.
cmake -S "$SOURCE" -B "$SOURCE/build" \
    -DCMAKE_BUILD_TYPE=Release -DFIDESLIB_ARCH=90 \
    -DCUDA_PATH="$CUDA_PATH" -DFIDESLIB_INSTALL_OPENFHE=OFF \
    -DOPENFHE_INSTALL_PREFIX="$PREFIX" -DFIDESLIB_INSTALL_PREFIX="$PREFIX" \
    -DFIDESLIB_COMPILE_TESTS=OFF -DFIDESLIB_COMPILE_BENCHMARKS=OFF
cmake --build "$SOURCE/build" --parallel "$JOBS"
cmake --install "$SOURCE/build"
cmake -S "$REPO/native/fides" -B "$REPO/build/heferl-fides" \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$PREFIX" \
    -DCMAKE_CXX_COMPILER=g++ -DCMAKE_CUDA_HOST_COMPILER=g++ \
    -DCMAKE_CUDA_COMPILER="$CUDA_PATH/bin/nvcc" -DCMAKE_CUDA_ARCHITECTURES=90 \
    -DCMAKE_INSTALL_PREFIX="$PREFIX"
cmake --build "$REPO/build/heferl-fides" --parallel "$JOBS"
cmake --install "$REPO/build/heferl-fides"
echo "Native worker: $PREFIX/bin/heferl-fides-worker"
echo "Next: follow docs/FIDESLIB.md and run the numerical smoke check."
