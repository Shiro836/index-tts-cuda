#!/bin/bash
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CUDA_HOME="${CUDA_HOME:-/opt/cuda}"
NVCC="$CUDA_HOME/bin/nvcc"
if [ -z "${HOST_CXX:-}" ]; then
    if [ -x /usr/bin/g++-15 ]; then
        HOST_CXX="/usr/bin/g++-15"
    elif [ -x /usr/bin/g++-14 ]; then
        HOST_CXX="/usr/bin/g++-14"
    else
        HOST_CXX="$(command -v g++)"
    fi
fi

echo "Building libindextts_bigvgan.so (sm_89 + sm_120 + compute_89 PTX)..."
"$NVCC" -O3 -std=c++17 \
    -ccbin "$HOST_CXX" \
    -Xcompiler -fPIC \
    -gencode arch=compute_89,code=sm_89 \
    -gencode arch=compute_89,code=sm_120 \
    -gencode arch=compute_89,code=compute_89 \
    --expt-relaxed-constexpr \
    -L "$CUDA_HOME/lib64" \
    -Xlinker "-rpath,$CUDA_HOME/lib64" \
    -shared \
    -o "$DIR/libindextts_bigvgan.so" \
    "$DIR/bigvgan_engine.cu" \
    -lcublas

echo "Verifying embedded ELF/PTX architectures:"
"$CUDA_HOME/bin/cuobjdump" --list-elf "$DIR/libindextts_bigvgan.so"
"$CUDA_HOME/bin/cuobjdump" --list-ptx "$DIR/libindextts_bigvgan.so"
ls -lh "$DIR/libindextts_bigvgan.so"
