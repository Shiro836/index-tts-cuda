#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CUDA_HOME="${CUDA_HOME:-/opt/cuda}"
NVCC="${CUDA_HOME}/bin/nvcc"
CUOBJDUMP="${CUDA_HOME}/bin/cuobjdump"
CUDA_LIB_DIR="${CUDA_HOME}/lib64"
if [[ ! -d "${CUDA_LIB_DIR}" && -d "${CUDA_HOME}/targets/x86_64-linux/lib" ]]; then
    CUDA_LIB_DIR="${CUDA_HOME}/targets/x86_64-linux/lib"
fi

if [[ -n "${HOST_CXX:-}" ]]; then
    CXX_BIN="${HOST_CXX}"
elif [[ -x /usr/bin/g++-15 ]]; then
    CXX_BIN="/usr/bin/g++-15"
elif [[ -x /usr/bin/g++-14 ]]; then
    CXX_BIN="/usr/bin/g++-14"
else
    CXX_BIN="$(command -v g++)"
fi

OUT_LIB="${DIR}/libindextts_conformer.so"

echo "=== Building libindextts_conformer.so (sm_89 + sm_120 + compute_89 PTX) ==="
echo "NVCC:     ${NVCC} ($(${NVCC} --version | tail -n 1))"
echo "HOST_CXX: ${CXX_BIN} ($(${CXX_BIN} --version | head -n 1))"
echo "OUTPUT:   ${OUT_LIB}"

"${NVCC}" -O3 -std=c++17 \
    -ccbin "${CXX_BIN}" \
    -Xcompiler "-fPIC -Wall -Wno-unused-function -fvisibility=hidden" \
    -gencode arch=compute_89,code=sm_89 \
    -gencode arch=compute_89,code=sm_120 \
    -gencode arch=compute_89,code=compute_89 \
    --expt-relaxed-constexpr \
    -I "${DIR}" \
    -L "${CUDA_LIB_DIR}" \
    -Xlinker "-rpath,${CUDA_LIB_DIR}" \
    -shared \
    -o "${OUT_LIB}" \
    "${DIR}/conformer_engine.cu" \
    -lcublas

echo ""
echo "=== Verifying embedded ELF architectures (cuobjdump --list-elf) ==="
"${CUOBJDUMP}" --list-elf "${OUT_LIB}"

echo ""
echo "=== Verifying embedded PTX (cuobjdump --list-ptx) ==="
"${CUOBJDUMP}" --list-ptx "${OUT_LIB}"

echo ""
echo "=== Verifying exported C ABI symbols (nm -D) ==="
nm -D --defined-only "${OUT_LIB}" | grep " conformer_"

echo ""
echo "=== Verifying shared library dependencies (ldd) ==="
ldd "${OUT_LIB}" | grep -E "cublas|cudart|torch" || true

echo ""
echo "=== Build SUCCESS: $(ls -lh "${OUT_LIB}") ==="
