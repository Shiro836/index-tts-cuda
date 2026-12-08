#!/bin/bash
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "=== [1/4] Building GPT CUDA engine (libindextts_gpt.so) ==="
bash "$DIR/gpt_engine/build.sh"

echo "=== [2/4] Building s2mel CUDA engine (libindextts_s2mel.so) ==="
bash "$DIR/s2mel_engine/build.sh"

echo "=== [3/4] Building BigVGAN-v2 CUDA engine (libindextts_bigvgan.so) ==="
bash "$DIR/bigvgan_engine/build.sh"

echo "=== [4/4] Building w2v-bert 17L CUDA engine (libindextts_w2v.so) ==="
bash "$DIR/w2v_engine/build.sh"

echo "=== All 4 Pure-CUDA engines built successfully ==="
ls -lh "$DIR/gpt_engine/libindextts_gpt.so" \
       "$DIR/s2mel_engine/libindextts_s2mel.so" \
       "$DIR/bigvgan_engine/libindextts_bigvgan.so" \
       "$DIR/w2v_engine/libindextts_w2v.so"
