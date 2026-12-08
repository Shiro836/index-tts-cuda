#!/bin/bash
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "=== [1/6] Building GPT CUDA engine (libindextts_gpt.so) ==="
bash "$DIR/gpt_engine/build.sh"

echo "=== [2/6] Building s2mel CUDA engine (libindextts_s2mel.so) ==="
bash "$DIR/s2mel_engine/build.sh"

echo "=== [3/6] Building BigVGAN-v2 CUDA engine (libindextts_bigvgan.so) ==="
bash "$DIR/bigvgan_engine/build.sh"

echo "=== [4/6] Building w2v-bert 17L CUDA engine (libindextts_w2v.so) ==="
bash "$DIR/w2v_engine/build.sh"

echo "=== [5/6] Building Conformer+Perceiver CUDA engine (libindextts_conformer.so) ==="
bash "$DIR/conformer_engine/build.sh"

echo "=== [6/6] Building RepCodec+CAMPPlus CUDA engine (libindextts_ref_aux.so) ==="
bash "$DIR/ref_aux_engine/build.sh"

echo "=== All 6 Pure-CUDA engines built successfully ==="
ls -lh "$DIR/gpt_engine/libindextts_gpt.so" \
       "$DIR/s2mel_engine/libindextts_s2mel.so" \
       "$DIR/bigvgan_engine/libindextts_bigvgan.so" \
       "$DIR/w2v_engine/libindextts_w2v.so" \
       "$DIR/conformer_engine/libindextts_conformer.so" \
       "$DIR/ref_aux_engine/libindextts_ref_aux.so"
