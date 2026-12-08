#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct W2vEngine W2vEngine;

/* Status codes */
#define W2V_OK                    0
#define W2V_ERR_INVALID_ARG      -1
#define W2V_ERR_CUDA             -2
#define W2V_ERR_CUBLAS           -3
#define W2V_ERR_OOM              -4
#define W2V_ERR_NOT_INITIALIZED  -5

/* Fixed w2v-bert-2.0 architecture constants */
#define W2V_FEAT_DIM     160
#define W2V_HIDDEN_DIM   1024
#define W2V_INTER_DIM    4096
#define W2V_NUM_HEADS    16
#define W2V_HEAD_DIM     64
#define W2V_CONV_KERNEL  31
#define W2V_LEFT_MAX     64
#define W2V_RIGHT_MAX    8
#define W2V_NUM_DIST     73
#define W2V_QUANT_GROUP  128

/* =========================================================================
 * Lifecycle & Introspection
 * ========================================================================= */

/* Create pure-CUDA w2v-bert-2.0 engine (zero PyTorch CUDA dependency).
 * - max_frames: initial static scratch capacity in frames (default 2048 ~= 41s;
 *               auto-grows transparently if T > max_frames)
 * - num_layers: number of encoder layers to execute (default 17 for hidden_states[17]) */
W2vEngine*  w2v_engine_create(int max_frames, int num_layers);
void        w2v_engine_destroy(W2vEngine* eng);

size_t      w2v_engine_vram_bytes(const W2vEngine* eng);
int         w2v_engine_vram_breakdown(
                const W2vEngine* eng,
                size_t* weights_bytes,
                size_t* scratch_bytes,
                size_t* cublas_ws_bytes);
const char* w2v_engine_last_error(const W2vEngine* eng);

/* =========================================================================
 * Weight Loaders (all pointers are host pointers, row-major)
 * ========================================================================= */

/* Feature projection (FP32):
 * - ln_w, ln_b:     [160]
 * - proj_w:         [1024, 160]
 * - proj_b:         [1024] */
int w2v_engine_set_feature_projection(
    W2vEngine* eng,
    const float* ln_w,
    const float* ln_b,
    const float* proj_w,
    const float* proj_b);

/* Layer FFN1 or FFN2 weights (ffn_idx: 0 for ffn1, 1 for ffn2):
 * - ln_w, ln_b:         [1024] FP32
 * - inter_q:            [4096, 1024] INT8 (group-128 symmetric)
 * - inter_scale_f16:    [4096, 8] FP16 (as uint16_t)
 * - inter_b:            [4096] FP32
 * - out_q:              [1024, 4096] INT8 (group-128 symmetric)
 * - out_scale_f16:      [1024, 32] FP16 (as uint16_t)
 * - out_b:              [1024] FP32 */
int w2v_engine_set_layer_ffn(
    W2vEngine* eng,
    int layer_idx,
    int ffn_idx,
    const float* ln_w,
    const float* ln_b,
    const int8_t* inter_q,
    const uint16_t* inter_scale_f16,
    const float* inter_b,
    const int8_t* out_q,
    const uint16_t* out_scale_f16,
    const float* out_b);

/* Layer Self-Attention weights (relative_key):
 * - ln_w, ln_b:                     [1024] FP32
 * - q_q, k_q, v_q, out_q:           [1024, 1024] INT8 (group-128 symmetric)
 * - q_scale_f16, k_scale_f16, v_scale_f16, out_scale_f16: [1024, 8] FP16 (as uint16_t)
 * - q_b, k_b, v_b, out_b:           [1024] FP32
 * - dist_emb:                       [73, 64] FP32 */
int w2v_engine_set_layer_attn(
    W2vEngine* eng,
    int layer_idx,
    const float* ln_w,
    const float* ln_b,
    const int8_t* q_q,
    const uint16_t* q_scale_f16,
    const float* q_b,
    const int8_t* k_q,
    const uint16_t* k_scale_f16,
    const float* k_b,
    const int8_t* v_q,
    const uint16_t* v_scale_f16,
    const float* v_b,
    const int8_t* out_q,
    const uint16_t* out_scale_f16,
    const float* out_b,
    const float* dist_emb);

/* Layer Conformer Convolution Module weights:
 * - ln_w, ln_b:         [1024] FP32
 * - pw1_q:              [2048, 1024] INT8 (group-128 symmetric)
 * - pw1_scale_f16:      [2048, 8] FP16 (as uint16_t)
 * - dw_w_ktc:           [31, 1024] FP32 (transposed from [1024, 1, 31] -> [31, 1024])
 * - dw_ln_w, dw_ln_b:   [1024] FP32
 * - pw2_q:              [1024, 1024] INT8 (group-128 symmetric)
 * - pw2_scale_f16:      [1024, 8] FP16 (as uint16_t) */
int w2v_engine_set_layer_conv(
    W2vEngine* eng,
    int layer_idx,
    const float* ln_w,
    const float* ln_b,
    const int8_t* pw1_q,
    const uint16_t* pw1_scale_f16,
    const float* dw_w_ktc,
    const float* dw_ln_w,
    const float* dw_ln_b,
    const int8_t* pw2_q,
    const uint16_t* pw2_scale_f16);

/* Layer Final LayerNorm weights:
 * - final_ln_w, final_ln_b: [1024] FP32 */
int w2v_engine_set_layer_final_ln(
    W2vEngine* eng,
    int layer_idx,
    const float* final_ln_w,
    const float* final_ln_b);

/* Post-normalization stats (from wav2vec2bert_stats.pt):
 * - mean_f32: [1024] FP32
 * - std_f32:  [1024] FP32 (sqrt(var)) */
int w2v_engine_set_norm_stats(
    W2vEngine* eng,
    const float* mean_f32,
    const float* std_f32);

/* =========================================================================
 * Inference
 * ========================================================================= */

/* Run 17-layer w2v-bert-2.0 forward pass for B=1:
 * - input_features_f32: [T, 160] FP32 host pointer
 * - T:                  number of frames (>= 1)
 * - out_emb_f32:        [T, 1024] FP32 host pointer
 * - apply_norm_stats:   1 to compute (h17 - mean) / std, 0 for raw h17 */
int w2v_engine_forward(
    W2vEngine* eng,
    const float* input_features_f32,
    int T,
    float* out_emb_f32,
    int apply_norm_stats);

#ifdef __cplusplus
}
#endif
