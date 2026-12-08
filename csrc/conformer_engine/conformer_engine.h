#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ConformerEngine ConformerEngine;

/* Status codes */
#define CONF_OK                    0
#define CONF_ERR_INVALID_ARG      -1
#define CONF_ERR_CUDA             -2
#define CONF_ERR_CUBLAS           -3
#define CONF_ERR_OOM              -4
#define CONF_ERR_NOT_INITIALIZED  -5

/* Branch selectors */
#define CONF_BRANCH_SPK            0
#define CONF_BRANCH_EMO            1

/* Fixed IndexTTS-2 Conformer + Perceiver constants */
#define CONF_IN_DIM               1024
#define CONF_MODEL_DIM            512
#define CONF_SUB_FREQ             511   /* (1024 - 1) // 2 */
#define CONF_TUCKER_RANK          128
#define CONF_TUCKER_FLAT          (CONF_TUCKER_RANK * CONF_SUB_FREQ) /* 65408 */
#define CONF_CONV_KERNEL          15
#define CONF_QUANT_GROUP          128

/* Speaker branch constants */
#define CONF_SPK_LAYERS           6
#define CONF_SPK_HEADS            8
#define CONF_SPK_HEAD_DIM         64
#define CONF_SPK_FFN_DIM          2048
#define CONF_SPK_PERC_DIM         1280
#define CONF_SPK_PERC_DEPTH       2
#define CONF_SPK_PERC_LATENTS     32
#define CONF_SPK_PERC_HEADS       8
#define CONF_SPK_PERC_HEAD_DIM    64
#define CONF_SPK_PERC_INNER       512   /* 8 * 64 */
#define CONF_SPK_PERC_FF_INNER    1706  /* int(1280 * 2 * 2 / 3) */

/* Emotion branch constants */
#define CONF_EMO_LAYERS           4
#define CONF_EMO_HEADS            4
#define CONF_EMO_HEAD_DIM         128
#define CONF_EMO_FFN_DIM          1024
#define CONF_EMO_PERC_DIM         1024
#define CONF_EMO_PERC_DEPTH       2
#define CONF_EMO_PERC_LATENTS     1
#define CONF_EMO_PERC_HEADS       4
#define CONF_EMO_PERC_HEAD_DIM    64
#define CONF_EMO_PERC_INNER       256   /* 4 * 64 */
#define CONF_EMO_PERC_FF_INNER    1365  /* int(1024 * 2 * 2 / 3) */
#define CONF_EMO_OUT_DIM          1280

/* =========================================================================
 * Lifecycle & Introspection
 * ========================================================================= */

/* Create pure-CUDA Conformer + Perceiver conditioning engine (zero PyTorch CUDA).
 * - max_frames: initial scratch capacity in input w2v frames (default 2048 ~= 41s;
 *               auto-grows transparently if T > max_frames). */
ConformerEngine* conformer_engine_create(int max_frames);
void             conformer_engine_destroy(ConformerEngine* eng);

size_t           conformer_engine_vram_bytes(const ConformerEngine* eng);
int              conformer_engine_vram_breakdown(
                     const ConformerEngine* eng,
                     size_t* weights_bytes,
                     size_t* scratch_bytes,
                     size_t* cublas_ws_bytes);
const char*      conformer_engine_last_error(const ConformerEngine* eng);

/* =========================================================================
 * Weight Loaders (all host pointers, row-major)
 * ========================================================================= */

/* Conv2dSubsampling2 + Mode-2 Tucker (r_c=128) + RelPositionalEncoding table:
 * - which:          CONF_BRANCH_SPK (0) or CONF_BRANCH_EMO (1)
 * - conv_w:         [512, 9] FP32 (from [512, 1, 3, 3])
 * - conv_b:         [512] FP32
 * - u_c_t_f16:      [128, 512] FP16 (as uint16_t; transpose of U_c [512, 128])
 * - core_q:         [512, 65408] INT8 (group-128 symmetric)
 * - core_scale_f16: [512, 511] FP16 (as uint16_t)
 * - out_b:          [512] FP32
 * - pe_f16:         [pe_len, 512] FP16 (as uint16_t, e.g. pe_len=5000) */
int conformer_engine_set_embed(
    ConformerEngine* eng,
    int which,
    const float* conv_w,
    const float* conv_b,
    const uint16_t* u_c_t_f16,
    const int8_t* core_q,
    const uint16_t* core_scale_f16,
    const float* out_b,
    const uint16_t* pe_f16,
    int pe_len);

/* ConformerEncoderLayer weights (layer_idx in [0..5] for SPK, [0..3] for EMO):
 * All quantized linears are group-128 symmetric INT8 with FP16 scales [N, K/128].
 * - dw_w_ktc: [15, 512] FP32 (transposed from [512, 1, 15] -> [15, 512])
 * - pos_bias_u, pos_bias_v: [512] FP32 (flattened [H, d_k]) */
int conformer_engine_set_conformer_layer(
    ConformerEngine* eng,
    int which,
    int layer_idx,
    /* Self-Attention */
    const float* norm_mha_w, const float* norm_mha_b,
    const int8_t* q_q,   const uint16_t* q_s,   const float* q_b,
    const int8_t* k_q,   const uint16_t* k_s,   const float* k_b,
    const int8_t* v_q,   const uint16_t* v_s,   const float* v_b,
    const int8_t* out_q, const uint16_t* out_s, const float* out_b,
    const int8_t* pos_q, const uint16_t* pos_s,
    const float* pos_bias_u, const float* pos_bias_v,
    /* Convolution Module */
    const float* norm_conv_w, const float* norm_conv_b,
    const int8_t* pw1_q, const uint16_t* pw1_s, const float* pw1_b,
    const float* dw_w_ktc, const float* dw_b,
    const float* conv_norm_w, const float* conv_norm_b,
    const int8_t* pw2_q, const uint16_t* pw2_s, const float* pw2_b,
    /* Feed-Forward Module */
    const float* norm_ff_w, const float* norm_ff_b,
    const int8_t* ff1_q, const uint16_t* ff1_s, const float* ff1_b,
    const int8_t* ff2_q, const uint16_t* ff2_s, const float* ff2_b,
    /* Final LayerNorm */
    const float* norm_final_w, const float* norm_final_b);

/* Conformer after_norm LayerNorm(512) weights */
int conformer_engine_set_after_norm(
    ConformerEngine* eng,
    int which,
    const float* w,
    const float* b);

/* PerceiverResampler head weights:
 * - latents:        [num_latents, dim] FP32
 * - proj_q, proj_s: [dim, 512] INT8 + [dim, 4] FP16 scale
 * - proj_b:         [dim] FP32
 * - norm_gamma:     [dim] FP32 (RMSNorm gamma) */
int conformer_engine_set_perceiver_head(
    ConformerEngine* eng,
    int which,
    const float* latents,
    const int8_t* proj_q,
    const uint16_t* proj_s,
    const float* proj_b,
    const float* norm_gamma);

/* PerceiverResampler layer weights (layer_idx in {0, 1}):
 * - to_q:   [dim_inner, dim] INT8 + scale (no bias)
 * - to_kv:  [2*dim_inner, dim] INT8 + scale (no bias)
 * - to_out: [dim, dim_inner] INT8 + scale (no bias)
 * - fc1:    [2*ff_inner, dim] INT8 + scale + bias
 * - fc2:    [dim, ff_inner] FP16 (as uint16_t) + bias */
int conformer_engine_set_perceiver_layer(
    ConformerEngine* eng,
    int which,
    int layer_idx,
    const int8_t* to_q_q,   const uint16_t* to_q_s,
    const int8_t* to_kv_q,  const uint16_t* to_kv_s,
    const int8_t* to_out_q, const uint16_t* to_out_s,
    const int8_t* fc1_q,    const uint16_t* fc1_s, const float* fc1_b,
    const uint16_t* fc2_f16, const float* fc2_b);

/* Folded emotion projection (emo_layer o emovec_layer):
 * - w_eff_f32: [1280, 1024] FP32 = W_emo @ W_emovec
 * - b_eff_f32: [1280] FP32       = W_emo @ b_emovec + b_emo */
int conformer_engine_set_emo_proj(
    ConformerEngine* eng,
    const float* w_eff_f32,
    const float* b_eff_f32);

/* =========================================================================
 * Inference
 * ========================================================================= */

/* Speaker conditioning: emb [T, 1024] FP32 -> out_cond_latent [32, 1280] FP32 */
int conformer_engine_forward_spk(
    ConformerEngine* eng,
    const float* emb_f32_host,
    int T,
    float* out_cond_latent_32x1280_host);

/* Emotion conditioning: emb [T, 1024] FP32 -> out_emovec [1280] FP32 */
int conformer_engine_forward_emo(
    ConformerEngine* eng,
    const float* emb_f32_host,
    int T,
    float* out_emovec_1280_host);

/* Masked variants supporting explicit cond_len (matching UnifiedVoice cond_lengths):
 * When cond_len <= 0 or cond_len >= T, identical to unmasked forward. */
int conformer_engine_forward_spk_masked(
    ConformerEngine* eng,
    const float* emb_f32_host,
    int T,
    int cond_len,
    float* out_cond_latent_32x1280_host);

int conformer_engine_forward_emo_masked(
    ConformerEngine* eng,
    const float* emb_f32_host,
    int T,
    int cond_len,
    float* out_emovec_1280_host);

#ifdef __cplusplus
}
#endif
