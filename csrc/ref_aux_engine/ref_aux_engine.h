#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct RefAuxEngine RefAuxEngine;

/* Status codes */
#define REF_AUX_OK                    0
#define REF_AUX_ERR_INVALID_ARG      -1
#define REF_AUX_ERR_CUDA             -2
#define REF_AUX_ERR_CUBLAS           -3
#define REF_AUX_ERR_OOM              -4
#define REF_AUX_ERR_NOT_INITIALIZED  -5

/* Fixed semantic_codec (RepCodec) constants */
#define SEM_HIDDEN_DIM       1024
#define SEM_VOCOS_DIM        384
#define SEM_VOCOS_INTER      2048
#define SEM_VOCOS_LAYERS     12
#define SEM_KERNEL_SIZE      7
#define SEM_CODEBOOK_SIZE    8192
#define SEM_CODEBOOK_DIM     8

/* Fixed CAMPPlus (DTDNN) constants */
#define CAMP_FEAT_DIM        80
#define CAMP_EMB_DIM         192
#define CAMP_FCM_CH          32
#define CAMP_FCM_OUT_CH      320
#define CAMP_INIT_CH         128
#define CAMP_GROWTH_RATE     32
#define CAMP_BN_CH           128
#define CAMP_SEG_LEN         100
#define CAMP_BLOCK1_LAYERS   12
#define CAMP_BLOCK2_LAYERS   24
#define CAMP_BLOCK3_LAYERS   16
#define CAMP_NUM_BLOCKS      3

/* =========================================================================
 * Lifecycle & Introspection
 * ========================================================================= */

/* Create pure-CUDA Reference Auxiliary Engine (semantic_codec + CAMPPlus).
 * Zero PyTorch CUDA dependency.
 * - max_sem_frames:   initial scratch capacity for semantic_codec (default 2048)
 * - max_fbank_frames: initial scratch capacity for CAMPPlus (default 4096)
 * Both auto-grow cleanly if an input clip exceeds capacity. */
RefAuxEngine* ref_aux_engine_create(int max_sem_frames, int max_fbank_frames);
void          ref_aux_engine_destroy(RefAuxEngine* eng);

size_t        ref_aux_engine_vram_bytes(const RefAuxEngine* eng);
int           ref_aux_engine_vram_breakdown(
                  const RefAuxEngine* eng,
                  size_t* sem_weights_bytes,
                  size_t* camp_weights_bytes,
                  size_t* scratch_bytes,
                  size_t* cublas_ws_bytes);
const char*   ref_aux_engine_last_error(const RefAuxEngine* eng);

/* =========================================================================
 * semantic_codec (RepCodec) Weight Loaders (host pointers, row-major)
 * ========================================================================= */

/* Set VocosBackbone I/O + ResidualVQ(fvq) quantizer weights:
 * - embed_w_f16:      [7, 384, 1024] FP16 (permuted from [384, 1024, 7] -> [k, co, ci])
 * - embed_b:          [384] FP32
 * - norm_w, norm_b:   [384] FP32
 * - final_norm_w, b:  [384] FP32
 * - enc1_inproj_w:    [8, 384] FP32 (folded quantizer.in_project @ encoder.1)
 * - enc1_inproj_b:    [8] FP32
 * - codebook:         [8192, 8] FP32 (un-normalized codebook.weight)
 * - codebook_norm:    [8192, 8] FP32 (L2-normalized codebook.weight)
 * - cb_norm_sq:       [8192] FP32 (row-wise sum of squares of codebook_norm)
 * - out_proj_w:       [1024, 8] FP32 (weight_norm-folded out_project)
 * - out_proj_b:       [1024] FP32 */
int ref_aux_engine_set_sem_io(
    RefAuxEngine* eng,
    const uint16_t* embed_w_f16,
    const float* embed_b,
    const float* norm_w,
    const float* norm_b,
    const float* final_norm_w,
    const float* final_norm_b,
    const float* enc1_inproj_w,
    const float* enc1_inproj_b,
    const float* codebook,
    const float* codebook_norm,
    const float* cb_norm_sq,
    const float* out_proj_w,
    const float* out_proj_b);

/* Set ConvNeXtBlock layer weights (layer_idx in 0..11):
 * - dwconv_w:     [7, 384] FP32 (transposed from [384, 1, 7])
 * - dwconv_b:     [384] FP32
 * - norm_w, b:    [384] FP32
 * - pw1_w_f16:    [2048, 384] FP16
 * - pw1_b:        [2048] FP32
 * - pw2_w_f16:    [384, 2048] FP16
 * - pw2_b:        [384] FP32
 * - gamma:        [384] FP32 */
int ref_aux_engine_set_sem_block(
    RefAuxEngine* eng,
    int layer_idx,
    const float* dwconv_w,
    const float* dwconv_b,
    const float* norm_w,
    const float* norm_b,
    const uint16_t* pw1_w_f16,
    const float* pw1_b,
    const uint16_t* pw2_w_f16,
    const float* pw2_b,
    const float* gamma);

/* =========================================================================
 * CAMPPlus (DTDNN) Weight Loaders (host pointers, row-major)
 * All BatchNorm params are pre-computed in FP64 -> FP32 as:
 *   scale = gamma / sqrt(running_var + eps)
 *   shift = beta  - running_mean * scale
 * (for affine=False, gamma=1, beta=0).
 * ========================================================================= */

/* FCM stem conv1 (1->32, 3x3) + bn1 and final conv2 (32->32, 3x3, s=(2,1)) + bn2:
 * - conv1_w:      [32, 9] FP32 (layout [co, kf*3 + kt])
 * - bn1_scale/b:  [32] FP32
 * - conv2_w_f16:  [32, 288] FP16 (layout [co, (kf*3 + kt)*32 + ci])
 * - bn2_scale/b:  [32] FP32 */
int ref_aux_engine_set_camp_fcm_io(
    RefAuxEngine* eng,
    const float* conv1_w,
    const float* bn1_scale,
    const float* bn1_shift,
    const uint16_t* conv2_w_f16,
    const float* bn2_scale,
    const float* bn2_shift);

/* FCM BasicResBlock (block_idx: 0=layer1.0, 1=layer1.1, 2=layer2.0, 3=layer2.1):
 * - conv1_w_f16, conv2_w_f16: [32, 288] FP16 ([co, (kf*3 + kt)*32 + ci])
 * - bn1_scale/shift, bn2_scale/shift: [32] FP32
 * - has_shortcut: 1 for block_idx 0 and 2 (stride=(2,1)), 0 for 1 and 3
 * - sc_w_f16:     [32, 32] FP16 (only when has_shortcut == 1)
 * - sc_scale/b:   [32] FP32 (only when has_shortcut == 1) */
int ref_aux_engine_set_camp_fcm_block(
    RefAuxEngine* eng,
    int block_idx,
    int has_shortcut,
    const uint16_t* conv1_w_f16,
    const float* bn1_scale,
    const float* bn1_shift,
    const uint16_t* conv2_w_f16,
    const float* bn2_scale,
    const float* bn2_shift,
    const uint16_t* sc_w_f16,
    const float* sc_scale,
    const float* sc_shift);

/* TDNNLayer (320 -> 128, k=5, s=2, p=2):
 * - w_f16:        [128, 1600] FP16 ([co, k*320 + ci])
 * - bn_scale/b:   [128] FP32 */
int ref_aux_engine_set_camp_tdnn(
    RefAuxEngine* eng,
    const uint16_t* w_f16,
    const float* bn_scale,
    const float* bn_shift);

/* CAMDenseTDNNLayer:
 * - block_idx:    0 (12L, d=1), 1 (24L, d=2), 2 (16L, d=2)
 * - layer_idx:    0 .. num_layers-1
 * - in_channels:  block_in_ch + layer_idx * 32
 * - bn1_scale/b:  [in_channels] FP32
 * - linear1_w:    [128, in_channels] FP16
 * - bn2_scale/b:  [128] FP32
 * - local_w:      [32, 384] FP16 ([co, k*128 + ci])
 * - cam1_w, b:    [64, 128] FP32, [64] FP32
 * - cam2_w, b:    [32, 64] FP32, [32] FP32 */
int ref_aux_engine_set_camp_cam_layer(
    RefAuxEngine* eng,
    int block_idx,
    int layer_idx,
    int in_channels,
    const float* bn1_scale,
    const float* bn1_shift,
    const uint16_t* linear1_w_f16,
    const float* bn2_scale,
    const float* bn2_shift,
    const uint16_t* local_w_f16,
    const float* cam1_w,
    const float* cam1_b,
    const float* cam2_w,
    const float* cam2_b);

/* TransitLayer (transit_idx: 0: 512->256, 1: 1024->512, 2: 1024->512):
 * - bn_scale/b:   [in_channels] FP32
 * - linear_w:     [out_channels, in_channels] FP16 */
int ref_aux_engine_set_camp_transit(
    RefAuxEngine* eng,
    int transit_idx,
    int in_channels,
    int out_channels,
    const float* bn_scale,
    const float* bn_shift,
    const uint16_t* linear_w_f16);

/* Final head (out_nonlinear BN(512)+ReLU -> StatsPool -> Dense(1024->192) -> BN_(192)):
 * - out_bn_scale/shift:   [512] FP32
 * - dense_w:              [192, 1024] FP32
 * - dense_bn_scale/shift: [192] FP32 */
int ref_aux_engine_set_camp_head(
    RefAuxEngine* eng,
    const float* out_bn_scale,
    const float* out_bn_shift,
    const float* dense_w,
    const float* dense_bn_scale,
    const float* dense_bn_shift);

/* =========================================================================
 * Inference
 * ========================================================================= */

/* Run semantic_codec.quantize(emb) for B=1:
 * - emb_f32_host:       [T, 1024] FP32 host pointer
 * - T:                  number of frames (>= 1)
 * - out_codes_i32_host: [T] int32 host pointer (may be NULL if not needed)
 * - out_s_ref_f32_host: [T, 1024] FP32 host pointer */
int ref_aux_engine_semantic_quantize(
    RefAuxEngine* eng,
    const float* emb_f32_host,
    int T,
    int32_t* out_codes_i32_host,
    float* out_s_ref_f32_host);

/* Run CAMPPlus(fbank) for B=1:
 * - fbank_f32_host:       [T_fbank, 80] FP32 host pointer (mean-subtracted kaldi fbank)
 * - T_fbank:              number of fbank frames (>= 2)
 * - out_style_192_f32_host: [192] FP32 host pointer */
int ref_aux_engine_campplus_forward(
    RefAuxEngine* eng,
    const float* fbank_f32_host,
    int T_fbank,
    float* out_style_192_f32_host);

#ifdef __cplusplus
}
#endif
