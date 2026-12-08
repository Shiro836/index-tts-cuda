#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct S2MelEngine S2MelEngine;

/* Status codes */
#define S2MEL_OK                    0
#define S2MEL_ERR_INVALID_ARG      -1
#define S2MEL_ERR_CUDA             -2
#define S2MEL_ERR_CUBLAS           -3
#define S2MEL_ERR_OOM_ARENA        -4
#define S2MEL_ERR_NOT_INITIALIZED  -5

/* =========================================================================
 * Lifecycle & Introspection
 * ========================================================================= */

/* Create static-arena Pure-CUDA s2mel engine.
 * - max_total_frames: max (T_prompt + T_gen) frames (e.g. 2560 covers ~15s ref + ~15s gen)
 * - has_gpt_layer:    1 for unmodified prod s2mel.pth (Linear 1280->1024), 0 for WarmS2Mel4NFE
 * - enable_cfg:       1 to allocate B=2 CFG scratch, 0 for B=1 CFG-free only */
S2MelEngine* s2mel_engine_create(int max_total_frames, int has_gpt_layer, int enable_cfg);
void         s2mel_engine_destroy(S2MelEngine* eng);

size_t       s2mel_engine_vram_bytes(const S2MelEngine* eng);
int          s2mel_engine_vram_breakdown(
                 const S2MelEngine* eng,
                 size_t* weights_bytes,
                 size_t* scratch_bytes,
                 size_t* cublas_ws_bytes);
const char*  s2mel_engine_last_error(const S2MelEngine* eng);
void         s2mel_engine_set_cuda_graphs(S2MelEngine* eng, int enable);
void*        s2mel_engine_stream(const S2MelEngine* eng);

/* Zero-copy handoff to BigVGANEngine: device pointer to [80, last_T_gen] FP32 mel */
float*       s2mel_engine_last_mel_device_ptr(const S2MelEngine* eng);
int          s2mel_engine_last_mel_frames(const S2MelEngine* eng);

/* =========================================================================
 * Weight Loaders (BF16 stored as uint16_t; is_device=0 for host pointers)
 * ========================================================================= */

int s2mel_engine_set_fvq_lr_io(
    S2MelEngine* eng,
    const uint16_t* codebook_w,         /* [8192, 8] */
    const uint16_t* fvq_out_w,          /* [1024, 8] (weight_norm folded) */
    const uint16_t* fvq_out_b,          /* [1024] */
    const uint16_t* lr_in_proj_w,       /* [512, 1024] */
    const uint16_t* lr_in_proj_b,       /* [512] */
    const uint16_t* lr_final_w,         /* [512, 512] */
    const uint16_t* lr_final_b,         /* [512] */
    int is_device);

int s2mel_engine_set_lr_conv_layer(
    S2MelEngine* eng,
    int layer_idx,                      /* 0..3 */
    const uint16_t* conv_w,             /* [512, 512, 3] */
    const uint16_t* conv_b,             /* [512] */
    const uint16_t* gn_w,               /* [512] */
    const uint16_t* gn_b,               /* [512] */
    int is_device);

int s2mel_engine_set_gpt_layer(
    S2MelEngine* eng,
    const uint16_t* w,                  /* [1024, 1280] (folded Linear(1280, 1024)) */
    const uint16_t* b,                  /* [1024] */
    int is_device);

int s2mel_engine_set_dit_io(
    S2MelEngine* eng,
    const uint16_t* cond_proj_w,        /* [512, 512] */
    const uint16_t* cond_proj_b,        /* [512] */
    const uint16_t* t1_mlp0_w,          /* [512, 256] */
    const uint16_t* t1_mlp0_b,          /* [512] */
    const uint16_t* t1_mlp2_w,          /* [512, 512] */
    const uint16_t* t1_mlp2_b,          /* [512] */
    const uint16_t* t2_mlp0_w,          /* [512, 256] */
    const uint16_t* t2_mlp0_b,          /* [512] */
    const uint16_t* t2_mlp2_w,          /* [512, 512] */
    const uint16_t* t2_mlp2_b,          /* [512] */
    const uint16_t* cond_x_merge_w,     /* [512, 864] */
    const uint16_t* cond_x_merge_b,     /* [512] */
    const uint16_t* final_norm_rms_w,   /* [512] */
    const uint16_t* final_norm_proj_w,  /* [1024, 512] */
    const uint16_t* final_norm_proj_b,  /* [1024] */
    const uint16_t* skip_linear_w,      /* [512, 592] */
    const uint16_t* skip_linear_b,      /* [512] */
    const uint16_t* conv1_w,            /* [512, 512] */
    const uint16_t* conv1_b,            /* [512] */
    const uint16_t* res_proj_w,         /* [512, 512] */
    const uint16_t* res_proj_b,         /* [512] */
    const uint16_t* adaln_mod_w,        /* [1024, 512] */
    const uint16_t* adaln_mod_b,        /* [1024] */
    const uint16_t* final_linear_w,     /* [512, 512] (weight_norm folded) */
    const uint16_t* final_linear_b,     /* [512] */
    const uint16_t* conv2_w,            /* [80, 512] */
    const uint16_t* conv2_b,            /* [80] */
    int is_device);

int s2mel_engine_set_dit_layer(
    S2MelEngine* eng,
    int layer_idx,                      /* 0..12 */
    const uint16_t* skip_in_w,          /* [512, 1024] for layer_idx > 6, else NULL */
    const uint16_t* skip_in_b,          /* [512] for layer_idx > 6, else NULL */
    const uint16_t* attn_norm_rms_w,    /* [512] */
    const uint16_t* attn_norm_proj_w,   /* [1024, 512] */
    const uint16_t* attn_norm_proj_b,   /* [1024] */
    const uint16_t* wqkv_w,             /* [1536, 512] */
    const uint16_t* wo_w,               /* [512, 512] */
    const uint16_t* ffn_norm_rms_w,     /* [512] */
    const uint16_t* ffn_norm_proj_w,    /* [1024, 512] */
    const uint16_t* ffn_norm_proj_b,    /* [1024] */
    const uint16_t* w1_w,               /* [1536, 512] */
    const uint16_t* w3_w,               /* [1536, 512] */
    const uint16_t* w2_w,               /* [512, 1536] */
    int is_device);

int s2mel_engine_set_wavenet_cond(
    S2MelEngine* eng,
    const uint16_t* cond_w,             /* [8192, 512] (weight_norm folded) */
    const uint16_t* cond_b,             /* [8192] */
    int is_device);

int s2mel_engine_set_wavenet_layer(
    S2MelEngine* eng,
    int layer_idx,                      /* 0..7 */
    const uint16_t* in_w,               /* [1024, 512, 5] (weight_norm folded) */
    const uint16_t* in_b,               /* [1024] */
    const uint16_t* res_skip_w,         /* [1024, 512] (0..6) or [512, 512] (7) */
    const uint16_t* res_skip_b,         /* [1024] (0..6) or [512] (7) */
    int is_device);

/* =========================================================================
 * Inference Entry Points
 * ========================================================================= */

/* Run InterpolateRegulator on continuous S_ref [T_ref, 1024] FP32 (host ptr)
 * -> prompt_cond [T_prompt, 512] FP32 (host ptr, cached per speaker). */
int s2mel_engine_compute_prompt_cond(
    S2MelEngine* eng,
    const float* s_ref_f32,
    int T_ref,
    int T_prompt,
    float* prompt_cond_out_f32);

/* Run FVQ.vq2emb + InterpolateRegulator on discrete prompt_codes [T_ref] int32 (host ptr)
 * -> prompt_cond [T_prompt, 512] FP32 (host ptr, cached per speaker). */
int s2mel_engine_compute_prompt_cond_from_codes(
    S2MelEngine* eng,
    const int32_t* prompt_codes_i32,
    int T_ref,
    int T_prompt,
    float* prompt_cond_out_f32);

/* Run full Stage 2 inference (FVQ + optional gpt_layer + InterpolateRegulator +
 * DiT + WaveNet Euler ODE).
 * - codes_i32:            host [T_codes]
 * - gpt_latent_f32:       optional [T_codes, 1280] FP32 (NULL to skip gpt_layer)
 * - gpt_latent_is_device: 0 = host ptr, 1 = device ptr
 * - prompt_cond_f32:      host [T_prompt, 512] FP32
 * - ref_mel_f32:          host [80, T_prompt] FP32
 * - style_f32:            host [192] FP32
 * - T_gen:                <= 0 uses int(T_codes * 1.72)
 * - n_steps:              1..31 (e.g. 4 for WarmS2Mel4NFE, 12..25 for prod s2mel.pth)
 * - cfg_rate:             0.0 = CFG-free B=1; > 0.0 = CFG B=2 (requires enable_cfg=1)
 * - temperature:          noise scale (1.0 default)
 * - seed:                 Philox seed (ignored if noise_f32 != NULL)
 * - noise_f32:            optional host [80, T_prompt + T_gen] FP32 for deterministic parity
 * - mel_out_f32:          optional [80, T_gen] FP32 (NULL keeps output in arena only)
 * - mel_out_is_device:    0 = host ptr, 1 = device ptr
 * - out_T_gen:            optional int* receiving T_gen */
int s2mel_engine_infer(
    S2MelEngine* eng,
    const int32_t* codes_i32,
    int T_codes,
    const float* gpt_latent_f32,
    int gpt_latent_is_device,
    const float* prompt_cond_f32,
    const float* ref_mel_f32,
    int T_prompt,
    const float* style_f32,
    int T_gen,
    int n_steps,
    float cfg_rate,
    float temperature,
    uint64_t seed,
    const float* noise_f32,
    float* mel_out_f32,
    int mel_out_is_device,
    int* out_T_gen);

#ifdef __cplusplus
}
#endif
