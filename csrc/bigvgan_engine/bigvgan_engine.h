#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct BigVGANEngine BigVGANEngine;

// Fixed architecture constants for BigVGAN-v2 22kHz 80-band 256x
#define BIGVGAN_NUM_MELS       80
#define BIGVGAN_INIT_CHANNELS  1536
#define BIGVGAN_NUM_STAGES     6
#define BIGVGAN_NUM_RESBLOCKS  3
#define BIGVGAN_NUM_DILATIONS  3
#define BIGVGAN_HOP_SIZE       256
#define BIGVGAN_FILTER_SIZE    12

// Create BigVGAN-v2 CUDA engine with reusable ping-pong activation arena for
// up to max_mel_frames (auto-grows cleanly if forward receives T_mel > max_mel_frames).
// Pass max_mel_frames <= 0 to use default (1024).
BigVGANEngine* bigvgan_engine_create(int max_mel_frames);

// Free all GPU memory and destroy engine.
void bigvgan_engine_destroy(BigVGANEngine* eng);

// Return total GPU VRAM bytes currently allocated by this engine (weights + arena).
size_t bigvgan_engine_vram_bytes(const BigVGANEngine* eng);

// Load 12-tap Kaiser-windowed sinc filters for UpSample1d and DownSample1d (host FP32 pointers).
int bigvgan_engine_set_filters(
    BigVGANEngine* eng,
    const float* up_filter_12,
    const float* down_filter_12
);

// Load conv_pre, activation_post, and conv_post weights:
//   conv_pre_w:       [1536, 80, 7] FP32 (weight_norm already folded; stored FP16 on GPU)
//   conv_pre_b:       [1536] FP32
//   post_act_alpha:   [24] FP32 (exp(raw_alpha))
//   post_act_inv_beta:[24] FP32 (1.0 / (exp(raw_beta) + 1e-9))
//   conv_post_w:      [1, 24, 7] FP32 (kept FP32 on GPU; use_bias_at_final=false)
//   is_device:        0 for host pointers, 1 for GPU device pointers
int bigvgan_engine_set_pre_post(
    BigVGANEngine* eng,
    const float* conv_pre_w,
    const float* conv_pre_b,
    const float* post_act_alpha,
    const float* post_act_inv_beta,
    const float* conv_post_w,
    int is_device
);

// Load upsample ConvTranspose1d weights for stage in [0..5]:
//   Stage 0: C_in=1536, C_out=768, k=8, u=4
//   Stage 1: C_in=768,  C_out=384, k=8, u=4
//   Stage 2: C_in=384,  C_out=192, k=4, u=2
//   Stage 3: C_in=192,  C_out=96,  k=4, u=2
//   Stage 4: C_in=96,   C_out=48,  k=4, u=2
//   Stage 5: C_in=48,   C_out=24,  k=4, u=2
//   weight_ci_co_k: [C_in, C_out, k] FP32 (weight_norm folded; packed to [C_out*u, 2*C_in] FP16)
//   bias_co:        [C_out] FP32
int bigvgan_engine_set_upsample(
    BigVGANEngine* eng,
    int stage,
    const float* weight_ci_co_k,
    const float* bias_co,
    int is_device
);

// Load one dilation sub-layer (d_idx in [0..2]) of AMPBlock1 (stage in [0..5], block in [0..2]):
//   block 0 -> k=3, block 1 -> k=7, block 2 -> k=11; d_idx 0/1/2 -> dilation 1/3/5 for conv1, 1 for conv2.
//   act1_alpha / act1_inv_beta: [C] FP32 (exp(alpha) and 1/(exp(beta)+1e-9))
//   conv1_w: [C, C, k] FP32 (weight_norm folded; stored FP16 on GPU), conv1_b: [C] FP32
//   act2_alpha / act2_inv_beta: [C] FP32
//   conv2_w: [C, C, k] FP32 (weight_norm folded; stored FP16 on GPU), conv2_b: [C] FP32
int bigvgan_engine_set_resblock_layer(
    BigVGANEngine* eng,
    int stage,
    int block,
    int d_idx,
    const float* act1_alpha,
    const float* act1_inv_beta,
    const float* conv1_w,
    const float* conv1_b,
    const float* act2_alpha,
    const float* act2_inv_beta,
    const float* conv2_w,
    const float* conv2_b,
    int is_device
);

// Run full BigVGAN-v2 synthesis:
//   mel_in:  [80, T_mel] FP32 row-major (host ptr if mel_is_device=0, GPU ptr if 1)
//   wav_out: [T_mel * 256] FP32 clamped to [-1.0, 1.0] (host ptr if wav_is_device=0, GPU ptr if 1)
//   cuda_stream: optional cudaStream_t (NULL for default stream)
// Returns 0 on success, non-zero on error.
int bigvgan_engine_forward(
    BigVGANEngine* eng,
    const float* mel_in,
    int mel_is_device,
    int T_mel,
    float* wav_out,
    int wav_is_device,
    void* cuda_stream
);

#ifdef __cplusplus
}
#endif
