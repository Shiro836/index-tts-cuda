/* Pure C++/CUDA Reference Auxiliary Engine (semantic_codec + CAMPPlus).
 * Zero PyTorch CUDA dependency — links only libcudart and libcublas.
 *
 * Models included:
 * 1. semantic_codec (RepCodec 12-layer VocosBackbone encoder + FactorizedVectorQuantize)
 *    - FP16 GEMM weights (embed + 12x ConvNeXt pwconv1/pwconv2) with FP32 Tensor Core accumulation
 *    - FP32 residual stream, dwconv1d (k=7), LayerNorm (eps=1e-6), exact erf GELU,
 *      fused encoder.1+in_project, L2-normalized nearest-codebook search (8192x8), and out_project
 * 2. CAMPPlus (DTDNN, 80-dim kaldi fbank -> 192-dim speaker embedding)
 *    - Temporal-chunked FCM (2D ResNet, halo=12, bit-exact to full-sequence Conv2d)
 *    - TDNNLayer + 3x CAMDenseTDNNBlock (12+24+16 layers) + 3x TransitLayer in zero-copy [C, T_pad] layout
 *    - Exact piecewise-constant 100-frame segment pooling + global mean CAM attention MLP in FP32
 *    - FP16 Conv weights with FP32 Tensor Core accumulation + exact FP32 BatchNorm (scale/shift)
 *    - Two-pass FP64 StatsPool (unbiased std) + FP32 DenseLayer head
 *
 * Shared reusable scratch arena keeps total VRAM <= 90 MiB (budget <= 110 MiB) at
 * max_sem_frames=2048, max_fbank_frames=4096, and auto-grows cleanly for longer clips.
 */

#include "ref_aux_engine.h"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define REF_AUX_API __attribute__((visibility("default")))

static constexpr int    SEM_TILE_T      = 1024;
static constexpr float  SEM_LN_EPS      = 1e-6f;
static constexpr int    FCM_CHUNK_T     = 1024;
static constexpr int    FCM_HALO        = 12;
static constexpr int    FCM_MAX_CHUNK_L = FCM_CHUNK_T + 2 * FCM_HALO; /* 1048 */
static constexpr int    FCM_TILE_T      = 256;
static constexpr size_t CUBLAS_WS_SIZE  = 4ULL * 1024ULL * 1024ULL;   /* 4 MiB */

static inline size_t align256(size_t n) {
    return (n + 255ULL) & ~255ULL;
}

static inline int align16(int n) {
    return (n + 15) & ~15;
}

/* =========================================================================
 * Lightweight Bump Arena View (Zero-Overhead Scratch Reuse)
 * ========================================================================= */

struct SizeCalc {
    size_t bytes = 0;
    template <typename T>
    void add(size_t count) {
        bytes = align256(bytes) + count * sizeof(T);
    }
};

struct ArenaView {
    uint8_t* base = nullptr;
    size_t   cap  = 0;
    size_t   off  = 0;

    size_t mark() const { return off; }
    void rewind(size_t m) { off = m; }

    template <typename T>
    T* alloc(size_t count) {
        size_t aligned = align256(off);
        size_t need = aligned + count * sizeof(T);
        if (need > cap) return nullptr;
        T* ptr = reinterpret_cast<T*>(base + aligned);
        off = need;
        return ptr;
    }
};

/* =========================================================================
 * Engine Data Structures
 * ========================================================================= */

struct BnParams {
    float* scale = nullptr; /* gamma / sqrt(var + eps) */
    float* shift = nullptr; /* beta - mean * scale */
};

struct SemConvNeXtBlock {
    float*  dwconv_w = nullptr; /* [7, 384] FP32 */
    float*  dwconv_b = nullptr; /* [384] FP32 */
    float*  norm_w   = nullptr; /* [384] FP32 */
    float*  norm_b   = nullptr; /* [384] FP32 */
    __half* pw1_w    = nullptr; /* [2048, 384] FP16 */
    float*  pw1_b    = nullptr; /* [2048] FP32 */
    __half* pw2_w    = nullptr; /* [384, 2048] FP16 */
    float*  pw2_b    = nullptr; /* [384] FP32 */
    float*  gamma    = nullptr; /* [384] FP32 */
    bool    loaded   = false;
};

struct FcmResBlock {
    __half*  conv1_w      = nullptr; /* [32, 288] FP16 */
    BnParams bn1;
    __half*  conv2_w      = nullptr; /* [32, 288] FP16 */
    BnParams bn2;
    __half*  sc_w         = nullptr; /* [32, 32] FP16 (if has_shortcut) */
    BnParams sc_bn;
    bool     has_shortcut = false;
    bool     loaded       = false;
};

struct CamDenseLayer {
    int      in_channels = 0;
    BnParams bn1;
    __half*  linear1_w   = nullptr; /* [128, in_channels] FP16 */
    BnParams bn2;
    __half*  local_w     = nullptr; /* [32, 384] FP16 */
    float*   cam1_w      = nullptr; /* [64, 128] FP32 */
    float*   cam1_b      = nullptr; /* [64] FP32 */
    float*   cam2_w      = nullptr; /* [32, 64] FP32 */
    float*   cam2_b      = nullptr; /* [32] FP32 */
    bool     loaded      = false;
};

struct CampTransit {
    int      in_channels  = 0;
    int      out_channels = 0;
    BnParams bn;
    __half*  linear_w     = nullptr; /* [out_channels, in_channels] FP16 */
    bool     loaded       = false;
};

struct RefAuxEngine {
    int            max_sem_frames   = 0;
    int            max_fbank_frames = 0;
    cudaStream_t   stream           = nullptr;
    cublasHandle_t cublas           = nullptr;

    /* ---- semantic_codec weights ---- */
    __half*          sem_embed_w       = nullptr; /* [7, 384, 1024] FP16 */
    float*           sem_embed_b       = nullptr; /* [384] */
    float*           sem_norm_w        = nullptr; /* [384] */
    float*           sem_norm_b        = nullptr; /* [384] */
    float*           sem_final_norm_w  = nullptr; /* [384] */
    float*           sem_final_norm_b  = nullptr; /* [384] */
    float*           sem_enc1_inproj_w = nullptr; /* [8, 384] */
    float*           sem_enc1_inproj_b = nullptr; /* [8] */
    float*           sem_codebook      = nullptr; /* [8192, 8] */
    float*           sem_codebook_norm = nullptr; /* [8192, 8] */
    float*           sem_cb_norm_sq    = nullptr; /* [8192] */
    float*           sem_out_proj_w    = nullptr; /* [1024, 8] */
    float*           sem_out_proj_b    = nullptr; /* [1024] */
    bool             sem_io_loaded     = false;
    SemConvNeXtBlock sem_blocks[SEM_VOCOS_LAYERS];

    /* ---- CAMPPlus weights ---- */
    float*       fcm_conv1_w   = nullptr; /* [32, 9] FP32 */
    BnParams     fcm_bn1;
    __half*      fcm_conv2_w   = nullptr; /* [32, 288] FP16 */
    BnParams     fcm_bn2;
    bool         fcm_io_loaded = false;
    FcmResBlock  fcm_blocks[4];

    __half*      tdnn_w        = nullptr; /* [128, 1600] FP16 */
    BnParams     tdnn_bn;
    bool         tdnn_loaded   = false;

    std::vector<CamDenseLayer> cam_blocks[CAMP_NUM_BLOCKS];
    CampTransit  transits[CAMP_NUM_BLOCKS];

    BnParams     out_bn;
    float*       dense_w       = nullptr; /* [192, 1024] FP32 */
    BnParams     dense_bn;
    bool         head_loaded   = false;

    /* ---- Shared reusable scratch arena ---- */
    uint8_t*     d_arena         = nullptr;
    size_t       arena_bytes     = 0;

    /* ---- Dedicated cuBLAS workspace ---- */
    void*        d_cublas_ws     = nullptr;
    size_t       cublas_ws_bytes = 0;

    /* ---- VRAM accounting ---- */
    size_t       sem_weights_bytes  = 0;
    size_t       camp_weights_bytes = 0;
    size_t       scratch_bytes      = 0;

    char         last_error[512] = {0};
};

static const int kCampBlockLayers[CAMP_NUM_BLOCKS] = {
    CAMP_BLOCK1_LAYERS, CAMP_BLOCK2_LAYERS, CAMP_BLOCK3_LAYERS
};
static const int kCampBlockInCh[CAMP_NUM_BLOCKS] = { 128, 256, 512 };
static const int kCampBlockDilation[CAMP_NUM_BLOCKS] = { 1, 2, 2 };

static void set_error(RefAuxEngine* eng, const char* fmt, ...) {
    if (!eng) return;
    va_list args;
    va_start(args, fmt);
    vsnprintf(eng->last_error, sizeof(eng->last_error), fmt, args);
    va_end(args);
}

static bool gpu_alloc_tracked(RefAuxEngine* eng, void** ptr, size_t bytes, size_t* counter) {
    cudaError_t err = cudaMalloc(ptr, bytes);
    if (err != cudaSuccess) {
        set_error(eng, "cudaMalloc(%zu) failed: %s", bytes, cudaGetErrorString(err));
        *ptr = nullptr;
        return false;
    }
    if (counter) *counter += bytes;
    return true;
}

static void gpu_free_null(void** ptr) {
    if (*ptr) {
        cudaFree(*ptr);
        *ptr = nullptr;
    }
}

static bool upload_f32(
    RefAuxEngine* eng,
    float** d_ptr,
    const float* h_src,
    size_t count,
    size_t* counter
) {
    size_t bytes = count * sizeof(float);
    if (*d_ptr == nullptr) {
        if (!gpu_alloc_tracked(eng, reinterpret_cast<void**>(d_ptr), bytes, counter)) {
            return false;
        }
    }
    cudaError_t err = cudaMemcpyAsync(*d_ptr, h_src, bytes, cudaMemcpyHostToDevice, eng->stream);
    if (err != cudaSuccess) {
        set_error(eng, "cudaMemcpyAsync(f32, %zu) failed: %s", bytes, cudaGetErrorString(err));
        return false;
    }
    return true;
}

static bool upload_f16(
    RefAuxEngine* eng,
    __half** d_ptr,
    const uint16_t* h_src,
    size_t count,
    size_t* counter
) {
    size_t bytes = count * sizeof(__half);
    if (*d_ptr == nullptr) {
        if (!gpu_alloc_tracked(eng, reinterpret_cast<void**>(d_ptr), bytes, counter)) {
            return false;
        }
    }
    cudaError_t err = cudaMemcpyAsync(*d_ptr, h_src, bytes, cudaMemcpyHostToDevice, eng->stream);
    if (err != cudaSuccess) {
        set_error(eng, "cudaMemcpyAsync(f16, %zu) failed: %s", bytes, cudaGetErrorString(err));
        return false;
    }
    return true;
}

static bool upload_bn(
    RefAuxEngine* eng,
    BnParams* bn,
    int C,
    const float* scale,
    const float* shift,
    size_t* counter
) {
    return upload_f32(eng, &bn->scale, scale, static_cast<size_t>(C), counter) &&
           upload_f32(eng, &bn->shift, shift, static_cast<size_t>(C), counter);
}

/* =========================================================================
 * Scratch Arena Sizing
 * ========================================================================= */

static size_t calc_sem_scratch_bytes(int max_sem_T) {
    size_t T = static_cast<size_t>(std::max(max_sem_T, 16));
    size_t tile_T = std::min<size_t>(T, static_cast<size_t>(SEM_TILE_T));

    /* Persistent x_cur [T, 384] FP32 */
    SizeCalc base;
    base.add<float>(T * SEM_VOCOS_DIM);

    /* Stage 1 (embed): in_f32 [T, 1024] + x_pad_fp16 [T+6, 1024] */
    SizeCalc s1;
    s1.add<float>(T * SEM_HIDDEN_DIM);
    s1.add<__half>((T + 6) * SEM_HIDDEN_DIM);

    /* Stage 2 (12x ConvNeXt): h_f32 [T, 384] + h_fp16 [T, 384] + inter_f32 [tile, 2048] + inter_fp16 [tile, 2048] */
    SizeCalc s2;
    s2.add<float>(T * SEM_VOCOS_DIM);
    s2.add<__half>(T * SEM_VOCOS_DIM);
    s2.add<float>(tile_T * SEM_VOCOS_INTER);
    s2.add<__half>(tile_T * SEM_VOCOS_INTER);

    /* Stage 3 (quantize + out_proj): z_e_norm [T, 8] + codes [T] + out_s_ref [T, 1024] */
    SizeCalc s3;
    s3.add<float>(T * SEM_CODEBOOK_DIM);
    s3.add<int32_t>(T);
    s3.add<float>(T * SEM_HIDDEN_DIM);

    return align256(base.bytes) + std::max({s1.bytes, s2.bytes, s3.bytes}) + 4096ULL;
}

static size_t calc_camp_scratch_bytes(int max_fbank_T) {
    size_t Tf = static_cast<size_t>(std::max(max_fbank_T, 16));
    size_t T1 = (Tf + 1) / 2;
    size_t T1_pad = static_cast<size_t>(align16(static_cast<int>(T1)));
    size_t max_S = (T1 + CAMP_SEG_LEN - 1) / CAMP_SEG_LEN;

    /* Stage 1 (FCM chunked): fbank_f32 + fcm_out_fp16 + chunk buffers + im2col_tile + gemm_tile */
    SizeCalc s1;
    s1.add<float>(Tf * CAMP_FEAT_DIM);
    s1.add<__half>(Tf * CAMP_FCM_OUT_CH);
    size_t L = static_cast<size_t>(FCM_MAX_CHUNK_L);
    s1.add<__half>(80 * L * 32);
    s1.add<__half>(40 * L * 32);
    s1.add<__half>(40 * L * 32);
    s1.add<__half>(40 * L * 32);
    s1.add<__half>(40ULL * FCM_TILE_T * 288ULL);
    s1.add<float>(40ULL * FCM_TILE_T * 32ULL);

    /* Stage 2 (TDNN): fcm_out_fp16 (kept at start of stage 1/2) + dense_buf + tdnn_im2col + tdnn_out_f32 */
    SizeCalc s2;
    s2.add<__half>(Tf * CAMP_FCM_OUT_CH);
    s2.add<float>(1024ULL * T1_pad);
    s2.add<__half>(T1 * 1600ULL);
    s2.add<float>(T1 * 128ULL);

    /* Stage 3 (blocks 1-3 + transits + stats + dense): fcm_out_fp16 (precedes dense_buf) + dense_buf + act_fp16 + bn_out_f32 + col_fp16 + y_f32 + aux */
    SizeCalc s3;
    s3.add<__half>(Tf * CAMP_FCM_OUT_CH);
    s3.add<float>(1024ULL * T1_pad);
    s3.add<__half>(1024ULL * T1_pad);
    s3.add<float>(128ULL * T1_pad);
    s3.add<__half>(384ULL * T1_pad);
    s3.add<float>(32ULL * T1_pad);
    s3.add<float>(128);          /* global_mean */
    s3.add<float>(32 * max_S);   /* m_seg */
    s3.add<float>(1024);         /* stats */
    s3.add<float>(CAMP_EMB_DIM); /* style_out */

    return std::max({s1.bytes, s2.bytes, s3.bytes}) + 4096ULL;
}

static bool ensure_arena(RefAuxEngine* eng, int req_sem_T, int req_fbank_T) {
    int new_sem_T = eng->max_sem_frames;
    int new_fbank_T = eng->max_fbank_frames;
    bool need_grow = (eng->d_arena == nullptr);

    if (req_sem_T > new_sem_T) {
        new_sem_T = std::max(req_sem_T, new_sem_T * 2);
        need_grow = true;
    }
    if (req_fbank_T > new_fbank_T) {
        new_fbank_T = std::max(req_fbank_T, new_fbank_T * 2);
        need_grow = true;
    }

    size_t want_bytes = std::max(
        calc_sem_scratch_bytes(new_sem_T),
        calc_camp_scratch_bytes(new_fbank_T));

    if (!need_grow && want_bytes <= eng->arena_bytes) {
        return true;
    }

    if (eng->d_arena != nullptr) {
        cudaStreamSynchronize(eng->stream);
        gpu_free_null(reinterpret_cast<void**>(&eng->d_arena));
        eng->arena_bytes = 0;
        eng->scratch_bytes = 0;
    }

    if (!gpu_alloc_tracked(eng, reinterpret_cast<void**>(&eng->d_arena), want_bytes, &eng->scratch_bytes)) {
        return false;
    }
    eng->arena_bytes = want_bytes;
    eng->max_sem_frames = new_sem_T;
    eng->max_fbank_frames = new_fbank_T;
    return true;
}

/* =========================================================================
 * Device Reduction Helpers
 * ========================================================================= */

__device__ __forceinline__ float warp_reduce_sum_f32(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffff, v, offset);
    }
    return v;
}

__device__ __forceinline__ double warp_reduce_sum_f64(double v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffff, v, offset);
    }
    return v;
}

/* =========================================================================
 * Part 1: semantic_codec (RepCodec VocosBackbone + FVQ) CUDA Kernels
 * ========================================================================= */

/* Pad [T, 1024] FP32 with 3 zero rows on left & right -> [T + 6, 1024] FP16 */
__global__ void sem_pad_f32_to_fp16_kernel(
    const float* __restrict__ in_f32,
    __half*      __restrict__ out_fp16,
    int T
) {
    int total = (T + 6) * SEM_HIDDEN_DIM;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int row = idx / SEM_HIDDEN_DIM;
    int col = idx - row * SEM_HIDDEN_DIM;
    int t = row - 3;
    if (t >= 0 && t < T) {
        out_fp16[idx] = __float2half(in_f32[static_cast<size_t>(t) * SEM_HIDDEN_DIM + col]);
    } else {
        out_fp16[idx] = __float2half(0.0f);
    }
}

/* LayerNorm(384, eps=1e-6) with optional pre-add bias and optional FP16 output.
 * Grid: T blocks, Block: 128 threads (3 channels per thread: tid, tid+128, tid+256).
 * Exact two-pass variance in registers for FP32 fidelity. */
__global__ void sem_layernorm_384_kernel(
    float*       __restrict__ x_f32,      /* [T, 384] in-place if out_fp16 == nullptr */
    __half*      __restrict__ out_fp16,   /* optional [T, 384] FP16 output */
    const float* __restrict__ pre_bias,   /* optional [384] added before LN */
    const float* __restrict__ ln_w,       /* [384] */
    const float* __restrict__ ln_b,       /* [384] */
    int T
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x; /* 0..127 */
    float* row = x_f32 + static_cast<size_t>(t) * SEM_VOCOS_DIM;

    int c0 = tid;
    int c1 = tid + 128;
    int c2 = tid + 256;

    float v0 = row[c0];
    float v1 = row[c1];
    float v2 = row[c2];
    if (pre_bias != nullptr) {
        v0 += pre_bias[c0];
        v1 += pre_bias[c1];
        v2 += pre_bias[c2];
    }

    __shared__ float s_warp[4];
    int warp_id = tid >> 5;
    int lane_id = tid & 31;

    float s = warp_reduce_sum_f32(v0 + v1 + v2);
    if (lane_id == 0) s_warp[warp_id] = s;
    __syncthreads();

    float mean = 0.0f;
    if (tid == 0) {
        s_warp[0] = (s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3]) * (1.0f / 384.0f);
    }
    __syncthreads();
    mean = s_warp[0];

    float d0 = v0 - mean;
    float d1 = v1 - mean;
    float d2 = v2 - mean;
    float sq = warp_reduce_sum_f32(d0 * d0 + d1 * d1 + d2 * d2);
    if (lane_id == 0) s_warp[warp_id] = sq;
    __syncthreads();

    if (tid == 0) {
        float var = (s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3]) * (1.0f / 384.0f);
        s_warp[0] = rsqrtf(var + SEM_LN_EPS);
    }
    __syncthreads();
    float inv_std = s_warp[0];

    float y0 = d0 * inv_std * ln_w[c0] + ln_b[c0];
    float y1 = d1 * inv_std * ln_w[c1] + ln_b[c1];
    float y2 = d2 * inv_std * ln_w[c2] + ln_b[c2];

    if (out_fp16 != nullptr) {
        __half* out_row = out_fp16 + static_cast<size_t>(t) * SEM_VOCOS_DIM;
        out_row[c0] = __float2half(y0);
        out_row[c1] = __float2half(y1);
        out_row[c2] = __float2half(y2);
    } else {
        row[c0] = y0;
        row[c1] = y1;
        row[c2] = y2;
    }
}

/* Depthwise Conv1d(384, 384, k=7, pad=3, groups=384) on [T, 384] FP32. */
__global__ void sem_dwconv1d_k7_f32_kernel(
    const float* __restrict__ x,  /* [T, 384] */
    const float* __restrict__ w,  /* [7, 384] */
    const float* __restrict__ b,  /* [384] */
    float*       __restrict__ y,  /* [T, 384] */
    int T
) {
    int total = T * SEM_VOCOS_DIM;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int t = idx / SEM_VOCOS_DIM;
    int c = idx - t * SEM_VOCOS_DIM;

    float acc = b[c];
    #pragma unroll
    for (int k = 0; k < 7; ++k) {
        int ti = t + k - 3;
        if (ti >= 0 && ti < T) {
            acc += w[k * SEM_VOCOS_DIM + c] * x[static_cast<size_t>(ti) * SEM_VOCOS_DIM + c];
        }
    }
    y[idx] = acc;
}

/* Fused bias + exact erf GELU + FP32->FP16 for ConvNeXt pwconv1 [tn, 2048]. */
__global__ void sem_bias_gelu_f32_to_fp16_kernel(
    const float* __restrict__ in_f32,   /* [tn, 2048] */
    const float* __restrict__ bias,     /* [2048] */
    __half*      __restrict__ out_fp16, /* [tn, 2048] */
    int tn
) {
    int total = tn * SEM_VOCOS_INTER;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int c = idx & (SEM_VOCOS_INTER - 1);
    float v = in_f32[idx] + bias[c];
    float g = 0.5f * v * (1.0f + erff(v * 0.7071067811865475244f));
    out_fp16[idx] = __float2half(g);
}

/* Fused residual + gamma * (h + pw2_b) on [T, 384] FP32. */
__global__ void sem_residual_bias_gamma_f32_kernel(
    float*       __restrict__ x,     /* [T, 384] in-place */
    const float* __restrict__ h,     /* [T, 384] */
    const float* __restrict__ pw2_b, /* [384] */
    const float* __restrict__ gamma, /* [384] */
    int T
) {
    int total = T * SEM_VOCOS_DIM;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int c = idx % SEM_VOCOS_DIM;
    x[idx] += gamma[c] * (h[idx] + pw2_b[c]);
}

/* Fused (encoder.1 + in_project) [384 -> 8] + L2 normalize (eps=1e-12) in FP32.
 * Grid: T blocks, Block: 256 threads (8 warps, 1 warp per output dim d in 0..7). */
__global__ void sem_enc1_inproj_l2norm_kernel(
    const float* __restrict__ x_f32,     /* [T, 384] */
    const float* __restrict__ w,         /* [8, 384] */
    const float* __restrict__ b,         /* [8] */
    float*       __restrict__ z_e_norm,  /* [T, 8] */
    int T
) {
    int t = blockIdx.x;
    if (t >= T) return;

    int tid = threadIdx.x;
    int d = tid >> 5;   /* 0..7 */
    int lane = tid & 31;

    const float* x_row = x_f32 + static_cast<size_t>(t) * SEM_VOCOS_DIM;
    const float* w_row = w + d * SEM_VOCOS_DIM;

    float acc = 0.0f;
    #pragma unroll
    for (int i = 0; i < 12; ++i) {
        int c = lane + i * 32;
        acc += x_row[c] * w_row[c];
    }
    acc = warp_reduce_sum_f32(acc);

    __shared__ float s_ze[SEM_CODEBOOK_DIM];
    if (lane == 0) {
        s_ze[d] = acc + b[d];
    }
    __syncthreads();

    if (tid < SEM_CODEBOOK_DIM) {
        float ss = 0.0f;
        #pragma unroll
        for (int j = 0; j < SEM_CODEBOOK_DIM; ++j) {
            ss += s_ze[j] * s_ze[j];
        }
        float inv_norm = 1.0f / fmaxf(sqrtf(ss), 1e-12f);
        z_e_norm[static_cast<size_t>(t) * SEM_CODEBOOK_DIM + tid] = s_ze[tid] * inv_norm;
    }
}

/* Fused nearest codebook search (8192 x 8) with ZERO [T, 8192] distance matrix allocation!
 * Maximizes (2 * dot(enc_norm, cb_norm[k]) - ||cb_norm[k]||^2), exact match to (-dist).max(1)[1].
 * Grid: ceil(T / 8) blocks, Block: 256 threads. */
__global__ void sem_fvq_nearest_codebook_kernel(
    const float* __restrict__ z_e_norm,      /* [T, 8] */
    const float* __restrict__ codebook_norm, /* [8192, 8] */
    const float* __restrict__ cb_norm_sq,    /* [8192] */
    int32_t*     __restrict__ out_codes,     /* [T] */
    int T
) {
    int t_base = blockIdx.x * 8;
    int n_frames = min(8, T - t_base);
    if (n_frames <= 0) return;

    int tid = threadIdx.x;
    __shared__ float s_q[8][8];
    if (tid < n_frames * 8) {
        int j = tid >> 3;
        int d = tid & 7;
        s_q[j][d] = z_e_norm[static_cast<size_t>(t_base + j) * 8 + d];
    }
    __syncthreads();

    float best_score[8];
    int   best_idx[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        best_score[j] = -FLT_MAX;
        best_idx[j] = 0;
    }

    const float4* cb4 = reinterpret_cast<const float4*>(codebook_norm);
    for (int k = tid; k < SEM_CODEBOOK_SIZE; k += 256) {
        float4 c0 = cb4[k * 2 + 0];
        float4 c1 = cb4[k * 2 + 1];
        float nsq = cb_norm_sq[k];

        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (j < n_frames) {
                float dot = s_q[j][0] * c0.x + s_q[j][1] * c0.y + s_q[j][2] * c0.z + s_q[j][3] * c0.w +
                            s_q[j][4] * c1.x + s_q[j][5] * c1.y + s_q[j][6] * c1.z + s_q[j][7] * c1.w;
                float score = 2.0f * dot - nsq;
                if (score > best_score[j] || (score == best_score[j] && k < best_idx[j])) {
                    best_score[j] = score;
                    best_idx[j] = k;
                }
            }
        }
    }

    __shared__ float s_val[256];
    __shared__ int   s_idx[256];

    for (int j = 0; j < n_frames; ++j) {
        s_val[tid] = best_score[j];
        s_idx[tid] = best_idx[j];
        __syncthreads();

        #pragma unroll
        for (int stride = 128; stride > 0; stride >>= 1) {
            if (tid < stride) {
                float v_other = s_val[tid + stride];
                int   i_other = s_idx[tid + stride];
                if (v_other > s_val[tid] || (v_other == s_val[tid] && i_other < s_idx[tid])) {
                    s_val[tid] = v_other;
                    s_idx[tid] = i_other;
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            out_codes[t_base + j] = s_idx[0];
        }
        __syncthreads();
    }
}

/* Fused codebook lookup (UN-NORMALIZED codebook.weight) + out_project [8 -> 1024] FP32.
 * Grid: T blocks, Block: 256 threads (4 output channels per thread). */
__global__ void sem_fvq_decode_out_proj_kernel(
    const int32_t* __restrict__ codes,      /* [T] */
    const float*   __restrict__ codebook,   /* [8192, 8] */
    const float*   __restrict__ out_proj_w, /* [1024, 8] */
    const float*   __restrict__ out_proj_b, /* [1024] */
    float*         __restrict__ out_s_ref,  /* [T, 1024] */
    int T
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x;

    __shared__ float s_cb[SEM_CODEBOOK_DIM];
    if (tid < SEM_CODEBOOK_DIM) {
        int code = codes[t];
        s_cb[tid] = codebook[static_cast<size_t>(code) * SEM_CODEBOOK_DIM + tid];
    }
    __syncthreads();

    float* out_row = out_s_ref + static_cast<size_t>(t) * SEM_HIDDEN_DIM;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int c = tid + r * 256;
        const float* w_row = out_proj_w + c * SEM_CODEBOOK_DIM;
        float acc = out_proj_b[c];
        #pragma unroll
        for (int d = 0; d < SEM_CODEBOOK_DIM; ++d) {
            acc += w_row[d] * s_cb[d];
        }
        out_row[c] = acc;
    }
}

/* =========================================================================
 * Part 2: CAMPPlus (FCM + TDNN + CAMDenseTDNN + Transit + StatsPool + Dense)
 * ========================================================================= */

/* FCM stem conv1 (1->32, 3x3, s=1, p=1) + bn1 + ReLU on chunk [t_in_start, t_in_start + L).
 * Reads fbank_f32 [T_fbank, 80] directly -> writes out_fp16 [80, L, 32].
 * Grid: ceil(80 * L / 8) blocks, Block: 256 threads (8 warps, 1 warp per (f, lt)). */
__global__ void fcm_conv1_bn_relu_kernel(
    const float* __restrict__ fbank_f32, /* [T_fbank, 80] */
    const float* __restrict__ w,         /* [32, 9] ([co, kf*3 + kt]) */
    const float* __restrict__ bn_scale,  /* [32] */
    const float* __restrict__ bn_shift,  /* [32] */
    __half*      __restrict__ out_fp16,  /* [80, L, 32] */
    int T_fbank,
    int t_in_start,
    int L
) {
    int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int co = threadIdx.x & 31;
    int total_pix = 80 * L;
    if (warp_global >= total_pix) return;

    int f = warp_global / L;
    int lt = warp_global - f * L;
    int tg = t_in_start + lt;

    const float* w_row = w + co * 9;
    float acc = 0.0f;
    #pragma unroll
    for (int kf = 0; kf < 3; ++kf) {
        int fi = f + kf - 1;
        if (fi >= 0 && fi < 80) {
            #pragma unroll
            for (int kt = 0; kt < 3; ++kt) {
                int ti = tg + kt - 1;
                if (ti >= 0 && ti < T_fbank) {
                    acc += w_row[kf * 3 + kt] * fbank_f32[static_cast<size_t>(ti) * 80 + fi];
                }
            }
        }
    }

    float v = fmaxf(0.0f, acc * bn_scale[co] + bn_shift[co]);
    out_fp16[static_cast<size_t>(warp_global) * 32 + co] = __float2half(v);
}

/* FCM 2D im2col for Conv2d(32->32, 3x3, s=(sf, 1), p=(1, 1)) on tile [lt0, lt0 + tile_L).
 * in_fp16: [F_in, L, 32] -> col_fp16: [F_out * tile_L, 288] ([row, (kf*3 + kt)*32 + ci]). */
__global__ void fcm_im2col_3x3_kernel(
    const __half* __restrict__ in_fp16,
    __half*       __restrict__ col_fp16,
    int F_in,
    int F_out,
    int sf,
    int L,
    int lt0,
    int tile_L
) {
    int total = F_out * tile_L * 288;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int row = idx / 288;
    int col = idx - row * 288;
    int fo = row / tile_L;
    int lt = lt0 + (row - fo * tile_L);

    int k_idx = col >> 5;
    int ci = col & 31;
    int kf = k_idx / 3;
    int kt = k_idx - kf * 3;

    int fi = fo * sf + kf - 1;
    int lti = lt + kt - 1;
    if (fi >= 0 && fi < F_in && lti >= 0 && lti < L) {
        col_fp16[idx] = in_fp16[(static_cast<size_t>(fi) * L + lti) * 32 + ci];
    } else {
        col_fp16[idx] = __float2half(0.0f);
    }
}

/* FCM epilogue: gemm_f32 [F_out * tile_L, 32] -> BN + optional residual + optional ReLU -> out_fp16 [F_out, L, 32]. */
__global__ void fcm_bn_res_relu_tile_kernel(
    const float*  __restrict__ gemm_f32, /* [F_out * tile_L, 32] */
    const float*  __restrict__ bn_scale, /* [32] */
    const float*  __restrict__ bn_shift, /* [32] */
    const __half* __restrict__ res_fp16, /* optional [F_out, L, 32] */
    __half*       __restrict__ out_fp16, /* [F_out, L, 32] */
    int F_out,
    int L,
    int lt0,
    int tile_L,
    int apply_relu
) {
    int total = F_out * tile_L * 32;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int row = idx >> 5;
    int co = idx & 31;
    int fo = row / tile_L;
    int lt = lt0 + (row - fo * tile_L);

    float v = gemm_f32[idx] * bn_scale[co] + bn_shift[co];
    size_t dst_off = (static_cast<size_t>(fo) * L + lt) * 32 + co;
    if (res_fp16 != nullptr) {
        v += __half2float(res_fp16[dst_off]);
    }
    if (apply_relu) {
        v = fmaxf(0.0f, v);
    }
    out_fp16[dst_off] = __float2half(v);
}

/* FCM shortcut Conv2d(32->32, 1x1, s=(2, 1)) + BN (NO ReLU) via warp shuffle.
 * in_fp16: [2*F_out, L, 32] -> out_fp16: [F_out, L, 32].
 * Grid: ceil(F_out * L / 8) blocks, Block: 256 threads (8 warps, 1 warp per (fo, lt)). */
__global__ void fcm_shortcut_1x1_s2_bn_kernel(
    const __half* __restrict__ in_fp16,
    const __half* __restrict__ sc_w,     /* [32, 32] */
    const float*  __restrict__ sc_scale, /* [32] */
    const float*  __restrict__ sc_shift, /* [32] */
    __half*       __restrict__ out_fp16,
    int F_out,
    int L
) {
    int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int co = threadIdx.x & 31;
    int total_pix = F_out * L;
    if (warp_global >= total_pix) return;

    int fo = warp_global / L;
    int lt = warp_global - fo * L;

    float in_val = __half2float(in_fp16[(static_cast<size_t>(2 * fo) * L + lt) * 32 + co]);
    const __half* w_row = sc_w + co * 32;

    float acc = 0.0f;
    #pragma unroll
    for (int ci = 0; ci < 32; ++ci) {
        float x_ci = __shfl_sync(0xffffffff, in_val, ci);
        acc += __half2float(w_row[ci]) * x_ci;
    }

    float v = acc * sc_scale[co] + sc_shift[co];
    out_fp16[static_cast<size_t>(warp_global) * 32 + co] = __float2half(v);
}

/* Pack valid FCM chunk output [10, L, 32] -> global fcm_out_fp16 [T_fbank, 320]
 * matching PyTorch (C=32, F=10, T).reshape(320, T) => ch = c * 10 + f! */
__global__ void fcm_pack_out_kernel(
    const __half* __restrict__ buf_10,       /* [10, L, 32] */
    __half*       __restrict__ fcm_out_fp16, /* [T_fbank, 320] */
    int L,
    int lt_valid_start,
    int t_glob_start,
    int valid_len
) {
    int total = valid_len * 320;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int dt = idx / 320;
    int ch = idx - dt * 320;
    int c = ch / 10;
    int f = ch - c * 10;
    int lt = lt_valid_start + dt;
    int tg = t_glob_start + dt;

    fcm_out_fp16[static_cast<size_t>(tg) * 320 + ch] =
        buf_10[(static_cast<size_t>(f) * L + lt) * 32 + c];
}

/* TDNN im2col: fcm_out_fp16 [T_fbank, 320] -> col_fp16 [T1, 1600] (k=5, s=2, p=2). */
__global__ void tdnn_im2col_k5_s2_kernel(
    const __half* __restrict__ fcm_out_fp16,
    __half*       __restrict__ col_fp16,
    int T_fbank,
    int T1
) {
    int total = T1 * 1600;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int t1 = idx / 1600;
    int col = idx - t1 * 1600;
    int k = col / 320;
    int c = col - k * 320;

    int ti = 2 * t1 + k - 2;
    if (ti >= 0 && ti < T_fbank) {
        col_fp16[idx] = fcm_out_fp16[static_cast<size_t>(ti) * 320 + c];
    } else {
        col_fp16[idx] = __float2half(0.0f);
    }
}

/* TDNN BN + ReLU + transpose [T1, 128] FP32 -> dense_buf [128, T1_pad] FP32. */
__global__ void tdnn_bn_relu_transpose_kernel(
    const float* __restrict__ y_f32,     /* [T1, 128] */
    const float* __restrict__ bn_scale,  /* [128] */
    const float* __restrict__ bn_shift,  /* [128] */
    float*       __restrict__ dense_buf, /* [128, T1_pad] */
    int T1,
    int T1_pad
) {
    int total = 128 * T1_pad;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int c = idx / T1_pad;
    int t = idx - c * T1_pad;
    if (t < T1) {
        float v = y_f32[static_cast<size_t>(t) * 128 + c] * bn_scale[c] + bn_shift[c];
        dense_buf[idx] = fmaxf(0.0f, v);
    } else {
        dense_buf[idx] = 0.0f;
    }
}

/* Pre-activation BN + ReLU + FP32->FP16 on [C, T1_pad]. */
__global__ void bn_relu_ct_f32_to_fp16_kernel(
    const float* __restrict__ in_f32,   /* [C, T1_pad] */
    const float* __restrict__ bn_scale, /* [C] */
    const float* __restrict__ bn_shift, /* [C] */
    __half*      __restrict__ out_fp16, /* [C, T1_pad] */
    int C,
    int T1,
    int T1_pad
) {
    int total = C * T1_pad;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int c = idx / T1_pad;
    int t = idx - c * T1_pad;
    if (t < T1) {
        float v = in_f32[idx] * bn_scale[c] + bn_shift[c];
        out_fp16[idx] = __float2half(fmaxf(0.0f, v));
    } else {
        out_fp16[idx] = __float2half(0.0f);
    }
}

/* In-place BN + ReLU on [C, T1_pad] FP32. */
__global__ void bn_relu_ct_f32_inplace_kernel(
    float*       __restrict__ buf,      /* [C, T1_pad] */
    const float* __restrict__ bn_scale, /* [C] */
    const float* __restrict__ bn_shift, /* [C] */
    int C,
    int T1,
    int T1_pad
) {
    int total = C * T1_pad;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int c = idx / T1_pad;
    int t = idx - c * T1_pad;
    if (t < T1) {
        buf[idx] = fmaxf(0.0f, buf[idx] * bn_scale[c] + bn_shift[c]);
    } else {
        buf[idx] = 0.0f;
    }
}

/* Global mean across t in [0, T1) for [128, T1_pad] FP32.
 * Grid: 128 blocks, Block: 256 threads. */
__global__ void cam_global_mean_kernel(
    const float* __restrict__ h_f32,       /* [128, T1_pad] */
    float*       __restrict__ global_mean, /* [128] */
    int T1,
    int T1_pad
) {
    int c = blockIdx.x;
    int tid = threadIdx.x;
    const float* row = h_f32 + static_cast<size_t>(c) * T1_pad;

    double sum = 0.0;
    for (int t = tid; t < T1; t += 256) {
        sum += static_cast<double>(row[t]);
    }
    sum = warp_reduce_sum_f64(sum);

    __shared__ double s_warp[8];
    int warp_id = tid >> 5;
    int lane_id = tid & 31;
    if (lane_id == 0) s_warp[warp_id] = sum;
    __syncthreads();

    if (tid == 0) {
        double tot = 0.0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_warp[w];
        global_mean[c] = static_cast<float>(tot / static_cast<double>(T1));
    }
}

/* Exact piecewise-constant 100-frame segment pooling + CAM MLP (128->64->32) + Sigmoid in FP32.
 * Grid: S blocks (S = ceil(T1 / 100)), Block: 128 threads. */
__global__ void cam_seg_mlp_kernel(
    const float* __restrict__ h_f32,       /* [128, T1_pad] */
    const float* __restrict__ global_mean, /* [128] */
    const float* __restrict__ cam1_w,      /* [64, 128] */
    const float* __restrict__ cam1_b,      /* [64] */
    const float* __restrict__ cam2_w,      /* [32, 64] */
    const float* __restrict__ cam2_b,      /* [32] */
    float*       __restrict__ m_seg,       /* [32, S] */
    int T1,
    int T1_pad,
    int S
) {
    int s = blockIdx.x;
    if (s >= S) return;
    int tid = threadIdx.x; /* 0..127 */

    int t_start = s * CAMP_SEG_LEN;
    int t_end = min(t_start + CAMP_SEG_LEN, T1);
    int seg_len = t_end - t_start;

    const float* row = h_f32 + static_cast<size_t>(tid) * T1_pad;
    float seg_sum = 0.0f;
    for (int t = t_start; t < t_end; ++t) {
        seg_sum += row[t];
    }

    __shared__ float s_ctx[128];
    __shared__ float s_hid[64];
    s_ctx[tid] = global_mean[tid] + seg_sum / static_cast<float>(seg_len);
    __syncthreads();

    if (tid < 64) {
        const float* w1_row = cam1_w + tid * 128;
        float acc = cam1_b[tid];
        #pragma unroll 8
        for (int c = 0; c < 128; ++c) {
            acc += w1_row[c] * s_ctx[c];
        }
        s_hid[tid] = fmaxf(0.0f, acc);
    }
    __syncthreads();

    if (tid < 32) {
        const float* w2_row = cam2_w + tid * 64;
        float acc = cam2_b[tid];
        #pragma unroll 8
        for (int i = 0; i < 64; ++i) {
            acc += w2_row[i] * s_hid[i];
        }
        m_seg[tid * S + s] = 1.0f / (1.0f + expf(-acc));
    }
}

/* 1D im2col for CAM linear_local (128->32, k=3, pad=d, dilation=d) in [C, T1_pad] layout.
 * h_f32 [128, T1_pad] -> col_fp16 [384, T1_pad] (row = k*128 + c). */
__global__ void cam_im2col_1d_k3_ct_kernel(
    const float* __restrict__ h_f32,
    __half*      __restrict__ col_fp16,
    int T1,
    int T1_pad,
    int dilation
) {
    int total = 384 * T1_pad;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int row = idx / T1_pad;
    int t = idx - row * T1_pad;
    int k = row >> 7;   /* 0, 1, 2 */
    int c = row & 127;  /* 0..127 */

    int ti = t + (k - 1) * dilation;
    if (t < T1 && ti >= 0 && ti < T1) {
        col_fp16[idx] = __float2half(h_f32[static_cast<size_t>(c) * T1_pad + ti]);
    } else {
        col_fp16[idx] = __float2half(0.0f);
    }
}

/* Apply segment mask m_seg [32, S] to y_f32 [32, T1_pad] and write directly into
 * dense_buf + C_cur * T1_pad (zero-copy dense concatenation). */
__global__ void cam_gate_store_kernel(
    const float* __restrict__ y_f32,   /* [32, T1_pad] */
    const float* __restrict__ m_seg,   /* [32, S] */
    float*       __restrict__ dst_f32, /* [32, T1_pad] */
    int T1,
    int T1_pad,
    int S
) {
    int total = 32 * T1_pad;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int c = idx / T1_pad;
    int t = idx - c * T1_pad;
    if (t < T1) {
        int s = t / CAMP_SEG_LEN;
        dst_f32[idx] = y_f32[idx] * m_seg[c * S + s];
    } else {
        dst_f32[idx] = 0.0f;
    }
}

/* Two-pass FP64 StatsPool (mean + unbiased std) over [512, T1_pad] -> [1024] FP32.
 * Grid: 512 blocks, Block: 256 threads. */
__global__ void camp_stats_pool_kernel(
    const float* __restrict__ x_f32,     /* [512, T1_pad] */
    float*       __restrict__ stats_f32, /* [1024] */
    int T1,
    int T1_pad
) {
    int c = blockIdx.x;
    int tid = threadIdx.x;
    const float* row = x_f32 + static_cast<size_t>(c) * T1_pad;

    __shared__ double s_warp[8];
    int warp_id = tid >> 5;
    int lane_id = tid & 31;

    double sum = 0.0;
    for (int t = tid; t < T1; t += 256) {
        sum += static_cast<double>(row[t]);
    }
    sum = warp_reduce_sum_f64(sum);
    if (lane_id == 0) s_warp[warp_id] = sum;
    __syncthreads();

    if (tid == 0) {
        double tot = 0.0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_warp[w];
        s_warp[0] = tot / static_cast<double>(T1);
    }
    __syncthreads();
    double mean = s_warp[0];

    double sq = 0.0;
    for (int t = tid; t < T1; t += 256) {
        double d = static_cast<double>(row[t]) - mean;
        sq += d * d;
    }
    sq = warp_reduce_sum_f64(sq);
    if (lane_id == 0) s_warp[warp_id] = sq;
    __syncthreads();

    if (tid == 0) {
        double tot_sq = 0.0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot_sq += s_warp[w];
        double var = (T1 > 1) ? (tot_sq / static_cast<double>(T1 - 1)) : 0.0;
        stats_f32[c] = static_cast<float>(mean);
        stats_f32[512 + c] = static_cast<float>(sqrt(var > 0.0 ? var : 0.0));
    }
}

/* Final DenseLayer (1024 -> 192, bias=False) + affine=False BatchNorm1d(192) in FP32.
 * Grid: 192 blocks, Block: 256 threads (4 elements per thread). */
__global__ void camp_dense_bn_head_kernel(
    const float* __restrict__ stats_f32, /* [1024] */
    const float* __restrict__ dense_w,   /* [192, 1024] */
    const float* __restrict__ bn_scale,  /* [192] */
    const float* __restrict__ bn_shift,  /* [192] */
    float*       __restrict__ out_style  /* [192] */
) {
    int o = blockIdx.x;
    int tid = threadIdx.x;
    const float* w_row = dense_w + static_cast<size_t>(o) * 1024;

    double acc = 0.0;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int i = tid + r * 256;
        acc += static_cast<double>(w_row[i]) * static_cast<double>(stats_f32[i]);
    }
    acc = warp_reduce_sum_f64(acc);

    __shared__ double s_warp[8];
    int warp_id = tid >> 5;
    int lane_id = tid & 31;
    if (lane_id == 0) s_warp[warp_id] = acc;
    __syncthreads();

    if (tid == 0) {
        double tot = 0.0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_warp[w];
        out_style[o] = static_cast<float>(tot) * bn_scale[o] + bn_shift[o];
    }
}

/* =========================================================================
 * cuBLAS GEMM Helpers (FP16 x FP16 -> FP32 Tensor Core Accumulation)
 * ========================================================================= */

/* Row-major Y[M, N] = alpha * X[M, K] @ W^T[K, N] + beta * Y[M, N]
 * where X is [M, K] FP16, W is [N, K] FP16, Y is [M, N] FP32. */
static cublasStatus_t gemm_rm_nt_f16_f32(
    cublasHandle_t handle,
    int M, int N, int K,
    const __half* X,
    const __half* W,
    float* Y,
    float beta = 0.0f
) {
    float alpha = 1.0f;
    return cublasGemmEx(
        handle,
        CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        W, CUDA_R_16F, K,
        X, CUDA_R_16F, K,
        &beta,
        Y, CUDA_R_32F, N,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}

/* Row-major Y[C_out, T_pad] = W[C_out, C_in] @ X[C_in, T_pad]
 * where W is [C_out, C_in] FP16, X is [C_in, T_pad] FP16, Y is [C_out, T_pad] FP32. */
static cublasStatus_t gemm_ct_nn_f16_f32(
    cublasHandle_t handle,
    int C_out, int C_in, int T_pad,
    const __half* W,
    const __half* X,
    float* Y
) {
    float alpha = 1.0f;
    float beta = 0.0f;
    return cublasGemmEx(
        handle,
        CUBLAS_OP_N, CUBLAS_OP_N,
        T_pad, C_out, C_in,
        &alpha,
        X, CUDA_R_16F, T_pad,
        W, CUDA_R_16F, C_in,
        &beta,
        Y, CUDA_R_32F, T_pad,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}

/* Run tiled 3x3 FCM Conv2d + BN + optional residual + optional ReLU on chunk [F_in, L, 32] -> [F_out, L, 32]. */
static int run_fcm_conv3x3(
    RefAuxEngine* eng,
    const __half* in_fp16,
    const __half* w_fp16,
    const BnParams& bn,
    const __half* res_fp16,
    __half* out_fp16,
    __half* im2col_buf,
    float* gemm_f32,
    int F_in,
    int F_out,
    int sf,
    int L,
    int apply_relu
) {
    for (int lt0 = 0; lt0 < L; lt0 += FCM_TILE_T) {
        int tile_L = std::min(FCM_TILE_T, L - lt0);
        int n_pix = F_out * tile_L;

        int tot_col = n_pix * 288;
        fcm_im2col_3x3_kernel<<<(tot_col + 255) / 256, 256, 0, eng->stream>>>(
            in_fp16, im2col_buf, F_in, F_out, sf, L, lt0, tile_L);

        cublasStatus_t st = gemm_rm_nt_f16_f32(
            eng->cublas, n_pix, 32, 288, im2col_buf, w_fp16, gemm_f32, 0.0f);
        if (st != CUBLAS_STATUS_SUCCESS) {
            set_error(eng, "FCM cublasGemmEx failed (status=%d)", static_cast<int>(st));
            return REF_AUX_ERR_CUBLAS;
        }

        int tot_out = n_pix * 32;
        fcm_bn_res_relu_tile_kernel<<<(tot_out + 255) / 256, 256, 0, eng->stream>>>(
            gemm_f32, bn.scale, bn.shift, res_fp16, out_fp16,
            F_out, L, lt0, tile_L, apply_relu);
    }
    return REF_AUX_OK;
}

/* =========================================================================
 * C ABI Implementation: Lifecycle & Introspection
 * ========================================================================= */

extern "C" {

REF_AUX_API RefAuxEngine* ref_aux_engine_create(int max_sem_frames, int max_fbank_frames) {
    if (max_sem_frames <= 0) max_sem_frames = 2048;
    if (max_fbank_frames <= 0) max_fbank_frames = 4096;

    RefAuxEngine* eng = new (std::nothrow) RefAuxEngine();
    if (!eng) return nullptr;

    eng->max_sem_frames = max_sem_frames;
    eng->max_fbank_frames = max_fbank_frames;

    for (int b = 0; b < CAMP_NUM_BLOCKS; ++b) {
        eng->cam_blocks[b].resize(kCampBlockLayers[b]);
    }

    if (cudaStreamCreateWithFlags(&eng->stream, cudaStreamNonBlocking) != cudaSuccess) {
        ref_aux_engine_destroy(eng);
        return nullptr;
    }

    if (cublasCreate(&eng->cublas) != CUBLAS_STATUS_SUCCESS) {
        ref_aux_engine_destroy(eng);
        return nullptr;
    }
    cublasSetStream(eng->cublas, eng->stream);

    if (!gpu_alloc_tracked(eng, &eng->d_cublas_ws, CUBLAS_WS_SIZE, &eng->cublas_ws_bytes)) {
        ref_aux_engine_destroy(eng);
        return nullptr;
    }
    cublasSetWorkspace(eng->cublas, eng->d_cublas_ws, eng->cublas_ws_bytes);

    if (!ensure_arena(eng, max_sem_frames, max_fbank_frames)) {
        ref_aux_engine_destroy(eng);
        return nullptr;
    }

    return eng;
}

REF_AUX_API void ref_aux_engine_destroy(RefAuxEngine* eng) {
    if (!eng) return;

    if (eng->stream) {
        cudaStreamSynchronize(eng->stream);
    }

    /* semantic_codec weights */
    gpu_free_null(reinterpret_cast<void**>(&eng->sem_embed_w));
    gpu_free_null(reinterpret_cast<void**>(&eng->sem_embed_b));
    gpu_free_null(reinterpret_cast<void**>(&eng->sem_norm_w));
    gpu_free_null(reinterpret_cast<void**>(&eng->sem_norm_b));
    gpu_free_null(reinterpret_cast<void**>(&eng->sem_final_norm_w));
    gpu_free_null(reinterpret_cast<void**>(&eng->sem_final_norm_b));
    gpu_free_null(reinterpret_cast<void**>(&eng->sem_enc1_inproj_w));
    gpu_free_null(reinterpret_cast<void**>(&eng->sem_enc1_inproj_b));
    gpu_free_null(reinterpret_cast<void**>(&eng->sem_codebook));
    gpu_free_null(reinterpret_cast<void**>(&eng->sem_codebook_norm));
    gpu_free_null(reinterpret_cast<void**>(&eng->sem_cb_norm_sq));
    gpu_free_null(reinterpret_cast<void**>(&eng->sem_out_proj_w));
    gpu_free_null(reinterpret_cast<void**>(&eng->sem_out_proj_b));
    for (int i = 0; i < SEM_VOCOS_LAYERS; ++i) {
        SemConvNeXtBlock& blk = eng->sem_blocks[i];
        gpu_free_null(reinterpret_cast<void**>(&blk.dwconv_w));
        gpu_free_null(reinterpret_cast<void**>(&blk.dwconv_b));
        gpu_free_null(reinterpret_cast<void**>(&blk.norm_w));
        gpu_free_null(reinterpret_cast<void**>(&blk.norm_b));
        gpu_free_null(reinterpret_cast<void**>(&blk.pw1_w));
        gpu_free_null(reinterpret_cast<void**>(&blk.pw1_b));
        gpu_free_null(reinterpret_cast<void**>(&blk.pw2_w));
        gpu_free_null(reinterpret_cast<void**>(&blk.pw2_b));
        gpu_free_null(reinterpret_cast<void**>(&blk.gamma));
    }

    /* CAMPPlus weights */
    gpu_free_null(reinterpret_cast<void**>(&eng->fcm_conv1_w));
    gpu_free_null(reinterpret_cast<void**>(&eng->fcm_bn1.scale));
    gpu_free_null(reinterpret_cast<void**>(&eng->fcm_bn1.shift));
    gpu_free_null(reinterpret_cast<void**>(&eng->fcm_conv2_w));
    gpu_free_null(reinterpret_cast<void**>(&eng->fcm_bn2.scale));
    gpu_free_null(reinterpret_cast<void**>(&eng->fcm_bn2.shift));
    for (int i = 0; i < 4; ++i) {
        FcmResBlock& fb = eng->fcm_blocks[i];
        gpu_free_null(reinterpret_cast<void**>(&fb.conv1_w));
        gpu_free_null(reinterpret_cast<void**>(&fb.bn1.scale));
        gpu_free_null(reinterpret_cast<void**>(&fb.bn1.shift));
        gpu_free_null(reinterpret_cast<void**>(&fb.conv2_w));
        gpu_free_null(reinterpret_cast<void**>(&fb.bn2.scale));
        gpu_free_null(reinterpret_cast<void**>(&fb.bn2.shift));
        gpu_free_null(reinterpret_cast<void**>(&fb.sc_w));
        gpu_free_null(reinterpret_cast<void**>(&fb.sc_bn.scale));
        gpu_free_null(reinterpret_cast<void**>(&fb.sc_bn.shift));
    }
    gpu_free_null(reinterpret_cast<void**>(&eng->tdnn_w));
    gpu_free_null(reinterpret_cast<void**>(&eng->tdnn_bn.scale));
    gpu_free_null(reinterpret_cast<void**>(&eng->tdnn_bn.shift));

    for (int b = 0; b < CAMP_NUM_BLOCKS; ++b) {
        for (auto& ly : eng->cam_blocks[b]) {
            gpu_free_null(reinterpret_cast<void**>(&ly.bn1.scale));
            gpu_free_null(reinterpret_cast<void**>(&ly.bn1.shift));
            gpu_free_null(reinterpret_cast<void**>(&ly.linear1_w));
            gpu_free_null(reinterpret_cast<void**>(&ly.bn2.scale));
            gpu_free_null(reinterpret_cast<void**>(&ly.bn2.shift));
            gpu_free_null(reinterpret_cast<void**>(&ly.local_w));
            gpu_free_null(reinterpret_cast<void**>(&ly.cam1_w));
            gpu_free_null(reinterpret_cast<void**>(&ly.cam1_b));
            gpu_free_null(reinterpret_cast<void**>(&ly.cam2_w));
            gpu_free_null(reinterpret_cast<void**>(&ly.cam2_b));
        }
        gpu_free_null(reinterpret_cast<void**>(&eng->transits[b].bn.scale));
        gpu_free_null(reinterpret_cast<void**>(&eng->transits[b].bn.shift));
        gpu_free_null(reinterpret_cast<void**>(&eng->transits[b].linear_w));
    }

    gpu_free_null(reinterpret_cast<void**>(&eng->out_bn.scale));
    gpu_free_null(reinterpret_cast<void**>(&eng->out_bn.shift));
    gpu_free_null(reinterpret_cast<void**>(&eng->dense_w));
    gpu_free_null(reinterpret_cast<void**>(&eng->dense_bn.scale));
    gpu_free_null(reinterpret_cast<void**>(&eng->dense_bn.shift));

    /* Arena & cuBLAS */
    gpu_free_null(reinterpret_cast<void**>(&eng->d_arena));
    gpu_free_null(&eng->d_cublas_ws);

    if (eng->cublas) {
        cublasDestroy(eng->cublas);
        eng->cublas = nullptr;
    }
    if (eng->stream) {
        cudaStreamDestroy(eng->stream);
        eng->stream = nullptr;
    }

    delete eng;
}

REF_AUX_API size_t ref_aux_engine_vram_bytes(const RefAuxEngine* eng) {
    if (!eng) return 0;
    return eng->sem_weights_bytes + eng->camp_weights_bytes +
           eng->scratch_bytes + eng->cublas_ws_bytes;
}

REF_AUX_API int ref_aux_engine_vram_breakdown(
    const RefAuxEngine* eng,
    size_t* sem_weights_bytes,
    size_t* camp_weights_bytes,
    size_t* scratch_bytes,
    size_t* cublas_ws_bytes
) {
    if (!eng) return REF_AUX_ERR_INVALID_ARG;
    if (sem_weights_bytes)  *sem_weights_bytes  = eng->sem_weights_bytes;
    if (camp_weights_bytes) *camp_weights_bytes = eng->camp_weights_bytes;
    if (scratch_bytes)      *scratch_bytes      = eng->scratch_bytes;
    if (cublas_ws_bytes)    *cublas_ws_bytes    = eng->cublas_ws_bytes;
    return REF_AUX_OK;
}

REF_AUX_API const char* ref_aux_engine_last_error(const RefAuxEngine* eng) {
    return eng ? eng->last_error : "null engine";
}

/* =========================================================================
 * C ABI Implementation: Weight Loaders
 * ========================================================================= */

REF_AUX_API int ref_aux_engine_set_sem_io(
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
    const float* out_proj_b
) {
    if (!eng || !embed_w_f16 || !embed_b || !norm_w || !norm_b ||
        !final_norm_w || !final_norm_b || !enc1_inproj_w || !enc1_inproj_b ||
        !codebook || !codebook_norm || !cb_norm_sq || !out_proj_w || !out_proj_b) {
        return REF_AUX_ERR_INVALID_ARG;
    }

    size_t* cnt = &eng->sem_weights_bytes;
    if (!upload_f16(eng, &eng->sem_embed_w, embed_w_f16, static_cast<size_t>(SEM_KERNEL_SIZE) * SEM_VOCOS_DIM * SEM_HIDDEN_DIM, cnt) ||
        !upload_f32(eng, &eng->sem_embed_b, embed_b, SEM_VOCOS_DIM, cnt) ||
        !upload_f32(eng, &eng->sem_norm_w, norm_w, SEM_VOCOS_DIM, cnt) ||
        !upload_f32(eng, &eng->sem_norm_b, norm_b, SEM_VOCOS_DIM, cnt) ||
        !upload_f32(eng, &eng->sem_final_norm_w, final_norm_w, SEM_VOCOS_DIM, cnt) ||
        !upload_f32(eng, &eng->sem_final_norm_b, final_norm_b, SEM_VOCOS_DIM, cnt) ||
        !upload_f32(eng, &eng->sem_enc1_inproj_w, enc1_inproj_w, static_cast<size_t>(SEM_CODEBOOK_DIM) * SEM_VOCOS_DIM, cnt) ||
        !upload_f32(eng, &eng->sem_enc1_inproj_b, enc1_inproj_b, SEM_CODEBOOK_DIM, cnt) ||
        !upload_f32(eng, &eng->sem_codebook, codebook, static_cast<size_t>(SEM_CODEBOOK_SIZE) * SEM_CODEBOOK_DIM, cnt) ||
        !upload_f32(eng, &eng->sem_codebook_norm, codebook_norm, static_cast<size_t>(SEM_CODEBOOK_SIZE) * SEM_CODEBOOK_DIM, cnt) ||
        !upload_f32(eng, &eng->sem_cb_norm_sq, cb_norm_sq, SEM_CODEBOOK_SIZE, cnt) ||
        !upload_f32(eng, &eng->sem_out_proj_w, out_proj_w, static_cast<size_t>(SEM_HIDDEN_DIM) * SEM_CODEBOOK_DIM, cnt) ||
        !upload_f32(eng, &eng->sem_out_proj_b, out_proj_b, SEM_HIDDEN_DIM, cnt)) {
        return REF_AUX_ERR_CUDA;
    }
    cudaStreamSynchronize(eng->stream);
    eng->sem_io_loaded = true;
    return REF_AUX_OK;
}

REF_AUX_API int ref_aux_engine_set_sem_block(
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
    const float* gamma
) {
    if (!eng || layer_idx < 0 || layer_idx >= SEM_VOCOS_LAYERS ||
        !dwconv_w || !dwconv_b || !norm_w || !norm_b ||
        !pw1_w_f16 || !pw1_b || !pw2_w_f16 || !pw2_b || !gamma) {
        return REF_AUX_ERR_INVALID_ARG;
    }

    SemConvNeXtBlock& blk = eng->sem_blocks[layer_idx];
    size_t* cnt = &eng->sem_weights_bytes;
    if (!upload_f32(eng, &blk.dwconv_w, dwconv_w, static_cast<size_t>(SEM_KERNEL_SIZE) * SEM_VOCOS_DIM, cnt) ||
        !upload_f32(eng, &blk.dwconv_b, dwconv_b, SEM_VOCOS_DIM, cnt) ||
        !upload_f32(eng, &blk.norm_w, norm_w, SEM_VOCOS_DIM, cnt) ||
        !upload_f32(eng, &blk.norm_b, norm_b, SEM_VOCOS_DIM, cnt) ||
        !upload_f16(eng, &blk.pw1_w, pw1_w_f16, static_cast<size_t>(SEM_VOCOS_INTER) * SEM_VOCOS_DIM, cnt) ||
        !upload_f32(eng, &blk.pw1_b, pw1_b, SEM_VOCOS_INTER, cnt) ||
        !upload_f16(eng, &blk.pw2_w, pw2_w_f16, static_cast<size_t>(SEM_VOCOS_DIM) * SEM_VOCOS_INTER, cnt) ||
        !upload_f32(eng, &blk.pw2_b, pw2_b, SEM_VOCOS_DIM, cnt) ||
        !upload_f32(eng, &blk.gamma, gamma, SEM_VOCOS_DIM, cnt)) {
        return REF_AUX_ERR_CUDA;
    }
    cudaStreamSynchronize(eng->stream);
    blk.loaded = true;
    return REF_AUX_OK;
}

REF_AUX_API int ref_aux_engine_set_camp_fcm_io(
    RefAuxEngine* eng,
    const float* conv1_w,
    const float* bn1_scale,
    const float* bn1_shift,
    const uint16_t* conv2_w_f16,
    const float* bn2_scale,
    const float* bn2_shift
) {
    if (!eng || !conv1_w || !bn1_scale || !bn1_shift || !conv2_w_f16 || !bn2_scale || !bn2_shift) {
        return REF_AUX_ERR_INVALID_ARG;
    }
    size_t* cnt = &eng->camp_weights_bytes;
    if (!upload_f32(eng, &eng->fcm_conv1_w, conv1_w, 32 * 9, cnt) ||
        !upload_bn(eng, &eng->fcm_bn1, 32, bn1_scale, bn1_shift, cnt) ||
        !upload_f16(eng, &eng->fcm_conv2_w, conv2_w_f16, 32 * 288, cnt) ||
        !upload_bn(eng, &eng->fcm_bn2, 32, bn2_scale, bn2_shift, cnt)) {
        return REF_AUX_ERR_CUDA;
    }
    cudaStreamSynchronize(eng->stream);
    eng->fcm_io_loaded = true;
    return REF_AUX_OK;
}

REF_AUX_API int ref_aux_engine_set_camp_fcm_block(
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
    const float* sc_shift
) {
    if (!eng || block_idx < 0 || block_idx >= 4 ||
        !conv1_w_f16 || !bn1_scale || !bn1_shift ||
        !conv2_w_f16 || !bn2_scale || !bn2_shift) {
        return REF_AUX_ERR_INVALID_ARG;
    }
    if (has_shortcut && (!sc_w_f16 || !sc_scale || !sc_shift)) {
        return REF_AUX_ERR_INVALID_ARG;
    }

    FcmResBlock& fb = eng->fcm_blocks[block_idx];
    size_t* cnt = &eng->camp_weights_bytes;
    if (!upload_f16(eng, &fb.conv1_w, conv1_w_f16, 32 * 288, cnt) ||
        !upload_bn(eng, &fb.bn1, 32, bn1_scale, bn1_shift, cnt) ||
        !upload_f16(eng, &fb.conv2_w, conv2_w_f16, 32 * 288, cnt) ||
        !upload_bn(eng, &fb.bn2, 32, bn2_scale, bn2_shift, cnt)) {
        return REF_AUX_ERR_CUDA;
    }
    fb.has_shortcut = (has_shortcut != 0);
    if (fb.has_shortcut) {
        if (!upload_f16(eng, &fb.sc_w, sc_w_f16, 32 * 32, cnt) ||
            !upload_bn(eng, &fb.sc_bn, 32, sc_scale, sc_shift, cnt)) {
            return REF_AUX_ERR_CUDA;
        }
    }
    cudaStreamSynchronize(eng->stream);
    fb.loaded = true;
    return REF_AUX_OK;
}

REF_AUX_API int ref_aux_engine_set_camp_tdnn(
    RefAuxEngine* eng,
    const uint16_t* w_f16,
    const float* bn_scale,
    const float* bn_shift
) {
    if (!eng || !w_f16 || !bn_scale || !bn_shift) {
        return REF_AUX_ERR_INVALID_ARG;
    }
    size_t* cnt = &eng->camp_weights_bytes;
    if (!upload_f16(eng, &eng->tdnn_w, w_f16, 128 * 1600, cnt) ||
        !upload_bn(eng, &eng->tdnn_bn, 128, bn_scale, bn_shift, cnt)) {
        return REF_AUX_ERR_CUDA;
    }
    cudaStreamSynchronize(eng->stream);
    eng->tdnn_loaded = true;
    return REF_AUX_OK;
}

REF_AUX_API int ref_aux_engine_set_camp_cam_layer(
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
    const float* cam2_b
) {
    if (!eng || block_idx < 0 || block_idx >= CAMP_NUM_BLOCKS ||
        layer_idx < 0 || layer_idx >= kCampBlockLayers[block_idx]) {
        return REF_AUX_ERR_INVALID_ARG;
    }
    int expected_in = kCampBlockInCh[block_idx] + layer_idx * CAMP_GROWTH_RATE;
    if (in_channels != expected_in ||
        !bn1_scale || !bn1_shift || !linear1_w_f16 ||
        !bn2_scale || !bn2_shift || !local_w_f16 ||
        !cam1_w || !cam1_b || !cam2_w || !cam2_b) {
        return REF_AUX_ERR_INVALID_ARG;
    }

    CamDenseLayer& ly = eng->cam_blocks[block_idx][layer_idx];
    ly.in_channels = in_channels;
    size_t* cnt = &eng->camp_weights_bytes;
    if (!upload_bn(eng, &ly.bn1, in_channels, bn1_scale, bn1_shift, cnt) ||
        !upload_f16(eng, &ly.linear1_w, linear1_w_f16, static_cast<size_t>(CAMP_BN_CH) * in_channels, cnt) ||
        !upload_bn(eng, &ly.bn2, CAMP_BN_CH, bn2_scale, bn2_shift, cnt) ||
        !upload_f16(eng, &ly.local_w, local_w_f16, 32 * 384, cnt) ||
        !upload_f32(eng, &ly.cam1_w, cam1_w, 64 * 128, cnt) ||
        !upload_f32(eng, &ly.cam1_b, cam1_b, 64, cnt) ||
        !upload_f32(eng, &ly.cam2_w, cam2_w, 32 * 64, cnt) ||
        !upload_f32(eng, &ly.cam2_b, cam2_b, 32, cnt)) {
        return REF_AUX_ERR_CUDA;
    }
    cudaStreamSynchronize(eng->stream);
    ly.loaded = true;
    return REF_AUX_OK;
}

REF_AUX_API int ref_aux_engine_set_camp_transit(
    RefAuxEngine* eng,
    int transit_idx,
    int in_channels,
    int out_channels,
    const float* bn_scale,
    const float* bn_shift,
    const uint16_t* linear_w_f16
) {
    if (!eng || transit_idx < 0 || transit_idx >= CAMP_NUM_BLOCKS ||
        in_channels <= 0 || out_channels <= 0 || !bn_scale || !bn_shift || !linear_w_f16) {
        return REF_AUX_ERR_INVALID_ARG;
    }

    CampTransit& tr = eng->transits[transit_idx];
    tr.in_channels = in_channels;
    tr.out_channels = out_channels;
    size_t* cnt = &eng->camp_weights_bytes;
    if (!upload_bn(eng, &tr.bn, in_channels, bn_scale, bn_shift, cnt) ||
        !upload_f16(eng, &tr.linear_w, linear_w_f16, static_cast<size_t>(out_channels) * in_channels, cnt)) {
        return REF_AUX_ERR_CUDA;
    }
    cudaStreamSynchronize(eng->stream);
    tr.loaded = true;
    return REF_AUX_OK;
}

REF_AUX_API int ref_aux_engine_set_camp_head(
    RefAuxEngine* eng,
    const float* out_bn_scale,
    const float* out_bn_shift,
    const float* dense_w,
    const float* dense_bn_scale,
    const float* dense_bn_shift
) {
    if (!eng || !out_bn_scale || !out_bn_shift || !dense_w || !dense_bn_scale || !dense_bn_shift) {
        return REF_AUX_ERR_INVALID_ARG;
    }
    size_t* cnt = &eng->camp_weights_bytes;
    if (!upload_bn(eng, &eng->out_bn, 512, out_bn_scale, out_bn_shift, cnt) ||
        !upload_f32(eng, &eng->dense_w, dense_w, static_cast<size_t>(CAMP_EMB_DIM) * 1024, cnt) ||
        !upload_bn(eng, &eng->dense_bn, CAMP_EMB_DIM, dense_bn_scale, dense_bn_shift, cnt)) {
        return REF_AUX_ERR_CUDA;
    }
    cudaStreamSynchronize(eng->stream);
    eng->head_loaded = true;
    return REF_AUX_OK;
}

/* =========================================================================
 * C ABI Implementation: Inference
 * ========================================================================= */

REF_AUX_API int ref_aux_engine_semantic_quantize(
    RefAuxEngine* eng,
    const float* emb_f32_host,
    int T,
    int32_t* out_codes_i32_host,
    float* out_s_ref_f32_host
) {
    if (!eng || !emb_f32_host || !out_s_ref_f32_host || T <= 0) {
        return REF_AUX_ERR_INVALID_ARG;
    }
    if (!eng->sem_io_loaded) {
        set_error(eng, "semantic_codec I/O weights not loaded");
        return REF_AUX_ERR_NOT_INITIALIZED;
    }
    for (int i = 0; i < SEM_VOCOS_LAYERS; ++i) {
        if (!eng->sem_blocks[i].loaded) {
            set_error(eng, "semantic_codec block %d not loaded", i);
            return REF_AUX_ERR_NOT_INITIALIZED;
        }
    }

    if (!ensure_arena(eng, T, eng->max_fbank_frames)) {
        return REF_AUX_ERR_OOM;
    }

    ArenaView arena{eng->d_arena, eng->arena_bytes, 0};
    cudaStream_t stream = eng->stream;

    float* x_cur_f32 = arena.alloc<float>(static_cast<size_t>(T) * SEM_VOCOS_DIM);
    if (!x_cur_f32) return REF_AUX_ERR_OOM;

    size_t stage_mark = arena.mark();

    /* ---- Stage 1: H2D + embed Conv1d(1024->384, k=7, pad=3) + norm ---- */
    {
        float*  in_f32     = arena.alloc<float>(static_cast<size_t>(T) * SEM_HIDDEN_DIM);
        __half* x_pad_fp16 = arena.alloc<__half>(static_cast<size_t>(T + 6) * SEM_HIDDEN_DIM);
        if (!in_f32 || !x_pad_fp16) return REF_AUX_ERR_OOM;

        cudaError_t err = cudaMemcpyAsync(
            in_f32, emb_f32_host,
            static_cast<size_t>(T) * SEM_HIDDEN_DIM * sizeof(float),
            cudaMemcpyHostToDevice, stream);
        if (err != cudaSuccess) {
            set_error(eng, "semantic H2D failed: %s", cudaGetErrorString(err));
            return REF_AUX_ERR_CUDA;
        }

        int tot_pad = (T + 6) * SEM_HIDDEN_DIM;
        sem_pad_f32_to_fp16_kernel<<<(tot_pad + 255) / 256, 256, 0, stream>>>(
            in_f32, x_pad_fp16, T);

        for (int k = 0; k < SEM_KERNEL_SIZE; ++k) {
            const __half* w_k = eng->sem_embed_w + static_cast<size_t>(k) * SEM_VOCOS_DIM * SEM_HIDDEN_DIM;
            const __half* x_k = x_pad_fp16 + static_cast<size_t>(k) * SEM_HIDDEN_DIM;
            cublasStatus_t st = gemm_rm_nt_f16_f32(
                eng->cublas, T, SEM_VOCOS_DIM, SEM_HIDDEN_DIM,
                x_k, w_k, x_cur_f32, (k == 0) ? 0.0f : 1.0f);
            if (st != CUBLAS_STATUS_SUCCESS) {
                set_error(eng, "semantic embed GEMM k=%d failed (status=%d)", k, static_cast<int>(st));
                return REF_AUX_ERR_CUBLAS;
            }
        }

        sem_layernorm_384_kernel<<<T, 128, 0, stream>>>(
            x_cur_f32, nullptr, eng->sem_embed_b, eng->sem_norm_w, eng->sem_norm_b, T);
    }
    arena.rewind(stage_mark);

    /* ---- Stage 2: 12x ConvNeXtBlock + final_layer_norm ---- */
    {
        int tile_T = std::min(T, SEM_TILE_T);
        float*  h_f32      = arena.alloc<float>(static_cast<size_t>(T) * SEM_VOCOS_DIM);
        __half* h_fp16     = arena.alloc<__half>(static_cast<size_t>(T) * SEM_VOCOS_DIM);
        float*  inter_f32  = arena.alloc<float>(static_cast<size_t>(tile_T) * SEM_VOCOS_INTER);
        __half* inter_fp16 = arena.alloc<__half>(static_cast<size_t>(tile_T) * SEM_VOCOS_INTER);
        if (!h_f32 || !h_fp16 || !inter_f32 || !inter_fp16) return REF_AUX_ERR_OOM;

        int tot_td = T * SEM_VOCOS_DIM;
        for (int li = 0; li < SEM_VOCOS_LAYERS; ++li) {
            const SemConvNeXtBlock& blk = eng->sem_blocks[li];

            sem_dwconv1d_k7_f32_kernel<<<(tot_td + 255) / 256, 256, 0, stream>>>(
                x_cur_f32, blk.dwconv_w, blk.dwconv_b, h_f32, T);

            sem_layernorm_384_kernel<<<T, 128, 0, stream>>>(
                h_f32, h_fp16, nullptr, blk.norm_w, blk.norm_b, T);

            for (int t0 = 0; t0 < T; t0 += SEM_TILE_T) {
                int tn = std::min(SEM_TILE_T, T - t0);
                cublasStatus_t st = gemm_rm_nt_f16_f32(
                    eng->cublas, tn, SEM_VOCOS_INTER, SEM_VOCOS_DIM,
                    h_fp16 + static_cast<size_t>(t0) * SEM_VOCOS_DIM,
                    blk.pw1_w, inter_f32, 0.0f);
                if (st != CUBLAS_STATUS_SUCCESS) {
                    set_error(eng, "semantic pw1 GEMM layer=%d failed", li);
                    return REF_AUX_ERR_CUBLAS;
                }

                int tot_ti = tn * SEM_VOCOS_INTER;
                sem_bias_gelu_f32_to_fp16_kernel<<<(tot_ti + 255) / 256, 256, 0, stream>>>(
                    inter_f32, blk.pw1_b, inter_fp16, tn);

                st = gemm_rm_nt_f16_f32(
                    eng->cublas, tn, SEM_VOCOS_DIM, SEM_VOCOS_INTER,
                    inter_fp16, blk.pw2_w,
                    h_f32 + static_cast<size_t>(t0) * SEM_VOCOS_DIM, 0.0f);
                if (st != CUBLAS_STATUS_SUCCESS) {
                    set_error(eng, "semantic pw2 GEMM layer=%d failed", li);
                    return REF_AUX_ERR_CUBLAS;
                }
            }

            sem_residual_bias_gamma_f32_kernel<<<(tot_td + 255) / 256, 256, 0, stream>>>(
                x_cur_f32, h_f32, blk.pw2_b, blk.gamma, T);
        }

        sem_layernorm_384_kernel<<<T, 128, 0, stream>>>(
            x_cur_f32, nullptr, nullptr, eng->sem_final_norm_w, eng->sem_final_norm_b, T);
    }
    arena.rewind(stage_mark);

    /* ---- Stage 3: Fused (encoder.1 + in_project) + L2 VQ + out_project + D2H ---- */
    {
        float*   z_e_norm      = arena.alloc<float>(static_cast<size_t>(T) * SEM_CODEBOOK_DIM);
        int32_t* codes_dev     = arena.alloc<int32_t>(static_cast<size_t>(T));
        float*   out_s_ref_dev = arena.alloc<float>(static_cast<size_t>(T) * SEM_HIDDEN_DIM);
        if (!z_e_norm || !codes_dev || !out_s_ref_dev) return REF_AUX_ERR_OOM;

        sem_enc1_inproj_l2norm_kernel<<<T, 256, 0, stream>>>(
            x_cur_f32, eng->sem_enc1_inproj_w, eng->sem_enc1_inproj_b, z_e_norm, T);

        sem_fvq_nearest_codebook_kernel<<<(T + 7) / 8, 256, 0, stream>>>(
            z_e_norm, eng->sem_codebook_norm, eng->sem_cb_norm_sq, codes_dev, T);

        sem_fvq_decode_out_proj_kernel<<<T, 256, 0, stream>>>(
            codes_dev, eng->sem_codebook, eng->sem_out_proj_w, eng->sem_out_proj_b,
            out_s_ref_dev, T);

        if (out_codes_i32_host != nullptr) {
            cudaError_t err = cudaMemcpyAsync(
                out_codes_i32_host, codes_dev,
                static_cast<size_t>(T) * sizeof(int32_t),
                cudaMemcpyDeviceToHost, stream);
            if (err != cudaSuccess) {
                set_error(eng, "semantic codes D2H failed: %s", cudaGetErrorString(err));
                return REF_AUX_ERR_CUDA;
            }
        }

        cudaError_t err = cudaMemcpyAsync(
            out_s_ref_f32_host, out_s_ref_dev,
            static_cast<size_t>(T) * SEM_HIDDEN_DIM * sizeof(float),
            cudaMemcpyDeviceToHost, stream);
        if (err != cudaSuccess) {
            set_error(eng, "semantic S_ref D2H failed: %s", cudaGetErrorString(err));
            return REF_AUX_ERR_CUDA;
        }
    }

    cudaError_t err = cudaStreamSynchronize(stream);
    if (err != cudaSuccess) {
        set_error(eng, "semantic_quantize sync failed: %s", cudaGetErrorString(err));
        return REF_AUX_ERR_CUDA;
    }
    return REF_AUX_OK;
}

REF_AUX_API int ref_aux_engine_campplus_forward(
    RefAuxEngine* eng,
    const float* fbank_f32_host,
    int T_fbank,
    float* out_style_192_f32_host
) {
    if (!eng || !fbank_f32_host || !out_style_192_f32_host || T_fbank < 2) {
        return REF_AUX_ERR_INVALID_ARG;
    }
    if (!eng->fcm_io_loaded || !eng->tdnn_loaded || !eng->head_loaded) {
        set_error(eng, "CAMPPlus weights not fully loaded");
        return REF_AUX_ERR_NOT_INITIALIZED;
    }
    for (int i = 0; i < 4; ++i) {
        if (!eng->fcm_blocks[i].loaded) {
            set_error(eng, "CAMPPlus FCM block %d not loaded", i);
            return REF_AUX_ERR_NOT_INITIALIZED;
        }
    }
    for (int b = 0; b < CAMP_NUM_BLOCKS; ++b) {
        if (!eng->transits[b].loaded) {
            set_error(eng, "CAMPPlus transit %d not loaded", b);
            return REF_AUX_ERR_NOT_INITIALIZED;
        }
        for (int li = 0; li < kCampBlockLayers[b]; ++li) {
            if (!eng->cam_blocks[b][li].loaded) {
                set_error(eng, "CAMPPlus block %d layer %d not loaded", b, li);
                return REF_AUX_ERR_NOT_INITIALIZED;
            }
        }
    }

    if (!ensure_arena(eng, eng->max_sem_frames, T_fbank)) {
        return REF_AUX_ERR_OOM;
    }

    ArenaView arena{eng->d_arena, eng->arena_bytes, 0};
    cudaStream_t stream = eng->stream;

    /* Persistent across Stage 1 -> Stage 2: fcm_out_fp16 [T_fbank, 320] */
    __half* fcm_out_fp16 = arena.alloc<__half>(static_cast<size_t>(T_fbank) * CAMP_FCM_OUT_CH);
    if (!fcm_out_fp16) return REF_AUX_ERR_OOM;
    size_t after_fcm_out_mark = arena.mark();

    /* ---- Stage 1: Temporal-Chunked FCM (2D ResNet, exact halo=12) ---- */
    {
        float*  fbank_f32  = arena.alloc<float>(static_cast<size_t>(T_fbank) * CAMP_FEAT_DIM);
        size_t  Lmax       = static_cast<size_t>(std::min(T_fbank, FCM_MAX_CHUNK_L));
        __half* buf_80     = arena.alloc<__half>(80 * Lmax * 32);
        __half* buf_a      = arena.alloc<__half>(40 * Lmax * 32);
        __half* buf_b      = arena.alloc<__half>(40 * Lmax * 32);
        __half* buf_sc     = arena.alloc<__half>(40 * Lmax * 32);
        __half* im2col_buf = arena.alloc<__half>(40ULL * FCM_TILE_T * 288ULL);
        float*  gemm_f32   = arena.alloc<float>(40ULL * FCM_TILE_T * 32ULL);
        if (!fbank_f32 || !buf_80 || !buf_a || !buf_b || !buf_sc || !im2col_buf || !gemm_f32) {
            return REF_AUX_ERR_OOM;
        }

        cudaError_t err = cudaMemcpyAsync(
            fbank_f32, fbank_f32_host,
            static_cast<size_t>(T_fbank) * CAMP_FEAT_DIM * sizeof(float),
            cudaMemcpyHostToDevice, stream);
        if (err != cudaSuccess) {
            set_error(eng, "CAMPPlus fbank H2D failed: %s", cudaGetErrorString(err));
            return REF_AUX_ERR_CUDA;
        }

        for (int t0 = 0; t0 < T_fbank; t0 += FCM_CHUNK_T) {
            int t1 = std::min(t0 + FCM_CHUNK_T, T_fbank);
            int t_in_start = std::max(0, t0 - FCM_HALO);
            int t_in_end = std::min(T_fbank, t1 + FCM_HALO);
            int L = t_in_end - t_in_start;

            /* conv1 (1->32, 3x3, s=1) + bn1 + ReLU -> buf_80 [80, L, 32] */
            int n_pix80 = 80 * L;
            fcm_conv1_bn_relu_kernel<<<(n_pix80 + 7) / 8, 256, 0, stream>>>(
                fbank_f32, eng->fcm_conv1_w, eng->fcm_bn1.scale, eng->fcm_bn1.shift,
                buf_80, T_fbank, t_in_start, L);

            /* layer1.0: [80, L, 32] -> [40, L, 32] (stride=(2,1) + shortcut) */
            {
                const FcmResBlock& fb = eng->fcm_blocks[0];
                int rc = run_fcm_conv3x3(
                    eng, buf_80, fb.conv1_w, fb.bn1, nullptr, buf_a,
                    im2col_buf, gemm_f32, 80, 40, 2, L, 1);
                if (rc != REF_AUX_OK) return rc;

                int n_pix40 = 40 * L;
                fcm_shortcut_1x1_s2_bn_kernel<<<(n_pix40 + 7) / 8, 256, 0, stream>>>(
                    buf_80, fb.sc_w, fb.sc_bn.scale, fb.sc_bn.shift, buf_sc, 40, L);

                rc = run_fcm_conv3x3(
                    eng, buf_a, fb.conv2_w, fb.bn2, buf_sc, buf_b,
                    im2col_buf, gemm_f32, 40, 40, 1, L, 1);
                if (rc != REF_AUX_OK) return rc;
            }

            /* layer1.1: buf_b [40, L, 32] -> buf_sc [40, L, 32] (identity shortcut = buf_b) */
            {
                const FcmResBlock& fb = eng->fcm_blocks[1];
                int rc = run_fcm_conv3x3(
                    eng, buf_b, fb.conv1_w, fb.bn1, nullptr, buf_a,
                    im2col_buf, gemm_f32, 40, 40, 1, L, 1);
                if (rc != REF_AUX_OK) return rc;

                rc = run_fcm_conv3x3(
                    eng, buf_a, fb.conv2_w, fb.bn2, buf_b, buf_sc,
                    im2col_buf, gemm_f32, 40, 40, 1, L, 1);
                if (rc != REF_AUX_OK) return rc;
            }

            /* layer2.0: buf_sc [40, L, 32] -> buf_b [20, L, 32] (stride=(2,1) + shortcut) */
            {
                const FcmResBlock& fb = eng->fcm_blocks[2];
                int rc = run_fcm_conv3x3(
                    eng, buf_sc, fb.conv1_w, fb.bn1, nullptr, buf_a,
                    im2col_buf, gemm_f32, 40, 20, 2, L, 1);
                if (rc != REF_AUX_OK) return rc;

                int n_pix20 = 20 * L;
                fcm_shortcut_1x1_s2_bn_kernel<<<(n_pix20 + 7) / 8, 256, 0, stream>>>(
                    buf_sc, fb.sc_w, fb.sc_bn.scale, fb.sc_bn.shift, buf_80, 20, L);

                rc = run_fcm_conv3x3(
                    eng, buf_a, fb.conv2_w, fb.bn2, buf_80, buf_b,
                    im2col_buf, gemm_f32, 20, 20, 1, L, 1);
                if (rc != REF_AUX_OK) return rc;
            }

            /* layer2.1: buf_b [20, L, 32] -> buf_sc [20, L, 32] (identity shortcut = buf_b) */
            {
                const FcmResBlock& fb = eng->fcm_blocks[3];
                int rc = run_fcm_conv3x3(
                    eng, buf_b, fb.conv1_w, fb.bn1, nullptr, buf_a,
                    im2col_buf, gemm_f32, 20, 20, 1, L, 1);
                if (rc != REF_AUX_OK) return rc;

                rc = run_fcm_conv3x3(
                    eng, buf_a, fb.conv2_w, fb.bn2, buf_b, buf_sc,
                    im2col_buf, gemm_f32, 20, 20, 1, L, 1);
                if (rc != REF_AUX_OK) return rc;
            }

            /* conv2 (32->32, 3x3, s=(2,1)) + bn2 + ReLU: buf_sc [20, L, 32] -> buf_a [10, L, 32] */
            {
                int rc = run_fcm_conv3x3(
                    eng, buf_sc, eng->fcm_conv2_w, eng->fcm_bn2, nullptr, buf_a,
                    im2col_buf, gemm_f32, 20, 10, 2, L, 1);
                if (rc != REF_AUX_OK) return rc;
            }

            /* Pack valid [t0, t1) -> fcm_out_fp16 [T_fbank, 320] */
            int valid_len = t1 - t0;
            int tot_pack = valid_len * 320;
            fcm_pack_out_kernel<<<(tot_pack + 255) / 256, 256, 0, stream>>>(
                buf_a, fcm_out_fp16, L, t0 - t_in_start, t0, valid_len);
        }
    }
    arena.rewind(after_fcm_out_mark);

    /* ---- Stage 2: TDNNLayer (320 -> 128, k=5, s=2, p=2) -> dense_buf [128, T1_pad] ---- */
    int T1 = (T_fbank + 1) / 2;
    int T1_pad = align16(T1);
    int S = (T1 + CAMP_SEG_LEN - 1) / CAMP_SEG_LEN;

    /* Allocate dense_buf right after fcm_out_fp16, then discard tdnn temporaries!
     * Wait: we can also place dense_buf at offset 0 AFTER Stage 2? No, Stage 3 only needs
     * ~15 MiB total, while fcm_out_fp16 is 2.5 MiB and Stage 1 was 23.4 MiB — keeping
     * dense_buf after fcm_out_fp16 or moving? Let's check:
     * fcm_out_fp16 (2.5 MiB) + Stage 3 (14.8 MiB) = 17.3 MiB <= 23.4 MiB! Fits easily! */
    float* dense_buf = arena.alloc<float>(1024ULL * T1_pad);
    if (!dense_buf) return REF_AUX_ERR_OOM;
    size_t after_dense_mark = arena.mark();

    {
        __half* tdnn_col = arena.alloc<__half>(static_cast<size_t>(T1) * 1600ULL);
        float*  tdnn_out = arena.alloc<float>(static_cast<size_t>(T1) * 128ULL);
        if (!tdnn_col || !tdnn_out) return REF_AUX_ERR_OOM;

        int tot_col = T1 * 1600;
        tdnn_im2col_k5_s2_kernel<<<(tot_col + 255) / 256, 256, 0, stream>>>(
            fcm_out_fp16, tdnn_col, T_fbank, T1);

        cublasStatus_t st = gemm_rm_nt_f16_f32(
            eng->cublas, T1, 128, 1600, tdnn_col, eng->tdnn_w, tdnn_out, 0.0f);
        if (st != CUBLAS_STATUS_SUCCESS) {
            set_error(eng, "CAMPPlus TDNN GEMM failed (status=%d)", static_cast<int>(st));
            return REF_AUX_ERR_CUBLAS;
        }

        int tot_out = 128 * T1_pad;
        tdnn_bn_relu_transpose_kernel<<<(tot_out + 255) / 256, 256, 0, stream>>>(
            tdnn_out, eng->tdnn_bn.scale, eng->tdnn_bn.shift, dense_buf, T1, T1_pad);
    }
    arena.rewind(after_dense_mark);

    /* ---- Stage 3: 3x (CAMDenseTDNNBlock + TransitLayer) + out_nonlinear + StatsPool + Dense ---- */
    {
        __half* act_fp16    = arena.alloc<__half>(1024ULL * T1_pad);
        float*  bn_out_f32  = arena.alloc<float>(128ULL * T1_pad);
        __half* col_fp16    = arena.alloc<__half>(384ULL * T1_pad);
        float*  y_f32       = arena.alloc<float>(32ULL * T1_pad);
        float*  global_mean = arena.alloc<float>(128);
        float*  m_seg       = arena.alloc<float>(static_cast<size_t>(32) * S);
        float*  stats_f32   = arena.alloc<float>(1024);
        float*  style_dev   = arena.alloc<float>(CAMP_EMB_DIM);
        if (!act_fp16 || !bn_out_f32 || !col_fp16 || !y_f32 ||
            !global_mean || !m_seg || !stats_f32 || !style_dev) {
            return REF_AUX_ERR_OOM;
        }

        for (int b = 0; b < CAMP_NUM_BLOCKS; ++b) {
            int n_layers = kCampBlockLayers[b];
            int dilation = kCampBlockDilation[b];

            for (int li = 0; li < n_layers; ++li) {
                const CamDenseLayer& ly = eng->cam_blocks[b][li];
                int C_in = ly.in_channels;

                /* 1. nonlinear1: BN(C_in) + ReLU -> act_fp16 [C_in, T1_pad] */
                int tot_in = C_in * T1_pad;
                bn_relu_ct_f32_to_fp16_kernel<<<(tot_in + 255) / 256, 256, 0, stream>>>(
                    dense_buf, ly.bn1.scale, ly.bn1.shift, act_fp16, C_in, T1, T1_pad);

                /* 2. linear1: Conv1d(C_in -> 128, k=1) -> bn_out_f32 [128, T1_pad] */
                cublasStatus_t st = gemm_ct_nn_f16_f32(
                    eng->cublas, CAMP_BN_CH, C_in, T1_pad,
                    ly.linear1_w, act_fp16, bn_out_f32);
                if (st != CUBLAS_STATUS_SUCCESS) {
                    set_error(eng, "CAMPPlus block%d layer%d linear1 GEMM failed", b + 1, li + 1);
                    return REF_AUX_ERR_CUBLAS;
                }

                /* 3. nonlinear2: BN(128) + ReLU in-place */
                int tot_bn = CAMP_BN_CH * T1_pad;
                bn_relu_ct_f32_inplace_kernel<<<(tot_bn + 255) / 256, 256, 0, stream>>>(
                    bn_out_f32, ly.bn2.scale, ly.bn2.shift, CAMP_BN_CH, T1, T1_pad);

                /* 4. CAM context: global mean + exact 100-frame seg_pooling + MLP + Sigmoid -> m_seg [32, S] */
                cam_global_mean_kernel<<<CAMP_BN_CH, 256, 0, stream>>>(
                    bn_out_f32, global_mean, T1, T1_pad);

                cam_seg_mlp_kernel<<<S, 128, 0, stream>>>(
                    bn_out_f32, global_mean, ly.cam1_w, ly.cam1_b,
                    ly.cam2_w, ly.cam2_b, m_seg, T1, T1_pad, S);

                /* 5. CAM linear_local: Conv1d(128 -> 32, k=3, pad=d, dilation=d) */
                int tot_col = 384 * T1_pad;
                cam_im2col_1d_k3_ct_kernel<<<(tot_col + 255) / 256, 256, 0, stream>>>(
                    bn_out_f32, col_fp16, T1, T1_pad, dilation);

                st = gemm_ct_nn_f16_f32(
                    eng->cublas, 32, 384, T1_pad,
                    ly.local_w, col_fp16, y_f32);
                if (st != CUBLAS_STATUS_SUCCESS) {
                    set_error(eng, "CAMPPlus block%d layer%d local GEMM failed", b + 1, li + 1);
                    return REF_AUX_ERR_CUBLAS;
                }

                /* 6. Gate y * m_seg and store directly at dense_buf[C_in .. C_in + 31] */
                int tot_y = 32 * T1_pad;
                cam_gate_store_kernel<<<(tot_y + 255) / 256, 256, 0, stream>>>(
                    y_f32, m_seg, dense_buf + static_cast<size_t>(C_in) * T1_pad,
                    T1, T1_pad, S);
            }

            /* TransitLayer: BN(C_in) + ReLU -> Conv1d(C_in -> C_out, k=1) -> dense_buf[0..C_out-1] */
            const CampTransit& tr = eng->transits[b];
            int tot_tr = tr.in_channels * T1_pad;
            bn_relu_ct_f32_to_fp16_kernel<<<(tot_tr + 255) / 256, 256, 0, stream>>>(
                dense_buf, tr.bn.scale, tr.bn.shift, act_fp16, tr.in_channels, T1, T1_pad);

            cublasStatus_t st = gemm_ct_nn_f16_f32(
                eng->cublas, tr.out_channels, tr.in_channels, T1_pad,
                tr.linear_w, act_fp16, dense_buf);
            if (st != CUBLAS_STATUS_SUCCESS) {
                set_error(eng, "CAMPPlus transit%d GEMM failed", b + 1);
                return REF_AUX_ERR_CUBLAS;
            }
        }

        /* out_nonlinear: BN(512) + ReLU */
        int tot_out_nl = 512 * T1_pad;
        bn_relu_ct_f32_inplace_kernel<<<(tot_out_nl + 255) / 256, 256, 0, stream>>>(
            dense_buf, eng->out_bn.scale, eng->out_bn.shift, 512, T1, T1_pad);

        /* StatsPool: [512, T1] -> [1024] (mean || unbiased_std) */
        camp_stats_pool_kernel<<<512, 256, 0, stream>>>(
            dense_buf, stats_f32, T1, T1_pad);

        /* DenseLayer: Linear(1024 -> 192) + affine=False BN(192) */
        camp_dense_bn_head_kernel<<<CAMP_EMB_DIM, 256, 0, stream>>>(
            stats_f32, eng->dense_w, eng->dense_bn.scale, eng->dense_bn.shift, style_dev);

        cudaError_t err = cudaMemcpyAsync(
            out_style_192_f32_host, style_dev,
            CAMP_EMB_DIM * sizeof(float),
            cudaMemcpyDeviceToHost, stream);
        if (err != cudaSuccess) {
            set_error(eng, "CAMPPlus style D2H failed: %s", cudaGetErrorString(err));
            return REF_AUX_ERR_CUDA;
        }
    }

    cudaError_t err = cudaStreamSynchronize(stream);
    if (err != cudaSuccess) {
        set_error(eng, "campplus_forward sync failed: %s", cudaGetErrorString(err));
        return REF_AUX_ERR_CUDA;
    }
    return REF_AUX_OK;
}

} /* extern "C" */
