/* Pure C++/CUDA Conformer + Perceiver Conditioning Engine (zero PyTorch CUDA).
 *
 * Implements BOTH IndexTTS-2 GPT conditioning pipelines inside one engine:
 *   1. Speaker conditioning (`conformer_engine_forward_spk`):
 *        w2v-bert emb [T, 1024] -> Conv2dSubsampling2 (Mode-2 Tucker r_c=128)
 *        -> 6L Conformer (d=512, 8H, d_k=64, FFN=2048, Conv k=15) -> after_norm
 *        -> 2L PerceiverResampler (dim=1280, 32 latents, 8H, ff_mult=2) -> [32, 1280]
 *   2. Emotion conditioning (`conformer_engine_forward_emo`):
 *        w2v-bert emb [T, 1024] -> Conv2dSubsampling2 (Mode-2 Tucker r_c=128)
 *        -> 4L Conformer (d=512, 4H, d_k=128, FFN=1024, Conv k=15) -> after_norm
 *        -> 2L PerceiverResampler (dim=1024, 1 latent, 4H, ff_mult=2)
 *        -> folded (emo_layer o emovec_layer) -> [1280]
 *
 * Precision & VRAM Architecture:
 *   - Mode-2 Tucker cores [512, 65408] + Conformer linears + Perceiver K%128==0 linears
 *     stored in Group-128 symmetric INT8 with FP16 per-group scales (~150 MiB total weights)
 *   - Perceiver fc2 (K=1706 / K=1365) stored in pure FP16; folded emo_proj in pure FP32
 *   - Single reused 8.33 MiB FP16 dequant buffer -> cublasGemmEx (FP16 -> FP32 Tensor Cores)
 *   - All LayerNorms, RMSNorms, Conv2d, DepthwiseConv1d, GLU, SiLU, GEGLU, residuals,
 *     RelPosition FlashAttention, and Perceiver Cross-Attention run in FP32
 *   - Total VRAM ~190 MiB (<= 240 MiB budget) for max_frames=2048 (~41s), auto-grows cleanly.
 */

#include "conformer_engine.h"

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

#define CONF_API __attribute__((visibility("default")))

static constexpr float  LN_EPS          = 1e-5f;
static constexpr float  XSCALE_512      = 22.627416997969522f; /* sqrt(512.0) */
static constexpr float  INV_SQRT_2      = 0.7071067811865475244f;
static constexpr float  INV_SQRT_64     = 0.125f;
static constexpr float  INV_SQRT_128    = 0.08838834764831845f;
static constexpr int    SUB_OUTER_T     = 64;
static constexpr int    SUB_INNER_T     = 16;
static constexpr int    CORE_ROW_CHUNK  = 64;
static constexpr size_t CUBLAS_WS_SIZE  = 4ULL * 1024ULL * 1024ULL; /* 4 MiB */

/* Max dequant buffer elements: max(64 * 65408 = 4,186,112, 3412 * 1280 = 4,367,360) */
static constexpr size_t MAX_DEQUANT_ELEMS = 3412ULL * 1280ULL;

static inline size_t align256(size_t n) {
    return (n + 255ULL) & ~255ULL;
}

static inline int subsampled_len(int T) {
    return (T - 3) / 2 + 1;
}

/* =========================================================================
 * Engine Data Structures
 * ========================================================================= */

struct Int8Linear {
    int8_t* q     = nullptr; /* [N, K] */
    __half* scale = nullptr; /* [N, K / 128] FP16 per-group scales */
    float*  bias  = nullptr; /* [N] or nullptr */
    int     N     = 0;
    int     K     = 0;
};

struct Fp16Linear {
    __half* w    = nullptr; /* [N, K] FP16 */
    float*  bias = nullptr; /* [N] or nullptr */
    int     N    = 0;
    int     K    = 0;
};

struct LayerNormWeights {
    float* w = nullptr; /* [D] */
    float* b = nullptr; /* [D] */
};

struct TuckerEmbed {
    float*  conv_w     = nullptr; /* [512, 9] FP32 */
    float*  conv_b     = nullptr; /* [512] FP32 */
    __half* u_c_t_f16  = nullptr; /* [128, 512] FP16 */
    int8_t* core_q     = nullptr; /* [512, 65408] INT8 */
    __half* core_scale = nullptr; /* [512, 511] FP16 */
    float*  out_b      = nullptr; /* [512] FP32 */
    __half* pe_f16     = nullptr; /* [pe_len, 512] FP16 */
    int     pe_len     = 0;
    bool    ready      = false;
};

struct ConformerLayer {
    /* Self-Attention (RelPositionMultiHeadedAttention) */
    LayerNormWeights norm_mha;
    Int8Linear       lin_q;    /* [512, 512] */
    Int8Linear       lin_k;    /* [512, 512] */
    Int8Linear       lin_v;    /* [512, 512] */
    Int8Linear       lin_out;  /* [512, 512] */
    Int8Linear       lin_pos;  /* [512, 512], no bias */
    float*           pos_u = nullptr; /* [512] FP32 */
    float*           pos_v = nullptr; /* [512] FP32 */

    /* Convolution Module */
    LayerNormWeights norm_conv;
    Int8Linear       pw1;      /* [1024, 512] + bias */
    float*           dw_w = nullptr; /* [15, 512] FP32 */
    float*           dw_b = nullptr; /* [512] FP32 */
    LayerNormWeights conv_norm;
    Int8Linear       pw2;      /* [512, 512] + bias */

    /* Feed-Forward Module */
    LayerNormWeights norm_ff;
    Int8Linear       ff1;      /* [ffn_dim, 512] + bias */
    Int8Linear       ff2;      /* [512, ffn_dim] + bias */

    /* Final LayerNorm */
    LayerNormWeights norm_final;

    bool ready = false;
};

struct PerceiverLayer {
    Int8Linear to_q;    /* [dim_inner, dim], no bias */
    Int8Linear to_kv;   /* [2*dim_inner, dim], no bias */
    Int8Linear to_out;  /* [dim, dim_inner], no bias */
    Int8Linear fc1;     /* [2*ff_inner, dim] + bias */
    Fp16Linear fc2;     /* [dim, ff_inner] FP16 + bias */
    bool       ready = false;
};

struct PerceiverBranch {
    int            dim         = 0;
    int            num_latents = 0;
    int            heads       = 0;
    int            dim_inner   = 0;
    int            ff_inner    = 0;
    float*         latents     = nullptr; /* [num_latents, dim] FP32 */
    Int8Linear     proj_ctx;              /* [dim, 512] + bias */
    float*         norm_gamma  = nullptr; /* [dim] FP32 */
    PerceiverLayer layers[2];
    bool           head_ready  = false;
};

struct ConformerBranch {
    int                         num_layers = 0;
    int                         heads      = 0;
    int                         head_dim   = 0;
    int                         ffn_dim    = 0;
    TuckerEmbed                 embed;
    std::vector<ConformerLayer> layers;
    LayerNormWeights            after_norm;
    bool                        after_norm_ready = false;
    PerceiverBranch             perceiver;
};

struct ConformerEngine {
    int             max_frames      = 0;
    int             max_sub_frames  = 0;
    cudaStream_t    stream          = nullptr;
    cublasHandle_t  cublas          = nullptr;

    ConformerBranch spk;
    ConformerBranch emo;

    /* Folded emo_layer o emovec_layer (FP32) */
    float*          emo_proj_w      = nullptr; /* [1280, 1024] FP32 */
    float*          emo_proj_b      = nullptr; /* [1280] FP32 */
    bool            emo_proj_ready  = false;

    /* Shared dequant buffer (~8.33 MiB) */
    __half*         d_dequant_w     = nullptr;
    size_t          dequant_bytes   = 0;

    /* Persistent hidden state [max_sub_frames, 512] FP32 + shared phase arena */
    float*          d_x             = nullptr;
    size_t          dx_bytes        = 0;
    uint8_t*        d_arena         = nullptr;
    size_t          arena_bytes     = 0;

    /* Dynamic PE buffer only allocated if T_sub > pe_len (clips > 200s) */
    __half*         d_pe_dyn        = nullptr;
    int             pe_dyn_cap      = 0;
    size_t          pe_dyn_bytes    = 0;

    /* Dedicated cuBLAS workspace */
    void*           d_cublas_ws     = nullptr;
    size_t          cublas_ws_bytes = 0;

    /* Accounting */
    size_t          weights_bytes   = 0;
    size_t          scratch_bytes   = 0;

    char            last_error[512] = {0};
};

static void set_error(ConformerEngine* eng, const char* fmt, ...) {
    if (!eng) return;
    va_list args;
    va_start(args, fmt);
    vsnprintf(eng->last_error, sizeof(eng->last_error), fmt, args);
    va_end(args);
}

static bool gpu_alloc_tracked(ConformerEngine* eng, void** ptr, size_t bytes, size_t* counter) {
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

static bool upload_f32(ConformerEngine* eng, float** d_ptr, const float* h_src, size_t count) {
    size_t bytes = count * sizeof(float);
    if (*d_ptr == nullptr) {
        if (!gpu_alloc_tracked(eng, reinterpret_cast<void**>(d_ptr), bytes, &eng->weights_bytes)) {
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

static bool upload_f16(ConformerEngine* eng, __half** d_ptr, const uint16_t* h_src, size_t count) {
    size_t bytes = count * sizeof(__half);
    if (*d_ptr == nullptr) {
        if (!gpu_alloc_tracked(eng, reinterpret_cast<void**>(d_ptr), bytes, &eng->weights_bytes)) {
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

static bool upload_int8_linear(
    ConformerEngine* eng,
    Int8Linear* lin,
    int N,
    int K,
    const int8_t* h_q,
    const uint16_t* h_scale_f16,
    const float* h_bias
) {
    lin->N = N;
    lin->K = K;
    size_t q_bytes = static_cast<size_t>(N) * static_cast<size_t>(K);
    if (lin->q == nullptr) {
        if (!gpu_alloc_tracked(eng, reinterpret_cast<void**>(&lin->q), q_bytes, &eng->weights_bytes)) {
            return false;
        }
    }
    cudaError_t err = cudaMemcpyAsync(lin->q, h_q, q_bytes, cudaMemcpyHostToDevice, eng->stream);
    if (err != cudaSuccess) {
        set_error(eng, "cudaMemcpyAsync(int8, %zu) failed: %s", q_bytes, cudaGetErrorString(err));
        return false;
    }
    size_t n_scales = static_cast<size_t>(N) * static_cast<size_t>(K / CONF_QUANT_GROUP);
    if (!upload_f16(eng, &lin->scale, h_scale_f16, n_scales)) return false;
    if (h_bias != nullptr) {
        if (!upload_f32(eng, &lin->bias, h_bias, static_cast<size_t>(N))) return false;
    }
    return true;
}

static bool upload_fp16_linear(
    ConformerEngine* eng,
    Fp16Linear* lin,
    int N,
    int K,
    const uint16_t* h_w_f16,
    const float* h_bias
) {
    lin->N = N;
    lin->K = K;
    size_t n_elems = static_cast<size_t>(N) * static_cast<size_t>(K);
    if (!upload_f16(eng, &lin->w, h_w_f16, n_elems)) return false;
    if (h_bias != nullptr) {
        if (!upload_f32(eng, &lin->bias, h_bias, static_cast<size_t>(N))) return false;
    }
    return true;
}

static bool upload_ln(
    ConformerEngine* eng,
    LayerNormWeights* ln,
    int D,
    const float* h_w,
    const float* h_b
) {
    return upload_f32(eng, &ln->w, h_w, static_cast<size_t>(D)) &&
           upload_f32(eng, &ln->b, h_b, static_cast<size_t>(D));
}

static void free_int8_linear(Int8Linear& l) {
    gpu_free_null(reinterpret_cast<void**>(&l.q));
    gpu_free_null(reinterpret_cast<void**>(&l.scale));
    gpu_free_null(reinterpret_cast<void**>(&l.bias));
}

static void free_fp16_linear(Fp16Linear& l) {
    gpu_free_null(reinterpret_cast<void**>(&l.w));
    gpu_free_null(reinterpret_cast<void**>(&l.bias));
}

static void free_ln(LayerNormWeights& ln) {
    gpu_free_null(reinterpret_cast<void**>(&ln.w));
    gpu_free_null(reinterpret_cast<void**>(&ln.b));
}

static void free_branch(ConformerBranch& b) {
    gpu_free_null(reinterpret_cast<void**>(&b.embed.conv_w));
    gpu_free_null(reinterpret_cast<void**>(&b.embed.conv_b));
    gpu_free_null(reinterpret_cast<void**>(&b.embed.u_c_t_f16));
    gpu_free_null(reinterpret_cast<void**>(&b.embed.core_q));
    gpu_free_null(reinterpret_cast<void**>(&b.embed.core_scale));
    gpu_free_null(reinterpret_cast<void**>(&b.embed.out_b));
    gpu_free_null(reinterpret_cast<void**>(&b.embed.pe_f16));
    for (auto& l : b.layers) {
        free_ln(l.norm_mha);
        free_int8_linear(l.lin_q);
        free_int8_linear(l.lin_k);
        free_int8_linear(l.lin_v);
        free_int8_linear(l.lin_out);
        free_int8_linear(l.lin_pos);
        gpu_free_null(reinterpret_cast<void**>(&l.pos_u));
        gpu_free_null(reinterpret_cast<void**>(&l.pos_v));
        free_ln(l.norm_conv);
        free_int8_linear(l.pw1);
        gpu_free_null(reinterpret_cast<void**>(&l.dw_w));
        gpu_free_null(reinterpret_cast<void**>(&l.dw_b));
        free_ln(l.conv_norm);
        free_int8_linear(l.pw2);
        free_ln(l.norm_ff);
        free_int8_linear(l.ff1);
        free_int8_linear(l.ff2);
        free_ln(l.norm_final);
    }
    free_ln(b.after_norm);
    gpu_free_null(reinterpret_cast<void**>(&b.perceiver.latents));
    free_int8_linear(b.perceiver.proj_ctx);
    gpu_free_null(reinterpret_cast<void**>(&b.perceiver.norm_gamma));
    for (int i = 0; i < 2; ++i) {
        free_int8_linear(b.perceiver.layers[i].to_q);
        free_int8_linear(b.perceiver.layers[i].to_kv);
        free_int8_linear(b.perceiver.layers[i].to_out);
        free_int8_linear(b.perceiver.layers[i].fc1);
        free_fp16_linear(b.perceiver.layers[i].fc2);
    }
}

/* =========================================================================
 * CUDA Kernels
 * ========================================================================= */

struct __align__(16) Half8 {
    __half2 h0, h1, h2, h3;
};

struct __align__(8) Half4 {
    __half2 h0, h1;
};

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, offset);
    }
    return v;
}

/* Vectorized group-128 symmetric INT8 -> FP16 dequantization.
 * W_q: [N_rows, K] int8 (K divisible by 128), scale: [N_rows, K/128] fp16, out: [N_rows, K] fp16. */
__global__ void dequant_int8_to_fp16_kernel(
    const int8_t* __restrict__ W_q,
    const __half* __restrict__ scale,
    __half*       __restrict__ out,
    int N_rows,
    int K
) {
    int row  = blockIdx.y;
    int col8 = blockIdx.x * blockDim.x + threadIdx.x;
    int K8   = K >> 3;
    if (row >= N_rows || col8 >= K8) return;

    int num_groups = K >> 7; /* K / 128 */
    int grp        = col8 >> 4; /* (col8 * 8) / 128 */
    float s        = __half2float(scale[static_cast<size_t>(row) * num_groups + grp]);

    const int2* q_row = reinterpret_cast<const int2*>(W_q + static_cast<size_t>(row) * K);
    int2 packed = q_row[col8];
    const int8_t* q8 = reinterpret_cast<const int8_t*>(&packed);

    Half8 h;
    h.h0 = __floats2half2_rn(static_cast<float>(q8[0]) * s, static_cast<float>(q8[1]) * s);
    h.h1 = __floats2half2_rn(static_cast<float>(q8[2]) * s, static_cast<float>(q8[3]) * s);
    h.h2 = __floats2half2_rn(static_cast<float>(q8[4]) * s, static_cast<float>(q8[5]) * s);
    h.h3 = __floats2half2_rn(static_cast<float>(q8[6]) * s, static_cast<float>(q8[7]) * s);

    Half8* out_row = reinterpret_cast<Half8*>(out + static_cast<size_t>(row) * K);
    out_row[col8] = h;
}

/* Fused Conv2d(1 -> 512, k=3, stride=2, pad=0, bias=True) + ReLU -> FP16.
 * Input:  emb [T, 1024] FP32
 * Output: h_tfc [bt * 511, 512] FP16 (row = lt * 511 + f, col = c)
 * grid = (511, bt), block = 256 (each thread computes 2 channels: tid and tid + 256). */
__global__ void conv2d_3x3_s2_relu_fp16_kernel(
    const float* __restrict__ emb,
    const float* __restrict__ conv_w, /* [512, 9] */
    const float* __restrict__ conv_b, /* [512] */
    __half*      __restrict__ h_tfc,  /* [bt * 511, 512] */
    int t_sub_start,
    int bt
) {
    int f  = blockIdx.x; /* 0..510 */
    int lt = blockIdx.y; /* 0..bt-1 */
    if (f >= CONF_SUB_FREQ || lt >= bt) return;

    __shared__ float patch[9];
    int tid = threadIdx.x;
    if (tid < 9) {
        int dt = tid / 3;
        int df = tid % 3;
        int in_t = (t_sub_start + lt) * 2 + dt;
        int in_f = f * 2 + df;
        patch[tid] = emb[static_cast<size_t>(in_t) * CONF_IN_DIM + in_f];
    }
    __syncthreads();

    float p0 = patch[0], p1 = patch[1], p2 = patch[2];
    float p3 = patch[3], p4 = patch[4], p5 = patch[5];
    float p6 = patch[6], p7 = patch[7], p8 = patch[8];

    __half* out_row = h_tfc + (static_cast<size_t>(lt) * CONF_SUB_FREQ + f) * CONF_MODEL_DIM;

    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        int c = tid + pass * 256;
        const float* w = conv_w + static_cast<size_t>(c) * 9;
        float acc = conv_b[c];
        acc = fmaf(w[0], p0, acc);
        acc = fmaf(w[1], p1, acc);
        acc = fmaf(w[2], p2, acc);
        acc = fmaf(w[3], p3, acc);
        acc = fmaf(w[4], p4, acc);
        acc = fmaf(w[5], p5, acc);
        acc = fmaf(w[6], p6, acc);
        acc = fmaf(w[7], p7, acc);
        acc = fmaf(w[8], p8, acc);
        out_row[c] = __float2half(acc > 0.0f ? acc : 0.0f);
    }
}

/* Shared-memory tiled transpose: h_tfr [bt, 511, 128] FP16 -> h_trf [bt, 128, 511] FP16.
 * grid = ((128+15)/16 = 8, (511+15)/16 = 32, bt), block = (16, 16). */
__global__ void transpose_tfr_to_trf_fp16_kernel(
    const __half* __restrict__ in_tfr,
    __half*       __restrict__ out_trf,
    int bt
) {
    __shared__ __half tile[16][17];
    int lt = blockIdx.z;
    if (lt >= bt) return;

    int r_in = blockIdx.x * 16 + threadIdx.x;
    int f_in = blockIdx.y * 16 + threadIdx.y;
    const __half* src = in_tfr + static_cast<size_t>(lt) * CONF_TUCKER_FLAT;
    if (f_in < CONF_SUB_FREQ && r_in < CONF_TUCKER_RANK) {
        tile[threadIdx.y][threadIdx.x] = src[f_in * CONF_TUCKER_RANK + r_in];
    }
    __syncthreads();

    int f_out = blockIdx.y * 16 + threadIdx.x;
    int r_out = blockIdx.x * 16 + threadIdx.y;
    __half* dst = out_trf + static_cast<size_t>(lt) * CONF_TUCKER_FLAT;
    if (r_out < CONF_TUCKER_RANK && f_out < CONF_SUB_FREQ) {
        dst[r_out * CONF_SUB_FREQ + f_out] = tile[threadIdx.x][threadIdx.y];
    }
}

/* Add embed.out.0 bias and multiply by RelPositionalEncoding xscale = sqrt(512).
 * grid = T_sub, block = 128 (float4). */
__global__ void add_bias_xscale_512_kernel(
    float*       __restrict__ x,
    const float* __restrict__ bias,
    int T_sub
) {
    int t   = blockIdx.x;
    int tid = threadIdx.x; /* 0..127 */
    if (t >= T_sub) return;

    float4* row = reinterpret_cast<float4*>(x + static_cast<size_t>(t) * CONF_MODEL_DIM);
    float4 v = row[tid];
    float4 b = reinterpret_cast<const float4*>(bias)[tid];
    v.x = (v.x + b.x) * XSCALE_512;
    v.y = (v.y + b.y) * XSCALE_512;
    v.z = (v.z + b.z) * XSCALE_512;
    v.w = (v.w + b.w) * XSCALE_512;
    row[tid] = v;
}

/* Fallback sinusoidal PE generator when T_sub > pe_len (clips > 200 seconds).
 * grid = T_sub, block = 256 (each thread computes 2i and 2i+1). */
__global__ void generate_sinusoidal_pe_fp16_kernel(
    __half* __restrict__ pe_out,
    int T_sub
) {
    int t = blockIdx.x;
    int i = threadIdx.x; /* 0..255 -> cols 2i and 2i+1 */
    if (t >= T_sub) return;

    double div = exp(static_cast<double>(2 * i) * (-log(10000.0) / 512.0));
    double arg = static_cast<double>(t) * div;
    __half* row = pe_out + static_cast<size_t>(t) * CONF_MODEL_DIM;
    row[2 * i]     = __float2half(static_cast<float>(sin(arg)));
    row[2 * i + 1] = __float2half(static_cast<float>(cos(arg)));
}

/* LayerNorm(512, eps=1e-5) -> FP16 output, optional mask (rows t >= valid_limit written as 0).
 * grid = T_sub, block = 128 (4 floats/thread = 512). */
__global__ void layernorm_512_to_fp16_kernel(
    const float* __restrict__ x,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    __half*      __restrict__ out_fp16,
    int T_sub,
    int valid_limit
) {
    int t   = blockIdx.x;
    int tid = threadIdx.x; /* 0..127 */
    if (t >= T_sub) return;

    Half4* out_row = reinterpret_cast<Half4*>(out_fp16 + static_cast<size_t>(t) * CONF_MODEL_DIM);
    if (t >= valid_limit) {
        Half4 z;
        z.h0 = __floats2half2_rn(0.0f, 0.0f);
        z.h1 = __floats2half2_rn(0.0f, 0.0f);
        out_row[tid] = z;
        return;
    }

    const float4* row = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * CONF_MODEL_DIM);
    float4 v = row[tid];

    __shared__ float smem[4];
    int lane = tid & 31;
    int wid  = tid >> 5;

    float ws = warp_reduce_sum(v.x + v.y + v.z + v.w);
    if (lane == 0) smem[wid] = ws;
    __syncthreads();

    if (wid == 0) {
        float s = (lane < 4) ? smem[lane] : 0.0f;
        s = warp_reduce_sum(s);
        if (lane == 0) smem[0] = s * (1.0f / 512.0f);
    }
    __syncthreads();
    float mean = smem[0];

    float dx = v.x - mean;
    float dy = v.y - mean;
    float dz = v.z - mean;
    float dw = v.w - mean;

    float wv = warp_reduce_sum(dx * dx + dy * dy + dz * dz + dw * dw);
    if (lane == 0) smem[wid] = wv;
    __syncthreads();

    if (wid == 0) {
        float s = (lane < 4) ? smem[lane] : 0.0f;
        s = warp_reduce_sum(s);
        if (lane == 0) smem[0] = rsqrtf(s * (1.0f / 512.0f) + LN_EPS);
    }
    __syncthreads();
    float inv_std = smem[0];

    float4 g = reinterpret_cast<const float4*>(gamma)[tid];
    float4 b = reinterpret_cast<const float4*>(beta)[tid];

    Half4 h;
    h.h0 = __floats2half2_rn(dx * inv_std * g.x + b.x, dy * inv_std * g.y + b.y);
    h.h1 = __floats2half2_rn(dz * inv_std * g.z + b.z, dw * inv_std * g.w + b.w);
    out_row[tid] = h;
}

/* LayerNorm(512, eps=1e-5) + SiLU -> FP16 output (for ConvolutionModule.norm -> SiLU -> pw2).
 * grid = T_sub, block = 128. */
__global__ void layernorm_512_silu_to_fp16_kernel(
    const float* __restrict__ x,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    __half*      __restrict__ out_fp16,
    int T_sub
) {
    int t   = blockIdx.x;
    int tid = threadIdx.x;
    if (t >= T_sub) return;

    const float4* row = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * CONF_MODEL_DIM);
    float4 v = row[tid];

    __shared__ float smem[4];
    int lane = tid & 31;
    int wid  = tid >> 5;

    float ws = warp_reduce_sum(v.x + v.y + v.z + v.w);
    if (lane == 0) smem[wid] = ws;
    __syncthreads();

    if (wid == 0) {
        float s = (lane < 4) ? smem[lane] : 0.0f;
        s = warp_reduce_sum(s);
        if (lane == 0) smem[0] = s * (1.0f / 512.0f);
    }
    __syncthreads();
    float mean = smem[0];

    float dx = v.x - mean;
    float dy = v.y - mean;
    float dz = v.z - mean;
    float dw = v.w - mean;

    float wv = warp_reduce_sum(dx * dx + dy * dy + dz * dz + dw * dw);
    if (lane == 0) smem[wid] = wv;
    __syncthreads();

    if (wid == 0) {
        float s = (lane < 4) ? smem[lane] : 0.0f;
        s = warp_reduce_sum(s);
        if (lane == 0) smem[0] = rsqrtf(s * (1.0f / 512.0f) + LN_EPS);
    }
    __syncthreads();
    float inv_std = smem[0];

    float4 g = reinterpret_cast<const float4*>(gamma)[tid];
    float4 b = reinterpret_cast<const float4*>(beta)[tid];

    float y0 = dx * inv_std * g.x + b.x; y0 = y0 / (1.0f + expf(-y0));
    float y1 = dy * inv_std * g.y + b.y; y1 = y1 / (1.0f + expf(-y1));
    float y2 = dz * inv_std * g.z + b.z; y2 = y2 / (1.0f + expf(-y2));
    float y3 = dw * inv_std * g.w + b.w; y3 = y3 / (1.0f + expf(-y3));

    Half4 h;
    h.h0 = __floats2half2_rn(y0, y1);
    h.h1 = __floats2half2_rn(y2, y3);
    reinterpret_cast<Half4*>(out_fp16 + static_cast<size_t>(t) * CONF_MODEL_DIM)[tid] = h;
}

/* LayerNorm(512, eps=1e-5) in-place on FP32 tensor (for norm_final and after_norm).
 * grid = T_sub, block = 128. */
__global__ void layernorm_512_inplace_kernel(
    float*       __restrict__ x,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    int T_sub
) {
    int t   = blockIdx.x;
    int tid = threadIdx.x;
    if (t >= T_sub) return;

    float4* row = reinterpret_cast<float4*>(x + static_cast<size_t>(t) * CONF_MODEL_DIM);
    float4 v = row[tid];

    __shared__ float smem[4];
    int lane = tid & 31;
    int wid  = tid >> 5;

    float ws = warp_reduce_sum(v.x + v.y + v.z + v.w);
    if (lane == 0) smem[wid] = ws;
    __syncthreads();

    if (wid == 0) {
        float s = (lane < 4) ? smem[lane] : 0.0f;
        s = warp_reduce_sum(s);
        if (lane == 0) smem[0] = s * (1.0f / 512.0f);
    }
    __syncthreads();
    float mean = smem[0];

    float dx = v.x - mean;
    float dy = v.y - mean;
    float dz = v.z - mean;
    float dw = v.w - mean;

    float wv = warp_reduce_sum(dx * dx + dy * dy + dz * dz + dw * dw);
    if (lane == 0) smem[wid] = wv;
    __syncthreads();

    if (wid == 0) {
        float s = (lane < 4) ? smem[lane] : 0.0f;
        s = warp_reduce_sum(s);
        if (lane == 0) smem[0] = rsqrtf(s * (1.0f / 512.0f) + LN_EPS);
    }
    __syncthreads();
    float inv_std = smem[0];

    float4 g = reinterpret_cast<const float4*>(gamma)[tid];
    float4 b = reinterpret_cast<const float4*>(beta)[tid];

    row[tid] = make_float4(
        dx * inv_std * g.x + b.x,
        dy * inv_std * g.y + b.y,
        dz * inv_std * g.z + b.z,
        dw * inv_std * g.w + b.w
    );
}

/* Add optional bias and transpose [T_sub, 512] -> [H, T_sub, d_k].
 * grid = (H, (T_sub + 3) / 4), block = (d_k, 4). */
__global__ void bias_transpose_512_to_htd_kernel(
    const float* __restrict__ in,
    const float* __restrict__ bias, /* may be nullptr */
    float*       __restrict__ out,
    int T_sub,
    int d_k
) {
    int h = blockIdx.x;
    int d = threadIdx.x;
    int t = blockIdx.y * blockDim.y + threadIdx.y;
    if (t >= T_sub || d >= d_k) return;

    int c = h * d_k + d;
    float v = in[static_cast<size_t>(t) * CONF_MODEL_DIM + c];
    if (bias != nullptr) v += bias[c];
    out[(static_cast<size_t>(h) * T_sub + t) * d_k + d] = v;
}

/* Tiled Online-Softmax FlashAttention for RelPositionMultiHeadedAttention (NO rel_shift).
 * scores = ( (Q + pos_bias_u) @ K^T + (Q + pos_bias_v) @ P^T ) / sqrt(HEAD_DIM)
 * Keys j >= valid_sub are masked out (-inf -> weight 0).
 * Instantiated for:
 *   - SPK: HEAD_DIM=64,  BLOCK_M=32, BLOCK_N=32, SUBWARP=8  (256 threads/block)
 *   - EMO: HEAD_DIM=128, BLOCK_M=16, BLOCK_N=16, SUBWARP=16 (256 threads/block)
 * Note: HEAD_DIM / SUBWARP == 8 floats/thread in BOTH instantiations! */
template <int HEAD_DIM, int BLOCK_M, int BLOCK_N, int SUBWARP>
__global__ void relpos_flash_attn_kernel(
    const float* __restrict__ Q,       /* [H, T_sub, HEAD_DIM] */
    const float* __restrict__ K,       /* [H, T_sub, HEAD_DIM] */
    const float* __restrict__ V,       /* [H, T_sub, HEAD_DIM] */
    const float* __restrict__ P,       /* [H, T_sub, HEAD_DIM] */
    const float* __restrict__ pos_u,   /* [H * HEAD_DIM] */
    const float* __restrict__ pos_v,   /* [H * HEAD_DIM] */
    __half*      __restrict__ out_fp16,/* [T_sub, 512] */
    int T_sub,
    int valid_sub,
    float inv_sqrt_dk
) {
    constexpr int STRIDE = HEAD_DIM + 4;
    constexpr int REGS   = HEAD_DIM / SUBWARP; /* 8 */

    __shared__ float sK[BLOCK_N][STRIDE];
    __shared__ float sP[BLOCK_N][STRIDE];
    __shared__ float sV[BLOCK_N][STRIDE];

    int tid     = threadIdx.x; /* 0..255 */
    int q_local = tid / SUBWARP;
    int lane    = tid % SUBWARP;
    int h       = blockIdx.y;
    int i       = blockIdx.x * BLOCK_M + q_local;
    bool active_q = (i < T_sub);

    const float* Q_head = Q + static_cast<size_t>(h) * T_sub * HEAD_DIM;
    const float* K_head = K + static_cast<size_t>(h) * T_sub * HEAD_DIM;
    const float* V_head = V + static_cast<size_t>(h) * T_sub * HEAD_DIM;
    const float* P_head = P + static_cast<size_t>(h) * T_sub * HEAD_DIM;
    const float* pu_h   = pos_u + h * HEAD_DIM;
    const float* pv_h   = pos_v + h * HEAD_DIM;

    float qu_reg[REGS];
    float qv_reg[REGS];
    float acc[REGS];
    #pragma unroll
    for (int k = 0; k < REGS; ++k) acc[k] = 0.0f;

    if (active_q) {
        const float* q_ptr = Q_head + static_cast<size_t>(i) * HEAD_DIM;
        #pragma unroll
        for (int k = 0; k < REGS; ++k) {
            int d = lane + k * SUBWARP;
            float qval = q_ptr[d];
            qu_reg[k] = qval + pu_h[d];
            qv_reg[k] = qval + pv_h[d];
        }
    }

    float m_i = -FLT_MAX;
    float l_i = 0.0f;

    constexpr int VEC4_PER_ROW = HEAD_DIM / 4;
    constexpr int TOTAL_VEC4   = BLOCK_N * VEC4_PER_ROW; /* 512 for both configs */

    for (int j0 = 0; j0 < valid_sub; j0 += BLOCK_N) {
        #pragma unroll
        for (int vec_idx = tid; vec_idx < TOTAL_VEC4; vec_idx += 256) {
            int jn     = vec_idx / VEC4_PER_ROW;
            int d4     = (vec_idx % VEC4_PER_ROW) * 4;
            int j_glob = j0 + jn;
            if (j_glob < valid_sub) {
                size_t off = static_cast<size_t>(j_glob) * HEAD_DIM + d4;
                float4 kv = *reinterpret_cast<const float4*>(K_head + off);
                float4 pv = *reinterpret_cast<const float4*>(P_head + off);
                float4 vv = *reinterpret_cast<const float4*>(V_head + off);
                sK[jn][d4 + 0] = kv.x; sK[jn][d4 + 1] = kv.y; sK[jn][d4 + 2] = kv.z; sK[jn][d4 + 3] = kv.w;
                sP[jn][d4 + 0] = pv.x; sP[jn][d4 + 1] = pv.y; sP[jn][d4 + 2] = pv.z; sP[jn][d4 + 3] = pv.w;
                sV[jn][d4 + 0] = vv.x; sV[jn][d4 + 1] = vv.y; sV[jn][d4 + 2] = vv.z; sV[jn][d4 + 3] = vv.w;
            }
        }
        __syncthreads();

        if (active_q) {
            unsigned mask = __activemask();
            int tile_len = valid_sub - j0;
            if (tile_len > BLOCK_N) tile_len = BLOCK_N;

            float s_tile[BLOCK_N];
            float tile_max = -FLT_MAX;

            for (int jl = 0; jl < tile_len; ++jl) {
                float dot = 0.0f;
                #pragma unroll
                for (int k = 0; k < REGS; ++k) {
                    int d = lane + k * SUBWARP;
                    dot = fmaf(qu_reg[k], sK[jl][d], dot);
                    dot = fmaf(qv_reg[k], sP[jl][d], dot);
                }
                #pragma unroll
                for (int off = SUBWARP >> 1; off > 0; off >>= 1) {
                    dot += __shfl_xor_sync(mask, dot, off);
                }
                float sc = dot * inv_sqrt_dk;
                s_tile[jl] = sc;
                tile_max = fmaxf(tile_max, sc);
            }

            float m_new = fmaxf(m_i, tile_max);
            float alpha = (m_i == -FLT_MAX) ? 0.0f : expf(m_i - m_new);
            l_i *= alpha;
            #pragma unroll
            for (int k = 0; k < REGS; ++k) {
                acc[k] *= alpha;
            }

            for (int jl = 0; jl < tile_len; ++jl) {
                float w = expf(s_tile[jl] - m_new);
                l_i += w;
                #pragma unroll
                for (int k = 0; k < REGS; ++k) {
                    acc[k] = fmaf(w, sV[jl][lane + k * SUBWARP], acc[k]);
                }
            }
            m_i = m_new;
        }
        __syncthreads();
    }

    if (active_q) {
        float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        __half* out_row = out_fp16 + static_cast<size_t>(i) * CONF_MODEL_DIM + h * HEAD_DIM;
        #pragma unroll
        for (int k = 0; k < REGS; ++k) {
            out_row[lane + k * SUBWARP] = __float2half(acc[k] * inv_l);
        }
    }
}

/* Residual update for D=512: x[t, c] += (out[t, c] + bias[c]) for t < valid_limit.
 * grid = valid_limit, block = 128 (float4). */
__global__ void add_bias_residual_512_kernel(
    float*       __restrict__ x,
    const float* __restrict__ out,
    const float* __restrict__ bias,
    int valid_limit
) {
    int t   = blockIdx.x;
    int tid = threadIdx.x; /* 0..127 */
    if (t >= valid_limit) return;

    float4* rx = reinterpret_cast<float4*>(x + static_cast<size_t>(t) * CONF_MODEL_DIM);
    const float4* ro = reinterpret_cast<const float4*>(out + static_cast<size_t>(t) * CONF_MODEL_DIM);
    const float4* rb = reinterpret_cast<const float4*>(bias);

    float4 vx = rx[tid];
    float4 vo = ro[tid];
    float4 vb = rb[tid];

    vx.x += vo.x + vb.x;
    vx.y += vo.y + vb.y;
    vx.z += vo.z + vb.z;
    vx.w += vo.w + vb.w;
    rx[tid] = vx;
}

/* Bias + GLU on [T_sub, 1024] -> [T_sub, 512] FP32.
 * grid = T_sub, block = 128 (float4). */
__global__ void bias_glu_512_kernel(
    const float* __restrict__ in_1024,
    const float* __restrict__ bias_1024,
    float*       __restrict__ out_512,
    int T_sub
) {
    int t   = blockIdx.x;
    int tid = threadIdx.x; /* 0..127 */
    if (t >= T_sub) return;

    const float4* ra = reinterpret_cast<const float4*>(in_1024 + static_cast<size_t>(t) * 1024);
    const float4* rb = reinterpret_cast<const float4*>(in_1024 + static_cast<size_t>(t) * 1024 + 512);
    const float4* ba = reinterpret_cast<const float4*>(bias_1024);
    const float4* bb = reinterpret_cast<const float4*>(bias_1024 + 512);
    float4* ro = reinterpret_cast<float4*>(out_512 + static_cast<size_t>(t) * 512);

    float4 a = ra[tid];
    float4 b = rb[tid];
    float4 b0 = ba[tid];
    float4 b1 = bb[tid];

    float4 o;
    o.x = (a.x + b0.x) / (1.0f + expf(-(b.x + b1.x)));
    o.y = (a.y + b0.y) / (1.0f + expf(-(b.y + b1.y)));
    o.z = (a.z + b0.z) / (1.0f + expf(-(b.z + b1.z)));
    o.w = (a.w + b0.w) / (1.0f + expf(-(b.w + b1.w)));
    ro[tid] = o;
}

/* Symmetrical Depthwise Conv1d (kernel_size=15, pad=7, bias=True) on [T_sub, 512] FP32.
 * dw_w: [15, 512] FP32 (coalesced along c), dw_b: [512] FP32.
 * grid = (2, (T_sub + 7) / 8), block = 256. */
__global__ void sym_dwconv_k15_bias_512_kernel(
    const float* __restrict__ glu,
    const float* __restrict__ dw_w,
    const float* __restrict__ dw_b,
    float*       __restrict__ out,
    int T_sub
) {
    constexpr int TILE_T = 8;
    constexpr int PAD    = (CONF_CONV_KERNEL - 1) / 2; /* 7 */
    int c  = blockIdx.x * blockDim.x + threadIdx.x; /* 0..511 */
    int t0 = blockIdx.y * TILE_T;
    if (c >= CONF_MODEL_DIM || t0 >= T_sub) return;

    float w[CONF_CONV_KERNEL];
    #pragma unroll
    for (int k = 0; k < CONF_CONV_KERNEL; ++k) {
        w[k] = dw_w[k * CONF_MODEL_DIM + c];
    }
    float bias = dw_b[c];

    float xbuf[CONF_CONV_KERNEL + TILE_T - 1]; /* 22 values */
    #pragma unroll
    for (int i = 0; i < CONF_CONV_KERNEL + TILE_T - 1; ++i) {
        int s = t0 - PAD + i;
        xbuf[i] = (s >= 0 && s < T_sub) ? glu[static_cast<size_t>(s) * CONF_MODEL_DIM + c] : 0.0f;
    }

    for (int dt = 0; dt < TILE_T; ++dt) {
        int t = t0 + dt;
        if (t >= T_sub) break;
        float acc = bias;
        #pragma unroll
        for (int k = 0; k < CONF_CONV_KERNEL; ++k) {
            acc = fmaf(w[k], xbuf[dt + k], acc);
        }
        out[static_cast<size_t>(t) * CONF_MODEL_DIM + c] = acc;
    }
}

/* Fused Bias + SiLU + FP32->FP16 for Conformer FFN intermediate [T_sub, FFN_DIM] (1024 or 2048).
 * grid = ((FFN_DIM/4 + 255)/256, T_sub), block = 256. */
__global__ void bias_silu_f32_to_fp16_kernel(
    const float* __restrict__ in,
    const float* __restrict__ bias,
    __half*      __restrict__ out,
    int T_sub,
    int ffn_dim
) {
    int c4 = blockIdx.x * blockDim.x + threadIdx.x;
    int t  = blockIdx.y;
    int d4 = ffn_dim >> 2;
    if (t >= T_sub || c4 >= d4) return;

    float4 v = reinterpret_cast<const float4*>(in + static_cast<size_t>(t) * ffn_dim)[c4];
    float4 b = reinterpret_cast<const float4*>(bias)[c4];

    float x0 = v.x + b.x; x0 = x0 / (1.0f + expf(-x0));
    float x1 = v.y + b.y; x1 = x1 / (1.0f + expf(-x1));
    float x2 = v.z + b.z; x2 = x2 / (1.0f + expf(-x2));
    float x3 = v.w + b.w; x3 = x3 / (1.0f + expf(-x3));

    Half4 h;
    h.h0 = __floats2half2_rn(x0, x1);
    h.h1 = __floats2half2_rn(x2, x3);
    reinterpret_cast<Half4*>(out + static_cast<size_t>(t) * ffn_dim)[c4] = h;
}

/* Generic FP32 -> FP16 conversion (D divisible by 4). */
__global__ void f32_to_fp16_vec4_kernel(
    const float* __restrict__ in,
    __half*      __restrict__ out,
    size_t n_vec4
) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n_vec4) return;
    float4 v = reinterpret_cast<const float4*>(in)[idx];
    Half4 h;
    h.h0 = __floats2half2_rn(v.x, v.y);
    h.h1 = __floats2half2_rn(v.z, v.w);
    reinterpret_cast<Half4*>(out)[idx] = h;
}

/* Add bias + FP32->FP16 for [M, D] (D divisible by 4). */
__global__ void add_bias_f32_to_fp16_kernel(
    const float* __restrict__ in,
    const float* __restrict__ bias,
    __half*      __restrict__ out,
    int M,
    int D
) {
    int c4 = blockIdx.x * blockDim.x + threadIdx.x;
    int m  = blockIdx.y;
    int d4 = D >> 2;
    if (m >= M || c4 >= d4) return;

    float4 v = reinterpret_cast<const float4*>(in + static_cast<size_t>(m) * D)[c4];
    float4 b = reinterpret_cast<const float4*>(bias)[c4];
    Half4 h;
    h.h0 = __floats2half2_rn(v.x + b.x, v.y + b.y);
    h.h1 = __floats2half2_rn(v.z + b.z, v.w + b.w);
    reinterpret_cast<Half4*>(out + static_cast<size_t>(m) * D)[c4] = h;
}

/* Perceiver Cross-Attention (HEAD_DIM=64, 8 warps cooperating over N_kv keys via online softmax).
 * Q:  [N_q, H * 64] FP32
 * KV: [N_kv, 2 * H * 64] FP32 (K = [0..H*64-1], V = [H*64..2*H*64-1])
 * out_fp16: [N_q, H * 64] FP16
 * grid = (N_q, H), block = (32, 8). */
__global__ void perceiver_cross_attn_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ KV,
    __half*      __restrict__ out_fp16,
    int N_q,
    int N_kv,
    int H
) {
    int q_idx = blockIdx.x;
    int h     = blockIdx.y;
    int lane  = threadIdx.x; /* 0..31 -> handles d=lane and d=lane+32 */
    int wid   = threadIdx.y; /* 0..7 */
    if (q_idx >= N_q || h >= H) return;

    int dim_inner = H * 64;
    int kv_stride = dim_inner * 2;
    const float* q_ptr = Q + static_cast<size_t>(q_idx) * dim_inner + h * 64;
    float q0 = q_ptr[lane];
    float q1 = q_ptr[lane + 32];

    float m_w   = -FLT_MAX;
    float l_w   = 0.0f;
    float acc0  = 0.0f;
    float acc1  = 0.0f;

    for (int j = wid; j < N_kv; j += 8) {
        const float* k_ptr = KV + static_cast<size_t>(j) * kv_stride + h * 64;
        const float* v_ptr = k_ptr + dim_inner;

        float dot = fmaf(q0, k_ptr[lane], q1 * k_ptr[lane + 32]);
        float sc  = warp_reduce_sum(dot) * INV_SQRT_64;

        float m_new = fmaxf(m_w, sc);
        float alpha = (m_w == -FLT_MAX) ? 0.0f : expf(m_w - m_new);
        float p     = expf(sc - m_new);
        l_w  = fmaf(l_w, alpha, p);
        acc0 = fmaf(p, v_ptr[lane], acc0 * alpha);
        acc1 = fmaf(p, v_ptr[lane + 32], acc1 * alpha);
        m_w  = m_new;
    }

    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_acc[8][64];

    if (lane == 0) {
        s_m[wid] = m_w;
        s_l[wid] = l_w;
    }
    s_acc[wid][lane]      = acc0;
    s_acc[wid][lane + 32] = acc1;
    __syncthreads();

    if (wid == 0) {
        float M = -FLT_MAX;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (s_l[w] > 0.0f) M = fmaxf(M, s_m[w]);
        }
        float L = 0.0f;
        float o0 = 0.0f;
        float o1 = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (s_l[w] > 0.0f) {
                float ew = expf(s_m[w] - M);
                L  = fmaf(s_l[w], ew, L);
                o0 = fmaf(s_acc[w][lane], ew, o0);
                o1 = fmaf(s_acc[w][lane + 32], ew, o1);
            }
        }
        float inv_L = (L > 0.0f) ? (1.0f / L) : 0.0f;
        __half* out_ptr = out_fp16 + static_cast<size_t>(q_idx) * dim_inner + h * 64;
        out_ptr[lane]      = __float2half(o0 * inv_L);
        out_ptr[lane + 32] = __float2half(o1 * inv_L);
    }
}

/* Residual add for Perceiver [N_q, D] with optional bias (D divisible by 4). */
__global__ void add_residual_vec4_kernel(
    float*       __restrict__ x,
    const float* __restrict__ delta,
    const float* __restrict__ bias, /* may be nullptr */
    int N_q,
    int D
) {
    int c4 = blockIdx.x * blockDim.x + threadIdx.x;
    int q  = blockIdx.y;
    int d4 = D >> 2;
    if (q >= N_q || c4 >= d4) return;

    float4* rx = reinterpret_cast<float4*>(x + static_cast<size_t>(q) * D);
    const float4* rd = reinterpret_cast<const float4*>(delta + static_cast<size_t>(q) * D);
    float4 vx = rx[c4];
    float4 vd = rd[c4];
    if (bias != nullptr) {
        float4 vb = reinterpret_cast<const float4*>(bias)[c4];
        vx.x += vd.x + vb.x;
        vx.y += vd.y + vb.y;
        vx.z += vd.z + vb.z;
        vx.w += vd.w + vb.w;
    } else {
        vx.x += vd.x;
        vx.y += vd.y;
        vx.z += vd.z;
        vx.w += vd.w;
    }
    rx[c4] = vx;
}

/* Perceiver FeedForward Bias + GEGLU + FP32->FP16:
 * in:  [N_q, 2 * ff_inner] FP32
 * out: [N_q, ff_inner] FP16
 * GEGLU: x * F.gelu(gate), where F.gelu(g) = 0.5 * g * (1 + erf(g / sqrt(2))). */
__global__ void bias_geglu_f32_to_fp16_kernel(
    const float* __restrict__ in,
    const float* __restrict__ bias,
    __half*      __restrict__ out,
    int N_q,
    int ff_inner
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int q = blockIdx.y;
    if (q >= N_q || c >= ff_inner) return;

    const float* row = in + static_cast<size_t>(q) * (2 * ff_inner);
    float xv   = row[c] + bias[c];
    float gate = row[c + ff_inner] + bias[c + ff_inner];
    float gelu = 0.5f * gate * (1.0f + erff(gate * INV_SQRT_2));
    out[static_cast<size_t>(q) * ff_inner + c] = __float2half(xv * gelu);
}

/* Perceiver RMSNorm in-place: F.normalize(x, dim=-1, eps=1e-12) * sqrt(D) * gamma.
 * D = 1280 or 1024 (divisible by 4, <= 1280).
 * grid = N_q, block = 256 (each thread handles 1 or 2 float4s). */
__global__ void perceiver_rmsnorm_inplace_kernel(
    float*       __restrict__ x,
    const float* __restrict__ gamma,
    int N_q,
    int D
) {
    int q   = blockIdx.x;
    int tid = threadIdx.x; /* 0..255 */
    if (q >= N_q) return;

    int d4 = D >> 2; /* 320 for 1280, 256 for 1024 */
    float4* row = reinterpret_cast<float4*>(x + static_cast<size_t>(q) * D);

    float sum_sq = 0.0f;
    for (int i = tid; i < d4; i += blockDim.x) {
        float4 v = row[i];
        sum_sq = fmaf(v.x, v.x, sum_sq);
        sum_sq = fmaf(v.y, v.y, sum_sq);
        sum_sq = fmaf(v.z, v.z, sum_sq);
        sum_sq = fmaf(v.w, v.w, sum_sq);
    }

    __shared__ float smem[8];
    int lane = tid & 31;
    int wid  = tid >> 5;
    float ws = warp_reduce_sum(sum_sq);
    if (lane == 0) smem[wid] = ws;
    __syncthreads();

    if (wid == 0) {
        float s = (lane < 8) ? smem[lane] : 0.0f;
        s = warp_reduce_sum(s);
        if (lane == 0) {
            float norm = fmaxf(sqrtf(s), 1e-12f);
            smem[0] = sqrtf(static_cast<float>(D)) / norm;
        }
    }
    __syncthreads();
    float scale = smem[0];

    const float4* g4 = reinterpret_cast<const float4*>(gamma);
    for (int i = tid; i < d4; i += blockDim.x) {
        float4 v = row[i];
        float4 g = g4[i];
        row[i] = make_float4(
            v.x * scale * g.x,
            v.y * scale * g.y,
            v.z * scale * g.z,
            v.w * scale * g.w
        );
    }
}

/* Exact FP32 GEMV for folded (emo_layer o emovec_layer): y[1280] = W[1280, 1024] @ x[1024] + b[1280].
 * grid = 320, block = 128 (4 warps = 4 output rows per block). */
__global__ void emo_proj_gemv_f32_kernel(
    const float* __restrict__ W, /* [1280, 1024] */
    const float* __restrict__ b, /* [1280] */
    const float* __restrict__ x, /* [1024] */
    float*       __restrict__ y  /* [1280] */
) {
    int wid  = threadIdx.x >> 5; /* 0..3 */
    int lane = threadIdx.x & 31; /* 0..31 */
    int row  = blockIdx.x * 4 + wid;
    if (row >= CONF_EMO_OUT_DIM) return;

    const float4* w4 = reinterpret_cast<const float4*>(W + static_cast<size_t>(row) * CONF_EMO_PERC_DIM);
    const float4* x4 = reinterpret_cast<const float4*>(x);

    float acc = 0.0f;
    #pragma unroll
    for (int i = lane; i < (CONF_EMO_PERC_DIM / 4); i += 32) {
        float4 wv = w4[i];
        float4 xv = x4[i];
        acc = fmaf(wv.x, xv.x, acc);
        acc = fmaf(wv.y, xv.y, acc);
        acc = fmaf(wv.z, xv.z, acc);
        acc = fmaf(wv.w, xv.w, acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        y[row] = acc + b[row];
    }
}

/* =========================================================================
 * Scratch Arena Management
 * ========================================================================= */

static size_t compute_arena_bytes(int max_frames) {
    int max_sub = std::max(1, subsampled_len(max_frames));
    size_t T     = static_cast<size_t>(max_frames);
    size_t T_sub = static_cast<size_t>(max_sub);

    /* Phase 0: Conv2dSubsampling2 + Tucker:
     * d_emb [T, 1024] FP32
     * + h_proj [SUB_OUTER_T, 65408] FP16
     * + h_tfc  [SUB_INNER_T * 511, 512] FP16
     * + h_tfr  [SUB_INNER_T * 511, 128] FP16 */
    size_t p0 = align256(T * CONF_IN_DIM * sizeof(float))
              + align256(static_cast<size_t>(SUB_OUTER_T) * CONF_TUCKER_FLAT * sizeof(__half))
              + align256(static_cast<size_t>(SUB_INNER_T) * CONF_SUB_FREQ * CONF_MODEL_DIM * sizeof(__half))
              + align256(static_cast<size_t>(SUB_INNER_T) * CONF_SUB_FREQ * CONF_TUCKER_RANK * sizeof(__half));

    /* Phase 1: Conformer Self-Attention:
     * h_fp16 [T_sub, 512] + Q,K,V,P [T_sub, 512] FP32 + tmp [T_sub, 512] FP32 */
    size_t p1 = align256(T_sub * CONF_MODEL_DIM * sizeof(__half))
              + align256(T_sub * CONF_MODEL_DIM * sizeof(float)) * 5;

    /* Phase 2: Conformer Conv Module:
     * h_fp16 [T_sub, 512] + pw1 [T_sub, 1024] FP32 + glu [T_sub, 512] FP32 + dw [T_sub, 512] FP32 */
    size_t p2 = align256(T_sub * CONF_MODEL_DIM * sizeof(__half))
              + align256(T_sub * (2 * CONF_MODEL_DIM) * sizeof(float))
              + align256(T_sub * CONF_MODEL_DIM * sizeof(float)) * 2;

    /* Phase 3: Conformer FFN:
     * h_fp16 [T_sub, 512] + mid_f32 [T_sub, 2048] + mid_fp16 [T_sub, 2048] + out_f32 [T_sub, 512] */
    size_t p3 = align256(T_sub * CONF_MODEL_DIM * sizeof(__half))
              + align256(T_sub * CONF_SPK_FFN_DIM * sizeof(float))
              + align256(T_sub * CONF_SPK_FFN_DIM * sizeof(__half))
              + align256(T_sub * CONF_MODEL_DIM * sizeof(float));

    /* Phase 4: Perceiver (worst case = SPK: dim=1280, num_latents=32, dim_inner=512, ff_inner=1706):
     * x_fp16 [T_sub, 512] + x_proj_f32 [T_sub, 1280] + x_proj_fp16 [T_sub, 1280]
     * + kv_f32 [32 + T_sub, 1024] + lat_f32 [32, 1280] + lat_fp16 [32, 1280]
     * + q_f32 [32, 512] + attn_fp16 [32, 512] + ff_f32 [32, 3412] + ff_fp16 [32, 1706]
     * + tmp_f32 [32, 1280] + emo_out [1280] */
    size_t p4 = align256(T_sub * CONF_MODEL_DIM * sizeof(__half))
              + align256(T_sub * CONF_SPK_PERC_DIM * sizeof(float))
              + align256(T_sub * CONF_SPK_PERC_DIM * sizeof(__half))
              + align256((CONF_SPK_PERC_LATENTS + T_sub) * (2 * CONF_SPK_PERC_INNER) * sizeof(float))
              + align256(CONF_SPK_PERC_LATENTS * CONF_SPK_PERC_DIM * sizeof(float))
              + align256(CONF_SPK_PERC_LATENTS * CONF_SPK_PERC_DIM * sizeof(__half))
              + align256(CONF_SPK_PERC_LATENTS * CONF_SPK_PERC_INNER * sizeof(float))
              + align256(CONF_SPK_PERC_LATENTS * CONF_SPK_PERC_INNER * sizeof(__half))
              + align256(CONF_SPK_PERC_LATENTS * (2 * CONF_SPK_PERC_FF_INNER) * sizeof(float))
              + align256(CONF_SPK_PERC_LATENTS * CONF_SPK_PERC_FF_INNER * sizeof(__half))
              + align256(CONF_SPK_PERC_LATENTS * CONF_SPK_PERC_DIM * sizeof(float))
              + align256(CONF_EMO_OUT_DIM * sizeof(float));

    return std::max({p0, p1, p2, p3, p4});
}

static bool ensure_capacity(ConformerEngine* eng, int needed_frames) {
    if (needed_frames <= eng->max_frames && eng->d_x != nullptr && eng->d_arena != nullptr) {
        return true;
    }
    int new_cap = std::max(needed_frames, eng->max_frames > 0 ? eng->max_frames * 2 : 2048);
    if (new_cap < 64) new_cap = 64;
    int new_sub = std::max(1, subsampled_len(new_cap));

    if (eng->d_x) {
        cudaFree(eng->d_x);
        eng->d_x = nullptr;
        eng->scratch_bytes -= eng->dx_bytes;
        eng->dx_bytes = 0;
    }
    if (eng->d_arena) {
        cudaFree(eng->d_arena);
        eng->d_arena = nullptr;
        eng->scratch_bytes -= eng->arena_bytes;
        eng->arena_bytes = 0;
    }

    size_t x_sz = align256(static_cast<size_t>(new_sub) * CONF_MODEL_DIM * sizeof(float));
    size_t a_sz = compute_arena_bytes(new_cap);

    if (!gpu_alloc_tracked(eng, reinterpret_cast<void**>(&eng->d_x), x_sz, &eng->scratch_bytes)) {
        return false;
    }
    eng->dx_bytes = x_sz;

    if (!gpu_alloc_tracked(eng, reinterpret_cast<void**>(&eng->d_arena), a_sz, &eng->scratch_bytes)) {
        cudaFree(eng->d_x);
        eng->d_x = nullptr;
        eng->scratch_bytes -= eng->dx_bytes;
        eng->dx_bytes = 0;
        return false;
    }
    eng->arena_bytes    = a_sz;
    eng->max_frames     = new_cap;
    eng->max_sub_frames = new_sub;
    return true;
}

static bool ensure_pe_dyn(ConformerEngine* eng, int T_sub) {
    if (T_sub <= eng->pe_dyn_cap && eng->d_pe_dyn != nullptr) return true;
    if (eng->d_pe_dyn) {
        cudaFree(eng->d_pe_dyn);
        eng->d_pe_dyn = nullptr;
        eng->scratch_bytes -= eng->pe_dyn_bytes;
        eng->pe_dyn_bytes = 0;
        eng->pe_dyn_cap = 0;
    }
    size_t bytes = align256(static_cast<size_t>(T_sub) * CONF_MODEL_DIM * sizeof(__half));
    if (!gpu_alloc_tracked(eng, reinterpret_cast<void**>(&eng->d_pe_dyn), bytes, &eng->scratch_bytes)) {
        return false;
    }
    eng->pe_dyn_cap   = T_sub;
    eng->pe_dyn_bytes = bytes;
    return true;
}

/* =========================================================================
 * GEMM Helpers (FP16 x FP16 -> FP32 or FP16 via Tensor Cores)
 * ========================================================================= */

/* Row-major: C[M, N] (FP32, stride ldc) = A[M, K] (FP16) @ B^T[K, N] (FP16). */
static bool gemm_fp16_to_f32_ldc(
    ConformerEngine* eng,
    int M, int N, int K,
    const __half* A,
    const __half* B,
    float* C,
    int ldc
) {
    const float alpha = 1.0f;
    const float beta  = 0.0f;
    cublasStatus_t st = cublasGemmEx(
        eng->cublas,
        CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        B, CUDA_R_16F, K,
        A, CUDA_R_16F, K,
        &beta,
        C, CUDA_R_32F, ldc,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP
    );
    if (st != CUBLAS_STATUS_SUCCESS) {
        set_error(eng, "cublasGemmEx(f16->f32, M=%d,N=%d,K=%d,ldc=%d) failed: %d", M, N, K, ldc, static_cast<int>(st));
        return false;
    }
    return true;
}

/* Row-major: C[M, N] (FP16) = A[M, K] (FP16) @ B^T[K, N] (FP16) with FP32 accum. */
static bool gemm_fp16_to_fp16(
    ConformerEngine* eng,
    int M, int N, int K,
    const __half* A,
    const __half* B,
    __half* C
) {
    const float alpha = 1.0f;
    const float beta  = 0.0f;
    cublasStatus_t st = cublasGemmEx(
        eng->cublas,
        CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        B, CUDA_R_16F, K,
        A, CUDA_R_16F, K,
        &beta,
        C, CUDA_R_16F, N,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP
    );
    if (st != CUBLAS_STATUS_SUCCESS) {
        set_error(eng, "cublasGemmEx(f16->f16, M=%d,N=%d,K=%d) failed: %d", M, N, K, static_cast<int>(st));
        return false;
    }
    return true;
}

/* Dequantize group-128 INT8 linear [N, K] into d_dequant_w and run GEMM A[M, K] @ W^T -> C[M, N] FP32. */
static bool dequant_and_gemm(
    ConformerEngine* eng,
    int M,
    const __half* A,
    const Int8Linear& W,
    float* C
) {
    int K8 = W.K >> 3;
    dim3 block(256);
    dim3 grid((K8 + 255) / 256, W.N);
    dequant_int8_to_fp16_kernel<<<grid, block, 0, eng->stream>>>(
        W.q, W.scale, eng->d_dequant_w, W.N, W.K
    );
    return gemm_fp16_to_f32_ldc(eng, M, W.N, W.K, A, eng->d_dequant_w, C, W.N);
}

/* =========================================================================
 * Branch Execution Helpers
 * ========================================================================= */

static bool branch_is_ready(const ConformerBranch& b) {
    if (!b.embed.ready || !b.after_norm_ready || !b.perceiver.head_ready) return false;
    for (int l = 0; l < b.num_layers; ++l) {
        if (!b.layers[l].ready) return false;
    }
    if (!b.perceiver.layers[0].ready || !b.perceiver.layers[1].ready) return false;
    return true;
}

static bool run_conformer_encoder(
    ConformerEngine* eng,
    const ConformerBranch& b,
    const float* emb_f32_host,
    int T,
    int T_sub,
    int valid_sub
) {
    cudaStream_t st = eng->stream;

    /* ---- Phase 0: Conv2dSubsampling2 + Mode-2 Tucker (r_c=128) ---- */
    size_t off0 = 0;
    float* d_emb = reinterpret_cast<float*>(eng->d_arena + off0);
    off0 += align256(static_cast<size_t>(T) * CONF_IN_DIM * sizeof(float));
    __half* d_h_proj = reinterpret_cast<__half*>(eng->d_arena + off0);
    off0 += align256(static_cast<size_t>(SUB_OUTER_T) * CONF_TUCKER_FLAT * sizeof(__half));
    __half* d_h_tfc = reinterpret_cast<__half*>(eng->d_arena + off0);
    off0 += align256(static_cast<size_t>(SUB_INNER_T) * CONF_SUB_FREQ * CONF_MODEL_DIM * sizeof(__half));
    __half* d_h_tfr = reinterpret_cast<__half*>(eng->d_arena + off0);

    cudaError_t err = cudaMemcpyAsync(
        d_emb, emb_f32_host,
        static_cast<size_t>(T) * CONF_IN_DIM * sizeof(float),
        cudaMemcpyHostToDevice, st
    );
    if (err != cudaSuccess) {
        set_error(eng, "H2D input copy failed: %s", cudaGetErrorString(err));
        return false;
    }

    for (int t_outer = 0; t_outer < T_sub; t_outer += SUB_OUTER_T) {
        int bt_outer = std::min(SUB_OUTER_T, T_sub - t_outer);

        /* Inner mini-tiles: Conv2d -> ReLU -> U_c -> Transpose into d_h_proj[0..bt_outer) */
        for (int t_in = 0; t_in < bt_outer; t_in += SUB_INNER_T) {
            int bt = std::min(SUB_INNER_T, bt_outer - t_in);
            dim3 g_conv(CONF_SUB_FREQ, bt);
            conv2d_3x3_s2_relu_fp16_kernel<<<g_conv, 256, 0, st>>>(
                d_emb, b.embed.conv_w, b.embed.conv_b, d_h_tfc, t_outer + t_in, bt
            );
            /* [bt * 511, 512] @ U_c_T^T [512, 128] -> [bt * 511, 128] FP16 */
            if (!gemm_fp16_to_fp16(
                    eng, bt * CONF_SUB_FREQ, CONF_TUCKER_RANK, CONF_MODEL_DIM,
                    d_h_tfc, b.embed.u_c_t_f16, d_h_tfr)) {
                return false;
            }
            /* Transpose [bt, 511, 128] -> [bt, 128, 511] into d_h_proj[t_in .. t_in+bt) */
            dim3 g_tr((CONF_TUCKER_RANK + 15) / 16, (CONF_SUB_FREQ + 15) / 16, bt);
            dim3 b_tr(16, 16);
            transpose_tfr_to_trf_fp16_kernel<<<g_tr, b_tr, 0, st>>>(
                d_h_tfr, d_h_proj + static_cast<size_t>(t_in) * CONF_TUCKER_FLAT, bt
            );
        }

        /* Row-chunked Tucker core INT8 dequant + GEMM into eng->d_x[t_outer..t_outer+bt_outer, 0..512) */
        int K8 = CONF_TUCKER_FLAT >> 3;
        int num_groups = CONF_TUCKER_FLAT >> 7; /* 511 */
        for (int r0 = 0; r0 < CONF_MODEL_DIM; r0 += CORE_ROW_CHUNK) {
            int nrows = std::min(CORE_ROW_CHUNK, CONF_MODEL_DIM - r0);
            dim3 g_dq((K8 + 255) / 256, nrows);
            dequant_int8_to_fp16_kernel<<<g_dq, 256, 0, st>>>(
                b.embed.core_q + static_cast<size_t>(r0) * CONF_TUCKER_FLAT,
                b.embed.core_scale + static_cast<size_t>(r0) * num_groups,
                eng->d_dequant_w,
                nrows,
                CONF_TUCKER_FLAT
            );
            float* c_ptr = eng->d_x + static_cast<size_t>(t_outer) * CONF_MODEL_DIM + r0;
            if (!gemm_fp16_to_f32_ldc(
                    eng, bt_outer, nrows, CONF_TUCKER_FLAT,
                    d_h_proj, eng->d_dequant_w, c_ptr, CONF_MODEL_DIM)) {
                return false;
            }
        }
    }

    /* Add embed.out.0 bias + multiply by sqrt(512) */
    add_bias_xscale_512_kernel<<<T_sub, 128, 0, st>>>(eng->d_x, b.embed.out_b, T_sub);

    /* Positional encoding pointer (FP16 [T_sub, 512]) */
    const __half* d_pos_emb_fp16 = b.embed.pe_f16;
    if (T_sub > b.embed.pe_len) {
        if (!ensure_pe_dyn(eng, T_sub)) return false;
        generate_sinusoidal_pe_fp16_kernel<<<T_sub, 256, 0, st>>>(eng->d_pe_dyn, T_sub);
        d_pos_emb_fp16 = eng->d_pe_dyn;
    }

    /* ---- Conformer Encoder Layers ---- */
    size_t sz_h_fp16 = align256(static_cast<size_t>(T_sub) * CONF_MODEL_DIM * sizeof(__half));
    size_t sz_f512   = align256(static_cast<size_t>(T_sub) * CONF_MODEL_DIM * sizeof(float));

    for (int l = 0; l < b.num_layers; ++l) {
        const ConformerLayer& ly = b.layers[l];

        /* 1. Self-Attention (RelPositionMultiHeadedAttention) */
        {
            __half* d_h_fp16 = reinterpret_cast<__half*>(eng->d_arena);
            float*  d_Q      = reinterpret_cast<float*>(eng->d_arena + sz_h_fp16);
            float*  d_K      = reinterpret_cast<float*>(eng->d_arena + sz_h_fp16 + sz_f512 * 1);
            float*  d_V      = reinterpret_cast<float*>(eng->d_arena + sz_h_fp16 + sz_f512 * 2);
            float*  d_P      = reinterpret_cast<float*>(eng->d_arena + sz_h_fp16 + sz_f512 * 3);
            float*  d_tmp    = reinterpret_cast<float*>(eng->d_arena + sz_h_fp16 + sz_f512 * 4);

            layernorm_512_to_fp16_kernel<<<T_sub, 128, 0, st>>>(
                eng->d_x, ly.norm_mha.w, ly.norm_mha.b, d_h_fp16, T_sub, T_sub
            );

            dim3 b_tr(b.head_dim, 4);
            dim3 g_tr(b.heads, (T_sub + 3) / 4);

            if (!dequant_and_gemm(eng, T_sub, d_h_fp16, ly.lin_q, d_tmp)) return false;
            bias_transpose_512_to_htd_kernel<<<g_tr, b_tr, 0, st>>>(d_tmp, ly.lin_q.bias, d_Q, T_sub, b.head_dim);

            if (!dequant_and_gemm(eng, T_sub, d_h_fp16, ly.lin_k, d_tmp)) return false;
            bias_transpose_512_to_htd_kernel<<<g_tr, b_tr, 0, st>>>(d_tmp, ly.lin_k.bias, d_K, T_sub, b.head_dim);

            if (!dequant_and_gemm(eng, T_sub, d_h_fp16, ly.lin_v, d_tmp)) return false;
            bias_transpose_512_to_htd_kernel<<<g_tr, b_tr, 0, st>>>(d_tmp, ly.lin_v.bias, d_V, T_sub, b.head_dim);

            if (!dequant_and_gemm(eng, T_sub, d_pos_emb_fp16, ly.lin_pos, d_tmp)) return false;
            bias_transpose_512_to_htd_kernel<<<g_tr, b_tr, 0, st>>>(d_tmp, nullptr, d_P, T_sub, b.head_dim);

            if (b.head_dim == 64) {
                dim3 g_fa((T_sub + 31) / 32, b.heads);
                relpos_flash_attn_kernel<64, 32, 32, 8><<<g_fa, 256, 0, st>>>(
                    d_Q, d_K, d_V, d_P, ly.pos_u, ly.pos_v, d_h_fp16, T_sub, valid_sub, INV_SQRT_64
                );
            } else {
                dim3 g_fa((T_sub + 15) / 16, b.heads);
                relpos_flash_attn_kernel<128, 16, 16, 16><<<g_fa, 256, 0, st>>>(
                    d_Q, d_K, d_V, d_P, ly.pos_u, ly.pos_v, d_h_fp16, T_sub, valid_sub, INV_SQRT_128
                );
            }

            if (!dequant_and_gemm(eng, T_sub, d_h_fp16, ly.lin_out, d_tmp)) return false;
            add_bias_residual_512_kernel<<<T_sub, 128, 0, st>>>(eng->d_x, d_tmp, ly.lin_out.bias, T_sub);
        }

        /* 2. Convolution Module */
        {
            __half* d_h_fp16 = reinterpret_cast<__half*>(eng->d_arena);
            float*  d_pw1    = reinterpret_cast<float*>(eng->d_arena + sz_h_fp16);
            size_t  sz_pw1   = align256(static_cast<size_t>(T_sub) * (2 * CONF_MODEL_DIM) * sizeof(float));
            float*  d_glu    = reinterpret_cast<float*>(eng->d_arena + sz_h_fp16 + sz_pw1);
            float*  d_dw     = reinterpret_cast<float*>(eng->d_arena + sz_h_fp16 + sz_pw1 + sz_f512);

            /* Pre-norm + mask zeroing for t >= valid_sub */
            layernorm_512_to_fp16_kernel<<<T_sub, 128, 0, st>>>(
                eng->d_x, ly.norm_conv.w, ly.norm_conv.b, d_h_fp16, T_sub, valid_sub
            );

            if (!dequant_and_gemm(eng, T_sub, d_h_fp16, ly.pw1, d_pw1)) return false;
            bias_glu_512_kernel<<<T_sub, 128, 0, st>>>(d_pw1, ly.pw1.bias, d_glu, T_sub);

            dim3 g_dw(2, (T_sub + 7) / 8);
            sym_dwconv_k15_bias_512_kernel<<<g_dw, 256, 0, st>>>(d_glu, ly.dw_w, ly.dw_b, d_dw, T_sub);

            layernorm_512_silu_to_fp16_kernel<<<T_sub, 128, 0, st>>>(
                d_dw, ly.conv_norm.w, ly.conv_norm.b, d_h_fp16, T_sub
            );

            if (!dequant_and_gemm(eng, T_sub, d_h_fp16, ly.pw2, d_dw)) return false;
            /* Post-conv mask: only frames t < valid_sub add conv output to residual */
            if (valid_sub > 0) {
                add_bias_residual_512_kernel<<<valid_sub, 128, 0, st>>>(eng->d_x, d_dw, ly.pw2.bias, valid_sub);
            }
        }

        /* 3. Feed-Forward Module (ff_scale = 1.0) */
        {
            __half* d_h_fp16 = reinterpret_cast<__half*>(eng->d_arena);
            size_t  sz_mid32 = align256(static_cast<size_t>(T_sub) * b.ffn_dim * sizeof(float));
            size_t  sz_mid16 = align256(static_cast<size_t>(T_sub) * b.ffn_dim * sizeof(__half));
            float*  d_mid32  = reinterpret_cast<float*>(eng->d_arena + sz_h_fp16);
            __half* d_mid16  = reinterpret_cast<__half*>(eng->d_arena + sz_h_fp16 + sz_mid32);
            float*  d_out32  = reinterpret_cast<float*>(eng->d_arena + sz_h_fp16 + sz_mid32 + sz_mid16);

            layernorm_512_to_fp16_kernel<<<T_sub, 128, 0, st>>>(
                eng->d_x, ly.norm_ff.w, ly.norm_ff.b, d_h_fp16, T_sub, T_sub
            );

            if (!dequant_and_gemm(eng, T_sub, d_h_fp16, ly.ff1, d_mid32)) return false;

            dim3 g_act(((b.ffn_dim >> 2) + 255) / 256, T_sub);
            bias_silu_f32_to_fp16_kernel<<<g_act, 256, 0, st>>>(d_mid32, ly.ff1.bias, d_mid16, T_sub, b.ffn_dim);

            if (!dequant_and_gemm(eng, T_sub, d_mid16, ly.ff2, d_out32)) return false;
            add_bias_residual_512_kernel<<<T_sub, 128, 0, st>>>(eng->d_x, d_out32, ly.ff2.bias, T_sub);
        }

        /* 4. Final LayerNorm */
        layernorm_512_inplace_kernel<<<T_sub, 128, 0, st>>>(eng->d_x, ly.norm_final.w, ly.norm_final.b, T_sub);
    }

    /* 5. after_norm */
    layernorm_512_inplace_kernel<<<T_sub, 128, 0, st>>>(eng->d_x, b.after_norm.w, b.after_norm.b, T_sub);
    return true;
}

static bool run_perceiver(
    ConformerEngine* eng,
    const PerceiverBranch& p,
    int valid_sub,
    float** out_latents_dev
) {
    cudaStream_t st = eng->stream;
    int N_q       = p.num_latents;
    int D         = p.dim;
    int dim_inner = p.dim_inner;
    int ff_inner  = p.ff_inner;
    int N_kv      = N_q + valid_sub;

    /* Arena layout for Perceiver */
    size_t off = 0;
    __half* d_x_fp16 = reinterpret_cast<__half*>(eng->d_arena + off);
    off += align256(static_cast<size_t>(std::max(1, valid_sub)) * CONF_MODEL_DIM * sizeof(__half));
    float* d_xproj_f32 = reinterpret_cast<float*>(eng->d_arena + off);
    off += align256(static_cast<size_t>(std::max(1, valid_sub)) * D * sizeof(float));
    __half* d_xproj_fp16 = reinterpret_cast<__half*>(eng->d_arena + off);
    off += align256(static_cast<size_t>(std::max(1, valid_sub)) * D * sizeof(__half));
    float* d_kv_f32 = reinterpret_cast<float*>(eng->d_arena + off);
    off += align256(static_cast<size_t>(N_kv) * (2 * dim_inner) * sizeof(float));
    float* d_lat_f32 = reinterpret_cast<float*>(eng->d_arena + off);
    off += align256(static_cast<size_t>(N_q) * D * sizeof(float));
    __half* d_lat_fp16 = reinterpret_cast<__half*>(eng->d_arena + off);
    off += align256(static_cast<size_t>(N_q) * D * sizeof(__half));
    float* d_q_f32 = reinterpret_cast<float*>(eng->d_arena + off);
    off += align256(static_cast<size_t>(N_q) * dim_inner * sizeof(float));
    __half* d_attn_fp16 = reinterpret_cast<__half*>(eng->d_arena + off);
    off += align256(static_cast<size_t>(N_q) * dim_inner * sizeof(__half));
    float* d_ff_f32 = reinterpret_cast<float*>(eng->d_arena + off);
    off += align256(static_cast<size_t>(N_q) * (2 * ff_inner) * sizeof(float));
    __half* d_ff_fp16 = reinterpret_cast<__half*>(eng->d_arena + off);
    off += align256(static_cast<size_t>(N_q) * ff_inner * sizeof(__half));
    float* d_tmp_f32 = reinterpret_cast<float*>(eng->d_arena + off);

    /* Project valid context frames [valid_sub, 512] -> [valid_sub, D] FP16 */
    if (valid_sub > 0) {
        size_t n_vec4 = (static_cast<size_t>(valid_sub) * CONF_MODEL_DIM) >> 2;
        f32_to_fp16_vec4_kernel<<<(n_vec4 + 255) / 256, 256, 0, st>>>(eng->d_x, d_x_fp16, n_vec4);
        if (!dequant_and_gemm(eng, valid_sub, d_x_fp16, p.proj_ctx, d_xproj_f32)) return false;
        dim3 g_pb(((D >> 2) + 255) / 256, valid_sub);
        add_bias_f32_to_fp16_kernel<<<g_pb, 256, 0, st>>>(d_xproj_f32, p.proj_ctx.bias, d_xproj_fp16, valid_sub, D);
    }

    /* Initialize latents [N_q, D] FP32 */
    cudaError_t err = cudaMemcpyAsync(
        d_lat_f32, p.latents,
        static_cast<size_t>(N_q) * D * sizeof(float),
        cudaMemcpyDeviceToDevice, st
    );
    if (err != cudaSuccess) {
        set_error(eng, "latents D2D copy failed: %s", cudaGetErrorString(err));
        return false;
    }

    size_t lat_vec4 = (static_cast<size_t>(N_q) * D) >> 2;
    dim3 g_res(((D >> 2) + 255) / 256, N_q);

    for (int l = 0; l < 2; ++l) {
        const PerceiverLayer& ly = p.layers[l];

        /* 1. Cross-Attention (context = cat([latents, x_proj], dim=0)) */
        f32_to_fp16_vec4_kernel<<<(lat_vec4 + 255) / 256, 256, 0, st>>>(d_lat_f32, d_lat_fp16, lat_vec4);

        /* Q = to_q(latents) */
        if (!dequant_and_gemm(eng, N_q, d_lat_fp16, ly.to_q, d_q_f32)) return false;

        /* Dequant to_kv ONCE, then apply to latents -> KV[0..N_q) and x_proj -> KV[N_q..N_kv) */
        {
            int K8 = ly.to_kv.K >> 3;
            dim3 g_dq((K8 + 255) / 256, ly.to_kv.N);
            dequant_int8_to_fp16_kernel<<<g_dq, 256, 0, st>>>(
                ly.to_kv.q, ly.to_kv.scale, eng->d_dequant_w, ly.to_kv.N, ly.to_kv.K
            );
            if (!gemm_fp16_to_f32_ldc(eng, N_q, ly.to_kv.N, ly.to_kv.K, d_lat_fp16, eng->d_dequant_w, d_kv_f32, ly.to_kv.N)) {
                return false;
            }
            if (valid_sub > 0) {
                float* d_kv_ctx = d_kv_f32 + static_cast<size_t>(N_q) * ly.to_kv.N;
                if (!gemm_fp16_to_f32_ldc(eng, valid_sub, ly.to_kv.N, ly.to_kv.K, d_xproj_fp16, eng->d_dequant_w, d_kv_ctx, ly.to_kv.N)) {
                    return false;
                }
            }
        }

        /* Multi-head cross-attention */
        dim3 g_attn(N_q, p.heads);
        dim3 b_attn(32, 8);
        perceiver_cross_attn_kernel<<<g_attn, b_attn, 0, st>>>(
            d_q_f32, d_kv_f32, d_attn_fp16, N_q, N_kv, p.heads
        );

        /* to_out + residual */
        if (!dequant_and_gemm(eng, N_q, d_attn_fp16, ly.to_out, d_tmp_f32)) return false;
        add_residual_vec4_kernel<<<g_res, 256, 0, st>>>(d_lat_f32, d_tmp_f32, nullptr, N_q, D);

        /* 2. FeedForward (fc1 -> GEGLU -> fc2) + residual */
        f32_to_fp16_vec4_kernel<<<(lat_vec4 + 255) / 256, 256, 0, st>>>(d_lat_f32, d_lat_fp16, lat_vec4);
        if (!dequant_and_gemm(eng, N_q, d_lat_fp16, ly.fc1, d_ff_f32)) return false;

        dim3 g_geglu((ff_inner + 255) / 256, N_q);
        bias_geglu_f32_to_fp16_kernel<<<g_geglu, 256, 0, st>>>(d_ff_f32, ly.fc1.bias, d_ff_fp16, N_q, ff_inner);

        if (!gemm_fp16_to_f32_ldc(eng, N_q, ly.fc2.N, ly.fc2.K, d_ff_fp16, ly.fc2.w, d_tmp_f32, ly.fc2.N)) {
            return false;
        }
        add_residual_vec4_kernel<<<g_res, 256, 0, st>>>(d_lat_f32, d_tmp_f32, ly.fc2.bias, N_q, D);
    }

    /* Final RMSNorm */
    perceiver_rmsnorm_inplace_kernel<<<N_q, 256, 0, st>>>(d_lat_f32, p.norm_gamma, N_q, D);
    *out_latents_dev = d_lat_f32;
    return true;
}

/* =========================================================================
 * Exported C API
 * ========================================================================= */

extern "C" {

CONF_API ConformerEngine* conformer_engine_create(int max_frames) {
    if (max_frames <= 0) max_frames = 2048;

    ConformerEngine* eng = new (std::nothrow) ConformerEngine();
    if (!eng) return nullptr;

    /* Configure SPK branch */
    eng->spk.num_layers = CONF_SPK_LAYERS;
    eng->spk.heads      = CONF_SPK_HEADS;
    eng->spk.head_dim   = CONF_SPK_HEAD_DIM;
    eng->spk.ffn_dim    = CONF_SPK_FFN_DIM;
    eng->spk.layers.resize(CONF_SPK_LAYERS);
    eng->spk.perceiver.dim         = CONF_SPK_PERC_DIM;
    eng->spk.perceiver.num_latents = CONF_SPK_PERC_LATENTS;
    eng->spk.perceiver.heads       = CONF_SPK_PERC_HEADS;
    eng->spk.perceiver.dim_inner   = CONF_SPK_PERC_INNER;
    eng->spk.perceiver.ff_inner    = CONF_SPK_PERC_FF_INNER;

    /* Configure EMO branch */
    eng->emo.num_layers = CONF_EMO_LAYERS;
    eng->emo.heads      = CONF_EMO_HEADS;
    eng->emo.head_dim   = CONF_EMO_HEAD_DIM;
    eng->emo.ffn_dim    = CONF_EMO_FFN_DIM;
    eng->emo.layers.resize(CONF_EMO_LAYERS);
    eng->emo.perceiver.dim         = CONF_EMO_PERC_DIM;
    eng->emo.perceiver.num_latents = CONF_EMO_PERC_LATENTS;
    eng->emo.perceiver.heads       = CONF_EMO_PERC_HEADS;
    eng->emo.perceiver.dim_inner   = CONF_EMO_PERC_INNER;
    eng->emo.perceiver.ff_inner    = CONF_EMO_PERC_FF_INNER;

    cudaError_t err = cudaStreamCreateWithFlags(&eng->stream, cudaStreamNonBlocking);
    if (err != cudaSuccess) {
        delete eng;
        return nullptr;
    }

    cublasStatus_t cst = cublasCreate(&eng->cublas);
    if (cst != CUBLAS_STATUS_SUCCESS) {
        cudaStreamDestroy(eng->stream);
        delete eng;
        return nullptr;
    }
    cublasSetStream(eng->cublas, eng->stream);
    cublasSetMathMode(eng->cublas, CUBLAS_TENSOR_OP_MATH);

    if (!gpu_alloc_tracked(eng, &eng->d_cublas_ws, CUBLAS_WS_SIZE, &eng->cublas_ws_bytes)) {
        conformer_engine_destroy(eng);
        return nullptr;
    }
    cublasSetWorkspace(eng->cublas, eng->d_cublas_ws, CUBLAS_WS_SIZE);

    size_t dq_bytes = align256(MAX_DEQUANT_ELEMS * sizeof(__half));
    if (!gpu_alloc_tracked(eng, reinterpret_cast<void**>(&eng->d_dequant_w), dq_bytes, &eng->scratch_bytes)) {
        conformer_engine_destroy(eng);
        return nullptr;
    }
    eng->dequant_bytes = dq_bytes;

    if (!ensure_capacity(eng, max_frames)) {
        conformer_engine_destroy(eng);
        return nullptr;
    }

    return eng;
}

CONF_API void conformer_engine_destroy(ConformerEngine* eng) {
    if (!eng) return;
    if (eng->stream) {
        cudaStreamSynchronize(eng->stream);
    }
    free_branch(eng->spk);
    free_branch(eng->emo);
    gpu_free_null(reinterpret_cast<void**>(&eng->emo_proj_w));
    gpu_free_null(reinterpret_cast<void**>(&eng->emo_proj_b));
    gpu_free_null(reinterpret_cast<void**>(&eng->d_dequant_w));
    gpu_free_null(reinterpret_cast<void**>(&eng->d_x));
    gpu_free_null(reinterpret_cast<void**>(&eng->d_arena));
    gpu_free_null(reinterpret_cast<void**>(&eng->d_pe_dyn));
    gpu_free_null(&eng->d_cublas_ws);

    if (eng->cublas) cublasDestroy(eng->cublas);
    if (eng->stream) cudaStreamDestroy(eng->stream);
    delete eng;
}

CONF_API size_t conformer_engine_vram_bytes(const ConformerEngine* eng) {
    if (!eng) return 0;
    return eng->weights_bytes + eng->scratch_bytes + eng->cublas_ws_bytes;
}

CONF_API int conformer_engine_vram_breakdown(
    const ConformerEngine* eng,
    size_t* weights_bytes,
    size_t* scratch_bytes,
    size_t* cublas_ws_bytes
) {
    if (!eng) return CONF_ERR_INVALID_ARG;
    if (weights_bytes)   *weights_bytes   = eng->weights_bytes;
    if (scratch_bytes)   *scratch_bytes   = eng->scratch_bytes;
    if (cublas_ws_bytes) *cublas_ws_bytes = eng->cublas_ws_bytes;
    return CONF_OK;
}

CONF_API const char* conformer_engine_last_error(const ConformerEngine* eng) {
    if (!eng) return "null engine";
    return eng->last_error;
}

CONF_API int conformer_engine_set_embed(
    ConformerEngine* eng,
    int which,
    const float* conv_w,
    const float* conv_b,
    const uint16_t* u_c_t_f16,
    const int8_t* core_q,
    const uint16_t* core_scale_f16,
    const float* out_b,
    const uint16_t* pe_f16,
    int pe_len
) {
    if (!eng || !conv_w || !conv_b || !u_c_t_f16 || !core_q || !core_scale_f16 || !out_b || !pe_f16 || pe_len <= 0) {
        set_error(eng, "set_embed: invalid argument");
        return CONF_ERR_INVALID_ARG;
    }
    if (which != CONF_BRANCH_SPK && which != CONF_BRANCH_EMO) {
        set_error(eng, "set_embed: invalid branch %d", which);
        return CONF_ERR_INVALID_ARG;
    }
    TuckerEmbed& e = (which == CONF_BRANCH_SPK) ? eng->spk.embed : eng->emo.embed;
    if (!upload_f32(eng, &e.conv_w, conv_w, static_cast<size_t>(CONF_MODEL_DIM) * 9)) return CONF_ERR_CUDA;
    if (!upload_f32(eng, &e.conv_b, conv_b, CONF_MODEL_DIM)) return CONF_ERR_CUDA;
    if (!upload_f16(eng, &e.u_c_t_f16, u_c_t_f16, static_cast<size_t>(CONF_TUCKER_RANK) * CONF_MODEL_DIM)) return CONF_ERR_CUDA;

    size_t core_bytes = static_cast<size_t>(CONF_MODEL_DIM) * CONF_TUCKER_FLAT;
    if (e.core_q == nullptr) {
        if (!gpu_alloc_tracked(eng, reinterpret_cast<void**>(&e.core_q), core_bytes, &eng->weights_bytes)) {
            return CONF_ERR_OOM;
        }
    }
    cudaError_t err = cudaMemcpyAsync(e.core_q, core_q, core_bytes, cudaMemcpyHostToDevice, eng->stream);
    if (err != cudaSuccess) {
        set_error(eng, "set_embed core_q memcpy failed: %s", cudaGetErrorString(err));
        return CONF_ERR_CUDA;
    }
    if (!upload_f16(eng, &e.core_scale, core_scale_f16, static_cast<size_t>(CONF_MODEL_DIM) * CONF_SUB_FREQ)) return CONF_ERR_CUDA;
    if (!upload_f32(eng, &e.out_b, out_b, CONF_MODEL_DIM)) return CONF_ERR_CUDA;

    if (e.pe_f16 != nullptr && e.pe_len != pe_len) {
        size_t old_bytes = static_cast<size_t>(e.pe_len) * CONF_MODEL_DIM * sizeof(__half);
        gpu_free_null(reinterpret_cast<void**>(&e.pe_f16));
        eng->weights_bytes -= old_bytes;
    }
    if (!upload_f16(eng, &e.pe_f16, pe_f16, static_cast<size_t>(pe_len) * CONF_MODEL_DIM)) return CONF_ERR_CUDA;
    e.pe_len = pe_len;
    e.ready  = true;
    cudaStreamSynchronize(eng->stream);
    return CONF_OK;
}

CONF_API int conformer_engine_set_conformer_layer(
    ConformerEngine* eng,
    int which,
    int layer_idx,
    const float* norm_mha_w, const float* norm_mha_b,
    const int8_t* q_q,   const uint16_t* q_s,   const float* q_b,
    const int8_t* k_q,   const uint16_t* k_s,   const float* k_b,
    const int8_t* v_q,   const uint16_t* v_s,   const float* v_b,
    const int8_t* out_q, const uint16_t* out_s, const float* out_b,
    const int8_t* pos_q, const uint16_t* pos_s,
    const float* pos_bias_u, const float* pos_bias_v,
    const float* norm_conv_w, const float* norm_conv_b,
    const int8_t* pw1_q, const uint16_t* pw1_s, const float* pw1_b,
    const float* dw_w_ktc, const float* dw_b,
    const float* conv_norm_w, const float* conv_norm_b,
    const int8_t* pw2_q, const uint16_t* pw2_s, const float* pw2_b,
    const float* norm_ff_w, const float* norm_ff_b,
    const int8_t* ff1_q, const uint16_t* ff1_s, const float* ff1_b,
    const int8_t* ff2_q, const uint16_t* ff2_s, const float* ff2_b,
    const float* norm_final_w, const float* norm_final_b
) {
    if (!eng || (which != CONF_BRANCH_SPK && which != CONF_BRANCH_EMO)) {
        set_error(eng, "set_conformer_layer: invalid branch");
        return CONF_ERR_INVALID_ARG;
    }
    ConformerBranch& b = (which == CONF_BRANCH_SPK) ? eng->spk : eng->emo;
    if (layer_idx < 0 || layer_idx >= b.num_layers) {
        set_error(eng, "set_conformer_layer: invalid layer_idx %d", layer_idx);
        return CONF_ERR_INVALID_ARG;
    }
    if (!norm_mha_w || !norm_mha_b || !q_q || !q_s || !q_b || !k_q || !k_s || !k_b ||
        !v_q || !v_s || !v_b || !out_q || !out_s || !out_b || !pos_q || !pos_s ||
        !pos_bias_u || !pos_bias_v || !norm_conv_w || !norm_conv_b ||
        !pw1_q || !pw1_s || !pw1_b || !dw_w_ktc || !dw_b || !conv_norm_w || !conv_norm_b ||
        !pw2_q || !pw2_s || !pw2_b || !norm_ff_w || !norm_ff_b ||
        !ff1_q || !ff1_s || !ff1_b || !ff2_q || !ff2_s || !ff2_b ||
        !norm_final_w || !norm_final_b) {
        set_error(eng, "set_conformer_layer: null pointer");
        return CONF_ERR_INVALID_ARG;
    }

    ConformerLayer& ly = b.layers[layer_idx];
    if (!upload_ln(eng, &ly.norm_mha, CONF_MODEL_DIM, norm_mha_w, norm_mha_b)) return CONF_ERR_CUDA;
    if (!upload_int8_linear(eng, &ly.lin_q,   CONF_MODEL_DIM, CONF_MODEL_DIM, q_q,   q_s,   q_b))   return CONF_ERR_CUDA;
    if (!upload_int8_linear(eng, &ly.lin_k,   CONF_MODEL_DIM, CONF_MODEL_DIM, k_q,   k_s,   k_b))   return CONF_ERR_CUDA;
    if (!upload_int8_linear(eng, &ly.lin_v,   CONF_MODEL_DIM, CONF_MODEL_DIM, v_q,   v_s,   v_b))   return CONF_ERR_CUDA;
    if (!upload_int8_linear(eng, &ly.lin_out, CONF_MODEL_DIM, CONF_MODEL_DIM, out_q, out_s, out_b)) return CONF_ERR_CUDA;
    if (!upload_int8_linear(eng, &ly.lin_pos, CONF_MODEL_DIM, CONF_MODEL_DIM, pos_q, pos_s, nullptr)) return CONF_ERR_CUDA;
    if (!upload_f32(eng, &ly.pos_u, pos_bias_u, CONF_MODEL_DIM)) return CONF_ERR_CUDA;
    if (!upload_f32(eng, &ly.pos_v, pos_bias_v, CONF_MODEL_DIM)) return CONF_ERR_CUDA;

    if (!upload_ln(eng, &ly.norm_conv, CONF_MODEL_DIM, norm_conv_w, norm_conv_b)) return CONF_ERR_CUDA;
    if (!upload_int8_linear(eng, &ly.pw1, 2 * CONF_MODEL_DIM, CONF_MODEL_DIM, pw1_q, pw1_s, pw1_b)) return CONF_ERR_CUDA;
    if (!upload_f32(eng, &ly.dw_w, dw_w_ktc, static_cast<size_t>(CONF_CONV_KERNEL) * CONF_MODEL_DIM)) return CONF_ERR_CUDA;
    if (!upload_f32(eng, &ly.dw_b, dw_b, CONF_MODEL_DIM)) return CONF_ERR_CUDA;
    if (!upload_ln(eng, &ly.conv_norm, CONF_MODEL_DIM, conv_norm_w, conv_norm_b)) return CONF_ERR_CUDA;
    if (!upload_int8_linear(eng, &ly.pw2, CONF_MODEL_DIM, CONF_MODEL_DIM, pw2_q, pw2_s, pw2_b)) return CONF_ERR_CUDA;

    if (!upload_ln(eng, &ly.norm_ff, CONF_MODEL_DIM, norm_ff_w, norm_ff_b)) return CONF_ERR_CUDA;
    if (!upload_int8_linear(eng, &ly.ff1, b.ffn_dim, CONF_MODEL_DIM, ff1_q, ff1_s, ff1_b)) return CONF_ERR_CUDA;
    if (!upload_int8_linear(eng, &ly.ff2, CONF_MODEL_DIM, b.ffn_dim, ff2_q, ff2_s, ff2_b)) return CONF_ERR_CUDA;

    if (!upload_ln(eng, &ly.norm_final, CONF_MODEL_DIM, norm_final_w, norm_final_b)) return CONF_ERR_CUDA;

    ly.ready = true;
    cudaStreamSynchronize(eng->stream);
    return CONF_OK;
}

CONF_API int conformer_engine_set_after_norm(
    ConformerEngine* eng,
    int which,
    const float* w,
    const float* b
) {
    if (!eng || !w || !b || (which != CONF_BRANCH_SPK && which != CONF_BRANCH_EMO)) {
        set_error(eng, "set_after_norm: invalid argument");
        return CONF_ERR_INVALID_ARG;
    }
    ConformerBranch& br = (which == CONF_BRANCH_SPK) ? eng->spk : eng->emo;
    if (!upload_ln(eng, &br.after_norm, CONF_MODEL_DIM, w, b)) return CONF_ERR_CUDA;
    br.after_norm_ready = true;
    cudaStreamSynchronize(eng->stream);
    return CONF_OK;
}

CONF_API int conformer_engine_set_perceiver_head(
    ConformerEngine* eng,
    int which,
    const float* latents,
    const int8_t* proj_q,
    const uint16_t* proj_s,
    const float* proj_b,
    const float* norm_gamma
) {
    if (!eng || !latents || !proj_q || !proj_s || !proj_b || !norm_gamma ||
        (which != CONF_BRANCH_SPK && which != CONF_BRANCH_EMO)) {
        set_error(eng, "set_perceiver_head: invalid argument");
        return CONF_ERR_INVALID_ARG;
    }
    PerceiverBranch& p = (which == CONF_BRANCH_SPK) ? eng->spk.perceiver : eng->emo.perceiver;
    if (!upload_f32(eng, &p.latents, latents, static_cast<size_t>(p.num_latents) * p.dim)) return CONF_ERR_CUDA;
    if (!upload_int8_linear(eng, &p.proj_ctx, p.dim, CONF_MODEL_DIM, proj_q, proj_s, proj_b)) return CONF_ERR_CUDA;
    if (!upload_f32(eng, &p.norm_gamma, norm_gamma, p.dim)) return CONF_ERR_CUDA;
    p.head_ready = true;
    cudaStreamSynchronize(eng->stream);
    return CONF_OK;
}

CONF_API int conformer_engine_set_perceiver_layer(
    ConformerEngine* eng,
    int which,
    int layer_idx,
    const int8_t* to_q_q,   const uint16_t* to_q_s,
    const int8_t* to_kv_q,  const uint16_t* to_kv_s,
    const int8_t* to_out_q, const uint16_t* to_out_s,
    const int8_t* fc1_q,    const uint16_t* fc1_s, const float* fc1_b,
    const uint16_t* fc2_f16, const float* fc2_b
) {
    if (!eng || (which != CONF_BRANCH_SPK && which != CONF_BRANCH_EMO) ||
        layer_idx < 0 || layer_idx >= 2 ||
        !to_q_q || !to_q_s || !to_kv_q || !to_kv_s || !to_out_q || !to_out_s ||
        !fc1_q || !fc1_s || !fc1_b || !fc2_f16 || !fc2_b) {
        set_error(eng, "set_perceiver_layer: invalid argument");
        return CONF_ERR_INVALID_ARG;
    }
    PerceiverBranch& p = (which == CONF_BRANCH_SPK) ? eng->spk.perceiver : eng->emo.perceiver;
    PerceiverLayer& ly = p.layers[layer_idx];
    if (!upload_int8_linear(eng, &ly.to_q,   p.dim_inner,     p.dim,       to_q_q,   to_q_s,   nullptr)) return CONF_ERR_CUDA;
    if (!upload_int8_linear(eng, &ly.to_kv,  2 * p.dim_inner, p.dim,       to_kv_q,  to_kv_s,  nullptr)) return CONF_ERR_CUDA;
    if (!upload_int8_linear(eng, &ly.to_out, p.dim,           p.dim_inner, to_out_q, to_out_s, nullptr)) return CONF_ERR_CUDA;
    if (!upload_int8_linear(eng, &ly.fc1,    2 * p.ff_inner,  p.dim,       fc1_q,    fc1_s,    fc1_b))   return CONF_ERR_CUDA;
    if (!upload_fp16_linear(eng, &ly.fc2,    p.dim,           p.ff_inner,  fc2_f16,  fc2_b))             return CONF_ERR_CUDA;
    ly.ready = true;
    cudaStreamSynchronize(eng->stream);
    return CONF_OK;
}

CONF_API int conformer_engine_set_emo_proj(
    ConformerEngine* eng,
    const float* w_eff_f32,
    const float* b_eff_f32
) {
    if (!eng || !w_eff_f32 || !b_eff_f32) {
        set_error(eng, "set_emo_proj: invalid argument");
        return CONF_ERR_INVALID_ARG;
    }
    if (!upload_f32(eng, &eng->emo_proj_w, w_eff_f32, static_cast<size_t>(CONF_EMO_OUT_DIM) * CONF_EMO_PERC_DIM)) return CONF_ERR_CUDA;
    if (!upload_f32(eng, &eng->emo_proj_b, b_eff_f32, CONF_EMO_OUT_DIM)) return CONF_ERR_CUDA;
    eng->emo_proj_ready = true;
    cudaStreamSynchronize(eng->stream);
    return CONF_OK;
}

CONF_API int conformer_engine_forward_spk_masked(
    ConformerEngine* eng,
    const float* emb_f32_host,
    int T,
    int cond_len,
    float* out_cond_latent_32x1280_host
) {
    if (!eng || !emb_f32_host || !out_cond_latent_32x1280_host || T < 3) {
        set_error(eng, "forward_spk: invalid argument (T=%d, requires T >= 3)", T);
        return CONF_ERR_INVALID_ARG;
    }
    if (!branch_is_ready(eng->spk)) {
        set_error(eng, "forward_spk: speaker branch weights not fully initialized");
        return CONF_ERR_NOT_INITIALIZED;
    }
    if (!ensure_capacity(eng, T)) return CONF_ERR_OOM;

    int T_sub     = subsampled_len(T);
    int eff_len   = (cond_len <= 0 || cond_len >= T) ? T : cond_len;
    int valid_sub = (eff_len >= 3) ? std::min(T_sub, (eff_len - 1) / 2) : 0;

    if (!run_conformer_encoder(eng, eng->spk, emb_f32_host, T, T_sub, valid_sub)) {
        return CONF_ERR_CUDA;
    }

    float* d_latents = nullptr;
    if (!run_perceiver(eng, eng->spk.perceiver, valid_sub, &d_latents)) {
        return CONF_ERR_CUDA;
    }

    size_t out_bytes = static_cast<size_t>(CONF_SPK_PERC_LATENTS) * CONF_SPK_PERC_DIM * sizeof(float);
    cudaError_t err = cudaMemcpyAsync(
        out_cond_latent_32x1280_host, d_latents, out_bytes, cudaMemcpyDeviceToHost, eng->stream
    );
    if (err != cudaSuccess) {
        set_error(eng, "forward_spk D2H copy failed: %s", cudaGetErrorString(err));
        return CONF_ERR_CUDA;
    }
    err = cudaStreamSynchronize(eng->stream);
    if (err != cudaSuccess) {
        set_error(eng, "forward_spk stream sync failed: %s", cudaGetErrorString(err));
        return CONF_ERR_CUDA;
    }
    return CONF_OK;
}

CONF_API int conformer_engine_forward_emo_masked(
    ConformerEngine* eng,
    const float* emb_f32_host,
    int T,
    int cond_len,
    float* out_emovec_1280_host
) {
    if (!eng || !emb_f32_host || !out_emovec_1280_host || T < 3) {
        set_error(eng, "forward_emo: invalid argument (T=%d, requires T >= 3)", T);
        return CONF_ERR_INVALID_ARG;
    }
    if (!branch_is_ready(eng->emo) || !eng->emo_proj_ready) {
        set_error(eng, "forward_emo: emotion branch weights not fully initialized");
        return CONF_ERR_NOT_INITIALIZED;
    }
    if (!ensure_capacity(eng, T)) return CONF_ERR_OOM;

    int T_sub     = subsampled_len(T);
    int eff_len   = (cond_len <= 0 || cond_len >= T) ? T : cond_len;
    int valid_sub = (eff_len >= 3) ? std::min(T_sub, (eff_len - 1) / 2) : 0;

    if (!run_conformer_encoder(eng, eng->emo, emb_f32_host, T, T_sub, valid_sub)) {
        return CONF_ERR_CUDA;
    }

    float* d_latents = nullptr;
    if (!run_perceiver(eng, eng->emo.perceiver, valid_sub, &d_latents)) {
        return CONF_ERR_CUDA;
    }

    /* Folded emovec_layer + emo_layer: [1280, 1024] @ [1024] + [1280] -> [1280] FP32 */
    /* Place output at end of arena (reserved in compute_arena_bytes Phase 4) */
    float* d_emo_out = reinterpret_cast<float*>(
        eng->d_arena + eng->arena_bytes - align256(CONF_EMO_OUT_DIM * sizeof(float))
    );
    emo_proj_gemv_f32_kernel<<<CONF_EMO_OUT_DIM / 4, 128, 0, eng->stream>>>(
        eng->emo_proj_w, eng->emo_proj_b, d_latents, d_emo_out
    );

    size_t out_bytes = static_cast<size_t>(CONF_EMO_OUT_DIM) * sizeof(float);
    cudaError_t err = cudaMemcpyAsync(
        out_emovec_1280_host, d_emo_out, out_bytes, cudaMemcpyDeviceToHost, eng->stream
    );
    if (err != cudaSuccess) {
        set_error(eng, "forward_emo D2H copy failed: %s", cudaGetErrorString(err));
        return CONF_ERR_CUDA;
    }
    err = cudaStreamSynchronize(eng->stream);
    if (err != cudaSuccess) {
        set_error(eng, "forward_emo stream sync failed: %s", cudaGetErrorString(err));
        return CONF_ERR_CUDA;
    }
    return CONF_OK;
}

CONF_API int conformer_engine_forward_spk(
    ConformerEngine* eng,
    const float* emb_f32_host,
    int T,
    float* out_cond_latent_32x1280_host
) {
    return conformer_engine_forward_spk_masked(eng, emb_f32_host, T, T, out_cond_latent_32x1280_host);
}

CONF_API int conformer_engine_forward_emo(
    ConformerEngine* eng,
    const float* emb_f32_host,
    int T,
    float* out_emovec_1280_host
) {
    return conformer_engine_forward_emo_masked(eng, emb_f32_host, T, T, out_emovec_1280_host);
}

} /* extern "C" */
