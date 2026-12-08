/* Pure C++/CUDA w2v-bert-2.0 17-Layer Engine (zero PyTorch CUDA dependency).
 *
 * Precision & VRAM Architecture:
 * - All large encoder linear weights stored in row-wise symmetric INT8 + FP32 scale (~391 MiB for 17L)
 * - Single reused 8 MiB FP16 weight dequant buffer -> cublasGemmEx (FP16 x FP16 -> FP32 Tensor Cores)
 * - Feature projection, LayerNorms, biases, depthwise conv1d (k=31 causal), distance_embedding [73, 64],
 *   residual stream, GLU, SiLU, and relative-key FlashAttention all run in FP32
 * - Total VRAM <= 460 MiB for max_frames=2048 (~41s audio), auto-grows cleanly for longer clips
 */

#include "w2v_engine.h"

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

#define W2V_API __attribute__((visibility("default")))

static constexpr int   FFN_TILE_T      = 1024;
static constexpr float LN_EPS          = 1e-5f;
static constexpr float INV_SQRT_HEAD   = 0.125f; /* 1.0 / sqrt(64) */
static constexpr size_t CUBLAS_WS_SIZE = 4ULL * 1024ULL * 1024ULL; /* 4 MiB */

static inline size_t align256(size_t n) {
    return (n + 255ULL) & ~255ULL;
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

struct LayerNormWeights {
    float* w = nullptr; /* [D] */
    float* b = nullptr; /* [D] */
};

struct W2vLayer {
    /* FFN1 */
    LayerNormWeights ffn1_ln;
    Int8Linear       ffn1_inter; /* [4096, 1024] */
    Int8Linear       ffn1_out;   /* [1024, 4096] */

    /* Self-Attention (relative_key) */
    LayerNormWeights attn_ln;
    Int8Linear       attn_q;     /* [1024, 1024] */
    Int8Linear       attn_k;     /* [1024, 1024] */
    Int8Linear       attn_v;     /* [1024, 1024] */
    Int8Linear       attn_out;   /* [1024, 1024] */
    float*           dist_emb = nullptr; /* [73, 64] FP32 */

    /* Conformer Convolution Module */
    LayerNormWeights conv_ln;
    Int8Linear       conv_pw1;   /* [2048, 1024], no bias */
    float*           conv_dw_w = nullptr; /* [31, 1024] FP32 (transposed k,c) */
    LayerNormWeights conv_dw_ln;
    Int8Linear       conv_pw2;   /* [1024, 1024], no bias */

    /* FFN2 */
    LayerNormWeights ffn2_ln;
    Int8Linear       ffn2_inter; /* [4096, 1024] */
    Int8Linear       ffn2_out;   /* [1024, 4096] */

    /* Final LayerNorm */
    LayerNormWeights final_ln;

    bool has_ffn1     = false;
    bool has_ffn2     = false;
    bool has_attn     = false;
    bool has_conv     = false;
    bool has_final_ln = false;
};

struct W2vEngine {
    int            max_frames      = 0;
    int            num_layers      = 0;
    cudaStream_t   stream          = nullptr;
    cublasHandle_t cublas          = nullptr;

    /* Feature projection (FP32) */
    LayerNormWeights fp_ln;
    float*           fp_proj_w     = nullptr; /* [1024, 160] */
    float*           fp_proj_b     = nullptr; /* [1024] */
    bool             has_fp        = false;

    /* Post-normalization stats (FP32) */
    float*           stat_mean     = nullptr; /* [1024] */
    float*           stat_std      = nullptr; /* [1024] */
    bool             has_stats     = false;

    /* Encoder layers */
    std::vector<W2vLayer> layers;

    /* Shared dequant buffer [4096, 1024] FP16 (8 MiB) */
    __half*          d_dequant_w   = nullptr;
    size_t           dequant_bytes = 0;

    /* Dynamic-capacity scratch buffers */
    float*           d_x           = nullptr; /* [max_frames, 1024] FP32 */
    __half*          d_h_fp16      = nullptr; /* [max_frames, 1024] FP16 */
    uint8_t*         d_arena       = nullptr; /* shared phase scratch arena */
    size_t           arena_bytes   = 0;

    /* Dedicated cuBLAS workspace */
    void*            d_cublas_ws     = nullptr;
    size_t           cublas_ws_bytes = 0;

    /* Accounting */
    size_t           weights_bytes = 0;
    size_t           scratch_bytes = 0;

    char             last_error[512] = {0};
};

static void set_error(W2vEngine* eng, const char* fmt, ...) {
    if (!eng) return;
    va_list args;
    va_start(args, fmt);
    vsnprintf(eng->last_error, sizeof(eng->last_error), fmt, args);
    va_end(args);
}

static bool gpu_alloc_tracked(W2vEngine* eng, void** ptr, size_t bytes, size_t* counter) {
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

static bool upload_f32(W2vEngine* eng, float** d_ptr, const float* h_src, size_t count) {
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

static bool upload_f16(W2vEngine* eng, __half** d_ptr, const uint16_t* h_src, size_t count) {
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
    W2vEngine* eng,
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
    size_t n_scales = static_cast<size_t>(N) * static_cast<size_t>(K / W2V_QUANT_GROUP);
    if (!upload_f16(eng, &lin->scale, h_scale_f16, n_scales)) return false;
    if (h_bias != nullptr) {
        if (!upload_f32(eng, &lin->bias, h_bias, static_cast<size_t>(N))) return false;
    }
    return true;
}

static bool upload_ln(
    W2vEngine* eng,
    LayerNormWeights* ln,
    int D,
    const float* h_w,
    const float* h_b
) {
    return upload_f32(eng, &ln->w, h_w, static_cast<size_t>(D)) &&
           upload_f32(eng, &ln->b, h_b, static_cast<size_t>(D));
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

/* Vectorized group-128 symmetric INT8 -> FP16 dequantization.
 * W_q: [N, K] int8 (K divisible by 128), scale: [N, K/128] fp16, out: [N, K] fp16. */
__global__ void dequant_int8_to_fp16_kernel(
    const int8_t* __restrict__ W_q,
    const __half* __restrict__ scale,
    __half*       __restrict__ out,
    int N,
    int K
) {
    int row  = blockIdx.y;
    int col8 = blockIdx.x * blockDim.x + threadIdx.x;
    int col  = col8 * 8;
    if (row >= N || col >= K) return;

    int n_groups = K >> 7;
    int grp      = col >> 7;
    float s = __half2float(scale[static_cast<size_t>(row) * n_groups + grp]);
    const char4* row_q4 = reinterpret_cast<const char4*>(W_q + static_cast<size_t>(row) * K);
    char4 a = row_q4[col8 * 2];
    char4 b = row_q4[col8 * 2 + 1];

    Half8 h;
    h.h0 = __floats2half2_rn(static_cast<float>(a.x) * s, static_cast<float>(a.y) * s);
    h.h1 = __floats2half2_rn(static_cast<float>(a.z) * s, static_cast<float>(a.w) * s);
    h.h2 = __floats2half2_rn(static_cast<float>(b.x) * s, static_cast<float>(b.y) * s);
    h.h3 = __floats2half2_rn(static_cast<float>(b.z) * s, static_cast<float>(b.w) * s);

    Half8* row_out = reinterpret_cast<Half8*>(out + static_cast<size_t>(row) * K);
    row_out[col8] = h;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    v += __shfl_xor_sync(0xffffffff, v, 16);
    v += __shfl_xor_sync(0xffffffff, v, 8);
    v += __shfl_xor_sync(0xffffffff, v, 4);
    v += __shfl_xor_sync(0xffffffff, v, 2);
    v += __shfl_xor_sync(0xffffffff, v, 1);
    return v;
}

/* Feature projection LayerNorm for D = 160 (5 warps, block = 160, grid = T). */
__global__ void layernorm_f32_d160_kernel(
    const float* __restrict__ in,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    float*       __restrict__ out,
    int T
) {
    int t   = blockIdx.x;
    int tid = threadIdx.x; /* 0..159 */
    if (t >= T) return;

    __shared__ float smem[8];
    int warp_id = tid >> 5;
    int lane    = tid & 31;

    float v = in[static_cast<size_t>(t) * 160 + tid];
    float ws = warp_reduce_sum(v);
    if (lane == 0) smem[warp_id] = ws;
    __syncthreads();

    float mean = 0.0f;
    if (warp_id == 0) {
        float x = (lane < 5) ? smem[lane] : 0.0f;
        x = warp_reduce_sum(x);
        if (lane == 0) smem[0] = x * (1.0f / 160.0f);
    }
    __syncthreads();
    mean = smem[0];

    float d = v - mean;
    float wv = warp_reduce_sum(d * d);
    if (lane == 0) smem[warp_id] = wv;
    __syncthreads();

    if (warp_id == 0) {
        float x = (lane < 5) ? smem[lane] : 0.0f;
        x = warp_reduce_sum(x);
        if (lane == 0) smem[0] = rsqrtf(x * (1.0f / 160.0f) + LN_EPS);
    }
    __syncthreads();
    float inv_std = smem[0];

    out[static_cast<size_t>(t) * 160 + tid] = d * inv_std * gamma[tid] + beta[tid];
}

/* Add bias to [T, 1024] FP32 in-place (for feature projection). */
__global__ void add_bias_1024_inplace_kernel(
    float*       __restrict__ x,
    const float* __restrict__ bias,
    int T
) {
    int t   = blockIdx.x;
    int tid = threadIdx.x; /* 0..255 -> 4 floats each */
    if (t >= T) return;
    float4* row_x = reinterpret_cast<float4*>(x + static_cast<size_t>(t) * 1024);
    const float4* b4 = reinterpret_cast<const float4*>(bias);
    float4 v = row_x[tid];
    float4 b = b4[tid];
    v.x += b.x;
    v.y += b.y;
    v.z += b.z;
    v.w += b.w;
    row_x[tid] = v;
}

/* Vectorized LayerNorm for D = 1024 (block = 256, grid = T, 4 floats/thread).
 * MODE:
 *   0 = FP32 -> FP16
 *   1 = FP32 -> SiLU -> FP16  (used for conv_module.depthwise_layer_norm + SiLU) */
template <int MODE>
__global__ void layernorm_1024_to_fp16_kernel(
    const float* __restrict__ in,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    __half*      __restrict__ out,
    int T
) {
    int t   = blockIdx.x;
    int tid = threadIdx.x; /* 0..255 */
    if (t >= T) return;

    __shared__ float smem[8];
    int warp_id = tid >> 5;
    int lane    = tid & 31;

    const float4* row_in = reinterpret_cast<const float4*>(in + static_cast<size_t>(t) * 1024);
    float4 v = row_in[tid];

    float ws = warp_reduce_sum(v.x + v.y + v.z + v.w);
    if (lane == 0) smem[warp_id] = ws;
    __syncthreads();

    if (warp_id == 0) {
        float x = (lane < 8) ? smem[lane] : 0.0f;
        x = warp_reduce_sum(x);
        if (lane == 0) smem[0] = x * (1.0f / 1024.0f);
    }
    __syncthreads();
    float mean = smem[0];

    float dx = v.x - mean;
    float dy = v.y - mean;
    float dz = v.z - mean;
    float dw = v.w - mean;

    float wv = warp_reduce_sum(dx * dx + dy * dy + dz * dz + dw * dw);
    if (lane == 0) smem[warp_id] = wv;
    __syncthreads();

    if (warp_id == 0) {
        float x = (lane < 8) ? smem[lane] : 0.0f;
        x = warp_reduce_sum(x);
        if (lane == 0) smem[0] = rsqrtf(x * (1.0f / 1024.0f) + LN_EPS);
    }
    __syncthreads();
    float inv_std = smem[0];

    float4 g = reinterpret_cast<const float4*>(gamma)[tid];
    float4 b = reinterpret_cast<const float4*>(beta)[tid];

    float ox = dx * inv_std * g.x + b.x;
    float oy = dy * inv_std * g.y + b.y;
    float oz = dz * inv_std * g.z + b.z;
    float ow = dw * inv_std * g.w + b.w;

    if constexpr (MODE == 1) {
        ox = ox / (1.0f + expf(-ox));
        oy = oy / (1.0f + expf(-oy));
        oz = oz / (1.0f + expf(-oz));
        ow = ow / (1.0f + expf(-ow));
    }

    Half4 h;
    h.h0 = __floats2half2_rn(ox, oy);
    h.h1 = __floats2half2_rn(oz, ow);
    Half4* row_out = reinterpret_cast<Half4*>(out + static_cast<size_t>(t) * 1024);
    row_out[tid] = h;
}

/* In-place FP32 LayerNorm for D = 1024 (used for final_layer_norm). */
__global__ void layernorm_1024_inplace_f32_kernel(
    float*       __restrict__ x_io,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    int T
) {
    int t   = blockIdx.x;
    int tid = threadIdx.x; /* 0..255 */
    if (t >= T) return;

    __shared__ float smem[8];
    int warp_id = tid >> 5;
    int lane    = tid & 31;

    float4* row_io = reinterpret_cast<float4*>(x_io + static_cast<size_t>(t) * 1024);
    float4 v = row_io[tid];

    float ws = warp_reduce_sum(v.x + v.y + v.z + v.w);
    if (lane == 0) smem[warp_id] = ws;
    __syncthreads();

    if (warp_id == 0) {
        float x = (lane < 8) ? smem[lane] : 0.0f;
        x = warp_reduce_sum(x);
        if (lane == 0) smem[0] = x * (1.0f / 1024.0f);
    }
    __syncthreads();
    float mean = smem[0];

    float dx = v.x - mean;
    float dy = v.y - mean;
    float dz = v.z - mean;
    float dw = v.w - mean;

    float wv = warp_reduce_sum(dx * dx + dy * dy + dz * dz + dw * dw);
    if (lane == 0) smem[warp_id] = wv;
    __syncthreads();

    if (warp_id == 0) {
        float x = (lane < 8) ? smem[lane] : 0.0f;
        x = warp_reduce_sum(x);
        if (lane == 0) smem[0] = rsqrtf(x * (1.0f / 1024.0f) + LN_EPS);
    }
    __syncthreads();
    float inv_std = smem[0];

    float4 g = reinterpret_cast<const float4*>(gamma)[tid];
    float4 b = reinterpret_cast<const float4*>(beta)[tid];

    row_io[tid] = make_float4(
        dx * inv_std * g.x + b.x,
        dy * inv_std * g.y + b.y,
        dz * inv_std * g.z + b.z,
        dw * inv_std * g.w + b.w
    );
}

/* Fused Bias + SiLU + FP32->FP16 for FFN intermediate [T_tile, 4096].
 * grid = (4, T_tile), block = 256 (each thread handles 4 floats = 1024/block * 4 = 4096). */
__global__ void bias_silu_f32_to_fp16_4096_kernel(
    const float* __restrict__ in,
    const float* __restrict__ bias,
    __half*      __restrict__ out,
    int T_tile
) {
    int c4 = blockIdx.x * blockDim.x + threadIdx.x; /* 0..1023 */
    int t  = blockIdx.y;
    if (t >= T_tile || c4 >= 1024) return;

    float4 v = reinterpret_cast<const float4*>(in + static_cast<size_t>(t) * 4096)[c4];
    float4 b = reinterpret_cast<const float4*>(bias)[c4];

    float x0 = v.x + b.x; x0 = x0 / (1.0f + expf(-x0));
    float x1 = v.y + b.y; x1 = x1 / (1.0f + expf(-x1));
    float x2 = v.z + b.z; x2 = x2 / (1.0f + expf(-x2));
    float x3 = v.w + b.w; x3 = x3 / (1.0f + expf(-x3));

    Half4 h;
    h.h0 = __floats2half2_rn(x0, x1);
    h.h1 = __floats2half2_rn(x2, x3);
    reinterpret_cast<Half4*>(out + static_cast<size_t>(t) * 4096)[c4] = h;
}

/* Residual update: x[t, c] += scale * (out[t, c] + bias[c]) for D = 1024.
 * grid = T_tile, block = 256. */
__global__ void add_bias_residual_scale_1024_kernel(
    float*       __restrict__ x,
    const float* __restrict__ out,
    const float* __restrict__ bias,
    float scale,
    int T_tile
) {
    int t   = blockIdx.x;
    int tid = threadIdx.x; /* 0..255 */
    if (t >= T_tile) return;

    float4* row_x = reinterpret_cast<float4*>(x + static_cast<size_t>(t) * 1024);
    const float4* row_o = reinterpret_cast<const float4*>(out + static_cast<size_t>(t) * 1024);
    const float4* b4 = reinterpret_cast<const float4*>(bias);

    float4 vx = row_x[tid];
    float4 vo = row_o[tid];
    float4 vb = b4[tid];

    vx.x = fmaf(scale, vo.x + vb.x, vx.x);
    vx.y = fmaf(scale, vo.y + vb.y, vx.y);
    vx.z = fmaf(scale, vo.z + vb.z, vx.z);
    vx.w = fmaf(scale, vo.w + vb.w, vx.w);
    row_x[tid] = vx;
}

/* Add bias and transpose slice [T_cur, 1024] -> [16, T_total, 64] at time offset t0.
 * block = (64, 4), grid = (16, (T_cur + 3) / 4). */
__global__ void bias_transpose_to_htd_slice_kernel(
    const float* __restrict__ in,
    const float* __restrict__ bias,
    float*       __restrict__ out,
    int t0,
    int T_cur,
    int T_total
) {
    int h  = blockIdx.x;  /* 0..15 */
    int d  = threadIdx.x; /* 0..63 */
    int lt = blockIdx.y * blockDim.y + threadIdx.y;
    if (lt >= T_cur) return;

    int c = h * 64 + d;
    float v = in[static_cast<size_t>(lt) * 1024 + c] + bias[c];
    out[(static_cast<size_t>(h) * T_total + (t0 + lt)) * 64 + d] = v;
}

/* Tiled Online-Softmax FlashAttention with Relative-Key Position Bias (FP32 exact).
 * Processes `gridDim.y` heads starting at `h_offset` so Q_rel can use half the arena (8 heads).
 *
 * Q, K, V:  [16, T, 64] FP32
 * Q_rel:    [num_chunk_heads, T, 73] FP32 = (Q[h_offset..] @ distance_embedding^T) * (1 / sqrt(64))
 * out_fp16: [T, 1024] FP16 (transposed back to [T, 16, 64] for linear_out GEMM) */
__global__ void flash_attn_relkey_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    const float* __restrict__ Q_rel,
    __half*      __restrict__ out_fp16,
    int T,
    int h_offset
) {
    constexpr int BLOCK_M = 32;
    constexpr int BLOCK_N = 32;
    constexpr int STRIDE  = 68; /* +4 padding avoids shared-memory bank conflicts */

    __shared__ float sK[BLOCK_N][STRIDE];
    __shared__ float sV[BLOCK_N][STRIDE];

    int tid     = threadIdx.x; /* 0..255 */
    int q_local = tid >> 3;    /* 0..31 */
    int lane8   = tid & 7;     /* 0..7 */
    int h_local = blockIdx.y;  /* 0..7 */
    int h       = h_offset + h_local;
    int i       = blockIdx.x * BLOCK_M + q_local;
    bool active_q = (i < T);

    const float* Q_head = Q + static_cast<size_t>(h) * T * 64;
    const float* K_head = K + static_cast<size_t>(h) * T * 64;
    const float* V_head = V + static_cast<size_t>(h) * T * 64;
    const float* Qrel_row = active_q
        ? (Q_rel + (static_cast<size_t>(h_local) * T + i) * W2V_NUM_DIST)
        : nullptr;

    float q_reg[8];
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if (active_q) {
        const float* q_ptr = Q_head + static_cast<size_t>(i) * 64;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            q_reg[k] = q_ptr[lane8 + k * 8];
        }
    }

    float m_i = -FLT_MAX;
    float l_i = 0.0f;

    for (int j0 = 0; j0 < T; j0 += BLOCK_N) {
        /* Cooperative vectorized load of K and V tiles: 32 x 64 = 512 float4s */
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            int vec_idx = tid + pass * 256;
            int jn      = vec_idx >> 4;       /* 0..31 */
            int d4      = (vec_idx & 15) * 4; /* 0, 4, ..., 60 */
            int j_glob  = j0 + jn;
            if (j_glob < T) {
                float4 kv = *reinterpret_cast<const float4*>(K_head + static_cast<size_t>(j_glob) * 64 + d4);
                float4 vv = *reinterpret_cast<const float4*>(V_head + static_cast<size_t>(j_glob) * 64 + d4);
                sK[jn][d4 + 0] = kv.x;
                sK[jn][d4 + 1] = kv.y;
                sK[jn][d4 + 2] = kv.z;
                sK[jn][d4 + 3] = kv.w;
                sV[jn][d4 + 0] = vv.x;
                sV[jn][d4 + 1] = vv.y;
                sV[jn][d4 + 2] = vv.z;
                sV[jn][d4 + 3] = vv.w;
            }
        }
        __syncthreads();

        if (active_q) {
            /* All 8 lanes of each sub-warp share the same active_q predicate */
            unsigned mask = __activemask();
            int tile_len = T - j0;
            if (tile_len > BLOCK_N) tile_len = BLOCK_N;

            float s_tile[BLOCK_N];
            float tile_max = -FLT_MAX;

            for (int jl = 0; jl < tile_len; ++jl) {
                float dot = 0.0f;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    dot = fmaf(q_reg[k], sK[jl][lane8 + k * 8], dot);
                }
                dot += __shfl_xor_sync(mask, dot, 4);
                dot += __shfl_xor_sync(mask, dot, 2);
                dot += __shfl_xor_sync(mask, dot, 1);

                int dist = (j0 + jl) - i;
                if (dist < -W2V_LEFT_MAX)  dist = -W2V_LEFT_MAX;
                if (dist >  W2V_RIGHT_MAX) dist =  W2V_RIGHT_MAX;
                float sc = fmaf(dot, INV_SQRT_HEAD, Qrel_row[dist + W2V_LEFT_MAX]);
                s_tile[jl] = sc;
                tile_max = fmaxf(tile_max, sc);
            }

            float m_new = fmaxf(m_i, tile_max);
            float alpha = (m_i == -FLT_MAX) ? 0.0f : expf(m_i - m_new);
            l_i *= alpha;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                acc[k] *= alpha;
            }

            for (int jl = 0; jl < tile_len; ++jl) {
                float w = expf(s_tile[jl] - m_new);
                l_i += w;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    acc[k] = fmaf(w, sV[jl][lane8 + k * 8], acc[k]);
                }
            }
            m_i = m_new;
        }
        __syncthreads();
    }

    if (active_q) {
        float inv_l = 1.0f / l_i;
        __half* out_row = out_fp16 + static_cast<size_t>(i) * 1024 + h * 64;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            out_row[lane8 + k * 8] = __float2half(acc[k] * inv_l);
        }
    }
}

/* GLU on [T, 2048] -> [T, 1024] FP32: a * sigmoid(b), where a = [0..1023], b = [1024..2047].
 * grid = T, block = 256 (4 floats/thread). */
__global__ void glu_1024_kernel(
    const float* __restrict__ in_2048,
    float*       __restrict__ out_1024,
    int T
) {
    int t   = blockIdx.x;
    int tid = threadIdx.x; /* 0..255 */
    if (t >= T) return;

    const float4* row_a = reinterpret_cast<const float4*>(in_2048 + static_cast<size_t>(t) * 2048);
    const float4* row_b = reinterpret_cast<const float4*>(in_2048 + static_cast<size_t>(t) * 2048 + 1024);
    float4* row_o = reinterpret_cast<float4*>(out_1024 + static_cast<size_t>(t) * 1024);

    float4 a = row_a[tid];
    float4 b = row_b[tid];
    float4 o;
    o.x = a.x / (1.0f + expf(-b.x));
    o.y = a.y / (1.0f + expf(-b.y));
    o.z = a.z / (1.0f + expf(-b.z));
    o.w = a.w / (1.0f + expf(-b.w));
    row_o[tid] = o;
}

/* Causal Left-Padded Depthwise Conv1d (kernel_size = 31, pad_left = 30, pad_right = 0).
 * Input:  glu [T, 1024] FP32
 * Weight: dw_w [31, 1024] FP32 (coalesced along c)
 * Output: out [T, 1024] FP32
 * grid = (4, (T + 7) / 8), block = 256 (each thread handles 1 channel x 8 frames). */
__global__ void causal_dwconv_k31_kernel(
    const float* __restrict__ glu,
    const float* __restrict__ dw_w,
    float*       __restrict__ out,
    int T
) {
    constexpr int TILE_T = 8;
    int c  = blockIdx.x * blockDim.x + threadIdx.x; /* 0..1023 */
    int t0 = blockIdx.y * TILE_T;
    if (c >= 1024 || t0 >= T) return;

    float w[W2V_CONV_KERNEL];
    #pragma unroll
    for (int k = 0; k < W2V_CONV_KERNEL; ++k) {
        w[k] = dw_w[k * 1024 + c];
    }

    float xbuf[W2V_CONV_KERNEL + TILE_T - 1]; /* 38 values: t0-30 .. t0+7 */
    #pragma unroll
    for (int i = 0; i < W2V_CONV_KERNEL + TILE_T - 1; ++i) {
        int s = t0 - (W2V_CONV_KERNEL - 1) + i;
        xbuf[i] = (s >= 0 && s < T) ? glu[static_cast<size_t>(s) * 1024 + c] : 0.0f;
    }

    for (int dt = 0; dt < TILE_T; ++dt) {
        int t = t0 + dt;
        if (t >= T) break;
        float acc = 0.0f;
        #pragma unroll
        for (int k = 0; k < W2V_CONV_KERNEL; ++k) {
            acc = fmaf(w[k], xbuf[dt + k], acc);
        }
        out[static_cast<size_t>(t) * 1024 + c] = acc;
    }
}

/* Post-normalization: x[t, c] = (x[t, c] - mean[c]) / std[c].
 * grid = T, block = 256 (4 floats/thread). */
__global__ void post_norm_stats_1024_kernel(
    float*       __restrict__ x,
    const float* __restrict__ mean,
    const float* __restrict__ std_v,
    int T
) {
    int t   = blockIdx.x;
    int tid = threadIdx.x;
    if (t >= T) return;

    float4* row_x = reinterpret_cast<float4*>(x + static_cast<size_t>(t) * 1024);
    float4 v = row_x[tid];
    float4 m = reinterpret_cast<const float4*>(mean)[tid];
    float4 s = reinterpret_cast<const float4*>(std_v)[tid];

    v.x = (v.x - m.x) / s.x;
    v.y = (v.y - m.y) / s.y;
    v.z = (v.z - m.z) / s.z;
    v.w = (v.w - m.w) / s.w;
    row_x[tid] = v;
}

/* =========================================================================
 * Scratch Arena Management
 * ========================================================================= */

static size_t compute_arena_bytes(int max_frames) {
    size_t T = static_cast<size_t>(max_frames);

    /* Phase 0: feature projection: input[T,160] + norm[T,160] */
    size_t p0 = align256(T * 160 * sizeof(float)) * 2;

    /* Phase 1 & 4: FFN (tiled in chunks of FFN_TILE_T):
     * mid_f32 [tile, 4096] + mid_fp16 [tile, 4096] + out_f32 [tile, 1024] */
    size_t tile = static_cast<size_t>(std::min(max_frames, FFN_TILE_T));
    size_t p1 = align256(tile * 4096 * sizeof(float))
              + align256(tile * 4096 * sizeof(__half))
              + align256(tile * 1024 * sizeof(float));

    /* Phase 2: Self-Attention:
     * Q_t [16,T,64] + K_t [16,T,64] + V_t [16,T,64]
     * + max(tmp[min(T, FFN_TILE_T), 1024], Q_rel_8h[8, T, 73]) */
    size_t qkv_one = align256(T * 1024 * sizeof(float));
    size_t tmp_sz  = align256(tile * 1024 * sizeof(float));
    size_t qrel_sz = align256(T * 8 * W2V_NUM_DIST * sizeof(float));
    size_t p2 = 3 * qkv_one + std::max(tmp_sz, qrel_sz);

    /* Phase 3: Conv module:
     * pw1 [T, 2048] (aliases dw_out [T, 1024]) + glu [T, 1024] */
    size_t p3 = align256(T * 2048 * sizeof(float))
              + align256(T * 1024 * sizeof(float));

    return std::max(std::max(p0, p1), std::max(p2, p3));
}

static bool allocate_scratch(W2vEngine* eng, int max_frames) {
    if (eng->d_x)      { cudaFree(eng->d_x);      eng->d_x = nullptr; }
    if (eng->d_h_fp16) { cudaFree(eng->d_h_fp16); eng->d_h_fp16 = nullptr; }
    if (eng->d_arena)  { cudaFree(eng->d_arena);  eng->d_arena = nullptr; }

    size_t x_bytes     = static_cast<size_t>(max_frames) * 1024 * sizeof(float);
    size_t h_bytes     = static_cast<size_t>(max_frames) * 1024 * sizeof(__half);
    size_t arena_bytes = compute_arena_bytes(max_frames);

    size_t new_scratch = eng->dequant_bytes;
    if (!gpu_alloc_tracked(eng, reinterpret_cast<void**>(&eng->d_x), x_bytes, &new_scratch)) {
        return false;
    }
    if (!gpu_alloc_tracked(eng, reinterpret_cast<void**>(&eng->d_h_fp16), h_bytes, &new_scratch)) {
        gpu_free_null(reinterpret_cast<void**>(&eng->d_x));
        return false;
    }
    if (!gpu_alloc_tracked(eng, reinterpret_cast<void**>(&eng->d_arena), arena_bytes, &new_scratch)) {
        gpu_free_null(reinterpret_cast<void**>(&eng->d_x));
        gpu_free_null(reinterpret_cast<void**>(&eng->d_h_fp16));
        return false;
    }

    eng->max_frames    = max_frames;
    eng->arena_bytes   = arena_bytes;
    eng->scratch_bytes = new_scratch;
    return true;
}

/* =========================================================================
 * Helper: Dequant INT8 weight -> d_dequant_w + FP16->FP32 Tensor Core GEMM
 * Computes Y[M_rows, N] = alpha * (X_fp16[M_rows, K] @ W[N, K]^T) + beta * Y
 * ========================================================================= */

static int run_int8_gemm_f32(
    W2vEngine* eng,
    const __half* X_fp16,
    int M_rows,
    const Int8Linear& W,
    float* Y_f32,
    float beta
) {
    /* 1. Dequantize W.q [N, K] int8 -> d_dequant_w [N, K] fp16 */
    dim3 block(256);
    dim3 grid(((W.K / 8) + 255) / 256, W.N);
    dequant_int8_to_fp16_kernel<<<grid, block, 0, eng->stream>>>(
        W.q, W.scale, eng->d_dequant_w, W.N, W.K
    );

    /* 2. cuBLAS column-major GEMM:
     *    Y_cm[N, M_rows] = W_cm[K, N]^T * X_cm[K, M_rows] */
    float alpha = 1.0f;
    cublasStatus_t st = cublasGemmEx(
        eng->cublas,
        CUBLAS_OP_T,
        CUBLAS_OP_N,
        W.N,
        M_rows,
        W.K,
        &alpha,
        eng->d_dequant_w, CUDA_R_16F, W.K,
        X_fp16,           CUDA_R_16F, W.K,
        &beta,
        Y_f32,            CUDA_R_32F, W.N,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP
    );
    if (st != CUBLAS_STATUS_SUCCESS) {
        set_error(eng, "cublasGemmEx(N=%d, M=%d, K=%d) failed: %d", W.N, M_rows, W.K, (int)st);
        return W2V_ERR_CUBLAS;
    }
    return W2V_OK;
}

/* =========================================================================
 * Public C API
 * ========================================================================= */

extern "C" {

W2V_API W2vEngine* w2v_engine_create(int max_frames, int num_layers) {
    if (max_frames <= 0) max_frames = 2048;
    if (num_layers <= 0 || num_layers > 24) num_layers = 17;

    W2vEngine* eng = new W2vEngine();
    eng->num_layers = num_layers;
    eng->layers.resize(static_cast<size_t>(num_layers));

    cudaError_t err = cudaStreamCreateWithFlags(&eng->stream, cudaStreamNonBlocking);
    if (err != cudaSuccess) {
        set_error(eng, "cudaStreamCreateWithFlags failed: %s", cudaGetErrorString(err));
        delete eng;
        return nullptr;
    }

    cublasStatus_t cst = cublasCreate(&eng->cublas);
    if (cst != CUBLAS_STATUS_SUCCESS) {
        set_error(eng, "cublasCreate failed: %d", (int)cst);
        cudaStreamDestroy(eng->stream);
        delete eng;
        return nullptr;
    }
    cublasSetStream(eng->cublas, eng->stream);
    cublasSetMathMode(eng->cublas, CUBLAS_DEFAULT_MATH);

    /* Dedicated 4 MiB cuBLAS workspace */
    if (!gpu_alloc_tracked(eng, &eng->d_cublas_ws, CUBLAS_WS_SIZE, &eng->cublas_ws_bytes)) {
        w2v_engine_destroy(eng);
        return nullptr;
    }
    cublasSetWorkspace(eng->cublas, eng->d_cublas_ws, eng->cublas_ws_bytes);

    /* Single reused 8 MiB FP16 weight dequant buffer (4096 x 1024 x 2) */
    size_t dq_bytes = static_cast<size_t>(W2V_INTER_DIM) * W2V_HIDDEN_DIM * sizeof(__half);
    if (!gpu_alloc_tracked(eng, reinterpret_cast<void**>(&eng->d_dequant_w), dq_bytes, &eng->dequant_bytes)) {
        w2v_engine_destroy(eng);
        return nullptr;
    }

    /* Static reusable scratch arena */
    if (!allocate_scratch(eng, max_frames)) {
        w2v_engine_destroy(eng);
        return nullptr;
    }

    return eng;
}

W2V_API void w2v_engine_destroy(W2vEngine* eng) {
    if (!eng) return;

    if (eng->stream) {
        cudaStreamSynchronize(eng->stream);
    }

    auto free_ln = [](LayerNormWeights& ln) {
        gpu_free_null(reinterpret_cast<void**>(&ln.w));
        gpu_free_null(reinterpret_cast<void**>(&ln.b));
    };
    auto free_lin = [](Int8Linear& l) {
        gpu_free_null(reinterpret_cast<void**>(&l.q));
        gpu_free_null(reinterpret_cast<void**>(&l.scale));
        gpu_free_null(reinterpret_cast<void**>(&l.bias));
    };

    free_ln(eng->fp_ln);
    gpu_free_null(reinterpret_cast<void**>(&eng->fp_proj_w));
    gpu_free_null(reinterpret_cast<void**>(&eng->fp_proj_b));
    gpu_free_null(reinterpret_cast<void**>(&eng->stat_mean));
    gpu_free_null(reinterpret_cast<void**>(&eng->stat_std));

    for (auto& L : eng->layers) {
        free_ln(L.ffn1_ln);
        free_lin(L.ffn1_inter);
        free_lin(L.ffn1_out);

        free_ln(L.attn_ln);
        free_lin(L.attn_q);
        free_lin(L.attn_k);
        free_lin(L.attn_v);
        free_lin(L.attn_out);
        gpu_free_null(reinterpret_cast<void**>(&L.dist_emb));

        free_ln(L.conv_ln);
        free_lin(L.conv_pw1);
        gpu_free_null(reinterpret_cast<void**>(&L.conv_dw_w));
        free_ln(L.conv_dw_ln);
        free_lin(L.conv_pw2);

        free_ln(L.ffn2_ln);
        free_lin(L.ffn2_inter);
        free_lin(L.ffn2_out);

        free_ln(L.final_ln);
    }

    gpu_free_null(reinterpret_cast<void**>(&eng->d_dequant_w));
    gpu_free_null(reinterpret_cast<void**>(&eng->d_x));
    gpu_free_null(reinterpret_cast<void**>(&eng->d_h_fp16));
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

W2V_API size_t w2v_engine_vram_bytes(const W2vEngine* eng) {
    if (!eng) return 0;
    return eng->weights_bytes + eng->scratch_bytes + eng->cublas_ws_bytes;
}

W2V_API int w2v_engine_vram_breakdown(
    const W2vEngine* eng,
    size_t* weights_bytes,
    size_t* scratch_bytes,
    size_t* cublas_ws_bytes
) {
    if (!eng) return W2V_ERR_INVALID_ARG;
    if (weights_bytes)   *weights_bytes   = eng->weights_bytes;
    if (scratch_bytes)   *scratch_bytes   = eng->scratch_bytes;
    if (cublas_ws_bytes) *cublas_ws_bytes = eng->cublas_ws_bytes;
    return W2V_OK;
}

W2V_API const char* w2v_engine_last_error(const W2vEngine* eng) {
    if (!eng) return "null engine";
    return eng->last_error;
}

W2V_API int w2v_engine_set_feature_projection(
    W2vEngine* eng,
    const float* ln_w,
    const float* ln_b,
    const float* proj_w,
    const float* proj_b
) {
    if (!eng || !ln_w || !ln_b || !proj_w || !proj_b) return W2V_ERR_INVALID_ARG;
    if (!upload_ln(eng, &eng->fp_ln, W2V_FEAT_DIM, ln_w, ln_b)) return W2V_ERR_CUDA;
    if (!upload_f32(eng, &eng->fp_proj_w, proj_w, static_cast<size_t>(W2V_HIDDEN_DIM) * W2V_FEAT_DIM)) return W2V_ERR_CUDA;
    if (!upload_f32(eng, &eng->fp_proj_b, proj_b, W2V_HIDDEN_DIM)) return W2V_ERR_CUDA;
    cudaStreamSynchronize(eng->stream);
    eng->has_fp = true;
    return W2V_OK;
}

W2V_API int w2v_engine_set_layer_ffn(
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
    const float* out_b
) {
    if (!eng || layer_idx < 0 || layer_idx >= eng->num_layers || (ffn_idx != 0 && ffn_idx != 1)) {
        return W2V_ERR_INVALID_ARG;
    }
    if (!ln_w || !ln_b || !inter_q || !inter_scale_f16 || !inter_b || !out_q || !out_scale_f16 || !out_b) {
        return W2V_ERR_INVALID_ARG;
    }
    W2vLayer& L = eng->layers[static_cast<size_t>(layer_idx)];
    LayerNormWeights& ln = (ffn_idx == 0) ? L.ffn1_ln : L.ffn2_ln;
    Int8Linear& inter    = (ffn_idx == 0) ? L.ffn1_inter : L.ffn2_inter;
    Int8Linear& out      = (ffn_idx == 0) ? L.ffn1_out : L.ffn2_out;

    if (!upload_ln(eng, &ln, W2V_HIDDEN_DIM, ln_w, ln_b)) return W2V_ERR_CUDA;
    if (!upload_int8_linear(eng, &inter, W2V_INTER_DIM, W2V_HIDDEN_DIM, inter_q, inter_scale_f16, inter_b)) return W2V_ERR_CUDA;
    if (!upload_int8_linear(eng, &out,   W2V_HIDDEN_DIM, W2V_INTER_DIM, out_q,   out_scale_f16,   out_b))   return W2V_ERR_CUDA;
    cudaStreamSynchronize(eng->stream);
    if (ffn_idx == 0) L.has_ffn1 = true; else L.has_ffn2 = true;
    return W2V_OK;
}

W2V_API int w2v_engine_set_layer_attn(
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
    const float* dist_emb
) {
    if (!eng || layer_idx < 0 || layer_idx >= eng->num_layers) return W2V_ERR_INVALID_ARG;
    if (!ln_w || !ln_b || !q_q || !q_scale_f16 || !q_b || !k_q || !k_scale_f16 || !k_b ||
        !v_q || !v_scale_f16 || !v_b || !out_q || !out_scale_f16 || !out_b || !dist_emb) {
        return W2V_ERR_INVALID_ARG;
    }
    W2vLayer& L = eng->layers[static_cast<size_t>(layer_idx)];
    if (!upload_ln(eng, &L.attn_ln, W2V_HIDDEN_DIM, ln_w, ln_b)) return W2V_ERR_CUDA;
    if (!upload_int8_linear(eng, &L.attn_q,   W2V_HIDDEN_DIM, W2V_HIDDEN_DIM, q_q,   q_scale_f16,   q_b))   return W2V_ERR_CUDA;
    if (!upload_int8_linear(eng, &L.attn_k,   W2V_HIDDEN_DIM, W2V_HIDDEN_DIM, k_q,   k_scale_f16,   k_b))   return W2V_ERR_CUDA;
    if (!upload_int8_linear(eng, &L.attn_v,   W2V_HIDDEN_DIM, W2V_HIDDEN_DIM, v_q,   v_scale_f16,   v_b))   return W2V_ERR_CUDA;
    if (!upload_int8_linear(eng, &L.attn_out, W2V_HIDDEN_DIM, W2V_HIDDEN_DIM, out_q, out_scale_f16, out_b)) return W2V_ERR_CUDA;
    if (!upload_f32(eng, &L.dist_emb, dist_emb, static_cast<size_t>(W2V_NUM_DIST) * W2V_HEAD_DIM)) return W2V_ERR_CUDA;
    cudaStreamSynchronize(eng->stream);
    L.has_attn = true;
    return W2V_OK;
}

W2V_API int w2v_engine_set_layer_conv(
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
    const uint16_t* pw2_scale_f16
) {
    if (!eng || layer_idx < 0 || layer_idx >= eng->num_layers) return W2V_ERR_INVALID_ARG;
    if (!ln_w || !ln_b || !pw1_q || !pw1_scale_f16 || !dw_w_ktc || !dw_ln_w || !dw_ln_b || !pw2_q || !pw2_scale_f16) {
        return W2V_ERR_INVALID_ARG;
    }
    W2vLayer& L = eng->layers[static_cast<size_t>(layer_idx)];
    if (!upload_ln(eng, &L.conv_ln, W2V_HIDDEN_DIM, ln_w, ln_b)) return W2V_ERR_CUDA;
    if (!upload_int8_linear(eng, &L.conv_pw1, 2 * W2V_HIDDEN_DIM, W2V_HIDDEN_DIM, pw1_q, pw1_scale_f16, nullptr)) return W2V_ERR_CUDA;
    if (!upload_f32(eng, &L.conv_dw_w, dw_w_ktc, static_cast<size_t>(W2V_CONV_KERNEL) * W2V_HIDDEN_DIM)) return W2V_ERR_CUDA;
    if (!upload_ln(eng, &L.conv_dw_ln, W2V_HIDDEN_DIM, dw_ln_w, dw_ln_b)) return W2V_ERR_CUDA;
    if (!upload_int8_linear(eng, &L.conv_pw2, W2V_HIDDEN_DIM, W2V_HIDDEN_DIM, pw2_q, pw2_scale_f16, nullptr)) return W2V_ERR_CUDA;
    cudaStreamSynchronize(eng->stream);
    L.has_conv = true;
    return W2V_OK;
}

W2V_API int w2v_engine_set_layer_final_ln(
    W2vEngine* eng,
    int layer_idx,
    const float* final_ln_w,
    const float* final_ln_b
) {
    if (!eng || layer_idx < 0 || layer_idx >= eng->num_layers || !final_ln_w || !final_ln_b) {
        return W2V_ERR_INVALID_ARG;
    }
    W2vLayer& L = eng->layers[static_cast<size_t>(layer_idx)];
    if (!upload_ln(eng, &L.final_ln, W2V_HIDDEN_DIM, final_ln_w, final_ln_b)) return W2V_ERR_CUDA;
    cudaStreamSynchronize(eng->stream);
    L.has_final_ln = true;
    return W2V_OK;
}

W2V_API int w2v_engine_set_norm_stats(
    W2vEngine* eng,
    const float* mean_f32,
    const float* std_f32
) {
    if (!eng || !mean_f32 || !std_f32) return W2V_ERR_INVALID_ARG;
    if (!upload_f32(eng, &eng->stat_mean, mean_f32, W2V_HIDDEN_DIM)) return W2V_ERR_CUDA;
    if (!upload_f32(eng, &eng->stat_std,  std_f32,  W2V_HIDDEN_DIM)) return W2V_ERR_CUDA;
    cudaStreamSynchronize(eng->stream);
    eng->has_stats = true;
    return W2V_OK;
}

static int run_ffn_block(
    W2vEngine* eng,
    const LayerNormWeights& ln,
    const Int8Linear& inter,
    const Int8Linear& out_lin,
    int T
) {
    /* 1. LayerNorm(x) -> d_h_fp16 [T, 1024] */
    layernorm_1024_to_fp16_kernel<0><<<T, 256, 0, eng->stream>>>(
        eng->d_x, ln.w, ln.b, eng->d_h_fp16, T
    );

    /* Arena layout for FFN (tiled in chunks of FFN_TILE_T frames):
     *   mid_f32  [tile, 4096] FP32
     *   mid_fp16 [tile, 4096] FP16
     *   out_f32  [tile, 1024] FP32 */
    int tile_cap = std::min(eng->max_frames, FFN_TILE_T);
    size_t off0 = 0;
    size_t off1 = off0 + align256(static_cast<size_t>(tile_cap) * 4096 * sizeof(float));
    size_t off2 = off1 + align256(static_cast<size_t>(tile_cap) * 4096 * sizeof(__half));

    float*  d_mid_f32  = reinterpret_cast<float*>(eng->d_arena + off0);
    __half* d_mid_fp16 = reinterpret_cast<__half*>(eng->d_arena + off1);
    float*  d_out_f32  = reinterpret_cast<float*>(eng->d_arena + off2);

    /* Dequantize inter once if T > tile_cap? For T <= 1024 it's 1 iteration anyway,
     * and for T = 1250 (2 iterations) dequant is ~6 us. Keep helper clean & uniform! */
    for (int t0 = 0; t0 < T; t0 += tile_cap) {
        int t_cur = std::min(tile_cap, T - t0);
        const __half* h_slice = eng->d_h_fp16 + static_cast<size_t>(t0) * 1024;
        float*        x_slice = eng->d_x      + static_cast<size_t>(t0) * 1024;

        /* 2. mid_f32 = h_fp16 @ W_inter^T */
        int rc = run_int8_gemm_f32(eng, h_slice, t_cur, inter, d_mid_f32, 0.0f);
        if (rc != W2V_OK) return rc;

        /* 3. mid_fp16 = SiLU(mid_f32 + b_inter) */
        bias_silu_f32_to_fp16_4096_kernel<<<dim3(4, t_cur), 256, 0, eng->stream>>>(
            d_mid_f32, inter.bias, d_mid_fp16, t_cur
        );

        /* 4. out_f32 = mid_fp16 @ W_out^T */
        rc = run_int8_gemm_f32(eng, d_mid_fp16, t_cur, out_lin, d_out_f32, 0.0f);
        if (rc != W2V_OK) return rc;

        /* 5. x += 0.5 * (out_f32 + b_out) */
        add_bias_residual_scale_1024_kernel<<<t_cur, 256, 0, eng->stream>>>(
            x_slice, d_out_f32, out_lin.bias, 0.5f, t_cur
        );
    }
    return W2V_OK;
}

W2V_API int w2v_engine_forward(
    W2vEngine* eng,
    const float* input_features_f32,
    int T,
    float* out_emb_f32,
    int apply_norm_stats
) {
    if (!eng || !input_features_f32 || !out_emb_f32 || T <= 0) {
        return W2V_ERR_INVALID_ARG;
    }
    if (!eng->has_fp) {
        set_error(eng, "feature_projection weights not loaded");
        return W2V_ERR_NOT_INITIALIZED;
    }
    if (apply_norm_stats && !eng->has_stats) {
        set_error(eng, "norm stats not loaded");
        return W2V_ERR_NOT_INITIALIZED;
    }
    for (int l = 0; l < eng->num_layers; ++l) {
        const W2vLayer& L = eng->layers[static_cast<size_t>(l)];
        if (!L.has_ffn1 || !L.has_attn || !L.has_conv || !L.has_ffn2 || !L.has_final_ln) {
            set_error(eng, "layer %d weights incomplete", l);
            return W2V_ERR_NOT_INITIALIZED;
        }
    }

    /* Auto-grow scratch if T exceeds current capacity */
    if (T > eng->max_frames) {
        int new_cap = ((T + 255) / 256) * 256;
        if (!allocate_scratch(eng, new_cap)) {
            return W2V_ERR_OOM;
        }
    }

    /* =====================================================================
     * Stage 0: Feature Projection (FP32)
     *   norm = LayerNorm_160(input_features)
     *   x    = norm @ fp_proj_w^T + fp_proj_b
     * ===================================================================== */
    size_t in_bytes = static_cast<size_t>(T) * W2V_FEAT_DIM * sizeof(float);
    float* d_in_feat   = reinterpret_cast<float*>(eng->d_arena);
    float* d_norm_feat = reinterpret_cast<float*>(eng->d_arena + align256(in_bytes));

    cudaError_t err = cudaMemcpyAsync(
        d_in_feat, input_features_f32, in_bytes, cudaMemcpyHostToDevice, eng->stream
    );
    if (err != cudaSuccess) {
        set_error(eng, "H2D input_features failed: %s", cudaGetErrorString(err));
        return W2V_ERR_CUDA;
    }

    layernorm_f32_d160_kernel<<<T, 160, 0, eng->stream>>>(
        d_in_feat, eng->fp_ln.w, eng->fp_ln.b, d_norm_feat, T
    );

    {
        float alpha = 1.0f, beta = 0.0f;
        cublasStatus_t st = cublasSgemm(
            eng->cublas,
            CUBLAS_OP_T,
            CUBLAS_OP_N,
            W2V_HIDDEN_DIM,
            T,
            W2V_FEAT_DIM,
            &alpha,
            eng->fp_proj_w, W2V_FEAT_DIM,
            d_norm_feat,    W2V_FEAT_DIM,
            &beta,
            eng->d_x,       W2V_HIDDEN_DIM
        );
        if (st != CUBLAS_STATUS_SUCCESS) {
            set_error(eng, "feature_projection cublasSgemm failed: %d", (int)st);
            return W2V_ERR_CUBLAS;
        }
    }
    add_bias_1024_inplace_kernel<<<T, 256, 0, eng->stream>>>(eng->d_x, eng->fp_proj_b, T);

    /* =====================================================================
     * Stage 1..num_layers: Conformer Encoder Layers (0..16 for hidden_states[17])
     * ===================================================================== */
    size_t qkv_stride = align256(static_cast<size_t>(T) * W2V_HIDDEN_DIM * sizeof(float));
    float* d_Q_t   = reinterpret_cast<float*>(eng->d_arena + 0 * qkv_stride);
    float* d_K_t   = reinterpret_cast<float*>(eng->d_arena + 1 * qkv_stride);
    float* d_V_t   = reinterpret_cast<float*>(eng->d_arena + 2 * qkv_stride);
    float* d_tmp   = reinterpret_cast<float*>(eng->d_arena + 3 * qkv_stride);
    float* d_Q_rel = d_tmp; /* aliases d_tmp after Q/K/V transpose */

    size_t pw1_stride = align256(static_cast<size_t>(T) * 2048 * sizeof(float));
    float* d_pw1_out  = reinterpret_cast<float*>(eng->d_arena);
    float* d_glu_out  = reinterpret_cast<float*>(eng->d_arena + pw1_stride);
    float* d_dw_out   = d_pw1_out; /* aliases d_pw1_out after GLU */

    dim3 tr_block(64, 4);
    dim3 attn_grid_8h((T + 31) / 32, 8);
    dim3 dw_grid(4, (T + 7) / 8);
    int attn_tile = std::min(eng->max_frames, FFN_TILE_T);

    auto project_qkv_tiled = [&](const Int8Linear& W, float* dst_htd) -> int {
        for (int t0 = 0; t0 < T; t0 += attn_tile) {
            int t_cur = std::min(attn_tile, T - t0);
            const __half* h_slice = eng->d_h_fp16 + static_cast<size_t>(t0) * W2V_HIDDEN_DIM;
            int rc = run_int8_gemm_f32(eng, h_slice, t_cur, W, d_tmp, 0.0f);
            if (rc != W2V_OK) return rc;
            dim3 tr_grid(W2V_NUM_HEADS, (t_cur + 3) / 4);
            bias_transpose_to_htd_slice_kernel<<<tr_grid, tr_block, 0, eng->stream>>>(
                d_tmp, W.bias, dst_htd, t0, t_cur, T
            );
        }
        return W2V_OK;
    };

    for (int l = 0; l < eng->num_layers; ++l) {
        const W2vLayer& L = eng->layers[static_cast<size_t>(l)];

        /* 1. FFN1 (0.5 residual) */
        int rc = run_ffn_block(eng, L.ffn1_ln, L.ffn1_inter, L.ffn1_out, T);
        if (rc != W2V_OK) return rc;

        /* 2. Self-Attention (relative_key) */
        layernorm_1024_to_fp16_kernel<0><<<T, 256, 0, eng->stream>>>(
            eng->d_x, L.attn_ln.w, L.attn_ln.b, eng->d_h_fp16, T
        );

        rc = project_qkv_tiled(L.attn_q, d_Q_t);
        if (rc != W2V_OK) return rc;
        rc = project_qkv_tiled(L.attn_k, d_K_t);
        if (rc != W2V_OK) return rc;
        rc = project_qkv_tiled(L.attn_v, d_V_t);
        if (rc != W2V_OK) return rc;

        /* Run Q_rel + Relative-key FlashAttention in 2 halves of 8 heads (saves 4.6 MiB arena, full FP32) */
        for (int h_off = 0; h_off < W2V_NUM_HEADS; h_off += 8) {
            float alpha = INV_SQRT_HEAD, beta = 0.0f;
            const float* Q_half = d_Q_t + static_cast<size_t>(h_off) * T * W2V_HEAD_DIM;
            cublasStatus_t st = cublasSgemm(
                eng->cublas,
                CUBLAS_OP_T,
                CUBLAS_OP_N,
                W2V_NUM_DIST,
                8 * T,
                W2V_HEAD_DIM,
                &alpha,
                L.dist_emb, W2V_HEAD_DIM,
                Q_half,     W2V_HEAD_DIM,
                &beta,
                d_Q_rel,    W2V_NUM_DIST
            );
            if (st != CUBLAS_STATUS_SUCCESS) {
                set_error(eng, "Q_rel cublasSgemm failed: %d", (int)st);
                return W2V_ERR_CUBLAS;
            }
            flash_attn_relkey_kernel<<<attn_grid_8h, 256, 0, eng->stream>>>(
                d_Q_t, d_K_t, d_V_t, d_Q_rel, eng->d_h_fp16, T, h_off
            );
        }

        /* Output projection + residual (tiled to fit 4 MiB d_tmp): x += (attn_out @ W_out^T + b_out) */
        for (int t0 = 0; t0 < T; t0 += attn_tile) {
            int t_cur = std::min(attn_tile, T - t0);
            const __half* h_slice = eng->d_h_fp16 + static_cast<size_t>(t0) * W2V_HIDDEN_DIM;
            float*        x_slice = eng->d_x      + static_cast<size_t>(t0) * W2V_HIDDEN_DIM;
            rc = run_int8_gemm_f32(eng, h_slice, t_cur, L.attn_out, d_tmp, 0.0f);
            if (rc != W2V_OK) return rc;
            add_bias_residual_scale_1024_kernel<<<t_cur, 256, 0, eng->stream>>>(
                x_slice, d_tmp, L.attn_out.bias, 1.0f, t_cur
            );
        }

        /* 3. Conformer Convolution Module */
        layernorm_1024_to_fp16_kernel<0><<<T, 256, 0, eng->stream>>>(
            eng->d_x, L.conv_ln.w, L.conv_ln.b, eng->d_h_fp16, T
        );
        rc = run_int8_gemm_f32(eng, eng->d_h_fp16, T, L.conv_pw1, d_pw1_out, 0.0f);
        if (rc != W2V_OK) return rc;

        glu_1024_kernel<<<T, 256, 0, eng->stream>>>(d_pw1_out, d_glu_out, T);

        causal_dwconv_k31_kernel<<<dw_grid, 256, 0, eng->stream>>>(
            d_glu_out, L.conv_dw_w, d_dw_out, T
        );

        /* depthwise_layer_norm + SiLU -> d_h_fp16 [T, 1024] */
        layernorm_1024_to_fp16_kernel<1><<<T, 256, 0, eng->stream>>>(
            d_dw_out, L.conv_dw_ln.w, L.conv_dw_ln.b, eng->d_h_fp16, T
        );

        /* pointwise_conv2 (no bias) with fused residual add directly into d_x (beta = 1.0f) */
        rc = run_int8_gemm_f32(eng, eng->d_h_fp16, T, L.conv_pw2, eng->d_x, 1.0f);
        if (rc != W2V_OK) return rc;

        /* 4. FFN2 (0.5 residual) */
        rc = run_ffn_block(eng, L.ffn2_ln, L.ffn2_inter, L.ffn2_out, T);
        if (rc != W2V_OK) return rc;

        /* 5. Final LayerNorm (in-place on d_x) */
        layernorm_1024_inplace_f32_kernel<<<T, 256, 0, eng->stream>>>(
            eng->d_x, L.final_ln.w, L.final_ln.b, T
        );
    }

    /* =====================================================================
     * Stage 18: Optional Post-Normalization (h17 - mean) / std
     * ===================================================================== */
    if (apply_norm_stats) {
        post_norm_stats_1024_kernel<<<T, 256, 0, eng->stream>>>(
            eng->d_x, eng->stat_mean, eng->stat_std, T
        );
    }

    size_t out_bytes = static_cast<size_t>(T) * W2V_HIDDEN_DIM * sizeof(float);
    err = cudaMemcpyAsync(out_emb_f32, eng->d_x, out_bytes, cudaMemcpyDeviceToHost, eng->stream);
    if (err != cudaSuccess) {
        set_error(eng, "D2H out_emb failed: %s", cudaGetErrorString(err));
        return W2V_ERR_CUDA;
    }

    err = cudaStreamSynchronize(eng->stream);
    if (err != cudaSuccess) {
        set_error(eng, "cudaStreamSynchronize failed: %s", cudaGetErrorString(err));
        return W2V_ERR_CUDA;
    }

    return W2V_OK;
}

} /* extern "C" */
