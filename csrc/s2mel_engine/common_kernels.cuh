#pragma once

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>

namespace indextts_s2mel {

/* =========================================================================
 * Warp & Block Reductions
 * ========================================================================= */
__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum(float val, float* smem) {
    int lane = threadIdx.x & 31;
    int wid  = threadIdx.x >> 5;
    int nwarps = (blockDim.x + 31) >> 5;
    val = warp_reduce_sum(val);
    if (lane == 0) smem[wid] = val;
    __syncthreads();
    val = (threadIdx.x < nwarps) ? smem[threadIdx.x] : 0.0f;
    if (wid == 0) val = warp_reduce_sum(val);
    if (threadIdx.x == 0) smem[0] = val;
    __syncthreads();
    return smem[0];
}

/* =========================================================================
 * Deterministic Philox 4x32-10 PRNG (CUDA-Graph safe, zero cuRAND state)
 * ========================================================================= */
__device__ __forceinline__ uint4 philox4x32_10(uint32_t c0, uint32_t c1, uint32_t k0, uint32_t k1) {
    uint32_t ctr0 = c0, ctr1 = c1, ctr2 = 0u, ctr3 = 0u;
    constexpr uint32_t kM0 = 0xD2511F53u;
    constexpr uint32_t kM1 = 0xCD9E8D57u;
    constexpr uint32_t kW0 = 0x9E3779B9u;
    constexpr uint32_t kW1 = 0xBB67AE85u;
    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        uint64_t p0 = static_cast<uint64_t>(kM0) * ctr0;
        uint64_t p1 = static_cast<uint64_t>(kM1) * ctr2;
        uint32_t hi0 = static_cast<uint32_t>(p0 >> 32);
        uint32_t lo0 = static_cast<uint32_t>(p0);
        uint32_t hi1 = static_cast<uint32_t>(p1 >> 32);
        uint32_t lo1 = static_cast<uint32_t>(p1);
        ctr0 = hi1 ^ ctr1 ^ k0;
        ctr1 = lo1;
        ctr2 = hi0 ^ ctr3 ^ k1;
        ctr3 = lo0;
        k0 += kW0;
        k1 += kW1;
    }
    return make_uint4(ctr0, ctr1, ctr2, ctr3);
}

__device__ __forceinline__ float u32_to_uniform01(uint32_t x) {
    /* Open interval (0, 1] safe for logf() and Box-Muller */
    return (static_cast<float>(x >> 8) + 0.5f) * (1.0f / 16777216.0f);
}

/* =========================================================================
 * Vectorized Elementwise, Bias, Residual, Type Casts
 * ========================================================================= */
static __global__ void add_bias_bf16_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ bias,
    int rows,
    int cols
) {
    int cols2 = cols >> 1;
    if ((cols & 1) == 0) {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        int total2 = rows * cols2;
        if (idx >= total2) return;
        int c2 = idx % cols2;
        __nv_bfloat162* x2 = reinterpret_cast<__nv_bfloat162*>(x);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(bias);
        float2 xv = __bfloat1622float2(x2[idx]);
        float2 bv = __bfloat1622float2(b2[c2]);
        x2[idx] = __floats2bfloat162_rn(xv.x + bv.x, xv.y + bv.y);
        return;
    }
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * cols;
    if (idx < total) {
        int c = idx % cols;
        x[idx] = __float2bfloat16(__bfloat162float(x[idx]) + __bfloat162float(bias[c]));
    }
}

static __global__ void add_residual_bf16_kernel(
    __nv_bfloat16* out,
    const __nv_bfloat16* a,
    const __nv_bfloat16* __restrict__ b,
    int n
) {
    int n2 = n >> 1;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n2) {
        const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(a);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(b);
        __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(out);
        float2 av = __bfloat1622float2(a2[idx]);
        float2 bv = __bfloat1622float2(b2[idx]);
        o2[idx] = __floats2bfloat162_rn(av.x + bv.x, av.y + bv.y);
    } else if ((n & 1) != 0 && idx == n2) {
        out[n - 1] = __float2bfloat16(__bfloat162float(a[n - 1]) + __bfloat162float(b[n - 1]));
    }
}

static __global__ void swiglu_bf16_kernel(
    __nv_bfloat16* out,
    const __nv_bfloat16* gate,
    const __nv_bfloat16* __restrict__ up,
    int n
) {
    int n2 = n >> 1;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n2) {
        const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(gate);
        const __nv_bfloat162* u2 = reinterpret_cast<const __nv_bfloat162*>(up);
        __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(out);
        float2 gv = __bfloat1622float2(g2[idx]);
        float2 uv = __bfloat1622float2(u2[idx]);
        float y0 = (gv.x / (1.0f + expf(-gv.x))) * uv.x;
        float y1 = (gv.y / (1.0f + expf(-gv.y))) * uv.y;
        o2[idx] = __floats2bfloat162_rn(y0, y1);
    } else if ((n & 1) != 0 && idx == n2) {
        float g = __bfloat162float(gate[n - 1]);
        float u = __bfloat162float(up[n - 1]);
        out[n - 1] = __float2bfloat16((g / (1.0f + expf(-g))) * u);
    }
}

static __global__ void silu_bf16_kernel(
    __nv_bfloat16* out,
    const __nv_bfloat16* x,
    int n
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float v = __bfloat162float(x[idx]);
    out[idx] = __float2bfloat16(v / (1.0f + expf(-v)));
}

static __global__ void f32_to_bf16_kernel(
    const float* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int n
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] = __float2bfloat16(src[idx]);
}

static __global__ void bf16_to_f32_kernel(
    const __nv_bfloat16* __restrict__ src,
    float* __restrict__ dst,
    int n
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] = __bfloat162float(src[idx]);
}

/* =========================================================================
 * gpt_fast AdaptiveLayerNorm(RMSNorm) for batched [B * T_b, C] BF16:
 *   weight, bias = weight_bias[0..C-1], weight_bias[C..2C-1]
 *   out = weight * (bf16(x_f * rsqrt(mean(x_f^2) + eps)) * rms_w) + bias
 * (Exact match to gpt_fast/model.py line 47: NO "1 +" offset on weight!)
 * ========================================================================= */
static __global__ void adaptive_rmsnorm_bf16_kernel(
    __nv_bfloat16* out,
    const __nv_bfloat16* x,
    const __nv_bfloat16* __restrict__ rms_w,
    const __nv_bfloat16* __restrict__ weight_bias, /* [2 * C] */
    int rows,
    int C,
    float eps
) {
    int r = blockIdx.x;
    if (r >= rows) return;
    __shared__ float smem[32];

    const __nv_bfloat16* xr = x + static_cast<size_t>(r) * C;
    __nv_bfloat16* yr = out + static_cast<size_t>(r) * C;

    int c2 = C >> 1;
    if ((C & 1) == 0 && c2 <= 512 && blockDim.x == 256) {
        const __nv_bfloat162* xr2 = reinterpret_cast<const __nv_bfloat162*>(xr);
        __nv_bfloat162* yr2       = reinterpret_cast<__nv_bfloat162*>(yr);
        const __nv_bfloat162* rw2 = reinterpret_cast<const __nv_bfloat162*>(rms_w);
        const __nv_bfloat162* wb2 = reinterpret_cast<const __nv_bfloat162*>(weight_bias);
        const __nv_bfloat162* bb2 = reinterpret_cast<const __nv_bfloat162*>(weight_bias + C);

        float2 reg[2];
        int n_pairs = 0;
        float sq = 0.0f;
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            int idx = threadIdx.x + k * 256;
            if (idx < c2) {
                float2 v = __bfloat1622float2(xr2[idx]);
                reg[k] = v;
                sq = fmaf(v.x, v.x, sq);
                sq = fmaf(v.y, v.y, sq);
                n_pairs = k + 1;
            }
        }
        float inv_rms = rsqrtf(block_reduce_sum(sq, smem) / static_cast<float>(C) + eps);

        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            if (k < n_pairs) {
                int idx = threadIdx.x + k * 256;
                float2 rw = __bfloat1622float2(rw2[idx]);
                float2 ww = __bfloat1622float2(wb2[idx]);
                float2 bb = __bfloat1622float2(bb2[idx]);
                float n0  = __bfloat162float(__float2bfloat16(reg[k].x * inv_rms));
                float n1  = __bfloat162float(__float2bfloat16(reg[k].y * inv_rms));
                float rn0 = __bfloat162float(__float2bfloat16(n0 * rw.x));
                float rn1 = __bfloat162float(__float2bfloat16(n1 * rw.y));
                yr2[idx]  = __floats2bfloat162_rn(ww.x * rn0 + bb.x, ww.y * rn1 + bb.y);
            }
        }
        return;
    }

    float sq = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float v = __bfloat162float(xr[c]);
        sq += v * v;
    }
    float inv_rms = rsqrtf(block_reduce_sum(sq, smem) / static_cast<float>(C) + eps);

    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float normed_bf = __bfloat162float(__float2bfloat16(__bfloat162float(xr[c]) * inv_rms));
        float rn = __bfloat162float(__float2bfloat16(normed_bf * __bfloat162float(rms_w[c])));
        float ww = __bfloat162float(weight_bias[c]);
        float bb = __bfloat162float(weight_bias[C + c]);
        yr[c] = __float2bfloat16(ww * rn + bb);
    }
}

/* FinalLayer AdaLN modulation: shift = shift_scale[0..C-1], scale = shift_scale[C..2C-1]
 * out = LayerNorm(x, eps=1e-6) * (1 + scale) + shift */
static __global__ void adaln_final_bf16_kernel(
    __nv_bfloat16* out,
    const __nv_bfloat16* x,
    const __nv_bfloat16* __restrict__ shift_scale,
    int rows,
    int C,
    float eps
) {
    int r = blockIdx.x;
    if (r >= rows) return;
    __shared__ float smem[32];

    const __nv_bfloat16* xr = x + static_cast<size_t>(r) * C;
    __nv_bfloat16* yr = out + static_cast<size_t>(r) * C;

    int c2 = C >> 1;
    if ((C & 1) == 0 && c2 <= 512 && blockDim.x == 256) {
        const __nv_bfloat162* xr2 = reinterpret_cast<const __nv_bfloat162*>(xr);
        __nv_bfloat162* yr2 = reinterpret_cast<__nv_bfloat162*>(yr);
        const __nv_bfloat162* sh2 = reinterpret_cast<const __nv_bfloat162*>(shift_scale);
        const __nv_bfloat162* sc2 = reinterpret_cast<const __nv_bfloat162*>(shift_scale + C);

        float2 reg[2];
        int n_pairs = 0;
        float sum = 0.0f;
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            int idx = threadIdx.x + k * 256;
            if (idx < c2) {
                float2 v = __bfloat1622float2(xr2[idx]);
                reg[k] = v;
                sum += v.x + v.y;
                n_pairs = k + 1;
            }
        }
        float mean = block_reduce_sum(sum, smem) / static_cast<float>(C);

        float vsq = 0.0f;
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            if (k < n_pairs) {
                float dx = reg[k].x - mean;
                float dy = reg[k].y - mean;
                vsq = fmaf(dx, dx, vsq);
                vsq = fmaf(dy, dy, vsq);
            }
        }
        float inv_std = rsqrtf(block_reduce_sum(vsq, smem) / static_cast<float>(C) + eps);

        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            if (k < n_pairs) {
                int idx = threadIdx.x + k * 256;
                float2 sh = __bfloat1622float2(sh2[idx]);
                float2 sc = __bfloat1622float2(sc2[idx]);
                float n0 = __bfloat162float(__float2bfloat16((reg[k].x - mean) * inv_std));
                float n1 = __bfloat162float(__float2bfloat16((reg[k].y - mean) * inv_std));
                yr2[idx] = __floats2bfloat162_rn(n0 * (1.0f + sc.x) + sh.x,
                                                 n1 * (1.0f + sc.y) + sh.y);
            }
        }
        return;
    }

    float sum = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) sum += __bfloat162float(xr[c]);
    float mean = block_reduce_sum(sum, smem) / static_cast<float>(C);

    float vsq = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float d = __bfloat162float(xr[c]) - mean;
        vsq += d * d;
    }
    float inv_std = rsqrtf(block_reduce_sum(vsq, smem) / static_cast<float>(C) + eps);

    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float n = __bfloat162float(__float2bfloat16((__bfloat162float(xr[c]) - mean) * inv_std));
        float sh = __bfloat162float(shift_scale[c]);
        float sc = __bfloat162float(shift_scale[C + c]);
        yr[c] = __float2bfloat16(n * (1.0f + sc) + sh);
    }
}

/* =========================================================================
 * GroupNorm(G=1, C=512, eps=1e-5) + Mish on [T, C] BF16 (2-pass FP32 stats)
 * ========================================================================= */
static __global__ void groupnorm_stats_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    float* __restrict__ mean_out,
    float* __restrict__ inv_std_out,
    int T,
    int C,
    int G,
    float eps
) {
    int g = blockIdx.x;
    if (g >= G) return;
    __shared__ float smem[32];

    int cpg = C / G;
    int c0 = g * cpg;
    int N = T * cpg;

    float sum = 0.0f;
    for (int idx = threadIdx.x; idx < N; idx += blockDim.x) {
        int t = idx / cpg;
        int c = c0 + (idx - t * cpg);
        sum += __bfloat162float(x[static_cast<size_t>(t) * C + c]);
    }
    float mean = block_reduce_sum(sum, smem) / static_cast<float>(N);

    float vsq = 0.0f;
    for (int idx = threadIdx.x; idx < N; idx += blockDim.x) {
        int t = idx / cpg;
        int c = c0 + (idx - t * cpg);
        float d = __bfloat162float(x[static_cast<size_t>(t) * C + c]) - mean;
        vsq += d * d;
    }
    float var = block_reduce_sum(vsq, smem) / static_cast<float>(N);

    if (threadIdx.x == 0) {
        mean_out[g] = mean;
        inv_std_out[g] = rsqrtf(var + eps);
    }
}

static __global__ void groupnorm_mish_apply_bf16_kernel(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ mean,
    const float* __restrict__ inv_std,
    const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* __restrict__ bias,
    int T,
    int C,
    int G
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = T * C;
    if (idx >= total) return;
    int c = idx % C;
    int cpg = C / G;
    int g = c / cpg;

    float v = (__bfloat162float(x[idx]) - mean[g]) * inv_std[g];
    v = v * __bfloat162float(weight[c]) + __bfloat162float(bias[c]);
    float sp = (v > 20.0f) ? v : log1pf(expf(v));
    out[idx] = __float2bfloat16(v * tanhf(sp));
}

/* =========================================================================
 * Batched Adjacent-Pair RoPE (head_dim=64) in-place on [B, T_b, 3 * H * 64]
 * Both batches use positions 0..T_b-1!
 * ========================================================================= */
static __global__ void apply_rope_qkv_batched_bf16_kernel(
    __nv_bfloat16* __restrict__ qkv,   /* [B, T_b, 3 * D] where D = H * 64 */
    const float* __restrict__ cos_tbl, /* [max_T, 32] */
    const float* __restrict__ sin_tbl, /* [max_T, 32] */
    int B,
    int T_b,
    int H
) {
    int D = H * 64;
    int pairs_per_batch = T_b * 2 * H * 32;
    int total_pairs = B * pairs_per_batch;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_pairs) return;

    int b   = idx / pairs_per_batch;
    int rem = idx - b * pairs_per_batch;

    int pair = rem & 31;
    int tmp  = rem >> 5;
    int h    = tmp % H;
    tmp     /= H;
    int is_k = tmp & 1;
    int t    = tmp >> 1;

    size_t row = static_cast<size_t>(b) * T_b + t;
    size_t base = row * (3 * D) + static_cast<size_t>(is_k) * D + h * 64 + pair * 2;
    float x0 = __bfloat162float(qkv[base]);
    float x1 = __bfloat162float(qkv[base + 1]);
    float cs = cos_tbl[t * 32 + pair];
    float sn = sin_tbl[t * 32 + pair];

    qkv[base]     = __float2bfloat16(x0 * cs - x1 * sn);
    qkv[base + 1] = __float2bfloat16(x1 * cs + x0 * sn);
}

/* =========================================================================
 * 1D im2col with zero padding (InterpolateRegulator Conv1d k=3, pad=1)
 * ========================================================================= */
static __global__ void im2col_1d_zero_bf16_kernel(
    __nv_bfloat16* __restrict__ col,     /* [T, K * Cin] */
    const __nv_bfloat16* __restrict__ x, /* [T, Cin] */
    int T,
    int Cin,
    int K
) {
    int total = T * K * Cin;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int c = idx % Cin;
    int tmp = idx / Cin;
    int k = tmp % K;
    int t = tmp / K;

    int pad = K >> 1;
    int ti = t + k - pad;
    if (ti >= 0 && ti < T) {
        col[idx] = x[static_cast<size_t>(ti) * Cin + c];
    } else {
        col[idx] = __float2bfloat16(0.0f);
    }
}

/* =========================================================================
 * Tensor-Core BF16 FlashAttention-2 (sm_89 / sm_120 mma.sync m16n8k16)
 * Bidirectional, head_dim=64, batched B=1 or B=2, dynamic d_valid_len!
 * Reads packed qkv[B, T_b, 3 * H * 64], writes out[B, T_b, H * 64].
 * Exact FP32 softmax + FP32 output accumulation.
 * ========================================================================= */
__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ uint32_t pack_f32x2_to_bf16x2_u32(float lo, float hi) {
    __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&v);
}

static __global__ void __launch_bounds__(128) flash_attn2_bidir_bf16_tc_kernel(
    const __nv_bfloat16* __restrict__ qkv, /* [B, T_b, 3 * H * 64] */
    __nv_bfloat16* __restrict__ out,       /* [B, T_b, H * 64] */
    int T_b,
    int H,
    const int* __restrict__ d_valid_len    /* nullable; defaults to T_b */
) {
    constexpr int kBM = 64;
    constexpr int kBN = 32;
    constexpr int kD  = 64;
    constexpr int kStrideK = 72; /* multiple of 8 uint16 (16 bytes) for uint4 stores + bank-conflict avoidance */
    constexpr int kStrideV = 36; /* even uint16 for 32-bit aligned bf16x2 loads */
    constexpr float kScaleLog2e = 0.125f * 1.4426950408889634f; /* (1/sqrt(64)) * log2(e) */

    int h     = blockIdx.x;
    int q_blk = blockIdx.y;
    int b     = blockIdx.z;
    int tid   = threadIdx.x; /* 0..127 */
    int warp  = tid >> 5;    /* 0..3 */
    int lane  = tid & 31;    /* 0..31 */
    int gid   = lane >> 2;   /* 0..7 */
    int tin   = lane & 3;    /* 0..3 */

    int valid_T = (d_valid_len != nullptr) ? *d_valid_len : T_b;
    if (valid_T > T_b) valid_T = T_b;

    int D_total = H * kD;
    int qkv_stride = 3 * D_total;

    const __nv_bfloat16* qkv_b = qkv + static_cast<size_t>(b) * T_b * qkv_stride + h * kD;
    __nv_bfloat16*       out_b = out + static_cast<size_t>(b) * T_b * D_total    + h * kD;

    int q_row0 = q_blk * kBM + warp * 16 + gid;
    int q_row1 = q_row0 + 8;

    /* Load Q fragment [16, 64] as 4 x [16, 16] tiles in registers */
    uint32_t q_reg[4][4];
    #pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
        int c0 = kt * 16 + 2 * tin;
        int c1 = c0 + 8;
        if (q_row0 < valid_T) {
            const __nv_bfloat16* r0 = qkv_b + static_cast<size_t>(q_row0) * qkv_stride;
            q_reg[kt][0] = *reinterpret_cast<const uint32_t*>(r0 + c0);
            q_reg[kt][2] = *reinterpret_cast<const uint32_t*>(r0 + c1);
        } else {
            q_reg[kt][0] = 0u;
            q_reg[kt][2] = 0u;
        }
        if (q_row1 < valid_T) {
            const __nv_bfloat16* r1 = qkv_b + static_cast<size_t>(q_row1) * qkv_stride;
            q_reg[kt][1] = *reinterpret_cast<const uint32_t*>(r1 + c0);
            q_reg[kt][3] = *reinterpret_cast<const uint32_t*>(r1 + c1);
        } else {
            q_reg[kt][1] = 0u;
            q_reg[kt][3] = 0u;
        }
    }

    __shared__ uint16_t s_K[kBN][kStrideK];
    __shared__ uint16_t s_V_T[kD][kStrideV];

    float m0 = -INFINITY, m1 = -INFINITY;
    float l0 = 0.0f, l1 = 0.0f;
    float o_acc[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        o_acc[nt][0] = o_acc[nt][1] = o_acc[nt][2] = o_acc[nt][3] = 0.0f;
    }

    for (int kv_start = 0; kv_start < valid_T; kv_start += kBN) {
        /* Cooperative load K [32, 64] and transposed V^T [64, 32] via 128-bit uint4 loads */
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            int idx4 = tid + it * 128; /* 0..255 */
            int r  = idx4 >> 3;        /* 0..31 */
            int c8 = (idx4 & 7) << 3;  /* 0, 8, ..., 56 */
            int k_row = kv_start + r;
            uint4 kv, vv;
            if (k_row < valid_T) {
                const __nv_bfloat16* row_ptr = qkv_b + static_cast<size_t>(k_row) * qkv_stride;
                kv = __ldg(reinterpret_cast<const uint4*>(row_ptr + D_total + c8));
                vv = __ldg(reinterpret_cast<const uint4*>(row_ptr + 2 * D_total + c8));
            } else {
                kv = make_uint4(0u, 0u, 0u, 0u);
                vv = make_uint4(0u, 0u, 0u, 0u);
            }
            *reinterpret_cast<uint4*>(&s_K[r][c8]) = kv;
            const uint16_t* vp = reinterpret_cast<const uint16_t*>(&vv);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                s_V_T[c8 + j][r] = vp[j];
            }
        }
        __syncthreads();

        /* S = Q @ K^T ([16, 64] @ [32, 64]^T -> 4 tiles of [16, 8]) */
        float s_reg[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            s_reg[nt][0] = s_reg[nt][1] = s_reg[nt][2] = s_reg[nt][3] = 0.0f;
            int k_r = nt * 8 + gid;
            #pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_K[k_r][kt * 16 + 2 * tin]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_K[k_r][kt * 16 + 2 * tin + 8]);
                mma_m16n8k16_bf16(
                    s_reg[nt][0], s_reg[nt][1], s_reg[nt][2], s_reg[nt][3],
                    q_reg[kt][0], q_reg[kt][1], q_reg[kt][2], q_reg[kt][3],
                    b0, b1
                );
            }
            s_reg[nt][0] *= kScaleLog2e;
            s_reg[nt][1] *= kScaleLog2e;
            s_reg[nt][2] *= kScaleLog2e;
            s_reg[nt][3] *= kScaleLog2e;
        }

        if (kv_start + kBN > valid_T) {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                int c0 = kv_start + nt * 8 + 2 * tin;
                int c1 = c0 + 1;
                if (c0 >= valid_T) { s_reg[nt][0] = -INFINITY; s_reg[nt][2] = -INFINITY; }
                if (c1 >= valid_T) { s_reg[nt][1] = -INFINITY; s_reg[nt][3] = -INFINITY; }
            }
        }

        /* Online softmax max */
        float bm0 = -INFINITY, bm1 = -INFINITY;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            bm0 = fmaxf(bm0, fmaxf(s_reg[nt][0], s_reg[nt][1]));
            bm1 = fmaxf(bm1, fmaxf(s_reg[nt][2], s_reg[nt][3]));
        }
        bm0 = fmaxf(bm0, __shfl_xor_sync(0xffffffffu, bm0, 2));
        bm0 = fmaxf(bm0, __shfl_xor_sync(0xffffffffu, bm0, 1));
        bm1 = fmaxf(bm1, __shfl_xor_sync(0xffffffffu, bm1, 2));
        bm1 = fmaxf(bm1, __shfl_xor_sync(0xffffffffu, bm1, 1));

        float nm0 = fmaxf(m0, bm0);
        float nm1 = fmaxf(m1, bm1);
        float alpha0 = (m0 == -INFINITY) ? 0.0f : exp2f(m0 - nm0);
        float alpha1 = (m1 == -INFINITY) ? 0.0f : exp2f(m1 - nm1);

        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            o_acc[nt][0] *= alpha0; o_acc[nt][1] *= alpha0;
            o_acc[nt][2] *= alpha1; o_acc[nt][3] *= alpha1;
        }
        l0 *= alpha0;
        l1 *= alpha1;

        /* Exp2 + pack directly into mma.m16n8k16 A fragments (ZERO shuffles!) */
        float bl0 = 0.0f, bl1 = 0.0f;
        uint32_t p_reg[2][4];
        #pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
            int n0 = kt * 2;
            int n1 = n0 + 1;

            float p00 = exp2f(s_reg[n0][0] - nm0);
            float p01 = exp2f(s_reg[n0][1] - nm0);
            float p10 = exp2f(s_reg[n0][2] - nm1);
            float p11 = exp2f(s_reg[n0][3] - nm1);
            bl0 += p00 + p01;
            bl1 += p10 + p11;

            float q00 = exp2f(s_reg[n1][0] - nm0);
            float q01 = exp2f(s_reg[n1][1] - nm0);
            float q10 = exp2f(s_reg[n1][2] - nm1);
            float q11 = exp2f(s_reg[n1][3] - nm1);
            bl0 += q00 + q01;
            bl1 += q10 + q11;

            p_reg[kt][0] = pack_f32x2_to_bf16x2_u32(p00, p01);
            p_reg[kt][1] = pack_f32x2_to_bf16x2_u32(p10, p11);
            p_reg[kt][2] = pack_f32x2_to_bf16x2_u32(q00, q01);
            p_reg[kt][3] = pack_f32x2_to_bf16x2_u32(q10, q11);
        }
        bl0 += __shfl_xor_sync(0xffffffffu, bl0, 2);
        bl0 += __shfl_xor_sync(0xffffffffu, bl0, 1);
        bl1 += __shfl_xor_sync(0xffffffffu, bl1, 2);
        bl1 += __shfl_xor_sync(0xffffffffu, bl1, 1);
        l0 += bl0; l1 += bl1;
        m0 = nm0;  m1 = nm1;

        /* O += P @ V ([16, 32] @ [32, 64] -> 8 tiles of [16, 8]) */
        #pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
            int k0 = kt * 16 + 2 * tin;
            int k1 = k0 + 8;
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                int vc = nt * 8 + gid;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_V_T[vc][k0]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_V_T[vc][k1]);
                mma_m16n8k16_bf16(
                    o_acc[nt][0], o_acc[nt][1], o_acc[nt][2], o_acc[nt][3],
                    p_reg[kt][0], p_reg[kt][1], p_reg[kt][2], p_reg[kt][3],
                    b0, b1
                );
            }
        }
        __syncthreads();
    }

    float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    __nv_bfloat162 zero2 = __floats2bfloat162_rn(0.0f, 0.0f);

    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        int c0 = nt * 8 + 2 * tin;
        if (q_row0 < T_b) {
            __nv_bfloat162* dst0 = reinterpret_cast<__nv_bfloat162*>(
                out_b + static_cast<size_t>(q_row0) * D_total + c0);
            *dst0 = (q_row0 < valid_T)
                        ? __floats2bfloat162_rn(o_acc[nt][0] * inv_l0, o_acc[nt][1] * inv_l0)
                        : zero2;
        }
        if (q_row1 < T_b) {
            __nv_bfloat162* dst1 = reinterpret_cast<__nv_bfloat162*>(
                out_b + static_cast<size_t>(q_row1) * D_total + c0);
            *dst1 = (q_row1 < valid_T)
                        ? __floats2bfloat162_rn(o_acc[nt][2] * inv_l1, o_acc[nt][3] * inv_l1)
                        : zero2;
        }
    }
}

/* =========================================================================
 * cuBLAS BF16 GEMM wrapper (links ONLY -lcublas, FP32 accumulation)
 * Computes row-major C[M, N] = alpha * A[M, K] @ B[N, K]^T + beta * C (+ optional bias[N])
 * ========================================================================= */
static inline cublasStatus_t cublas_linear_bf16(
    cublasHandle_t handle,
    int M,
    int N,
    int K,
    const __nv_bfloat16* A,    /* [M, K] row-major */
    const __nv_bfloat16* B,    /* [N, K] row-major */
    __nv_bfloat16* C,          /* [M, N] row-major */
    const __nv_bfloat16* bias, /* [N] or nullptr */
    cudaStream_t stream,
    float beta = 0.0f
) {
    const float alpha = 1.0f;
    /* Col-major mapping: B_cm^T[N, K] @ A_cm[K, M] = C_cm[N, M] */
    cublasStatus_t st = cublasGemmEx(
        handle,
        CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        B, CUDA_R_16BF, K,
        A, CUDA_R_16BF, K,
        &beta,
        C, CUDA_R_16BF, N,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP
    );
    if (st != CUBLAS_STATUS_SUCCESS) return st;
    if (bias != nullptr) {
        int work = ((N & 1) == 0) ? (M * (N >> 1)) : (M * N);
        add_bias_bf16_kernel<<<(work + 255) / 256, 256, 0, stream>>>(C, bias, M, N);
    }
    return CUBLAS_STATUS_SUCCESS;
}

/* Host helper: permute Conv1d weight [Cout, Cin, K] -> [Cout, K, Cin] before H2D copy */
inline void permute_conv1d_ck_to_kc(
    const uint16_t* src,
    uint16_t* dst,
    int Cout, int Cin, int K
) {
    for (int co = 0; co < Cout; ++co) {
        for (int ci = 0; ci < Cin; ++ci) {
            for (int k = 0; k < K; ++k) {
                dst[(static_cast<size_t>(co) * K + k) * Cin + ci] =
                    src[(static_cast<size_t>(co) * Cin + ci) * K + k];
            }
        }
    }
}

/* Device helper: permute Conv1d weight [Cout, Cin, K] -> [Cout, K, Cin] on GPU */
static __global__ void permute_conv1d_ck_to_kc_kernel(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int Cout, int Cin, int K
) {
    size_t total = static_cast<size_t>(Cout) * Cin * K;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int ci = static_cast<int>(idx % Cin);
    size_t tmp = idx / Cin;
    int k = static_cast<int>(tmp % K);
    int co = static_cast<int>(tmp / K);
    dst[idx] = src[(static_cast<size_t>(co) * Cin + ci) * K + k];
}

} /* namespace indextts_s2mel */
