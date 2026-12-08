#include "s2mel_engine.h"
#include "arena.cuh"
#include "common_kernels.cuh"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace indextts_s2mel;

namespace {

/* Fixed IndexTTS2 s2mel 13L d=512 UViT-DiT + 8L WaveNet + 4L InterpolateRegulator + FVQ constants */
constexpr int   kInCh         = 80;
constexpr int   kStyleDim     = 192;
constexpr int   kCbSize       = 8192;
constexpr int   kCbDim        = 8;
constexpr int   kFvqOutDim    = 1024;
constexpr int   kGptLatentDim = 1280;
constexpr int   kCondCh       = 512;
constexpr int   kLrNumConv    = 4;
constexpr int   kLrGroups     = 1;
constexpr int   kD            = 512;
constexpr int   kDepth        = 13;
constexpr int   kHalfDepth    = 6;
constexpr int   kNumHeads     = 8;
constexpr int   kHeadDim      = 64;
constexpr int   kFfnDim       = 1536;
constexpr int   kTimeFreqDim  = 256;
constexpr int   kMaxSteps     = 32;
constexpr int   kNumAdaLN     = 2 * kDepth + 1; /* 27 */
constexpr int   kWnDim        = 512;
constexpr int   kWnLayers     = 8;
constexpr int   kWnKernel     = 5;
constexpr int   kWnDilation   = 1;
constexpr int   kWnCondOut    = 2 * kWnDim * kWnLayers; /* 8192 */
constexpr float kNormEps      = 1e-5f;
constexpr float kFinalNormEps = 1e-6f;
constexpr float kRopeBase     = 10000.0f;
constexpr float kMelCodeRatio = 1.72f;
constexpr int   kMaxRopeFrames = 16384;

static constexpr int kBuckets[] = {
    128, 256, 384, 512, 640, 768, 832, 960, 1088, 1280, 1536, 1792, 2048,
    2304, 2560, 3072, 4096, 4608, 5120, 6144, 8192
};
static constexpr int kNumBuckets = sizeof(kBuckets) / sizeof(kBuckets[0]);

/* =========================================================================
 * Stage-2 Specialized Kernels
 * ========================================================================= */

/* FVQ vq2emb: codebook[code] (8) @ out_w^T (1024x8) + out_b (+ optional residual) */
static __global__ void fvq_vq2emb_bf16_kernel(
    const int32_t* __restrict__ codes,             /* [T_in] */
    const __nv_bfloat16* __restrict__ codebook,    /* [8192, 8] */
    const __nv_bfloat16* __restrict__ out_w,       /* [1024, 8] */
    const __nv_bfloat16* __restrict__ out_b,       /* [1024] */
    const __nv_bfloat16* __restrict__ add_latent,  /* nullable [T_in, 1024] */
    __nv_bfloat16* __restrict__ out,               /* [T_in, 1024] */
    int T_in
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = T_in * kFvqOutDim;
    if (idx >= total) return;

    int t = idx / kFvqOutDim;
    int c = idx - t * kFvqOutDim;

    int code = codes[t];
    if (code < 0) code = 0;
    if (code >= kCbSize) code = kCbSize - 1;

    const __nv_bfloat16* cb_row = codebook + static_cast<size_t>(code) * kCbDim;
    const __nv_bfloat16* w_row  = out_w + static_cast<size_t>(c) * kCbDim;

    float acc = __bfloat162float(out_b[c]);
    #pragma unroll
    for (int k = 0; k < kCbDim; ++k) {
        acc = fmaf(__bfloat162float(cb_row[k]), __bfloat162float(w_row[k]), acc);
    }
    if (add_latent != nullptr) {
        acc += __bfloat162float(add_latent[idx]);
    }
    out[idx] = __float2bfloat16(acc);
}

/* Exact PyTorch F.interpolate(..., size=T_out, mode="nearest") on [T_in, C] -> [T_out, C] */
static __global__ void nearest_interp_1d_bf16_kernel(
    const __nv_bfloat16* __restrict__ src, /* [T_in, C] */
    __nv_bfloat16* __restrict__ dst,       /* [T_out, C] */
    int T_in,
    int T_out,
    int C
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = T_out * C;
    if (idx >= total) return;

    int t_out = idx / C;
    int c     = idx - t_out * C;

    float scale = __fdiv_rn(static_cast<float>(T_in), static_cast<float>(T_out));
    int t_in = static_cast<int>(floorf(static_cast<float>(t_out) * scale));
    if (t_in >= T_in) t_in = T_in - 1;
    if (t_in < 0) t_in = 0;

    dst[idx] = src[static_cast<size_t>(t_in) * C + c];
}

/* Batched sinusoidal timestep embeddings for all n_steps: [n_steps, 256] BF16 (FP32 trig!) */
static __global__ void timestep_sinusoid_batch_bf16_kernel(
    const float* __restrict__ d_t_schedule, /* [n_steps + 1] */
    const float* __restrict__ freqs,        /* [128] */
    __nv_bfloat16* __restrict__ out,        /* [n_steps, 256] */
    int n_steps
) {
    constexpr int kHalf = kTimeFreqDim / 2;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_steps * kHalf) return;
    int s = idx / kHalf;
    int i = idx - s * kHalf;
    float arg = 1000.0f * d_t_schedule[s] * freqs[i];
    size_t row = static_cast<size_t>(s) * kTimeFreqDim;
    out[row + i]         = __float2bfloat16(cosf(arg));
    out[row + kHalf + i] = __float2bfloat16(sinf(arg));
}

/* Add style_proj[512] to const_in_proj[0, 0..T_tot-1, 512] and zero [T_tot..T_b-1] */
static __global__ void finalize_const_cond_bf16_kernel(
    __nv_bfloat16* __restrict__ const0,       /* [T_b, 512] */
    const __nv_bfloat16* __restrict__ style_p,/* [512] */
    int T_tot,
    int T_b
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = T_b * kD;
    if (idx >= total) return;
    int t = idx / kD;
    int c = idx - t * kD;
    if (t < T_tot) {
        const0[idx] = __float2bfloat16(__bfloat162float(const0[idx]) + __bfloat162float(style_p[c]));
    } else {
        const0[idx] = __float2bfloat16(0.0f);
    }
}

/* Broadcast uncond_vec[512] to const_in_proj[1, 0..T_tot-1, 512] and zero [T_tot..T_b-1] */
static __global__ void fill_const_uncond_bf16_kernel(
    __nv_bfloat16* __restrict__ const1,          /* [T_b, 512] */
    const __nv_bfloat16* __restrict__ uncond_vec,/* [512] */
    int T_tot,
    int T_b
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = T_b * kD;
    if (idx >= total) return;
    int t = idx / kD;
    int c = idx - t * kD;
    const1[idx] = (t < T_tot) ? uncond_vec[c] : __float2bfloat16(0.0f);
}

/* Broadcast-add x_proj[T_b, 512] + const_in_proj[B, T_b, 512] -> h[B, T_b, 512] (masked by d_valid_len) */
static __global__ void broadcast_add_const_proj_bf16_kernel(
    const __nv_bfloat16* __restrict__ x_proj,        /* [T_b, 512] */
    const __nv_bfloat16* __restrict__ const_in_proj, /* [B, T_b, 512] */
    __nv_bfloat16* __restrict__ h_out,               /* [B, T_b, 512] */
    int B,
    int T_b,
    const int* __restrict__ d_valid_len
) {
    constexpr int kD2 = kD / 2;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total2 = B * T_b * kD2;
    if (idx >= total2) return;

    int row = idx / kD2;
    int c2  = idx - row * kD2;
    int t   = (row >= T_b) ? (row - T_b) : row;

    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(h_out);
    if (t >= *d_valid_len) {
        o2[idx] = __floats2bfloat162_rn(0.0f, 0.0f);
        return;
    }
    const __nv_bfloat162* xp2 = reinterpret_cast<const __nv_bfloat162*>(x_proj);
    const __nv_bfloat162* cp2 = reinterpret_cast<const __nv_bfloat162*>(const_in_proj);
    float2 xv = __bfloat1622float2(xp2[static_cast<size_t>(t) * kD2 + c2]);
    float2 cv = __bfloat1622float2(cp2[idx]);
    o2[idx] = __floats2bfloat162_rn(xv.x + cv.x, xv.y + cv.y);
}

/* Concat two [BT, C1] and [BT, C2] BF16 tensors -> [BT, C1 + C2] */
static __global__ void concat_lastdim_bf16_kernel(
    const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    __nv_bfloat16* __restrict__ out,
    int BT,
    int C1,
    int C2
) {
    int Ctot = C1 + C2;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = BT * Ctot;
    if (idx >= total) return;
    int r = idx / Ctot;
    int c = idx - r * Ctot;
    if (c < C1) out[idx] = a[static_cast<size_t>(r) * C1 + c];
    else        out[idx] = b[static_cast<size_t>(r) * C2 + (c - C1)];
}

/* Long skip concat: h[B, T_b, 512] + broadcast x_bf16[T_b, 80] -> out[B, T_b, 592] */
static __global__ void concat_h_x_batched_bf16_kernel(
    const __nv_bfloat16* __restrict__ h,      /* [B, T_b, 512] */
    const __nv_bfloat16* __restrict__ x_bf16, /* [T_b, 80] */
    __nv_bfloat16* __restrict__ out,          /* [B, T_b, 592] */
    int B,
    int T_b
) {
    constexpr int kCtot = kD + kInCh;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * T_b * kCtot;
    if (idx >= total) return;
    int r = idx / kCtot;
    int c = idx - r * kCtot;
    if (c < kD) {
        out[idx] = h[static_cast<size_t>(r) * kD + c];
    } else {
        int t = (r >= T_b) ? (r - T_b) : r;
        out[idx] = x_bf16[static_cast<size_t>(t) * kInCh + (c - kD)];
    }
}

/* Mask invalid rows (t = r % T_b >= *d_valid_len) to 0 */
static __global__ void mask_valid_rows_batched_bf16_kernel(
    __nv_bfloat16* __restrict__ x,
    int B,
    int T_b,
    int C,
    const int* __restrict__ d_valid_len
) {
    int C2 = C >> 1;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total2 = B * T_b * C2;
    if (idx >= total2) return;
    int r = idx / C2;
    int t = (r >= T_b) ? (r - T_b) : r;
    if (t >= *d_valid_len) {
        reinterpret_cast<__nv_bfloat162*>(x)[idx] = __floats2bfloat162_rn(0.0f, 0.0f);
    }
}

/* Batched residual add + mask invalid rows (t >= *d_valid_len -> 0) */
static __global__ void add_residual_mask_batched_bf16_kernel(
    __nv_bfloat16* out,
    const __nv_bfloat16* a,
    const __nv_bfloat16* __restrict__ b,
    int B,
    int T_b,
    int C,
    const int* __restrict__ d_valid_len
) {
    int C2 = C >> 1;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total2 = B * T_b * C2;
    if (idx >= total2) return;
    int r = idx / C2;
    int t = (r >= T_b) ? (r - T_b) : r;
    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(out);
    if (t >= *d_valid_len) {
        o2[idx] = __floats2bfloat162_rn(0.0f, 0.0f);
        return;
    }
    const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(a);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(b);
    float2 av = __bfloat1622float2(a2[idx]);
    float2 bv = __bfloat1622float2(b2[idx]);
    o2[idx] = __floats2bfloat162_rn(av.x + bv.x, av.y + bv.y);
}

/* Batched 1D im2col with exact SConv1d reflect padding (within each batch independently!) */
static __global__ void im2col_1d_reflect_batched_bf16_kernel(
    __nv_bfloat16* __restrict__ col,     /* [B, T_b, K * Cin] */
    const __nv_bfloat16* __restrict__ x, /* [B, T_b, Cin] */
    int B,
    int T_b,
    int Cin,
    int K,
    int dilation,
    const int* __restrict__ d_valid_len
) {
    int Cin2 = Cin >> 1;
    int per_row2 = K * Cin2;
    int total2 = B * T_b * per_row2;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total2) return;

    int c2  = idx % Cin2;
    int tmp = idx / Cin2;
    int k   = tmp % K;
    int row = tmp / K;
    int b   = (row >= T_b) ? 1 : 0;
    int t   = row - b * T_b;

    __nv_bfloat162* col2 = reinterpret_cast<__nv_bfloat162*>(col);
    int valid_T = *d_valid_len;
    if (t >= valid_T) {
        col2[idx] = __floats2bfloat162_rn(0.0f, 0.0f);
        return;
    }

    int pad = ((K - 1) * dilation) >> 1;
    int ti  = t + (k - (K >> 1)) * dilation;

    const __nv_bfloat162* xb2 = reinterpret_cast<const __nv_bfloat162*>(x) + static_cast<size_t>(b) * T_b * Cin2;

    if (valid_T <= 1) {
        if (ti == 0) {
            col2[idx] = xb2[c2];
        } else if (pad > 0) {
            int ext_len = pad + 1;
            if (ti < 0) ti = -ti;
            if (ti >= ext_len) ti = 2 * (ext_len - 1) - ti;
            col2[idx] = (ti == 0) ? xb2[c2] : __floats2bfloat162_rn(0.0f, 0.0f);
        } else {
            col2[idx] = xb2[c2];
        }
        return;
    }

    if (valid_T <= pad) {
        int ext_len = pad + 1;
        if (ti < 0) ti = -ti;
        if (ti >= ext_len) ti = 2 * (ext_len - 1) - ti;
        if (ti < 0 || ti >= valid_T) {
            col2[idx] = __floats2bfloat162_rn(0.0f, 0.0f);
            return;
        }
    } else {
        if (ti < 0) ti = -ti;
        if (ti >= valid_T) ti = 2 * (valid_T - 1) - ti;
    }
    col2[idx] = xb2[static_cast<size_t>(ti) * Cin2 + c2];
}

/* Batched WaveNet gated activation: tanh(x_in[0:C] + g_l[0:C]) * sigmoid(x_in[C:2C] + g_l[C:2C]) */
static __global__ void wavenet_gated_act_batched_bf16_kernel(
    __nv_bfloat16* __restrict__ acts,       /* [B, T_b, C] */
    const __nv_bfloat16* __restrict__ x_in, /* [B, T_b, 2 * C] */
    const __nv_bfloat16* __restrict__ g_l,  /* [2 * C] */
    int B,
    int T_b,
    int C,
    const int* __restrict__ d_valid_len
) {
    int C2 = C >> 1;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total2 = B * T_b * C2;
    if (idx >= total2) return;

    int r  = idx / C2;
    int c2 = idx - r * C2;
    int t  = (r >= T_b) ? (r - T_b) : r;

    __nv_bfloat162* a2 = reinterpret_cast<__nv_bfloat162*>(acts);
    if (t >= *d_valid_len) {
        a2[idx] = __floats2bfloat162_rn(0.0f, 0.0f);
        return;
    }

    const __nv_bfloat162* xin2 = reinterpret_cast<const __nv_bfloat162*>(x_in);
    const __nv_bfloat162* g2   = reinterpret_cast<const __nv_bfloat162*>(g_l);
    size_t row2 = static_cast<size_t>(r) * (2 * C2);

    float2 xa = __bfloat1622float2(xin2[row2 + c2]);
    float2 ga = __bfloat1622float2(g2[c2]);
    float2 xb = __bfloat1622float2(xin2[row2 + C2 + c2]);
    float2 gb = __bfloat1622float2(g2[C2 + c2]);

    float y0 = tanhf(xa.x + ga.x) / (1.0f + expf(-(xb.x + gb.x)));
    float y1 = tanhf(xa.y + ga.y) / (1.0f + expf(-(xb.y + gb.y)));
    a2[idx] = __floats2bfloat162_rn(y0, y1);
}

/* Batched WaveNet residual + skip update for layers 0..n_layers-2 */
static __global__ void wavenet_res_skip_batched_bf16_kernel(
    __nv_bfloat16* __restrict__ wn_x,           /* [B, T_b, C] in-place */
    __nv_bfloat16* __restrict__ wn_out,         /* [B, T_b, C] in-place */
    const __nv_bfloat16* __restrict__ res_skip, /* [B, T_b, 2 * C] */
    int B,
    int T_b,
    int C,
    const int* __restrict__ d_valid_len
) {
    int C2 = C >> 1;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total2 = B * T_b * C2;
    if (idx >= total2) return;

    int r  = idx / C2;
    int c2 = idx - r * C2;
    int t  = (r >= T_b) ? (r - T_b) : r;

    __nv_bfloat162* x2 = reinterpret_cast<__nv_bfloat162*>(wn_x);
    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(wn_out);
    if (t >= *d_valid_len) {
        __nv_bfloat162 z = __floats2bfloat162_rn(0.0f, 0.0f);
        x2[idx] = z;
        o2[idx] = z;
        return;
    }

    const __nv_bfloat162* rs2 = reinterpret_cast<const __nv_bfloat162*>(res_skip);
    size_t row2 = static_cast<size_t>(r) * (2 * C2);

    float2 xv  = __bfloat1622float2(x2[idx]);
    float2 ov  = __bfloat1622float2(o2[idx]);
    float2 res = __bfloat1622float2(rs2[row2 + c2]);
    float2 skp = __bfloat1622float2(rs2[row2 + C2 + c2]);

    x2[idx] = __floats2bfloat162_rn(xv.x + res.x, xv.y + res.y);
    o2[idx] = __floats2bfloat162_rn(ov.x + skp.x, ov.y + skp.y);
}

/* FP32 Euler ODE update with optional CFG combine + exact prompt zeroing:
 *   v = cfg_active ? ((1 + cfg_rate)*v_cond - cfg_rate*v_uncond) : v_cond
 *   x_f32[t, m] = (t >= prompt_len && t < valid_T) ? (x_f32[t, m] + dt * v) : 0.0f */
static __global__ void euler_step_cfg_f32_kernel(
    float* __restrict__ x_f32,               /* [T_b, 80] FP32 */
    const __nv_bfloat16* __restrict__ v_out, /* [B, T_b, 80] BF16 */
    const float* __restrict__ d_t_schedule,
    int step_idx,
    int cfg_active,
    const float* __restrict__ d_cfg_rate,
    int T_b,
    const int* __restrict__ d_valid_len,
    const int* __restrict__ d_prompt_len
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = T_b * kInCh;
    if (idx >= total) return;

    int t  = idx / kInCh;
    int tp = *d_prompt_len;
    int vl = *d_valid_len;
    if (t < tp || t >= vl) {
        x_f32[idx] = 0.0f;
        return;
    }

    float dt = d_t_schedule[step_idx + 1] - d_t_schedule[step_idx];
    float v = __bfloat162float(v_out[idx]);
    if (cfg_active) {
        float vu = __bfloat162float(v_out[static_cast<size_t>(total) + idx]);
        float w  = *d_cfg_rate;
        v = (1.0f + w) * v - w * vu;
    }
    x_f32[idx] = fmaf(dt, v, x_f32[idx]);
}

/* Initialize x_f32[T_b, 80] with Philox Box-Muller Gaussian noise * temp (0 on < T_p or >= valid_T) */
static __global__ void init_gaussian_noise_f32_kernel(
    float* __restrict__ x_f32, /* [T_b, 80] */
    int T_b,
    int prompt_len,
    int valid_len,
    float temperature,
    uint64_t seed
) {
    int pair_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = T_b * kInCh;
    int idx0 = pair_idx * 2;
    if (idx0 >= total) return;

    uint32_t k0 = static_cast<uint32_t>(seed & 0xffffffffull);
    uint32_t k1 = static_cast<uint32_t>(seed >> 32);
    uint4 r = philox4x32_10(static_cast<uint32_t>(pair_idx), 0x53324D4Cu, k0, k1);
    float u1 = u32_to_uniform01(r.x);
    float u2 = u32_to_uniform01(r.y);
    float mag = sqrtf(-2.0f * logf(u1)) * temperature;
    float ang = 6.2831853071795864769f * u2;
    float g0 = mag * cosf(ang);
    float g1 = mag * sinf(ang);

    int t0 = idx0 / kInCh;
    x_f32[idx0] = (t0 >= prompt_len && t0 < valid_len) ? g0 : 0.0f;
    int idx1 = idx0 + 1;
    if (idx1 < total) {
        int t1 = idx1 / kInCh;
        x_f32[idx1] = (t1 >= prompt_len && t1 < valid_len) ? g1 : 0.0f;
    }
}

/* Transpose host-uploaded FP32 [80, T_src] -> FP32 [T_b, 80] with zero-fill outside [t_lo, t_hi) */
static __global__ void transpose_mt_to_tm_f32_kernel(
    const float* __restrict__ src_mt, /* [80, T_src] */
    float* __restrict__ dst_tm,       /* [T_b, 80] */
    int T_src,
    int T_b,
    int t_lo,
    int t_hi,
    float scale
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = T_b * kInCh;
    if (idx >= total) return;
    int t = idx / kInCh;
    int m = idx - t * kInCh;
    if (t >= t_lo && t < t_hi && t < T_src) {
        dst_tm[idx] = src_mt[static_cast<size_t>(m) * T_src + t] * scale;
    } else {
        dst_tm[idx] = 0.0f;
    }
}

/* Transpose host-uploaded FP32 [80, T_p] -> BF16 [T_p, 80] */
static __global__ void transpose_mt_f32_to_tm_bf16_kernel(
    const float* __restrict__ src_mt,   /* [80, T_p] */
    __nv_bfloat16* __restrict__ dst_tm, /* [T_p, 80] */
    int T_p
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = T_p * kInCh;
    if (idx >= total) return;
    int t = idx / kInCh;
    int m = idx - t * kInCh;
    dst_tm[idx] = __float2bfloat16(src_mt[static_cast<size_t>(m) * T_p + t]);
}

/* Extract target slice x_f32[T_p .. T_p + T_gen - 1, 0..79] -> mel_out_mt[80, T_gen] FP32 */
static __global__ void extract_target_mel_f32_kernel(
    const float* __restrict__ x_tm, /* [T_b, 80] */
    float* __restrict__ mel_out_mt, /* [80, T_gen] */
    int T_p,
    int T_gen
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = kInCh * T_gen;
    if (idx >= total) return;
    int m = idx / T_gen;
    int t = idx - m * T_gen;
    mel_out_mt[idx] = x_tm[static_cast<size_t>(T_p + t) * kInCh + m];
}

/* =========================================================================
 * Weight & Graph Cache Structures
 * ========================================================================= */
struct LRConvLayer {
    __nv_bfloat16* conv_w = nullptr; /* [512, 3 * 512] (permuted [Cout, K, Cin]) */
    __nv_bfloat16* conv_b = nullptr; /* [512] */
    __nv_bfloat16* gn_w   = nullptr; /* [512] */
    __nv_bfloat16* gn_b   = nullptr; /* [512] */
};

struct DiTLayer {
    bool has_skip_in = false;
    __nv_bfloat16* skip_in_w        = nullptr; /* [512, 1024] (layers 7..12) */
    __nv_bfloat16* skip_in_b        = nullptr; /* [512] */
    __nv_bfloat16* attn_norm_rms_w  = nullptr; /* [512] */
    __nv_bfloat16* attn_norm_proj_w = nullptr; /* [1024, 512] */
    __nv_bfloat16* attn_norm_proj_b = nullptr; /* [1024] */
    __nv_bfloat16* wqkv_w           = nullptr; /* [1536, 512] */
    __nv_bfloat16* wo_w             = nullptr; /* [512, 512] */
    __nv_bfloat16* ffn_norm_rms_w   = nullptr; /* [512] */
    __nv_bfloat16* ffn_norm_proj_w  = nullptr; /* [1024, 512] */
    __nv_bfloat16* ffn_norm_proj_b  = nullptr; /* [1024] */
    __nv_bfloat16* w1_w             = nullptr; /* [1536, 512] */
    __nv_bfloat16* w3_w             = nullptr; /* [1536, 512] */
    __nv_bfloat16* w2_w             = nullptr; /* [512, 1536] */
};

struct WaveNetLayer {
    __nv_bfloat16* in_w       = nullptr; /* [1024, 5 * 512] (permuted [Cout, K, Cin]) */
    __nv_bfloat16* in_b       = nullptr; /* [1024] */
    __nv_bfloat16* res_skip_w = nullptr; /* [1024, 512] or [512, 512] */
    __nv_bfloat16* res_skip_b = nullptr; /* [1024] or [512] */
    int res_skip_out = 0;
};

struct GraphEntry {
    int T_bucket = 0;
    int n_steps = 0;
    int cfg_active = 0;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    bool valid = false;
};

} /* anonymous namespace */

struct S2MelEngine {
    int max_total_frames = 2560;
    int has_gpt_layer    = 1;
    int enable_cfg       = 1;
    int B_max            = 2;
    bool enable_cuda_graphs = true;

    cudaStream_t stream = nullptr;
    cublasHandle_t cublas = nullptr;
    StaticS2MelArena arena;

    std::string last_error;
    int last_T_gen = 0;

    /* Precomputed FP32 tables */
    float* rope_cos   = nullptr; /* [max_total_frames, 32] */
    float* rope_sin   = nullptr; /* [max_total_frames, 32] */
    float* time_freqs = nullptr; /* [128] */

    /* FVQ + Length Regulator + optional gpt_layer weights */
    __nv_bfloat16* fvq_codebook  = nullptr;
    __nv_bfloat16* fvq_out_w     = nullptr;
    __nv_bfloat16* fvq_out_b     = nullptr;
    __nv_bfloat16* lr_in_proj_w  = nullptr;
    __nv_bfloat16* lr_in_proj_b  = nullptr;
    LRConvLayer    lr_convs[kLrNumConv];
    __nv_bfloat16* lr_final_w    = nullptr;
    __nv_bfloat16* lr_final_b    = nullptr;
    __nv_bfloat16* gpt_layer_w   = nullptr; /* [1024, 1280] if has_gpt_layer */
    __nv_bfloat16* gpt_layer_b   = nullptr; /* [1024] */

    /* DiT I/O weights */
    __nv_bfloat16* cond_proj_w       = nullptr; __nv_bfloat16* cond_proj_b       = nullptr;
    __nv_bfloat16* t1_mlp0_w         = nullptr; __nv_bfloat16* t1_mlp0_b         = nullptr;
    __nv_bfloat16* t1_mlp2_w         = nullptr; __nv_bfloat16* t1_mlp2_b         = nullptr;
    __nv_bfloat16* t2_mlp0_w         = nullptr; __nv_bfloat16* t2_mlp0_b         = nullptr;
    __nv_bfloat16* t2_mlp2_w         = nullptr; __nv_bfloat16* t2_mlp2_b         = nullptr;
    __nv_bfloat16* merge_wx          = nullptr; /* [512, 80] */
    __nv_bfloat16* merge_wp          = nullptr; /* [512, 80] */
    __nv_bfloat16* merge_wc          = nullptr; /* [512, 512] */
    __nv_bfloat16* merge_ws          = nullptr; /* [512, 192] */
    __nv_bfloat16* merge_b           = nullptr; /* [512] */
    __nv_bfloat16* final_norm_rms_w  = nullptr;
    __nv_bfloat16* final_norm_proj_w = nullptr; __nv_bfloat16* final_norm_proj_b = nullptr;
    __nv_bfloat16* skip_linear_w     = nullptr; __nv_bfloat16* skip_linear_b     = nullptr;
    __nv_bfloat16* conv1_w           = nullptr; __nv_bfloat16* conv1_b           = nullptr;
    __nv_bfloat16* res_proj_w        = nullptr; __nv_bfloat16* res_proj_b        = nullptr;
    __nv_bfloat16* adaln_mod_w       = nullptr; __nv_bfloat16* adaln_mod_b       = nullptr;
    __nv_bfloat16* final_linear_w    = nullptr; __nv_bfloat16* final_linear_b    = nullptr;
    __nv_bfloat16* conv2_w           = nullptr; __nv_bfloat16* conv2_b           = nullptr;

    /* 13L DiT & 8L WaveNet weights */
    DiTLayer       layers[kDepth];
    __nv_bfloat16* wn_cond_w = nullptr;
    __nv_bfloat16* wn_cond_b = nullptr;
    WaveNetLayer   wn_layers[kWnLayers];

    /* Fixed-offset runtime scratch pointers (allocated ONCE in arena.scratch) */
    int*           d_valid_len     = nullptr; /* [2]: [0]=valid_T, [1]=prompt_len */
    int*           d_prompt_len    = nullptr;
    float*         d_cfg_rate      = nullptr; /* [1] */
    float*         d_t_schedule    = nullptr; /* [32] */
    float*         d_gn_mean       = nullptr; /* [4] */
    float*         d_gn_inv_std    = nullptr; /* [4] */
    int32_t*       d_codes         = nullptr; /* [T_max] */
    float*         d_style_f32     = nullptr; /* [192] */
    __nv_bfloat16* d_style_bf16    = nullptr; /* [192] */
    __nv_bfloat16* d_style_proj    = nullptr; /* [512] */
    __nv_bfloat16* d_uncond_vec    = nullptr; /* [512] */
    float*         d_staging_f32   = nullptr; /* [80 * T_max] */

    float*         d_x_f32         = nullptr; /* [T_max * 80] */
    __nv_bfloat16* d_x_bf16        = nullptr; /* [T_max * 80] */
    __nv_bfloat16* d_const_in_proj = nullptr; /* [BT_max * 512] */
    __nv_bfloat16* d_v_out         = nullptr; /* [BT_max * 80] */
    float*         d_mel_out_f32   = nullptr; /* [80 * T_max] persistent output */

    /* Hoisted per-step time parameters */
    __nv_bfloat16* d_sin_all       = nullptr; /* [32 * 256] */
    __nv_bfloat16* d_t_tmp         = nullptr; /* [32 * 512] */
    __nv_bfloat16* d_t1_all        = nullptr; /* [32 * 512] */
    __nv_bfloat16* d_t2_all        = nullptr; /* [32 * 512] */
    __nv_bfloat16* d_wn_g_all      = nullptr; /* [32 * 8192] */
    __nv_bfloat16* d_final_ss_all  = nullptr; /* [32 * 1024] */
    __nv_bfloat16* d_adaln_all     = nullptr; /* [27 * 32 * 1024] */

    /* Main DiT / WaveNet / Pre-Euler aliased activation buffers */
    __nv_bfloat16* d_h             = nullptr; /* [BT_max * 512] */
    __nv_bfloat16* d_h_norm        = nullptr; /* [BT_max * 512]  (also wn_out) */
    __nv_bfloat16* d_attn_y        = nullptr; /* [BT_max * 512]  (also wn_x) */
    __nv_bfloat16* d_qkv           = nullptr; /* [BT_max * 1536] (also ff1, wn_acts, lr_im2col) */
    __nv_bfloat16* d_ff3           = nullptr; /* [BT_max * 1536] (also cat_buf, wn_act_in) */
    __nv_bfloat16* d_skips_blob    = nullptr; /* [6 * BT_max * 512] (also wn_im2col, gpt_latent_f32) */

    /* Loaded flags */
    bool     fvq_lr_io_loaded      = false;
    uint32_t lr_conv_loaded_mask   = 0;
    bool     gpt_layer_loaded      = false;
    bool     dit_io_loaded         = false;
    uint32_t dit_layer_loaded_mask = 0;
    bool     wn_cond_loaded        = false;
    uint32_t wn_layer_loaded_mask  = 0;

    /* Bucketed CUDA Graph cache */
    static constexpr int kGraphCacheSize = 24;
    GraphEntry graph_cache[kGraphCacheSize];
    int graph_cache_next = 0;
};

static void set_error(S2MelEngine* eng, const char* msg) {
    if (eng) eng->last_error = msg ? msg : "";
    if (msg && msg[0]) std::fprintf(stderr, "[s2mel_engine] ERROR: %s\n", msg);
}

static size_t calc_weight_bytes(int max_total_frames, int has_gpt_layer) {
    SizeCounter sc;
    sc.add<float>(static_cast<size_t>(max_total_frames) * (kHeadDim / 2)); /* rope_cos */
    sc.add<float>(static_cast<size_t>(max_total_frames) * (kHeadDim / 2)); /* rope_sin */
    sc.add<float>(kTimeFreqDim / 2);                                       /* time_freqs */

    /* FVQ + Length Regulator */
    sc.add<__nv_bfloat16>(static_cast<size_t>(kCbSize) * kCbDim);
    sc.add<__nv_bfloat16>(static_cast<size_t>(kFvqOutDim) * kCbDim);
    sc.add<__nv_bfloat16>(kFvqOutDim);
    sc.add<__nv_bfloat16>(static_cast<size_t>(kCondCh) * kFvqOutDim);
    sc.add<__nv_bfloat16>(kCondCh);
    for (int i = 0; i < kLrNumConv; ++i) {
        sc.add<__nv_bfloat16>(static_cast<size_t>(kCondCh) * 3 * kCondCh);
        sc.add<__nv_bfloat16>(kCondCh);
        sc.add<__nv_bfloat16>(kCondCh);
        sc.add<__nv_bfloat16>(kCondCh);
    }
    sc.add<__nv_bfloat16>(static_cast<size_t>(kCondCh) * kCondCh);
    sc.add<__nv_bfloat16>(kCondCh);

    if (has_gpt_layer) {
        sc.add<__nv_bfloat16>(static_cast<size_t>(kFvqOutDim) * kGptLatentDim);
        sc.add<__nv_bfloat16>(kFvqOutDim);
    }

    /* DiT I/O */
    sc.add<__nv_bfloat16>(static_cast<size_t>(kD) * kCondCh);
    sc.add<__nv_bfloat16>(kD);
    sc.add<__nv_bfloat16>(static_cast<size_t>(kD) * kTimeFreqDim);
    sc.add<__nv_bfloat16>(kD);
    sc.add<__nv_bfloat16>(static_cast<size_t>(kD) * kD);
    sc.add<__nv_bfloat16>(kD);
    sc.add<__nv_bfloat16>(static_cast<size_t>(kWnDim) * kTimeFreqDim);
    sc.add<__nv_bfloat16>(kWnDim);
    sc.add<__nv_bfloat16>(static_cast<size_t>(kWnDim) * kWnDim);
    sc.add<__nv_bfloat16>(kWnDim);
    /* Split cond_x_merge_linear: wx, wp, wc, ws, b */
    sc.add<__nv_bfloat16>(static_cast<size_t>(kD) * kInCh);
    sc.add<__nv_bfloat16>(static_cast<size_t>(kD) * kInCh);
    sc.add<__nv_bfloat16>(static_cast<size_t>(kD) * kCondCh);
    sc.add<__nv_bfloat16>(static_cast<size_t>(kD) * kStyleDim);
    sc.add<__nv_bfloat16>(kD);
    sc.add<__nv_bfloat16>(kD);
    sc.add<__nv_bfloat16>(static_cast<size_t>(2 * kD) * kD);
    sc.add<__nv_bfloat16>(2 * kD);
    sc.add<__nv_bfloat16>(static_cast<size_t>(kD) * (kD + kInCh));
    sc.add<__nv_bfloat16>(kD);
    sc.add<__nv_bfloat16>(static_cast<size_t>(kWnDim) * kD);
    sc.add<__nv_bfloat16>(kWnDim);
    sc.add<__nv_bfloat16>(static_cast<size_t>(kWnDim) * kD);
    sc.add<__nv_bfloat16>(kWnDim);
    sc.add<__nv_bfloat16>(static_cast<size_t>(2 * kWnDim) * kWnDim);
    sc.add<__nv_bfloat16>(2 * kWnDim);
    sc.add<__nv_bfloat16>(static_cast<size_t>(kWnDim) * kWnDim);
    sc.add<__nv_bfloat16>(kWnDim);
    sc.add<__nv_bfloat16>(static_cast<size_t>(kInCh) * kWnDim);
    sc.add<__nv_bfloat16>(kInCh);

    /* 13L DiT */
    for (int i = 0; i < kDepth; ++i) {
        if (i > kHalfDepth) {
            sc.add<__nv_bfloat16>(static_cast<size_t>(kD) * (2 * kD));
            sc.add<__nv_bfloat16>(kD);
        }
        sc.add<__nv_bfloat16>(kD);
        sc.add<__nv_bfloat16>(static_cast<size_t>(2 * kD) * kD);
        sc.add<__nv_bfloat16>(2 * kD);
        sc.add<__nv_bfloat16>(static_cast<size_t>(3 * kD) * kD);
        sc.add<__nv_bfloat16>(static_cast<size_t>(kD) * kD);
        sc.add<__nv_bfloat16>(kD);
        sc.add<__nv_bfloat16>(static_cast<size_t>(2 * kD) * kD);
        sc.add<__nv_bfloat16>(2 * kD);
        sc.add<__nv_bfloat16>(static_cast<size_t>(kFfnDim) * kD);
        sc.add<__nv_bfloat16>(static_cast<size_t>(kFfnDim) * kD);
        sc.add<__nv_bfloat16>(static_cast<size_t>(kD) * kFfnDim);
    }

    /* 8L WaveNet */
    sc.add<__nv_bfloat16>(static_cast<size_t>(kWnCondOut) * kWnDim);
    sc.add<__nv_bfloat16>(kWnCondOut);
    for (int i = 0; i < kWnLayers; ++i) {
        sc.add<__nv_bfloat16>(static_cast<size_t>(2 * kWnDim) * kWnKernel * kWnDim);
        sc.add<__nv_bfloat16>(2 * kWnDim);
        int rs_out = (i < kWnLayers - 1) ? (2 * kWnDim) : kWnDim;
        sc.add<__nv_bfloat16>(static_cast<size_t>(rs_out) * kWnDim);
        sc.add<__nv_bfloat16>(rs_out);
    }
    return sc.bytes;
}

static size_t calc_scratch_bytes(int max_total_frames, int B_max) {
    size_t T  = static_cast<size_t>(max_total_frames);
    size_t BT = static_cast<size_t>(B_max) * T;

    SizeCounter sc;
    sc.add<int>(2);
    sc.add<float>(1);
    sc.add<float>(kMaxSteps);
    sc.add<float>(4);
    sc.add<float>(4);
    sc.add<int32_t>(T);
    sc.add<float>(kStyleDim);
    sc.add<__nv_bfloat16>(kStyleDim);
    sc.add<__nv_bfloat16>(kD);
    sc.add<__nv_bfloat16>(kD);
    sc.add<float>(T * kInCh);

    sc.add<float>(T * kInCh);
    sc.add<__nv_bfloat16>(T * kInCh);
    sc.add<__nv_bfloat16>(BT * kD);
    sc.add<__nv_bfloat16>(BT * kInCh);
    sc.add<float>(T * kInCh);

    sc.add<__nv_bfloat16>(static_cast<size_t>(kMaxSteps) * kTimeFreqDim);
    sc.add<__nv_bfloat16>(static_cast<size_t>(kMaxSteps) * kD);
    sc.add<__nv_bfloat16>(static_cast<size_t>(kMaxSteps) * kD);
    sc.add<__nv_bfloat16>(static_cast<size_t>(kMaxSteps) * kWnDim);
    sc.add<__nv_bfloat16>(static_cast<size_t>(kMaxSteps) * kWnCondOut);
    sc.add<__nv_bfloat16>(static_cast<size_t>(kMaxSteps) * (2 * kWnDim));
    sc.add<__nv_bfloat16>(static_cast<size_t>(kNumAdaLN) * kMaxSteps * (2 * kD));

    sc.add<__nv_bfloat16>(BT * kD);
    sc.add<__nv_bfloat16>(BT * kD);
    sc.add<__nv_bfloat16>(BT * kD);
    sc.add<__nv_bfloat16>(BT * kFfnDim);
    sc.add<__nv_bfloat16>(BT * kFfnDim);
    sc.add<__nv_bfloat16>(static_cast<size_t>(kHalfDepth) * BT * kD);
    return sc.bytes;
}

static void invalidate_graphs(S2MelEngine* eng) {
    if (!eng) return;
    for (int i = 0; i < S2MelEngine::kGraphCacheSize; ++i) {
        if (eng->graph_cache[i].valid) {
            if (eng->graph_cache[i].exec)  cudaGraphExecDestroy(eng->graph_cache[i].exec);
            if (eng->graph_cache[i].graph) cudaGraphDestroy(eng->graph_cache[i].graph);
            eng->graph_cache[i] = GraphEntry{};
        }
    }
    eng->graph_cache_next = 0;
}

static inline int copy_bf16(__nv_bfloat16* dst, const uint16_t* src, size_t elems, int is_device) {
    cudaMemcpyKind kind = is_device ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice;
    return (cudaMemcpy(dst, src, elems * sizeof(uint16_t), kind) == cudaSuccess)
               ? S2MEL_OK
               : S2MEL_ERR_CUDA;
}

static int pick_bucket(int T_total, int max_total_frames) {
    for (int i = 0; i < kNumBuckets; ++i) {
        if (kBuckets[i] >= T_total && kBuckets[i] <= max_total_frames) {
            return kBuckets[i];
        }
    }
    return std::min(max_total_frames, ((T_total + 63) & ~63));
}

/* =========================================================================
 * Internal Execution: InterpolateRegulator on [T_in, 1024] BF16 -> [T_out, 512] BF16
 * ========================================================================= */
static int run_length_regulator(
    const S2MelEngine* eng,
    const __nv_bfloat16* emb_1024, /* [T_in, 1024] */
    int T_in,
    int T_out,
    __nv_bfloat16* out_cond,       /* [T_out, 512] */
    __nv_bfloat16* emb_512,        /* [T_in, 512] */
    __nv_bfloat16* im2col_buf,     /* [T_out, 3 * 512] */
    __nv_bfloat16* tmp_buf         /* [T_out, 512] */
) {
    cudaStream_t st = eng->stream;

    /* 1. content_in_proj: Linear(1024 -> 512) */
    if (cublas_linear_bf16(eng->cublas, T_in, kCondCh, kFvqOutDim,
                           emb_1024, eng->lr_in_proj_w, emb_512, eng->lr_in_proj_b, st) != CUBLAS_STATUS_SUCCESS) {
        return S2MEL_ERR_CUBLAS;
    }

    /* 2. Nearest-neighbor interpolate [T_in, 512] -> [T_out, 512] */
    int tot = T_out * kCondCh;
    nearest_interp_1d_bf16_kernel<<<(tot + 255) / 256, 256, 0, st>>>(
        emb_512, out_cond, T_in, T_out, kCondCh);

    /* 3. 4x (Conv1d(512, 512, k=3, pad=1) -> GroupNorm(1, 512, eps=1e-5) -> Mish) */
    __nv_bfloat16* cur = out_cond;
    __nv_bfloat16* nxt = tmp_buf;
    for (int li = 0; li < kLrNumConv; ++li) {
        const auto& cl = eng->lr_convs[li];
        int im_tot = T_out * 3 * kCondCh;
        im2col_1d_zero_bf16_kernel<<<(im_tot + 255) / 256, 256, 0, st>>>(
            im2col_buf, cur, T_out, kCondCh, 3);
        if (cublas_linear_bf16(eng->cublas, T_out, kCondCh, 3 * kCondCh,
                               im2col_buf, cl.conv_w, nxt, cl.conv_b, st) != CUBLAS_STATUS_SUCCESS) {
            return S2MEL_ERR_CUBLAS;
        }
        groupnorm_stats_bf16_kernel<<<kLrGroups, 256, 0, st>>>(
            nxt, eng->d_gn_mean, eng->d_gn_inv_std, T_out, kCondCh, kLrGroups, kNormEps);
        groupnorm_mish_apply_bf16_kernel<<<(tot + 255) / 256, 256, 0, st>>>(
            cur, nxt, eng->d_gn_mean, eng->d_gn_inv_std, cl.gn_w, cl.gn_b, T_out, kCondCh, kLrGroups);
    }

    /* 4. Final Conv1d(512, 512, k=1) */
    if (cublas_linear_bf16(eng->cublas, T_out, kCondCh, kCondCh,
                           cur, eng->lr_final_w, nxt, eng->lr_final_b, st) != CUBLAS_STATUS_SUCCESS) {
        return S2MEL_ERR_CUBLAS;
    }
    if (nxt != out_cond) {
        cudaMemcpyAsync(out_cond, nxt, static_cast<size_t>(tot) * sizeof(__nv_bfloat16),
                        cudaMemcpyDeviceToDevice, st);
    }
    return S2MEL_OK;
}

/* =========================================================================
 * Hoisted Pre-Euler Time Projections (ALL n_steps in batched GEMMs!)
 * ========================================================================= */
static int precompute_time_params(const S2MelEngine* eng, int n_steps) {
    cudaStream_t st = eng->stream;

    /* 1. Sinusoidal embeddings [n_steps, 256] (FP32 trig) */
    int half_tot = n_steps * (kTimeFreqDim / 2);
    timestep_sinusoid_batch_bf16_kernel<<<(half_tot + 127) / 128, 128, 0, st>>>(
        eng->d_t_schedule, eng->time_freqs, eng->d_sin_all, n_steps);

    /* 2. t1_all = t_embedder(t_steps) [n_steps, 512] */
    if (cublas_linear_bf16(eng->cublas, n_steps, kD, kTimeFreqDim,
                           eng->d_sin_all, eng->t1_mlp0_w, eng->d_t_tmp, eng->t1_mlp0_b, st) != CUBLAS_STATUS_SUCCESS)
        return S2MEL_ERR_CUBLAS;
    silu_bf16_kernel<<<(n_steps * kD + 255) / 256, 256, 0, st>>>(eng->d_t_tmp, eng->d_t_tmp, n_steps * kD);
    if (cublas_linear_bf16(eng->cublas, n_steps, kD, kD,
                           eng->d_t_tmp, eng->t1_mlp2_w, eng->d_t1_all, eng->t1_mlp2_b, st) != CUBLAS_STATUS_SUCCESS)
        return S2MEL_ERR_CUBLAS;

    /* 3. t2_all = t_embedder2(t_steps) [n_steps, 512] -> wn_g_all [n_steps, 8192] */
    if (cublas_linear_bf16(eng->cublas, n_steps, kWnDim, kTimeFreqDim,
                           eng->d_sin_all, eng->t2_mlp0_w, eng->d_t_tmp, eng->t2_mlp0_b, st) != CUBLAS_STATUS_SUCCESS)
        return S2MEL_ERR_CUBLAS;
    silu_bf16_kernel<<<(n_steps * kWnDim + 255) / 256, 256, 0, st>>>(eng->d_t_tmp, eng->d_t_tmp, n_steps * kWnDim);
    if (cublas_linear_bf16(eng->cublas, n_steps, kWnDim, kWnDim,
                           eng->d_t_tmp, eng->t2_mlp2_w, eng->d_t2_all, eng->t2_mlp2_b, st) != CUBLAS_STATUS_SUCCESS)
        return S2MEL_ERR_CUBLAS;
    if (cublas_linear_bf16(eng->cublas, n_steps, kWnCondOut, kWnDim,
                           eng->d_t2_all, eng->wn_cond_w, eng->d_wn_g_all, eng->wn_cond_b, st) != CUBLAS_STATUS_SUCCESS)
        return S2MEL_ERR_CUBLAS;

    /* 4. final_ss_all = adaLN_mod(SiLU(t1_all)) [n_steps, 1024] */
    silu_bf16_kernel<<<(n_steps * kD + 255) / 256, 256, 0, st>>>(eng->d_t_tmp, eng->d_t1_all, n_steps * kD);
    if (cublas_linear_bf16(eng->cublas, n_steps, 2 * kWnDim, kD,
                           eng->d_t_tmp, eng->adaln_mod_w, eng->d_final_ss_all, eng->adaln_mod_b, st) != CUBLAS_STATUS_SUCCESS)
        return S2MEL_ERR_CUBLAS;

    /* 5. All 27 AdaptiveLayerNorm projections: adaln_all[slot * n_steps + step, 1024] */
    size_t slot_stride = static_cast<size_t>(n_steps) * (2 * kD);
    for (int li = 0; li < kDepth; ++li) {
        const auto& l = eng->layers[li];
        __nv_bfloat16* dst_attn = eng->d_adaln_all + static_cast<size_t>(2 * li) * slot_stride;
        __nv_bfloat16* dst_ffn  = eng->d_adaln_all + static_cast<size_t>(2 * li + 1) * slot_stride;
        if (cublas_linear_bf16(eng->cublas, n_steps, 2 * kD, kD,
                               eng->d_t1_all, l.attn_norm_proj_w, dst_attn, l.attn_norm_proj_b, st) != CUBLAS_STATUS_SUCCESS)
            return S2MEL_ERR_CUBLAS;
        if (cublas_linear_bf16(eng->cublas, n_steps, 2 * kD, kD,
                               eng->d_t1_all, l.ffn_norm_proj_w, dst_ffn, l.ffn_norm_proj_b, st) != CUBLAS_STATUS_SUCCESS)
            return S2MEL_ERR_CUBLAS;
    }
    __nv_bfloat16* dst_final = eng->d_adaln_all + static_cast<size_t>(2 * kDepth) * slot_stride;
    if (cublas_linear_bf16(eng->cublas, n_steps, 2 * kD, kD,
                           eng->d_t1_all, eng->final_norm_proj_w, dst_final, eng->final_norm_proj_b, st) != CUBLAS_STATUS_SUCCESS)
        return S2MEL_ERR_CUBLAS;

    return S2MEL_OK;
}

/* =========================================================================
 * Core Euler Loop (CUDA-Graph Capturable, Batched B=1 or B=2 CFG!)
 * Uses precomputed const_in_proj + precomputed adaln_all/wn_g_all/final_ss_all.
 * ========================================================================= */
static int run_dit_euler_loop(
    const S2MelEngine* eng,
    int T_b,
    int n_steps,
    int cfg_active
) {
    cudaStream_t st = eng->stream;
    int B  = cfg_active ? 2 : 1;
    int BT = B * T_b;

    int total_btd  = BT * kD;
    int total_btd2 = total_btd >> 1;
    int total_tin  = T_b * kInCh;
    size_t adaln_slot_stride = static_cast<size_t>(n_steps) * (2 * kD);

    __nv_bfloat16* wn_x      = eng->d_attn_y;
    __nv_bfloat16* wn_out    = eng->d_h_norm;
    __nv_bfloat16* wn_im2col = eng->d_skips_blob;
    __nv_bfloat16* wn_act_in = eng->d_ff3;
    __nv_bfloat16* wn_acts   = eng->d_qkv;

    for (int step = 0; step < n_steps; ++step) {
        /* 1. Cast FP32 x -> BF16 x, project ONCE (B=1) via W_x, broadcast-add hoisted const_in_proj[B] */
        f32_to_bf16_kernel<<<(total_tin + 255) / 256, 256, 0, st>>>(eng->d_x_f32, eng->d_x_bf16, total_tin);
        if (cublas_linear_bf16(eng->cublas, T_b, kD, kInCh,
                               eng->d_x_bf16, eng->merge_wx, eng->d_h_norm, nullptr, st) != CUBLAS_STATUS_SUCCESS)
            return S2MEL_ERR_CUBLAS;
        broadcast_add_const_proj_bf16_kernel<<<(total_btd2 + 255) / 256, 256, 0, st>>>(
            eng->d_h_norm, eng->d_const_in_proj, eng->d_h, B, T_b, eng->d_valid_len);

        /* 2. 13L UViT-DiT Transformer (batched BT = B * T_b!) */
        for (int li = 0; li < kDepth; ++li) {
            const auto& layer = eng->layers[li];
            if (layer.has_skip_in) {
                int src_idx = kDepth - 1 - li;
                const __nv_bfloat16* skip_src = eng->d_skips_blob + static_cast<size_t>(src_idx) * total_btd;
                int tot_cat = BT * (2 * kD);
                concat_lastdim_bf16_kernel<<<(tot_cat + 255) / 256, 256, 0, st>>>(
                    eng->d_h, skip_src, eng->d_ff3, BT, kD, kD);
                if (cublas_linear_bf16(eng->cublas, BT, kD, 2 * kD,
                                       eng->d_ff3, layer.skip_in_w, eng->d_h, layer.skip_in_b, st) != CUBLAS_STATUS_SUCCESS)
                    return S2MEL_ERR_CUBLAS;
            }

            /* Attention block (uses hoisted AdaLN weight_bias!) */
            const __nv_bfloat16* attn_wb = eng->d_adaln_all +
                static_cast<size_t>(2 * li) * adaln_slot_stride + static_cast<size_t>(step) * (2 * kD);
            adaptive_rmsnorm_bf16_kernel<<<BT, 256, 0, st>>>(
                eng->d_h_norm, eng->d_h, layer.attn_norm_rms_w, attn_wb, BT, kD, kNormEps);

            if (cublas_linear_bf16(eng->cublas, BT, 3 * kD, kD,
                                   eng->d_h_norm, layer.wqkv_w, eng->d_qkv, nullptr, st) != CUBLAS_STATUS_SUCCESS)
                return S2MEL_ERR_CUBLAS;

            {
                int pairs = B * T_b * 2 * kNumHeads * 32;
                apply_rope_qkv_batched_bf16_kernel<<<(pairs + 255) / 256, 256, 0, st>>>(
                    eng->d_qkv, eng->rope_cos, eng->rope_sin, B, T_b, kNumHeads);
            }
            {
                dim3 grid(kNumHeads, (T_b + 63) / 64, B);
                flash_attn2_bidir_bf16_tc_kernel<<<grid, 128, 0, st>>>(
                    eng->d_qkv, eng->d_attn_y, T_b, kNumHeads, eng->d_valid_len);
            }
            if (cublas_linear_bf16(eng->cublas, BT, kD, kD,
                                   eng->d_attn_y, layer.wo_w, eng->d_h_norm, nullptr, st) != CUBLAS_STATUS_SUCCESS)
                return S2MEL_ERR_CUBLAS;
            add_residual_bf16_kernel<<<(total_btd2 + 255) / 256, 256, 0, st>>>(
                eng->d_h, eng->d_h, eng->d_h_norm, total_btd);

            /* SwiGLU FFN block (reuses d_qkv as ff1!) */
            const __nv_bfloat16* ffn_wb = eng->d_adaln_all +
                static_cast<size_t>(2 * li + 1) * adaln_slot_stride + static_cast<size_t>(step) * (2 * kD);
            adaptive_rmsnorm_bf16_kernel<<<BT, 256, 0, st>>>(
                eng->d_h_norm, eng->d_h, layer.ffn_norm_rms_w, ffn_wb, BT, kD, kNormEps);

            if (cublas_linear_bf16(eng->cublas, BT, kFfnDim, kD,
                                   eng->d_h_norm, layer.w1_w, eng->d_qkv, nullptr, st) != CUBLAS_STATUS_SUCCESS)
                return S2MEL_ERR_CUBLAS;
            if (cublas_linear_bf16(eng->cublas, BT, kFfnDim, kD,
                                   eng->d_h_norm, layer.w3_w, eng->d_ff3, nullptr, st) != CUBLAS_STATUS_SUCCESS)
                return S2MEL_ERR_CUBLAS;
            {
                int tot_ff  = BT * kFfnDim;
                int tot_ff2 = tot_ff >> 1;
                swiglu_bf16_kernel<<<(tot_ff2 + 255) / 256, 256, 0, st>>>(eng->d_qkv, eng->d_qkv, eng->d_ff3, tot_ff);
            }
            if (cublas_linear_bf16(eng->cublas, BT, kD, kFfnDim,
                                   eng->d_qkv, layer.w2_w, eng->d_h_norm, nullptr, st) != CUBLAS_STATUS_SUCCESS)
                return S2MEL_ERR_CUBLAS;
            add_residual_mask_batched_bf16_kernel<<<(total_btd2 + 255) / 256, 256, 0, st>>>(
                eng->d_h, eng->d_h, eng->d_h_norm, B, T_b, kD, eng->d_valid_len);

            if (li < kHalfDepth) {
                __nv_bfloat16* skip_dst = eng->d_skips_blob + static_cast<size_t>(li) * total_btd;
                cudaMemcpyAsync(skip_dst, eng->d_h, static_cast<size_t>(total_btd) * sizeof(__nv_bfloat16),
                                cudaMemcpyDeviceToDevice, st);
            }
        }

        /* 3. Final Transformer AdaptiveLayerNorm(RMSNorm) */
        {
            const __nv_bfloat16* final_wb = eng->d_adaln_all +
                static_cast<size_t>(2 * kDepth) * adaln_slot_stride + static_cast<size_t>(step) * (2 * kD);
            adaptive_rmsnorm_bf16_kernel<<<BT, 256, 0, st>>>(
                eng->d_h, eng->d_h, eng->final_norm_rms_w, final_wb, BT, kD, kNormEps);
        }

        /* 4. Long skip connection: h_res = skip_linear(cat([h, x], -1)) */
        {
            int tot_ls = BT * (kD + kInCh);
            concat_h_x_batched_bf16_kernel<<<(tot_ls + 255) / 256, 256, 0, st>>>(
                eng->d_h, eng->d_x_bf16, eng->d_ff3, B, T_b);
            if (cublas_linear_bf16(eng->cublas, BT, kD, kD + kInCh,
                                   eng->d_ff3, eng->skip_linear_w, eng->d_h, eng->skip_linear_b, st) != CUBLAS_STATUS_SUCCESS)
                return S2MEL_ERR_CUBLAS;
            mask_valid_rows_batched_bf16_kernel<<<(total_btd2 + 255) / 256, 256, 0, st>>>(
                eng->d_h, B, T_b, kD, eng->d_valid_len);
        }

        /* 5. 8L WaveNet post-net (uses hoisted wn_g_all[step]!) */
        if (cublas_linear_bf16(eng->cublas, BT, kWnDim, kD,
                               eng->d_h, eng->conv1_w, wn_x, eng->conv1_b, st) != CUBLAS_STATUS_SUCCESS)
            return S2MEL_ERR_CUBLAS;
        mask_valid_rows_batched_bf16_kernel<<<(total_btd2 + 255) / 256, 256, 0, st>>>(
            wn_x, B, T_b, kWnDim, eng->d_valid_len);
        cudaMemsetAsync(wn_out, 0, static_cast<size_t>(BT) * kWnDim * sizeof(__nv_bfloat16), st);

        const __nv_bfloat16* wn_g_step = eng->d_wn_g_all + static_cast<size_t>(step) * kWnCondOut;
        int dilation = 1;
        for (int wi = 0; wi < kWnLayers; ++wi) {
            const auto& wl = eng->wn_layers[wi];
            int im_tot2 = BT * kWnKernel * (kWnDim >> 1);
            im2col_1d_reflect_batched_bf16_kernel<<<(im_tot2 + 255) / 256, 256, 0, st>>>(
                wn_im2col, wn_x, B, T_b, kWnDim, kWnKernel, dilation, eng->d_valid_len);
            if (cublas_linear_bf16(eng->cublas, BT, 2 * kWnDim, kWnKernel * kWnDim,
                                   wn_im2col, wl.in_w, wn_act_in, wl.in_b, st) != CUBLAS_STATUS_SUCCESS)
                return S2MEL_ERR_CUBLAS;

            const __nv_bfloat16* g_l = wn_g_step + static_cast<size_t>(wi) * (2 * kWnDim);
            wavenet_gated_act_batched_bf16_kernel<<<(total_btd2 + 255) / 256, 256, 0, st>>>(
                wn_acts, wn_act_in, g_l, B, T_b, kWnDim, eng->d_valid_len);

            if (cublas_linear_bf16(eng->cublas, BT, wl.res_skip_out, kWnDim,
                                   wn_acts, wl.res_skip_w, wn_act_in, wl.res_skip_b, st) != CUBLAS_STATUS_SUCCESS)
                return S2MEL_ERR_CUBLAS;

            if (wi < kWnLayers - 1) {
                wavenet_res_skip_batched_bf16_kernel<<<(total_btd2 + 255) / 256, 256, 0, st>>>(
                    wn_x, wn_out, wn_act_in, B, T_b, kWnDim, eng->d_valid_len);
            } else {
                add_residual_mask_batched_bf16_kernel<<<(total_btd2 + 255) / 256, 256, 0, st>>>(
                    wn_out, wn_out, wn_act_in, B, T_b, kWnDim, eng->d_valid_len);
            }
            dilation *= kWnDilation;
        }

        /* Long residual from DiT output: res_projection(h_res) + wn_out */
        if (cublas_linear_bf16(eng->cublas, BT, kWnDim, kD,
                               eng->d_h, eng->res_proj_w, wn_x, eng->res_proj_b, st) != CUBLAS_STATUS_SUCCESS)
            return S2MEL_ERR_CUBLAS;
        add_residual_mask_batched_bf16_kernel<<<(total_btd2 + 255) / 256, 256, 0, st>>>(
            eng->d_h, wn_out, wn_x, B, T_b, kWnDim, eng->d_valid_len);

        /* 6. FinalLayer(x, t1) (uses hoisted final_ss_all[step]!) + conv2(512 -> 80) */
        const __nv_bfloat16* final_ss = eng->d_final_ss_all + static_cast<size_t>(step) * (2 * kWnDim);
        adaln_final_bf16_kernel<<<BT, 256, 0, st>>>(
            eng->d_h, eng->d_h, final_ss, BT, kWnDim, kFinalNormEps);
        if (cublas_linear_bf16(eng->cublas, BT, kWnDim, kWnDim,
                               eng->d_h, eng->final_linear_w, eng->d_h_norm, eng->final_linear_b, st) != CUBLAS_STATUS_SUCCESS)
            return S2MEL_ERR_CUBLAS;
        if (cublas_linear_bf16(eng->cublas, BT, kInCh, kWnDim,
                               eng->d_h_norm, eng->conv2_w, eng->d_v_out, eng->conv2_b, st) != CUBLAS_STATUS_SUCCESS)
            return S2MEL_ERR_CUBLAS;

        /* 7. FP32 Euler ODE update (+ CFG combine when cfg_active==1, zeroed < prompt_len & >= valid_T) */
        euler_step_cfg_f32_kernel<<<(total_tin + 255) / 256, 256, 0, st>>>(
            eng->d_x_f32, eng->d_v_out, eng->d_t_schedule, step,
            cfg_active, eng->d_cfg_rate, T_b, eng->d_valid_len, eng->d_prompt_len);
    }

    return S2MEL_OK;
}

/* =========================================================================
 * Public C ABI Implementation
 * ========================================================================= */
static int partition_scratch(S2MelEngine* eng, int max_total_frames) {
    SubArena& sa = eng->arena.scratch;
    sa.reset();
    size_t T  = static_cast<size_t>(max_total_frames);
    size_t BT = static_cast<size_t>(eng->B_max) * T;

    eng->d_valid_len     = sa.alloc<int>(2);
    eng->d_prompt_len    = eng->d_valid_len ? (eng->d_valid_len + 1) : nullptr;
    eng->d_cfg_rate      = sa.alloc<float>(1);
    eng->d_t_schedule    = sa.alloc<float>(kMaxSteps);
    eng->d_gn_mean       = sa.alloc<float>(4);
    eng->d_gn_inv_std    = sa.alloc<float>(4);
    eng->d_codes         = sa.alloc<int32_t>(T);
    eng->d_style_f32     = sa.alloc<float>(kStyleDim);
    eng->d_style_bf16    = sa.alloc<__nv_bfloat16>(kStyleDim);
    eng->d_style_proj    = sa.alloc<__nv_bfloat16>(kD);
    eng->d_uncond_vec    = sa.alloc<__nv_bfloat16>(kD);
    eng->d_staging_f32   = sa.alloc<float>(T * kInCh);

    eng->d_x_f32         = sa.alloc<float>(T * kInCh);
    eng->d_x_bf16        = sa.alloc<__nv_bfloat16>(T * kInCh);
    eng->d_const_in_proj = sa.alloc<__nv_bfloat16>(BT * kD);
    eng->d_v_out         = sa.alloc<__nv_bfloat16>(BT * kInCh);
    eng->d_mel_out_f32   = sa.alloc<float>(T * kInCh);

    eng->d_sin_all       = sa.alloc<__nv_bfloat16>(static_cast<size_t>(kMaxSteps) * kTimeFreqDim);
    eng->d_t_tmp         = sa.alloc<__nv_bfloat16>(static_cast<size_t>(kMaxSteps) * kD);
    eng->d_t1_all        = sa.alloc<__nv_bfloat16>(static_cast<size_t>(kMaxSteps) * kD);
    eng->d_t2_all        = sa.alloc<__nv_bfloat16>(static_cast<size_t>(kMaxSteps) * kWnDim);
    eng->d_wn_g_all      = sa.alloc<__nv_bfloat16>(static_cast<size_t>(kMaxSteps) * kWnCondOut);
    eng->d_final_ss_all  = sa.alloc<__nv_bfloat16>(static_cast<size_t>(kMaxSteps) * (2 * kWnDim));
    eng->d_adaln_all     = sa.alloc<__nv_bfloat16>(static_cast<size_t>(kNumAdaLN) * kMaxSteps * (2 * kD));

    eng->d_h             = sa.alloc<__nv_bfloat16>(BT * kD);
    eng->d_h_norm        = sa.alloc<__nv_bfloat16>(BT * kD);
    eng->d_attn_y        = sa.alloc<__nv_bfloat16>(BT * kD);
    eng->d_qkv           = sa.alloc<__nv_bfloat16>(BT * kFfnDim);
    eng->d_ff3           = sa.alloc<__nv_bfloat16>(BT * kFfnDim);
    eng->d_skips_blob    = sa.alloc<__nv_bfloat16>(static_cast<size_t>(kHalfDepth) * BT * kD);

    return eng->d_skips_blob ? S2MEL_OK : S2MEL_ERR_OOM_ARENA;
}

static int ensure_scratch_capacity(S2MelEngine* eng, int needed_frames) {
    if (needed_frames <= eng->max_total_frames) return S2MEL_OK;
    if (needed_frames > kMaxRopeFrames) {
        set_error(eng, "Requested frames exceed absolute limit (16384)");
        return S2MEL_ERR_INVALID_ARG;
    }
    int new_max = ((needed_frames + 511) / 512) * 512;
    if (new_max > kMaxRopeFrames) new_max = kMaxRopeFrames;

    cudaStreamSynchronize(eng->stream);
    invalidate_graphs(eng);
    size_t new_s_bytes = calc_scratch_bytes(new_max, eng->B_max);
    cudaError_t err = eng->arena.reallocate_scratch(new_s_bytes);
    if (err != cudaSuccess) {
        set_error(eng, "Auto-grow scratch cudaMalloc failed");
        return S2MEL_ERR_OOM_ARENA;
    }
    if (partition_scratch(eng, new_max) != S2MEL_OK) {
        set_error(eng, "Auto-grow scratch partition failed");
        return S2MEL_ERR_OOM_ARENA;
    }
    eng->max_total_frames = new_max;
    std::fprintf(stderr, "[s2mel_engine] Auto-grew scratch arena to max_total_frames=%d (total=%.1f MiB)\n",
                 new_max, static_cast<double>(eng->arena.total_bytes) / (1024.0 * 1024.0));
    return S2MEL_OK;
}

extern "C" {

__attribute__((visibility("default")))
S2MelEngine* s2mel_engine_create(int max_total_frames, int has_gpt_layer, int enable_cfg) {
    if (max_total_frames <= 0 || max_total_frames > kMaxRopeFrames) {
        std::fprintf(stderr, "[s2mel_engine] Invalid max_total_frames=%d\n", max_total_frames);
        return nullptr;
    }

    S2MelEngine* eng = new S2MelEngine();
    eng->max_total_frames = max_total_frames;
    eng->has_gpt_layer    = has_gpt_layer ? 1 : 0;
    eng->enable_cfg       = enable_cfg ? 1 : 0;
    eng->B_max            = eng->enable_cfg ? 2 : 1;

    if (cudaStreamCreateWithFlags(&eng->stream, cudaStreamNonBlocking) != cudaSuccess) {
        set_error(eng, "cudaStreamCreateWithFlags failed");
        delete eng;
        return nullptr;
    }
    if (cublasCreate(&eng->cublas) != CUBLAS_STATUS_SUCCESS) {
        set_error(eng, "cublasCreate failed");
        cudaStreamDestroy(eng->stream);
        delete eng;
        return nullptr;
    }
    cublasSetStream(eng->cublas, eng->stream);

    size_t w_bytes = calc_weight_bytes(kMaxRopeFrames, eng->has_gpt_layer);
    size_t s_bytes = calc_scratch_bytes(max_total_frames, eng->B_max);
    cudaError_t err = eng->arena.allocate(w_bytes, s_bytes, kCublasWorkspaceBytes);
    if (err != cudaSuccess) {
        std::fprintf(stderr, "[s2mel_engine] Arena cudaMalloc failed (%zu B): %s\n",
                     w_bytes + s_bytes + kCublasWorkspaceBytes, cudaGetErrorString(err));
        cublasDestroy(eng->cublas);
        cudaStreamDestroy(eng->stream);
        delete eng;
        return nullptr;
    }
    cublasSetWorkspace(eng->cublas, eng->arena.cublas_workspace, eng->arena.cublas_ws_bytes);

    /* ---- Partition Weight Arena (precompute RoPE up to kMaxRopeFrames=16384 for zero-cost auto-grow) ---- */
    SubArena& wa = eng->arena.weights;
    int rope_half = kHeadDim / 2;
    eng->rope_cos   = wa.alloc<float>(static_cast<size_t>(kMaxRopeFrames) * rope_half);
    eng->rope_sin   = wa.alloc<float>(static_cast<size_t>(kMaxRopeFrames) * rope_half);
    eng->time_freqs = wa.alloc<float>(kTimeFreqDim / 2);

    /* Precompute FP32 RoPE cos/sin & TimestepEmbedder freqs */
    {
        std::vector<float> h_cos(static_cast<size_t>(kMaxRopeFrames) * rope_half);
        std::vector<float> h_sin(static_cast<size_t>(kMaxRopeFrames) * rope_half);
        std::vector<float> inv_freq(rope_half);
        for (int i = 0; i < rope_half; ++i) {
            inv_freq[i] = 1.0f / powf(kRopeBase, static_cast<float>(2 * i) / static_cast<float>(kHeadDim));
        }
        for (int t = 0; t < kMaxRopeFrames; ++t) {
            for (int i = 0; i < rope_half; ++i) {
                float ang = static_cast<float>(t) * inv_freq[i];
                h_cos[static_cast<size_t>(t) * rope_half + i] = cosf(ang);
                h_sin[static_cast<size_t>(t) * rope_half + i] = sinf(ang);
            }
        }
        cudaMemcpy(eng->rope_cos, h_cos.data(), h_cos.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(eng->rope_sin, h_sin.data(), h_sin.size() * sizeof(float), cudaMemcpyHostToDevice);

        int half_tf = kTimeFreqDim / 2;
        std::vector<float> h_tf(half_tf);
        float log_mp = logf(10000.0f);
        for (int i = 0; i < half_tf; ++i) {
            h_tf[i] = expf(-log_mp * static_cast<float>(i) / static_cast<float>(half_tf));
        }
        cudaMemcpy(eng->time_freqs, h_tf.data(), h_tf.size() * sizeof(float), cudaMemcpyHostToDevice);
    }

    /* FVQ + Length Regulator + optional gpt_layer */
    eng->fvq_codebook = wa.alloc<__nv_bfloat16>(static_cast<size_t>(kCbSize) * kCbDim);
    eng->fvq_out_w    = wa.alloc<__nv_bfloat16>(static_cast<size_t>(kFvqOutDim) * kCbDim);
    eng->fvq_out_b    = wa.alloc<__nv_bfloat16>(kFvqOutDim);
    eng->lr_in_proj_w = wa.alloc<__nv_bfloat16>(static_cast<size_t>(kCondCh) * kFvqOutDim);
    eng->lr_in_proj_b = wa.alloc<__nv_bfloat16>(kCondCh);
    for (int i = 0; i < kLrNumConv; ++i) {
        eng->lr_convs[i].conv_w = wa.alloc<__nv_bfloat16>(static_cast<size_t>(kCondCh) * 3 * kCondCh);
        eng->lr_convs[i].conv_b = wa.alloc<__nv_bfloat16>(kCondCh);
        eng->lr_convs[i].gn_w   = wa.alloc<__nv_bfloat16>(kCondCh);
        eng->lr_convs[i].gn_b   = wa.alloc<__nv_bfloat16>(kCondCh);
    }
    eng->lr_final_w = wa.alloc<__nv_bfloat16>(static_cast<size_t>(kCondCh) * kCondCh);
    eng->lr_final_b = wa.alloc<__nv_bfloat16>(kCondCh);

    if (eng->has_gpt_layer) {
        eng->gpt_layer_w = wa.alloc<__nv_bfloat16>(static_cast<size_t>(kFvqOutDim) * kGptLatentDim);
        eng->gpt_layer_b = wa.alloc<__nv_bfloat16>(kFvqOutDim);
    }

    /* DiT I/O */
    eng->cond_proj_w       = wa.alloc<__nv_bfloat16>(static_cast<size_t>(kD) * kCondCh);
    eng->cond_proj_b       = wa.alloc<__nv_bfloat16>(kD);
    eng->t1_mlp0_w         = wa.alloc<__nv_bfloat16>(static_cast<size_t>(kD) * kTimeFreqDim);
    eng->t1_mlp0_b         = wa.alloc<__nv_bfloat16>(kD);
    eng->t1_mlp2_w         = wa.alloc<__nv_bfloat16>(static_cast<size_t>(kD) * kD);
    eng->t1_mlp2_b         = wa.alloc<__nv_bfloat16>(kD);
    eng->t2_mlp0_w         = wa.alloc<__nv_bfloat16>(static_cast<size_t>(kWnDim) * kTimeFreqDim);
    eng->t2_mlp0_b         = wa.alloc<__nv_bfloat16>(kWnDim);
    eng->t2_mlp2_w         = wa.alloc<__nv_bfloat16>(static_cast<size_t>(kWnDim) * kWnDim);
    eng->t2_mlp2_b         = wa.alloc<__nv_bfloat16>(kWnDim);
    eng->merge_wx          = wa.alloc<__nv_bfloat16>(static_cast<size_t>(kD) * kInCh);
    eng->merge_wp          = wa.alloc<__nv_bfloat16>(static_cast<size_t>(kD) * kInCh);
    eng->merge_wc          = wa.alloc<__nv_bfloat16>(static_cast<size_t>(kD) * kCondCh);
    eng->merge_ws          = wa.alloc<__nv_bfloat16>(static_cast<size_t>(kD) * kStyleDim);
    eng->merge_b           = wa.alloc<__nv_bfloat16>(kD);
    eng->final_norm_rms_w  = wa.alloc<__nv_bfloat16>(kD);
    eng->final_norm_proj_w = wa.alloc<__nv_bfloat16>(static_cast<size_t>(2 * kD) * kD);
    eng->final_norm_proj_b = wa.alloc<__nv_bfloat16>(2 * kD);
    eng->skip_linear_w     = wa.alloc<__nv_bfloat16>(static_cast<size_t>(kD) * (kD + kInCh));
    eng->skip_linear_b     = wa.alloc<__nv_bfloat16>(kD);
    eng->conv1_w           = wa.alloc<__nv_bfloat16>(static_cast<size_t>(kWnDim) * kD);
    eng->conv1_b           = wa.alloc<__nv_bfloat16>(kWnDim);
    eng->res_proj_w        = wa.alloc<__nv_bfloat16>(static_cast<size_t>(kWnDim) * kD);
    eng->res_proj_b        = wa.alloc<__nv_bfloat16>(kWnDim);
    eng->adaln_mod_w       = wa.alloc<__nv_bfloat16>(static_cast<size_t>(2 * kWnDim) * kWnDim);
    eng->adaln_mod_b       = wa.alloc<__nv_bfloat16>(2 * kWnDim);
    eng->final_linear_w    = wa.alloc<__nv_bfloat16>(static_cast<size_t>(kWnDim) * kWnDim);
    eng->final_linear_b    = wa.alloc<__nv_bfloat16>(kWnDim);
    eng->conv2_w           = wa.alloc<__nv_bfloat16>(static_cast<size_t>(kInCh) * kWnDim);
    eng->conv2_b           = wa.alloc<__nv_bfloat16>(kInCh);

    /* 13L DiT */
    for (int i = 0; i < kDepth; ++i) {
        auto& l = eng->layers[i];
        l.has_skip_in = (i > kHalfDepth);
        if (l.has_skip_in) {
            l.skip_in_w = wa.alloc<__nv_bfloat16>(static_cast<size_t>(kD) * (2 * kD));
            l.skip_in_b = wa.alloc<__nv_bfloat16>(kD);
        }
        l.attn_norm_rms_w  = wa.alloc<__nv_bfloat16>(kD);
        l.attn_norm_proj_w = wa.alloc<__nv_bfloat16>(static_cast<size_t>(2 * kD) * kD);
        l.attn_norm_proj_b = wa.alloc<__nv_bfloat16>(2 * kD);
        l.wqkv_w           = wa.alloc<__nv_bfloat16>(static_cast<size_t>(3 * kD) * kD);
        l.wo_w             = wa.alloc<__nv_bfloat16>(static_cast<size_t>(kD) * kD);
        l.ffn_norm_rms_w   = wa.alloc<__nv_bfloat16>(kD);
        l.ffn_norm_proj_w  = wa.alloc<__nv_bfloat16>(static_cast<size_t>(2 * kD) * kD);
        l.ffn_norm_proj_b  = wa.alloc<__nv_bfloat16>(2 * kD);
        l.w1_w             = wa.alloc<__nv_bfloat16>(static_cast<size_t>(kFfnDim) * kD);
        l.w3_w             = wa.alloc<__nv_bfloat16>(static_cast<size_t>(kFfnDim) * kD);
        l.w2_w             = wa.alloc<__nv_bfloat16>(static_cast<size_t>(kD) * kFfnDim);
    }

    /* 8L WaveNet */
    eng->wn_cond_w = wa.alloc<__nv_bfloat16>(static_cast<size_t>(kWnCondOut) * kWnDim);
    eng->wn_cond_b = wa.alloc<__nv_bfloat16>(kWnCondOut);
    for (int i = 0; i < kWnLayers; ++i) {
        auto& wl = eng->wn_layers[i];
        wl.in_w = wa.alloc<__nv_bfloat16>(static_cast<size_t>(2 * kWnDim) * kWnKernel * kWnDim);
        wl.in_b = wa.alloc<__nv_bfloat16>(2 * kWnDim);
        wl.res_skip_out = (i < kWnLayers - 1) ? (2 * kWnDim) : kWnDim;
        wl.res_skip_w = wa.alloc<__nv_bfloat16>(static_cast<size_t>(wl.res_skip_out) * kWnDim);
        wl.res_skip_b = wa.alloc<__nv_bfloat16>(wl.res_skip_out);
    }

    /* ---- Partition Scratch Arena (Fixed addresses for CUDA Graphs; grows cleanly if exceeded) ---- */
    if (!eng->wn_layers[kWnLayers - 1].res_skip_b || partition_scratch(eng, max_total_frames) != S2MEL_OK) {
        std::fprintf(stderr, "[s2mel_engine] Arena sub-allocation failed\n");
        s2mel_engine_destroy(eng);
        return nullptr;
    }
    return eng;
}

__attribute__((visibility("default")))
void s2mel_engine_destroy(S2MelEngine* eng) {
    if (!eng) return;
    invalidate_graphs(eng);
    if (eng->cublas) cublasDestroy(eng->cublas);
    if (eng->stream) cudaStreamDestroy(eng->stream);
    eng->arena.release();
    delete eng;
}

__attribute__((visibility("default")))
size_t s2mel_engine_vram_bytes(const S2MelEngine* eng) {
    return eng ? eng->arena.total_bytes : 0;
}

__attribute__((visibility("default")))
int s2mel_engine_vram_breakdown(
    const S2MelEngine* eng,
    size_t* weights_bytes,
    size_t* scratch_bytes,
    size_t* cublas_ws_bytes
) {
    if (!eng) return S2MEL_ERR_INVALID_ARG;
    if (weights_bytes)   *weights_bytes   = eng->arena.weights.capacity;
    if (scratch_bytes)   *scratch_bytes   = eng->arena.scratch.capacity;
    if (cublas_ws_bytes) *cublas_ws_bytes = eng->arena.cublas_ws_bytes;
    return S2MEL_OK;
}

__attribute__((visibility("default")))
const char* s2mel_engine_last_error(const S2MelEngine* eng) {
    return eng ? eng->last_error.c_str() : "";
}

__attribute__((visibility("default")))
void s2mel_engine_set_cuda_graphs(S2MelEngine* eng, int enable) {
    if (!eng) return;
    eng->enable_cuda_graphs = (enable != 0);
}

__attribute__((visibility("default")))
void* s2mel_engine_stream(const S2MelEngine* eng) {
    return eng ? static_cast<void*>(eng->stream) : nullptr;
}

__attribute__((visibility("default")))
float* s2mel_engine_last_mel_device_ptr(const S2MelEngine* eng) {
    return eng ? eng->d_mel_out_f32 : nullptr;
}

__attribute__((visibility("default")))
int s2mel_engine_last_mel_frames(const S2MelEngine* eng) {
    return eng ? eng->last_T_gen : 0;
}

/* =========================================================================
 * Weight Setters
 * ========================================================================= */
__attribute__((visibility("default")))
int s2mel_engine_set_fvq_lr_io(
    S2MelEngine* eng,
    const uint16_t* codebook_w,
    const uint16_t* fvq_out_w,
    const uint16_t* fvq_out_b,
    const uint16_t* lr_in_proj_w,
    const uint16_t* lr_in_proj_b,
    const uint16_t* lr_final_w,
    const uint16_t* lr_final_b,
    int is_device
) {
    if (!eng || !codebook_w || !fvq_out_w || !fvq_out_b ||
        !lr_in_proj_w || !lr_in_proj_b || !lr_final_w || !lr_final_b) {
        return S2MEL_ERR_INVALID_ARG;
    }
    if (copy_bf16(eng->fvq_codebook, codebook_w, static_cast<size_t>(kCbSize) * kCbDim, is_device) != S2MEL_OK) return S2MEL_ERR_CUDA;
    if (copy_bf16(eng->fvq_out_w, fvq_out_w, static_cast<size_t>(kFvqOutDim) * kCbDim, is_device) != S2MEL_OK) return S2MEL_ERR_CUDA;
    if (copy_bf16(eng->fvq_out_b, fvq_out_b, kFvqOutDim, is_device) != S2MEL_OK) return S2MEL_ERR_CUDA;
    if (copy_bf16(eng->lr_in_proj_w, lr_in_proj_w, static_cast<size_t>(kCondCh) * kFvqOutDim, is_device) != S2MEL_OK) return S2MEL_ERR_CUDA;
    if (copy_bf16(eng->lr_in_proj_b, lr_in_proj_b, kCondCh, is_device) != S2MEL_OK) return S2MEL_ERR_CUDA;
    if (copy_bf16(eng->lr_final_w, lr_final_w, static_cast<size_t>(kCondCh) * kCondCh, is_device) != S2MEL_OK) return S2MEL_ERR_CUDA;
    if (copy_bf16(eng->lr_final_b, lr_final_b, kCondCh, is_device) != S2MEL_OK) return S2MEL_ERR_CUDA;
    eng->fvq_lr_io_loaded = true;
    return S2MEL_OK;
}

__attribute__((visibility("default")))
int s2mel_engine_set_lr_conv_layer(
    S2MelEngine* eng,
    int layer_idx,
    const uint16_t* conv_w,
    const uint16_t* conv_b,
    const uint16_t* gn_w,
    const uint16_t* gn_b,
    int is_device
) {
    if (!eng || layer_idx < 0 || layer_idx >= kLrNumConv || !conv_w || !conv_b || !gn_w || !gn_b) {
        return S2MEL_ERR_INVALID_ARG;
    }
    auto& l = eng->lr_convs[layer_idx];
    size_t n_w = static_cast<size_t>(kCondCh) * 3 * kCondCh;
    if (!is_device) {
        std::vector<uint16_t> perm(n_w);
        permute_conv1d_ck_to_kc(conv_w, perm.data(), kCondCh, kCondCh, 3);
        if (copy_bf16(l.conv_w, perm.data(), n_w, 0) != S2MEL_OK) return S2MEL_ERR_CUDA;
    } else {
        permute_conv1d_ck_to_kc_kernel<<<(n_w + 255) / 256, 256, 0, eng->stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(conv_w), l.conv_w, kCondCh, kCondCh, 3);
        cudaStreamSynchronize(eng->stream);
    }
    if (copy_bf16(l.conv_b, conv_b, kCondCh, is_device) != S2MEL_OK) return S2MEL_ERR_CUDA;
    if (copy_bf16(l.gn_w, gn_w, kCondCh, is_device) != S2MEL_OK) return S2MEL_ERR_CUDA;
    if (copy_bf16(l.gn_b, gn_b, kCondCh, is_device) != S2MEL_OK) return S2MEL_ERR_CUDA;
    eng->lr_conv_loaded_mask |= (1u << layer_idx);
    return S2MEL_OK;
}

__attribute__((visibility("default")))
int s2mel_engine_set_gpt_layer(
    S2MelEngine* eng,
    const uint16_t* w,
    const uint16_t* b,
    int is_device
) {
    if (!eng || !w || !b) return S2MEL_ERR_INVALID_ARG;
    if (!eng->has_gpt_layer) {
        set_error(eng, "s2mel_engine_set_gpt_layer called on engine created with has_gpt_layer=0");
        return S2MEL_ERR_INVALID_ARG;
    }
    if (copy_bf16(eng->gpt_layer_w, w, static_cast<size_t>(kFvqOutDim) * kGptLatentDim, is_device) != S2MEL_OK)
        return S2MEL_ERR_CUDA;
    if (copy_bf16(eng->gpt_layer_b, b, kFvqOutDim, is_device) != S2MEL_OK)
        return S2MEL_ERR_CUDA;
    eng->gpt_layer_loaded = true;
    return S2MEL_OK;
}

__attribute__((visibility("default")))
int s2mel_engine_set_dit_io(
    S2MelEngine* eng,
    const uint16_t* cond_proj_w, const uint16_t* cond_proj_b,
    const uint16_t* t1_mlp0_w,   const uint16_t* t1_mlp0_b,
    const uint16_t* t1_mlp2_w,   const uint16_t* t1_mlp2_b,
    const uint16_t* t2_mlp0_w,   const uint16_t* t2_mlp0_b,
    const uint16_t* t2_mlp2_w,   const uint16_t* t2_mlp2_b,
    const uint16_t* cond_x_merge_w, const uint16_t* cond_x_merge_b,
    const uint16_t* final_norm_rms_w,
    const uint16_t* final_norm_proj_w, const uint16_t* final_norm_proj_b,
    const uint16_t* skip_linear_w, const uint16_t* skip_linear_b,
    const uint16_t* conv1_w,     const uint16_t* conv1_b,
    const uint16_t* res_proj_w,  const uint16_t* res_proj_b,
    const uint16_t* adaln_mod_w, const uint16_t* adaln_mod_b,
    const uint16_t* final_linear_w, const uint16_t* final_linear_b,
    const uint16_t* conv2_w,     const uint16_t* conv2_b,
    int is_device
) {
    if (!eng || !cond_proj_w || !cond_proj_b || !t1_mlp0_w || !t1_mlp0_b ||
        !t1_mlp2_w || !t1_mlp2_b || !t2_mlp0_w || !t2_mlp0_b || !t2_mlp2_w || !t2_mlp2_b ||
        !cond_x_merge_w || !cond_x_merge_b || !final_norm_rms_w ||
        !final_norm_proj_w || !final_norm_proj_b || !skip_linear_w || !skip_linear_b ||
        !conv1_w || !conv1_b || !res_proj_w || !res_proj_b ||
        !adaln_mod_w || !adaln_mod_b || !final_linear_w || !final_linear_b ||
        !conv2_w || !conv2_b) {
        return S2MEL_ERR_INVALID_ARG;
    }

    if (copy_bf16(eng->cond_proj_w, cond_proj_w, static_cast<size_t>(kD) * kCondCh, is_device) != S2MEL_OK) return S2MEL_ERR_CUDA;
    if (copy_bf16(eng->cond_proj_b, cond_proj_b, kD, is_device) != S2MEL_OK) return S2MEL_ERR_CUDA;
    if (copy_bf16(eng->t1_mlp0_w, t1_mlp0_w, static_cast<size_t>(kD) * kTimeFreqDim, is_device) != S2MEL_OK) return S2MEL_ERR_CUDA;
    if (copy_bf16(eng->t1_mlp0_b, t1_mlp0_b, kD, is_device) != S2MEL_OK) return S2MEL_ERR_CUDA;
    if (copy_bf16(eng->t1_mlp2_w, t1_mlp2_w, static_cast<size_t>(kD) * kD, is_device) != S2MEL_OK) return S2MEL_ERR_CUDA;
    if (copy_bf16(eng->t1_mlp2_b, t1_mlp2_b, kD, is_device) != S2MEL_OK) return S2MEL_ERR_CUDA;
    if (copy_bf16(eng->t2_mlp0_w, t2_mlp0_w, static_cast<size_t>(kWnDim) * kTimeFreqDim, is_device) != S2MEL_OK) return S2MEL_ERR_CUDA;
    if (copy_bf16(eng->t2_mlp0_b, t2_mlp0_b, kWnDim, is_device) != S2MEL_OK) return S2MEL_ERR_CUDA;
    if (copy_bf16(eng->t2_mlp2_w, t2_mlp2_w, static_cast<size_t>(kWnDim) * kWnDim, is_device) != S2MEL_OK) return S2MEL_ERR_CUDA;
    if (copy_bf16(eng->t2_mlp2_b, t2_mlp2_b, kWnDim, is_device) != S2MEL_OK) return S2MEL_ERR_CUDA;

    /* Split cond_x_merge_w [512, 864] into contiguous wx[512,80], wp[512,80], wc[512,512], ws[512,192] */
    constexpr int kMergeIn = 2 * kInCh + kCondCh + kStyleDim; /* 864 */
    cudaMemcpyKind kind = is_device ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice;
    size_t spitch = static_cast<size_t>(kMergeIn) * sizeof(uint16_t);
    if (cudaMemcpy2D(eng->merge_wx, kInCh * sizeof(uint16_t),
                     cond_x_merge_w + 0, spitch,
                     kInCh * sizeof(uint16_t), kD, kind) != cudaSuccess) return S2MEL_ERR_CUDA;
    if (cudaMemcpy2D(eng->merge_wp, kInCh * sizeof(uint16_t),
                     cond_x_merge_w + kInCh, spitch,
                     kInCh * sizeof(uint16_t), kD, kind) != cudaSuccess) return S2MEL_ERR_CUDA;
    if (cudaMemcpy2D(eng->merge_wc, kCondCh * sizeof(uint16_t),
                     cond_x_merge_w + 2 * kInCh, spitch,
                     kCondCh * sizeof(uint16_t), kD, kind) != cudaSuccess) return S2MEL_ERR_CUDA;
    if (cudaMemcpy2D(eng->merge_ws, kStyleDim * sizeof(uint16_t),
                     cond_x_merge_w + 2 * kInCh + kCondCh, spitch,
                     kStyleDim * sizeof(uint16_t), kD, kind) != cudaSuccess) return S2MEL_ERR_CUDA;
    if (copy_bf16(eng->merge_b, cond_x_merge_b, kD, is_device) != S2MEL_OK) return S2MEL_ERR_CUDA;

    if (copy_bf16(eng->final_norm_rms_w, final_norm_rms_w, kD, is_device) != S2MEL_OK) return S2MEL_ERR_CUDA;
    if (copy_bf16(eng->final_norm_proj_w, final_norm_proj_w, static_cast<size_t>(2 * kD) * kD, is_device) != S2MEL_OK) return S2MEL_ERR_CUDA;
    if (copy_bf16(eng->final_norm_proj_b, final_norm_proj_b, 2 * kD, is_device) != S2MEL_OK) return S2MEL_ERR_CUDA;
    if (copy_bf16(eng->skip_linear_w, skip_linear_w, static_cast<size_t>(kD) * (kD + kInCh), is_device) != S2MEL_OK) return S2MEL_ERR_CUDA;
    if (copy_bf16(eng->skip_linear_b, skip_linear_b, kD, is_device) != S2MEL_OK) return S2MEL_ERR_CUDA;
    if (copy_bf16(eng->conv1_w, conv1_w, static_cast<size_t>(kWnDim) * kD, is_device) != S2MEL_OK) return S2MEL_ERR_CUDA;
    if (copy_bf16(eng->conv1_b, conv1_b, kWnDim, is_device) != S2MEL_OK) return S2MEL_ERR_CUDA;
    if (copy_bf16(eng->res_proj_w, res_proj_w, static_cast<size_t>(kWnDim) * kD, is_device) != S2MEL_OK) return S2MEL_ERR_CUDA;
    if (copy_bf16(eng->res_proj_b, res_proj_b, kWnDim, is_device) != S2MEL_OK) return S2MEL_ERR_CUDA;
    if (copy_bf16(eng->adaln_mod_w, adaln_mod_w, static_cast<size_t>(2 * kWnDim) * kWnDim, is_device) != S2MEL_OK) return S2MEL_ERR_CUDA;
    if (copy_bf16(eng->adaln_mod_b, adaln_mod_b, 2 * kWnDim, is_device) != S2MEL_OK) return S2MEL_ERR_CUDA;
    if (copy_bf16(eng->final_linear_w, final_linear_w, static_cast<size_t>(kWnDim) * kWnDim, is_device) != S2MEL_OK) return S2MEL_ERR_CUDA;
    if (copy_bf16(eng->final_linear_b, final_linear_b, kWnDim, is_device) != S2MEL_OK) return S2MEL_ERR_CUDA;
    if (copy_bf16(eng->conv2_w, conv2_w, static_cast<size_t>(kInCh) * kWnDim, is_device) != S2MEL_OK) return S2MEL_ERR_CUDA;
    if (copy_bf16(eng->conv2_b, conv2_b, kInCh, is_device) != S2MEL_OK) return S2MEL_ERR_CUDA;

    eng->dit_io_loaded = true;
    invalidate_graphs(eng);
    return S2MEL_OK;
}

__attribute__((visibility("default")))
int s2mel_engine_set_dit_layer(
    S2MelEngine* eng,
    int layer_idx,
    const uint16_t* skip_in_w,        const uint16_t* skip_in_b,
    const uint16_t* attn_norm_rms_w,
    const uint16_t* attn_norm_proj_w, const uint16_t* attn_norm_proj_b,
    const uint16_t* wqkv_w,
    const uint16_t* wo_w,
    const uint16_t* ffn_norm_rms_w,
    const uint16_t* ffn_norm_proj_w,  const uint16_t* ffn_norm_proj_b,
    const uint16_t* w1_w,
    const uint16_t* w3_w,
    const uint16_t* w2_w,
    int is_device
) {
    if (!eng || layer_idx < 0 || layer_idx >= kDepth) return S2MEL_ERR_INVALID_ARG;
    if (!attn_norm_rms_w || !attn_norm_proj_w || !attn_norm_proj_b || !wqkv_w || !wo_w ||
        !ffn_norm_rms_w || !ffn_norm_proj_w || !ffn_norm_proj_b || !w1_w || !w3_w || !w2_w) {
        return S2MEL_ERR_INVALID_ARG;
    }
    auto& l = eng->layers[layer_idx];
    if (l.has_skip_in) {
        if (!skip_in_w || !skip_in_b) return S2MEL_ERR_INVALID_ARG;
        if (copy_bf16(l.skip_in_w, skip_in_w, static_cast<size_t>(kD) * (2 * kD), is_device) != S2MEL_OK) return S2MEL_ERR_CUDA;
        if (copy_bf16(l.skip_in_b, skip_in_b, kD, is_device) != S2MEL_OK) return S2MEL_ERR_CUDA;
    }
    if (copy_bf16(l.attn_norm_rms_w, attn_norm_rms_w, kD, is_device) != S2MEL_OK) return S2MEL_ERR_CUDA;
    if (copy_bf16(l.attn_norm_proj_w, attn_norm_proj_w, static_cast<size_t>(2 * kD) * kD, is_device) != S2MEL_OK) return S2MEL_ERR_CUDA;
    if (copy_bf16(l.attn_norm_proj_b, attn_norm_proj_b, 2 * kD, is_device) != S2MEL_OK) return S2MEL_ERR_CUDA;
    if (copy_bf16(l.wqkv_w, wqkv_w, static_cast<size_t>(3 * kD) * kD, is_device) != S2MEL_OK) return S2MEL_ERR_CUDA;
    if (copy_bf16(l.wo_w, wo_w, static_cast<size_t>(kD) * kD, is_device) != S2MEL_OK) return S2MEL_ERR_CUDA;
    if (copy_bf16(l.ffn_norm_rms_w, ffn_norm_rms_w, kD, is_device) != S2MEL_OK) return S2MEL_ERR_CUDA;
    if (copy_bf16(l.ffn_norm_proj_w, ffn_norm_proj_w, static_cast<size_t>(2 * kD) * kD, is_device) != S2MEL_OK) return S2MEL_ERR_CUDA;
    if (copy_bf16(l.ffn_norm_proj_b, ffn_norm_proj_b, 2 * kD, is_device) != S2MEL_OK) return S2MEL_ERR_CUDA;
    if (copy_bf16(l.w1_w, w1_w, static_cast<size_t>(kFfnDim) * kD, is_device) != S2MEL_OK) return S2MEL_ERR_CUDA;
    if (copy_bf16(l.w3_w, w3_w, static_cast<size_t>(kFfnDim) * kD, is_device) != S2MEL_OK) return S2MEL_ERR_CUDA;
    if (copy_bf16(l.w2_w, w2_w, static_cast<size_t>(kD) * kFfnDim, is_device) != S2MEL_OK) return S2MEL_ERR_CUDA;
    eng->dit_layer_loaded_mask |= (1u << layer_idx);
    return S2MEL_OK;
}

__attribute__((visibility("default")))
int s2mel_engine_set_wavenet_cond(
    S2MelEngine* eng,
    const uint16_t* cond_w,
    const uint16_t* cond_b,
    int is_device
) {
    if (!eng || !cond_w || !cond_b) return S2MEL_ERR_INVALID_ARG;
    if (copy_bf16(eng->wn_cond_w, cond_w, static_cast<size_t>(kWnCondOut) * kWnDim, is_device) != S2MEL_OK) return S2MEL_ERR_CUDA;
    if (copy_bf16(eng->wn_cond_b, cond_b, kWnCondOut, is_device) != S2MEL_OK) return S2MEL_ERR_CUDA;
    eng->wn_cond_loaded = true;
    return S2MEL_OK;
}

__attribute__((visibility("default")))
int s2mel_engine_set_wavenet_layer(
    S2MelEngine* eng,
    int layer_idx,
    const uint16_t* in_w,
    const uint16_t* in_b,
    const uint16_t* res_skip_w,
    const uint16_t* res_skip_b,
    int is_device
) {
    if (!eng || layer_idx < 0 || layer_idx >= kWnLayers || !in_w || !in_b || !res_skip_w || !res_skip_b) {
        return S2MEL_ERR_INVALID_ARG;
    }
    auto& wl = eng->wn_layers[layer_idx];
    size_t n_in = static_cast<size_t>(2 * kWnDim) * kWnKernel * kWnDim;
    if (!is_device) {
        std::vector<uint16_t> perm(n_in);
        permute_conv1d_ck_to_kc(in_w, perm.data(), 2 * kWnDim, kWnDim, kWnKernel);
        if (copy_bf16(wl.in_w, perm.data(), n_in, 0) != S2MEL_OK) return S2MEL_ERR_CUDA;
    } else {
        permute_conv1d_ck_to_kc_kernel<<<(n_in + 255) / 256, 256, 0, eng->stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(in_w), wl.in_w, 2 * kWnDim, kWnDim, kWnKernel);
        cudaStreamSynchronize(eng->stream);
    }
    if (copy_bf16(wl.in_b, in_b, 2 * kWnDim, is_device) != S2MEL_OK) return S2MEL_ERR_CUDA;
    if (copy_bf16(wl.res_skip_w, res_skip_w, static_cast<size_t>(wl.res_skip_out) * kWnDim, is_device) != S2MEL_OK) return S2MEL_ERR_CUDA;
    if (copy_bf16(wl.res_skip_b, res_skip_b, wl.res_skip_out, is_device) != S2MEL_OK) return S2MEL_ERR_CUDA;
    eng->wn_layer_loaded_mask |= (1u << layer_idx);
    return S2MEL_OK;
}

/* =========================================================================
 * Prompt Conditioning (Cached Per Speaker)
 * ========================================================================= */
__attribute__((visibility("default")))
int s2mel_engine_compute_prompt_cond(
    S2MelEngine* eng,
    const float* s_ref_f32,
    int T_ref,
    int T_prompt,
    float* prompt_cond_out_f32
) {
    if (!eng || !s_ref_f32 || !prompt_cond_out_f32) return S2MEL_ERR_INVALID_ARG;
    const uint32_t req_lr = (1u << kLrNumConv) - 1u;
    if (!eng->fvq_lr_io_loaded || eng->lr_conv_loaded_mask != req_lr) {
        set_error(eng, "LengthRegulator weights not loaded");
        return S2MEL_ERR_NOT_INITIALIZED;
    }
    if (T_ref <= 0 || T_prompt <= 0) {
        set_error(eng, "Invalid T_ref or T_prompt");
        return S2MEL_ERR_INVALID_ARG;
    }
    {
        int grow_rc = ensure_scratch_capacity(eng, std::max(T_ref, T_prompt));
        if (grow_rc != S2MEL_OK) return grow_rc;
    }

    cudaStream_t st = eng->stream;
    /* Upload S_ref [T_ref, 1024] FP32 -> d_skips_blob, cast -> d_qkv [T_ref, 1024] BF16 */
    float* d_s_ref_f32 = reinterpret_cast<float*>(eng->d_skips_blob);
    int n_in = T_ref * kFvqOutDim;
    if (cudaMemcpyAsync(d_s_ref_f32, s_ref_f32, static_cast<size_t>(n_in) * sizeof(float),
                        cudaMemcpyHostToDevice, st) != cudaSuccess) {
        set_error(eng, "H2D copy failed in compute_prompt_cond");
        return S2MEL_ERR_CUDA;
    }
    f32_to_bf16_kernel<<<(n_in + 255) / 256, 256, 0, st>>>(d_s_ref_f32, eng->d_qkv, n_in);

    /* Run InterpolateRegulator -> d_attn_y [T_prompt, 512] BF16
     * (d_skips_blob now free; use d_ff3 as im2col_buf so d_qkv isn't clobbered during lr_in_proj!) */
    int rc = run_length_regulator(
        eng, eng->d_qkv, T_ref, T_prompt,
        eng->d_attn_y, eng->d_h, eng->d_ff3, eng->d_h_norm);
    if (rc != S2MEL_OK) {
        set_error(eng, "run_length_regulator failed in compute_prompt_cond");
        return rc;
    }

    /* Cast [T_prompt, 512] BF16 -> FP32 in d_ff3 and D2H copy */
    int n_out = T_prompt * kCondCh;
    float* d_out_f32 = reinterpret_cast<float*>(eng->d_ff3);
    bf16_to_f32_kernel<<<(n_out + 255) / 256, 256, 0, st>>>(eng->d_attn_y, d_out_f32, n_out);
    if (cudaMemcpyAsync(prompt_cond_out_f32, d_out_f32, static_cast<size_t>(n_out) * sizeof(float),
                        cudaMemcpyDeviceToHost, st) != cudaSuccess) {
        set_error(eng, "D2H copy failed in compute_prompt_cond");
        return S2MEL_ERR_CUDA;
    }
    if (cudaStreamSynchronize(st) != cudaSuccess) {
        set_error(eng, "cudaStreamSynchronize failed in compute_prompt_cond");
        return S2MEL_ERR_CUDA;
    }
    return S2MEL_OK;
}

__attribute__((visibility("default")))
int s2mel_engine_compute_prompt_cond_from_codes(
    S2MelEngine* eng,
    const int32_t* prompt_codes_i32,
    int T_ref,
    int T_prompt,
    float* prompt_cond_out_f32
) {
    if (!eng || !prompt_codes_i32 || !prompt_cond_out_f32) return S2MEL_ERR_INVALID_ARG;
    const uint32_t req_lr = (1u << kLrNumConv) - 1u;
    if (!eng->fvq_lr_io_loaded || eng->lr_conv_loaded_mask != req_lr) {
        set_error(eng, "FVQ/LengthRegulator weights not loaded");
        return S2MEL_ERR_NOT_INITIALIZED;
    }
    if (T_ref <= 0 || T_prompt <= 0) {
        set_error(eng, "Invalid T_ref or T_prompt");
        return S2MEL_ERR_INVALID_ARG;
    }
    {
        int grow_rc = ensure_scratch_capacity(eng, std::max(T_ref, T_prompt));
        if (grow_rc != S2MEL_OK) return grow_rc;
    }

    cudaStream_t st = eng->stream;
    if (cudaMemcpyAsync(eng->d_codes, prompt_codes_i32, static_cast<size_t>(T_ref) * sizeof(int32_t),
                        cudaMemcpyHostToDevice, st) != cudaSuccess) {
        set_error(eng, "H2D copy codes failed");
        return S2MEL_ERR_CUDA;
    }
    int n_emb = T_ref * kFvqOutDim;
    fvq_vq2emb_bf16_kernel<<<(n_emb + 255) / 256, 256, 0, st>>>(
        eng->d_codes, eng->fvq_codebook, eng->fvq_out_w, eng->fvq_out_b,
        nullptr, eng->d_qkv, T_ref);

    int rc = run_length_regulator(
        eng, eng->d_qkv, T_ref, T_prompt,
        eng->d_attn_y, eng->d_h, eng->d_ff3, eng->d_h_norm);
    if (rc != S2MEL_OK) {
        set_error(eng, "run_length_regulator failed in compute_prompt_cond_from_codes");
        return rc;
    }

    int n_out = T_prompt * kCondCh;
    float* d_out_f32 = reinterpret_cast<float*>(eng->d_ff3);
    bf16_to_f32_kernel<<<(n_out + 255) / 256, 256, 0, st>>>(eng->d_attn_y, d_out_f32, n_out);
    if (cudaMemcpyAsync(prompt_cond_out_f32, d_out_f32, static_cast<size_t>(n_out) * sizeof(float),
                        cudaMemcpyDeviceToHost, st) != cudaSuccess) {
        set_error(eng, "D2H copy failed in compute_prompt_cond_from_codes");
        return S2MEL_ERR_CUDA;
    }
    if (cudaStreamSynchronize(st) != cudaSuccess) {
        set_error(eng, "cudaStreamSynchronize failed in compute_prompt_cond_from_codes");
        return S2MEL_ERR_CUDA;
    }
    return S2MEL_OK;
}

/* =========================================================================
 * Full Stage 2 Inference
 * ========================================================================= */
__attribute__((visibility("default")))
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
    int* out_T_gen
) {
    if (!eng || !codes_i32 || !prompt_cond_f32 || !ref_mel_f32 || !style_f32) {
        return S2MEL_ERR_INVALID_ARG;
    }
    const uint32_t req_lr  = (1u << kLrNumConv) - 1u;
    const uint32_t req_dit = (1u << kDepth) - 1u;
    const uint32_t req_wn  = (1u << kWnLayers) - 1u;
    if (!eng->fvq_lr_io_loaded || !eng->dit_io_loaded || !eng->wn_cond_loaded ||
        eng->lr_conv_loaded_mask != req_lr ||
        eng->dit_layer_loaded_mask != req_dit ||
        eng->wn_layer_loaded_mask != req_wn) {
        set_error(eng, "s2mel weights not completely loaded");
        return S2MEL_ERR_NOT_INITIALIZED;
    }
    if (gpt_latent_f32 != nullptr) {
        if (!eng->has_gpt_layer) {
            set_error(eng, "gpt_latent provided but engine was created with has_gpt_layer=0");
            return S2MEL_ERR_INVALID_ARG;
        }
        if (!eng->gpt_layer_loaded) {
            set_error(eng, "gpt_latent provided but gpt_layer weights not loaded");
            return S2MEL_ERR_NOT_INITIALIZED;
        }
    }
    if (cfg_rate < 0.0f) {
        set_error(eng, "cfg_rate must be >= 0");
        return S2MEL_ERR_INVALID_ARG;
    }
    int cfg_active = (cfg_rate > 0.0f) ? 1 : 0;
    if (cfg_active && !eng->enable_cfg) {
        set_error(eng, "cfg_rate > 0 requested but engine was created with enable_cfg=0");
        return S2MEL_ERR_INVALID_ARG;
    }
    if (T_codes <= 0 || T_prompt <= 0) {
        set_error(eng, "Invalid T_codes or T_prompt");
        return S2MEL_ERR_INVALID_ARG;
    }
    if (n_steps <= 0 || n_steps >= kMaxSteps) {
        set_error(eng, "n_steps must be in [1, 31]");
        return S2MEL_ERR_INVALID_ARG;
    }
    if (T_gen <= 0) {
        T_gen = std::max(1, static_cast<int>(static_cast<float>(T_codes) * kMelCodeRatio));
    }
    int T_tot = T_prompt + T_gen;
    {
        int needed = std::max(T_codes, T_tot);
        int grow_rc = ensure_scratch_capacity(eng, needed);
        if (grow_rc != S2MEL_OK) return grow_rc;
    }

    int T_b = eng->enable_cuda_graphs ? pick_bucket(T_tot, eng->max_total_frames) : T_tot;
    if (T_b > eng->max_total_frames) T_b = eng->max_total_frames;

    cudaStream_t st = eng->stream;

    /* ---- 1. Upload control scalars & uniform t_schedule ---- */
    int h_lens[2] = { T_tot, T_prompt };
    cudaMemcpyAsync(eng->d_valid_len, h_lens, sizeof(h_lens), cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(eng->d_cfg_rate, &cfg_rate, sizeof(float), cudaMemcpyHostToDevice, st);
    {
        float h_sched[kMaxSteps];
        for (int i = 0; i <= n_steps; ++i) {
            h_sched[i] = static_cast<float>(i) / static_cast<float>(n_steps);
        }
        h_sched[0] = 0.0f;
        h_sched[n_steps] = 1.0f;
        cudaMemcpyAsync(eng->d_t_schedule, h_sched, (n_steps + 1) * sizeof(float), cudaMemcpyHostToDevice, st);
    }

    /* ---- 2. FVQ.vq2emb(codes) (+ optional gpt_layer(gpt_latent)) -> InterpolateRegulator ---- */
    __nv_bfloat16* d_gpt_1024 = nullptr;
    if (gpt_latent_f32 != nullptr) {
        int n_lat = T_codes * kGptLatentDim;
        const float* lat_dev_f32 = nullptr;
        if (gpt_latent_is_device) {
            lat_dev_f32 = gpt_latent_f32;
        } else {
            float* tmp_lat_f32 = reinterpret_cast<float*>(eng->d_skips_blob);
            if (cudaMemcpyAsync(tmp_lat_f32, gpt_latent_f32, static_cast<size_t>(n_lat) * sizeof(float),
                                cudaMemcpyHostToDevice, st) != cudaSuccess) {
                set_error(eng, "H2D copy gpt_latent failed");
                return S2MEL_ERR_CUDA;
            }
            lat_dev_f32 = tmp_lat_f32;
        }
        /* Cast [T_codes, 1280] FP32 -> BF16 in d_ff3, then Linear(1280->1024) -> d_skips_blob */
        f32_to_bf16_kernel<<<(n_lat + 255) / 256, 256, 0, st>>>(lat_dev_f32, eng->d_ff3, n_lat);
        d_gpt_1024 = eng->d_skips_blob;
        if (cublas_linear_bf16(eng->cublas, T_codes, kFvqOutDim, kGptLatentDim,
                               eng->d_ff3, eng->gpt_layer_w, d_gpt_1024, eng->gpt_layer_b, st) != CUBLAS_STATUS_SUCCESS) {
            set_error(eng, "gpt_layer GEMM failed");
            return S2MEL_ERR_CUBLAS;
        }
    }

    if (cudaMemcpyAsync(eng->d_codes, codes_i32, static_cast<size_t>(T_codes) * sizeof(int32_t),
                        cudaMemcpyHostToDevice, st) != cudaSuccess) {
        set_error(eng, "H2D copy codes failed");
        return S2MEL_ERR_CUDA;
    }
    {
        int n_emb = T_codes * kFvqOutDim;
        fvq_vq2emb_bf16_kernel<<<(n_emb + 255) / 256, 256, 0, st>>>(
            eng->d_codes, eng->fvq_codebook, eng->fvq_out_w, eng->fvq_out_b,
            d_gpt_1024, eng->d_qkv, T_codes);
    }

    /* Run InterpolateRegulator directly into d_attn_y[T_prompt .. T_tot - 1, 512] */
    int rc = run_length_regulator(
        eng, eng->d_qkv, T_codes, T_gen,
        eng->d_attn_y + static_cast<size_t>(T_prompt) * kCondCh,
        eng->d_h, eng->d_ff3, eng->d_h_norm);
    if (rc != S2MEL_OK) {
        set_error(eng, "run_length_regulator failed in infer");
        return rc;
    }

    /* Upload cached prompt_cond [T_prompt, 512] FP32 -> d_attn_y[0 .. T_prompt - 1, 512] BF16 */
    {
        int n_pc = T_prompt * kCondCh;
        float* d_pc_f32 = reinterpret_cast<float*>(eng->d_ff3);
        if (cudaMemcpyAsync(d_pc_f32, prompt_cond_f32, static_cast<size_t>(n_pc) * sizeof(float),
                            cudaMemcpyHostToDevice, st) != cudaSuccess) {
            set_error(eng, "H2D copy prompt_cond failed");
            return S2MEL_ERR_CUDA;
        }
        f32_to_bf16_kernel<<<(n_pc + 255) / 256, 256, 0, st>>>(d_pc_f32, eng->d_attn_y, n_pc);
    }

    /* ---- 3. Hoisted const_in_proj (cond_proj + W_c + W_p + W_s + b) ---- */
    /* 3a. cond_p [T_tot, 512] = cond_projection(cat_condition) -> d_h */
    if (cublas_linear_bf16(eng->cublas, T_tot, kD, kCondCh,
                           eng->d_attn_y, eng->cond_proj_w, eng->d_h, eng->cond_proj_b, st) != CUBLAS_STATUS_SUCCESS) {
        set_error(eng, "cond_projection GEMM failed");
        return S2MEL_ERR_CUBLAS;
    }
    /* 3b. const_in_proj[0, 0..T_tot-1] = cond_p @ W_c^T + merge_b */
    if (cublas_linear_bf16(eng->cublas, T_tot, kD, kCondCh,
                           eng->d_h, eng->merge_wc, eng->d_const_in_proj, eng->merge_b, st) != CUBLAS_STATUS_SUCCESS) {
        set_error(eng, "const_in_proj W_c GEMM failed");
        return S2MEL_ERR_CUBLAS;
    }
    /* 3c. Accumulate prompt_x[0..T_prompt-1] @ W_p^T directly into const_in_proj[0, 0..T_prompt-1] (beta=1.0) */
    {
        int n_pm = T_prompt * kInCh;
        if (cudaMemcpyAsync(eng->d_staging_f32, ref_mel_f32, static_cast<size_t>(n_pm) * sizeof(float),
                            cudaMemcpyHostToDevice, st) != cudaSuccess) {
            set_error(eng, "H2D copy ref_mel failed");
            return S2MEL_ERR_CUDA;
        }
        transpose_mt_f32_to_tm_bf16_kernel<<<(n_pm + 255) / 256, 256, 0, st>>>(
            eng->d_staging_f32, eng->d_ff3, T_prompt);
        if (cublas_linear_bf16(eng->cublas, T_prompt, kD, kInCh,
                               eng->d_ff3, eng->merge_wp, eng->d_const_in_proj, nullptr, st, 1.0f) != CUBLAS_STATUS_SUCCESS) {
            set_error(eng, "const_in_proj W_p GEMM failed");
            return S2MEL_ERR_CUBLAS;
        }
    }
    /* 3d. Upload style [192], compute style @ W_s^T -> d_style_proj[512], add to const_in_proj[0] + zero tail */
    if (cudaMemcpyAsync(eng->d_style_f32, style_f32, kStyleDim * sizeof(float),
                        cudaMemcpyHostToDevice, st) != cudaSuccess) {
        set_error(eng, "H2D copy style failed");
        return S2MEL_ERR_CUDA;
    }
    f32_to_bf16_kernel<<<1, 256, 0, st>>>(eng->d_style_f32, eng->d_style_bf16, kStyleDim);
    if (cublas_linear_bf16(eng->cublas, 1, kD, kStyleDim,
                           eng->d_style_bf16, eng->merge_ws, eng->d_style_proj, nullptr, st) != CUBLAS_STATUS_SUCCESS) {
        set_error(eng, "const_in_proj W_s GEMM failed");
        return S2MEL_ERR_CUBLAS;
    }
    finalize_const_cond_bf16_kernel<<<(T_b * kD + 255) / 256, 256, 0, st>>>(
        eng->d_const_in_proj, eng->d_style_proj, T_tot, T_b);

    /* 3e. If CFG: const_in_proj[1, 0..T_tot-1] = cond_proj_b @ W_c^T + merge_b (exact match to cond_projection(0)!) */
    if (cfg_active) {
        if (cublas_linear_bf16(eng->cublas, 1, kD, kCondCh,
                               eng->cond_proj_b, eng->merge_wc, eng->d_uncond_vec, eng->merge_b, st) != CUBLAS_STATUS_SUCCESS) {
            set_error(eng, "const_in_proj uncond GEMM failed");
            return S2MEL_ERR_CUBLAS;
        }
        fill_const_uncond_bf16_kernel<<<(T_b * kD + 255) / 256, 256, 0, st>>>(
            eng->d_const_in_proj + static_cast<size_t>(T_b) * kD, eng->d_uncond_vec, T_tot, T_b);
    }

    /* ---- 4. Hoisted Per-Step Time Parameters (all n_steps before Euler loop!) ---- */
    rc = precompute_time_params(eng, n_steps);
    if (rc != S2MEL_OK) {
        set_error(eng, "precompute_time_params failed");
        return rc;
    }

    /* ---- 5. Initialize FP32 Euler state x_f32[T_b, 80] (0 on < T_prompt & >= T_tot) ---- */
    int tot_tin = T_b * kInCh;
    if (noise_f32 != nullptr) {
        if (cudaMemcpyAsync(eng->d_staging_f32, noise_f32, static_cast<size_t>(T_tot) * kInCh * sizeof(float),
                            cudaMemcpyHostToDevice, st) != cudaSuccess) {
            set_error(eng, "H2D copy noise failed");
            return S2MEL_ERR_CUDA;
        }
        transpose_mt_to_tm_f32_kernel<<<(tot_tin + 255) / 256, 256, 0, st>>>(
            eng->d_staging_f32, eng->d_x_f32, T_tot, T_b, T_prompt, T_tot, temperature);
    } else {
        int pairs = (tot_tin + 1) / 2;
        init_gaussian_noise_f32_kernel<<<(pairs + 255) / 256, 256, 0, st>>>(
            eng->d_x_f32, T_b, T_prompt, T_tot, temperature, seed);
    }

    /* ---- 6. Execute Euler ODE Loop (Bucketed CUDA Graph or Eager) ---- */
    if (eng->enable_cuda_graphs) {
        GraphEntry* hit = nullptr;
        for (int i = 0; i < S2MelEngine::kGraphCacheSize; ++i) {
            if (eng->graph_cache[i].valid &&
                eng->graph_cache[i].T_bucket == T_b &&
                eng->graph_cache[i].n_steps == n_steps &&
                eng->graph_cache[i].cfg_active == cfg_active) {
                hit = &eng->graph_cache[i];
                break;
            }
        }
        if (hit != nullptr) {
            if (cudaGraphLaunch(hit->exec, st) != cudaSuccess) {
                set_error(eng, "cudaGraphLaunch failed");
                return S2MEL_ERR_CUDA;
            }
        } else {
            cudaError_t cap_err = cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed);
            if (cap_err == cudaSuccess) {
                rc = run_dit_euler_loop(eng, T_b, n_steps, cfg_active);
                cudaGraph_t g = nullptr;
                cudaError_t end_err = cudaStreamEndCapture(st, &g);
                if (rc == S2MEL_OK && end_err == cudaSuccess && g != nullptr) {
                    cudaGraphExec_t exec = nullptr;
                    cudaError_t inst_err = cudaGraphInstantiate(&exec, g, 0);
                    if (inst_err == cudaSuccess && exec != nullptr) {
                        int slot = eng->graph_cache_next;
                        eng->graph_cache_next = (eng->graph_cache_next + 1) % S2MelEngine::kGraphCacheSize;
                        if (eng->graph_cache[slot].valid) {
                            cudaGraphExecDestroy(eng->graph_cache[slot].exec);
                            cudaGraphDestroy(eng->graph_cache[slot].graph);
                        }
                        eng->graph_cache[slot] = GraphEntry{T_b, n_steps, cfg_active, g, exec, true};
                        if (cudaGraphLaunch(exec, st) != cudaSuccess) {
                            set_error(eng, "cudaGraphLaunch failed after capture");
                            return S2MEL_ERR_CUDA;
                        }
                    } else {
                        if (g) cudaGraphDestroy(g);
                        rc = run_dit_euler_loop(eng, T_b, n_steps, cfg_active);
                        if (rc != S2MEL_OK) return rc;
                    }
                } else {
                    if (g) cudaGraphDestroy(g);
                    cudaGetLastError(); /* clear capture error so eager fallback succeeds & warms cuBLAS */
                    rc = run_dit_euler_loop(eng, T_b, n_steps, cfg_active);
                    if (rc != S2MEL_OK) return rc;
                }
            } else {
                rc = run_dit_euler_loop(eng, T_b, n_steps, cfg_active);
                if (rc != S2MEL_OK) return rc;
            }
        }
    } else {
        rc = run_dit_euler_loop(eng, T_b, n_steps, cfg_active);
        if (rc != S2MEL_OK) {
            set_error(eng, "run_dit_euler_loop failed");
            return rc;
        }
    }

    /* ---- 7. Extract target slice -> persistent d_mel_out_f32 [80, T_gen] FP32 ---- */
    int out_elems = kInCh * T_gen;
    extract_target_mel_f32_kernel<<<(out_elems + 255) / 256, 256, 0, st>>>(
        eng->d_x_f32, eng->d_mel_out_f32, T_prompt, T_gen);

    if (mel_out_f32 != nullptr) {
        cudaMemcpyKind kind = mel_out_is_device ? cudaMemcpyDeviceToDevice : cudaMemcpyDeviceToHost;
        if (cudaMemcpyAsync(mel_out_f32, eng->d_mel_out_f32,
                            static_cast<size_t>(out_elems) * sizeof(float), kind, st) != cudaSuccess) {
            set_error(eng, "mel output copy failed");
            return S2MEL_ERR_CUDA;
        }
    }

    if (cudaStreamSynchronize(st) != cudaSuccess) {
        set_error(eng, "cudaStreamSynchronize failed in infer");
        return S2MEL_ERR_CUDA;
    }

    eng->last_T_gen = T_gen;
    if (out_T_gen) *out_T_gen = T_gen;
    return S2MEL_OK;
}

} /* extern "C" */
