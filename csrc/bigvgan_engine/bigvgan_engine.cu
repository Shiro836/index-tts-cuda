#include "bigvgan_engine.h"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

constexpr int kStageCIn[BIGVGAN_NUM_STAGES]  = {1536, 768, 384, 192, 96, 48};
constexpr int kStageCOut[BIGVGAN_NUM_STAGES] = {768,  384, 192, 96,  48, 24};
constexpr int kStageU[BIGVGAN_NUM_STAGES]    = {4,    4,   2,   2,   2,  2};
constexpr int kStageKUp[BIGVGAN_NUM_STAGES]  = {8,    8,   4,   4,   4,  4};
constexpr int kRbKernel[BIGVGAN_NUM_RESBLOCKS] = {3, 7, 11};
constexpr int kRbDilation[BIGVGAN_NUM_DILATIONS] = {1, 3, 5};

// Fixed 24 MiB FP16 im2col / ConvTranspose pair scratch workspace (12,582,912 half elements).
// Keeps VRAM bounded regardless of max_mel_frames while running 1-2 tiles per conv for 4s clips.
constexpr size_t kColWorkspaceHalfs = 12ULL * 1024ULL * 1024ULL;

// Constant memory for 12-tap Kaiser-windowed sinc filters:
// c_up_filter_2x holds 2.0f * up_filter[0..11]; c_down_filter holds down_filter[0..11].
__constant__ float c_up_filter_2x[BIGVGAN_FILTER_SIZE];
__constant__ float c_down_filter[BIGVGAN_FILTER_SIZE];

#define CUDA_CHECK_RET(expr)                                                   \
    do {                                                                       \
        cudaError_t _err = (expr);                                             \
        if (_err != cudaSuccess) {                                             \
            fprintf(stderr, "[BigVGANEngine] CUDA error %s at %s:%d\n",        \
                    cudaGetErrorString(_err), __FILE__, __LINE__);             \
            return -1;                                                         \
        }                                                                      \
    } while (0)

#define CUBLAS_CHECK_RET(expr)                                                 \
    do {                                                                       \
        cublasStatus_t _st = (expr);                                           \
        if (_st != CUBLAS_STATUS_SUCCESS) {                                    \
            fprintf(stderr, "[BigVGANEngine] cuBLAS error %d at %s:%d\n",      \
                    (int)_st, __FILE__, __LINE__);                             \
            return -2;                                                         \
        }                                                                      \
    } while (0)

// Safe host FP32 -> FP16 conversion (clamps to finite FP16 range, IEEE RNE via __float2half).
static inline __half host_f32_to_f16(float v) {
    if (v > 65500.0f) v = 65500.0f;
    else if (v < -65500.0f) v = -65500.0f;
    return __float2half(v);
}

static __device__ __forceinline__ __half dev_f32_to_f16(float v) {
    v = fminf(fmaxf(v, -65500.0f), 65500.0f);
    return __float2half_rn(v);
}

// -----------------------------------------------------------------------------
// Fused Anti-Aliased SnakeBeta Activation Kernel:
//   UpSample1d(ratio=2, k=12, replicate pad)
//   -> SnakeBeta(u + inv_beta * sin^2(u * alpha))
//   -> DownSample1d(ratio=2, k=12, replicate pad)
//
// 100% mathematically exact match to PyTorch TorchActivation1d, fully coalesced
// along time T, zero intermediate global memory, 3.17 KB shared memory/block.
// -----------------------------------------------------------------------------
template <bool OUT_FP16, bool ADD_BIAS>
__global__ void anti_alias_snakebeta_kernel(
    const float* __restrict__ x,          // [C, T] FP32
    const float* __restrict__ bias,       // [C] FP32 (used iff ADD_BIAS)
    const float* __restrict__ alpha,      // [C] FP32 (exp(raw_alpha))
    const float* __restrict__ inv_beta,   // [C] FP32 (1/(exp(raw_beta)+1e-9))
    void* __restrict__ out,               // [C, T] __half if OUT_FP16 else float
    int C,
    int T
) {
    constexpr int BLOCK_T = 256;
    constexpr int SMEM_X_LEN = BLOCK_T + 12;     // 268 floats
    constexpr int SMEM_V_LEN = 2 * BLOCK_T + 12; // 524 floats

    __shared__ float smem_x[SMEM_X_LEN];
    __shared__ float smem_v[SMEM_V_LEN];

    const int c = blockIdx.y;
    const int t0 = blockIdx.x * BLOCK_T;
    const int tx = threadIdx.x;

    const float* x_c = x + (size_t)c * T;
    const float bias_c = ADD_BIAS ? bias[c] : 0.0f;
    const float alpha_c = alpha[c];
    const float inv_beta_c = inv_beta[c];

    // 1. Coalesced load of x[t0 - 6 .. t0 + BLOCK_T + 5] with replicate boundary clamp
    for (int i = tx; i < SMEM_X_LEN; i += BLOCK_T) {
        int xi = t0 - 6 + i;
        if (xi < 0) xi = 0;
        else if (xi >= T) xi = T - 1;
        float val = x_c[xi];
        if (ADD_BIAS) val += bias_c;
        smem_x[i] = val;
    }
    __syncthreads();

    // 2. Compute upsampled + SnakeBeta activated values v[j] for j_raw in [2*t0-6 .. 2*t0+2*BLOCK_T+5]
    const int two_T_minus_1 = 2 * T - 1;
    const int j_base = 2 * t0 - 6;
    for (int idx = tx; idx < SMEM_V_LEN; idx += BLOCK_T) {
        int j = j_base + idx;
        if (j < 0) j = 0;
        else if (j > two_T_minus_1) j = two_T_minus_1;

        int k = j >> 1;
        int pos = k - t0 + 6; // guaranteed in [3, BLOCK_T + 8]

        float u;
        if ((j & 1) == 0) {
            // Even upsample phase: odd filter taps (1,3,5,7,9,11) * 2
            u = c_up_filter_2x[1]  * smem_x[pos + 2]
              + c_up_filter_2x[3]  * smem_x[pos + 1]
              + c_up_filter_2x[5]  * smem_x[pos]
              + c_up_filter_2x[7]  * smem_x[pos - 1]
              + c_up_filter_2x[9]  * smem_x[pos - 2]
              + c_up_filter_2x[11] * smem_x[pos - 3];
        } else {
            // Odd upsample phase: even filter taps (0,2,4,6,8,10) * 2
            u = c_up_filter_2x[0]  * smem_x[pos + 3]
              + c_up_filter_2x[2]  * smem_x[pos + 2]
              + c_up_filter_2x[4]  * smem_x[pos + 1]
              + c_up_filter_2x[6]  * smem_x[pos]
              + c_up_filter_2x[8]  * smem_x[pos - 1]
              + c_up_filter_2x[10] * smem_x[pos - 2];
        }

        float s = sinf(u * alpha_c);
        smem_v[idx] = u + inv_beta_c * (s * s);
    }
    __syncthreads();

    // 3. Downsample 12-tap FIR with stride 2 and coalesced store
    const int t = t0 + tx;
    if (t < T) {
        const int v_off = 2 * tx + 1;
        float acc = 0.0f;
        #pragma unroll
        for (int f = 0; f < BIGVGAN_FILTER_SIZE; ++f) {
            acc += c_down_filter[f] * smem_v[v_off + f];
        }
        if (OUT_FP16) {
            reinterpret_cast<__half*>(out)[(size_t)c * T + t] = dev_f32_to_f16(acc);
        } else {
            reinterpret_cast<float*>(out)[(size_t)c * T + t] = acc;
        }
    }
}

// -----------------------------------------------------------------------------
// Shared-memory im2col for 1D dilated Conv1d -> FP16 [C_in * k, lda]
// Reads each input element ONCE into shared memory (up to 11x read reduction).
// -----------------------------------------------------------------------------
template <typename IN_T, int K_SIZE>
__global__ void im2col1d_to_fp16_kernel(
    const IN_T* __restrict__ x,      // [C_in, T]
    __half* __restrict__ col,        // [C_in * K_SIZE, lda]
    int C_in,
    int T,
    int d,
    int t_start,
    int tile_T,
    int lda
) {
    constexpr int BLOCK_T = 256;
    // Max halo: K_SIZE=11, d=5 => pad=25 => 256 + 50 = 306 halfs
    __shared__ __half smem[320];

    const int c = blockIdx.y;
    const int tl0 = blockIdx.x * BLOCK_T;
    const int tg0 = t_start + tl0;
    const int pad = ((K_SIZE - 1) >> 1) * d;
    const int valid_block = min(BLOCK_T, tile_T - tl0);
    const int smem_len = valid_block + 2 * pad;

    const IN_T* x_c = x + (size_t)c * T;
    const __half zero_h = __float2half(0.0f);

    for (int i = threadIdx.x; i < smem_len; i += BLOCK_T) {
        int tg = tg0 - pad + i;
        if (tg >= 0 && tg < T) {
            if constexpr (std::is_same<IN_T, float>::value) {
                smem[i] = dev_f32_to_f16(x_c[tg]);
            } else {
                smem[i] = x_c[tg];
            }
        } else {
            smem[i] = zero_h;
        }
    }
    __syncthreads();

    const int tl = tl0 + threadIdx.x;
    if (tl < tile_T) {
        __half* col_ptr = col + (size_t)(c * K_SIZE) * lda + tl;
        #pragma unroll
        for (int m = 0; m < K_SIZE; ++m) {
            col_ptr[(size_t)m * lda] = smem[threadIdx.x + m * d];
        }
    }
}

// -----------------------------------------------------------------------------
// ConvTranspose1d helper 1: pack adjacent input pairs [x[:, q-1], x[:, q]] into
// FP16 matrix X_pair[2 * C_in, lda] for q in [q_start, q_start + tile_Q).
// -----------------------------------------------------------------------------
__global__ void pack_conv_transpose_pair_kernel(
    const float* __restrict__ x,     // [C_in, T_in] FP32
    __half* __restrict__ x_pair,     // [2 * C_in, lda] FP16
    int C_in,
    int T_in,
    int q_start,
    int tile_Q,
    int lda
) {
    const int c = blockIdx.y;
    const int ql = blockIdx.x * blockDim.x + threadIdx.x;
    if (ql >= tile_Q) return;

    const int qg = q_start + ql;
    const float* x_c = x + (size_t)c * T_in;
    const __half zero_h = __float2half(0.0f);

    __half v_prev = (qg - 1 >= 0 && qg - 1 < T_in) ? dev_f32_to_f16(x_c[qg - 1]) : zero_h;
    __half v_curr = (qg >= 0 && qg < T_in)         ? dev_f32_to_f16(x_c[qg])     : zero_h;

    x_pair[(size_t)c * lda + ql] = v_prev;
    x_pair[(size_t)(C_in + c) * lda + ql] = v_curr;
}

// -----------------------------------------------------------------------------
// ConvTranspose1d helper 2: unpack Y_tmp[C_out * u, T_in + 1] + bias -> y[C_out, T_out]
// using shared memory for 100% coalesced reads and writes.
// -----------------------------------------------------------------------------
template <int U_RATE>
__global__ void unpack_conv_transpose_bias_kernel(
    const float* __restrict__ y_tmp, // [C_out * U_RATE, Q_total] FP32
    const float* __restrict__ bias,  // [C_out] FP32
    float* __restrict__ y,           // [C_out, T_out] FP32
    int C_out,
    int Q_total,
    int T_out
) {
    constexpr int BLOCK_T = 256;
    constexpr int PAD = U_RATE / 2;
    constexpr int SHIFT = (U_RATE == 4) ? 2 : 1;
    constexpr int MAX_NQ = (BLOCK_T / U_RATE) + 2; // 66 for u=4, 130 for u=2
    constexpr int SMEM_STRIDE = MAX_NQ;

    __shared__ float smem[U_RATE * SMEM_STRIDE];

    const int c_o = blockIdx.y;
    const int t0 = blockIdx.x * BLOCK_T;
    const int tx = threadIdx.x;

    const int q_min = (t0 + PAD) >> SHIFT;
    const int t_end = min(t0 + BLOCK_T - 1, T_out - 1);
    const int q_max = (t_end + PAD) >> SHIFT;
    const int num_q = q_max - q_min + 1;

    // Coalesced load of all U_RATE phase rows for [q_min .. q_max]
    const int total_load = U_RATE * num_q;
    for (int i = tx; i < total_load; i += BLOCK_T) {
        int r = i / num_q;
        int qi = i - r * num_q;
        smem[r * SMEM_STRIDE + qi] = y_tmp[(size_t)(c_o * U_RATE + r) * Q_total + (q_min + qi)];
    }
    __syncthreads();

    const int t = t0 + tx;
    if (t < T_out) {
        const int s_o = t + PAD;
        const int q = s_o >> SHIFT;
        const int r = s_o & (U_RATE - 1);
        y[(size_t)c_o * T_out + t] = smem[r * SMEM_STRIDE + (q - q_min)] + bias[c_o];
    }
}

// -----------------------------------------------------------------------------
// Fused elementwise bias / residual / stage-averaging kernels (all 100% FP32)
// -----------------------------------------------------------------------------
__global__ void add_bias_inplace_kernel(
    float* __restrict__ y,           // [C, T]
    const float* __restrict__ bias,  // [C]
    int C,
    int T
) {
    const int c = blockIdx.y;
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < T) {
        y[(size_t)c * T + t] += bias[c];
    }
}

// dst = residual + dst + bias
__global__ void add_residual_bias_kernel(
    float* __restrict__ dst,             // [C, T]
    const float* __restrict__ residual,  // [C, T]
    const float* __restrict__ bias,      // [C]
    int C,
    int T
) {
    const int c = blockIdx.y;
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < T) {
        const size_t idx = (size_t)c * T + t;
        dst[idx] = residual[idx] + dst[idx] + bias[c];
    }
}

// xs += x_cur + bias
__global__ void accum_xs_bias_kernel(
    float* __restrict__ xs,          // [C, T]
    const float* __restrict__ x_cur, // [C, T]
    const float* __restrict__ bias,  // [C]
    int C,
    int T
) {
    const int c = blockIdx.y;
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < T) {
        const size_t idx = (size_t)c * T + t;
        xs[idx] += x_cur[idx] + bias[c];
    }
}

// dst = (xs + x_cur + bias) * (1.0f / 3.0f)
__global__ void finalize_stage_kernel(
    float* __restrict__ dst,         // [C, T]
    const float* __restrict__ xs,    // [C, T]
    const float* __restrict__ x_cur, // [C, T]
    const float* __restrict__ bias,  // [C]
    int C,
    int T
) {
    const int c = blockIdx.y;
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < T) {
        const size_t idx = (size_t)c * T + t;
        dst[idx] = (xs[idx] + x_cur[idx] + bias[c]) * (1.0f / 3.0f);
    }
}

// -----------------------------------------------------------------------------
// Direct FP32 Conv1d(24 -> 1, k=7, pad=3, bias=False) + clamp(-1.0, 1.0)
// -----------------------------------------------------------------------------
__global__ void conv_post_clamp_kernel(
    const float* __restrict__ x,     // [24, T_wav] FP32
    const float* __restrict__ w,     // [24, 7] FP32
    float* __restrict__ wav_out,     // [T_wav] FP32
    int T_wav
) {
    constexpr int BLOCK_T = 256;
    constexpr int C_IN = 24;
    constexpr int K = 7;
    constexpr int PAD = 3;

    __shared__ float smem_x[BLOCK_T + 2 * PAD];
    __shared__ float smem_w[C_IN * K];

    const int tx = threadIdx.x;
    const int t0 = blockIdx.x * BLOCK_T;

    if (tx < C_IN * K) {
        smem_w[tx] = w[tx];
    }
    __syncthreads();

    float acc = 0.0f;
    const int valid_block = min(BLOCK_T, T_wav - t0);
    const int smem_len = valid_block + 2 * PAD;

    for (int c = 0; c < C_IN; ++c) {
        const float* x_c = x + (size_t)c * T_wav;
        for (int i = tx; i < smem_len; i += BLOCK_T) {
            int tg = t0 - PAD + i;
            smem_x[i] = (tg >= 0 && tg < T_wav) ? x_c[tg] : 0.0f;
        }
        __syncthreads();

        if (tx < valid_block) {
            const float* wc = smem_w + c * K;
            #pragma unroll
            for (int m = 0; m < K; ++m) {
                acc += wc[m] * smem_x[tx + m];
            }
        }
        __syncthreads();
    }

    const int t = t0 + tx;
    if (t < T_wav) {
        wav_out[t] = fminf(fmaxf(acc, -1.0f), 1.0f);
    }
}

struct UpsampleWeights {
    __half* w_packed = nullptr; // [C_out * u, 2 * C_in] FP16
    float*  b = nullptr;        // [C_out] FP32
    bool    loaded = false;
};

struct ResblockDilationWeights {
    float*  act1_alpha = nullptr;    // [C] FP32
    float*  act1_inv_beta = nullptr; // [C] FP32
    __half* conv1_w = nullptr;       // [C, C * k] FP16
    float*  conv1_b = nullptr;       // [C] FP32
    float*  act2_alpha = nullptr;    // [C] FP32
    float*  act2_inv_beta = nullptr; // [C] FP32
    __half* conv2_w = nullptr;       // [C, C * k] FP16
    float*  conv2_b = nullptr;       // [C] FP32
    bool    loaded = false;
};

} // namespace

struct BigVGANEngine {
    cublasHandle_t cublas = nullptr;

    // Weights
    bool filters_loaded = false;
    bool pre_post_loaded = false;

    __half* conv_pre_w = nullptr;       // [1536, 80 * 7] FP16
    float*  conv_pre_b = nullptr;       // [1536] FP32
    float*  post_act_alpha = nullptr;   // [24] FP32
    float*  post_act_inv_beta = nullptr;// [24] FP32
    float*  conv_post_w = nullptr;      // [24 * 7] FP32

    UpsampleWeights ups[BIGVGAN_NUM_STAGES];
    ResblockDilationWeights rb[BIGVGAN_NUM_STAGES][BIGVGAN_NUM_RESBLOCKS][BIGVGAN_NUM_DILATIONS];

    size_t weight_vram_bytes = 0;

    // Reusable ping-pong activation arena
    int    max_mel_frames = 0;
    size_t arena_vram_bytes = 0;

    float*  buf_a = nullptr;    // [6144 * max_mel_frames + 4096] FP32
    float*  buf_b = nullptr;    // [6144 * max_mel_frames + 4096] FP32
    float*  buf_c = nullptr;    // [6144 * max_mel_frames + 4096] FP32
    float*  buf_d = nullptr;    // [6144 * max_mel_frames + 4096] FP32
    __half* buf_half = nullptr; // [6144 * max_mel_frames] FP16
    __half* buf_col = nullptr;  // [kColWorkspaceHalfs] FP16 (fixed 24 MiB)
    float*  buf_mel = nullptr;  // [80 * max_mel_frames] FP32
    float*  buf_wav = nullptr;  // [256 * max_mel_frames] FP32
};

static int alloc_arena(BigVGANEngine* eng, int max_mel_frames) {
    if (max_mel_frames <= 0) max_mel_frames = 1024;
    if (eng->buf_a && eng->max_mel_frames >= max_mel_frames) {
        return 0;
    }

    // Free old dynamic buffers (keep buf_col if already allocated)
    if (eng->buf_a)    { cudaFree(eng->buf_a);    eng->buf_a = nullptr; }
    if (eng->buf_b)    { cudaFree(eng->buf_b);    eng->buf_b = nullptr; }
    if (eng->buf_c)    { cudaFree(eng->buf_c);    eng->buf_c = nullptr; }
    if (eng->buf_d)    { cudaFree(eng->buf_d);    eng->buf_d = nullptr; }
    if (eng->buf_half) { cudaFree(eng->buf_half); eng->buf_half = nullptr; }
    if (eng->buf_mel)  { cudaFree(eng->buf_mel);  eng->buf_mel = nullptr; }
    if (eng->buf_wav)  { cudaFree(eng->buf_wav);  eng->buf_wav = nullptr; }

    const size_t act_floats = 6144ULL * (size_t)max_mel_frames + 4096ULL;
    const size_t act_bytes = act_floats * sizeof(float);
    const size_t half_bytes = 6144ULL * (size_t)max_mel_frames * sizeof(__half);
    const size_t col_bytes = kColWorkspaceHalfs * sizeof(__half);
    const size_t mel_bytes = (size_t)BIGVGAN_NUM_MELS * (size_t)max_mel_frames * sizeof(float);
    const size_t wav_bytes = (size_t)BIGVGAN_HOP_SIZE * (size_t)max_mel_frames * sizeof(float);

    CUDA_CHECK_RET(cudaMalloc(&eng->buf_a, act_bytes));
    CUDA_CHECK_RET(cudaMalloc(&eng->buf_b, act_bytes));
    CUDA_CHECK_RET(cudaMalloc(&eng->buf_c, act_bytes));
    CUDA_CHECK_RET(cudaMalloc(&eng->buf_d, act_bytes));
    CUDA_CHECK_RET(cudaMalloc(&eng->buf_half, half_bytes));
    if (!eng->buf_col) {
        CUDA_CHECK_RET(cudaMalloc(&eng->buf_col, col_bytes));
    }
    CUDA_CHECK_RET(cudaMalloc(&eng->buf_mel, mel_bytes));
    CUDA_CHECK_RET(cudaMalloc(&eng->buf_wav, wav_bytes));

    eng->max_mel_frames = max_mel_frames;
    eng->arena_vram_bytes = 4ULL * act_bytes + half_bytes + col_bytes + mel_bytes + wav_bytes;
    return 0;
}

static int upload_f32(float** dst, const float* src, size_t count, int is_device, size_t* vram_counter) {
    const size_t bytes = count * sizeof(float);
    if (!*dst) {
        CUDA_CHECK_RET(cudaMalloc(dst, bytes));
        *vram_counter += bytes;
    }
    CUDA_CHECK_RET(cudaMemcpy(*dst, src, bytes,
                              is_device ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice));
    return 0;
}

static int upload_f32_as_f16(__half** dst, const float* src, size_t count, int is_device, size_t* vram_counter) {
    const size_t bytes = count * sizeof(__half);
    if (!*dst) {
        CUDA_CHECK_RET(cudaMalloc(dst, bytes));
        *vram_counter += bytes;
    }
    std::vector<float> host_f32;
    const float* src_h = src;
    if (is_device) {
        host_f32.resize(count);
        CUDA_CHECK_RET(cudaMemcpy(host_f32.data(), src, count * sizeof(float), cudaMemcpyDeviceToHost));
        src_h = host_f32.data();
    }
    std::vector<__half> host_f16(count);
    for (size_t i = 0; i < count; ++i) {
        host_f16[i] = host_f32_to_f16(src_h[i]);
    }
    CUDA_CHECK_RET(cudaMemcpy(*dst, host_f16.data(), bytes, cudaMemcpyHostToDevice));
    return 0;
}

static int run_conv1d_fp16(
    BigVGANEngine* eng,
    const void* x,          // [C_in, T] (float* if x_is_fp32 else __half*)
    bool x_is_fp32,
    const __half* w,        // [C_out, C_in * k] FP16
    float* y,               // [C_out, T] FP32
    int C_in,
    int C_out,
    int T,
    int k,
    int d,
    float beta,
    cudaStream_t stream
) {
    const int K = C_in * k;
    int max_tile = (int)(kColWorkspaceHalfs / (size_t)K);
    max_tile = (max_tile / 16) * 16;
    if (max_tile < 16) {
        fprintf(stderr, "[BigVGANEngine] K=%d exceeds col workspace\n", K);
        return -3;
    }

    const float alpha = 1.0f;
    for (int t_start = 0; t_start < T; t_start += max_tile) {
        const int tile_T = std::min(max_tile, T - t_start);
        const int lda = (tile_T + 15) & ~15;

        dim3 grid((tile_T + 255) / 256, C_in);
        dim3 block(256);

        if (x_is_fp32) {
            const float* xf = reinterpret_cast<const float*>(x);
            if (k == 7) {
                im2col1d_to_fp16_kernel<float, 7><<<grid, block, 0, stream>>>(
                    xf, eng->buf_col, C_in, T, d, t_start, tile_T, lda);
            } else if (k == 3) {
                im2col1d_to_fp16_kernel<float, 3><<<grid, block, 0, stream>>>(
                    xf, eng->buf_col, C_in, T, d, t_start, tile_T, lda);
            } else if (k == 11) {
                im2col1d_to_fp16_kernel<float, 11><<<grid, block, 0, stream>>>(
                    xf, eng->buf_col, C_in, T, d, t_start, tile_T, lda);
            } else {
                return -4;
            }
        } else {
            const __half* xh = reinterpret_cast<const __half*>(x);
            if (k == 3) {
                im2col1d_to_fp16_kernel<__half, 3><<<grid, block, 0, stream>>>(
                    xh, eng->buf_col, C_in, T, d, t_start, tile_T, lda);
            } else if (k == 7) {
                im2col1d_to_fp16_kernel<__half, 7><<<grid, block, 0, stream>>>(
                    xh, eng->buf_col, C_in, T, d, t_start, tile_T, lda);
            } else if (k == 11) {
                im2col1d_to_fp16_kernel<__half, 11><<<grid, block, 0, stream>>>(
                    xh, eng->buf_col, C_in, T, d, t_start, tile_T, lda);
            } else {
                return -4;
            }
        }

        // Row-major Y_tile[C_out, tile_T] = W[C_out, K] @ col[K, tile_T]
        // Column-major: C[tile_T, C_out] = A[tile_T, K] @ B[K, C_out]
        CUBLAS_CHECK_RET(cublasGemmEx(
            eng->cublas,
            CUBLAS_OP_N, CUBLAS_OP_N,
            tile_T, C_out, K,
            &alpha,
            eng->buf_col, CUDA_R_16F, lda,
            w, CUDA_R_16F, K,
            &beta,
            y + t_start, CUDA_R_32F, T,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP
        ));
    }
    return 0;
}

static int run_conv_transpose_stage(
    BigVGANEngine* eng,
    int stage,
    const float* x,   // [C_in, T_in] FP32
    float* y_tmp,     // [C_out * u, T_in + 1] FP32 scratch
    float* y_out,     // [C_out, T_in * u] FP32
    int T_in,
    cudaStream_t stream
) {
    const int C_in  = kStageCIn[stage];
    const int C_out = kStageCOut[stage];
    const int u     = kStageU[stage];
    const int K     = 2 * C_in;
    const int M     = C_out * u;
    const int Q_tot = T_in + 1;
    const int T_out = T_in * u;

    int max_tile_Q = (int)(kColWorkspaceHalfs / (size_t)K);
    max_tile_Q = (max_tile_Q / 16) * 16;
    if (max_tile_Q < 16) return -3;

    const float alpha = 1.0f;
    const float beta = 0.0f;

    for (int q_start = 0; q_start < Q_tot; q_start += max_tile_Q) {
        const int tile_Q = std::min(max_tile_Q, Q_tot - q_start);
        const int lda = (tile_Q + 15) & ~15;

        dim3 grid((tile_Q + 255) / 256, C_in);
        dim3 block(256);
        pack_conv_transpose_pair_kernel<<<grid, block, 0, stream>>>(
            x, eng->buf_col, C_in, T_in, q_start, tile_Q, lda);

        // Row-major Y_tmp[C_out*u, tile_Q] = W_up[C_out*u, 2*C_in] @ X_pair[2*C_in, tile_Q]
        CUBLAS_CHECK_RET(cublasGemmEx(
            eng->cublas,
            CUBLAS_OP_N, CUBLAS_OP_N,
            tile_Q, M, K,
            &alpha,
            eng->buf_col, CUDA_R_16F, lda,
            eng->ups[stage].w_packed, CUDA_R_16F, K,
            &beta,
            y_tmp + q_start, CUDA_R_32F, Q_tot,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP
        ));
    }

    dim3 ugrid((T_out + 255) / 256, C_out);
    dim3 ublock(256);
    if (u == 4) {
        unpack_conv_transpose_bias_kernel<4><<<ugrid, ublock, 0, stream>>>(
            y_tmp, eng->ups[stage].b, y_out, C_out, Q_tot, T_out);
    } else {
        unpack_conv_transpose_bias_kernel<2><<<ugrid, ublock, 0, stream>>>(
            y_tmp, eng->ups[stage].b, y_out, C_out, Q_tot, T_out);
    }
    return 0;
}

extern "C" {

BigVGANEngine* bigvgan_engine_create(int max_mel_frames) {
    if (max_mel_frames <= 0) max_mel_frames = 1024;
    BigVGANEngine* eng = new (std::nothrow) BigVGANEngine();
    if (!eng) return nullptr;

    if (cublasCreate(&eng->cublas) != CUBLAS_STATUS_SUCCESS) {
        delete eng;
        return nullptr;
    }
    cublasSetMathMode(eng->cublas, CUBLAS_DEFAULT_MATH);

    if (alloc_arena(eng, max_mel_frames) != 0) {
        bigvgan_engine_destroy(eng);
        return nullptr;
    }
    return eng;
}

void bigvgan_engine_destroy(BigVGANEngine* eng) {
    if (!eng) return;

    auto safe_free = [](auto*& p) {
        if (p) { cudaFree(p); p = nullptr; }
    };

    safe_free(eng->conv_pre_w);
    safe_free(eng->conv_pre_b);
    safe_free(eng->post_act_alpha);
    safe_free(eng->post_act_inv_beta);
    safe_free(eng->conv_post_w);

    for (int s = 0; s < BIGVGAN_NUM_STAGES; ++s) {
        safe_free(eng->ups[s].w_packed);
        safe_free(eng->ups[s].b);
        for (int b = 0; b < BIGVGAN_NUM_RESBLOCKS; ++b) {
            for (int d = 0; d < BIGVGAN_NUM_DILATIONS; ++d) {
                auto& r = eng->rb[s][b][d];
                safe_free(r.act1_alpha);
                safe_free(r.act1_inv_beta);
                safe_free(r.conv1_w);
                safe_free(r.conv1_b);
                safe_free(r.act2_alpha);
                safe_free(r.act2_inv_beta);
                safe_free(r.conv2_w);
                safe_free(r.conv2_b);
            }
        }
    }

    safe_free(eng->buf_a);
    safe_free(eng->buf_b);
    safe_free(eng->buf_c);
    safe_free(eng->buf_d);
    safe_free(eng->buf_half);
    safe_free(eng->buf_col);
    safe_free(eng->buf_mel);
    safe_free(eng->buf_wav);

    if (eng->cublas) {
        cublasDestroy(eng->cublas);
        eng->cublas = nullptr;
    }
    delete eng;
}

size_t bigvgan_engine_vram_bytes(const BigVGANEngine* eng) {
    if (!eng) return 0;
    return eng->weight_vram_bytes + eng->arena_vram_bytes;
}

int bigvgan_engine_set_filters(
    BigVGANEngine* eng,
    const float* up_filter_12,
    const float* down_filter_12
) {
    if (!eng || !up_filter_12 || !down_filter_12) return -1;
    float up2x[BIGVGAN_FILTER_SIZE];
    for (int i = 0; i < BIGVGAN_FILTER_SIZE; ++i) {
        up2x[i] = 2.0f * up_filter_12[i];
    }
    CUDA_CHECK_RET(cudaMemcpyToSymbol(c_up_filter_2x, up2x, sizeof(up2x)));
    CUDA_CHECK_RET(cudaMemcpyToSymbol(c_down_filter, down_filter_12, BIGVGAN_FILTER_SIZE * sizeof(float)));
    eng->filters_loaded = true;
    return 0;
}

int bigvgan_engine_set_pre_post(
    BigVGANEngine* eng,
    const float* conv_pre_w,
    const float* conv_pre_b,
    const float* post_act_alpha,
    const float* post_act_inv_beta,
    const float* conv_post_w,
    int is_device
) {
    if (!eng || !conv_pre_w || !conv_pre_b || !post_act_alpha || !post_act_inv_beta || !conv_post_w) {
        return -1;
    }
    const size_t pre_w_cnt = (size_t)BIGVGAN_INIT_CHANNELS * BIGVGAN_NUM_MELS * 7;
    if (upload_f32_as_f16(&eng->conv_pre_w, conv_pre_w, pre_w_cnt, is_device, &eng->weight_vram_bytes) != 0) return -1;
    if (upload_f32(&eng->conv_pre_b, conv_pre_b, BIGVGAN_INIT_CHANNELS, is_device, &eng->weight_vram_bytes) != 0) return -1;
    if (upload_f32(&eng->post_act_alpha, post_act_alpha, 24, is_device, &eng->weight_vram_bytes) != 0) return -1;
    if (upload_f32(&eng->post_act_inv_beta, post_act_inv_beta, 24, is_device, &eng->weight_vram_bytes) != 0) return -1;
    if (upload_f32(&eng->conv_post_w, conv_post_w, 24 * 7, is_device, &eng->weight_vram_bytes) != 0) return -1;

    eng->pre_post_loaded = true;
    return 0;
}

int bigvgan_engine_set_upsample(
    BigVGANEngine* eng,
    int stage,
    const float* weight_ci_co_k,
    const float* bias_co,
    int is_device
) {
    if (!eng || stage < 0 || stage >= BIGVGAN_NUM_STAGES || !weight_ci_co_k || !bias_co) {
        return -1;
    }
    const int C_in  = kStageCIn[stage];
    const int C_out = kStageCOut[stage];
    const int u     = kStageU[stage];
    const int k     = kStageKUp[stage]; // == 2 * u
    const size_t raw_cnt = (size_t)C_in * C_out * k;

    std::vector<float> host_raw;
    const float* raw = weight_ci_co_k;
    if (is_device) {
        host_raw.resize(raw_cnt);
        CUDA_CHECK_RET(cudaMemcpy(host_raw.data(), weight_ci_co_k, raw_cnt * sizeof(float), cudaMemcpyDeviceToHost));
        raw = host_raw.data();
    }

    // Pack [C_in, C_out, 2*u] -> [C_out * u, 2 * C_in] FP16:
    //   row (c_o * u + r): [ W[0..C_in-1, c_o, u + r],  W[0..C_in-1, c_o, r] ]
    const size_t M = (size_t)C_out * u;
    const size_t K = (size_t)2 * C_in;
    std::vector<__half> packed(M * K);
    for (int c_o = 0; c_o < C_out; ++c_o) {
        for (int r = 0; r < u; ++r) {
            __half* row = packed.data() + (size_t)(c_o * u + r) * K;
            for (int c_i = 0; c_i < C_in; ++c_i) {
                const float* w_ci_co = raw + ((size_t)c_i * C_out + c_o) * k;
                row[c_i]        = host_f32_to_f16(w_ci_co[u + r]);
                row[C_in + c_i] = host_f32_to_f16(w_ci_co[r]);
            }
        }
    }

    auto& up = eng->ups[stage];
    const size_t w_bytes = packed.size() * sizeof(__half);
    if (!up.w_packed) {
        CUDA_CHECK_RET(cudaMalloc(&up.w_packed, w_bytes));
        eng->weight_vram_bytes += w_bytes;
    }
    CUDA_CHECK_RET(cudaMemcpy(up.w_packed, packed.data(), w_bytes, cudaMemcpyHostToDevice));
    if (upload_f32(&up.b, bias_co, C_out, is_device, &eng->weight_vram_bytes) != 0) return -1;
    up.loaded = true;
    return 0;
}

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
) {
    if (!eng || stage < 0 || stage >= BIGVGAN_NUM_STAGES ||
        block < 0 || block >= BIGVGAN_NUM_RESBLOCKS ||
        d_idx < 0 || d_idx >= BIGVGAN_NUM_DILATIONS) {
        return -1;
    }
    if (!act1_alpha || !act1_inv_beta || !conv1_w || !conv1_b ||
        !act2_alpha || !act2_inv_beta || !conv2_w || !conv2_b) {
        return -1;
    }

    const int C = kStageCOut[stage];
    const int k = kRbKernel[block];
    const size_t w_cnt = (size_t)C * C * k;
    auto& r = eng->rb[stage][block][d_idx];

    if (upload_f32(&r.act1_alpha, act1_alpha, C, is_device, &eng->weight_vram_bytes) != 0) return -1;
    if (upload_f32(&r.act1_inv_beta, act1_inv_beta, C, is_device, &eng->weight_vram_bytes) != 0) return -1;
    if (upload_f32_as_f16(&r.conv1_w, conv1_w, w_cnt, is_device, &eng->weight_vram_bytes) != 0) return -1;
    if (upload_f32(&r.conv1_b, conv1_b, C, is_device, &eng->weight_vram_bytes) != 0) return -1;

    if (upload_f32(&r.act2_alpha, act2_alpha, C, is_device, &eng->weight_vram_bytes) != 0) return -1;
    if (upload_f32(&r.act2_inv_beta, act2_inv_beta, C, is_device, &eng->weight_vram_bytes) != 0) return -1;
    if (upload_f32_as_f16(&r.conv2_w, conv2_w, w_cnt, is_device, &eng->weight_vram_bytes) != 0) return -1;
    if (upload_f32(&r.conv2_b, conv2_b, C, is_device, &eng->weight_vram_bytes) != 0) return -1;

    r.loaded = true;
    return 0;
}

int bigvgan_engine_forward(
    BigVGANEngine* eng,
    const float* mel_in,
    int mel_is_device,
    int T_mel,
    float* wav_out,
    int wav_is_device,
    void* cuda_stream
) {
    if (!eng || !mel_in || !wav_out || T_mel <= 0) return -1;
    if (!eng->filters_loaded || !eng->pre_post_loaded) {
        fprintf(stderr, "[BigVGANEngine] Weights/filters not loaded\n");
        return -10;
    }
    for (int s = 0; s < BIGVGAN_NUM_STAGES; ++s) {
        if (!eng->ups[s].loaded) return -11;
        for (int b = 0; b < BIGVGAN_NUM_RESBLOCKS; ++b) {
            for (int d = 0; d < BIGVGAN_NUM_DILATIONS; ++d) {
                if (!eng->rb[s][b][d].loaded) return -12;
            }
        }
    }

    cudaStream_t stream = reinterpret_cast<cudaStream_t>(cuda_stream);
    if (T_mel > eng->max_mel_frames) {
        // Ensure prior stream work completes before reallocating arena
        CUDA_CHECK_RET(cudaStreamSynchronize(stream));
        int new_max = std::max(T_mel, eng->max_mel_frames + 256);
        if (alloc_arena(eng, new_max) != 0) return -13;
    }

    CUBLAS_CHECK_RET(cublasSetStream(eng->cublas, stream));

    // 1. Input mel [80, T_mel] FP32
    const float* d_mel = mel_in;
    if (!mel_is_device) {
        CUDA_CHECK_RET(cudaMemcpyAsync(
            eng->buf_mel, mel_in, (size_t)BIGVGAN_NUM_MELS * T_mel * sizeof(float),
            cudaMemcpyHostToDevice, stream));
        d_mel = eng->buf_mel;
    }

    // 2. conv_pre: Conv1d(80 -> 1536, k=7, pad=3, bias=True) -> buf_a [1536, T_mel]
    if (run_conv1d_fp16(eng, d_mel, true, eng->conv_pre_w, eng->buf_a,
                        BIGVGAN_NUM_MELS, BIGVGAN_INIT_CHANNELS, T_mel, 7, 1, 0.0f, stream) != 0) {
        return -20;
    }
    {
        dim3 grid((T_mel + 255) / 256, BIGVGAN_INIT_CHANNELS);
        add_bias_inplace_kernel<<<grid, 256, 0, stream>>>(
            eng->buf_a, eng->conv_pre_b, BIGVGAN_INIT_CHANNELS, T_mel);
    }

    // 3. 6 upsample + 3x AMPBlock1 stages
    int T_cur = T_mel;
    for (int s = 0; s < BIGVGAN_NUM_STAGES; ++s) {
        const int C = kStageCOut[s];
        const int u = kStageU[s];
        const int T_next = T_cur * u;

        // Upsample: buf_a [C_in, T_cur] -> y_tmp (buf_b) -> buf_a [C, T_next]
        // Note: buf_a is read in pack_conv_transpose_pair before unpack writes buf_a;
        // pack + GEMM finish writing all of buf_b before unpack starts on the same stream.
        if (run_conv_transpose_stage(eng, s, eng->buf_a, eng->buf_b, eng->buf_a, T_cur, stream) != 0) {
            return -21;
        }
        T_cur = T_next;

        dim3 grid_ct((T_cur + 255) / 256, C);
        dim3 block_ct(256);

        // 3 parallel AMPBlock1 resblocks averaged into buf_a
        for (int b = 0; b < BIGVGAN_NUM_RESBLOCKS; ++b) {
            const int k = kRbKernel[b];
            float* x_cur = (b == 0) ? eng->buf_b : eng->buf_c;

            for (int d_idx = 0; d_idx < BIGVGAN_NUM_DILATIONS; ++d_idx) {
                const int d = kRbDilation[d_idx];
                const auto& layer = eng->rb[s][b][d_idx];
                const float* a1_in = (d_idx == 0) ? eng->buf_a : x_cur;

                // act1: FP32 -> FP16 (buf_half)
                anti_alias_snakebeta_kernel<true, false><<<grid_ct, block_ct, 0, stream>>>(
                    a1_in, nullptr, layer.act1_alpha, layer.act1_inv_beta, eng->buf_half, C, T_cur);

                // conv1: FP16 (buf_half) -> FP32 (buf_d), bias1 fused into act2
                if (run_conv1d_fp16(eng, eng->buf_half, false, layer.conv1_w, eng->buf_d,
                                    C, C, T_cur, k, d, 0.0f, stream) != 0) {
                    return -22;
                }

                // act2 (fused + conv1_b): FP32 (buf_d) -> FP16 (buf_half)
                anti_alias_snakebeta_kernel<true, true><<<grid_ct, block_ct, 0, stream>>>(
                    eng->buf_d, layer.conv1_b, layer.act2_alpha, layer.act2_inv_beta, eng->buf_half, C, T_cur);

                // conv2: FP16 (buf_half) -> x_cur (beta=0 on d_idx=0, beta=1 residual add on d_idx=1,2)
                const float c2_beta = (d_idx == 0) ? 0.0f : 1.0f;
                if (run_conv1d_fp16(eng, eng->buf_half, false, layer.conv2_w, x_cur,
                                    C, C, T_cur, k, 1, c2_beta, stream) != 0) {
                    return -23;
                }

                // Residual + bias2 + block accumulation fusion
                if (d_idx == 0) {
                    add_residual_bias_kernel<<<grid_ct, block_ct, 0, stream>>>(
                        x_cur, eng->buf_a, layer.conv2_b, C, T_cur);
                } else if (d_idx == 1) {
                    add_bias_inplace_kernel<<<grid_ct, block_ct, 0, stream>>>(
                        x_cur, layer.conv2_b, C, T_cur);
                } else { // d_idx == 2
                    if (b == 0) {
                        add_bias_inplace_kernel<<<grid_ct, block_ct, 0, stream>>>(
                            eng->buf_b, layer.conv2_b, C, T_cur);
                    } else if (b == 1) {
                        accum_xs_bias_kernel<<<grid_ct, block_ct, 0, stream>>>(
                            eng->buf_b, x_cur, layer.conv2_b, C, T_cur);
                    } else { // b == 2
                        finalize_stage_kernel<<<grid_ct, block_ct, 0, stream>>>(
                            eng->buf_a, eng->buf_b, x_cur, layer.conv2_b, C, T_cur);
                    }
                }
            }
        }
    }

    // 4. activation_post: FP32 (buf_a) -> FP32 (buf_d), C=24, T=T_wav
    const int T_wav = T_cur; // == T_mel * 256
    {
        dim3 grid_post((T_wav + 255) / 256, 24);
        anti_alias_snakebeta_kernel<false, false><<<grid_post, 256, 0, stream>>>(
            eng->buf_a, nullptr, eng->post_act_alpha, eng->post_act_inv_beta, eng->buf_d, 24, T_wav);
    }

    // 5. conv_post + clamp(-1.0, 1.0): direct FP32 kernel -> wav_dst [T_wav]
    float* wav_dst = wav_is_device ? wav_out : eng->buf_wav;
    {
        dim3 grid_wav((T_wav + 255) / 256);
        conv_post_clamp_kernel<<<grid_wav, 256, 0, stream>>>(
            eng->buf_d, eng->conv_post_w, wav_dst, T_wav);
    }

    // 6. Copy back to host if requested
    if (!wav_is_device) {
        CUDA_CHECK_RET(cudaMemcpyAsync(
            wav_out, eng->buf_wav, (size_t)T_wav * sizeof(float),
            cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK_RET(cudaStreamSynchronize(stream));
    }

    cudaError_t launch_err = cudaGetLastError();
    if (launch_err != cudaSuccess) {
        fprintf(stderr, "[BigVGANEngine] Kernel error: %s\n", cudaGetErrorString(launch_err));
        return -30;
    }
    return 0;
}

} // extern "C"
