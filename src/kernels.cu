#include "kernels.h"

#include <cmath>
#include <cstring>

namespace {

constexpr int kThreads = 256;

struct F8 { float v[8]; };

__device__ __forceinline__ __half2 u32_as_half2(uint32_t u) {
    return __halves2half2(
        __ushort_as_half(static_cast<unsigned short>(u & 0xFFFFu)),
        __ushort_as_half(static_cast<unsigned short>(u >> 16)));
}

__device__ __forceinline__ F8 load8f(const float* p) {
    F8 r;
    const float4 a = __ldg(reinterpret_cast<const float4*>(p));
    const float4 b = __ldg(reinterpret_cast<const float4*>(p + 4));
    r.v[0] = a.x; r.v[1] = a.y; r.v[2] = a.z; r.v[3] = a.w;
    r.v[4] = b.x; r.v[5] = b.y; r.v[6] = b.z; r.v[7] = b.w;
    return r;
}

__device__ __forceinline__ void load4h(const __half* p,
                                       float& a, float& b, float& c, float& d) {
    const uint2 raw = __ldg(reinterpret_cast<const uint2*>(p));
    const float2 f0 = __half22float2(u32_as_half2(raw.x));
    const float2 f1 = __half22float2(u32_as_half2(raw.y));
    a = f0.x; b = f0.y; c = f1.x; d = f1.y;
}

// -----------------------------------------------------------------------------
// Q4_K GEMV, F32 activations/output. W uses the in-place repacked layout.
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(kThreads, 6)
gemv_q4k_f32_kernel(const Q4KBlock* __restrict__ W,
                    const float* __restrict__ x,
                    float* __restrict__ y,
                    int N, int K) {
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (row >= N) return;

    const int nb = K >> 8;
    const Q4KBlock* wrow = W + static_cast<size_t>(row) * nb;

    const int s        = lane >> 2;
    const int sc_byte  = (12 * s) >> 3;
    const int sc_shift = (12 * s) & 7;

    float acc = 0.0f;

#pragma unroll 1
    for (int kb = 0; kb < nb; ++kb) {
        const Q4KBlock* b = wrow + kb;

        const uint32_t q4 = __ldg(reinterpret_cast<const uint32_t*>(b->qs) + lane);
        const F8 xv = load8f(x + kb * 256 + lane * 8);

        const uint32_t dd = __ldg(reinterpret_cast<const uint32_t*>(b));
        const float d    = __half2float(__ushort_as_half(static_cast<unsigned short>(dd & 0xFFFFu)));
        const float dmin = __half2float(__ushort_as_half(static_cast<unsigned short>(dd >> 16)));

        const uint8_t* sp = b->scales + sc_byte;
        const uint32_t raw = static_cast<uint32_t>(sp[0]) |
                             (static_cast<uint32_t>(sp[1]) << 8);
        const uint32_t sm  = raw >> sc_shift;

        float dot = 0.0f;
        float sx  = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int q = static_cast<int>((q4 >> (4 * i)) & 0xFu);
            dot = fmaf(static_cast<float>(q), xv.v[i], dot);
            sx += xv.v[i];
        }

        const float s0 = d * static_cast<float>(static_cast<int>(sm & 63u));
        const float b0 = dmin * static_cast<float>(static_cast<int>((sm >> 6) & 63u));
        acc = fmaf(dot, s0, acc);
        acc = fmaf(-sx, b0, acc);
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_xor_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) y[row] = acc;
}

// -----------------------------------------------------------------------------
// Q8_1 activation quantization: one warp per 32-value block.
// q_i = round(x_i / d), d = amax/127.  xq: K int8, xd: K/32 floats.
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(kThreads)
quantize_q8_1_kernel(const float* __restrict__ x,
                     int8_t* __restrict__ xq,
                     float* __restrict__ xd,
                     int nsub) {
    const int lane = threadIdx.x & 31;
    const int gwarp = (blockIdx.x * kThreads + threadIdx.x) >> 5;
    if (gwarp >= nsub) return;

    const float v = x[gwarp * 32 + lane];
    float amax = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    const float d = amax > 0.0f ? (amax / 127.0f) : 1.0f;
    int q = __float2int_rn(v / d);
    q = max(-127, min(127, q));
    xq[gwarp * 32 + lane] = static_cast<int8_t>(q);
    if (lane == 0) xd[gwarp] = d;
}

// -----------------------------------------------------------------------------
// Q4_K x Q8_1 GEMV using DP4A, F32 output.
// Each lane has 8 weights in one 32-weight sub-block: two packed int32 words
// of q (0..15) and the matching 8 quantized activation bytes.
//   sum(q_i * x_i)  via 2x __dp4a
//   sum(x_i)        via 2x __dp4a with 0x01010101
// Then w*x = dx * (d*sc*sum(q*x) - dmin*m*sum(x)).
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(kThreads, 6)
gemv_q4k_f32_q8_kernel(const Q4KBlock* __restrict__ W,
                       const int8_t* __restrict__ xq,
                       const float* __restrict__ xd,
                       float* __restrict__ y,
                       int N, int K) {
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (row >= N) return;

    const int nb = K >> 8;
    const Q4KBlock* wrow = W + static_cast<size_t>(row) * nb;

    const int s        = lane >> 2;
    const int sc_byte  = (12 * s) >> 3;
    const int sc_shift = (12 * s) & 7;
    const int koff     = lane * 8;

    float acc = 0.0f;

#pragma unroll 1
    for (int kb = 0; kb < nb; ++kb) {
        const Q4KBlock* b = wrow + kb;

        const uint32_t q4 = __ldg(reinterpret_cast<const uint32_t*>(b->qs) + lane);
        const uint2 xw = __ldg(reinterpret_cast<const uint2*>(xq + kb * 256 + koff));
        const float dx = __ldg(xd + kb * 8 + s);

        const uint32_t lo = q4 & 0x0F0F0F0Fu;
        const uint32_t hi = (q4 >> 4) & 0x0F0F0F0Fu;
        const uint32_t qa = __byte_perm(lo, hi, 0x5140u); // n0 n1 n2 n3
        const uint32_t qb = __byte_perm(lo, hi, 0x7362u); // n4 n5 n6 n7

        int dot = __dp4a(static_cast<int>(qa), static_cast<int>(xw.x), 0);
        dot = __dp4a(static_cast<int>(qb), static_cast<int>(xw.y), dot);
        int sx = __dp4a(static_cast<int>(xw.x), 0x01010101, 0);
        sx = __dp4a(static_cast<int>(xw.y), 0x01010101, sx);

        const uint32_t dd = __ldg(reinterpret_cast<const uint32_t*>(b));
        const float d    = __half2float(__ushort_as_half(static_cast<unsigned short>(dd & 0xFFFFu)));
        const float dmin = __half2float(__ushort_as_half(static_cast<unsigned short>(dd >> 16)));

        const uint8_t* sp = b->scales + sc_byte;
        const uint32_t raw = static_cast<uint32_t>(sp[0]) |
                             (static_cast<uint32_t>(sp[1]) << 8);
        const uint32_t sm  = raw >> sc_shift;

        const float s0 = d * static_cast<float>(static_cast<int>(sm & 63u));
        const float b0 = dmin * static_cast<float>(static_cast<int>((sm >> 6) & 63u));

        acc = fmaf(static_cast<float>(dot) * dx, s0, acc);
        acc = fmaf(-static_cast<float>(sx) * dx, b0, acc);
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_xor_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) y[row] = acc;
}

__device__ __forceinline__ void quant32_lane(float v, int8_t* __restrict__ xq,
                                             float* __restrict__ xd,
                                             int idx, int block, int lane) {
    float amax = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    const float d = amax > 0.0f ? (amax / 127.0f) : 1.0f;
    int q = __float2int_rn(v / d);
    q = max(-127, min(127, q));
    xq[idx] = static_cast<int8_t>(q);
    if (lane == 0) xd[block] = d;
}

// -----------------------------------------------------------------------------
// Fused multi-matrix Q4_K x Q8_1 GEMV (up to 4 matrices, same K and x).
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(kThreads, 6)
gemv_q4k_f32_q8_multi_kernel(
        const Q4KBlock* __restrict__ W0, float* __restrict__ y0, int N0,
        const Q4KBlock* __restrict__ W1, float* __restrict__ y1, int N1,
        const Q4KBlock* __restrict__ W2, float* __restrict__ y2, int N2,
        const Q4KBlock* __restrict__ W3, float* __restrict__ y3, int N3,
        const int8_t* __restrict__ xq, const float* __restrict__ xd, int K) {
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int tot  = N0 + N1 + N2 + N3;
    if (row >= tot) return;

    const Q4KBlock* W = nullptr;
    float* y = nullptr;
    int r = 0;
    if (row < N0) { W = W0; y = y0; r = row; }
    else if (row < N0 + N1) { W = W1; y = y1; r = row - N0; }
    else if (row < N0 + N1 + N2) { W = W2; y = y2; r = row - N0 - N1; }
    else { W = W3; y = y3; r = row - N0 - N1 - N2; }

    const int nb = K >> 8;
    const Q4KBlock* wrow = W + static_cast<size_t>(r) * nb;

    const int s        = lane >> 2;
    const int sc_byte  = (12 * s) >> 3;
    const int sc_shift = (12 * s) & 7;
    const int koff     = lane * 8;

    float acc = 0.0f;
#pragma unroll 1
    for (int kb = 0; kb < nb; ++kb) {
        const Q4KBlock* b = wrow + kb;
        const uint32_t q4 = __ldg(reinterpret_cast<const uint32_t*>(b->qs) + lane);
        const uint2 xw = __ldg(reinterpret_cast<const uint2*>(xq + kb * 256 + koff));
        const float dx = __ldg(xd + kb * 8 + s);

        const uint32_t lo = q4 & 0x0F0F0F0Fu;
        const uint32_t hi = (q4 >> 4) & 0x0F0F0F0Fu;
        const uint32_t qa = __byte_perm(lo, hi, 0x5140u);
        const uint32_t qb = __byte_perm(lo, hi, 0x7362u);

        int dot = __dp4a(static_cast<int>(qa), static_cast<int>(xw.x), 0);
        dot = __dp4a(static_cast<int>(qb), static_cast<int>(xw.y), dot);
        int sx = __dp4a(static_cast<int>(xw.x), 0x01010101, 0);
        sx = __dp4a(static_cast<int>(xw.y), 0x01010101, sx);

        const uint32_t dd = __ldg(reinterpret_cast<const uint32_t*>(b));
        const float d    = __half2float(__ushort_as_half(static_cast<unsigned short>(dd & 0xFFFFu)));
        const float dmin = __half2float(__ushort_as_half(static_cast<unsigned short>(dd >> 16)));
        const uint8_t* sp = b->scales + sc_byte;
        const uint32_t raw = static_cast<uint32_t>(sp[0]) | (static_cast<uint32_t>(sp[1]) << 8);
        const uint32_t sm  = raw >> sc_shift;
        const float s0 = d * static_cast<float>(static_cast<int>(sm & 63u));
        const float b0 = dmin * static_cast<float>(static_cast<int>((sm >> 6) & 63u));

        acc = fmaf(static_cast<float>(dot) * dx, s0, acc);
        acc = fmaf(-static_cast<float>(sx) * dx, b0, acc);
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_xor_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) y[r] = acc;
}

// -----------------------------------------------------------------------------
// Embedding row lookup: dequantize one Q4_K row into F32 y[K].
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(kThreads)
embed_q4k_f32_kernel(const Q4KBlock* __restrict__ W,
                     const int* __restrict__ d_token, int nb,
                     float* __restrict__ y) {
    const int lane = threadIdx.x & 31;
    const int kb   = (blockIdx.x * kThreads + threadIdx.x) >> 5;
    if (kb >= nb) return;
    const int token = __ldg(d_token);

    const Q4KBlock* b = W + static_cast<size_t>(token) * nb + kb;

    const int s        = lane >> 2;
    const int sc_byte  = (12 * s) >> 3;
    const int sc_shift = (12 * s) & 7;

    const uint32_t q4 = __ldg(reinterpret_cast<const uint32_t*>(b->qs) + lane);
    const uint32_t dd = __ldg(reinterpret_cast<const uint32_t*>(b));
    const float d    = __half2float(__ushort_as_half(static_cast<unsigned short>(dd & 0xFFFFu)));
    const float dmin = __half2float(__ushort_as_half(static_cast<unsigned short>(dd >> 16)));

    const uint8_t* sp = b->scales + sc_byte;
    const uint32_t raw = static_cast<uint32_t>(sp[0]) |
                         (static_cast<uint32_t>(sp[1]) << 8);
    const uint32_t sm  = raw >> sc_shift;
    const float sc = d * static_cast<float>(static_cast<int>(sm & 63u));
    const float mn = dmin * static_cast<float>(static_cast<int>((sm >> 6) & 63u));

    const int base = kb * 256 + lane * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int q = static_cast<int>((q4 >> (4 * i)) & 0xFu);
        y[base + i] = fmaf(static_cast<float>(q), sc, -mn);
    }
}

// -----------------------------------------------------------------------------
// RMSNorm F32, one CTA per row. gamma may be null (unit scale).
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(kThreads)
rmsnorm_f32_kernel(const float* __restrict__ x,
                   const float* __restrict__ gamma,
                   float* __restrict__ y,
                   int hidden, float eps) {
    extern __shared__ float s_x[];

    const int row = blockIdx.x;
    const size_t off = static_cast<size_t>(row) * static_cast<size_t>(hidden);
    x += off;
    y += off;
    // gamma is shared across rows

    const int tid    = threadIdx.x;
    const int lane   = tid & 31;
    const int wid    = tid >> 5;
    const int nwarps = blockDim.x >> 5;

    float ss = 0.0f;
    for (int i = tid; i < hidden; i += blockDim.x) {
        const float v = x[i];
        s_x[i] = v;
        ss = fmaf(v, v, ss);
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ss += __shfl_xor_sync(0xffffffffu, ss, off);
    }

    __shared__ float warp_sums[32];
    if (lane == 0) warp_sums[wid] = ss;
    __syncthreads();

    if (wid == 0) {
        float v = (lane < nwarps) ? warp_sums[lane] : 0.0f;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_xor_sync(0xffffffffu, v, off);
        }
        if (lane == 0) warp_sums[0] = v;
    }
    __syncthreads();

    const float inv = rsqrtf(warp_sums[0] / static_cast<float>(hidden) + eps);

    if (gamma) {
        for (int i = tid; i < hidden; i += blockDim.x) {
            y[i] = s_x[i] * inv * gamma[i];
        }
    } else {
        for (int i = tid; i < hidden; i += blockDim.x) {
            y[i] = s_x[i] * inv;
        }
    }
}

// -----------------------------------------------------------------------------
// Per-head RMSNorm (QK norm): one warp per head, head_dim=128.
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(32)
rmsnorm_head_f32_kernel(float* __restrict__ x,
                        const float* __restrict__ gamma,
                        int head_dim, float eps) {
    const int lane = threadIdx.x & 31;
    const int h    = blockIdx.x;
    float* v = x + static_cast<size_t>(h) * head_dim;

    const int per = head_dim >> 5; // 4 for head_dim=128
    float vals[4];
    float ss = 0.0f;
    for (int i = 0; i < per; ++i) {
        const int idx = lane * per + i;
        vals[i] = v[idx];
        ss = fmaf(vals[i], vals[i], ss);
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ss += __shfl_xor_sync(0xffffffffu, ss, off);
    }

    const float inv = rsqrtf(ss / static_cast<float>(head_dim) + eps);
    for (int i = 0; i < per; ++i) {
        const int idx = lane * per + i;
        v[idx] = vals[i] * inv * (gamma ? gamma[idx] : 1.0f);
    }
}

// -----------------------------------------------------------------------------
// Fused Q/K per-head RMSNorm + optional NORM RoPE (interleaved pairs).
// One warp per head; each lane owns 4 consecutive dims, which is exactly two
// RoPE pairs, so RoPE needs no cross-lane exchange.
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(32)
qk_norm_rope_kernel(float* __restrict__ q, float* __restrict__ k,
                    const float* __restrict__ q_gamma,
                    const float* __restrict__ k_gamma,
                    const float* __restrict__ cos_tab,
                    const float* __restrict__ sin_tab,
                    const int* __restrict__ d_pos,
                    int n_q_heads, int n_kv_heads, int head_dim,
                    int rotary_dim, int do_rope, float eps) {
    const int h = blockIdx.x;
    const bool is_q = h < n_q_heads;
    const int hi = is_q ? h : h - n_q_heads;
    if (!is_q && hi >= n_kv_heads) return;

    float* v = (is_q ? q : k) + static_cast<size_t>(hi) * head_dim;
    const float* gamma = is_q ? q_gamma : k_gamma;

    const int lane = threadIdx.x & 31;
    const int d0 = lane * 4;
    float v0 = v[d0], v1 = v[d0 + 1], v2 = v[d0 + 2], v3 = v[d0 + 3];

    float ss = fmaf(v0, v0, fmaf(v1, v1, fmaf(v2, v2, v3 * v3)));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ss += __shfl_xor_sync(0xffffffffu, ss, off);
    }
    const float inv = rsqrtf(ss / static_cast<float>(head_dim) + eps);
    v0 = v0 * inv * gamma[d0];
    v1 = v1 * inv * gamma[d0 + 1];
    v2 = v2 * inv * gamma[d0 + 2];
    v3 = v3 * inv * gamma[d0 + 3];

    if (do_rope) {
        const int pos = __ldg(d_pos);
        const int half = rotary_dim >> 1;
        const float* c = cos_tab + static_cast<size_t>(pos) * half;
        const float* s = sin_tab + static_cast<size_t>(pos) * half;

        const int p0 = 2 * lane;
        const int p1 = p0 + 1;
        const float c0 = c[p0], s0 = s[p0];
        const float c1 = c[p1], s1 = s[p1];

        const float a0 = v0 * c0 - v1 * s0;
        const float b0 = v0 * s0 + v1 * c0;
        const float a1 = v2 * c1 - v3 * s1;
        const float b1 = v2 * s1 + v3 * c1;
        v0 = a0; v1 = b0; v2 = a1; v3 = b1;
    }

    v[d0] = v0; v[d0 + 1] = v1; v[d0 + 2] = v2; v[d0 + 3] = v3;
}

// -----------------------------------------------------------------------------
// RMSNorm + Q8_1 quantization of the normalized output.
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(kThreads)
rmsnorm_f32_quant_kernel(const float* __restrict__ x,
                         const float* __restrict__ gamma,
                         float* __restrict__ y,
                         int8_t* __restrict__ xq,
                         float* __restrict__ xd,
                         int hidden, float eps) {
    extern __shared__ float s_x[];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int nwarps = blockDim.x >> 5;

    float ss = 0.0f;
    for (int i = tid; i < hidden; i += blockDim.x) {
        const float v = x[i];
        s_x[i] = v;
        ss = fmaf(v, v, ss);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);

    __shared__ float warp_sums[32];
    if (lane == 0) warp_sums[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < nwarps) ? warp_sums[lane] : 0.0f;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
        if (lane == 0) warp_sums[0] = v;
    }
    __syncthreads();
    const float inv = rsqrtf(warp_sums[0] / static_cast<float>(hidden) + eps);

    const int nsub = hidden >> 5;
    for (int sb = wid; sb < nsub; sb += nwarps) {
        const int idx = sb * 32 + lane;
        const float yv = s_x[idx] * inv * (gamma ? gamma[idx] : 1.0f);
        y[idx] = yv;
        quant32_lane(yv, xq, xd, idx, sb, lane);
    }
}

// -----------------------------------------------------------------------------
// out = a + b; y = RMSNorm(out)*gamma; quantize y to Q8_1.
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(kThreads)
add_rmsnorm_f32_quant_kernel(const float* __restrict__ a,
                             const float* __restrict__ b,
                             const float* __restrict__ gamma,
                             float* __restrict__ out,
                             float* __restrict__ y,
                             int8_t* __restrict__ xq,
                             float* __restrict__ xd,
                             int hidden, float eps) {
    extern __shared__ float s_r[];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int nwarps = blockDim.x >> 5;

    float ss = 0.0f;
    for (int i = tid; i < hidden; i += blockDim.x) {
        const float v = a[i] + b[i];
        out[i] = v;
        s_r[i] = v;
        ss = fmaf(v, v, ss);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);

    __shared__ float warp_sums[32];
    if (lane == 0) warp_sums[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < nwarps) ? warp_sums[lane] : 0.0f;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
        if (lane == 0) warp_sums[0] = v;
    }
    __syncthreads();
    const float inv = rsqrtf(warp_sums[0] / static_cast<float>(hidden) + eps);

    const int nsub = hidden >> 5;
    for (int sb = wid; sb < nsub; sb += nwarps) {
        const int idx = sb * 32 + lane;
        const float yv = s_r[idx] * inv * gamma[idx];
        y[idx] = yv;
        quant32_lane(yv, xq, xd, idx, sb, lane);
    }
}

// -----------------------------------------------------------------------------
// Fused gated activations + Q8_1 quantization (one warp per 32-value block).
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(kThreads)
sigmoid_mul_quant_kernel(const float* __restrict__ attn,
                         const float* __restrict__ gate,
                         float* __restrict__ out,
                         int8_t* __restrict__ xq,
                         float* __restrict__ xd,
                         int nsub) {
    const int lane = threadIdx.x & 31;
    const int gwarp = (blockIdx.x * kThreads + threadIdx.x) >> 5;
    if (gwarp >= nsub) return;
    const int idx = gwarp * 32 + lane;
    const float s = 1.0f / (1.0f + __expf(-gate[idx]));
    const float v = attn[idx] * s;
    out[idx] = v;
    quant32_lane(v, xq, xd, idx, gwarp, lane);
}

__global__ void __launch_bounds__(kThreads)
swiglu_quant_kernel(const float* __restrict__ gate,
                    const float* __restrict__ up,
                    float* __restrict__ out,
                    int8_t* __restrict__ xq,
                    float* __restrict__ xd,
                    int nsub) {
    const int lane = threadIdx.x & 31;
    const int gwarp = (blockIdx.x * kThreads + threadIdx.x) >> 5;
    if (gwarp >= nsub) return;
    const int idx = gwarp * 32 + lane;
    const float g = gate[idx];
    const float s = 1.0f / (1.0f + __expf(-g));
    const float v = (g * s) * up[idx];
    out[idx] = v;
    quant32_lane(v, xq, xd, idx, gwarp, lane);
}

// -----------------------------------------------------------------------------
// Elementwise helpers
// -----------------------------------------------------------------------------
__global__ void add_f32_kernel(const float* __restrict__ a,
                               const float* __restrict__ b,
                               float* __restrict__ out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i];
}

__global__ void sigmoid_mul_kernel(const float* __restrict__ attn,
                                   const float* __restrict__ gate,
                                   float* __restrict__ out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float s = 1.0f / (1.0f + __expf(-gate[i]));
        out[i] = attn[i] * s;
    }
}

__global__ void finalize_logits_kernel(float* __restrict__ logits, int n,
                                       float scale, float softcap) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = logits[i] * scale;
        if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
        logits[i] = v;
    }
}

__global__ void swiglu_kernel(const float* __restrict__ gate,
                              const float* __restrict__ up,
                              float* __restrict__ out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float g = gate[i];
        const float s = 1.0f / (1.0f + __expf(-g));
        out[i] = (g * s) * up[i];
    }
}

// -----------------------------------------------------------------------------
// RoPE F32 in-place, NORM / GPT-J style (LLAMA_ROPE_TYPE_NORM):
// pairs (2p, 2p + 1). x layout: [tokens][n_heads][head_dim].
// -----------------------------------------------------------------------------
__global__ void rope_f32_kernel(float* __restrict__ x,
                                const float* __restrict__ cos_tab,
                                const float* __restrict__ sin_tab,
                                int n_heads, int head_dim,
                                int rotary_dim, const int* __restrict__ d_pos0) {
    const int bh    = blockIdx.x;
    const int token = bh / n_heads;
    const int pos   = __ldg(d_pos0) + token;
    const int half  = rotary_dim >> 1;

    float* v = x + static_cast<size_t>(bh) * head_dim;
    const float* c = cos_tab + static_cast<size_t>(pos) * half;
    const float* s = sin_tab + static_cast<size_t>(pos) * half;

    for (int p = threadIdx.x; p < half; p += blockDim.x) {
        const int i = 2 * p;
        const int j = 2 * p + 1;
        const float a = v[i];
        const float b = v[j];
        const float cp = c[p];
        const float sp = s[p];
        v[i] = a * cp - b * sp;
        v[j] = a * sp + b * cp;
    }
}

// -----------------------------------------------------------------------------
// KV append: F32 K/V -> F16 cache [n_kv_heads][cap][head_dim].
// -----------------------------------------------------------------------------
__global__ void kv_append_f16_kernel(const float* __restrict__ k,
                                     const float* __restrict__ v,
                                     __half* __restrict__ k_cache,
                                     __half* __restrict__ v_cache,
                                     const int* __restrict__ d_pos, int ring,
                                     int n_kv_heads, int head_dim, int cap) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int n = n_kv_heads * head_dim;
    if (i >= n) return;

    const int pos = __ldg(d_pos);
    const int slot = ring ? (pos & (cap - 1)) : pos;
    const int h = i / head_dim;
    const int d = i - h * head_dim;
    const size_t off = (static_cast<size_t>(h) * cap + slot) * head_dim + d;
    k_cache[off] = __float2half_rn(k[i]);
    v_cache[off] = __float2half_rn(v[i]);
}

// -----------------------------------------------------------------------------
// Decode attention, split-K online softmax (flash-decoding style).
// One CTA per query head; 8 warps split the token range into 8 chunks.
// GQA K/V is read once per q head (L2/L1 reused across q heads sharing a KV head).
// Grid = n_q_heads; CTA = 256 threads.
// -----------------------------------------------------------------------------
constexpr int kAttnSplits = 8;

__global__ void __launch_bounds__(kThreads)
attn_decode_f16_kernel(const float* __restrict__ q,
                       const __half* __restrict__ k_cache,
                       const __half* __restrict__ v_cache,
                       float* __restrict__ out,
                       const int* __restrict__ d_pos,
                       int n_q_heads, int n_kv_heads,
                       int head_dim, int cap, int ring, float scale) {
    __shared__ float s_acc[kAttnSplits * 128];
    __shared__ float s_m[kAttnSplits];
    __shared__ float s_l[kAttnSplits];

    const int lane = threadIdx.x & 31;
    const int split = threadIdx.x >> 5;
    const int qh = blockIdx.x;
    if (qh >= n_q_heads) return;

    const int pos = __ldg(d_pos);
    const int win_start = ring ? max(0, pos - (cap - 1)) : 0;
    const int ntok = pos - win_start + 1;

    // Contiguous chunk of tokens for this warp.
    const int t0 = win_start + (split * ntok) / kAttnSplits;
    const int t1 = win_start + ((split + 1) * ntok) / kAttnSplits;

    const int group = n_q_heads / n_kv_heads;
    const int kvh   = qh / group;
    const int d0    = lane * 4;

    const float* qp = q + static_cast<size_t>(qh) * head_dim + d0;
    const float q0 = qp[0], q1 = qp[1], q2 = qp[2], q3 = qp[3];

    float m = -INFINITY;
    float l = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (int t = t0; t < t1; ++t) {
        const int slot = ring ? (t & (cap - 1)) : t;
        const size_t base = (static_cast<size_t>(kvh) * cap + slot) * head_dim + d0;

        float k0, k1, k2, k3, v0, v1, v2, v3;
        load4h(k_cache + base, k0, k1, k2, k3);
        load4h(v_cache + base, v0, v1, v2, v3);

        float dot = fmaf(q0, k0, fmaf(q1, k1, fmaf(q2, k2, q3 * k3)));
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xffffffffu, dot, off);
        }
        const float score = dot * scale;

        const float m_new = fmaxf(m, score);
        const float alpha = __expf(m - m_new);
        const float p     = __expf(score - m_new);

        l = l * alpha + p;
        a0 = fmaf(a0, alpha, p * v0);
        a1 = fmaf(a1, alpha, p * v1);
        a2 = fmaf(a2, alpha, p * v2);
        a3 = fmaf(a3, alpha, p * v3);
        m = m_new;
    }

    float* pacc = s_acc + split * 128 + d0;
    pacc[0] = a0; pacc[1] = a1; pacc[2] = a2; pacc[3] = a3;
    if (lane == 0) { s_m[split] = m; s_l[split] = l; }
    __syncthreads();

    if (split == 0) {
        float M = -INFINITY;
#pragma unroll
        for (int s = 0; s < kAttnSplits; ++s) M = fmaxf(M, s_m[s]);

        float L = 0.0f;
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
#pragma unroll
        for (int s = 0; s < kAttnSplits; ++s) {
            const float w = __expf(s_m[s] - M);
            L += s_l[s] * w;
            const float* pa = s_acc + s * 128 + d0;
            o0 = fmaf(pa[0], w, o0);
            o1 = fmaf(pa[1], w, o1);
            o2 = fmaf(pa[2], w, o2);
            o3 = fmaf(pa[3], w, o3);
        }

        const float inv_l = 1.0f / L;
        float* op = out + static_cast<size_t>(qh) * head_dim + d0;
        op[0] = o0 * inv_l;
        op[1] = o1 * inv_l;
        op[2] = o2 * inv_l;
        op[3] = o3 * inv_l;
    }
}

static void get_scale_min_k4_host(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63u;
        m = q[j + 4] & 63u;
    } else {
        d = static_cast<uint8_t>((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
        m = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

} // namespace

void q4k_repack_blocks(Q4KBlock* blocks, size_t count) {
    for (size_t i = 0; i < count; ++i) {
        Q4KBlock& b = blocks[i];

        uint8_t raw_scales[12];
        std::memcpy(raw_scales, b.scales, 12);
        uint8_t new_scales[12] = {};
        for (int s = 0; s < 8; ++s) {
            uint8_t sc, mn;
            get_scale_min_k4_host(s, raw_scales, sc, mn);
            const uint32_t field = uint32_t(sc) | (uint32_t(mn) << 6);
            const int bit = 12 * s;
            const int by = bit >> 3;
            const int sh = bit & 7;
            uint32_t w = uint32_t(new_scales[by]) | (uint32_t(new_scales[by + 1]) << 8);
            w |= field << sh;
            new_scales[by]     = uint8_t(w & 0xFF);
            new_scales[by + 1] = uint8_t((w >> 8) & 0xFF);
        }
        std::memcpy(b.scales, new_scales, 12);

        uint8_t old_qs[128];
        std::memcpy(old_qs, b.qs, 128);
        uint8_t new_qs[128] = {};
        for (int s = 0; s < 8; ++s) {
            const int g = s >> 1;
            const bool high = (s & 1) != 0;
            for (int l = 0; l < 32; ++l) {
                const uint8_t src = old_qs[32 * g + l];
                const uint8_t q = high ? uint8_t(src >> 4) : uint8_t(src & 0x0F);
                new_qs[16 * s + (l >> 1)] |= uint8_t(q << ((l & 1) * 4));
            }
        }
        std::memcpy(b.qs, new_qs, 128);
    }
}

void gemv_q4k_f32_launch(const Q4KBlock* W, const float* x, float* y,
                         int N, int K, cudaStream_t stream) {
    if (N <= 0 || K <= 0 || (K & 255) != 0) return;
    const int grid = (N + 7) / 8;
    gemv_q4k_f32_kernel<<<grid, kThreads, 0, stream>>>(W, x, y, N, K);
}

void quantize_q8_1_f32_launch(const float* x, int8_t* xq, float* xd, int K,
                              cudaStream_t stream) {
    if (K <= 0 || (K & 255) != 0) return;
    const int nsub = K >> 5;
    const int grid = (nsub + 7) / 8;
    quantize_q8_1_kernel<<<grid, kThreads, 0, stream>>>(x, xq, xd, nsub);
}

void gemv_q4k_f32_q8_launch(const Q4KBlock* W, const int8_t* xq, const float* xd,
                            float* y, int N, int K, cudaStream_t stream) {
    if (N <= 0 || K <= 0 || (K & 255) != 0) return;
    const int grid = (N + 7) / 8;
    gemv_q4k_f32_q8_kernel<<<grid, kThreads, 0, stream>>>(W, xq, xd, y, N, K);
}

void gemv_q4k_f32_q8_multi_launch(
        const Q4KBlock* w0, float* y0, int n0,
        const Q4KBlock* w1, float* y1, int n1,
        const Q4KBlock* w2, float* y2, int n2,
        const Q4KBlock* w3, float* y3, int n3,
        const int8_t* xq, const float* xd, int K, cudaStream_t stream) {
    const int tot = n0 + n1 + n2 + n3;
    if (tot <= 0 || K <= 0 || (K & 255) != 0) return;
    const int grid = (tot + 7) / 8;
    gemv_q4k_f32_q8_multi_kernel<<<grid, kThreads, 0, stream>>>(
        w0, y0, n0, w1, y1, n1, w2, y2, n2, w3, y3, n3, xq, xd, K);
}

void qk_norm_rope_f32_launch(float* q, float* k,
                             const float* q_gamma, const float* k_gamma,
                             const float* cos_tab, const float* sin_tab,
                             const int* pos, int n_q_heads, int n_kv_heads,
                             int head_dim, int rotary_dim, int do_rope,
                             float eps, cudaStream_t stream) {
    const int grid = n_q_heads + n_kv_heads;
    qk_norm_rope_kernel<<<grid, 32, 0, stream>>>(
        q, k, q_gamma, k_gamma, cos_tab, sin_tab, pos,
        n_q_heads, n_kv_heads, head_dim, rotary_dim, do_rope, eps);
}

void rmsnorm_f32_quant_launch(const float* x, const float* gamma, float* y,
                              int8_t* xq, float* xd, int hidden, float eps,
                              cudaStream_t stream) {
    const size_t shmem = static_cast<size_t>(hidden) * sizeof(float);
    if (shmem > 48 * 1024) {
        cudaFuncSetAttribute(rmsnorm_f32_quant_kernel,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(shmem));
    }
    rmsnorm_f32_quant_kernel<<<1, kThreads, shmem, stream>>>(
        x, gamma, y, xq, xd, hidden, eps);
}

void add_rmsnorm_f32_quant_launch(const float* a, const float* b,
                                  const float* gamma, float* out, float* y,
                                  int8_t* xq, float* xd, int hidden, float eps,
                                  cudaStream_t stream) {
    const size_t shmem = static_cast<size_t>(hidden) * sizeof(float);
    if (shmem > 48 * 1024) {
        cudaFuncSetAttribute(add_rmsnorm_f32_quant_kernel,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(shmem));
    }
    add_rmsnorm_f32_quant_kernel<<<1, kThreads, shmem, stream>>>(
        a, b, gamma, out, y, xq, xd, hidden, eps);
}

void sigmoid_mul_quant_f32_launch(const float* attn, const float* gate, float* out,
                                  int8_t* xq, float* xd, int n, cudaStream_t stream) {
    const int nsub = n >> 5;
    const int grid = (nsub + 7) / 8;
    sigmoid_mul_quant_kernel<<<grid, kThreads, 0, stream>>>(
        attn, gate, out, xq, xd, nsub);
}

void swiglu_quant_f32_launch(const float* gate, const float* up, float* out,
                             int8_t* xq, float* xd, int n, cudaStream_t stream) {
    const int nsub = n >> 5;
    const int grid = (nsub + 7) / 8;
    swiglu_quant_kernel<<<grid, kThreads, 0, stream>>>(gate, up, out, xq, xd, nsub);
}

void embed_q4k_f32_launch(const Q4KBlock* W, const int* token, int K, float* y,
                          cudaStream_t stream) {
    if (K <= 0 || (K & 255) != 0) return;
    const int nb = K >> 8;
    const int grid = (nb + 7) / 8;
    embed_q4k_f32_kernel<<<grid, kThreads, 0, stream>>>(W, token, nb, y);
}

void rmsnorm_f32_launch(const float* x, const float* gamma, float* y,
                        int rows, int hidden, float eps, cudaStream_t stream) {
    const size_t shmem = static_cast<size_t>(hidden) * sizeof(float);
    if (shmem > 48 * 1024) {
        cudaFuncSetAttribute(rmsnorm_f32_kernel,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(shmem));
    }
    rmsnorm_f32_kernel<<<rows, kThreads, shmem, stream>>>(x, gamma, y, hidden, eps);
}

void rmsnorm_head_f32_launch(float* x, const float* gamma,
                             int n_heads, int head_dim, float eps,
                             cudaStream_t stream) {
    rmsnorm_head_f32_kernel<<<n_heads, 32, 0, stream>>>(x, gamma, head_dim, eps);
}

void add_f32_launch(const float* a, const float* b, float* out, int n,
                    cudaStream_t stream) {
    const int grid = (n + kThreads - 1) / kThreads;
    add_f32_kernel<<<grid, kThreads, 0, stream>>>(a, b, out, n);
}

void rope_f32_launch(float* x, const float* cos_tab, const float* sin_tab,
                     int tokens, int n_heads, int head_dim, int rotary_dim,
                     const int* pos0, cudaStream_t stream) {
    if (tokens <= 0 || n_heads <= 0 || rotary_dim < 2 || (rotary_dim & 1)) return;
    const int half = rotary_dim >> 1;
    const int threads = (half <= 64) ? 64 : 128;
    rope_f32_kernel<<<tokens * n_heads, threads, 0, stream>>>(
        x, cos_tab, sin_tab, n_heads, head_dim, rotary_dim, pos0);
}

void kv_append_f16_launch(const float* k, const float* v,
                          __half* k_cache, __half* v_cache,
                          const int* pos, int ring, int n_kv_heads,
                          int head_dim, int cap, cudaStream_t stream) {
    const int n = n_kv_heads * head_dim;
    const int grid = (n + kThreads - 1) / kThreads;
    kv_append_f16_kernel<<<grid, kThreads, 0, stream>>>(
        k, v, k_cache, v_cache, pos, ring, n_kv_heads, head_dim, cap);
}

void attn_decode_f16_launch(const float* q,
                            const __half* k_cache, const __half* v_cache,
                            float* out, const int* pos,
                            int n_q_heads, int n_kv_heads, int head_dim,
                            int cap, int ring, float scale,
                            cudaStream_t stream) {
    const int grid = n_q_heads;
    attn_decode_f16_kernel<<<grid, kThreads, 0, stream>>>(
        q, k_cache, v_cache, out, pos, n_q_heads, n_kv_heads,
        head_dim, cap, ring, scale);
}

void sigmoid_mul_launch(const float* attn, const float* gate, float* out,
                        int n, cudaStream_t stream) {
    const int grid = (n + kThreads - 1) / kThreads;
    sigmoid_mul_kernel<<<grid, kThreads, 0, stream>>>(attn, gate, out, n);
}

void swiglu_f32_launch(const float* gate, const float* up, float* out, int n,
                       cudaStream_t stream) {
    const int grid = (n + kThreads - 1) / kThreads;
    swiglu_kernel<<<grid, kThreads, 0, stream>>>(gate, up, out, n);
}

void finalize_logits_launch(float* logits, int n, float scale, float softcap,
                            cudaStream_t stream) {
    const int grid = (n + kThreads - 1) / kThreads;
    finalize_logits_kernel<<<grid, kThreads, 0, stream>>>(logits, n, scale, softcap);
}
