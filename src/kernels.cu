#include "kernels.h"

#include <cmath>
#include <cstring>
#include <climits>
#include <mma.h>

using namespace nvcuda;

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

#pragma unroll 2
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


// Register-shared batched Q8 GEMV: one warp per row, T token accumulators,
// weights loaded once per block, no precomputed xsum (sx via DP4A like the
// single-token kernel).
template <int T>
__global__ void __launch_bounds__(kThreads, 6)
gemm_q4k_f32_q8_tr_kernel(
        const Q4KBlock* __restrict__ W0, float* __restrict__ Y0, int N0,
        const Q4KBlock* __restrict__ W1, float* __restrict__ Y1, int N1,
        const Q4KBlock* __restrict__ W2, float* __restrict__ Y2, int N2,
        const Q4KBlock* __restrict__ W3, float* __restrict__ Y3, int N3,
        const int8_t* __restrict__ xq, const float* __restrict__ xd, int K) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int tot = N0 + N1 + N2 + N3;
    if (row >= tot) return;
    const Q4KBlock* W = nullptr;
    float* Y = nullptr;
    int N = 0, r = 0;
    if (row < N0) { W = W0; Y = Y0; N = N0; r = row; }
    else if (row < N0 + N1) { W = W1; Y = Y1; N = N1; r = row - N0; }
    else if (row < N0 + N1 + N2) { W = W2; Y = Y2; N = N2; r = row - N0 - N1; }
    else { W = W3; Y = Y3; N = N3; r = row - N0 - N1 - N2; }
    const int nb = K >> 8;
    const int nsub = K >> 5;
    const int s = lane >> 2;
    const int sc_byte = (12 * s) >> 3;
    const int sc_shift = (12 * s) & 7;
    const int koff = lane * 8;
    const Q4KBlock* wrow = W + static_cast<size_t>(r) * nb;
    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0.0f;
#pragma unroll 2
    for (int kb = 0; kb < nb; ++kb) {
        const Q4KBlock* b = wrow + kb;
        const uint32_t q4 = __ldg(reinterpret_cast<const uint32_t*>(b->qs) + lane);
        const uint32_t dd = __ldg(reinterpret_cast<const uint32_t*>(b));
        const uint8_t* sp = b->scales + sc_byte;
        const uint32_t raw = (uint32_t)sp[0] | ((uint32_t)sp[1] << 8);
        const uint32_t lo = q4 & 0x0F0F0F0Fu;
        const uint32_t hi = (q4 >> 4) & 0x0F0F0F0Fu;
        const uint32_t qa = __byte_perm(lo, hi, 0x5140u);
        const uint32_t qb = __byte_perm(lo, hi, 0x7362u);
        const float d = __half2float(__ushort_as_half((unsigned short)(dd & 0xFFFFu)));
        const float dmin = __half2float(__ushort_as_half((unsigned short)(dd >> 16)));
        const uint32_t sm = raw >> sc_shift;
        const float s0 = d * (float)(int)(sm & 63u);
        const float b0 = dmin * (float)(int)((sm >> 6) & 63u);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const uint2 xw = __ldg(reinterpret_cast<const uint2*>(
                xq + static_cast<size_t>(t) * K + kb * 256 + koff));
            const float dx = __ldg(xd + static_cast<size_t>(t) * nsub + kb * 8 + s);
            int dot = __dp4a((int)qa, (int)xw.x, 0);
            dot = __dp4a((int)qb, (int)xw.y, dot);
            int sx = __dp4a((int)xw.x, 0x01010101, 0);
            sx = __dp4a((int)xw.y, 0x01010101, sx);
            acc[t] = fmaf((float)dot * dx, s0, acc[t]);
            acc[t] = fmaf(-(float)sx * dx, b0, acc[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        float a = acc[t];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) a += __shfl_xor_sync(0xffffffffu, a, off);
        if (lane == 0) Y[static_cast<size_t>(t) * N + r] = a;
    }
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
constexpr int kDecodeSplits = 32;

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

// -----------------------------------------------------------------------------
// Block-wide sum reduction.
// -----------------------------------------------------------------------------
__device__ __forceinline__ float block_sum(float v, float* warp_sums,
                                           int lane, int wid, int nwarps) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    if (lane == 0) warp_sums[wid] = v;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < nwarps) ? warp_sums[lane] : 0.0f;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) t += __shfl_xor_sync(0xffffffffu, t, off);
        if (lane == 0) warp_sums[0] = t;
    }
    __syncthreads();
    const float res = warp_sums[0];
    __syncthreads();
    return res;
}

// -----------------------------------------------------------------------------
// Block-wide sum reduction without the trailing barrier. Callers must use a
// distinct warp_sums buffer for consecutive reductions so the broadcast value
// in warp_sums[0] is not overwritten before every thread has read it.
// -----------------------------------------------------------------------------
__device__ __forceinline__ float block_sum_2sync(float v, float* warp_sums,
                                                 int lane, int wid, int nwarps) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    if (lane == 0) warp_sums[wid] = v;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < nwarps) ? warp_sums[lane] : 0.0f;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) t += __shfl_xor_sync(0xffffffffu, t, off);
        if (lane == 0) warp_sums[0] = t;
    }
    __syncthreads();
    return warp_sums[0];
}

// Quantize 4 consecutive F32 values per thread, 8 threads (32 values) per
// Q8_1 block. Same block amax / scale / rounding as quant32_lane, but with
// 4x fewer warp shuffles and packed 32-bit int8 stores.
__device__ __forceinline__ void quant_q8_1_x4(float v0, float v1, float v2,
                                              float v3, int8_t* __restrict__ xq,
                                              float* __restrict__ xd,
                                              int sb, int lane, bool valid) {
    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    const float d = amax > 0.0f ? (amax / 127.0f) : 1.0f;
    if (valid) {
        int q0 = __float2int_rn(v0 / d);
        int q1 = __float2int_rn(v1 / d);
        int q2 = __float2int_rn(v2 / d);
        int q3 = __float2int_rn(v3 / d);
        q0 = max(-127, min(127, q0));
        q1 = max(-127, min(127, q1));
        q2 = max(-127, min(127, q2));
        q3 = max(-127, min(127, q3));
        const uint32_t packed = static_cast<uint32_t>(q0 & 0xFF) |
                                (static_cast<uint32_t>(q1 & 0xFF) << 8) |
                                (static_cast<uint32_t>(q2 & 0xFF) << 16) |
                                (static_cast<uint32_t>(q3 & 0xFF) << 24);
        const int local4 = lane & 7;
        *reinterpret_cast<uint32_t*>(xq + static_cast<size_t>(sb) * 32 +
                                     local4 * 4) = packed;
        if (local4 == 0) xd[sb] = d;
    }
}

// -----------------------------------------------------------------------------
// Initial embedding path: embed row -> RMSNorm(no gamma) -> resid,
// then RMSNorm(resid)*gamma -> y + Q8_1 quantization. Vectorized float4,
// 1024 threads. Fast register-resident variant for hidden <= 8192 (multiple of
// 128): keeps the activations in registers across both block reductions,
// avoids dynamic shared memory, and removes two barriers.
// -----------------------------------------------------------------------------
constexpr int kNormThreads = 1024;
constexpr int kNormMaxChunks = 2;
constexpr int kNormFastMaxHidden = kNormThreads * 4 * kNormMaxChunks;

__global__ void __launch_bounds__(kNormThreads)
embed_norm_prenorm_quant_fast_kernel(const float* __restrict__ x,
                                     const float* __restrict__ gamma,
                                     float* __restrict__ resid,
                                     float* __restrict__ y,
                                     int8_t* __restrict__ xq,
                                     float* __restrict__ xd,
                                     int hidden, float eps) {
    __shared__ float warp_sums[2][32];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int nwarps = blockDim.x >> 5;
    const int n4 = hidden >> 2;

    float4 r[kNormMaxChunks];
    float ss = 0.0f;
#pragma unroll
    for (int c = 0; c < kNormMaxChunks; ++c) {
        const int i4 = tid + c * kNormThreads;
        if (i4 < n4) {
            const float4 v = reinterpret_cast<const float4*>(x)[i4];
            r[c] = v;
            ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
        } else {
            r[c] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
    const float inv1 = rsqrtf(block_sum_2sync(ss, warp_sums[0], lane, wid, nwarps) /
                              static_cast<float>(hidden) + eps);

    ss = 0.0f;
#pragma unroll
    for (int c = 0; c < kNormMaxChunks; ++c) {
        const int i4 = tid + c * kNormThreads;
        if (i4 < n4) {
            const float4 v = r[c];
            float4 o;
            o.x = v.x * inv1; o.y = v.y * inv1;
            o.z = v.z * inv1; o.w = v.w * inv1;
            reinterpret_cast<float4*>(resid)[i4] = o;
            r[c] = o;
            ss = fmaf(o.x, o.x, fmaf(o.y, o.y, fmaf(o.z, o.z, fmaf(o.w, o.w, ss))));
        }
    }
    const float inv2 = rsqrtf(block_sum_2sync(ss, warp_sums[1], lane, wid, nwarps) /
                              static_cast<float>(hidden) + eps);

#pragma unroll
    for (int c = 0; c < kNormMaxChunks; ++c) {
        const int i4 = tid + c * kNormThreads;
        const bool valid = i4 < n4;
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        if (valid) {
            const float4 g = reinterpret_cast<const float4*>(gamma)[i4];
            const float4 o = r[c];
            v0 = o.x * inv2 * g.x;
            v1 = o.y * inv2 * g.y;
            v2 = o.z * inv2 * g.z;
            v3 = o.w * inv2 * g.w;
            if (y) reinterpret_cast<float4*>(y)[i4] = make_float4(v0, v1, v2, v3);
        }
        quant_q8_1_x4(v0, v1, v2, v3, xq, xd, i4 >> 3, lane, valid);
    }
}

__global__ void __launch_bounds__(kNormThreads)
postnorm_add_rmsnorm_quant_fast_kernel(const float* __restrict__ a,
                                       const float* __restrict__ b,
                                       const float* __restrict__ post_gamma,
                                       const float* __restrict__ gamma,
                                       float* __restrict__ out,
                                       float* __restrict__ y,
                                       int8_t* __restrict__ xq,
                                       float* __restrict__ xd,
                                       int hidden, float post_eps, float eps) {
    __shared__ float warp_sums[2][32];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int nwarps = blockDim.x >> 5;
    const int n4 = hidden >> 2;

    float4 r[kNormMaxChunks];
    float ss = 0.0f;
#pragma unroll
    for (int c = 0; c < kNormMaxChunks; ++c) {
        const int i4 = tid + c * kNormThreads;
        if (i4 < n4) {
            const float4 v = reinterpret_cast<const float4*>(b)[i4];
            r[c] = v;
            ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
        } else {
            r[c] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
    const float inv1 = rsqrtf(block_sum_2sync(ss, warp_sums[0], lane, wid, nwarps) /
                              static_cast<float>(hidden) + post_eps);

    ss = 0.0f;
#pragma unroll
    for (int c = 0; c < kNormMaxChunks; ++c) {
        const int i4 = tid + c * kNormThreads;
        if (i4 < n4) {
            const float4 bv = r[c];
            const float4 av = reinterpret_cast<const float4*>(a)[i4];
            const float4 pg = reinterpret_cast<const float4*>(post_gamma)[i4];
            float4 o;
            o.x = av.x + bv.x * inv1 * pg.x;
            o.y = av.y + bv.y * inv1 * pg.y;
            o.z = av.z + bv.z * inv1 * pg.z;
            o.w = av.w + bv.w * inv1 * pg.w;
            reinterpret_cast<float4*>(out)[i4] = o;
            r[c] = o;
            ss = fmaf(o.x, o.x, fmaf(o.y, o.y, fmaf(o.z, o.z, fmaf(o.w, o.w, ss))));
        }
    }
    const float inv2 = rsqrtf(block_sum_2sync(ss, warp_sums[1], lane, wid, nwarps) /
                              static_cast<float>(hidden) + eps);

#pragma unroll
    for (int c = 0; c < kNormMaxChunks; ++c) {
        const int i4 = tid + c * kNormThreads;
        const bool valid = i4 < n4;
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        if (valid) {
            const float4 g = reinterpret_cast<const float4*>(gamma)[i4];
            const float4 o = r[c];
            v0 = o.x * inv2 * g.x;
            v1 = o.y * inv2 * g.y;
            v2 = o.z * inv2 * g.z;
            v3 = o.w * inv2 * g.w;
            if (y) reinterpret_cast<float4*>(y)[i4] = make_float4(v0, v1, v2, v3);
        }
        quant_q8_1_x4(v0, v1, v2, v3, xq, xd, i4 >> 3, lane, valid);
    }
}

__global__ void __launch_bounds__(kNormThreads)
embed_norm_prenorm_quant_kernel(const float* __restrict__ x,
                                const float* __restrict__ gamma,
                                float* __restrict__ resid,
                                float* __restrict__ y,
                                int8_t* __restrict__ xq,
                                float* __restrict__ xd,
                                int hidden, float eps) {
    extern __shared__ __align__(16) float s_x[];
    __shared__ float warp_sums[32];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int nwarps = blockDim.x >> 5;
    const int n4 = hidden >> 2;

    float ss = 0.0f;
    for (int i4 = tid; i4 < n4; i4 += blockDim.x) {
        const float4 v = reinterpret_cast<const float4*>(x)[i4];
        reinterpret_cast<float4*>(s_x)[i4] = v;
        ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
    }
    const float inv1 = rsqrtf(block_sum(ss, warp_sums, lane, wid, nwarps) /
                               static_cast<float>(hidden) + eps);
    ss = 0.0f;
    for (int i4 = tid; i4 < n4; i4 += blockDim.x) {
        const float4 v = reinterpret_cast<const float4*>(s_x)[i4];
        float4 o;
        o.x = v.x * inv1; o.y = v.y * inv1; o.z = v.z * inv1; o.w = v.w * inv1;
        reinterpret_cast<float4*>(resid)[i4] = o;
        reinterpret_cast<float4*>(s_x)[i4] = o;
        ss = fmaf(o.x, o.x, fmaf(o.y, o.y, fmaf(o.z, o.z, fmaf(o.w, o.w, ss))));
    }
    const float inv2 = rsqrtf(block_sum(ss, warp_sums, lane, wid, nwarps) /
                               static_cast<float>(hidden) + eps);

    const int nsub = hidden >> 5;
    for (int sb = wid; sb < nsub; sb += nwarps) {
        const int idx = sb * 32 + lane;
        const float yv = s_x[idx] * inv2 * gamma[idx];
        if (y) y[idx] = yv;
        quant32_lane(yv, xq, xd, idx, sb, lane);
    }
}

// -----------------------------------------------------------------------------
// Fused: tmp = RMSNorm(b)*post_gamma; out = a + tmp; y = RMSNorm(out)*gamma;
// quantize y to Q8_1. Vectorized float4, 512 threads.
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(kNormThreads)
postnorm_add_rmsnorm_quant_kernel(const float* __restrict__ a,
                                  const float* __restrict__ b,
                                  const float* __restrict__ post_gamma,
                                  const float* __restrict__ gamma,
                                  float* __restrict__ out,
                                  float* __restrict__ y,
                                  int8_t* __restrict__ xq,
                                  float* __restrict__ xd,
                                  int hidden, float post_eps, float eps) {
    extern __shared__ __align__(16) float s_r[];
    __shared__ float warp_sums[32];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int nwarps = blockDim.x >> 5;
    const int n4 = hidden >> 2;

    float ss = 0.0f;
    for (int i4 = tid; i4 < n4; i4 += blockDim.x) {
        const float4 v = reinterpret_cast<const float4*>(b)[i4];
        reinterpret_cast<float4*>(s_r)[i4] = v;
        ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
    }
    const float inv1 = rsqrtf(block_sum(ss, warp_sums, lane, wid, nwarps) /
                              static_cast<float>(hidden) + post_eps);

    ss = 0.0f;
    for (int i4 = tid; i4 < n4; i4 += blockDim.x) {
        const float4 bv = reinterpret_cast<const float4*>(s_r)[i4];
        const float4 av = reinterpret_cast<const float4*>(a)[i4];
        const float4 pg = reinterpret_cast<const float4*>(post_gamma)[i4];
        float4 o;
        o.x = av.x + bv.x * inv1 * pg.x;
        o.y = av.y + bv.y * inv1 * pg.y;
        o.z = av.z + bv.z * inv1 * pg.z;
        o.w = av.w + bv.w * inv1 * pg.w;
        reinterpret_cast<float4*>(out)[i4] = o;
        reinterpret_cast<float4*>(s_r)[i4] = o;
        ss = fmaf(o.x, o.x, fmaf(o.y, o.y, fmaf(o.z, o.z, fmaf(o.w, o.w, ss))));
    }
    const float inv2 = rsqrtf(block_sum(ss, warp_sums, lane, wid, nwarps) /
                               static_cast<float>(hidden) + eps);

    const int nsub = hidden >> 5;
    for (int sb = wid; sb < nsub; sb += nwarps) {
        const int idx = sb * 32 + lane;
        const float yv = s_r[idx] * inv2 * gamma[idx];
        if (y) y[idx] = yv;
        quant32_lane(yv, xq, xd, idx, sb, lane);
    }
}

// -----------------------------------------------------------------------------
// GPU argmax: two-level reduction.
// -----------------------------------------------------------------------------

__device__ __forceinline__ bool better_pair(float va, int ia, float vb, int ib) {
    return (va > vb) || (va == vb && ia < ib);
}

__global__ void __launch_bounds__(kThreads)
argmax_partial_kernel(const float* __restrict__ x, int n,
                      float* __restrict__ out_val, int* __restrict__ out_id,
                      int nblocks) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int chunk = (n + nblocks - 1) / nblocks;
    const int i0 = b * chunk;
    const int i1 = min(n, i0 + chunk);
    float bv = -INFINITY;
    int bi = INT_MAX;
    for (int i = i0 + tid; i < i1; i += blockDim.x) {
        const float v = x[i];
        if (better_pair(v, i, bv, bi)) { bv = v; bi = i; }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
        if (better_pair(ov, oi, bv, bi)) { bv = ov; bi = oi; }
    }
    __shared__ float sv[8];
    __shared__ int si[8];
    const int lane = tid & 31, wid = tid >> 5;
    if (lane == 0) { sv[wid] = bv; si[wid] = bi; }
    __syncthreads();
    if (wid == 0) {
        bv = (lane < (blockDim.x >> 5)) ? sv[lane] : -INFINITY;
        bi = (lane < (blockDim.x >> 5)) ? si[lane] : INT_MAX;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (better_pair(ov, oi, bv, bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { out_val[b] = bv; out_id[b] = bi; }
    }
}

__global__ void __launch_bounds__(kThreads)
finalize_argmax_partial_kernel(float* __restrict__ logits, int n,
                               float scale, float softcap,
                               float* __restrict__ out_val, int* __restrict__ out_id,
                               int nblocks) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int chunk = (n + nblocks - 1) / nblocks;
    const int i0 = b * chunk;
    const int i1 = min(n, i0 + chunk);
    float bv = -INFINITY;
    int bi = INT_MAX;
    for (int i = i0 + tid; i < i1; i += blockDim.x) {
        float v = logits[i] * scale;
        if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
        logits[i] = v;
        if (better_pair(v, i, bv, bi)) { bv = v; bi = i; }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
        if (better_pair(ov, oi, bv, bi)) { bv = ov; bi = oi; }
    }
    __shared__ float sv[8];
    __shared__ int si[8];
    const int lane = tid & 31, wid = tid >> 5;
    if (lane == 0) { sv[wid] = bv; si[wid] = bi; }
    __syncthreads();
    if (wid == 0) {
        bv = (lane < (blockDim.x >> 5)) ? sv[lane] : -INFINITY;
        bi = (lane < (blockDim.x >> 5)) ? si[lane] : INT_MAX;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (better_pair(ov, oi, bv, bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { out_val[b] = bv; out_id[b] = bi; }
    }
}

__global__ void __launch_bounds__(kThreads)
argmax_final_kernel(const float* __restrict__ vals, const int* __restrict__ ids,
                    int nb, int* __restrict__ out_id, float* __restrict__ out_val) {
    const int tid = threadIdx.x;
    float bv = -INFINITY;
    int bi = INT_MAX;
    for (int i = tid; i < nb; i += blockDim.x) {
        if (better_pair(vals[i], ids[i], bv, bi)) { bv = vals[i]; bi = ids[i]; }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
        if (better_pair(ov, oi, bv, bi)) { bv = ov; bi = oi; }
    }
    __shared__ float sv[8];
    __shared__ int si[8];
    const int lane = tid & 31, wid = tid >> 5;
    if (lane == 0) { sv[wid] = bv; si[wid] = bi; }
    __syncthreads();
    if (wid == 0) {
        bv = (lane < 8) ? sv[lane] : -INFINITY;
        bi = (lane < 8) ? si[lane] : INT_MAX;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (better_pair(ov, oi, bv, bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { *out_id = bi; *out_val = bv; }
    }
}

// -----------------------------------------------------------------------------
// GPU iterative top-k (one CTA, k <= 256). Selection order: value desc, id asc.
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(1024)
topk_f32_kernel(const float* __restrict__ x, int n, int k,
                int* __restrict__ out_ids, float* __restrict__ out_vals) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    __shared__ float sv[32];
    __shared__ int si[32];
    __shared__ float s_pv;
    __shared__ int s_pi;

    float prev_v = 0.0f;
    int prev_i = -1;
    bool have_prev = false;

    for (int t = 0; t < k; ++t) {
        float bv = -INFINITY;
        int bi = INT_MAX;
        for (int i = tid; i < n; i += blockDim.x) {
            const float v = x[i];
            if (have_prev && !(v < prev_v || (v == prev_v && i > prev_i))) continue;
            if (better_pair(v, i, bv, bi)) { bv = v; bi = i; }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (better_pair(ov, oi, bv, bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { sv[wid] = bv; si[wid] = bi; }
        __syncthreads();
        if (wid == 0) {
            bv = (lane < 32) ? sv[lane] : -INFINITY;
            bi = (lane < 32) ? si[lane] : INT_MAX;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
                if (better_pair(ov, oi, bv, bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) { s_pv = bv; s_pi = bi; out_vals[t] = bv; out_ids[t] = bi; }
        }
        __syncthreads();
        prev_v = s_pv;
        prev_i = s_pi;
        have_prev = true;
    }
}

// -----------------------------------------------------------------------------
// INT8 KV cache append (one warp per KV head).
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(32)
kv_append_i8_kernel(const float* __restrict__ k, const float* __restrict__ v,
                    int8_t* __restrict__ k_cache, int8_t* __restrict__ v_cache,
                    float* __restrict__ k_scale, float* __restrict__ v_scale,
                    const int* __restrict__ d_pos, int ring,
                    int n_kv_heads, int head_dim, int cap) {
    const int h = blockIdx.x;
    if (h >= n_kv_heads) return;
    const int lane = threadIdx.x & 31;
    const int pos = __ldg(d_pos);
    const int slot = ring ? (pos & (cap - 1)) : pos;
    const int base = h * head_dim;
    const int d0 = lane * 4;
    const float* kp = k + base + d0;
    const float* vp = v + base + d0;
    float k0 = kp[0], k1 = kp[1], k2 = kp[2], k3 = kp[3];
    float v0 = vp[0], v1 = vp[1], v2 = vp[2], v3 = vp[3];
    float ak = fmaxf(fmaxf(fabsf(k0), fabsf(k1)), fmaxf(fabsf(k2), fabsf(k3)));
    float av = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ak = fmaxf(ak, __shfl_xor_sync(0xffffffffu, ak, off));
        av = fmaxf(av, __shfl_xor_sync(0xffffffffu, av, off));
    }
    const float ks = ak > 0.0f ? (ak / 127.0f) : 1.0f;
    const float vs = av > 0.0f ? (av / 127.0f) : 1.0f;
    const float ik = 1.0f / ks;
    const float iv = 1.0f / vs;
    int qk0 = max(-127, min(127, __float2int_rn(k0 * ik)));
    int qk1 = max(-127, min(127, __float2int_rn(k1 * ik)));
    int qk2 = max(-127, min(127, __float2int_rn(k2 * ik)));
    int qk3 = max(-127, min(127, __float2int_rn(k3 * ik)));
    int qv0 = max(-127, min(127, __float2int_rn(v0 * iv)));
    int qv1 = max(-127, min(127, __float2int_rn(v1 * iv)));
    int qv2 = max(-127, min(127, __float2int_rn(v2 * iv)));
    int qv3 = max(-127, min(127, __float2int_rn(v3 * iv)));
    const uint32_t pk = (uint32_t)(qk0 & 0xFF) | ((uint32_t)(qk1 & 0xFF) << 8) |
                        ((uint32_t)(qk2 & 0xFF) << 16) | ((uint32_t)(qk3 & 0xFF) << 24);
    const uint32_t pv = (uint32_t)(qv0 & 0xFF) | ((uint32_t)(qv1 & 0xFF) << 8) |
                        ((uint32_t)(qv2 & 0xFF) << 16) | ((uint32_t)(qv3 & 0xFF) << 24);
    const size_t off = (static_cast<size_t>(h) * cap + slot) * head_dim + d0;
    *reinterpret_cast<uint32_t*>(k_cache + off) = pk;
    *reinterpret_cast<uint32_t*>(v_cache + off) = pv;
    if (lane == 0) {
        k_scale[static_cast<size_t>(h) * cap + slot] = ks;
        v_scale[static_cast<size_t>(h) * cap + slot] = vs;
    }
}

__device__ __forceinline__ void unpack_i8x4(uint32_t pk, float scale,
                                            float& a, float& b, float& c, float& d) {
    a = static_cast<float>(static_cast<int8_t>(pk & 0xFFu)) * scale;
    b = static_cast<float>(static_cast<int8_t>((pk >> 8) & 0xFFu)) * scale;
    c = static_cast<float>(static_cast<int8_t>((pk >> 16) & 0xFFu)) * scale;
    d = static_cast<float>(static_cast<int8_t>(pk >> 24)) * scale;
}

__global__ void __launch_bounds__(kThreads)
attn_decode_i8_kernel(const float* __restrict__ q,
                      const int8_t* __restrict__ k_cache,
                      const int8_t* __restrict__ v_cache,
                      const float* __restrict__ k_scale,
                      const float* __restrict__ v_scale,
                      float* __restrict__ out,
                      const int* __restrict__ d_pos,
                      int n_q_heads, int n_kv_heads,
                      int head_dim, int cap, int ring, int window, float scale) {
    __shared__ float s_acc[kAttnSplits * 128];
    __shared__ float s_m[kAttnSplits];
    __shared__ float s_l[kAttnSplits];

    const int lane = threadIdx.x & 31;
    const int split = threadIdx.x >> 5;
    const int qh = blockIdx.x;
    if (qh >= n_q_heads) return;

    const int pos = __ldg(d_pos);
    const int win_start = ring ? max(0, pos - (window - 1)) : 0;
    const int ntok = pos - win_start + 1;
    const int t0 = win_start + (split * ntok) / kAttnSplits;
    const int t1 = win_start + ((split + 1) * ntok) / kAttnSplits;

    const int group = n_q_heads / n_kv_heads;
    const int kvh = qh / group;
    const int d0 = lane * 4;

    const float* qp = q + static_cast<size_t>(qh) * head_dim + d0;
    const float q0 = qp[0], q1 = qp[1], q2 = qp[2], q3 = qp[3];

    float m = -INFINITY;
    float l = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (int t = t0; t < t1; ++t) {
        const int slot = ring ? (t & (cap - 1)) : t;
        const size_t sc_idx = static_cast<size_t>(kvh) * cap + slot;
        const size_t base = sc_idx * head_dim + d0;
        const uint32_t pk = __ldg(reinterpret_cast<const uint32_t*>(k_cache + base));
        const uint32_t pv = __ldg(reinterpret_cast<const uint32_t*>(v_cache + base));
        const float ks = __ldg(k_scale + sc_idx);
        const float vs = __ldg(v_scale + sc_idx);
        float k0, k1, k2, k3, v0, v1, v2, v3;
        unpack_i8x4(pk, ks, k0, k1, k2, k3);
        unpack_i8x4(pv, vs, v0, v1, v2, v3);

        float dot = fmaf(q0, k0, fmaf(q1, k1, fmaf(q2, k2, q3 * k3)));
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xffffffffu, dot, off);
        }
        const float score = dot * scale;
        const float m_new = fmaxf(m, score);
        const float alpha = __expf(m - m_new);
        const float p = __expf(score - m_new);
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

// -----------------------------------------------------------------------------
// In-place Q4_K device repack.
// -----------------------------------------------------------------------------
__device__ __forceinline__ uint32_t q41_byte(uint32_t r0, uint32_t r1, uint32_t r2, int idx) {
    if (idx < 4) return (r0 >> (8 * idx)) & 0xFFu;
    if (idx < 8) return (r1 >> (8 * (idx - 4))) & 0xFFu;
    return (r2 >> (8 * (idx - 8))) & 0xFFu;
}

__device__ __forceinline__ uint32_t pack_lo_nibbles(uint32_t w) {
    const uint32_t o0 = (w & 0xFu) | ((w >> 4) & 0xF0u);
    const uint32_t o1 = ((w >> 16) & 0xFu) | ((w >> 20) & 0xF0u);
    return o0 | (o1 << 8);
}

__device__ __forceinline__ uint32_t pack_hi_nibbles(uint32_t w) {
    const uint32_t o0 = ((w >> 4) & 0xFu) | ((w >> 8) & 0xF0u);
    const uint32_t o1 = ((w >> 20) & 0xFu) | ((w >> 24) & 0xF0u);
    return o0 | (o1 << 8);
}

__global__ void __launch_bounds__(kThreads)
q4k_repack_device_kernel(Q4KBlock* __restrict__ blocks, size_t count) {
    const size_t bi = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (bi >= count) return;

    uint4* bp = reinterpret_cast<uint4*>(blocks + bi);
    const uint4 hdr = bp[0];
    uint4 qv[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) qv[i] = bp[i + 1];

    // Repack the 8 x 12-bit (scale,min) fields.
    const uint32_t r0 = hdr.y, r1 = hdr.z, r2 = hdr.w;
    uint32_t f[8];
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        uint32_t d, m;
        if (s < 4) {
            d = q41_byte(r0, r1, r2, s) & 63u;
            m = q41_byte(r0, r1, r2, s + 4) & 63u;
        } else {
            const uint32_t qj = q41_byte(r0, r1, r2, s);
            const uint32_t qj4 = q41_byte(r0, r1, r2, s + 4);
            const uint32_t qjm4 = q41_byte(r0, r1, r2, s - 4);
            d = (qj4 & 0x0Fu) | ((qjm4 >> 6) << 4);
            m = (qj4 >> 4) | ((qj >> 6) << 4);
        }
        f[s] = d | (m << 6);
    }
    uint4 nh;
    nh.x = hdr.x;
    nh.y = f[0] | (f[1] << 12) | (f[2] << 24);
    nh.z = (f[2] >> 8) | (f[3] << 4) | (f[4] << 16) | (f[5] << 28);
    nh.w = (f[5] >> 4) | (f[6] << 8) | (f[7] << 20);
    bp[0] = nh;

    // Repack qs: 4 old groups (2 uint4 each) -> 8 sub-blocks (1 uint4 each).
    uint4 nq[8];
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const uint32_t ow[8] = {
            qv[2 * g].x, qv[2 * g].y, qv[2 * g].z, qv[2 * g].w,
            qv[2 * g + 1].x, qv[2 * g + 1].y, qv[2 * g + 1].z, qv[2 * g + 1].w
        };
        uint32_t lw[4], hw[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            lw[k] = pack_lo_nibbles(ow[2 * k]) | (pack_lo_nibbles(ow[2 * k + 1]) << 16);
            hw[k] = pack_hi_nibbles(ow[2 * k]) | (pack_hi_nibbles(ow[2 * k + 1]) << 16);
        }
        nq[2 * g]     = make_uint4(lw[0], lw[1], lw[2], lw[3]);
        nq[2 * g + 1] = make_uint4(hw[0], hw[1], hw[2], hw[3]);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) bp[i + 1] = nq[i];
}

// -----------------------------------------------------------------------------
// Batched prefill kernels.
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(kThreads)
embed_q4k_rows_kernel(const Q4KBlock* __restrict__ W,
                      const int* __restrict__ d_tokens, int T, int nb,
                      float* __restrict__ y) {
    const int lane = threadIdx.x & 31;
    const int gw = (blockIdx.x * kThreads + threadIdx.x) >> 5;
    const int total = T * nb;
    if (gw >= total) return;
    const int t = gw / nb;
    const int kb = gw - t * nb;
    const int token = __ldg(d_tokens + t);
    const Q4KBlock* b = W + static_cast<size_t>(token) * nb + kb;

    const int s = lane >> 2;
    const int sc_byte = (12 * s) >> 3;
    const int sc_shift = (12 * s) & 7;
    const uint32_t q4 = __ldg(reinterpret_cast<const uint32_t*>(b->qs) + lane);
    const uint32_t dd = __ldg(reinterpret_cast<const uint32_t*>(b));
    const float d = __half2float(__ushort_as_half(static_cast<unsigned short>(dd & 0xFFFFu)));
    const float dmin = __half2float(__ushort_as_half(static_cast<unsigned short>(dd >> 16)));
    const uint8_t* sp = b->scales + sc_byte;
    const uint32_t raw = static_cast<uint32_t>(sp[0]) | (static_cast<uint32_t>(sp[1]) << 8);
    const uint32_t sm = raw >> sc_shift;
    const float sc = d * static_cast<float>(static_cast<int>(sm & 63u));
    const float mn = dmin * static_cast<float>(static_cast<int>((sm >> 6) & 63u));
    const int base = t * (nb * 256) + kb * 256 + lane * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int q = static_cast<int>((q4 >> (4 * i)) & 0xFu);
        y[base + i] = fmaf(static_cast<float>(q), sc, -mn);
    }
}

__global__ void __launch_bounds__(kThreads)
rmsnorm_f32_to_f16_rows_kernel(const float* __restrict__ x,
                               const float* __restrict__ gamma,
                               __half* __restrict__ y,
                               int hidden, float eps) {
    extern __shared__ float s_x[];
    __shared__ float warp_sums[32];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int nwarps = blockDim.x >> 5;
    const size_t off = static_cast<size_t>(row) * hidden;
    const float* xr = x + off;
    __half* yr = y + off;
    float ss = 0.0f;
    for (int i = tid; i < hidden; i += blockDim.x) {
        const float v = xr[i];
        s_x[i] = v;
        ss = fmaf(v, v, ss);
    }
    const float inv = rsqrtf(block_sum(ss, warp_sums, lane, wid, nwarps) /
                             static_cast<float>(hidden) + eps);
    for (int i = tid; i < hidden; i += blockDim.x) {
        const float v = s_x[i] * inv * (gamma ? gamma[i] : 1.0f);
        yr[i] = __float2half_rn(v);
    }
}

__global__ void __launch_bounds__(kThreads)
postnorm_add_rmsnorm_to_f16_rows_kernel(
        const float* __restrict__ a, const float* __restrict__ b,
        const float* __restrict__ post_gamma, const float* __restrict__ gamma,
        float* __restrict__ out, __half* __restrict__ y_h,
        int hidden, float post_eps, float eps) {
    extern __shared__ float s_r[];
    __shared__ float warp_sums[32];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int nwarps = blockDim.x >> 5;
    const size_t off = static_cast<size_t>(row) * hidden;
    const float* ar = a + off;
    const float* br = b + off;
    float* orow = out + off;
    __half* yrow = y_h + off;

    float ss = 0.0f;
    for (int i = tid; i < hidden; i += blockDim.x) {
        const float v = br[i];
        s_r[i] = v;
        ss = fmaf(v, v, ss);
    }
    const float inv1 = rsqrtf(block_sum(ss, warp_sums, lane, wid, nwarps) /
                              static_cast<float>(hidden) + post_eps);
    ss = 0.0f;
    for (int i = tid; i < hidden; i += blockDim.x) {
        const float tmp = s_r[i] * inv1 * post_gamma[i];
        const float v = ar[i] + tmp;
        orow[i] = v;
        s_r[i] = v;
        ss = fmaf(v, v, ss);
    }
    const float inv2 = rsqrtf(block_sum(ss, warp_sums, lane, wid, nwarps) /
                              static_cast<float>(hidden) + eps);
    for (int i = tid; i < hidden; i += blockDim.x) {
        const float v = s_r[i] * inv2 * gamma[i];
        yrow[i] = __float2half_rn(v);
    }
}

// -----------------------------------------------------------------------------
// Q4_K x F16 WMMA GEMM. CTA tile: 32 weight rows x 64 tokens; K step 128.
// 4 warps; each thread dequantizes one 32-weight sub-block per K half.
// -----------------------------------------------------------------------------
constexpr int kGemmBM = 64;
constexpr int kGemmBN = 64;
constexpr int kGemmBK = 128;
constexpr int kGemmLD = kGemmBK + 16; // pad to 288B stride (32B aligned for WMMA)

union H2U { uint32_t u; __half2 h; };

__device__ __forceinline__ __half2 h2_from_u32(uint32_t u) {
    H2U x; x.u = u; return x.h;
}
__device__ __forceinline__ uint32_t u32_from_h2(__half2 h) {
    H2U x; x.h = h; return x.u;
}

__device__ __forceinline__ void dequant_subblock_32(__half* dst, uint4 qpack,
                                                    float sc, float mn) {
    const __half2 sc2 = __float2half2_rn(sc);
    const __half2 negmn2 = __float2half2_rn(-mn);
    const __half2 magic = __float2half2_rn(1024.0f);
    const uint32_t ws[4] = {qpack.x, qpack.y, qpack.z, qpack.w};
    uint32_t outw[16];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t w = ws[i];
        const uint32_t lo = w & 0x0F0F0F0Fu;
        const uint32_t hi = (w >> 4) & 0x0F0F0F0Fu;
        const uint32_t qa = __byte_perm(lo, hi, 0x5140u);
        const uint32_t qb = __byte_perm(lo, hi, 0x7362u);
        auto conv4 = [&](uint32_t q4, uint32_t& o0, uint32_t& o1) {
            const uint32_t h01 = 0x64006400u | (q4 & 0xFFu) | ((q4 & 0xFF00u) << 8);
            const uint32_t h23 = 0x64006400u | ((q4 >> 16) & 0xFFu) |
                                 ((q4 >> 8) & 0xFF0000u);
            const __half2 q01 = __hsub2(h2_from_u32(h01), magic);
            const __half2 q23 = __hsub2(h2_from_u32(h23), magic);
            o0 = u32_from_h2(__hfma2(q01, sc2, negmn2));
            o1 = u32_from_h2(__hfma2(q23, sc2, negmn2));
        };
        conv4(qa, outw[4 * i], outw[4 * i + 1]);
        conv4(qb, outw[4 * i + 2], outw[4 * i + 3]);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint4 v;
        v.x = outw[4 * i]; v.y = outw[4 * i + 1];
        v.z = outw[4 * i + 2]; v.w = outw[4 * i + 3];
        reinterpret_cast<uint4*>(dst)[i] = v;
    }
}

__global__ void __launch_bounds__(256, 2)
gemm_q4k_f32_half_wmma_kernel(
        const Q4KBlock* __restrict__ W0, float* __restrict__ Y0, int N0,
        const Q4KBlock* __restrict__ W1, float* __restrict__ Y1, int N1,
        const Q4KBlock* __restrict__ W2, float* __restrict__ Y2, int N2,
        const Q4KBlock* __restrict__ W3, float* __restrict__ Y3, int N3,
        const __half* __restrict__ X, int T, int K) {
    extern __shared__ __align__(32) uint8_t smem_raw[];
    __half* sA = reinterpret_cast<__half*>(smem_raw);
    __half* sB = sA + kGemmBM * kGemmLD;
    float* sC = reinterpret_cast<float*>(sA); // 64 x 64 F32 aliases sA

    const int tid = threadIdx.x;   // 0..255
    const int warp = tid >> 5;     // 0..7
    const int row_grp = warp >> 1; // 0..3 (16 rows each)
    const int col_grp = warp & 1;  // 0..1 (32 tokens each)
    const int tile_row = tid >> 2; // 0..63
    const int j = tid & 3;         // 0..3

    const int tiles0 = (N0 + kGemmBM - 1) / kGemmBM;
    const int tiles1 = (N1 + kGemmBM - 1) / kGemmBM;
    const int tiles2 = (N2 + kGemmBM - 1) / kGemmBM;
    const int tile = blockIdx.x;
    const Q4KBlock* W = nullptr;
    float* Y = nullptr;
    int N = 0;
    int tile_base = 0;
    if (tile < tiles0) { W = W0; Y = Y0; N = N0; tile_base = tile; }
    else if (tile < tiles0 + tiles1) { W = W1; Y = Y1; N = N1; tile_base = tile - tiles0; }
    else if (tile < tiles0 + tiles1 + tiles2) { W = W2; Y = Y2; N = N2; tile_base = tile - tiles0 - tiles1; }
    else { W = W3; Y = Y3; N = N3; tile_base = tile - tiles0 - tiles1 - tiles2; }
    const int row_start = tile_base * kGemmBM;
    const int nb = K >> 8;
    const int local_row = row_start + tile_row;
    const bool row_valid = local_row < N;

    const int base_col = col_grp * 32;
    const bool active0 = base_col < T;
    const bool active1 = base_col + 16 < T;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc0, acc1;
    wmma::fill_fragment(acc0, 0.0f);
    wmma::fill_fragment(acc1, 0.0f);

    for (int kb = 0; kb < nb; ++kb) {
#pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            // Dequantize weights for this 64-row x 128-K chunk.
            __half* dstA = sA + tile_row * kGemmLD + j * 32;
            if (row_valid) {
                const Q4KBlock* b = W + static_cast<size_t>(local_row) * nb + kb;
                const int s = kh * 4 + j;
                const int sc_byte = (12 * s) >> 3;
                const int sc_shift = (12 * s) & 7;
                const uint32_t dd = __ldg(reinterpret_cast<const uint32_t*>(b));
                const float d = __half2float(__ushort_as_half(static_cast<unsigned short>(dd & 0xFFFFu)));
                const float dmin = __half2float(__ushort_as_half(static_cast<unsigned short>(dd >> 16)));
                const uint8_t* sp = b->scales + sc_byte;
                const uint32_t raw = static_cast<uint32_t>(sp[0]) | (static_cast<uint32_t>(sp[1]) << 8);
                const uint32_t sm = raw >> sc_shift;
                const float sc = d * static_cast<float>(static_cast<int>(sm & 63u));
                const float mn = dmin * static_cast<float>(static_cast<int>((sm >> 6) & 63u));
                const uint4 qpack = __ldg(reinterpret_cast<const uint4*>(b->qs + 16 * s));
                dequant_subblock_32(dstA, qpack, sc, mn);
            } else {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    reinterpret_cast<uint4*>(dstA)[i] = make_uint4(0, 0, 0, 0);
                }
            }

            // Load activations into sB (zeros for t >= T).
            const int gk = kb * 256 + kh * 128;
            for (int idx = tid; idx < 64 * 16; idx += 256) {
                const int t = idx >> 4;
                const int v = idx & 15;
                uint4 val = make_uint4(0, 0, 0, 0);
                if (t < T) {
                    val = __ldg(reinterpret_cast<const uint4*>(X + static_cast<size_t>(t) * K + gk) + v);
                }
                reinterpret_cast<uint4*>(sB + t * kGemmLD)[v] = val;
            }
            __syncthreads();

            const int row_off = row_grp * 16;
            for (int kk = 0; kk < kGemmBK; kk += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> af;
                wmma::load_matrix_sync(af, sA + row_off * kGemmLD + kk, kGemmLD);
                if (active0) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> bf;
                    wmma::load_matrix_sync(bf, sB + base_col * kGemmLD + kk, kGemmLD);
                    wmma::mma_sync(acc0, af, bf, acc0);
                }
                if (active1) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> bf;
                    wmma::load_matrix_sync(bf, sB + (base_col + 16) * kGemmLD + kk, kGemmLD);
                    wmma::mma_sync(acc1, af, bf, acc1);
                }
            }
            __syncthreads();
        }
    }
    __syncthreads();

    // Store fragments into sC (aliases sA) as [64 rows][64 tokens] F32.
    const int row_off = row_grp * 16;
    if (active0) {
        wmma::store_matrix_sync(sC + row_off * 64 + base_col, acc0, 64,
                                wmma::mem_row_major);
    }
    if (active1) {
        wmma::store_matrix_sync(sC + row_off * 64 + base_col + 16, acc1, 64,
                                wmma::mem_row_major);
    }
    __syncthreads();

    for (int idx = tid; idx < T * kGemmBM; idx += 256) {
        const int t = idx / kGemmBM;
        const int r = idx - t * kGemmBM;
        const int grow = row_start + r;
        if (grow < N) {
            Y[static_cast<size_t>(t) * N + grow] = sC[r * 64 + t];
        }
    }
}

__global__ void __launch_bounds__(kThreads)
sigmoid_mul_f32_to_f16_kernel(const float* __restrict__ attn,
                              const float* __restrict__ gate,
                              __half* __restrict__ out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float s = 1.0f / (1.0f + __expf(-gate[i]));
        out[i] = __float2half_rn(attn[i] * s);
    }
}

__global__ void __launch_bounds__(kThreads)
swiglu_f32_to_f16_kernel(const float* __restrict__ gate,
                         const float* __restrict__ up,
                         __half* __restrict__ out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float g = gate[i];
        const float s = 1.0f / (1.0f + __expf(-g));
        out[i] = __float2half_rn((g * s) * up[i]);
    }
}

__global__ void __launch_bounds__(32)
qk_norm_rope_rows_kernel(float* __restrict__ q, float* __restrict__ k,
                         const float* __restrict__ q_gamma,
                         const float* __restrict__ k_gamma,
                         const float* __restrict__ cos_tab,
                         const float* __restrict__ sin_tab,
                         int pos0, int T, int n_q_heads, int n_kv_heads,
                         int head_dim, int rotary_dim, int do_rope, float eps) {
    const int htot = n_q_heads + n_kv_heads;
    const int bh = blockIdx.x;
    const int t = bh / htot;
    const int h = bh - t * htot;
    if (t >= T) return;
    const bool is_q = h < n_q_heads;
    const int hi = is_q ? h : h - n_q_heads;
    if (!is_q && hi >= n_kv_heads) return;

    float* base = is_q ? (q + static_cast<size_t>(t) * n_q_heads * head_dim)
                       : (k + static_cast<size_t>(t) * n_kv_heads * head_dim);
    float* v = base + static_cast<size_t>(hi) * head_dim;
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
        const int pos = pos0 + t;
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

__global__ void __launch_bounds__(32)
kv_append_i8_rows_kernel(const float* __restrict__ k,
                         const float* __restrict__ v,
                         int8_t* __restrict__ k_cache,
                         int8_t* __restrict__ v_cache,
                         float* __restrict__ k_scale,
                         float* __restrict__ v_scale,
                         int pos0, int T, int ring, int n_kv_heads,
                         int head_dim, int cap) {
    const int bh = blockIdx.x;
    const int t = bh / n_kv_heads;
    const int h = bh - t * n_kv_heads;
    if (t >= T) return;
    const int lane = threadIdx.x & 31;
    const int pos = pos0 + t;
    const int slot = ring ? (pos & (cap - 1)) : pos;
    const float* kp = k + (static_cast<size_t>(t) * n_kv_heads + h) * head_dim + lane * 4;
    const float* vp = v + (static_cast<size_t>(t) * n_kv_heads + h) * head_dim + lane * 4;
    float k0 = kp[0], k1 = kp[1], k2 = kp[2], k3 = kp[3];
    float v0 = vp[0], v1 = vp[1], v2 = vp[2], v3 = vp[3];
    float ak = fmaxf(fmaxf(fabsf(k0), fabsf(k1)), fmaxf(fabsf(k2), fabsf(k3)));
    float av = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ak = fmaxf(ak, __shfl_xor_sync(0xffffffffu, ak, off));
        av = fmaxf(av, __shfl_xor_sync(0xffffffffu, av, off));
    }
    const float ks = ak > 0.0f ? (ak / 127.0f) : 1.0f;
    const float vs = av > 0.0f ? (av / 127.0f) : 1.0f;
    const float ik = 1.0f / ks;
    const float iv = 1.0f / vs;
    int qk0 = max(-127, min(127, __float2int_rn(k0 * ik)));
    int qk1 = max(-127, min(127, __float2int_rn(k1 * ik)));
    int qk2 = max(-127, min(127, __float2int_rn(k2 * ik)));
    int qk3 = max(-127, min(127, __float2int_rn(k3 * ik)));
    int qv0 = max(-127, min(127, __float2int_rn(v0 * iv)));
    int qv1 = max(-127, min(127, __float2int_rn(v1 * iv)));
    int qv2 = max(-127, min(127, __float2int_rn(v2 * iv)));
    int qv3 = max(-127, min(127, __float2int_rn(v3 * iv)));
    const uint32_t pk = (uint32_t)(qk0 & 0xFF) | ((uint32_t)(qk1 & 0xFF) << 8) |
                        ((uint32_t)(qk2 & 0xFF) << 16) | ((uint32_t)(qk3 & 0xFF) << 24);
    const uint32_t pv = (uint32_t)(qv0 & 0xFF) | ((uint32_t)(qv1 & 0xFF) << 8) |
                        ((uint32_t)(qv2 & 0xFF) << 16) | ((uint32_t)(qv3 & 0xFF) << 24);
    const size_t off = (static_cast<size_t>(h) * cap + slot) * head_dim + lane * 4;
    *reinterpret_cast<uint32_t*>(k_cache + off) = pk;
    *reinterpret_cast<uint32_t*>(v_cache + off) = pv;
    if (lane == 0) {
        k_scale[static_cast<size_t>(h) * cap + slot] = ks;
        v_scale[static_cast<size_t>(h) * cap + slot] = vs;
    }
}

__global__ void __launch_bounds__(512)
attn_prefill_i8_kernel(const float* __restrict__ q,
                       const int8_t* __restrict__ k_cache,
                       const int8_t* __restrict__ v_cache,
                       const float* __restrict__ k_scale,
                       const float* __restrict__ v_scale,
                       float* __restrict__ out,
                       int pos0, int T, int n_q_heads, int n_kv_heads,
                       int head_dim, int cap, int ring, int window,
                       float scale) {
    const int t = blockIdx.x / n_kv_heads;
    const int kvh = blockIdx.x - t * n_kv_heads;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int group = n_q_heads / n_kv_heads;
    if (t >= T || warp >= group) return;
    const int qh = kvh * group + warp;
    const int qpos = pos0 + t;
    const int win_start = ring ? max(0, qpos - (window - 1)) : 0;
    const int d0 = lane * 4;

    const float* qp = q + (static_cast<size_t>(t) * n_q_heads + qh) * head_dim + d0;
    const float q0 = qp[0], q1 = qp[1], q2 = qp[2], q3 = qp[3];
    float m = -INFINITY;
    float l = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (int tt = win_start; tt <= qpos; ++tt) {
        const int slot = ring ? (tt & (cap - 1)) : tt;
        const size_t sc_idx = static_cast<size_t>(kvh) * cap + slot;
        const size_t base = sc_idx * head_dim + d0;
        const uint32_t pk = __ldg(reinterpret_cast<const uint32_t*>(k_cache + base));
        const uint32_t pv = __ldg(reinterpret_cast<const uint32_t*>(v_cache + base));
        const float ks = __ldg(k_scale + sc_idx);
        const float vs = __ldg(v_scale + sc_idx);
        float k0, k1, k2, k3, v0, v1, v2, v3;
        unpack_i8x4(pk, ks, k0, k1, k2, k3);
        unpack_i8x4(pv, vs, v0, v1, v2, v3);
        float dot = fmaf(q0, k0, fmaf(q1, k1, fmaf(q2, k2, q3 * k3)));
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xffffffffu, dot, off);
        }
        const float score = dot * scale;
        const float m_new = fmaxf(m, score);
        const float alpha = __expf(m - m_new);
        const float p = __expf(score - m_new);
        l = l * alpha + p;
        a0 = fmaf(a0, alpha, p * v0);
        a1 = fmaf(a1, alpha, p * v1);
        a2 = fmaf(a2, alpha, p * v2);
        a3 = fmaf(a3, alpha, p * v3);
        m = m_new;
    }
    const float inv_l = 1.0f / l;
    float* op = out + (static_cast<size_t>(t) * n_q_heads + qh) * head_dim + d0;
    op[0] = a0 * inv_l;
    op[1] = a1 * inv_l;
    op[2] = a2 * inv_l;
    op[3] = a3 * inv_l;
}

// Split-K variant for small-T speculative verification (grid = T * n_q_heads,
// one CTA per (token, query head), 8 warps split the key range). Used only by
// the verify path so prompt prefill keeps the exact original reduction order.
constexpr int kPrefillSplits = 8;

__global__ void __launch_bounds__(kPrefillSplits * 32)
attn_prefill_i8_split_kernel(const float* __restrict__ q,
                             const int8_t* __restrict__ k_cache,
                             const int8_t* __restrict__ v_cache,
                             const float* __restrict__ k_scale,
                             const float* __restrict__ v_scale,
                             float* __restrict__ out,
                             int pos0, int T, int n_q_heads, int n_kv_heads,
                             int head_dim, int cap, int ring, int window,
                             float scale) {
    __shared__ float s_acc[kPrefillSplits * 128];
    __shared__ float s_m[kPrefillSplits];
    __shared__ float s_l[kPrefillSplits];
    __shared__ float s_w[kPrefillSplits];
    const int t = blockIdx.x / n_q_heads;
    const int qh = blockIdx.x - t * n_q_heads;
    if (t >= T) return;
    const int lane = threadIdx.x & 31;
    const int split = threadIdx.x >> 5;
    const int group = n_q_heads / n_kv_heads;
    const int kvh = qh / group;
    const int qpos = pos0 + t;
    const int win_start = ring ? max(0, qpos - (window - 1)) : 0;
    const int ntok = qpos - win_start + 1;
    const int t0 = win_start + (split * ntok) / kPrefillSplits;
    const int t1 = win_start + ((split + 1) * ntok) / kPrefillSplits;
    const int d0 = lane * 4;

    const float* qp = q + (static_cast<size_t>(t) * n_q_heads + qh) * head_dim + d0;
    const float q0 = qp[0], q1 = qp[1], q2 = qp[2], q3 = qp[3];
    float m = -INFINITY;
    float l = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int tt = t0; tt < t1; ++tt) {
        const int slot = ring ? (tt & (cap - 1)) : tt;
        const size_t sc_idx = static_cast<size_t>(kvh) * cap + slot;
        const size_t base = sc_idx * head_dim + d0;
        const uint32_t pk = __ldg(reinterpret_cast<const uint32_t*>(k_cache + base));
        const uint32_t pv = __ldg(reinterpret_cast<const uint32_t*>(v_cache + base));
        const float ks = __ldg(k_scale + sc_idx);
        const float vs = __ldg(v_scale + sc_idx);
        float k0, k1, k2, k3, v0, v1, v2, v3;
        unpack_i8x4(pk, ks, k0, k1, k2, k3);
        unpack_i8x4(pv, vs, v0, v1, v2, v3);
        float dot = fmaf(q0, k0, fmaf(q1, k1, fmaf(q2, k2, q3 * k3)));
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xffffffffu, dot, off);
        }
        const float score = dot * scale;
        float alpha, p;
        if (score > m) {
            alpha = __expf(m - score);
            p = 1.0f;
            m = score;
        } else {
            alpha = 1.0f;
            p = __expf(score - m);
        }
        l = l * alpha + p;
        a0 = fmaf(a0, alpha, p * v0);
        a1 = fmaf(a1, alpha, p * v1);
        a2 = fmaf(a2, alpha, p * v2);
        a3 = fmaf(a3, alpha, p * v3);
    }
    *reinterpret_cast<float4*>(s_acc + split * 128 + d0) =
        make_float4(a0, a1, a2, a3);
    if (lane == 0) { s_m[split] = m; s_l[split] = l; }
    __syncthreads();
    if (split != 0) return;

    float mv = (lane < kPrefillSplits) ? s_m[lane] : -INFINITY;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        mv = fmaxf(mv, __shfl_xor_sync(0xffffffffu, mv, off));
    }
    const float M = mv;
    if (lane < kPrefillSplits) s_w[lane] = __expf(s_m[lane] - M);
    __syncwarp();
    float L = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
#pragma unroll
    for (int s = 0; s < kPrefillSplits; ++s) {
        const float w = s_w[s];
        L += s_l[s] * w;
        const float4 pa = *reinterpret_cast<const float4*>(s_acc + s * 128 + d0);
        o0 = fmaf(pa.x, w, o0);
        o1 = fmaf(pa.y, w, o1);
        o2 = fmaf(pa.z, w, o2);
        o3 = fmaf(pa.w, w, o3);
    }
    const float inv_l = 1.0f / L;
    float* op = out + (static_cast<size_t>(t) * n_q_heads + qh) * head_dim + d0;
    op[0] = o0 * inv_l;
    op[1] = o1 * inv_l;
    op[2] = o2 * inv_l;
    op[3] = o3 * inv_l;
}

__global__ void __launch_bounds__(kThreads)
quantize_q8_1_f16_kernel(const __half* __restrict__ x,
                         int8_t* __restrict__ xq,
                         float* __restrict__ xd, int nsub) {
    const int lane = threadIdx.x & 31;
    const int gwarp = (blockIdx.x * kThreads + threadIdx.x) >> 5;
    if (gwarp >= nsub) return;
    const int idx = gwarp * 32 + lane;
    const float v = __half2float(x[idx]);
    float amax = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    const float d = amax > 0.0f ? (amax / 127.0f) : 1.0f;
    int q = __float2int_rn(v / d);
    q = max(-127, min(127, q));
    xq[idx] = static_cast<int8_t>(q);
    if (lane == 0) xd[gwarp] = d;
}

__global__ void __launch_bounds__(kThreads)
argmax_rows_kernel(const float* __restrict__ x, int n,
                   int* __restrict__ out_ids, float* __restrict__ out_vals) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const float* xr = x + static_cast<size_t>(row) * n;
    float bv = -INFINITY;
    int bi = INT_MAX;
    for (int i = tid; i < n; i += blockDim.x) {
        const float v = xr[i];
        if (better_pair(v, i, bv, bi)) { bv = v; bi = i; }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
        if (better_pair(ov, oi, bv, bi)) { bv = ov; bi = oi; }
    }
    __shared__ float sv[8];
    __shared__ int si[8];
    if (lane == 0) { sv[wid] = bv; si[wid] = bi; }
    __syncthreads();
    if (wid == 0) {
        bv = (lane < (blockDim.x >> 5)) ? sv[lane] : -INFINITY;
        bi = (lane < (blockDim.x >> 5)) ? si[lane] : INT_MAX;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (better_pair(ov, oi, bv, bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { out_ids[row] = bi; out_vals[row] = bv; }
    }
}

// -----------------------------------------------------------------------------
// Batched Q8 DP4A GEMV for small T (compile-time unrolled T).
// Each warp computes R output rows across T tokens, reading each weight block
// once and reusing the per-token activation loads (xq/xd/xsum) across R rows.
// Per-lane math and accumulation order are unchanged vs. the 1-row kernel.
// -----------------------------------------------------------------------------
constexpr int batch_rows_for_t(int T) { return T <= 7 ? 4 : 3; }

template <int T, int R>
__global__ void __launch_bounds__(kThreads, 3)
gemm_q4k_f32_q8_batched_kernel(
        const Q4KBlock* __restrict__ W0, float* __restrict__ Y0, int N0,
        const Q4KBlock* __restrict__ W1, float* __restrict__ Y1, int N1,
        const Q4KBlock* __restrict__ W2, float* __restrict__ Y2, int N2,
        const Q4KBlock* __restrict__ W3, float* __restrict__ Y3, int N3,
        const int8_t* __restrict__ xq, const float* __restrict__ xd,
        const int* __restrict__ xsum, int K) {
    const int lane = threadIdx.x & 31;
    const int group = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int g0 = (N0 + R - 1) / R;
    const int g1 = (N1 + R - 1) / R;
    const int g2 = (N2 + R - 1) / R;
    const int g3 = (N3 + R - 1) / R;
    if (group >= g0 + g1 + g2 + g3) return;

    const Q4KBlock* W = nullptr;
    float* Y = nullptr;
    int N = 0, r0 = 0;
    if (group < g0) { W = W0; Y = Y0; N = N0; r0 = group * R; }
    else if (group < g0 + g1) { W = W1; Y = Y1; N = N1; r0 = (group - g0) * R; }
    else if (group < g0 + g1 + g2) { W = W2; Y = Y2; N = N2; r0 = (group - g0 - g1) * R; }
    else { W = W3; Y = Y3; N = N3; r0 = (group - g0 - g1 - g2) * R; }
    const int nvalid = min(R, N - r0);

    const int nb = K >> 8;
    const int nsub = K >> 5;
    const int s = lane >> 2;
    const int sc_byte = (12 * s) >> 3;
    const int sc_shift = (12 * s) & 7;
    const int koff = lane * 8;
    const Q4KBlock* wbase = W + static_cast<size_t>(r0) * nb;

    float acc[R * T];
#pragma unroll
    for (int i = 0; i < R * T; ++i) acc[i] = 0.0f;

#pragma unroll 1
    for (int kb = 0; kb < nb; ++kb) {
        uint32_t qa[R], qb[R];
        float s0[R], b0[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (r < nvalid) {
                const Q4KBlock* b = wbase + static_cast<size_t>(r) * nb + kb;
                const uint32_t q4 = __ldg(reinterpret_cast<const uint32_t*>(b->qs) + lane);
                const uint32_t lo = q4 & 0x0F0F0F0Fu;
                const uint32_t hi = (q4 >> 4) & 0x0F0F0F0Fu;
                qa[r] = __byte_perm(lo, hi, 0x5140u);
                qb[r] = __byte_perm(lo, hi, 0x7362u);
                const uint32_t dd = __ldg(reinterpret_cast<const uint32_t*>(b));
                const float d = __half2float(__ushort_as_half(static_cast<unsigned short>(dd & 0xFFFFu)));
                const float dmin = __half2float(__ushort_as_half(static_cast<unsigned short>(dd >> 16)));
                const uint8_t* sp = b->scales + sc_byte;
                const uint32_t raw = static_cast<uint32_t>(sp[0]) | (static_cast<uint32_t>(sp[1]) << 8);
                const uint32_t sm = raw >> sc_shift;
                s0[r] = d * static_cast<float>(static_cast<int>(sm & 63u));
                b0[r] = dmin * static_cast<float>(static_cast<int>((sm >> 6) & 63u));
            } else {
                qa[r] = 0; qb[r] = 0; s0[r] = 0.0f; b0[r] = 0.0f;
            }
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const uint2 xw = __ldg(reinterpret_cast<const uint2*>(
                xq + static_cast<size_t>(t) * K + kb * 256 + koff));
            const float dx = __ldg(xd + static_cast<size_t>(t) * nsub + kb * 8 + s);
            const int sx = __ldg(xsum + static_cast<size_t>(t) * (K >> 3) + kb * 32 + lane);
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if (r < nvalid) {
                    int dot = __dp4a(static_cast<int>(qa[r]), static_cast<int>(xw.x), 0);
                    dot = __dp4a(static_cast<int>(qb[r]), static_cast<int>(xw.y), dot);
                    acc[r * T + t] = fmaf(static_cast<float>(dot) * dx, s0[r], acc[r * T + t]);
                    acc[r * T + t] = fmaf(-static_cast<float>(sx) * dx, b0[r], acc[r * T + t]);
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        if (r < nvalid) {
#pragma unroll
            for (int t = 0; t < T; ++t) {
                float a = acc[r * T + t];
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) a += __shfl_xor_sync(0xffffffffu, a, off);
                if (lane == 0) Y[static_cast<size_t>(t) * N + (r0 + r)] = a;
            }
        }
    }
}

__global__ void __launch_bounds__(kThreads)
quantize_q8_1_f16_rows_kernel(const __half* __restrict__ x,
                              int8_t* __restrict__ xq,
                              float* __restrict__ xd,
                              int* __restrict__ xsum,
                              int total, int nsub, int K) {
    const int lane = threadIdx.x & 31;
    const int gwarp = (blockIdx.x * kThreads + threadIdx.x) >> 5;
    if (gwarp >= total) return;
    const int row = gwarp / nsub;
    const int sb = gwarp - row * nsub;
    const int idx = sb * 32 + lane;
    const float v = __half2float(x[static_cast<size_t>(row) * K + idx]);
    float amax = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    const float d = amax > 0.0f ? (amax / 127.0f) : 1.0f;
    int q = __float2int_rn(v / d);
    q = max(-127, min(127, q));
    xq[static_cast<size_t>(row) * K + idx] = static_cast<int8_t>(q);
    if (lane == 0) xd[static_cast<size_t>(row) * nsub + sb] = d;
    if (xsum) {
        int s = q;
        s += __shfl_xor_sync(0xffffffffu, s, 1);
        s += __shfl_xor_sync(0xffffffffu, s, 2);
        s += __shfl_xor_sync(0xffffffffu, s, 4);
        if ((lane & 7) == 0) {
            xsum[static_cast<size_t>(row) * (K >> 3) + (sb << 2) + (lane >> 3)] = s;
        }
    }
}

// -----------------------------------------------------------------------------
// Fused decode KV norm+RoPE+append and fused gated attention+quantize.
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(32)
kv_norm_rope_append_i8_kernel(const float* __restrict__ k,
                              const float* __restrict__ v,
                              const float* __restrict__ k_gamma,
                              const float* __restrict__ cos_tab,
                              const float* __restrict__ sin_tab,
                              const int* __restrict__ d_pos, int do_rope,
                              int rotary_dim, int ring, int n_kv_heads,
                              int head_dim, int cap, float eps,
                              int8_t* __restrict__ k_cache,
                              int8_t* __restrict__ v_cache,
                              float* __restrict__ k_scale,
                              float* __restrict__ v_scale) {
    const int h = blockIdx.x;
    if (h >= n_kv_heads) return;
    const int lane = threadIdx.x & 31;
    const int d0 = lane * 4;
    const float* kp = k + static_cast<size_t>(h) * head_dim + d0;
    const float* vp = v + static_cast<size_t>(h) * head_dim + d0;
    float k0 = kp[0], k1 = kp[1], k2 = kp[2], k3 = kp[3];
    const float v0 = vp[0], v1 = vp[1], v2 = vp[2], v3 = vp[3];
    float ss = fmaf(k0, k0, fmaf(k1, k1, fmaf(k2, k2, k3 * k3)));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ss += __shfl_xor_sync(0xffffffffu, ss, off);
    }
    const float inv = rsqrtf(ss / static_cast<float>(head_dim) + eps);
    k0 = k0 * inv * k_gamma[d0];
    k1 = k1 * inv * k_gamma[d0 + 1];
    k2 = k2 * inv * k_gamma[d0 + 2];
    k3 = k3 * inv * k_gamma[d0 + 3];
    if (do_rope) {
        const int pos = __ldg(d_pos);
        const int half = rotary_dim >> 1;
        const float* c = cos_tab + static_cast<size_t>(pos) * half;
        const float* s = sin_tab + static_cast<size_t>(pos) * half;
        const int p0 = 2 * lane;
        const int p1 = p0 + 1;
        const float c0 = c[p0], s0 = s[p0];
        const float c1 = c[p1], s1 = s[p1];
        const float a0 = k0 * c0 - k1 * s0;
        const float b0 = k0 * s0 + k1 * c0;
        const float a1 = k2 * c1 - k3 * s1;
        const float b1 = k2 * s1 + k3 * c1;
        k0 = a0; k1 = b0; k2 = a1; k3 = b1;
    }
    float ak = fmaxf(fmaxf(fabsf(k0), fabsf(k1)), fmaxf(fabsf(k2), fabsf(k3)));
    float av = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ak = fmaxf(ak, __shfl_xor_sync(0xffffffffu, ak, off));
        av = fmaxf(av, __shfl_xor_sync(0xffffffffu, av, off));
    }
    const float ks = ak > 0.0f ? (ak / 127.0f) : 1.0f;
    const float vs = av > 0.0f ? (av / 127.0f) : 1.0f;
    const float ik = 1.0f / ks;
    const float iv = 1.0f / vs;
    int qk0 = max(-127, min(127, __float2int_rn(k0 * ik)));
    int qk1 = max(-127, min(127, __float2int_rn(k1 * ik)));
    int qk2 = max(-127, min(127, __float2int_rn(k2 * ik)));
    int qk3 = max(-127, min(127, __float2int_rn(k3 * ik)));
    int qv0 = max(-127, min(127, __float2int_rn(v0 * iv)));
    int qv1 = max(-127, min(127, __float2int_rn(v1 * iv)));
    int qv2 = max(-127, min(127, __float2int_rn(v2 * iv)));
    int qv3 = max(-127, min(127, __float2int_rn(v3 * iv)));
    const uint32_t pk = (uint32_t)(qk0 & 0xFF) | ((uint32_t)(qk1 & 0xFF) << 8) |
                        ((uint32_t)(qk2 & 0xFF) << 16) | ((uint32_t)(qk3 & 0xFF) << 24);
    const uint32_t pv = (uint32_t)(qv0 & 0xFF) | ((uint32_t)(qv1 & 0xFF) << 8) |
                        ((uint32_t)(qv2 & 0xFF) << 16) | ((uint32_t)(qv3 & 0xFF) << 24);
    const int pos = __ldg(d_pos);
    const int slot = ring ? (pos & (cap - 1)) : pos;
    const size_t off = (static_cast<size_t>(h) * cap + slot) * head_dim + d0;
    *reinterpret_cast<uint32_t*>(k_cache + off) = pk;
    *reinterpret_cast<uint32_t*>(v_cache + off) = pv;
    if (lane == 0) {
        k_scale[static_cast<size_t>(h) * cap + slot] = ks;
        v_scale[static_cast<size_t>(h) * cap + slot] = vs;
    }
}

__global__ void __launch_bounds__(kDecodeSplits * 32)
attn_decode_gated_i8_kernel(const float* __restrict__ q,
                            const float* __restrict__ gate,
                            const float* __restrict__ q_gamma,
                            const float* __restrict__ cos_tab,
                            const float* __restrict__ sin_tab,
                            const int8_t* __restrict__ k_cache,
                            const int8_t* __restrict__ v_cache,
                            const float* __restrict__ k_scale,
                            const float* __restrict__ v_scale,
                            int8_t* __restrict__ xq,
                            float* __restrict__ xd,
                            const int* __restrict__ d_pos, int do_rope,
                            int rotary_dim, int n_q_heads, int n_kv_heads,
                            int head_dim, int cap, int ring, int window,
                            float scale, float eps) {
    static_assert(kDecodeSplits == 32, "final reduction assumes 32 lanes/splits");
    __shared__ float s_acc[kDecodeSplits * 128];
    __shared__ float s_m[kDecodeSplits];
    __shared__ float s_l[kDecodeSplits];
    __shared__ float s_w[kDecodeSplits];
    __shared__ float s_q[128];
    const int lane = threadIdx.x & 31;
    const int split = threadIdx.x >> 5;
    const int qh = blockIdx.x;
    if (qh >= n_q_heads) return;
    const int pos = __ldg(d_pos);
    const int win_start = ring ? max(0, pos - (window - 1)) : 0;
    const int ntok = pos - win_start + 1;
    const int t0 = win_start + (split * ntok) / kDecodeSplits;
    const int t1 = win_start + ((split + 1) * ntok) / kDecodeSplits;
    const int group = n_q_heads / n_kv_heads;
    const int kvh = qh / group;
    const int d0 = lane * 4;

    // Q per-head RMSNorm + optional RoPE computed once per CTA.
    if (split == 0) {
        const float* qp = q + static_cast<size_t>(qh) * head_dim + d0;
        float q0 = qp[0], q1 = qp[1], q2 = qp[2], q3 = qp[3];
        float qss = fmaf(q0, q0, fmaf(q1, q1, fmaf(q2, q2, q3 * q3)));
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            qss += __shfl_xor_sync(0xffffffffu, qss, off);
        }
        const float qinv = rsqrtf(qss / static_cast<float>(head_dim) + eps);
        q0 = q0 * qinv * q_gamma[d0];
        q1 = q1 * qinv * q_gamma[d0 + 1];
        q2 = q2 * qinv * q_gamma[d0 + 2];
        q3 = q3 * qinv * q_gamma[d0 + 3];
        if (do_rope) {
            const int half = rotary_dim >> 1;
            const float* c = cos_tab + static_cast<size_t>(pos) * half;
            const float* s = sin_tab + static_cast<size_t>(pos) * half;
            const int p0 = 2 * lane;
            const int p1 = p0 + 1;
            const float c0 = c[p0], s0 = s[p0];
            const float c1 = c[p1], s1 = s[p1];
            const float a0 = q0 * c0 - q1 * s0;
            const float b0 = q0 * s0 + q1 * c0;
            const float a1 = q2 * c1 - q3 * s1;
            const float b1 = q2 * s1 + q3 * c1;
            q0 = a0; q1 = b0; q2 = a1; q3 = b1;
        }
        *reinterpret_cast<float4*>(s_q + d0) = make_float4(q0, q1, q2, q3);
    }
    __syncthreads();
    const float4 qv = *reinterpret_cast<const float4*>(s_q + d0);
    const float q0 = qv.x, q1 = qv.y, q2 = qv.z, q3 = qv.w;

    // Keep the exact fixed-32 token partition. Warps whose chunk is empty
    // skip the token loop and the shared writes.
    const bool worker = (t0 < t1);

    float m = -INFINITY;
    float l = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    if (worker) {
        for (int t = t0; t < t1; ++t) {
            const int slot = ring ? (t & (cap - 1)) : t;
            const size_t sc_idx = static_cast<size_t>(kvh) * cap + slot;
            const size_t base = sc_idx * head_dim + d0;
            const uint32_t pk = __ldg(reinterpret_cast<const uint32_t*>(k_cache + base));
            const uint32_t pv = __ldg(reinterpret_cast<const uint32_t*>(v_cache + base));
            const float ks = __ldg(k_scale + sc_idx);
            const float vs = __ldg(v_scale + sc_idx);
            float k0, k1, k2, k3, v0, v1, v2, v3;
            unpack_i8x4(pk, ks, k0, k1, k2, k3);
            unpack_i8x4(pv, vs, v0, v1, v2, v3);
            float dot = fmaf(q0, k0, fmaf(q1, k1, fmaf(q2, k2, q3 * k3)));
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                dot += __shfl_xor_sync(0xffffffffu, dot, off);
            }
            const float score = dot * scale;
            float alpha, p;
            if (score > m) {
                alpha = __expf(m - score);
                p = 1.0f;
                m = score;
            } else {
                alpha = 1.0f;
                p = __expf(score - m);
            }
            l = l * alpha + p;
            a0 = fmaf(a0, alpha, p * v0);
            a1 = fmaf(a1, alpha, p * v1);
            a2 = fmaf(a2, alpha, p * v2);
            a3 = fmaf(a3, alpha, p * v3);
        }
        *reinterpret_cast<float4*>(s_acc + split * 128 + d0) =
            make_float4(a0, a1, a2, a3);
        if (lane == 0) { s_m[split] = m; s_l[split] = l; }
    }
    __syncthreads();
    if (split != 0) return;

    // Split 0: lanes cooperate on the split max and per-split exp weights
    // (one warp-wide exp instead of kDecodeSplits exp instructions).
    const bool lane_ne = (lane * ntok) / kDecodeSplits < ((lane + 1) * ntok) / kDecodeSplits;
    float mv = lane_ne ? s_m[lane] : -INFINITY;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        mv = fmaxf(mv, __shfl_xor_sync(0xffffffffu, mv, off));
    }
    const float M = mv;
    const float wv = lane_ne ? __expf(s_m[lane] - M) : 0.0f;
    if (lane_ne) s_w[lane] = wv;
    __syncwarp();
    float L = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
#pragma unroll
    for (int s = 0; s < kDecodeSplits; ++s) {
        if ((s * ntok) / kDecodeSplits < ((s + 1) * ntok) / kDecodeSplits) {
            const float w = s_w[s];
            L += s_l[s] * w;
            const float4 pa = *reinterpret_cast<const float4*>(s_acc + s * 128 + d0);
            o0 = fmaf(pa.x, w, o0);
            o1 = fmaf(pa.y, w, o1);
            o2 = fmaf(pa.z, w, o2);
            o3 = fmaf(pa.w, w, o3);
        }
    }
    const float inv_l = 1.0f / L;
    const float* gp = gate + static_cast<size_t>(qh) * head_dim + d0;
    const float g0 = gp[0], g1 = gp[1], g2 = gp[2], g3 = gp[3];
    const float sig0 = 1.0f / (1.0f + __expf(-g0));
    const float sig1 = 1.0f / (1.0f + __expf(-g1));
    const float sig2 = 1.0f / (1.0f + __expf(-g2));
    const float sig3 = 1.0f / (1.0f + __expf(-g3));
    const float v0 = o0 * inv_l * sig0;
    const float v1 = o1 * inv_l * sig1;
    const float v2 = o2 * inv_l * sig2;
    const float v3 = o3 * inv_l * sig3;
    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    const float d = amax > 0.0f ? (amax / 127.0f) : 1.0f;
    int i0 = max(-127, min(127, __float2int_rn(v0 / d)));
    int i1 = max(-127, min(127, __float2int_rn(v1 / d)));
    int i2 = max(-127, min(127, __float2int_rn(v2 / d)));
    int i3 = max(-127, min(127, __float2int_rn(v3 / d)));
    const uint32_t packed = (uint32_t)(i0 & 0xFF) | ((uint32_t)(i1 & 0xFF) << 8) |
                            ((uint32_t)(i2 & 0xFF) << 16) | ((uint32_t)(i3 & 0xFF) << 24);
    *reinterpret_cast<uint32_t*>(xq + static_cast<size_t>(qh) * head_dim + d0) = packed;
    if ((lane & 7) == 0) {
        xd[qh * (head_dim >> 5) + (lane >> 3)] = d;
    }
}

// -----------------------------------------------------------------------------
// Per-slot / continuous-batching decode kernels.
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(32)
qk_norm_rope_rows_pos_kernel(float* __restrict__ q, float* __restrict__ k,
                             const float* __restrict__ q_gamma,
                             const float* __restrict__ k_gamma,
                             const float* __restrict__ cos_tab,
                             const float* __restrict__ sin_tab,
                             const int* __restrict__ d_pos, int T,
                             int n_q_heads, int n_kv_heads,
                             int head_dim, int rotary_dim, int do_rope,
                             float eps) {
    const int htot = n_q_heads + n_kv_heads;
    const int bh = blockIdx.x;
    const int t = bh / htot;
    const int h = bh - t * htot;
    if (t >= T) return;
    const bool is_q = h < n_q_heads;
    const int hi = is_q ? h : h - n_q_heads;
    if (!is_q && hi >= n_kv_heads) return;

    float* base = is_q ? (q + static_cast<size_t>(t) * n_q_heads * head_dim)
                       : (k + static_cast<size_t>(t) * n_kv_heads * head_dim);
    float* v = base + static_cast<size_t>(hi) * head_dim;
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
        const int pos = __ldg(d_pos + t);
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

__global__ void __launch_bounds__(32)
kv_append_i8_rows_slot_kernel(const float* __restrict__ k,
                              const float* __restrict__ v,
                              int8_t* __restrict__ k_cache,
                              int8_t* __restrict__ v_cache,
                              float* __restrict__ k_scale,
                              float* __restrict__ v_scale,
                              const int* __restrict__ d_pos,
                              const int* __restrict__ d_slots,
                              int T, int ring, int n_kv_heads,
                              int head_dim, int cap, int64_t slot_stride) {
    const int bh = blockIdx.x;
    const int t = bh / n_kv_heads;
    const int h = bh - t * n_kv_heads;
    if (t >= T) return;
    const int lane = threadIdx.x & 31;
    const int pos = __ldg(d_pos + t);
    const int slot_id = __ldg(d_slots + t);
    const size_t slot_off = static_cast<size_t>(slot_id) * static_cast<size_t>(slot_stride);
    int8_t* kc = k_cache + slot_off;
    int8_t* vc = v_cache + slot_off;
    float* ks = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(k_scale) + slot_off);
    float* vs = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(v_scale) + slot_off);
    const int ring_slot = ring ? (pos & (cap - 1)) : pos;
    const float* kp = k + (static_cast<size_t>(t) * n_kv_heads + h) * head_dim + lane * 4;
    const float* vp = v + (static_cast<size_t>(t) * n_kv_heads + h) * head_dim + lane * 4;
    float k0 = kp[0], k1 = kp[1], k2 = kp[2], k3 = kp[3];
    float v0 = vp[0], v1 = vp[1], v2 = vp[2], v3 = vp[3];
    float ak = fmaxf(fmaxf(fabsf(k0), fabsf(k1)), fmaxf(fabsf(k2), fabsf(k3)));
    float av = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ak = fmaxf(ak, __shfl_xor_sync(0xffffffffu, ak, off));
        av = fmaxf(av, __shfl_xor_sync(0xffffffffu, av, off));
    }
    const float kscale = ak > 0.0f ? (ak / 127.0f) : 1.0f;
    const float vscale = av > 0.0f ? (av / 127.0f) : 1.0f;
    const float ik = 1.0f / kscale;
    const float iv = 1.0f / vscale;
    int qk0 = max(-127, min(127, __float2int_rn(k0 * ik)));
    int qk1 = max(-127, min(127, __float2int_rn(k1 * ik)));
    int qk2 = max(-127, min(127, __float2int_rn(k2 * ik)));
    int qk3 = max(-127, min(127, __float2int_rn(k3 * ik)));
    int qv0 = max(-127, min(127, __float2int_rn(v0 * iv)));
    int qv1 = max(-127, min(127, __float2int_rn(v1 * iv)));
    int qv2 = max(-127, min(127, __float2int_rn(v2 * iv)));
    int qv3 = max(-127, min(127, __float2int_rn(v3 * iv)));
    const uint32_t pk = (uint32_t)(qk0 & 0xFF) | ((uint32_t)(qk1 & 0xFF) << 8) |
                        ((uint32_t)(qk2 & 0xFF) << 16) | ((uint32_t)(qk3 & 0xFF) << 24);
    const uint32_t pv = (uint32_t)(qv0 & 0xFF) | ((uint32_t)(qv1 & 0xFF) << 8) |
                        ((uint32_t)(qv2 & 0xFF) << 16) | ((uint32_t)(qv3 & 0xFF) << 24);
    const size_t off = (static_cast<size_t>(h) * cap + ring_slot) * head_dim + lane * 4;
    *reinterpret_cast<uint32_t*>(kc + off) = pk;
    *reinterpret_cast<uint32_t*>(vc + off) = pv;
    if (lane == 0) {
        ks[static_cast<size_t>(h) * cap + ring_slot] = kscale;
        vs[static_cast<size_t>(h) * cap + ring_slot] = vscale;
    }
}

__global__ void __launch_bounds__(kDecodeSplits * 32)
attn_decode_batch_gated_i8_kernel(
        const float* __restrict__ q,
        const float* __restrict__ gate,
        const int8_t* __restrict__ k_cache,
        const int8_t* __restrict__ v_cache,
        const float* __restrict__ k_scale,
        const float* __restrict__ v_scale,
        __half* __restrict__ out,
        const int* __restrict__ d_pos,
        const int* __restrict__ d_slots,
        int n_q_heads, int n_kv_heads,
        int head_dim, int cap, int ring, int window,
        float scale, int64_t slot_stride) {
    __shared__ float s_acc[kDecodeSplits * 128];
    __shared__ float s_m[kDecodeSplits];
    __shared__ float s_l[kDecodeSplits];
    const int lane = threadIdx.x & 31;
    const int split = threadIdx.x >> 5;
    const int t = blockIdx.x / n_q_heads;
    const int qh = blockIdx.x - t * n_q_heads;
    if (qh >= n_q_heads) return;
    const int pos = __ldg(d_pos + t);
    const int slot_id = __ldg(d_slots + t);
    const size_t slot_off = static_cast<size_t>(slot_id) * static_cast<size_t>(slot_stride);
    const int8_t* kc = k_cache + slot_off;
    const int8_t* vc = v_cache + slot_off;
    const float* ks = reinterpret_cast<const float*>(reinterpret_cast<const uint8_t*>(k_scale) + slot_off);
    const float* vs = reinterpret_cast<const float*>(reinterpret_cast<const uint8_t*>(v_scale) + slot_off);
    const int win_start = ring ? max(0, pos - (window - 1)) : 0;
    const int ntok = pos - win_start + 1;
    const int t0 = win_start + (split * ntok) / kDecodeSplits;
    const int t1 = win_start + ((split + 1) * ntok) / kDecodeSplits;
    const int group = n_q_heads / n_kv_heads;
    const int kvh = qh / group;
    const int d0 = lane * 4;

    const float* qp = q + (static_cast<size_t>(t) * n_q_heads + qh) * head_dim + d0;
    const float q0 = qp[0], q1 = qp[1], q2 = qp[2], q3 = qp[3];

    float m = -INFINITY;
    float l = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int tt = t0; tt < t1; ++tt) {
        const int ring_slot = ring ? (tt & (cap - 1)) : tt;
        const size_t sc_idx = static_cast<size_t>(kvh) * cap + ring_slot;
        const size_t base = sc_idx * head_dim + d0;
        const uint32_t pk = __ldg(reinterpret_cast<const uint32_t*>(kc + base));
        const uint32_t pv = __ldg(reinterpret_cast<const uint32_t*>(vc + base));
        const float ksc = __ldg(ks + sc_idx);
        const float vsc = __ldg(vs + sc_idx);
        float k0, k1, k2, k3, v0, v1, v2, v3;
        unpack_i8x4(pk, ksc, k0, k1, k2, k3);
        unpack_i8x4(pv, vsc, v0, v1, v2, v3);
        float dot = fmaf(q0, k0, fmaf(q1, k1, fmaf(q2, k2, q3 * k3)));
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xffffffffu, dot, off);
        }
        const float score = dot * scale;
        const float m_new = fmaxf(m, score);
        const float alpha = __expf(m - m_new);
        const float p = __expf(score - m_new);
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
        for (int s = 0; s < kDecodeSplits; ++s) M = fmaxf(M, s_m[s]);
        float L = 0.0f;
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
#pragma unroll
        for (int s = 0; s < kDecodeSplits; ++s) {
            const float w = __expf(s_m[s] - M);
            L += s_l[s] * w;
            const float* pa = s_acc + s * 128 + d0;
            o0 = fmaf(pa[0], w, o0);
            o1 = fmaf(pa[1], w, o1);
            o2 = fmaf(pa[2], w, o2);
            o3 = fmaf(pa[3], w, o3);
        }
        const float inv_l = 1.0f / L;
        const float* gp = gate + (static_cast<size_t>(t) * n_q_heads + qh) * head_dim + d0;
        const float g0 = gp[0], g1 = gp[1], g2 = gp[2], g3 = gp[3];
        const float sig0 = 1.0f / (1.0f + __expf(-g0));
        const float sig1 = 1.0f / (1.0f + __expf(-g1));
        const float sig2 = 1.0f / (1.0f + __expf(-g2));
        const float sig3 = 1.0f / (1.0f + __expf(-g3));
        __half* op = out + (static_cast<size_t>(t) * n_q_heads + qh) * head_dim + d0;
        op[0] = __float2half_rn(o0 * inv_l * sig0);
        op[1] = __float2half_rn(o1 * inv_l * sig1);
        op[2] = __float2half_rn(o2 * inv_l * sig2);
        op[3] = __float2half_rn(o3 * inv_l * sig3);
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

void gemm_q4k_f32_q8_tr_launch(
        const Q4KBlock* w0, float* y0, int n0,
        const Q4KBlock* w1, float* y1, int n1,
        const Q4KBlock* w2, float* y2, int n2,
        const Q4KBlock* w3, float* y3, int n3,
        const int8_t* xq, const float* xd, int T, int K, cudaStream_t stream) {
    const int tot = n0 + n1 + n2 + n3;
    if (tot <= 0 || K <= 0 || (K & 255) != 0 || T < 1 || T > 8) return;
    const int grid = (tot + 7) / 8;
#define TR_CASE(TT) case TT: gemm_q4k_f32_q8_tr_kernel<TT><<<grid, kThreads, 0, stream>>>( \
        w0, y0, n0, w1, y1, n1, w2, y2, n2, w3, y3, n3, xq, xd, K); break;
    switch (T) {
        TR_CASE(1) TR_CASE(2) TR_CASE(3) TR_CASE(4)
        TR_CASE(5) TR_CASE(6) TR_CASE(7) TR_CASE(8)
    }
#undef TR_CASE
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

void q4k_repack_device_launch(Q4KBlock* blocks, size_t count, cudaStream_t stream) {
    if (count == 0) return;
    const size_t grid = (count + kThreads - 1) / kThreads;
    q4k_repack_device_kernel<<<grid, kThreads, 0, stream>>>(blocks, count);
}

void embed_norm_prenorm_quant_launch(const float* x, const float* gamma,
                                     float* resid, float* y,
                                     int8_t* xq, float* xd, int hidden, float eps,
                                     cudaStream_t stream) {
    if (hidden > 0 && hidden <= kNormFastMaxHidden && (hidden & 127) == 0) {
        embed_norm_prenorm_quant_fast_kernel<<<1, kNormThreads, 0, stream>>>(
            x, gamma, resid, y, xq, xd, hidden, eps);
        return;
    }
    const size_t shmem = static_cast<size_t>(hidden) * sizeof(float);
    if (shmem > 48 * 1024) {
        cudaFuncSetAttribute(embed_norm_prenorm_quant_kernel,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(shmem));
    }
    embed_norm_prenorm_quant_kernel<<<1, kNormThreads, shmem, stream>>>(
        x, gamma, resid, y, xq, xd, hidden, eps);
}

void postnorm_add_rmsnorm_quant_launch(const float* a, const float* b,
                                       const float* post_gamma, const float* gamma,
                                       float* out, float* y, int8_t* xq, float* xd,
                                       int hidden, float post_eps, float eps,
                                       cudaStream_t stream) {
    if (hidden > 0 && hidden <= kNormFastMaxHidden && (hidden & 127) == 0) {
        postnorm_add_rmsnorm_quant_fast_kernel<<<1, kNormThreads, 0, stream>>>(
            a, b, post_gamma, gamma, out, y, xq, xd, hidden, post_eps, eps);
        return;
    }
    const size_t shmem = static_cast<size_t>(hidden) * sizeof(float);
    if (shmem > 48 * 1024) {
        cudaFuncSetAttribute(postnorm_add_rmsnorm_quant_kernel,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(shmem));
    }
    postnorm_add_rmsnorm_quant_kernel<<<1, kNormThreads, shmem, stream>>>(
        a, b, post_gamma, gamma, out, y, xq, xd, hidden, post_eps, eps);
}

void argmax_f32_launch(const float* x, int n, int* out_id, float* out_val,
                       float* scratch, int scratch_blocks, cudaStream_t stream) {
    if (n <= 0) return;
    int nb = (n + 1023) / 1024;
    if (nb < 1) nb = 1;
    if (nb > scratch_blocks) nb = scratch_blocks;
    float* vals = scratch;
    int* ids = reinterpret_cast<int*>(scratch + scratch_blocks);
    argmax_partial_kernel<<<nb, kThreads, 0, stream>>>(x, n, vals, ids, nb);
    argmax_final_kernel<<<1, kThreads, 0, stream>>>(vals, ids, nb, out_id, out_val);
}

void finalize_logits_argmax_launch(float* logits, int n, float scale,
                                   float softcap, int* out_id, float* out_val,
                                   float* scratch, int scratch_blocks,
                                   cudaStream_t stream) {
    if (n <= 0) return;
    int nb = (n + 1023) / 1024;
    if (nb < 1) nb = 1;
    if (nb > scratch_blocks) nb = scratch_blocks;
    float* vals = scratch;
    int* ids = reinterpret_cast<int*>(scratch + scratch_blocks);
    finalize_argmax_partial_kernel<<<nb, kThreads, 0, stream>>>(
        logits, n, scale, softcap, vals, ids, nb);
    argmax_final_kernel<<<1, kThreads, 0, stream>>>(vals, ids, nb, out_id, out_val);
}

void topk_f32_launch(const float* x, int n, int k, int* out_ids, float* out_vals,
                     cudaStream_t stream) {
    if (n <= 0 || k <= 0) return;
    topk_f32_kernel<<<1, 1024, 0, stream>>>(x, n, k, out_ids, out_vals);
}

void kv_append_i8_launch(const float* k, const float* v,
                         int8_t* k_cache, int8_t* v_cache,
                         float* k_scale, float* v_scale,
                         const int* pos, int ring, int n_kv_heads,
                         int head_dim, int cap, cudaStream_t stream) {
    kv_append_i8_kernel<<<n_kv_heads, 32, 0, stream>>>(
        k, v, k_cache, v_cache, k_scale, v_scale, pos, ring, n_kv_heads, head_dim, cap);
}

void attn_decode_i8_launch(const float* q,
                           const int8_t* k_cache, const int8_t* v_cache,
                           const float* k_scale, const float* v_scale,
                           float* out, const int* pos,
                           int n_q_heads, int n_kv_heads, int head_dim,
                           int cap, int ring, int window, float scale,
                           cudaStream_t stream) {
    attn_decode_i8_kernel<<<n_q_heads, kThreads, 0, stream>>>(
        q, k_cache, v_cache, k_scale, v_scale, out, pos,
        n_q_heads, n_kv_heads, head_dim, cap, ring, window, scale);
}

void embed_q4k_rows_launch(const Q4KBlock* W, const int* tokens, int T, int K,
                           float* y, cudaStream_t stream) {
    if (T <= 0 || K <= 0 || (K & 255) != 0) return;
    const int nb = K >> 8;
    const int total_warps = T * nb;
    const int grid = (total_warps + 7) / 8;
    embed_q4k_rows_kernel<<<grid, kThreads, 0, stream>>>(W, tokens, T, nb, y);
}

void rmsnorm_f32_to_f16_rows_launch(const float* x, const float* gamma,
                                    __half* y, int rows, int hidden, float eps,
                                    cudaStream_t stream) {
    if (rows <= 0) return;
    const size_t shmem = static_cast<size_t>(hidden) * sizeof(float);
    if (shmem > 48 * 1024) {
        cudaFuncSetAttribute(rmsnorm_f32_to_f16_rows_kernel,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(shmem));
    }
    rmsnorm_f32_to_f16_rows_kernel<<<rows, kThreads, shmem, stream>>>(
        x, gamma, y, hidden, eps);
}

void postnorm_add_rmsnorm_to_f16_rows_launch(
        const float* a, const float* b, const float* post_gamma, const float* gamma,
        float* out, __half* y_h, int rows, int hidden, float post_eps, float eps,
        cudaStream_t stream) {
    if (rows <= 0) return;
    const size_t shmem = static_cast<size_t>(hidden) * sizeof(float);
    if (shmem > 48 * 1024) {
        cudaFuncSetAttribute(postnorm_add_rmsnorm_to_f16_rows_kernel,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(shmem));
    }
    postnorm_add_rmsnorm_to_f16_rows_kernel<<<rows, kThreads, shmem, stream>>>(
        a, b, post_gamma, gamma, out, y_h, hidden, post_eps, eps);
}

void gemm_q4k_f32_half_wmma_launch(
        const Q4KBlock* w0, float* y0, int n0,
        const Q4KBlock* w1, float* y1, int n1,
        const Q4KBlock* w2, float* y2, int n2,
        const Q4KBlock* w3, float* y3, int n3,
        const __half* x, int T, int K, cudaStream_t stream) {
    if (T <= 0 || K <= 0 || (K & 255) != 0) return;
    const int tiles = (n0 + kGemmBM - 1) / kGemmBM +
                      (n1 + kGemmBM - 1) / kGemmBM +
                      (n2 + kGemmBM - 1) / kGemmBM +
                      (n3 + kGemmBM - 1) / kGemmBM;
    if (tiles <= 0) return;
    const size_t shmem = (kGemmBM * kGemmLD + kGemmBN * kGemmLD) * sizeof(__half);
    gemm_q4k_f32_half_wmma_kernel<<<tiles, 256, shmem, stream>>>(
        w0, y0, n0, w1, y1, n1, w2, y2, n2, w3, y3, n3, x, T, K);
}

void sigmoid_mul_f32_to_f16_launch(const float* attn, const float* gate,
                                   __half* out, int n, cudaStream_t stream) {
    const int grid = (n + kThreads - 1) / kThreads;
    sigmoid_mul_f32_to_f16_kernel<<<grid, kThreads, 0, stream>>>(attn, gate, out, n);
}

void swiglu_f32_to_f16_launch(const float* gate, const float* up,
                              __half* out, int n, cudaStream_t stream) {
    const int grid = (n + kThreads - 1) / kThreads;
    swiglu_f32_to_f16_kernel<<<grid, kThreads, 0, stream>>>(gate, up, out, n);
}

void qk_norm_rope_rows_f32_launch(float* q, float* k,
                                  const float* q_gamma, const float* k_gamma,
                                  const float* cos_tab, const float* sin_tab,
                                  int pos0, int T, int n_q_heads, int n_kv_heads,
                                  int head_dim, int rotary_dim, int do_rope,
                                  float eps, cudaStream_t stream) {
    const int grid = T * (n_q_heads + n_kv_heads);
    qk_norm_rope_rows_kernel<<<grid, 32, 0, stream>>>(
        q, k, q_gamma, k_gamma, cos_tab, sin_tab, pos0, T,
        n_q_heads, n_kv_heads, head_dim, rotary_dim, do_rope, eps);
}

void kv_append_i8_rows_launch(const float* k, const float* v,
                              int8_t* k_cache, int8_t* v_cache,
                              float* k_scale, float* v_scale,
                              int pos0, int T, int ring, int n_kv_heads,
                              int head_dim, int cap, cudaStream_t stream) {
    const int grid = T * n_kv_heads;
    kv_append_i8_rows_kernel<<<grid, 32, 0, stream>>>(
        k, v, k_cache, v_cache, k_scale, v_scale, pos0, T, ring,
        n_kv_heads, head_dim, cap);
}

void attn_prefill_i8_launch(const float* q,
                            const int8_t* k_cache, const int8_t* v_cache,
                            const float* k_scale, const float* v_scale,
                            float* out, int pos0, int T,
                            int n_q_heads, int n_kv_heads, int head_dim,
                            int cap, int ring, int window, float scale,
                            cudaStream_t stream) {
    const int group = n_q_heads / n_kv_heads;
    const int grid = T * n_kv_heads;
    const int threads = 32 * group;
    attn_prefill_i8_kernel<<<grid, threads, 0, stream>>>(
        q, k_cache, v_cache, k_scale, v_scale, out, pos0, T,
        n_q_heads, n_kv_heads, head_dim, cap, ring, window, scale);
}

void attn_prefill_i8_split_launch(const float* q,
                                  const int8_t* k_cache, const int8_t* v_cache,
                                  const float* k_scale, const float* v_scale,
                                  float* out, int pos0, int T,
                                  int n_q_heads, int n_kv_heads, int head_dim,
                                  int cap, int ring, int window, float scale,
                                  cudaStream_t stream) {
    if (T <= 0) return;
    attn_prefill_i8_split_kernel<<<T * n_q_heads, kPrefillSplits * 32, 0, stream>>>(
        q, k_cache, v_cache, k_scale, v_scale, out, pos0, T,
        n_q_heads, n_kv_heads, head_dim, cap, ring, window, scale);
}

void kv_norm_rope_append_i8_launch(const float* k, const float* v,
                                   const float* k_gamma,
                                   const float* cos_tab, const float* sin_tab,
                                   const int* pos, int do_rope, int rotary_dim,
                                   int ring, int n_kv_heads, int head_dim,
                                   int cap, float eps,
                                   int8_t* k_cache, int8_t* v_cache,
                                   float* k_scale, float* v_scale,
                                   cudaStream_t stream) {
    kv_norm_rope_append_i8_kernel<<<n_kv_heads, 32, 0, stream>>>(
        k, v, k_gamma, cos_tab, sin_tab, pos, do_rope, rotary_dim, ring,
        n_kv_heads, head_dim, cap, eps, k_cache, v_cache, k_scale, v_scale);
}

void attn_decode_gated_i8_launch(const float* q, const float* gate,
                                 const float* q_gamma,
                                 const float* cos_tab, const float* sin_tab,
                                 const int8_t* k_cache, const int8_t* v_cache,
                                 const float* k_scale, const float* v_scale,
                                 int8_t* xq, float* xd, const int* pos,
                                 int do_rope, int rotary_dim,
                                 int n_q_heads, int n_kv_heads, int head_dim,
                                 int cap, int ring, int window, float scale,
                                 float eps, cudaStream_t stream) {
    attn_decode_gated_i8_kernel<<<n_q_heads, kDecodeSplits * 32, 0, stream>>>(
        q, gate, q_gamma, cos_tab, sin_tab, k_cache, v_cache, k_scale, v_scale,
        xq, xd, pos, do_rope, rotary_dim, n_q_heads, n_kv_heads, head_dim,
        cap, ring, window, scale, eps);
}

void qk_norm_rope_rows_pos_f32_launch(float* q, float* k,
                                      const float* q_gamma, const float* k_gamma,
                                      const float* cos_tab, const float* sin_tab,
                                      const int* d_pos, int T,
                                      int n_q_heads, int n_kv_heads,
                                      int head_dim, int rotary_dim, int do_rope,
                                      float eps, cudaStream_t stream) {
    const int grid = T * (n_q_heads + n_kv_heads);
    qk_norm_rope_rows_pos_kernel<<<grid, 32, 0, stream>>>(
        q, k, q_gamma, k_gamma, cos_tab, sin_tab, d_pos, T,
        n_q_heads, n_kv_heads, head_dim, rotary_dim, do_rope, eps);
}

void kv_append_i8_rows_slot_launch(const float* k, const float* v,
                                   int8_t* k_cache, int8_t* v_cache,
                                   float* k_scale, float* v_scale,
                                   const int* d_pos, const int* d_slots,
                                   int T, int ring, int n_kv_heads,
                                   int head_dim, int cap, int64_t slot_stride,
                                   cudaStream_t stream) {
    const int grid = T * n_kv_heads;
    kv_append_i8_rows_slot_kernel<<<grid, 32, 0, stream>>>(
        k, v, k_cache, v_cache, k_scale, v_scale, d_pos, d_slots,
        T, ring, n_kv_heads, head_dim, cap, slot_stride);
}

void attn_decode_batch_gated_i8_launch(
        const float* q, const float* gate,
        const int8_t* k_cache, const int8_t* v_cache,
        const float* k_scale, const float* v_scale,
        __half* out, const int* d_pos, const int* d_slots, int T,
        int n_q_heads, int n_kv_heads, int head_dim, int cap, int ring,
        int window, float scale, int64_t slot_stride, cudaStream_t stream) {
    if (T <= 0) return;
    const int grid = T * n_q_heads;
    attn_decode_batch_gated_i8_kernel<<<grid, kDecodeSplits * 32, 0, stream>>>(
        q, gate, k_cache, v_cache, k_scale, v_scale,
        out, d_pos, d_slots, n_q_heads, n_kv_heads,
        head_dim, cap, ring, window, scale, slot_stride);
}

void quantize_q8_1_f16_row_launch(const __half* x, int8_t* xq, float* xd,
                                  int K, cudaStream_t stream) {
    if (K <= 0 || (K & 255) != 0) return;
    const int nsub = K >> 5;
    const int grid = (nsub + 7) / 8;
    quantize_q8_1_f16_kernel<<<grid, kThreads, 0, stream>>>(x, xq, xd, nsub);
}

void argmax_rows_f32_launch(const float* x, int rows, int n, int* out_ids,
                            float* out_vals, cudaStream_t stream) {
    if (rows <= 0 || n <= 0) return;
    argmax_rows_kernel<<<rows, kThreads, 0, stream>>>(x, n, out_ids, out_vals);
}

void quantize_q8_1_f16_rows_launch(const __half* x, int8_t* xq, float* xd,
                                   int* xsum, int rows, int K, cudaStream_t stream) {
    if (rows <= 0 || K <= 0 || (K & 255) != 0) return;
    const int nsub = K >> 5;
    const int total = rows * nsub;
    const int grid = (total + 7) / 8;
    quantize_q8_1_f16_rows_kernel<<<grid, kThreads, 0, stream>>>(
        x, xq, xd, xsum, total, nsub, K);
}

void gemm_q4k_f32_q8_batched_launch(
        const Q4KBlock* w0, float* y0, int n0,
        const Q4KBlock* w1, float* y1, int n1,
        const Q4KBlock* w2, float* y2, int n2,
        const Q4KBlock* w3, float* y3, int n3,
        const int8_t* xq, const float* xd, const int* xsum, int T, int K,
        cudaStream_t stream) {
    const int tot = n0 + n1 + n2 + n3;
    if (tot <= 0 || K <= 0 || (K & 255) != 0 || T < 1 || T > 8) return;
#define GB_CASE(TT) case TT: { \
        constexpr int R = batch_rows_for_t(TT); \
        const int groups = (n0 + R - 1) / R + (n1 + R - 1) / R + \
                           (n2 + R - 1) / R + (n3 + R - 1) / R; \
        if (groups <= 0) return; \
        const int grid = (groups + 7) / 8; \
        gemm_q4k_f32_q8_batched_kernel<TT, R><<<grid, kThreads, 0, stream>>>( \
            w0,y0,n0,w1,y1,n1,w2,y2,n2,w3,y3,n3,xq,xd,xsum,K); \
        break; }
    switch (T) {
        GB_CASE(1) GB_CASE(2) GB_CASE(3) GB_CASE(4)
        GB_CASE(5) GB_CASE(6) GB_CASE(7) GB_CASE(8)
    }
#undef GB_CASE
}

#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_reduce.cuh>

namespace {
// Stable descending sort of each contiguous tile keeps equal scores in token-ID order.
__global__ void rank_tiles(const float* x, int n, int k, RankedToken* tiles) {
    using Sort = cub::BlockRadixSort<float, 256, 4, int>;
    __shared__ typename Sort::TempStorage storage;
    float values[4];
    int ids[4];
    const int first = blockIdx.x * rank_tile + threadIdx.x * 4;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int i = first + j;
        ids[j] = i;
        float v = i < n ? x[blockIdx.y * n + i] : -INFINITY;
        values[j] = v == 0.f ? 0.f : v;
    }
    Sort(storage).SortDescendingBlockedToStriped(values, ids);
    if (threadIdx.x < k)
        tiles[(blockIdx.y * gridDim.x + blockIdx.x) * k + threadIdx.x] = {values[0], ids[0]};
}

struct BestRank {
    __device__ RankedToken operator()(RankedToken a, RankedToken b) const {
        return better_pair(a.value, a.id, b.value, b.id) ? a : b;
    }
};

// Each lane owns one sorted list. Only the winning list advances.
__global__ void merge_ranks(const RankedToken* lists, int count, int k, RankedToken* out) {
    using Reduce = cub::BlockReduce<RankedToken, 256>;
    __shared__ typename Reduce::TempStorage storage;
    __shared__ int winner;
    int lane = threadIdx.x, pos = 0;
    int base = (blockIdx.x * count + lane) * k;
    RankedToken head = lane < count ? lists[base] : RankedToken{-INFINITY, INT_MAX};
    for (int i = 0; i < k; ++i) {
        RankedToken best = Reduce(storage).Reduce(head, BestRank{});
        if (!lane) {
            out[blockIdx.x * k + i] = best;
            winner = best.id;
        }
        __syncthreads();
        if (head.id == winner && ++pos < k) head = lists[base + pos];
        __syncthreads();
    }
}
}

void rank_rows_launch(const float* x, int rows, int n, int k, RankedToken* tiles,
                      RankedToken* out, cudaStream_t stream) {
    int count = (n + rank_tile - 1) / rank_tile;
    rank_tiles<<<dim3(count, rows), 256, 0, stream>>>(x, n, k, tiles);
    merge_ranks<<<rows, 256, 0, stream>>>(tiles, count, k, out);
}
