#include "../src/kernels.h"
#include <cstdio>
#include <vector>
#include <cuda_runtime.h>

template <int WARPS>
__global__ void __launch_bounds__(32 * WARPS)
k_q8(const Q4KBlock* __restrict__ W, const int8_t* __restrict__ xq,
     const float* __restrict__ xd, float* __restrict__ y, int N, int K) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * WARPS + (threadIdx.x >> 5);
    if (row >= N) return;
    const int nb = K >> 8;
    const Q4KBlock* wrow = W + (size_t)row * nb;
    const int s = lane >> 2;
    const int sc_byte = (12 * s) >> 3;
    const int sc_shift = (12 * s) & 7;
    const int koff = lane * 8;
    float acc = 0.f;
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
        int dot = __dp4a((int)qa, (int)xw.x, 0);
        dot = __dp4a((int)qb, (int)xw.y, dot);
        int sx = __dp4a((int)xw.x, 0x01010101, 0);
        sx = __dp4a((int)xw.y, 0x01010101, sx);
        const uint32_t dd = __ldg(reinterpret_cast<const uint32_t*>(b));
        const float d = __half2float(__ushort_as_half((unsigned short)(dd & 0xFFFFu)));
        const float dmin = __half2float(__ushort_as_half((unsigned short)(dd >> 16)));
        const uint8_t* sp = b->scales + sc_byte;
        const uint32_t raw = (uint32_t)sp[0] | ((uint32_t)sp[1] << 8);
        const uint32_t sm = raw >> sc_shift;
        const float s0 = d * (float)(int)(sm & 63u);
        const float b0 = dmin * (float)(int)((sm >> 6) & 63u);
        acc = fmaf((float)dot * dx, s0, acc);
        acc = fmaf(-(float)sx * dx, b0, acc);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    if (lane == 0) y[row] = acc;
}

int main() {
    struct Shape { int N, K; const char* name; };
    Shape shapes[] = {
        {4096, 6656, "Q/Gate 4096x6656"},
        {256, 6656, "K/V 256x6656"},
        {6656, 4096, "Wo 6656x4096"},
        {19968, 6656, "FFN gate/up 19968x6656"},
        {6656, 19968, "FFN down 6656x19968"},
    };
    for (auto sh : shapes) {
        int N = sh.N, K = sh.K, nb = K / 256;
        size_t nblocks = (size_t)N * nb;
        std::vector<Q4KBlock> hw(nblocks);
        Q4KBlock b{};
        b.d = __float2half(0.01f); b.dmin = __float2half(0.005f);
        for (int i = 0; i < 12; ++i) b.scales[i] = uint8_t(20 + i * 3);
        for (int i = 0; i < 128; ++i) b.qs[i] = uint8_t((i * 37 + 11) & 255);
        for (size_t i = 0; i < nblocks; ++i) hw[i] = b;
        q4k_repack_blocks(hw.data(), hw.size());
        std::vector<float> hx(K, 0.01f);
        Q4KBlock* dw; float *dx, *dy, *xd; int8_t* xq;
        cudaMalloc(&dw, nblocks * sizeof(Q4KBlock));
        cudaMalloc(&dx, K * 4); cudaMalloc(&dy, N * 4); cudaMalloc(&xd, (K / 32) * 4); cudaMalloc(&xq, K);
        cudaMemcpy(dw, hw.data(), nblocks * sizeof(Q4KBlock), cudaMemcpyHostToDevice);
        cudaMemcpy(dx, hx.data(), K * 4, cudaMemcpyHostToDevice);
        quantize_q8_1_f32_launch(dx, xq, xd, K, 0);
        cudaDeviceSynchronize();
        cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
        auto run = [&](int warps) {
            const int iters = 400;
            for (int i = 0; i < 20; ++i) {
                if (warps == 8) k_q8<8><<<(N + 7) / 8, 256>>>(dw, xq, xd, dy, N, K);
                else k_q8<4><<<(N + 3) / 4, 128>>>(dw, xq, xd, dy, N, K);
            }
            cudaDeviceSynchronize();
            cudaEventRecord(e0);
            for (int i = 0; i < iters; ++i) {
                if (warps == 8) k_q8<8><<<(N + 7) / 8, 256>>>(dw, xq, xd, dy, N, K);
                else k_q8<4><<<(N + 3) / 4, 128>>>(dw, xq, xd, dy, N, K);
            }
            cudaEventRecord(e1); cudaEventSynchronize(e1);
            float ms; cudaEventElapsedTime(&ms, e0, e1);
            double us = ms * 1000.0 / iters;
            double gbs = (double)nblocks * 144.0 / (us * 1e-6) / 1e9;
            printf("%-26s w%d: %7.2f us  %6.1f GB/s\n", sh.name, warps, us, gbs);
        };
        run(8); run(4);
        cudaFree(dw); cudaFree(dx); cudaFree(dy); cudaFree(xd); cudaFree(xq);
        cudaEventDestroy(e0); cudaEventDestroy(e1);
    }
    return 0;
}
