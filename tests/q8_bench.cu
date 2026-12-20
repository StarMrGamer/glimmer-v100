#include "../src/kernels.h"
#include <cstdio>
#include <vector>
#include <cuda_runtime.h>

int main() {
    const int N = 32768, K = 8192, NB = K / 256;
    const size_t nblocks = (size_t)N * NB;
    std::vector<Q4KBlock> hw(nblocks);
    Q4KBlock b{};
    b.d = __float2half(0.01f); b.dmin = __float2half(0.005f);
    for (int i = 0; i < 12; ++i) b.scales[i] = uint8_t(20 + i * 3);
    for (int i = 0; i < 128; ++i) b.qs[i] = uint8_t((i * 37 + 11) & 255);
    for (size_t i = 0; i < nblocks; ++i) hw[i] = b;
    q4k_repack_blocks(hw.data(), hw.size());
    std::vector<float> hx(K);
    for (int i = 0; i < K; ++i) hx[i] = 0.01f * float((i % 17) - 8);
    Q4KBlock* dw; float *dx, *dy, *xd; int8_t* xq;
    cudaMalloc(&dw, nblocks * sizeof(Q4KBlock));
    cudaMalloc(&dx, K * 4); cudaMalloc(&dy, N * 4); cudaMalloc(&xd, (K / 32) * 4); cudaMalloc(&xq, K);
    cudaMemcpy(dw, hw.data(), nblocks * sizeof(Q4KBlock), cudaMemcpyHostToDevice);
    cudaMemcpy(dx, hx.data(), K * 4, cudaMemcpyHostToDevice);
    quantize_q8_1_f32_launch(dx, xq, xd, K, 0);
    cudaDeviceSynchronize();
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    const int iters = 2000;
    for (int i = 0; i < 20; ++i) gemv_q4k_f32_q8_launch(dw, xq, xd, dy, N, K, 0);
    cudaDeviceSynchronize();
    cudaEventRecord(e0);
    for (int i = 0; i < iters; ++i) gemv_q4k_f32_q8_launch(dw, xq, xd, dy, N, K, 0);
    cudaEventRecord(e1); cudaEventSynchronize(e1);
    float ms; cudaEventElapsedTime(&ms, e0, e1);
    double bytes = (double)nblocks * sizeof(Q4KBlock);
    printf("q8 dp4a gemv: %.3f ms/call  %.1f GB/s\n", ms / iters, bytes * iters / (ms * 1e-3) / 1e9);
    return 0;
}
