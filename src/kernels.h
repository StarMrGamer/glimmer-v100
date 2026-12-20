#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

struct alignas(16) Q4KBlock {
    __half  d;
    __half  dmin;
    uint8_t scales[12];
    uint8_t qs[128];
};
static_assert(sizeof(Q4KBlock) == 144, "Q4_K block layout mismatch");

void q4k_repack_blocks(Q4KBlock* blocks, size_t count);

void gemv_q4k_f32_launch(const Q4KBlock* W, const float* x, float* y,
                         int N, int K, cudaStream_t stream);

// Quantize F32 x to per-32-block Q8_1 (int8 values + F32 block scale).
void quantize_q8_1_f32_launch(const float* x, int8_t* xq, float* xd, int K,
                              cudaStream_t stream);

// Q4_K x Q8_1 GEMV using DP4A; F32 output. xq has K int8 values, xd K/32 scales.
void gemv_q4k_f32_q8_launch(const Q4KBlock* W, const int8_t* xq, const float* xd,
                            float* y, int N, int K, cudaStream_t stream);

// Fused multi-matrix Q8 GEMV: up to 4 weight matrices sharing the same K and x.
void gemv_q4k_f32_q8_multi_launch(
    const Q4KBlock* w0, float* y0, int n0,
    const Q4KBlock* w1, float* y1, int n1,
    const Q4KBlock* w2, float* y2, int n2,
    const Q4KBlock* w3, float* y3, int n3,
    const int8_t* xq, const float* xd, int K, cudaStream_t stream);

// Fused per-head Q/K RMSNorm (grid = n_q_heads + n_kv_heads) and optional NORM RoPE.
void qk_norm_rope_f32_launch(float* q, float* k,
                             const float* q_gamma, const float* k_gamma,
                             const float* cos_tab, const float* sin_tab,
                             const int* pos, int n_q_heads, int n_kv_heads,
                             int head_dim, int rotary_dim, int do_rope,
                             float eps, cudaStream_t stream);

// RMSNorm + Q8_1 quantization of the normalized output.
void rmsnorm_f32_quant_launch(const float* x, const float* gamma, float* y,
                              int8_t* xq, float* xd, int hidden, float eps,
                              cudaStream_t stream);

// out = a + b; y = RMSNorm(out)*gamma; and quantize y to Q8_1.
void add_rmsnorm_f32_quant_launch(const float* a, const float* b,
                                  const float* gamma, float* out, float* y,
                                  int8_t* xq, float* xd, int hidden, float eps,
                                  cudaStream_t stream);

// out = attn * sigmoid(gate); quantize out to Q8_1.
void sigmoid_mul_quant_f32_launch(const float* attn, const float* gate, float* out,
                                  int8_t* xq, float* xd, int n, cudaStream_t stream);

// out = silu(gate) * up; quantize out to Q8_1.
void swiglu_quant_f32_launch(const float* gate, const float* up, float* out,
                             int8_t* xq, float* xd, int n, cudaStream_t stream);

void embed_q4k_f32_launch(const Q4KBlock* W, const int* token, int K, float* y,
                          cudaStream_t stream);

void rmsnorm_f32_launch(const float* x, const float* gamma, float* y,
                        int rows, int hidden, float eps, cudaStream_t stream);

void rmsnorm_head_f32_launch(float* x, const float* gamma,
                             int n_heads, int head_dim, float eps,
                             cudaStream_t stream);

void add_f32_launch(const float* a, const float* b, float* out, int n,
                    cudaStream_t stream);

void rope_f32_launch(float* x, const float* cos_tab, const float* sin_tab,
                     int tokens, int n_heads, int head_dim, int rotary_dim,
                     const int* pos0, cudaStream_t stream);

void kv_append_f16_launch(const float* k, const float* v,
                          __half* k_cache, __half* v_cache,
                          const int* pos, int ring, int n_kv_heads,
                          int head_dim, int cap, cudaStream_t stream);

void attn_decode_f16_launch(const float* q,
                            const __half* k_cache, const __half* v_cache,
                            float* out, const int* pos,
                            int n_q_heads, int n_kv_heads, int head_dim,
                            int cap, int ring, float scale,
                            cudaStream_t stream);

void sigmoid_mul_launch(const float* attn, const float* gate, float* out,
                        int n, cudaStream_t stream);

void swiglu_f32_launch(const float* gate, const float* up, float* out, int n,
                       cudaStream_t stream);

// In-place: x = softcap * tanh(x * scale / softcap) when softcap > 0,
// otherwise x = x * scale.
void finalize_logits_launch(float* logits, int n, float scale, float softcap,
                            cudaStream_t stream);
