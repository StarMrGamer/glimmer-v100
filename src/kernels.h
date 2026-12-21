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

void gemm_q4k_f32_q8_tr_launch(
        const Q4KBlock* w0, float* y0, int n0,
        const Q4KBlock* w1, float* y1, int n1,
        const Q4KBlock* w2, float* y2, int n2,
        const Q4KBlock* w3, float* y3, int n3,
        const int8_t* xq, const float* xd, int T, int K, cudaStream_t stream);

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

// In-place Q4_K repack on device (same transformation as host q4k_repack_blocks).
void q4k_repack_device_launch(Q4KBlock* blocks, size_t count, cudaStream_t stream);

// First-token embedding path: given dequantized embedding row x, compute
// RMSNorm(x, no gamma) -> resid, then RMSNorm(resid)*gamma -> y, quantized Q8_1.
void embed_norm_prenorm_quant_launch(const float* x, const float* gamma,
                                     float* resid, float* y,
                                     int8_t* xq, float* xd, int hidden, float eps,
                                     cudaStream_t stream);

// Fused post-norm + residual add + next RMSNorm + Q8_1 quantize:
//   tmp = RMSNorm(b) * post_gamma   (eps=post_eps, typically 1e-8)
//   out = a + tmp
//   y   = RMSNorm(out) * gamma      (eps=eps)
//   quantize y -> xq/xd
void postnorm_add_rmsnorm_quant_launch(const float* a, const float* b,
                                       const float* post_gamma, const float* gamma,
                                       float* out, float* y, int8_t* xq, float* xd,
                                       int hidden, float post_eps, float eps,
                                       cudaStream_t stream);

// GPU-side argmax: out_id = argmax(x), out_val = x[out_id].
void argmax_f32_launch(const float* x, int n, int* out_id, float* out_val,
                       float* scratch, int scratch_blocks, cudaStream_t stream);

// GPU-side top-k selection for small k (<= 256): writes k ids/vals sorted descending.
void topk_f32_launch(const float* x, int n, int k, int* out_ids, float* out_vals,
                     cudaStream_t stream);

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

// INT8 KV cache: layout [head][cap][head_dim] int8 + scales [head][cap] float.
void kv_append_i8_launch(const float* k, const float* v,
                         int8_t* k_cache, int8_t* v_cache,
                         float* k_scale, float* v_scale,
                         const int* pos, int ring, int n_kv_heads,
                         int head_dim, int cap, cudaStream_t stream);

void attn_decode_i8_launch(const float* q,
                           const int8_t* k_cache, const int8_t* v_cache,
                           const float* k_scale, const float* v_scale,
                           float* out, const int* pos,
                           int n_q_heads, int n_kv_heads, int head_dim,
                           int cap, int ring, int window, float scale,
                           cudaStream_t stream);

// Fused decode KV path: per-KV-head RMSNorm(k)*k_gamma + optional RoPE, then
// INT8 quantize K and V and append to KV cache. One warp per KV head.
void kv_norm_rope_append_i8_launch(const float* k, const float* v,
                                   const float* k_gamma,
                                   const float* cos_tab, const float* sin_tab,
                                   const int* pos, int do_rope, int rotary_dim,
                                   int ring, int n_kv_heads, int head_dim,
                                   int cap, float eps,
                                   int8_t* k_cache, int8_t* v_cache,
                                   float* k_scale, float* v_scale,
                                   cudaStream_t stream);

// Fused decode attention: Q RMSNorm+RoPE inline, INT8 KV split-K attention,
// gate = attn * sigmoid(gate), and Q8_1 quantization of the gated output.
void attn_decode_gated_i8_launch(const float* q, const float* gate,
                                 const float* q_gamma,
                                 const float* cos_tab, const float* sin_tab,
                                 const int8_t* k_cache, const int8_t* v_cache,
                                 const float* k_scale, const float* v_scale,
                                 int8_t* xq, float* xd, const int* pos,
                                 int do_rope, int rotary_dim,
                                 int n_q_heads, int n_kv_heads, int head_dim,
                                 int cap, int ring, int window, float scale,
                                 float eps, cudaStream_t stream);

void sigmoid_mul_launch(const float* attn, const float* gate, float* out,
                        int n, cudaStream_t stream);

void swiglu_f32_launch(const float* gate, const float* up, float* out, int n,
                       cudaStream_t stream);

// In-place: x = softcap * tanh(x * scale / softcap) when softcap > 0,
// otherwise x = x * scale.
void finalize_logits_launch(float* logits, int n, float scale, float softcap,
                            cudaStream_t stream);

// Fused finalize_logits + GPU argmax for one row of logits. Finalizes logits
// in place and writes argmax id/value with the same tie-breaking as
// argmax_f32_launch (highest value, lowest id on ties).
void finalize_logits_argmax_launch(float* logits, int n, float scale,
                                   float softcap, int* out_id, float* out_val,
                                   float* scratch, int scratch_blocks,
                                   cudaStream_t stream);

// -----------------------------------------------------------------------------
// Batched prefill kernels (T tokens at once).
// -----------------------------------------------------------------------------

// Dequantize T embedding rows (device int tokens[T]) into F32 y[T][K].
void embed_q4k_rows_launch(const Q4KBlock* W, const int* tokens, int T, int K,
                           float* y, cudaStream_t stream);

// RMSNorm rows F32 -> F32 (rows x hidden, gamma may be null).
void rmsnorm_f32_to_f16_rows_launch(const float* x, const float* gamma,
                                    __half* y, int rows, int hidden, float eps,
                                    cudaStream_t stream);

// Fused postnorm + add + next norm, outputting F32 residual and F16 activation.
void postnorm_add_rmsnorm_to_f16_rows_launch(
    const float* a, const float* b, const float* post_gamma, const float* gamma,
    float* out, __half* y_h, int rows, int hidden, float post_eps, float eps,
    cudaStream_t stream);

// Q4_K x F16 activation WMMA GEMM for up to 4 matrices sharing input x[T][K].
// Outputs Y_i[T][N_i] (token-major F32). T <= 64. N_i must be multiple of 32.
void gemm_q4k_f32_half_wmma_launch(
    const Q4KBlock* w0, float* y0, int n0,
    const Q4KBlock* w1, float* y1, int n1,
    const Q4KBlock* w2, float* y2, int n2,
    const Q4KBlock* w3, float* y3, int n3,
    const __half* x, int T, int K, cudaStream_t stream);

// F16 activations per token (flattened) for elementwise gated ops.
void sigmoid_mul_f32_to_f16_launch(const float* attn, const float* gate,
                                   __half* out, int n, cudaStream_t stream);
void swiglu_f32_to_f16_launch(const float* gate, const float* up,
                              __half* out, int n, cudaStream_t stream);

// Per-row QK RMSNorm + optional RoPE; q[T][NQ*D], k[T][NKV*D], positions pos0+t.
void qk_norm_rope_rows_f32_launch(float* q, float* k,
                                  const float* q_gamma, const float* k_gamma,
                                  const float* cos_tab, const float* sin_tab,
                                  int pos0, int T, int n_q_heads, int n_kv_heads,
                                  int head_dim, int rotary_dim, int do_rope,
                                  float eps, cudaStream_t stream);

// Batched INT8 KV append: k/v [T][NKV*D], positions pos0+t.
void kv_append_i8_rows_launch(const float* k, const float* v,
                              int8_t* k_cache, int8_t* v_cache,
                              float* k_scale, float* v_scale,
                              int pos0, int T, int ring, int n_kv_heads,
                              int head_dim, int cap, cudaStream_t stream);

// Causal GQA prefill attention for T query tokens (positions pos0..pos0+T-1).
void attn_prefill_i8_launch(const float* q,
                            const int8_t* k_cache, const int8_t* v_cache,
                            const float* k_scale, const float* v_scale,
                            float* out, int pos0, int T,
                            int n_q_heads, int n_kv_heads, int head_dim,
                            int cap, int ring, int window, float scale,
                            cudaStream_t stream);

// Split-K prefill attention for small-T speculative verification: one CTA per
// (token, query head), 8 warps split the key range (grid = T * n_q_heads).
void attn_prefill_i8_split_launch(const float* q,
                                  const int8_t* k_cache, const int8_t* v_cache,
                                  const float* k_scale, const float* v_scale,
                                  float* out, int pos0, int T,
                                  int n_q_heads, int n_kv_heads, int head_dim,
                                  int cap, int ring, int window, float scale,
                                  cudaStream_t stream);

// Quantize one F16 row (K values) into Q8_1.
void quantize_q8_1_f16_row_launch(const __half* x, int8_t* xq, float* xd,
                                  int K, cudaStream_t stream);

// Argmax per row of a [rows][n] F32 matrix (one CTA per row).
void argmax_rows_f32_launch(const float* x, int rows, int n, int* out_ids,
                            float* out_vals, cudaStream_t stream);

// Quantize [rows][K] F16 activations into per-row Q8_1 (T*nb blocks).
// xsum optionally receives per-8-value integer sums [rows][K/8] (may be null).
void quantize_q8_1_f16_rows_launch(const __half* x, int8_t* xq, float* xd,
                                   int* xsum, int rows, int K, cudaStream_t stream);

// Batched Q4_K x Q8_1 multi-matrix GEMV for small T (2..8): reads each weight
// block once and accumulates T token outputs.
void gemm_q4k_f32_q8_batched_launch(
    const Q4KBlock* w0, float* y0, int n0,
    const Q4KBlock* w1, float* y1, int n1,
    const Q4KBlock* w2, float* y2, int n2,
    const Q4KBlock* w3, float* y3, int n3,
    const int8_t* xq, const float* xd, const int* xsum, int T, int K,
    cudaStream_t stream);

// -----------------------------------------------------------------------------
// Continuous-batching / per-slot KV decode kernels (T tokens from independent
// sequences, each with its own position and KV slot).
// -----------------------------------------------------------------------------

// Per-row QK RMSNorm + optional RoPE with per-token device positions d_pos[T].
void qk_norm_rope_rows_pos_f32_launch(float* q, float* k,
                                      const float* q_gamma, const float* k_gamma,
                                      const float* cos_tab, const float* sin_tab,
                                      const int* d_pos, int T,
                                      int n_q_heads, int n_kv_heads,
                                      int head_dim, int rotary_dim, int do_rope,
                                      float eps, cudaStream_t stream);

// Batched INT8 KV append into per-token KV slots. k_cache/v_cache/k_scale/
// v_scale point to slot-0 cache for this layer; slot s lives at byte offset
// s * slot_stride. Positions are d_pos[T], slot ids are d_slots[T].
void kv_append_i8_rows_slot_launch(const float* k, const float* v,
                                   int8_t* k_cache, int8_t* v_cache,
                                   float* k_scale, float* v_scale,
                                   const int* d_pos, const int* d_slots,
                                   int T, int ring, int n_kv_heads,
                                   int head_dim, int cap, int64_t slot_stride,
                                   cudaStream_t stream);

// Batched decode gated attention for T independent sequences: q must already be
// QK-normed/RoPE'd (via qk_norm_rope_rows_pos_f32_launch). Computes per-token
// decode attention from its own KV slot at its own position, applies sigmoid
// gating, and writes F16 output [T][n_q_heads*head_dim] for the batched GEMM.
void attn_decode_batch_gated_i8_launch(
    const float* q, const float* gate,
    const int8_t* k_cache, const int8_t* v_cache,
    const float* k_scale, const float* v_scale,
    __half* out, const int* d_pos, const int* d_slots, int T,
    int n_q_heads, int n_kv_heads, int head_dim, int cap, int ring,
    int window, float scale, int64_t slot_stride, cudaStream_t stream);

struct RankedToken { float value; int id; };
constexpr int rank_tile = 1024;
void rank_rows_launch(const float* x, int rows, int n, int k, RankedToken* tiles,
                      RankedToken* out, cudaStream_t stream);
