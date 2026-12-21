# glimmer-v100

Bare-metal C++17 + CUDA inference engine for **Muse-Glimmer-1.5-30B-INT4-Q4_K** on an **NVIDIA Tesla V100 16GB (Volta, SM 7.0)**.

No Python at runtime. One binary loads the GGUF, keeps the whole text model in VRAM, serves an OpenAI-compatible HTTP API on `:8080`, and is built natively for `sm_70` with CUDA 12.9.1 (no volta-forever / sm_75 translation layer).

> Model weights are **not** included in this repo. Download them from
> [`meta-models/Muse-Glimmer-1.5-30B-GGUF`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF)
> (`Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`, 15,686,273,440 bytes, Apache-2.0).

## Status

Working on a real Tesla V100-SXM2-16GB at stock clocks (877.5 MHz HBM2, 1290 MHz SM, 300 W):

- GGUF v3 loader with exact VRAM accounting; multithreaded in-place Q4_K repack + GPU-side repack and pinned-memory async H2D upload (warm-cache start ~5 s)
- Q4_K weights × Q8_1 activations GEMV using DP4A, FP32 accumulation; fused multi-matrix GEMV for QKV+gate and FFN gate+up
- Batched WMMA (`16×16×16` FP16→FP32) Q4_K prefill GEMM, 64-token tiles
- **INT8 KV cache** with per-head-per-token F32 scales (`[head][cap][D]`), hybrid SWA/global attention, default `--ctx 16384`
- Fused decode attention: Q RMSNorm + NORM RoPE + split-K online-softmax attention + sigmoid gate + Q8 quantization in one kernel; fused KV norm+RoPE+INT8 append
- Fused post-norm + residual add + pre-norm + Q8 quantization; fast register-resident norm kernels
- **GPU-side greedy/top-k sampling**; greedy argmax is fused with logit finalization inside the captured CUDA graph, so a greedy decode step is one graph launch + a 4-byte D2H copy
- **Prefix KV caching** across requests/multi-turn chat; true token-by-token SSE streaming for completions and chat (reasoning_content/content deltas)
- **Prompt-lookup / n-gram speculative decoding** (zero extra VRAM, greedy; default lookahead 4, `--spec-min-ngram 5`)
- **Continuous batching / concurrent requests** (`--max-seqs`, default 2): per-slot KV caches and per-slot CUDA graphs, threaded HTTP/SSE workers, batched decode over active slots
- GPT-2 byte-level BPE tokenizer with `inkling2` / GPT-4o pre-tokenization and special-token parsing
- OpenAI-compatible endpoints: `/health`, `/v1/models`, `/v1/completions`, `/v1/chat/completions` (streaming + non-streaming)
- Greedy / temperature / top-k / top-p / seed / stop sampling

## Hardware / toolchain

- Tesla V100-SXM2-16GB, 80 SMs, driver `580.178.04`
- CUDA 12.9.1 (`nvidia/cuda:12.9.1-devel-ubuntu24.04`), target `compute_70/sm_70`
- Host has no CUDA toolkit; the Makefile builds inside Docker with static cudart

> Important: run the V100 at **stock HBM clock (877.5 MHz)**. Forcing 1107 MHz via an HBM overclock on this card produced intermittent silent bit flips in GPU reads (deterministic parity only after restoring stock clocks). SM boost/PL (e.g. 300 W) can be tuned independently.

## Build

```bash
make
```

This runs `nvcc` inside `nvidia/cuda:12.9.1-devel-ubuntu24.04` and produces `build/engine`.

## Run

```bash
MODEL=/data/glimmer/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
# ensure the NVIDIA driver library is visible if not in ldconfig:
export LD_LIBRARY_PATH=/path/to/driver/lib:$LD_LIBRARY_PATH
./build/engine --model "$MODEL" --ctx 16384 --serve --port 8080
```

Server options:

- `--max-seqs N` (default 2): concurrent sequence slots. At `--ctx 16384`, 2 slots fit in 16 GB; use e.g. `--ctx 8192 --max-seqs 4` for 4 slots. Per-slot context is auto-reduced if needed, with a printed VRAM/KV plan.
- `--slot-ctx N`: explicit per-slot context cap.
- `--spec N` / `--spec-min-ngram N`: prompt-lookup speculative decoding (greedy); defaults `4` / `5`. Use `--spec 0` to disable.
- `--prefill-chunk N` (default 64).
- `--kernel-bench`: print per-kernel timings without serving.

### HTTP API

```bash
curl http://127.0.0.1:8080/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"muse-glimmer-1.5-30b","prompt":"The capital of France is","max_tokens":8,"temperature":0}'
```

Chat:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"muse-glimmer-1.5-30b","messages":[{"role":"user","content":"What is the capital of France? Answer in one short sentence."}],"max_tokens":120,"temperature":0,"reasoning_effort":"low"}'
```

`reasoning_effort` accepts `low` (8), `medium` (32), `high` (256), `xhigh` (512, default). Set `"stream":true` for SSE; chat streams `reasoning_content` / `content` deltas.

### CLI

```bash
# token-ID runner, greedy, dump first-token logits
./build/engine --model "$MODEL" --ctx 4096 \
  --prompt-ids-file parity/prompt.ids --max-tokens 8 --dump-logits parity/ours_logits.f32

# raw-text prompt
./build/engine --model "$MODEL" --ctx 4096 --prompt "The capital of France is" --max-tokens 16

# tokenizer check, no GPU weights loaded
./build/engine --model "$MODEL" --tokenize-only --prompt "Hello, world!"
```

## Memory (measured on this V100)

```text
CUDA-visible total:             15,872 MiB
weights arena (text model):     14,947.1 MiB
single-slot ctx=16384 INT8 KV:     187.7 MiB
2-slot  ctx=16384 INT8 KV:         375.4 MiB  (free VRAM after ready: ~188 MiB)
4-slot  ctx=8192  INT8 KV:         536.2 MiB  (free VRAM after ready: ~22 MiB)
```

The 15.7 GB GGUF is a ~27.85B text model (vision encoder is not loaded). Per generated token the engine streams ~14.9 GB of Q4_K weights plus the lm_head; at ~900 GB/s HBM2 peak the single-stream roofline is ~60 tok/s.

## Performance

Measured on this V100-SXM2-16GB at stock HBM 877.5 MHz, SM 1290 MHz, 300 W power limit, CUDA 12.9.1 `sm_70`, warm page cache. `llama.cpp` measured on the same GPU/clock with `llama-bench -p 64 -n 128 -r 3 -ngl 99 -fa on` (CUDA 12.9 build):

| Test | This engine | llama.cpp |
|---|---:|---:|
| Prefill prompt (~64–78 tokens) | **~300–326 tok/s** | 174.6 tok/s (`pp64`) |
| Single-request decode | **~44–45 tok/s** | 43.3 tok/s (`tg128`) |
| 2 concurrent requests (aggregate, `--ctx 16384 --max-seqs 2`) | **~61–69 tok/s** | — |
| 4 concurrent requests (aggregate, `--ctx 8192 --max-seqs 4`) | **~76 tok/s** | — |
| Model ready (warm cache, upload 4.2 s) | **~5.0–5.7 s** | — |

Kernel-level timings at real model shapes (`--kernel-bench`, per token/layer unless noted):

```text
gemv QKV+gate               49.99 us   ~652 GB/s
kv_norm_rope_append          4.16 us
attn_decode_gated p5         6.81 us
gemv Wo                     24.30 us   ~631 GB/s
postnorm attn                7.41 us
gemv FFN gate+up           202.16 us   ~740 GB/s
swiglu_quant                 3.91 us
gemv down                  102.99 us   ~726 GB/s
postnorm ffn                 7.44 us
gemv output (lm_head)      882.59 us   ~857 GB/s (≈95% of ~900 GB/s HBM2 peak)
attn_decode_gated p2047     54.41 us
```

Roofline notes: `lm_head` is already bandwidth-saturated; `wo`/`wfd`/QKV are limited by small-grid tail effects. Tested alternatives (split-K inside block, persistent grids, packed-header loads, row-reuse unrolling, xsum precompute) were all slower and are not kept. For batched decode, `gemm_q4k_f32_q8_tr_kernel` reuses each weight block across T tokens; T=2 GEMV costs ~1.2–1.36× a single token rather than 2×, giving the concurrent speedup.

## Correctness

Greedy 8-token continuation matches `llama.cpp` exactly on the same V100 (CUDA 12.9 build, FP16 KV, FlashAttention on):

```text
prompt tokens: 200000 954 7963 323 11698 373
ours:          13796 26 589 7963 323 11698 373 13796
llama.cpp:     13796 26 589 7963 323 11698 373 13796
text:          " Paris. The capital of France is Paris"
```

- Repeated identical runs produce **bit-identical logits** (same MD5) on the stock-clock V100.
- First-token logits vs `llama.cpp`: cosine 0.999951 with INT8 KV (0.9999656 with FP16 KV), top-1/top-5 match, mean KL 3.8e-4.
- WMMA prefill (T=16) vs sequential DP4A reference: greedy token match, cosine 0.99978, deterministic.
- Concurrent multi-slot generation outputs match the same prompt run solo (greedy).
- Speculative (`--spec-min-ngram 2`, which forces n-gram lookups) matches `--spec 0` token-for-token on tested prompts.

## Known limitations

- Single sequence / continuous batching shares one GPU stream; slots are capped at `kMaxVerify = 8` concurrent sequences.
- Multi-slot mode uses standard batched decode sampling (speculative decoding and per-request fused decode graphs stay in the single-slot path; T=1 active slot in multi-slot mode uses a per-slot fused CUDA graph).
- Prefix KV cache is per slot, not shared across slots.
- No tool calling, image, or video input support.
- Tokenizer Unicode letter/number classes use glibc `C.UTF-8`; ASCII and tested multilingual prompts match `llama.cpp`, but rare Unicode categories may differ.

## Repo layout

```text
Makefile
src/main.cpp          GGUF loader, runner, CUDA graphs, HTTP server, scheduler, sampling
src/kernels.cu/.h     CUDA kernels and launch wrappers
src/tokenizer.h/.cpp  byte-level BPE tokenizer + GPT-4o pre-tokenizer + chat prompt builder
src/json.h            minimal JSON parser/escaping
tests/llama_probe.cpp  llama.cpp tokenization/logit reference dumper
tests/q8_bench.cu     Q4_K x Q8_1 GEMV benchmark
tests/shape_bench.cu  per-matrix-shape GEMV benchmark
```

## Multi-slot sampling and prompt lookup

Use `--slot-spec --spec 4 --spec-min-ngram 5` with the multi-slot server to
enable adaptive prompt lookup when a single sequence is decoding and no
prefill chunk ran that turn. Omit `--slot-spec` to disable it. Single-slot
mode keeps the existing greedy lookup implementation. The multi-slot path
matches token suffixes on the CPU, verifies proposals on the GPU and only
consumes random draws up to the first mismatch. It backs off for eight
steps after a full rejection. Verification uses batched kernels, so rounding
may change output close to decision boundaries. Greedy and sampled top-k
(1–256) are supported. Larger or unbounded sampling uses the regular path.

For this vocabulary the GPU ranks 1024-token tiles in parallel, then merges
their candidates. A mixed decode batch shares a single result transfer
when all sampled rows use supported top-k. Sampling from those candidates
keeps the existing CPU top-p and seeded RNG. Greedy batches use row argmax.

Run `python3 tests/compare_sampling.py LABEL` against a local idle server
to save test responses in the working directory. Compare files across
builds with different labels. For the standalone GPU check, compile
`tests/rank_test.cu` with `build/kernels.o` and the same sm_70 nvcc flags.

### Multi-slot scheduling

Pending requests stay in arrival order. The scheduler selects the idle slot
with the longest reusable token prefix, breaking ties by least recent use.
It prefers a free empty cache when a partial match would discard more
tokens than it reuses. Once the local ring has wrapped, only a match
covering the full cached sequence is reused. Active prefills alternate
one chunk at a time to let short prompts progress during long requests.

Run `python3 tests/cachebench.py LABEL` from a scratch directory against
the local idle server to time alternating chat prefixes and a short prompt
arriving during a long prefill. Each request generates one token.
