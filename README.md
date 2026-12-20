# glimmer-v100

Bare-metal C++17 + CUDA inference engine for **Muse-Glimmer-1.5-30B-INT4-Q4_K** on an **NVIDIA Tesla V100 16GB (Volta, SM 7.0)**.

No Python at runtime. One binary loads the GGUF, keeps the whole text model in VRAM, serves an OpenAI-compatible HTTP API on `:8080`, and uses CUDA 13 (`sm_75`) through [volta-forever](https://github.com/nbald/volta-forever).

> Model weights are **not** included in this repo. Download them from
> [`meta-models/Muse-Glimmer-1.5-30B-GGUF`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF)
> (`Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`, 15,686,273,440 bytes, Apache-2.0).

## Status

Working on a real Tesla V100-SXM2-16GB:

- GGUF v3 loader with exact VRAM accounting
- In-place Q4_K block repack (same 144 bytes / 256 weights = 4.5 bpw, zero extra VRAM)
- Q4_K weights × Q8_1 activations GEMV using DP4A, FP32 accumulation
- Fused multi-matrix GEMV for QKV+attention-gate and FFN gate+up
- Fused per-head Q/K RMSNorm + NORM (interleaved-pair) RoPE
- Fused RMSNorm + Q8_1 quantize, residual-add + RMSNorm + quantize, gated activations + quantize
- Split-K online-softmax decode attention with GQA (32 Q / 2 KV heads, head_dim 128)
- Hybrid attention: 39 local SWA layers (window 2048) + 13 global layers, FP16 KV cache
- One CUDA graph captured per token forward pass
- GPT-2 byte-level BPE tokenizer with `inkling2` / GPT-4o pre-tokenization and special-token parsing
- Muse Glimmer chat template (default system prompt, current date, reasoning-strength levels, recipient turns)
- OpenAI-compatible endpoints: `/health`, `/v1/models`, `/v1/completions`, `/v1/chat/completions` (streaming + non-streaming)
- Greedy / temperature / top-k / top-p / seed / stop sampling

## Hardware / toolchain

Tested with:

- Tesla V100-SXM2-16GB, 80 SMs, driver `580.178.04`
- CUDA 13.0.2 (`nvidia/cuda:13.0.2-devel-ubuntu24.04`), target `compute_75/sm_75`
- volta-forever 0.1.7 (`vf` launcher)
- Host has no CUDA toolkit; the Makefile builds inside Docker with `-cudart=static`

`volta-forever` is required because CUDA 13 cannot compile for `sm_70`; it translates the `sm_75` cubins to Volta at module load. The engine avoids Turing-only features and treats the device as Volta regardless of the reported `7.5` capability.

## Build

```bash
make
```

This runs `nvcc` inside `nvidia/cuda:13.0.2-devel-ubuntu24.04` and produces `build/engine`.

## Run

Download the GGUF, then:

```bash
MODEL=/path/to/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
CUDA_MODULE_LOADING=LAZY ./vf ./build/engine --model "$MODEL" --ctx 4096 --serve --port 8080
```

(`vf` is the volta-forever launcher; using `eval "$(vf env)"` or running through the `vf` wrapper both work.)

### HTTP API

```bash
curl http://127.0.0.1:8080/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"muse-glimmer-1.5-30b","prompt":"The capital of France is","max_tokens":8,"temperature":0}'
```

```json
{"choices":[{"text":" Paris. The capital of France is Paris", ...}]}
```

Chat:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"muse-glimmer-1.5-30b","messages":[{"role":"user","content":"What is the capital of France? Answer in one short sentence."}],"max_tokens":120,"temperature":0,"reasoning_effort":"low"}'
```

Chat `reasoning_effort` accepts `low` (8), `medium` (32), `high` (256), `xhigh` (512, default). Reasoning turns (`to=self`) are returned as `reasoning_content`; the final turn (`to=user`) is returned as `content`.

### CLI

```bash
# token-ID runner, greedy, dump first-token logits
CUDA_MODULE_LOADING=LAZY ./vf ./build/engine --model "$MODEL" --ctx 4096 \
  --prompt-ids-file parity/prompt.ids --max-tokens 8 --dump-logits parity/ours_logits.f32

# raw-text prompt
CUDA_MODULE_LOADING=LAZY ./vf ./build/engine --model "$MODEL" --ctx 4096 \
  --prompt "The capital of France is" --max-tokens 16

# tokenizer check, no GPU weights loaded
./vf ./build/engine --model "$MODEL" --tokenize-only --prompt "Hello, world! 1234567890"
```

## Memory (measured on this V100)

```text
CUDA-visible total:       15,872 MiB
free after context:       15,564 MiB
weights arena:            14,947.1 MiB   (text model, all Q4_K + F32 norms)
KV cache at ctx=4096:        130.0 MiB   (39 local layers x 2048 + 13 global x 4096, FP16)
free after model ready:      476.0 MiB   (includes CUDA graph and workspace)
```

The 15.7 GB GGUF is actually a ~27.85B text model (29.6B including the vision encoder, which is not loaded). A nominal 30.0B Q4_K model at 4.5 bpw does **not** fit in 16 GB.

## Performance

Greedy decode on a live server, prompt `"The history of Rome is"`, `--ctx 4096`, V100 at 300 W power limit and 1365 MHz SM clock:

| Test | This engine | llama.cpp `llama-bench` (same V100) |
|---|---:|---:|
| 256 new tokens | **39.7 tok/s** (25.2 ms/token) | — |
| 1,024 new tokens | **38.0 tok/s** (26.3 ms/token) | — |
| 128 new tokens (`tg128`) | — | 50.50 tok/s |
| 64-token prompt (`pp64`) | see below | 185.41 tok/s |

Current text prefill is token-by-token (no batched WMMA GEMM yet), so prompt processing is a known remaining bottleneck.

Kernel-level measurements:

- Q4_K × Q8_1 DP4A GEMV, 32768×8192: **846 GB/s** sustained under volta-forever
- Q4_K GEMV at real model shapes: 542–822 GB/s depending on matrix size
- Model load: ~33 s including multithreaded in-place Q4_K repack and H2D upload

## Correctness

Greedy 8-token continuation matches `llama.cpp` exactly on the same V100 (CUDA 12.9 build, FP16 KV, FlashAttention on):

```text
prompt tokens: 200000 954 7963 323 11698 373
ours:          13796 26 589 7963 323 11698 373 13796
llama.cpp:     13796 26 589 7963 323 11698 373 13796
text:          " Paris. The capital of France is Paris"
```

First-token logits vs `llama.cpp`:

```text
top-1 match          yes
top-5 overlap        5/5
cosine similarity    0.9999656
mean KL(ref||ours)   1.96e-4
max abs diff         0.1813   (logit scale ~18)
```

## Known limitations / roadmap

- Prefill is token-by-token; batched WMMA (`16x16x16` FP16->FP32) GEMM prefill is the next big step.
- Single sequence / single request at a time; KV is overwritten per request.
- Chat SSE is buffered into one content delta rather than streaming reasoning/final tokens incrementally.
- KV cache is FP16 only; INT8/Q4 KV and pinned-memory host paging are planned.
- No tool calling, image, or video input support.
- Tokenizer Unicode letter/number classes use glibc `C.UTF-8`; ASCII and tested multilingual prompts match `llama.cpp`, but rare Unicode categories may differ.
- `nvidia-smi -lgc 1530,1530` and a 300 W power limit were used for benchmarks; reset with `sudo nvidia-smi -rgc` / `-pl 150`.

## Repo layout

```text
Makefile
src/main.cpp        GGUF loader, model runner, HTTP server, sampling
src/kernels.cu/.h   CUDA kernels and launch wrappers
src/tokenizer.h/.cpp  byte-level BPE tokenizer + GPT-4o pre-tokenizer + chat prompt builder
src/json.h          minimal JSON parser/escaping
tests/llama_probe.cpp  llama.cpp tokenization/logit reference dumper
tests/q8_bench.cu   Q4_K x Q8_1 GEMV benchmark
tests/shape_bench.cu  per-matrix-shape GEMV benchmark
```
