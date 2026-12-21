#include "kernels.h"
#include "tokenizer.h"
#include "json.h"

#include <algorithm>
#include <arpa/inet.h>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <exception>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <deque>
#include <fcntl.h>
#include <fstream>
#include <functional>
#include <memory>
#include <mutex>
#include <netinet/in.h>
#include <random>
#include <string>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); \
    std::exit(1); } } while (0)

static uint64_t align_up(uint64_t v, uint64_t a) { return (v + a - 1) / a * a; }

// -----------------------------------------------------------------------------
// Minimal GGUF v3 reader
// -----------------------------------------------------------------------------
struct GgufTensor {
    std::string name;
    uint64_t ne0 = 0, ne1 = 1;
    uint32_t type = 0;
    uint64_t offset = 0;
    uint64_t nbytes = 0;
};

struct Gguf {
    int fd = -1;
    const uint8_t* map = nullptr;
    size_t file_size = 0;
    uint64_t data_offset = 0;
    std::unordered_map<std::string, GgufTensor> tensors;

    std::string arch;
    int n_layer = 0, n_embd = 0, n_ff = 0, n_head = 0, n_head_kv = 0;
    int n_embd_head = 0, n_vocab = 0, n_swa = 0, rope_dim = 0;
    float rms_eps = 0.0f, logit_scale = 1.0f, logit_softcap = 0.0f;
    float rope_freq_base = 10000.0f;
    std::vector<uint8_t> swa_pattern;

    std::vector<std::string> tokens, merges;
    std::vector<int32_t> token_types;
    int tok_bos = 200000, tok_eos = 200001, tok_eot = 200008, tok_pad = 200018;
    bool add_bos = true;

    const uint8_t* cur = nullptr;
    const uint8_t* end = nullptr;

    uint8_t u8() { if (cur + 1 > end) { std::fprintf(stderr, "GGUF EOF\n"); std::exit(1); } return *cur++; }
    uint32_t u32() { uint32_t v; if (cur + 4 > end) { std::fprintf(stderr, "GGUF EOF\n"); std::exit(1); } std::memcpy(&v, cur, 4); cur += 4; return v; }
    uint64_t u64() { uint64_t v; if (cur + 8 > end) { std::fprintf(stderr, "GGUF EOF\n"); std::exit(1); } std::memcpy(&v, cur, 8); cur += 8; return v; }
    float f32() { float v; if (cur + 4 > end) { std::fprintf(stderr, "GGUF EOF\n"); std::exit(1); } std::memcpy(&v, cur, 4); cur += 4; return v; }
    std::string str() {
        uint64_t n = u64();
        if (cur + n > end) { std::fprintf(stderr, "GGUF str EOF\n"); std::exit(1); }
        std::string s(reinterpret_cast<const char*>(cur), size_t(n));
        cur += n;
        return s;
    }
    void skip_val(uint32_t type) {
        switch (type) {
            case 0: case 1: cur += 1; break;
            case 2: case 3: cur += 2; break;
            case 4: case 5: case 6: cur += 4; break;
            case 7: cur += 1; break;
            case 8: { uint64_t n = u64(); cur += n; break; }
            case 9: {
                uint32_t et = u32();
                uint64_t n = u64();
                if (et == 8) {
                    for (uint64_t i = 0; i < n; ++i) { uint64_t l = u64(); cur += l; }
                } else {
                    size_t elem = 0;
                    switch (et) {
                        case 0: case 1: case 7: elem = 1; break;
                        case 2: case 3: elem = 2; break;
                        case 4: case 5: case 6: elem = 4; break;
                        case 10: case 11: case 12: elem = 8; break;
                        default: std::fprintf(stderr, "GGUF bad array type %u\n", et); std::exit(1);
                    }
                    cur += n * elem;
                }
                break;
            }
            case 10: case 11: case 12: cur += 8; break;
            default: std::fprintf(stderr, "GGUF bad type %u\n", type); std::exit(1);
        }
    }

    void load(const char* path) {
        fd = open(path, O_RDONLY);
        if (fd < 0) { std::perror("open"); std::exit(1); }
        struct stat st{};
        if (fstat(fd, &st) != 0) { std::perror("fstat"); std::exit(1); }
        file_size = size_t(st.st_size);
        map = static_cast<const uint8_t*>(mmap(nullptr, file_size, PROT_READ, MAP_SHARED, fd, 0));
        if (map == MAP_FAILED) { std::perror("mmap"); std::exit(1); }
        madvise(const_cast<uint8_t*>(map), file_size, MADV_SEQUENTIAL);

        cur = map; end = map + file_size;
        if (std::memcmp(cur, "GGUF", 4) != 0) { std::fprintf(stderr, "not GGUF\n"); std::exit(1); }
        cur += 4;
        uint32_t ver = u32();
        if (ver != 3) { std::fprintf(stderr, "unsupported GGUF version %u\n", ver); std::exit(1); }
        uint64_t nt = u64(), nkv = u64();
        uint32_t alignment = 32;

        for (uint64_t i = 0; i < nkv; ++i) {
            std::string k = str();
            uint32_t t = u32();
            if (k == "general.alignment") {
                alignment = u32();
            } else if (k == "general.architecture") {
                arch = str();
            } else if (k == "muse-glimmer.block_count") {
                n_layer = int(u32());
            } else if (k == "muse-glimmer.embedding_length") {
                n_embd = int(u32());
            } else if (k == "muse-glimmer.feed_forward_length") {
                n_ff = int(u32());
            } else if (k == "muse-glimmer.attention.head_count") {
                n_head = int(u32());
            } else if (k == "muse-glimmer.attention.head_count_kv") {
                n_head_kv = int(u32());
            } else if (k == "muse-glimmer.attention.key_length") {
                n_embd_head = int(u32());
            } else if (k == "muse-glimmer.vocab_size") {
                n_vocab = int(u32());
            } else if (k == "muse-glimmer.attention.sliding_window") {
                n_swa = int(u32());
            } else if (k == "muse-glimmer.attention.layer_norm_rms_epsilon") {
                rms_eps = f32();
            } else if (k == "muse-glimmer.rope.dimension_count") {
                rope_dim = int(u32());
            } else if (k == "muse-glimmer.rope.freq_base") {
                rope_freq_base = f32();
            } else if (k == "muse-glimmer.logit_scale") {
                logit_scale = f32();
            } else if (k == "muse-glimmer.final_logit_softcapping") {
                logit_softcap = f32();
            } else if (k == "muse-glimmer.attention.sliding_window_pattern") {
                if (t != 9) { std::fprintf(stderr, "bad swa pattern type\n"); std::exit(1); }
                uint32_t et = u32();
                uint64_t n = u64();
                if (et != 7) { std::fprintf(stderr, "bad swa pattern elem type %u\n", et); std::exit(1); }
                swa_pattern.resize(size_t(n));
                for (uint64_t j = 0; j < n; ++j) swa_pattern[size_t(j)] = u8();
            } else if (k == "tokenizer.ggml.tokens") {
                if (t != 9) { std::fprintf(stderr, "bad tokens type\n"); std::exit(1); }
                uint32_t et = u32(); uint64_t n = u64();
                if (et != 8) { std::fprintf(stderr, "bad tokens elem type %u\n", et); std::exit(1); }
                tokens.resize(size_t(n));
                for (uint64_t j = 0; j < n; ++j) tokens[size_t(j)] = str();
            } else if (k == "tokenizer.ggml.merges") {
                if (t != 9) { std::fprintf(stderr, "bad merges type\n"); std::exit(1); }
                uint32_t et = u32(); uint64_t n = u64();
                if (et != 8) { std::fprintf(stderr, "bad merges elem type %u\n", et); std::exit(1); }
                merges.resize(size_t(n));
                for (uint64_t j = 0; j < n; ++j) merges[size_t(j)] = str();
            } else if (k == "tokenizer.ggml.token_type") {
                if (t != 9) { std::fprintf(stderr, "bad token_type type\n"); std::exit(1); }
                (void)u32();
                uint64_t n = u64();
                token_types.resize(size_t(n));
                for (uint64_t j = 0; j < n; ++j) {
                    int32_t v = 0;
                    std::memcpy(&v, cur, 4); cur += 4;
                    token_types[size_t(j)] = v;
                }
            } else if (k == "tokenizer.ggml.bos_token_id") {
                tok_bos = int(u32());
            } else if (k == "tokenizer.ggml.eos_token_id") {
                tok_eos = int(u32());
            } else if (k == "tokenizer.ggml.eot_token_id") {
                tok_eot = int(u32());
            } else if (k == "tokenizer.ggml.padding_token_id") {
                tok_pad = int(u32());
            } else if (k == "tokenizer.ggml.add_bos_token") {
                add_bos = u8() != 0;
            } else {
                skip_val(t);
            }
        }

        if (arch != "muse-glimmer") {
            std::fprintf(stderr, "unsupported architecture '%s'\n", arch.c_str());
            std::exit(1);
        }
        if (swa_pattern.empty()) {
            swa_pattern.resize(n_layer);
            for (int l = 0; l < n_layer; ++l) swa_pattern[l] = (l % 4 != 3) ? 1 : 0;
        }

        tensors.reserve(size_t(nt));
        for (uint64_t i = 0; i < nt; ++i) {
            GgufTensor t;
            t.name = str();
            uint32_t nd = u32();
            std::vector<uint64_t> dims(nd);
            for (uint32_t j = 0; j < nd; ++j) dims[j] = u64();
            t.ne0 = dims.empty() ? 0 : dims[0];
            t.ne1 = dims.size() > 1 ? dims[1] : 1;
            for (size_t j = 2; j < dims.size(); ++j) t.ne1 *= dims[j];
            t.type = u32();
            t.offset = u64();

            uint64_t numel = t.ne0 * t.ne1;
            if (t.type == 12) { // Q4_K
                if (numel % 256 != 0) { std::fprintf(stderr, "Q4_K tensor %s numel %llu not /256\n", t.name.c_str(), (unsigned long long)numel); std::exit(1); }
                t.nbytes = numel / 256 * 144;
            } else if (t.type == 0) { // F32
                t.nbytes = numel * 4;
            } else {
                std::fprintf(stderr, "unsupported tensor type %u for %s\n", t.type, t.name.c_str());
                std::exit(1);
            }
            tensors.emplace(t.name, t);
        }

        data_offset = align_up(uint64_t(cur - map), alignment);
        if (data_offset > file_size) { std::fprintf(stderr, "bad data offset\n"); std::exit(1); }
        for (auto& kv : tensors) {
            if (data_offset + kv.second.offset + kv.second.nbytes > file_size) {
                std::fprintf(stderr, "tensor %s out of file bounds\n", kv.first.c_str());
                std::exit(1);
            }
        }
        std::printf("GGUF: %s  L=%d E=%d FF=%d heads=%d/%d D=%d V=%d swa=%d pattern=%zu tensors=%zu\n",
                    path, n_layer, n_embd, n_ff, n_head, n_head_kv, n_embd_head,
                    n_vocab, n_swa, swa_pattern.size(), tensors.size());
    }

    const GgufTensor& tensor(const std::string& name) const {
        auto it = tensors.find(name);
        if (it == tensors.end()) { std::fprintf(stderr, "missing tensor %s\n", name.c_str()); std::exit(1); }
        return it->second;
    }
    const uint8_t* data(const GgufTensor& t) const { return map + data_offset + t.offset; }
};

// -----------------------------------------------------------------------------
// Runner
// -----------------------------------------------------------------------------
struct DevTensor {
    void* ptr = nullptr;
    uint64_t nbytes = 0;
    uint32_t type = 0;
    uint64_t ne0 = 0, ne1 = 1;
};

struct Layer {
    const Q4KBlock *wq = nullptr, *wk = nullptr, *wv = nullptr, *wgate = nullptr;
    const Q4KBlock *wo = nullptr, *wfg = nullptr, *wfu = nullptr, *wfd = nullptr;
    const float *an = nullptr, *fn = nullptr, *pan = nullptr, *pfn = nullptr;
    const float *qn = nullptr, *kn = nullptr;
    bool swa = false;
};

struct Runner {
    struct Placement { const GgufTensor* t; uint64_t off; };
    Gguf g;
    std::unique_ptr<Tokenizer> tok;
    int local_window = 2048;
    int local_cap = 4096;
    int ctx = 8192;
    int E = 0, FF = 0, NQ = 0, NKV = 0, D = 0, V = 0, L = 0;
    float eps = 1e-5f;
    float attn_scale = 0.0f;

    void* weight_arena = nullptr;
    std::unordered_map<std::string, DevTensor> dt;
    std::vector<Layer> layers;
    const Q4KBlock* w_emb = nullptr;
    const Q4KBlock* w_out = nullptr;
    const float* output_norm = nullptr;

    void* kv_arena = nullptr;
    std::vector<int8_t*> kcache, vcache;
    std::vector<float*> kscale, vscale;
    std::vector<int> kcap;
    // Multi-slot KV partitioning: slot s lives at byte offset s * kv_slot_stride
    // from the slot-0 pointers above.
    int num_slots = 1;
    int slot_ctx = 0;
    uint64_t kv_slot_stride = 0;

    float *d_embed = nullptr, *d_resid_a = nullptr, *d_resid_b = nullptr;
    float *d_norm = nullptr, *d_norm2 = nullptr;
    float *d_q = nullptr, *d_k = nullptr, *d_v = nullptr;
    float *d_gate = nullptr, *d_attn = nullptr, *d_gated = nullptr, *d_o = nullptr;
    float *d_ffn_inp = nullptr;
    float *d_fg = nullptr, *d_fu = nullptr, *d_fa = nullptr, *d_fo = nullptr;
    float *d_logits = nullptr;
    int8_t* d_xq = nullptr;
    float* d_xd = nullptr;
    float *d_cos = nullptr, *d_sin = nullptr;

    // GPU sampling buffers.
    int* d_sample_id = nullptr;
    float* d_sample_val = nullptr;
    float* d_argmax_scratch = nullptr;
    RankedToken *rank_tiles = nullptr, *rank_out = nullptr, *host_rank = nullptr;
    bool slot_spec = false;

    // The scheduler owns these buffers until the single stream completes.
    bool rank_rows(const float* x, int rows, int k) {
        if (!rank_tiles || k < 1 || k > 256 || rows < 1 || rows > kMaxVerify) return false;
        rank_rows_launch(x, rows, V, k, rank_tiles, rank_out, stream);
        CK(cudaMemcpyAsync(host_rank, rank_out, rows * k * sizeof(RankedToken),
                           cudaMemcpyDeviceToHost, stream));
        CK(cudaStreamSynchronize(stream));
        return true;
    }

    int* d_topk_ids = nullptr;
    float* d_topk_vals = nullptr;

    // Batched prefill buffers.
    static constexpr int kMaxBatch = 64;
    static constexpr int kMaxVerify = 8;
    int* d_b_tokens = nullptr;
    int* h_ctl_pinned = nullptr;
    int* h_sample_pinned = nullptr;
    int* h_tok_ring = nullptr;
    int tok_ring_slots = 0;
    int tok_ring_pos = 0;
    float* d_b_resid[2] = {nullptr, nullptr};
    __half* d_b_act_h = nullptr;
    float *d_b_q = nullptr, *d_b_k = nullptr, *d_b_v = nullptr;
    float *d_b_gate = nullptr, *d_b_attn = nullptr, *d_b_o = nullptr;
    float *d_b_fg = nullptr, *d_b_fu = nullptr;
    __half *d_b_gated_h = nullptr, *d_b_ff_h = nullptr;
    float* d_b_logits = nullptr;
    int8_t* d_b_xq = nullptr;
    float* d_b_xd = nullptr;
    int* d_b_xsum = nullptr;
    int* d_dec_tokens = nullptr;
    int* d_dec_positions = nullptr;
    int* d_dec_slots = nullptr;

    std::vector<float> hlog;
    int pos = 0;

    // Prefix KV cache state: kv_ids[0..kv_len-1] valid in KV cache.
    std::vector<int> kv_ids;
    int kv_len = 0;
    int logits_pos = -1;

    // Upload staging buffers (pinned host memory).
    void* pin_buf[4] = {nullptr, nullptr, nullptr, nullptr};
    cudaEvent_t pin_ev[4] = {nullptr, nullptr, nullptr, nullptr};
    int pin_next = 0;

    cudaStream_t stream = nullptr;
    int* d_ctl = nullptr;               // [token, position]
    cudaGraphExec_t graph_exec = nullptr;
    std::vector<cudaGraphExec_t> graph_exec_slots;
    int active_kv_slot = 0;
    bool use_graph = true;
    int spec_lookahead = 4;
    int spec_min_ngram = 5;
    int prefill_chunk = kMaxBatch;

    const DevTensor& dev(const char* name) {
        auto it = dt.find(name);
        if (it == dt.end()) { std::fprintf(stderr, "missing device tensor %s\n", name); std::exit(1); }
        return it->second;
    }
    const Q4KBlock* q4(const char* name) {
        const DevTensor& t = dev(name);
        if (t.type != 12) { std::fprintf(stderr, "%s is not Q4K\n", name); std::exit(1); }
        return static_cast<const Q4KBlock*>(t.ptr);
    }
    const float* f32(const char* name) {
        const DevTensor& t = dev(name);
        if (t.type != 0) { std::fprintf(stderr, "%s is not F32\n", name); std::exit(1); }
        return static_cast<const float*>(t.ptr);
    }

    static void copy_block_ranges(const uint8_t* src, uint8_t* dst, size_t nblocks) {
        // Repack in parallel using q4k_repack_blocks on disjoint sub-ranges.
        unsigned hw = std::thread::hardware_concurrency();
        unsigned nt = std::max(1u, std::min(hw ? hw : 4u, 8u));
        if (nt == 1 || nblocks < 100000) {
            q4k_repack_blocks(reinterpret_cast<Q4KBlock*>(dst), nblocks);
            return;
        }
        std::vector<std::thread> threads;
        const size_t per = (nblocks + nt - 1) / nt;
        for (unsigned t = 0; t < nt; ++t) {
            const size_t b0 = size_t(t) * per;
            if (b0 >= nblocks) break;
            const size_t b1 = std::min(nblocks, b0 + per);
            threads.emplace_back([=]() {
                q4k_repack_blocks(reinterpret_cast<Q4KBlock*>(dst + b0 * 144), b1 - b0);
            });
        }
        for (auto& th : threads) th.join();
    }

    void upload_q4k(void* dst, const uint8_t* src, uint64_t nbytes) {
        const size_t nblocks = size_t(nbytes / 144);
        const size_t chunk_blocks = (32ull << 20) / 144; // ~233k blocks / 32 MiB
        size_t done = 0;
        while (done < nblocks) {
            const size_t nb = std::min(chunk_blocks, nblocks - done);
            const size_t bytes = nb * 144;
            const int bi = pin_next & 3;
            if (pin_next >= 4) CK(cudaEventSynchronize(pin_ev[bi]));
            ++pin_next;
            std::memcpy(pin_buf[bi], src + done * 144, bytes);
            uint8_t* dp = static_cast<uint8_t*>(dst) + done * 144;
            CK(cudaMemcpyAsync(dp, pin_buf[bi], bytes, cudaMemcpyHostToDevice, 0));
            q4k_repack_device_launch(reinterpret_cast<Q4KBlock*>(dp), nb, 0);
            CK(cudaEventRecord(pin_ev[bi], 0));
            done += nb;
        }
    }

    void upload_q4k_all(const std::vector<Placement>& placements) {
        const size_t chunk_bytes = ((32ull << 20) / 144) * 144;
        for (int i = 0; i < 4; ++i) {
            CK(cudaHostAlloc(&pin_buf[i], chunk_bytes, cudaHostAllocDefault));
            CK(cudaEventCreateWithFlags(&pin_ev[i], cudaEventDisableTiming));
        }
        // First copy all F32 tensors using a single pinned staging buffer.
        const uint64_t f32_total = [&]() {
            uint64_t s = 0;
            for (auto& kv : g.tensors) if (kv.second.type == 0) s += kv.second.nbytes;
            return s;
        }();
        if (f32_total > 0) {
            void* fbuf = nullptr;
            CK(cudaHostAlloc(&fbuf, std::max<uint64_t>(f32_total, 4096), cudaHostAllocDefault));
            uint64_t off = 0;
            for (auto& p : placements) {
                const GgufTensor& t = *p.t;
                if (t.type != 0) continue;
                std::memcpy(static_cast<uint8_t*>(fbuf) + off, g.data(t), t.nbytes);
                off += t.nbytes;
            }
            off = 0;
            for (auto& p : placements) {
                const GgufTensor& t = *p.t;
                if (t.type != 0) continue;
                uint8_t* dp = static_cast<uint8_t*>(weight_arena) + p.off;
                CK(cudaMemcpyAsync(dp, static_cast<uint8_t*>(fbuf) + off, t.nbytes,
                                   cudaMemcpyHostToDevice, 0));
                off += t.nbytes;
            }
            CK(cudaStreamSynchronize(0));
            CK(cudaFreeHost(fbuf));
        }
        size_t qi = 0;
        auto tu0 = std::chrono::steady_clock::now();
        for (auto& p : placements) {
            const GgufTensor& t = *p.t;
            DevTensor d;
            d.ptr = static_cast<uint8_t*>(weight_arena) + p.off;
            d.nbytes = t.nbytes;
            d.type = t.type;
            d.ne0 = t.ne0; d.ne1 = t.ne1;
            if (t.type == 12) {
                upload_q4k(d.ptr, g.data(t), t.nbytes);
                if ((++qi % 50) == 0) {
                    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - tu0).count();
                    std::printf("  uploaded %zu Q4_K tensors (%.1f s)\n", qi, sec);
                    std::fflush(stdout);
                }
            }
            dt.emplace(t.name, d);
        }
        CK(cudaStreamSynchronize(0));
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - tu0).count();
        std::printf("weights uploaded in %.1f s\n", sec);
        std::fflush(stdout);
        for (int i = 0; i < 4; ++i) {
            CK(cudaEventDestroy(pin_ev[i]));
            pin_ev[i] = nullptr;
            CK(cudaFreeHost(pin_buf[i]));
            pin_buf[i] = nullptr;
        }
    }

    void load(const char* model_path, int ctx_, bool do_upload = true,
              int max_seqs_ = 1, int slot_ctx_arg = 0) {
        ctx = ctx_;
        auto t0 = std::chrono::steady_clock::now();
        g.load(model_path);
        tok = std::make_unique<Tokenizer>(g.tokens, g.merges, g.token_types, g.tok_bos);
        L = g.n_layer; E = g.n_embd; FF = g.n_ff;
        NQ = g.n_head; NKV = g.n_head_kv; D = g.n_embd_head; V = g.n_vocab;
        eps = g.rms_eps;
        local_window = g.n_swa;
        // Physical ring capacity must exceed window + max batch chunk so a
        // batch append cannot overwrite KV still needed by earlier queries.
        local_cap = 1;
        while (local_cap < local_window + kMaxBatch) local_cap <<= 1;
        attn_scale = 1.0f / std::sqrt(float(D));
        if (NQ != 32 || NKV != 2 || D != 128 || E != 6656 || FF != 19968 || L != 52) {
            std::fprintf(stderr, "unexpected model geometry\n"); std::exit(1);
        }

        // Device arena layout.
        std::vector<Placement> placements;
        placements.reserve(g.tensors.size());
        uint64_t total = 0;
        for (auto& kv : g.tensors) {
            placements.push_back({&kv.second, align_up(total, 256)});
            total = placements.back().off + kv.second.nbytes;
        }
        total = align_up(total, 256);

        size_t free_b = 0, total_b = 0;
        CK(cudaMemGetInfo(&free_b, &total_b));
        std::printf("VRAM after context: free=%.1f MiB total=%.1f MiB; weights arena=%.1f MiB\n",
                    free_b / 1048576.0, total_b / 1048576.0, total / 1048576.0);
        if (total + (64ull << 20) > free_b) {
            std::fprintf(stderr, "not enough VRAM for weights\n"); std::exit(1);
        }
        CK(cudaMalloc(&weight_arena, total));

        if (do_upload) {
            upload_q4k_all(placements);
        } else {
            // Skeleton descriptors for dry runs.
            for (auto& p : placements) {
                const GgufTensor& t = *p.t;
                DevTensor d;
                d.ptr = static_cast<uint8_t*>(weight_arena) + p.off;
                d.nbytes = t.nbytes; d.type = t.type; d.ne0 = t.ne0; d.ne1 = t.ne1;
                dt.emplace(t.name, d);
            }
        }

        w_emb = q4("token_embd.weight");
        w_out = q4("output.weight");
        output_norm = f32("output_norm.weight");

        layers.resize(L);
        for (int l = 0; l < L; ++l) {
            char buf[128];
            auto nm = [&](const char* suffix) { std::snprintf(buf, sizeof(buf), "blk.%d.%s", l, suffix); return std::string(buf); };
            Layer& ly = layers[l];
            ly.wq = q4(nm("attn_q.weight").c_str());
            ly.wk = q4(nm("attn_k.weight").c_str());
            ly.wv = q4(nm("attn_v.weight").c_str());
            ly.wgate = q4(nm("attn_gate.weight").c_str());
            ly.wo = q4(nm("attn_output.weight").c_str());
            ly.wfg = q4(nm("ffn_gate.weight").c_str());
            ly.wfu = q4(nm("ffn_up.weight").c_str());
            ly.wfd = q4(nm("ffn_down.weight").c_str());
            ly.an = f32(nm("attn_norm.weight").c_str());
            ly.fn = f32(nm("ffn_norm.weight").c_str());
            ly.pan = f32(nm("post_attention_norm.weight").c_str());
            ly.pfn = f32(nm("post_ffw_norm.weight").c_str());
            ly.qn = f32(nm("attn_q_norm.weight").c_str());
            ly.kn = f32(nm("attn_k_norm.weight").c_str());
            ly.swa = g.swa_pattern[l] != 0;
        }

        // KV cache (INT8 + per-head-per-token scales): local layers keep n_swa
        // tokens (ring), global layers keep slot_ctx tokens. One full replica
        // per concurrent sequence slot, all contiguous in one arena.
        kcache.resize(L); vcache.resize(L); kscale.resize(L); vscale.resize(L);
        kcap.resize(L);
        std::vector<uint64_t> koff(L), voff(L), ksoff(L), vsoff(L);
        auto build_kv_layout = [&](int sc) -> uint64_t {
            uint64_t tot = 0;
            for (int l = 0; l < L; ++l) {
                const int cap = layers[l].swa ? local_cap : sc;
                kcap[l] = cap;
                const uint64_t bytes = uint64_t(NKV) * cap * D * sizeof(int8_t);
                const uint64_t scbytes = uint64_t(NKV) * cap * sizeof(float);
                koff[l] = align_up(tot, 256); tot = koff[l] + bytes;
                voff[l] = align_up(tot, 256); tot = voff[l] + bytes;
                ksoff[l] = align_up(tot, 256); tot = ksoff[l] + scbytes;
                vsoff[l] = align_up(tot, 256); tot = vsoff[l] + scbytes;
            }
            return tot;
        };

        CK(cudaMemGetInfo(&free_b, &total_b));
        int slots = std::max(1, max_seqs_);
        if (slots > kMaxVerify) {
            std::fprintf(stderr, "warning: --max-seqs %d exceeds supported %d; clamping\n",
                         slots, kMaxVerify);
            slots = kMaxVerify;
        }
        int chosen_sc = ctx;
        uint64_t kv_total = 0;
        bool kv_fit = false;
        const uint64_t kv_margin = 64ull << 20;
        while (slots >= 1) {
            if (slot_ctx_arg > 0) {
                chosen_sc = std::min(ctx, std::max(1, slot_ctx_arg));
                kv_total = build_kv_layout(chosen_sc);
                if (kv_total * uint64_t(slots) + kv_margin <= free_b) { kv_fit = true; break; }
            } else {
                const int min_sc = std::min(ctx, 1024);
                int sc = ctx;
                for (;;) {
                    kv_total = build_kv_layout(sc);
                    if (kv_total * uint64_t(slots) + kv_margin <= free_b) {
                        chosen_sc = sc; kv_fit = true; break;
                    }
                    if (sc <= min_sc) break;
                    const int nsc = std::max(min_sc, sc / 2);
                    if (nsc == sc) break;
                    sc = nsc;
                }
                if (kv_fit) break;
            }
            if (slots == 1) break;
            std::fprintf(stderr,
                         "VRAM: %.1f MiB free after weights is not enough for %d slots "
                         "of INT8 KV; reducing concurrent slots to %d\n",
                         free_b / 1048576.0, slots, slots - 1);
            --slots;
        }
        kv_total = build_kv_layout(chosen_sc);
        if (!kv_fit) {
            std::fprintf(stderr,
                         "not enough VRAM for KV cache: need %.1f MiB + margin, free %.1f MiB "
                         "(ctx=%d slots=%d slot_ctx=%d)\n",
                         kv_total * uint64_t(slots) / 1048576.0, free_b / 1048576.0,
                         ctx, slots, chosen_sc);
            std::exit(1);
        }
        num_slots = slots;
        slot_ctx = chosen_sc;
        kv_slot_stride = align_up(kv_total, 256);
        const uint64_t kv_arena_bytes = kv_slot_stride * uint64_t(num_slots);
        std::printf("VRAM after weights: free=%.1f MiB; KV plan: slots=%d/%d slot_ctx=%d "
                    "(model ctx=%d) per-slot INT8 KV=%.1f MiB total=%.1f MiB\n",
                    free_b / 1048576.0, num_slots, max_seqs_, slot_ctx, ctx,
                    kv_total / 1048576.0, kv_arena_bytes / 1048576.0);
        if (slot_ctx < ctx) {
            std::printf("note: per-slot context reduced to %d to fit %d concurrent sequence(s) "
                        "in VRAM\n", slot_ctx, num_slots);
        }
        if (num_slots < std::min(max_seqs_, kMaxVerify)) {
            std::printf("note: using %d concurrent sequence slot(s) (requested %d)\n",
                        num_slots, max_seqs_);
        }
        CK(cudaMalloc(&kv_arena, kv_arena_bytes));
        for (int l = 0; l < L; ++l) {
            uint8_t* base = static_cast<uint8_t*>(kv_arena);
            kcache[l] = reinterpret_cast<int8_t*>(base + koff[l]);
            vcache[l] = reinterpret_cast<int8_t*>(base + voff[l]);
            kscale[l] = reinterpret_cast<float*>(base + ksoff[l]);
            vscale[l] = reinterpret_cast<float*>(base + vsoff[l]);
        }

        auto allocf = [&](size_t n) { float* p = nullptr; CK(cudaMalloc(&p, n * sizeof(float))); return p; };
        d_embed = allocf(E);
        d_resid_a = allocf(E);
        d_resid_b = allocf(E);
        d_norm = allocf(E);
        d_norm2 = allocf(E);
        d_q = allocf(NQ * D);
        d_k = allocf(NKV * D);
        d_v = allocf(NKV * D);
        d_gate = allocf(NQ * D);
        d_attn = allocf(NQ * D);
        d_gated = allocf(NQ * D);
        d_o = allocf(E);
        d_ffn_inp = allocf(E);
        d_fg = allocf(FF);
        d_fu = allocf(FF);
        d_fa = allocf(FF);
        d_fo = allocf(E);
        d_logits = allocf(V);
        hlog.resize(V);
        CK(cudaMalloc(&d_xq, size_t(FF)));
        CK(cudaMalloc(&d_xd, size_t(FF / 32) * sizeof(float)));
        CK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        CK(cudaMalloc(&d_ctl, 2 * sizeof(int)));
        CK(cudaHostAlloc(&h_ctl_pinned, 2 * sizeof(int), cudaHostAllocDefault));
        CK(cudaHostAlloc(&h_sample_pinned, sizeof(int), cudaHostAllocDefault));
        CK(cudaMalloc(&d_sample_id, sizeof(int)));
        CK(cudaMalloc(&d_sample_val, sizeof(float)));
        CK(cudaMalloc(&d_argmax_scratch, 2 * 256 * sizeof(float)));
        int tiles = (V + rank_tile - 1) / rank_tile;
        if (tiles <= 256) {
            size_t bytes = kMaxVerify * 256 * sizeof(RankedToken);
            CK(cudaMalloc(&rank_tiles, tiles * bytes));
            CK(cudaMalloc(&rank_out, bytes));
            CK(cudaMallocHost(&host_rank, bytes));
        }
        CK(cudaMalloc(&d_topk_ids, 256 * sizeof(int)));
        CK(cudaMalloc(&d_topk_vals, 256 * sizeof(float)));
        {
            auto alloc_h = [&](size_t n) { __half* p = nullptr; CK(cudaMalloc(&p, n * sizeof(__half))); return p; };
            const int T = kMaxBatch;
            d_b_resid[0] = allocf(size_t(T) * E);
            d_b_resid[1] = allocf(size_t(T) * E);
            d_b_act_h = alloc_h(size_t(T) * E);
            d_b_q = allocf(size_t(T) * NQ * D);
            d_b_k = allocf(size_t(T) * NKV * D);
            d_b_v = allocf(size_t(T) * NKV * D);
            d_b_gate = allocf(size_t(T) * NQ * D);
            d_b_attn = allocf(size_t(T) * NQ * D);
            d_b_gated_h = alloc_h(size_t(T) * NQ * D);
            d_b_o = allocf(size_t(T) * E);
            d_b_fg = allocf(size_t(T) * FF);
            d_b_fu = allocf(size_t(T) * FF);
            d_b_ff_h = alloc_h(size_t(T) * FF);
            d_b_logits = allocf(size_t(kMaxVerify) * V);
            CK(cudaMalloc(&d_b_tokens, size_t(kMaxBatch) * sizeof(int)));
            CK(cudaMalloc(&d_b_xq, size_t(kMaxVerify) * FF));
            CK(cudaMalloc(&d_b_xd, size_t(kMaxVerify) * (FF / 32) * sizeof(float)));
            CK(cudaMalloc(&d_b_xsum, size_t(kMaxVerify) * (FF / 8) * sizeof(int)));
            CK(cudaMalloc(&d_dec_tokens, size_t(kMaxVerify) * sizeof(int)));
            CK(cudaMalloc(&d_dec_positions, size_t(kMaxVerify) * sizeof(int)));
            CK(cudaMalloc(&d_dec_slots, size_t(kMaxVerify) * sizeof(int)));
            tok_ring_slots = ctx / kMaxBatch + 128;
            CK(cudaHostAlloc(&h_tok_ring, size_t(tok_ring_slots) * kMaxBatch * sizeof(int),
                             cudaHostAllocDefault));
        }

        // RoPE cache (local layers only).
        const int half = g.rope_dim / 2;
        std::vector<float> hcos(size_t(ctx) * half), hsin(size_t(ctx) * half);
        std::vector<float> inv_freq(half);
        for (int i = 0; i < half; ++i) {
            inv_freq[i] = float(1.0 / std::pow(double(g.rope_freq_base), double(2 * i) / double(g.rope_dim)));
        }
        for (int p = 0; p < ctx; ++p) {
            for (int i = 0; i < half; ++i) {
                const double ang = double(p) * double(inv_freq[i]);
                hcos[size_t(p) * half + i] = float(std::cos(ang));
                hsin[size_t(p) * half + i] = float(std::sin(ang));
            }
        }
        CK(cudaMalloc(&d_cos, hcos.size() * sizeof(float)));
        CK(cudaMalloc(&d_sin, hsin.size() * sizeof(float)));
        CK(cudaMemcpy(d_cos, hcos.data(), hcos.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_sin, hsin.data(), hsin.size() * sizeof(float), cudaMemcpyHostToDevice));

        CK(cudaDeviceSynchronize());

        graph_exec_slots.assign(size_t(num_slots), nullptr);
        if (use_graph) {
            std::printf("capturing CUDA graph (%d slot%s)...\n", num_slots,
                        num_slots == 1 ? "" : "s");
            std::fflush(stdout);
            bool all_ok = true;
            for (int s = 0; s < num_slots; ++s) {
                if (capture_graph_slot(s, graph_exec_slots[size_t(s)])) {
                    if (s == 0) graph_exec = graph_exec_slots[0];
                } else {
                    all_ok = false;
                }
            }
            if (all_ok) std::printf("CUDA graph captured (%d layers x %d slots)\n", L, num_slots);
            else std::printf("CUDA graph capture unavailable; using direct launches\n");
            std::fflush(stdout);
        }

        double total_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        CK(cudaMemGetInfo(&free_b, &total_b));
        std::printf("model ready in %.1f s; free VRAM now=%.1f MiB\n", total_s, free_b / 1048576.0);
        std::fflush(stdout);
    }

    void forward_kernels() {
        const int* d_token = d_ctl;
        const int* d_pos = d_ctl + 1;

        embed_q4k_f32_launch(w_emb, d_token, E, d_embed, stream);
        // Initial embedding RMSNorm (no gamma) -> resid, then layer-0 norm+quant.
        embed_norm_prenorm_quant_launch(d_embed, layers[0].an, d_resid_a, nullptr,
                                        d_xq, d_xd, E, eps, stream);

        float* resid = d_resid_a;
        float* other = d_resid_b;

        for (int l = 0; l < L; ++l) {
            const Layer& ly = layers[l];

            // Fused Q/K/V/gate projections; xq/xd hold the pre-attention norm.
            gemv_q4k_f32_q8_multi_launch(
                ly.wq, d_q, NQ * D,
                ly.wk, d_k, NKV * D,
                ly.wv, d_v, NKV * D,
                ly.wgate, d_gate, NQ * D,
                d_xq, d_xd, E, stream);

            const int cap = kcap[l];
            int8_t* kcl = kcache_slot(l, active_kv_slot);
            int8_t* vcl = vcache_slot(l, active_kv_slot);
            float* ksl = kscale_slot(l, active_kv_slot);
            float* vsl = vscale_slot(l, active_kv_slot);
            // Fused K/V per-head norm + RoPE + INT8 KV append.
            kv_norm_rope_append_i8_launch(d_k, d_v, ly.kn, d_cos, d_sin, d_pos,
                                          ly.swa ? 1 : 0, g.rope_dim,
                                          ly.swa ? 1 : 0, NKV, D, cap, eps,
                                          kcl, vcl, ksl, vsl,
                                          stream);

            // Fused Q norm+RoPE + split-K attention + output gate + Q8 quantize.
            attn_decode_gated_i8_launch(d_q, d_gate, ly.qn, d_cos, d_sin,
                                        kcl, vcl, ksl, vsl,
                                        d_xq, d_xd, d_pos, ly.swa ? 1 : 0, g.rope_dim,
                                        NQ, NKV, D, cap, ly.swa ? 1 : 0,
                                        local_window, attn_scale, eps, stream);

            gemv_q4k_f32_q8_launch(ly.wo, d_xq, d_xd, d_o, E, NQ * D, stream);

            // Fused: post-attn norm + residual add + pre-FFN norm + quant.
            postnorm_add_rmsnorm_quant_launch(resid, d_o, ly.pan, ly.fn,
                                              d_ffn_inp, nullptr, d_xq, d_xd,
                                              E, 1e-8f, eps, stream);

            // Fused FFN gate+up projections, SwiGLU + quant, down projection.
            gemv_q4k_f32_q8_multi_launch(
                ly.wfg, d_fg, FF,
                ly.wfu, d_fu, FF,
                nullptr, nullptr, 0,
                nullptr, nullptr, 0,
                d_xq, d_xd, E, stream);
            swiglu_quant_f32_launch(d_fg, d_fu, d_fa, d_xq, d_xd, FF, stream);
            gemv_q4k_f32_q8_launch(ly.wfd, d_xq, d_xd, d_fo, E, FF, stream);

            // Fused: post-FFN norm + residual add + next pre-attn norm + quant.
            const float* next_gamma = (l == L - 1) ? output_norm : layers[l + 1].an;
            postnorm_add_rmsnorm_quant_launch(d_ffn_inp, d_fo, ly.pfn, next_gamma,
                                              other, nullptr, d_xq, d_xd,
                                              E, 1e-8f, eps, stream);
            std::swap(resid, other);
        }

        // d_xq/d_xd already hold final output_norm(x) quantized to Q8_1.
        gemv_q4k_f32_q8_launch(w_out, d_xq, d_xd, d_logits, V, E, stream);
        finalize_logits_argmax_launch(d_logits, V, g.logit_scale, g.logit_softcap,
                                      d_sample_id, d_sample_val, d_argmax_scratch,
                                      256, stream);
    }

    bool capture_graph_slot(int slot, cudaGraphExec_t& out_exec) {
        int ctl[2] = {0, 0};
        CK(cudaMemcpy(d_ctl, ctl, sizeof(ctl), cudaMemcpyHostToDevice));
        active_kv_slot = slot;
        cudaError_t e = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
        if (e != cudaSuccess) { cudaGetLastError(); active_kv_slot = 0; return false; }
        forward_kernels();
        cudaGraph_t graph = nullptr;
        e = cudaStreamEndCapture(stream, &graph);
        active_kv_slot = 0;
        if (e != cudaSuccess) { cudaGetLastError(); return false; }
        e = cudaGraphInstantiate(&out_exec, graph, 0);
        cudaGraphDestroy(graph);
        if (e != cudaSuccess) { cudaGetLastError(); out_exec = nullptr; return false; }
        if (slot == 0) graph_exec = out_exec;
        return true;
    }

    bool capture_graph() {
        cudaGraphExec_t ge = nullptr;
        return capture_graph_slot(0, ge);
    }

    int8_t* kcache_slot(int l, int s) const {
        return kcache[l] + static_cast<size_t>(s) * static_cast<size_t>(kv_slot_stride);
    }
    int8_t* vcache_slot(int l, int s) const {
        return vcache[l] + static_cast<size_t>(s) * static_cast<size_t>(kv_slot_stride);
    }
    float* kscale_slot(int l, int s) const {
        return reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(kscale[l]) +
                                        static_cast<size_t>(s) * static_cast<size_t>(kv_slot_stride));
    }
    float* vscale_slot(int l, int s) const {
        return reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(vscale[l]) +
                                        static_cast<size_t>(s) * static_cast<size_t>(kv_slot_stride));
    }

    bool prefill_batch(const int* tokens, int T, int pos0, bool compute_last,
                       bool compute_all = false, int kv_slot = 0) {
        const int lim_ctx = slot_ctx > 0 ? slot_ctx : ctx;
        if (T <= 0 || T > kMaxBatch || pos0 < 0 || pos0 + T > lim_ctx) return false;
        if (kv_slot < 0 || kv_slot >= num_slots) return false;
        if (compute_all && T > kMaxVerify) return false;
        const int ring_slot = tok_ring_pos++ % tok_ring_slots;
        int* htok = h_tok_ring + static_cast<size_t>(ring_slot) * kMaxBatch;
        std::memcpy(htok, tokens, size_t(T) * sizeof(int));
        CK(cudaMemcpyAsync(d_b_tokens, htok, size_t(T) * sizeof(int),
                           cudaMemcpyHostToDevice, stream));
       
        const bool use_dp4a = (T <= kMaxVerify);
        auto gemm4 = [&](const Q4KBlock* w0, float* y0, int n0,
                         const Q4KBlock* w1, float* y1, int n1,
                         const Q4KBlock* w2, float* y2, int n2,
                         const Q4KBlock* w3, float* y3, int n3,
                         const __half* xh, int Kt) {
            if (use_dp4a) {
                quantize_q8_1_f16_rows_launch(xh, d_b_xq, d_b_xd, d_b_xsum, T, Kt, stream);
                if (T <= 4) {
                    gemm_q4k_f32_q8_tr_launch(w0, y0, n0, w1, y1, n1, w2, y2, n2,
                                              w3, y3, n3, d_b_xq, d_b_xd, T, Kt, stream);
                } else {
                    gemm_q4k_f32_q8_batched_launch(w0, y0, n0, w1, y1, n1, w2, y2, n2,
                                                   w3, y3, n3, d_b_xq, d_b_xd, d_b_xsum,
                                                   T, Kt, stream);
                }
            } else {
                gemm_q4k_f32_half_wmma_launch(w0, y0, n0, w1, y1, n1, w2, y2, n2,
                                              w3, y3, n3, xh, T, Kt, stream);
            }
        };
        embed_q4k_rows_launch(w_emb, d_b_tokens, T, E, d_b_resid[0], stream);
        rmsnorm_f32_launch(d_b_resid[0], nullptr, d_b_resid[0], T, E, eps, stream);
        rmsnorm_f32_to_f16_rows_launch(d_b_resid[0], layers[0].an, d_b_act_h,
                                       T, E, eps, stream);
        float* resid = d_b_resid[0];
        float* other = d_b_resid[1];
        for (int l = 0; l < L; ++l) {
            const Layer& ly = layers[l];
            gemm4(ly.wq, d_b_q, NQ * D,
                  ly.wk, d_b_k, NKV * D,
                  ly.wv, d_b_v, NKV * D,
                  ly.wgate, d_b_gate, NQ * D,
                  d_b_act_h, E);
            qk_norm_rope_rows_f32_launch(d_b_q, d_b_k, ly.qn, ly.kn, d_cos, d_sin,
                                         pos0, T, NQ, NKV, D, g.rope_dim,
                                         ly.swa ? 1 : 0, eps, stream);
            const int cap = ly.swa ? local_cap : lim_ctx;
            int8_t* skc = kcache_slot(l, kv_slot);
            int8_t* svc = vcache_slot(l, kv_slot);
            float* sks = kscale_slot(l, kv_slot);
            float* svs = vscale_slot(l, kv_slot);
            kv_append_i8_rows_launch(d_b_k, d_b_v, skc, svc, sks, svs, pos0, T,
                                     ly.swa ? 1 : 0, NKV, D, cap, stream);
            if (compute_all && T >= 2 && T <= kMaxVerify) {
                attn_prefill_i8_split_launch(d_b_q, skc, svc, sks, svs,
                                             d_b_attn, pos0, T, NQ, NKV, D, cap,
                                             ly.swa ? 1 : 0, local_window, attn_scale, stream);
            } else {
                attn_prefill_i8_launch(d_b_q, skc, svc, sks, svs,
                                       d_b_attn, pos0, T, NQ, NKV, D, cap,
                                       ly.swa ? 1 : 0, local_window, attn_scale, stream);
            }
            sigmoid_mul_f32_to_f16_launch(d_b_attn, d_b_gate, d_b_gated_h,
                                          T * NQ * D, stream);
            gemm4(ly.wo, d_b_o, E,
                  nullptr, nullptr, 0, nullptr, nullptr, 0, nullptr, nullptr, 0,
                  d_b_gated_h, NQ * D);
            postnorm_add_rmsnorm_to_f16_rows_launch(
                resid, d_b_o, ly.pan, ly.fn, other, d_b_act_h, T, E,
                1e-8f, eps, stream);
            gemm4(ly.wfg, d_b_fg, FF,
                  ly.wfu, d_b_fu, FF,
                  nullptr, nullptr, 0, nullptr, nullptr, 0,
                  d_b_act_h, E);
            swiglu_f32_to_f16_launch(d_b_fg, d_b_fu, d_b_ff_h, T * FF, stream);
            gemm4(ly.wfd, d_b_o, E,
                  nullptr, nullptr, 0, nullptr, nullptr, 0, nullptr, nullptr, 0,
                  d_b_ff_h, FF);
            const float* next_gamma = (l == L - 1) ? output_norm : layers[l + 1].an;
            postnorm_add_rmsnorm_to_f16_rows_launch(
                other, d_b_o, ly.pfn, next_gamma, resid, d_b_act_h, T, E,
                1e-8f, eps, stream);
        }
        if (compute_all) {
            quantize_q8_1_f16_rows_launch(d_b_act_h, d_b_xq, d_b_xd, d_b_xsum, T, E, stream);
            if (T <= 4) {
                gemm_q4k_f32_q8_tr_launch(
                    w_out, d_b_logits, V,
                    nullptr, nullptr, 0, nullptr, nullptr, 0, nullptr, nullptr, 0,
                    d_b_xq, d_b_xd, T, E, stream);
            } else {
                gemm_q4k_f32_q8_batched_launch(
                    w_out, d_b_logits, V,
                    nullptr, nullptr, 0, nullptr, nullptr, 0, nullptr, nullptr, 0,
                    d_b_xq, d_b_xd, d_b_xsum, T, E, stream);
            }
            finalize_logits_launch(d_b_logits, T * V, g.logit_scale, g.logit_softcap, stream);
        } else if (compute_last) {
            quantize_q8_1_f16_row_launch(d_b_act_h + static_cast<size_t>(T - 1) * E,
                                         d_xq, d_xd, E, stream);
            gemv_q4k_f32_q8_launch(w_out, d_xq, d_xd, d_logits, V, E, stream);
            finalize_logits_argmax_launch(d_logits, V, g.logit_scale, g.logit_softcap,
                                          d_sample_id, d_sample_val, d_argmax_scratch,
                                          256, stream);
        }
        return true;
    }

    // One batched decode forward over T active sequences (T <= kMaxVerify).
    // Each token t is written at positions[t] into KV slot slot_ids[t], and all
    // T output logit rows are left in d_b_logits ([T][V], finalized).
    bool decode_batch_step(const std::vector<int>& slot_ids,
                           const std::vector<int>& tokens,
                           const std::vector<int>& positions) {
        const int T = int(tokens.size());
        if (T <= 0 || T > kMaxVerify || T > kMaxBatch) return false;
        if (int(slot_ids.size()) != T || int(positions.size()) != T) return false;
        for (int t = 0; t < T; ++t) {
            if (slot_ids[size_t(t)] < 0 || slot_ids[size_t(t)] >= num_slots) return false;
            if (positions[size_t(t)] < 0 || positions[size_t(t)] >= slot_ctx) return false;
        }
        CK(cudaMemcpyAsync(d_dec_tokens, tokens.data(), size_t(T) * sizeof(int),
                           cudaMemcpyHostToDevice, stream));
        CK(cudaMemcpyAsync(d_dec_positions, positions.data(), size_t(T) * sizeof(int),
                           cudaMemcpyHostToDevice, stream));
        CK(cudaMemcpyAsync(d_dec_slots, slot_ids.data(), size_t(T) * sizeof(int),
                           cudaMemcpyHostToDevice, stream));

        auto gemm4 = [&](const Q4KBlock* w0, float* y0, int n0,
                         const Q4KBlock* w1, float* y1, int n1,
                         const Q4KBlock* w2, float* y2, int n2,
                         const Q4KBlock* w3, float* y3, int n3,
                         const __half* xh, int Kt) {
            quantize_q8_1_f16_rows_launch(xh, d_b_xq, d_b_xd, d_b_xsum, T, Kt, stream);
            if (T <= 4) {
                gemm_q4k_f32_q8_tr_launch(w0, y0, n0, w1, y1, n1, w2, y2, n2,
                                          w3, y3, n3, d_b_xq, d_b_xd, T, Kt, stream);
            } else {
                gemm_q4k_f32_q8_batched_launch(w0, y0, n0, w1, y1, n1, w2, y2, n2,
                                               w3, y3, n3, d_b_xq, d_b_xd, d_b_xsum,
                                               T, Kt, stream);
            }
        };
        embed_q4k_rows_launch(w_emb, d_dec_tokens, T, E, d_b_resid[0], stream);
        rmsnorm_f32_launch(d_b_resid[0], nullptr, d_b_resid[0], T, E, eps, stream);
        rmsnorm_f32_to_f16_rows_launch(d_b_resid[0], layers[0].an, d_b_act_h,
                                       T, E, eps, stream);
        float* resid = d_b_resid[0];
        float* other = d_b_resid[1];
        for (int l = 0; l < L; ++l) {
            const Layer& ly = layers[l];
            gemm4(ly.wq, d_b_q, NQ * D,
                  ly.wk, d_b_k, NKV * D,
                  ly.wv, d_b_v, NKV * D,
                  ly.wgate, d_b_gate, NQ * D,
                  d_b_act_h, E);
            qk_norm_rope_rows_pos_f32_launch(
                d_b_q, d_b_k, ly.qn, ly.kn, d_cos, d_sin, d_dec_positions, T,
                NQ, NKV, D, g.rope_dim, ly.swa ? 1 : 0, eps, stream);
            const int cap = ly.swa ? local_cap : slot_ctx;
            kv_append_i8_rows_slot_launch(
                d_b_k, d_b_v, kcache[l], vcache[l], kscale[l], vscale[l],
                d_dec_positions, d_dec_slots, T, ly.swa ? 1 : 0, NKV, D, cap,
                static_cast<int64_t>(kv_slot_stride), stream);
            attn_decode_batch_gated_i8_launch(
                d_b_q, d_b_gate,
                kcache[l], vcache[l], kscale[l], vscale[l],
                d_b_gated_h, d_dec_positions, d_dec_slots, T,
                NQ, NKV, D, cap, ly.swa ? 1 : 0, local_window, attn_scale,
                static_cast<int64_t>(kv_slot_stride), stream);
            gemm4(ly.wo, d_b_o, E,
                  nullptr, nullptr, 0, nullptr, nullptr, 0, nullptr, nullptr, 0,
                  d_b_gated_h, NQ * D);
            postnorm_add_rmsnorm_to_f16_rows_launch(
                resid, d_b_o, ly.pan, ly.fn, other, d_b_act_h, T, E,
                1e-8f, eps, stream);
            gemm4(ly.wfg, d_b_fg, FF,
                  ly.wfu, d_b_fu, FF,
                  nullptr, nullptr, 0, nullptr, nullptr, 0,
                  d_b_act_h, E);
            swiglu_f32_to_f16_launch(d_b_fg, d_b_fu, d_b_ff_h, T * FF, stream);
            gemm4(ly.wfd, d_b_o, E,
                  nullptr, nullptr, 0, nullptr, nullptr, 0, nullptr, nullptr, 0,
                  d_b_ff_h, FF);
            const float* next_gamma = (l == L - 1) ? output_norm : layers[l + 1].an;
            postnorm_add_rmsnorm_to_f16_rows_launch(
                other, d_b_o, ly.pfn, next_gamma, resid, d_b_act_h, T, E,
                1e-8f, eps, stream);
        }
        quantize_q8_1_f16_rows_launch(d_b_act_h, d_b_xq, d_b_xd, d_b_xsum, T, E, stream);
        if (T <= 4) {
            gemm_q4k_f32_q8_tr_launch(
                w_out, d_b_logits, V,
                nullptr, nullptr, 0, nullptr, nullptr, 0, nullptr, nullptr, 0,
                d_b_xq, d_b_xd, T, E, stream);
        } else {
            gemm_q4k_f32_q8_batched_launch(
                w_out, d_b_logits, V,
                nullptr, nullptr, 0, nullptr, nullptr, 0, nullptr, nullptr, 0,
                d_b_xq, d_b_xd, d_b_xsum, T, E, stream);
        }
        finalize_logits_launch(d_b_logits, T * V, g.logit_scale, g.logit_softcap, stream);
        // Inputs stay alive in run_multi until the batch sampler waits on this stream.
        return true;
    }

    void note_kv_token(int token, int pos) {
        if (pos < int(kv_ids.size())) kv_ids[size_t(pos)] = token;
        else {
            if (int(kv_ids.size()) < pos) kv_ids.resize(size_t(pos) + 1, -1);
            kv_ids.push_back(token);
        }
        if (kv_len < pos + 1) kv_len = pos + 1;
    }

    void note_kv_tokens(const int* tokens, int T, int pos0) {
        for (int t = 0; t < T; ++t) note_kv_token(tokens[t], pos0 + t);
    }

    bool batch_argmax(int T, std::vector<int>& ids) {
        if (T <= 0 || T > kMaxVerify) return false;
        argmax_rows_f32_launch(d_b_logits, T, V, d_topk_ids, d_topk_vals, stream);
        ids.resize(size_t(T));
        CK(cudaMemcpyAsync(ids.data(), d_topk_ids, size_t(T) * sizeof(int),
                           cudaMemcpyDeviceToHost, stream));
        CK(cudaStreamSynchronize(stream));
        return true;
    }

    void bench_kernels() {
        int ctl[2] = {1, 5};
        CK(cudaMemcpy(d_ctl, ctl, sizeof(ctl), cudaMemcpyHostToDevice));
        CK(cudaMemset(d_embed, 0x3F, size_t(E) * sizeof(float)));
        quantize_q8_1_f32_launch(d_embed, d_xq, d_xd, E, stream);
        CK(cudaStreamSynchronize(stream));
        cudaEvent_t e0, e1;
        CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
        auto bench = [&](const char* name, int iters, auto fn) {
            for (int i = 0; i < 5; ++i) fn();
            CK(cudaStreamSynchronize(stream));
            CK(cudaEventRecord(e0, stream));
            for (int i = 0; i < iters; ++i) fn();
            CK(cudaEventRecord(e1, stream));
            CK(cudaEventSynchronize(e1));
            float ms = 0.0f; CK(cudaEventElapsedTime(&ms, e0, e1));
            std::printf("BENCH %-24s %8.2f us\n", name, ms * 1000.0f / iters);
        };
        const Layer& l0 = layers[0];
        const int cap = kcap[0];
        bench("gemv QKV+gate", 50, [&]() {
            gemv_q4k_f32_q8_multi_launch(l0.wq, d_q, NQ * D, l0.wk, d_k, NKV * D,
                                         l0.wv, d_v, NKV * D, l0.wgate, d_gate, NQ * D,
                                         d_xq, d_xd, E, stream);
        });
        bench("kv_norm_rope_append", 100, [&]() {
            kv_norm_rope_append_i8_launch(d_k, d_v, l0.kn, d_cos, d_sin, d_ctl + 1,
                                          1, g.rope_dim, 1, NKV, D, cap, eps,
                                          kcache[0], vcache[0], kscale[0], vscale[0], stream);
        });
        bench("attn_decode_gated p5", 100, [&]() {
            attn_decode_gated_i8_launch(d_q, d_gate, l0.qn, d_cos, d_sin,
                                        kcache[0], vcache[0], kscale[0], vscale[0],
                                        d_xq, d_xd, d_ctl + 1, 1, g.rope_dim,
                                        NQ, NKV, D, cap, 1, local_window, attn_scale, eps, stream);
        });
        bench("gemv Wo", 100, [&]() {
            gemv_q4k_f32_q8_launch(l0.wo, d_xq, d_xd, d_o, E, NQ * D, stream);
        });
        bench("postnorm attn", 100, [&]() {
            postnorm_add_rmsnorm_quant_launch(d_resid_a, d_o, l0.pan, l0.fn,
                                              d_ffn_inp, nullptr, d_xq, d_xd,
                                              E, 1e-8f, eps, stream);
        });
        bench("gemv FFN gate+up", 50, [&]() {
            gemv_q4k_f32_q8_multi_launch(l0.wfg, d_fg, FF, l0.wfu, d_fu, FF,
                                         nullptr, nullptr, 0, nullptr, nullptr, 0,
                                         d_xq, d_xd, E, stream);
        });
        bench("swiglu_quant", 100, [&]() {
            swiglu_quant_f32_launch(d_fg, d_fu, d_fa, d_xq, d_xd, FF, stream);
        });
        bench("gemv down", 50, [&]() {
            gemv_q4k_f32_q8_launch(l0.wfd, d_xq, d_xd, d_fo, E, FF, stream);
        });
        bench("postnorm ffn", 100, [&]() {
            postnorm_add_rmsnorm_quant_launch(d_ffn_inp, d_fo, l0.pfn, layers[1].an,
                                              d_resid_b, nullptr, d_xq, d_xd,
                                              E, 1e-8f, eps, stream);
        });
        bench("gemv output", 20, [&]() {
            gemv_q4k_f32_q8_launch(w_out, d_xq, d_xd, d_logits, V, E, stream);
        });
        bench("finalize", 100, [&]() {
            finalize_logits_launch(d_logits, V, g.logit_scale, g.logit_softcap, stream);
        });
        bench("argmax", 100, [&]() {
            argmax_f32_launch(d_logits, V, d_sample_id, d_sample_val, d_argmax_scratch, 256, stream);
        });
        // Long-context attention cost.
        int longpos = 2047;
        if (longpos < ctx) {
            CK(cudaMemcpyAsync(d_ctl + 1, &longpos, sizeof(int), cudaMemcpyHostToDevice, stream));
            CK(cudaStreamSynchronize(stream));
            bench("attn_decode_gated p2047", 30, [&]() {
                attn_decode_gated_i8_launch(d_q, d_gate, l0.qn, d_cos, d_sin,
                                            kcache[0], vcache[0], kscale[0], vscale[0],
                                            d_xq, d_xd, d_ctl + 1, 1, g.rope_dim,
                                            NQ, NKV, D, cap, 1, local_window, attn_scale, eps, stream);
            });
        }
        CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
        std::fflush(stdout);
    }

    bool forward_launch(int token, int position) {
        if (position < 0 || position >= ctx) {
            std::fprintf(stderr, "context overflow pos=%d ctx=%d\n", position, ctx);
            return false;
        }
        h_ctl_pinned[0] = token;
        h_ctl_pinned[1] = position;
        CK(cudaMemcpyAsync(d_ctl, h_ctl_pinned, 2 * sizeof(int),
                           cudaMemcpyHostToDevice, stream));
        if (graph_exec) {
            CK(cudaGraphLaunch(graph_exec, stream));
        } else {
            forward_kernels();
        }
        note_kv_token(token, position);
        logits_pos = position;
        return true;
    }

    bool forward_launch_slot(int slot, int token, int position) {
        if (slot < 0 || slot >= num_slots) return false;
        if (position < 0 || position >= slot_ctx) {
            std::fprintf(stderr, "slot context overflow slot=%d pos=%d slot_ctx=%d\n",
                         slot, position, slot_ctx);
            return false;
        }
        h_ctl_pinned[0] = token;
        h_ctl_pinned[1] = position;
        CK(cudaMemcpyAsync(d_ctl, h_ctl_pinned, 2 * sizeof(int),
                           cudaMemcpyHostToDevice, stream));
        cudaGraphExec_t ge = (slot < int(graph_exec_slots.size())) ? graph_exec_slots[size_t(slot)] : nullptr;
        if (ge) {
            CK(cudaGraphLaunch(ge, stream));
        } else {
            active_kv_slot = slot;
            forward_kernels();
            active_kv_slot = 0;
        }
        return true;
    }

    bool sync_logits() {
        CK(cudaMemcpyAsync(hlog.data(), d_logits, size_t(V) * sizeof(float),
                           cudaMemcpyDeviceToHost, stream));
        CK(cudaStreamSynchronize(stream));
        return true;
    }

    bool forward(int token, int position) {
        if (!forward_launch(token, position)) return false;
        return sync_logits();
    }

    void truncate_kv(int len) {
        if (len < 0) len = 0;
        kv_len = len;
        kv_ids.resize(size_t(len));
        if (logits_pos >= len) logits_pos = -1;
    }

    // Copies the greedy token id already produced by the preceding forward graph
    // launch or prefill_batch(compute_last=true) step: a single 4-byte D2H copy.
    int sample_greedy_gpu_after_launch() {
        CK(cudaMemcpyAsync(h_sample_pinned, d_sample_id, sizeof(int),
                           cudaMemcpyDeviceToHost, stream));
        CK(cudaStreamSynchronize(stream));
        return *h_sample_pinned;
    }

    int sample_greedy_gpu() {
        argmax_f32_launch(d_logits, V, d_sample_id, d_sample_val, d_argmax_scratch, 256, stream);
        return sample_greedy_gpu_after_launch();
    }

    void topk_gpu(int k, std::vector<int>& ids, std::vector<float>& vals) {
        ids.resize(size_t(k)); vals.resize(size_t(k));
        topk_f32_launch(d_logits, V, k, d_topk_ids, d_topk_vals, stream);
        CK(cudaMemcpyAsync(ids.data(), d_topk_ids, size_t(k) * sizeof(int),
                           cudaMemcpyDeviceToHost, stream));
        CK(cudaMemcpyAsync(vals.data(), d_topk_vals, size_t(k) * sizeof(float),
                           cudaMemcpyDeviceToHost, stream));
        CK(cudaStreamSynchronize(stream));
    }

    int argmax() const {
        int best = 0;
        for (int i = 1; i < V; ++i) if (hlog[i] > hlog[best]) best = i;
        return best;
    }
};

static std::vector<int> parse_ids(const std::string& s) {
    std::vector<int> ids;
    const char* p = s.c_str();
    while (*p) {
        while (*p && !(*p >= '0' && *p <= '9') && *p != '-') ++p;
        if (!*p) break;
        char* endp = nullptr;
        long v = std::strtol(p, &endp, 10);
        if (endp == p) break;
        ids.push_back(int(v));
        p = endp;
    }
    return ids;
}

// -----------------------------------------------------------------------------
// Minimal HTTP / OpenAI-compatible server
// -----------------------------------------------------------------------------
static bool send_all(int fd, const char* p, size_t n) {
    while (n > 0) {
        ssize_t k = ::send(fd, p, n, MSG_NOSIGNAL);
        if (k <= 0) return false;
        p += k; n -= size_t(k);
    }
    return true;
}

static const char* status_text(int code) {
    switch (code) {
        case 200: return "OK";
        case 400: return "Bad Request";
        case 404: return "Not Found";
        case 500: return "Internal Server Error";
        default: return "OK";
    }
}

static void http_respond(int fd, int code, const std::string& body,
                         const std::string& ctype = "application/json") {
    std::string h = "HTTP/1.1 " + std::to_string(code) + " " + status_text(code) + "\r\n";
    h += "Content-Type: " + ctype + "\r\n";
    h += "Content-Length: " + std::to_string(body.size()) + "\r\n";
    h += "Connection: close\r\n\r\n";
    send_all(fd, h.data(), h.size());
    send_all(fd, body.data(), body.size());
}

static void http_error(int fd, int code, const std::string& msg) {
    std::string body = std::string("{\"error\":{\"message\":\"") + json_escape(msg) +
                       "\",\"type\":\"invalid_request_error\"}}";
    http_respond(fd, code, body);
}

struct HttpRequest {
    std::string method, path, body;
};

static bool read_http(int fd, HttpRequest& req) {
    std::string buf;
    char tmp[4096];
    size_t hdr_end = std::string::npos;
    while (hdr_end == std::string::npos) {
        ssize_t k = ::recv(fd, tmp, sizeof(tmp), 0);
        if (k <= 0) return false;
        buf.append(tmp, size_t(k));
        hdr_end = buf.find("\r\n\r\n");
        if (buf.size() > (1u << 20) && hdr_end == std::string::npos) return false;
    }
    const std::string head = buf.substr(0, hdr_end);
    size_t line_end = head.find("\r\n");
    std::string first = line_end == std::string::npos ? head : head.substr(0, line_end);
    {
        size_t a = first.find(' '), b = first.find(' ', a + 1);
        if (a == std::string::npos) return false;
        req.method = first.substr(0, a);
        req.path = b == std::string::npos ? first.substr(a + 1) : first.substr(a + 1, b - a - 1);
    }
    size_t q = req.path.find('?');
    if (q != std::string::npos) req.path.resize(q);

    size_t content_len = 0;
    size_t pos = line_end == std::string::npos ? head.size() : line_end + 2;
    while (pos < head.size()) {
        size_t e = head.find("\r\n", pos);
        std::string line = head.substr(pos, e == std::string::npos ? std::string::npos : e - pos);
        if (line.size() > 15) {
            std::string key = line.substr(0, line.find(':'));
            for (char& c : key) c = char(std::tolower((unsigned char)c));
            if (key == "content-length") {
                content_len = size_t(std::strtoull(line.c_str() + line.find(':') + 1, nullptr, 10));
            }
        }
        if (e == std::string::npos) break;
        pos = e + 2;
    }
    buf.erase(0, hdr_end + 4);
    while (buf.size() < content_len) {
        ssize_t k = ::recv(fd, tmp, sizeof(tmp), 0);
        if (k <= 0) break;
        buf.append(tmp, size_t(k));
    }
    if (content_len > 0) buf.resize(std::min(buf.size(), content_len));
    req.body = std::move(buf);
    return true;
}

struct GenParams {
    int max_tokens = 64;
    float temperature = 1.0f;
    float top_p = 1.0f;
    int top_k = 64;
    uint64_t seed = 0;
    bool has_seed = false;
    std::vector<std::string> stops;
};

struct GenOut {
    std::vector<int> ids;
    std::string text;
    std::string finish = "length";
    bool ok = true;
    std::string error;
};

static bool ends_with(const std::string& s, const std::string& suf) {
    return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
}

static int sample_token(const std::vector<float>& logits, const GenParams& gp,
                        std::mt19937_64& rng) {
    const int V = int(logits.size());
    if (gp.temperature <= 0.0f) {
        int best = 0;
        for (int i = 1; i < V; ++i) if (logits[i] > logits[best]) best = i;
        return best;
    }
    std::vector<std::pair<float, int>> c;
    c.reserve(size_t(V));
    for (int i = 0; i < V; ++i) c.emplace_back(logits[i], i);
    int k = (gp.top_k > 0 && gp.top_k < V) ? gp.top_k : V;
    auto cmp = [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    };
    if (k < V) {
        std::nth_element(c.begin(), c.begin() + k, c.end(), cmp);
        c.resize(size_t(k));
    }
    std::sort(c.begin(), c.end(), cmp);

    std::vector<double> probs(k);
    const double inv_t = 1.0 / double(gp.temperature);
    const double mx = double(c[0].first);
    double sum = 0.0;
    for (int i = 0; i < k; ++i) {
        probs[i] = std::exp((double(c[i].first) - mx) * inv_t);
        sum += probs[i];
    }
    int cut = k;
    if (gp.top_p > 0.0f && gp.top_p < 1.0f) {
        double cum = 0.0;
        for (int i = 0; i < k; ++i) {
            cum += probs[i] / sum;
            if (cum >= double(gp.top_p)) { cut = i + 1; break; }
        }
    }
    double sum2 = 0.0;
    for (int i = 0; i < cut; ++i) sum2 += probs[i];
    std::uniform_real_distribution<double> dist(0.0, sum2);
    double r = dist(rng);
    double acc = 0.0;
    for (int i = 0; i < cut; ++i) {
        acc += probs[i];
        if (r <= acc) return c[i].second;
    }
    return c[cut - 1].second;
}

static int sample_rank(const RankedToken* rank, int k, const GenParams& gp, std::mt19937_64& rng) {
    if (gp.temperature <= 0.0f) return rank[0].id;
    std::vector<double> probs(static_cast<size_t>(k));
    const double inv_t = 1.0 / double(gp.temperature);
    const double mx = double(rank[0].value);
    double sum = 0.0;
    for (int i = 0; i < k; ++i) {
        probs[size_t(i)] = std::exp((double(rank[i].value) - mx) * inv_t);
        sum += probs[size_t(i)];
    }
    int cut = k;
    if (gp.top_p > 0.0f && gp.top_p < 1.0f) {
        double cum = 0.0;
        for (int i = 0; i < k; ++i) {
            cum += probs[size_t(i)] / sum;
            if (cum >= double(gp.top_p)) { cut = i + 1; break; }
        }
    }
    double sum2 = 0.0;
    for (int i = 0; i < cut; ++i) sum2 += probs[size_t(i)];
    std::uniform_real_distribution<double> dist(0.0, sum2);
    double rr = dist(rng);
    double acc = 0.0;
    for (int i = 0; i < cut; ++i) {
        acc += probs[size_t(i)];
        if (rr <= acc) return rank[i].id;
    }
    return rank[std::max(0, cut - 1)].id;
}

static int sample_token_gpu_from(Runner& r, const float* logits_dev,
                                 const GenParams& gp, std::mt19937_64& rng) {
    if (gp.temperature <= 0.0f) {
        argmax_f32_launch(logits_dev, r.V, r.d_sample_id, r.d_sample_val,
                          r.d_argmax_scratch, 256, r.stream);
        int id = 0;
        CK(cudaMemcpyAsync(&id, r.d_sample_id, sizeof(int),
                           cudaMemcpyDeviceToHost, r.stream));
        CK(cudaStreamSynchronize(r.stream));
        return id;
    }
    const int V = r.V;
    const int k = (gp.top_k > 0 && gp.top_k < V) ? gp.top_k : V;
    if (k > 256 || k >= V) {
        CK(cudaMemcpyAsync(r.hlog.data(), logits_dev, size_t(V) * sizeof(float),
                           cudaMemcpyDeviceToHost, r.stream));
        CK(cudaStreamSynchronize(r.stream));
        return sample_token(r.hlog, gp, rng);
    }
    if (r.rank_rows(logits_dev, 1, k)) return sample_rank(r.host_rank, k, gp, rng);
    std::vector<int> ids(static_cast<size_t>(k), 0);
    std::vector<float> vals(static_cast<size_t>(k), 0.0f);
    topk_f32_launch(logits_dev, V, k, r.d_topk_ids, r.d_topk_vals, r.stream);
    CK(cudaMemcpyAsync(ids.data(), r.d_topk_ids, size_t(k) * sizeof(int),
                       cudaMemcpyDeviceToHost, r.stream));
    CK(cudaMemcpyAsync(vals.data(), r.d_topk_vals, size_t(k) * sizeof(float),
                       cudaMemcpyDeviceToHost, r.stream));
    CK(cudaStreamSynchronize(r.stream));

    RankedToken fallback[256];
    for (int i = 0; i < k; ++i) fallback[i] = {vals[i], ids[i]};
    return sample_rank(fallback, k, gp, rng);
}

static int sample_token_gpu(Runner& r, const GenParams& gp, std::mt19937_64& rng) {
    if (gp.temperature <= 0.0f) return r.sample_greedy_gpu_after_launch();
    return sample_token_gpu_from(r, r.d_logits, gp, rng);
}

static GenOut run_generation(Runner& r, const std::vector<int>& prompt,
                             const GenParams& gp,
                             const std::function<void(const std::string&)>& on_piece,
                             bool special_pieces = false) {
    GenOut out;
    // Prefix KV cache: reuse the longest matching prefix currently in KV.
    int lcp = 0;
    {
        const int lim = std::min(int(prompt.size()), r.kv_len);
        while (lcp < lim && r.kv_ids[size_t(lcp)] == prompt[size_t(lcp)]) ++lcp;
        // Local sliding-window layers only retain the last window when the
        // cached sequence exceeded local_cap; in that case only a full-prefix
        // continuation (lcp == kv_len) has coherent local KV.
        if (r.kv_len > r.local_cap && lcp != r.kv_len) lcp = 0;
    }
    r.truncate_kv(lcp);
    int pos = lcp;
    {
        int i = lcp;
        while (i < int(prompt.size())) {
            if (pos >= r.ctx) { out.ok = false; out.error = "prompt exceeds context"; return out; }
            const int rem = int(prompt.size()) - i;
            const int T = std::min(std::min(Runner::kMaxBatch, r.prefill_chunk), rem);
            if (T == 1) {
                const int tok = prompt[size_t(i)];
                const bool last = (i + 1 == int(prompt.size()));
                if (!r.prefill_batch(&tok, 1, pos, last)) {
                    out.ok = false; out.error = "prefill failed"; return out;
                }
                r.note_kv_token(tok, pos);
                ++pos;
                ++i;
                r.logits_pos = last ? (pos - 1) : -1;
                continue;
            }
            if (pos + T > r.ctx) { out.ok = false; out.error = "prompt exceeds context"; return out; }
            const bool last = (i + T == int(prompt.size()));
            if (!r.prefill_batch(&prompt[size_t(i)], T, pos, last)) {
                out.ok = false; out.error = "prefill failed"; return out;
            }
            r.note_kv_tokens(&prompt[size_t(i)], T, pos);
            pos += T;
            i += T;
            r.logits_pos = last ? (pos - 1) : -1;
        }
    }
    if (lcp == int(prompt.size()) && pos > 0 && r.logits_pos != pos - 1) {
        // Entire prompt was cached but logits correspond to a later position
        // (possible when the cached sequence was longer but <= local_cap).
        if (!r.forward_launch(prompt.back(), pos - 1)) { out.ok = false; out.error = "forward failed"; return out; }
    }
    std::mt19937_64 rng(gp.has_seed ? gp.seed : (uint64_t(std::random_device{}()) << 32) ^ uint64_t(std::time(nullptr)));
    int budget = std::min(gp.max_tokens, r.ctx - pos);
    auto emit_token = [&](int tok) -> bool {
        if (tok == r.g.tok_eos || tok == r.g.tok_eot) { out.finish = "stop"; return false; }
        out.ids.push_back(tok);
        const std::string piece = r.tok->decode_token(tok, special_pieces);
        std::string candidate = out.text + piece;
        bool stop_hit = false;
        size_t cut = candidate.size();
        for (const std::string& s : gp.stops) {
            if (!s.empty() && ends_with(candidate, s)) {
                stop_hit = true;
                cut = candidate.size() - s.size();
                break;
            }
        }
        if (stop_hit) {
            if (cut > out.text.size() && on_piece) on_piece(candidate.substr(out.text.size(), cut - out.text.size()));
            out.text = candidate.substr(0, cut);
            out.finish = "stop";
            return false;
        }
        if (!piece.empty()) {
            out.text += piece;
            if (on_piece) on_piece(piece);
        }
        if (int(out.ids.size()) >= budget) { out.finish = "length"; return false; }
        return true;
    };
    if (budget <= 0) { out.finish = "length"; return out; }

    if (gp.temperature > 0.0f || r.spec_lookahead <= 0) {
        for (int i = 0; i < budget; ++i) {
            const int tok = sample_token_gpu(r, gp, rng);
            if (!emit_token(tok)) break;
            if (pos >= r.ctx) { out.finish = "length"; break; }
            if (!r.forward_launch(tok, pos++)) { out.finish = "length"; break; }
        }
        return out;
    }

    // Greedy prompt-lookup / n-gram speculative decoding. Verification uses
    // the batched Q8 DP4A path for T <= kMaxVerify.
    std::vector<int> seq = prompt;
    std::vector<int> D(Runner::kMaxVerify);
    int pending = -1;
    int cooldown = 0;
    int fail_streak = 0;
    while (true) {
        if (int(out.ids.size()) >= budget) { out.finish = "length"; break; }
        const int tok0 = (pending >= 0) ? pending : r.sample_greedy_gpu_after_launch();
        pending = -1;
        if (!emit_token(tok0)) break;
        seq.push_back(tok0);

        int K = 0;
        const int remaining = budget - int(out.ids.size());
        int maxk = std::min({r.spec_lookahead, Runner::kMaxVerify - 1, remaining});
        if (cooldown > 0) { --cooldown; maxk = 0; }
        if (maxk > 0 && int(seq.size()) > 2) {
            const int S = int(seq.size());
            const int Lmax = std::min(8, S - 1);
            for (int L = Lmax; L >= r.spec_min_ngram && K == 0; --L) {
                const int s = S - L;
                for (int p = s - 1; p >= 0; --p) {
                    bool ok = true;
                    for (int j = 0; j < L; ++j) {
                        if (seq[size_t(p + j)] != seq[size_t(s + j)]) { ok = false; break; }
                    }
                    if (!ok) continue;
                    const int avail = S - (p + L);
                    const int cnt = std::min(maxk, avail);
                    if (cnt <= 0) continue;
                    for (int j = 0; j < cnt; ++j) D[size_t(1 + j)] = seq[size_t(p + L + j)];
                    K = cnt;
                    break;
                }
            }
        }

        if (K <= 0) {
            if (!r.forward_launch(tok0, pos++)) { out.finish = "length"; break; }
            continue;
        }

        D[0] = tok0;
        const int T = K + 1;
        const int old_pos = pos;
        if (!r.prefill_batch(D.data(), T, old_pos, false, true)) {
            out.finish = "length";
            break;
        }
        r.logits_pos = -1;
        std::vector<int> am;
        r.batch_argmax(T, am);
        int jacc = 0;
        while (jacc < K && am[size_t(jacc)] == D[size_t(jacc + 1)]) ++jacc;

        bool stopped = false;
        int committed = 1; // D[0] = tok0 already emitted
        for (int i = 1; i <= jacc; ++i) {
            const size_t s0 = out.ids.size();
            const bool cont = emit_token(D[size_t(i)]);
            if (out.ids.size() > s0) ++committed;
            if (!cont) { stopped = true; break; }
        }
        if (stopped) {
            r.note_kv_tokens(D.data(), committed, old_pos);
            pos = old_pos + committed;
            break;
        }
        r.note_kv_tokens(D.data(), committed, old_pos);
        pos = old_pos + committed;
        for (int i = 1; i < committed; ++i) seq.push_back(D[size_t(i)]);
        pending = am[size_t(jacc)];
        if (jacc == 0) {
            if (++fail_streak >= 2) { cooldown = 24; fail_streak = 0; }
        } else {
            fail_streak = 0;
        }
    }
    return out;
}

static std::string json_content_text(const Json* c) {
    if (!c) return "";
    if (c->type == Json::STR) return c->str;
    if (c->type == Json::ARR) {
        std::string s;
        for (const Json& part : c->arr) {
            if (part.type == Json::STR) { s += part.str; continue; }
            if (part.type != Json::OBJ) continue;
            const Json* t = part.get("type");
            const Json* txt = part.get("text");
            if (txt && txt->type == Json::STR) {
                // Accept text parts (and tolerate missing/unknown type).
                if (!t || t->str == "text" || t->str == "input_text" || t->str == "output_text") s += txt->str;
            }
        }
        return s;
    }
    return "";
}

static std::string build_chat_prompt(const Json& req, std::string& err) {
    const Json* msgs = req.get("messages");
    if (!msgs || msgs->type != Json::ARR || msgs->arr.empty()) {
        err = "messages must be a non-empty array";
        return "";
    }
    std::string effort = "xhigh";
    if (const Json* e = req.get("reasoning_effort")) {
        if (e->type == Json::STR) effort = e->str;
    }
    int effort_val = 512;
    if (effort == "low") effort_val = 8;
    else if (effort == "medium") effort_val = 32;
    else if (effort == "high") effort_val = 256;
    else if (effort == "xhigh") effort_val = 512;
    else { err = "unsupported reasoning_effort"; return ""; }

    size_t start = 0;
    std::string instructions;
    const Json* first = &msgs->arr[0];
    if (first->type == Json::OBJ) {
        const Json* role = first->get("role");
        if (role && role->type == Json::STR && (role->str == "system" || role->str == "developer")) {
            instructions = json_content_text(first->get("content"));
            start = 1;
        }
    }

    char date[32] = "2026-02-28";
    std::time_t now = std::time(nullptr);
    std::tm tmv{};
    localtime_r(&now, &tmv);
    std::strftime(date, sizeof(date), "%Y-%m-%d", &tmv);

    std::string sys;
    sys += "You are an open source large language model trained by Meta Superintelligence Labs\n\n";
    sys += "Knowledge cutoff: 2026-02-28.\n\n";
    sys += std::string("Current date: ") + date + ".";
    if (!instructions.empty()) {
        sys += "\n\n";
        sys += instructions;
    }
    // The template skips the reasoning-strength line if the user instructions already contain one.
    std::string low = instructions;
    for (char& ch : low) ch = char(std::tolower((unsigned char)ch));
    if (low.find("reasoning strength:") == std::string::npos) {
        sys += "\n\nReasoning strength: " + std::to_string(effort_val) + ".";
    }
    sys +=
        "\n\nUse the appropriate recipient for each message:\n\n"
        "- \"self\": private reasoning and tool planning.\n"
        "- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n"
        "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n"
        "# Valid recipients: \"self\", \"commentary\", \"user\".";

    std::string prompt = "<|start|>system<|message|>" + sys + "<|eot|>";
    for (size_t i = start; i < msgs->arr.size(); ++i) {
        const Json& m = msgs->arr[i];
        if (m.type != Json::OBJ) continue;
        const Json* role = m.get("role");
        if (!role || role->type != Json::STR) continue;
        const std::string body = json_content_text(m.get("content"));
        if (role->str == "user") {
            prompt += "<|start|>user<|message|>" + body + "<|eot|>";
        } else if (role->str == "assistant") {
            if (body.empty()) continue;
            std::string recipient = "user";
            if (const Json* rec = m.get("recipient")) if (rec->type == Json::STR) recipient = rec->str;
            prompt += "<|start|>assistant to=" + recipient + "<|message|>" + body + "<|eot|>";
        } else if (role->str == "system" || role->str == "developer") {
            prompt += "<|start|>" + role->str + "<|message|>" + body + "<|eot|>";
        } else if (role->str == "tool") {
            std::string name = "tool";
            if (const Json* n = m.get("name")) if (n->type == Json::STR) name = n->str;
            prompt += "<|start|>tool " + name + "<|message|><tool_output name=\"" + name + "\">\n" + body + "\n</tool_output><|eot|>";
        }
    }
    prompt += "<|start|>assistant";
    return prompt;
}

static void extract_chat(const Runner& r, const GenOut& g, std::string& content, std::string& reasoning) {
    std::string full = "<|start|>assistant";
    for (int id : g.ids) full += r.tok->decode_token(id, true);

    const std::string marker = "<|start|>assistant to=";
    size_t pos = 0;
    bool found_user = false;
    content.clear(); reasoning.clear();
    while (true) {
        size_t st = full.find(marker, pos);
        if (st == std::string::npos) break;
        size_t msg = full.find("<|message|>", st + marker.size());
        if (msg == std::string::npos) break;
        std::string recipient = full.substr(st + marker.size(), msg - (st + marker.size()));
        size_t b0 = msg + 11;
        size_t e = full.find("<|eom|>", b0);
        size_t e2 = full.find("<|eot|>", b0);
        if (e == std::string::npos || (e2 != std::string::npos && e2 < e)) e = e2;
        size_t e3 = full.find("<|start|>", b0);
        if (e3 != std::string::npos && (e == std::string::npos || e3 < e)) e = e3;
        if (e == std::string::npos) e = full.size();
        std::string body = full.substr(b0, e - b0);
        if (recipient == "self") reasoning = body;
        else if (recipient == "user") { content = body; found_user = true; }
        pos = e;
    }
    if (!found_user) {
        if (!reasoning.empty()) {
            // Generation was cut off before the final recipient turn; do not leak
            // reasoning text into `content`.
            content.clear();
        } else {
            // No recipient marker at all: fall back to the visible generated text.
            content.clear();
            for (int id : g.ids) content += r.tok->decode_token(id, false);
        }
    }
}

// Incremental chat output parser: scans accumulated token text and yields
// deltas for reasoning_content (recipient=self) and content (recipient=user),
// holding back incomplete special-token markers.
struct ChatStreamState {
    std::string raw, emitted_r, emitted_c;
    bool any_header = false;

    void scan(std::vector<std::pair<std::string, std::string>>& out, bool final) {
        const std::string marker = "<|start|>assistant to=";
        const std::string full = "<|start|>assistant" + raw;
        std::string cur_r, cur_c;
        any_header = false;
        size_t pos = 0;
        while (true) {
            const size_t st = full.find(marker, pos);
            if (st == std::string::npos) break;
            const size_t msg = full.find("<|message|>", st + marker.size());
            if (msg == std::string::npos) break;
            any_header = true;
            const std::string recipient = full.substr(st + marker.size(), msg - (st + marker.size()));
            const size_t b0 = msg + 11;
            const char* terms[3] = {"<|eom|>", "<|eot|>", "<|start|>"};
            size_t e = std::string::npos;
            for (const char* t : terms) {
                const size_t p = full.find(t, b0);
                if (p != std::string::npos && (e == std::string::npos || p < e)) e = p;
            }
            bool terminated = (e != std::string::npos);
            if (!terminated && !final) {
                size_t safe = full.size() - b0;
                const size_t lt = full.rfind('<');
                if (lt != std::string::npos && lt >= b0) {
                    const std::string suff = full.substr(lt);
                    for (const char* t : terms) {
                        const std::string m(t);
                        if (suff.size() < m.size() && m.compare(0, suff.size(), suff) == 0) {
                            safe = lt - b0;
                            break;
                        }
                    }
                }
                e = b0 + safe;
            } else if (!terminated && final) {
                e = full.size();
            }
            const std::string body = full.substr(b0, e - b0);
            if (recipient == "self") cur_r += body;
            else if (recipient == "user") cur_c += body;
            if (!terminated) break;
            pos = e;
        }
        if (cur_r.size() > emitted_r.size()) {
            out.emplace_back("reasoning_content", cur_r.substr(emitted_r.size()));
            emitted_r = cur_r;
        }
        if (cur_c.size() > emitted_c.size()) {
            out.emplace_back("content", cur_c.substr(emitted_c.size()));
            emitted_c = cur_c;
        }
    }

    void feed(const std::string& piece, std::vector<std::pair<std::string, std::string>>& out) {
        raw += piece;
        scan(out, false);
    }

    void finish(const std::string& fallback_text,
                std::vector<std::pair<std::string, std::string>>& out) {
        scan(out, true);
        if (!any_header && !fallback_text.empty()) {
            if (emitted_c.empty()) {
                out.emplace_back("content", fallback_text);
                emitted_c = fallback_text;
            }
        }
    }
};

static GenParams parse_gen_params(const Json& req, int remaining) {
    GenParams gp;
    if (const Json* v = req.get("max_tokens")) if (v->type == Json::NUM) gp.max_tokens = int(v->num);
    if (const Json* v = req.get("max_completion_tokens")) if (v->type == Json::NUM) gp.max_tokens = int(v->num);
    if (const Json* v = req.get("temperature")) if (v->type == Json::NUM) gp.temperature = float(v->num);
    if (const Json* v = req.get("top_p")) if (v->type == Json::NUM) gp.top_p = float(v->num);
    if (const Json* v = req.get("top_k")) if (v->type == Json::NUM) gp.top_k = int(v->num);
    if (const Json* v = req.get("seed")) if (v->type == Json::NUM) { gp.seed = uint64_t(int64_t(v->num)); gp.has_seed = true; }
    if (const Json* v = req.get("stop")) {
        if (v->type == Json::STR) gp.stops.push_back(v->str);
        else if (v->type == Json::ARR) for (const Json& s : v->arr) if (s.type == Json::STR) gp.stops.push_back(s.str);
    }
    gp.max_tokens = std::max(0, std::min(gp.max_tokens, remaining));
    if (gp.temperature < 0.0f) gp.temperature = 0.0f;
    if (gp.top_p <= 0.0f || gp.top_p > 1.0f) gp.top_p = 1.0f;
    return gp;
}

// -----------------------------------------------------------------------------
// Concurrent request queue + continuous-batching engine.
// HTTP worker threads parse requests, enqueue ClientJobs, and drain per-request
// output queues. One engine thread exclusively owns all Runner/CUDA state.
// -----------------------------------------------------------------------------
static std::mutex g_log_mu;

struct ClientJob {
    std::vector<int> prompt;
    GenParams gp;
    bool special_pieces = false;
    bool stream = false;

    std::mutex mu;
    std::condition_variable cv;
    std::vector<std::string> pieces;
    bool done = false;
    bool cancelled = false;
    GenOut out;

    void push_piece(const std::string& p) {
        if (!stream || p.empty()) return;
        std::lock_guard<std::mutex> lk(mu);
        if (cancelled) return;
        pieces.push_back(p);
        cv.notify_all();
    }
    void cancel() {
        std::lock_guard<std::mutex> lk(mu);
        cancelled = true;
        cv.notify_all();
    }
    bool is_cancelled() {
        std::lock_guard<std::mutex> lk(mu);
        return cancelled;
    }
    void finish(GenOut o) {
        std::lock_guard<std::mutex> lk(mu);
        out = std::move(o);
        done = true;
        cv.notify_all();
    }
};

struct Engine {
    struct Slot {
        enum State { IDLE, PREFILL, DECODE } state = IDLE;
        std::shared_ptr<ClientJob> job;
        std::vector<int> prompt;
        uint64_t last_use = 0;
        int prefill_i = 0;
        int depth = 1, cooldown = 0, verified = 0, accepted = 0;
        int pos = 0;
        int pending_tok = -1;
        int pending_pos = 0;
        int budget = 0;
        int logits_pos = -1;
        std::vector<int> kv_ids;
        int kv_len = 0;
        GenOut out;
        std::mt19937_64 rng;
    };

    Runner& r;
    int max_seqs;
    std::mutex q_mu;
    std::condition_variable q_cv;
    std::deque<std::shared_ptr<ClientJob>> pending;
    bool stop = false;
    std::vector<Slot> slots;
    std::thread worker;

    Engine(Runner& runner, int max_seqs_)
        : r(runner), max_seqs(std::max(1, max_seqs_)) {}

    void start() {
        worker = std::thread([this]() { run(); });
        worker.detach();
    }

    void submit(const std::shared_ptr<ClientJob>& job) {
        {
            std::lock_guard<std::mutex> lk(q_mu);
            pending.push_back(job);
        }
        q_cv.notify_one();
    }

    void run() {
        if (max_seqs <= 1) run_single();
        else run_multi();
    }

    void run_single() {
        for (;;) {
            std::shared_ptr<ClientJob> job;
            {
                std::unique_lock<std::mutex> lk(q_mu);
                while (pending.empty() && !stop) q_cv.wait(lk);
                if (pending.empty() && stop) break;
                job = pending.front();
                pending.pop_front();
            }
            if (job->is_cancelled()) {
                GenOut o;
                o.ok = false;
                o.error = "cancelled";
                job->finish(std::move(o));
                continue;
            }
            std::function<void(const std::string&)> cb;
            if (job->stream) cb = [job](const std::string& p) { job->push_piece(p); };
            GenOut out = run_generation(r, job->prompt, job->gp, cb, job->special_pieces);
            job->finish(std::move(out));
        }
    }

    static void note_kv(Slot& st, int token, int pos) {
        if (pos < int(st.kv_ids.size())) st.kv_ids[size_t(pos)] = token;
        else {
            if (int(st.kv_ids.size()) < pos) st.kv_ids.resize(size_t(pos) + 1, -1);
            st.kv_ids.push_back(token);
        }
        if (st.kv_len < pos + 1) st.kv_len = pos + 1;
    }

    void finish_slot(int si, const char* error = nullptr) {
        Slot& st = slots[size_t(si)];
        if (error) {
            st.out.ok = false;
            st.out.error = error;
        }
        if (st.verified)
            std::fprintf(stderr, "slot=%d spec accepted=%d proposed=%d\n", si, st.accepted, st.verified);
        if (st.job) st.job->finish(st.out);
        st.job.reset();
        st.prompt.clear();
        st.state = Slot::IDLE;
        st.pending_tok = -1;
    }

    bool emit_token_slot(Slot& st, int tok) {
        if (tok == r.g.tok_eos || tok == r.g.tok_eot) {
            st.out.finish = "stop";
            return false;
        }
        st.out.ids.push_back(tok);
        const std::string piece = r.tok->decode_token(tok, st.job->special_pieces);
        std::string candidate = st.out.text + piece;
        bool stop_hit = false;
        size_t cut = candidate.size();
        for (const std::string& s : st.job->gp.stops) {
            if (!s.empty() && ends_with(candidate, s)) {
                stop_hit = true;
                cut = candidate.size() - s.size();
                break;
            }
        }
        if (stop_hit) {
            if (cut > st.out.text.size()) {
                const std::string emit = candidate.substr(st.out.text.size(), cut - st.out.text.size());
                st.job->push_piece(emit);
            }
            st.out.text = candidate.substr(0, cut);
            st.out.finish = "stop";
            return false;
        }
        if (!piece.empty()) {
            st.out.text += piece;
            st.job->push_piece(piece);
        }
        if (int(st.out.ids.size()) >= st.budget) {
            st.out.finish = "length";
            return false;
        }
        return true;
    }

    int reusable_prefix(const Slot& st, const std::vector<int>& prompt) const {
        const int limit = std::min(int(prompt.size()), st.kv_len);
        int n = 0;
        while (n < limit && st.kv_ids[n] == prompt[n]) ++n;
        // Once the local ring wraps, a truncated prefix may need overwritten keys.
        if (st.kv_len > r.local_cap && n != st.kv_len) return 0;
        return n;
    }

    void prepare_slot(int si, const std::shared_ptr<ClientJob>& job, int lcp) {
        Slot& st = slots[size_t(si)];
        st.depth = std::min(2, r.spec_lookahead);
        st.cooldown = st.verified = st.accepted = 0;
        st.job = job;
        st.prompt = job->prompt;
        st.out = GenOut();
        st.rng.seed(job->gp.has_seed
                        ? job->gp.seed
                        : (uint64_t(std::random_device{}()) << 32) ^ uint64_t(std::time(nullptr)));
        const std::vector<int>& prompt = st.prompt;

        st.kv_len = lcp;
        st.kv_ids.resize(size_t(lcp));
        st.logits_pos = -1;
        st.budget = std::min(job->gp.max_tokens, r.slot_ctx - int(prompt.size()));
        if (st.budget < 0) st.budget = 0;

        if (lcp < int(prompt.size())) {
            st.prefill_i = lcp;
            st.pos = lcp;
            st.state = Slot::PREFILL;
        } else {
            // Entire prompt is already cached. Recompute logits for the last
            // prompt token by feeding it once more, then sample the first token.
            if (st.budget <= 0 || prompt.empty()) {
                st.out.finish = "length";
                finish_slot(si);
                return;
            }
            st.pending_tok = prompt.back();
            st.pending_pos = int(prompt.size()) - 1;
            st.pos = int(prompt.size());
            st.state = Slot::DECODE;
        }
    }

    void process_prefill_chunk(int si) {
        Slot& st = slots[size_t(si)];
        const std::vector<int>& prompt = st.prompt;
        const int N = int(prompt.size());
        const int rem = N - st.prefill_i;
        if (rem <= 0) {
            st.out.ok = false;
            st.out.error = "prefill state error";
            finish_slot(si);
            return;
        }
        const int T = std::min(std::min(Runner::kMaxBatch, r.prefill_chunk), rem);
        const int pos0 = st.prefill_i;
        const bool last = (pos0 + T == N);
        if (!r.prefill_batch(prompt.data() + size_t(pos0), T, pos0, last, false, si)) {
            st.out.ok = false;
            st.out.error = "prefill failed";
            finish_slot(si);
            return;
        }
        for (int t = 0; t < T; ++t) note_kv(st, prompt[size_t(pos0 + t)], pos0 + t);
        st.prefill_i += T;
        st.pos = st.prefill_i;
        st.logits_pos = last ? (pos0 + T - 1) : -1;
        if (!last) return;
        if (st.budget <= 0) {
            st.out.finish = "length";
            finish_slot(si);
            return;
        }
        const int tok = (st.job->gp.temperature <= 0.0f)
                            ? r.sample_greedy_gpu_after_launch()
                            : sample_token_gpu_from(r, r.d_logits, st.job->gp, st.rng);
        if (!emit_token_slot(st, tok)) {
            finish_slot(si);
            return;
        }
        st.pending_tok = tok;
        st.pending_pos = st.pos;
        st.state = Slot::DECODE;
    }

    // The pending input was already emitted (or is the final cached prompt token).
    // Draw from verifier rows only until the first mismatch, keeping the RNG in step.
    bool speculate(int si) {
        Slot& st = slots[si];
        const auto& gp = st.job->gp;
        const int pos = st.pending_pos;
        if (!r.slot_spec || st.depth <= 0 || pos != st.kv_len ||
            r.spec_min_ngram < 1 || r.spec_min_ngram > 8) return false;
        if (st.cooldown) { --st.cooldown; return false; }
        const bool greedy = gp.temperature <= 0;
        if (!greedy && (!r.rank_tiles || gp.top_k <= 0 || gp.top_k > 256 || gp.top_k >= r.V))
            return false;
        int limit = std::min({st.depth, Runner::kMaxVerify - 1,
                             st.budget - int(st.out.ids.size()) - 1, r.slot_ctx - pos - 1});
        // Preserve partial-prefix reuse when crossing the first local-cache wrap.
        if (pos <= r.local_cap) limit = std::min(limit, r.local_cap - pos - 1);
        if (limit < 1) return false;
        int draft[Runner::kMaxVerify] = {st.pending_tok};
        int k = 0;
        for (int len = std::min(8, pos); len >= r.spec_min_ngram && !k; --len) {
            for (int end = pos - 1; end >= len - 1; --end) {
                if (st.kv_ids[end] != draft[0]) continue;
                if (!std::equal(st.kv_ids.begin() + end - len + 1, st.kv_ids.begin() + end,
                                st.kv_ids.begin() + pos - len + 1)) continue;
                k = std::min(limit, pos - end);
                for (int j = 1; j <= k; ++j)
                    draft[j] = end + j == pos ? draft[0] : st.kv_ids[end + j];
                break;
            }
        }
        if (!k || !r.prefill_batch(draft, k + 1, pos, false, true, si)) return false;
        std::vector<int> ids;
        if (greedy) r.batch_argmax(k + 1, ids);
        else r.rank_rows(r.d_b_logits, k + 1, gp.top_k);
        st.verified += k;
        for (int j = 0; j <= k; ++j) {
            note_kv(st, draft[j], pos + j);
            st.logits_pos = pos + j;
            int next = greedy ? ids[j] : sample_rank(r.host_rank + j * gp.top_k, gp.top_k, gp, st.rng);
            if (j < k && next == draft[j + 1]) ++st.accepted;
            if (!emit_token_slot(st, next)) { finish_slot(si); return true; }
            if (j == k || next != draft[j + 1]) {
                st.pending_tok = next;
                st.pos = st.pending_pos = pos + j + 1;
                st.depth = j == k ? std::min(st.depth + 1, r.spec_lookahead) : std::max(1, j);
                if (!j) st.cooldown = 8;
                break;
            }
        }
        return true;
    }

    void run_multi() {
        slots.resize(size_t(max_seqs));
        int next_prefill = 0;
        uint64_t admission = 0;
        for (;;) {
            // Admit in FIFO order. Break cache ties by least recent use.
            for (int admitted = 0; admitted < max_seqs; ++admitted) {
                std::shared_ptr<ClientJob> job;
                {
                    std::lock_guard<std::mutex> lk(q_mu);
                    if (pending.empty()) break;
                    job = pending.front();
                }
                int best = -1, prefix = -1, empty = -1;
                for (int s = 0; s < max_seqs; ++s) {
                    if (slots[s].state != Slot::IDLE) continue;
                    int n = reusable_prefix(slots[s], job->prompt);
                    if (!slots[s].kv_len) empty = s;
                    if (best < 0 || n > prefix ||
                        (n == prefix && slots[s].last_use < slots[best].last_use)) {
                        best = s;
                        prefix = n;
                    }
                }
                if (best < 0) break;
                // A BOS token or common header alone should not evict an unrelated chat.
                // Preserve the prior conversation if more tokens would be lost than reused.
                if (empty >= 0 && slots[best].kv_len - prefix > prefix &&
                    prefix < int(job->prompt.size())) {
                    best = empty;
                    prefix = 0;
                }
                slots[best].last_use = ++admission;
                {
                    // Only this scheduler thread removes jobs. Producers append.
                    std::lock_guard<std::mutex> lk(q_mu);
                    pending.pop_front();
                }
                prepare_slot(best, job, prefix);
            }
            bool any = false;
            for (int s = 0; s < max_seqs; ++s) {
                Slot& st = slots[size_t(s)];
                if (st.state == Slot::IDLE) continue;
                if (st.job && st.job->is_cancelled()) {
                    finish_slot(s, "cancelled");
                    continue;
                }
                any = true;
            }
            if (!any) {
                std::unique_lock<std::mutex> lk(q_mu);
                q_cv.wait(lk, [&]() { return !pending.empty() || stop; });
                if (stop && pending.empty()) break;
                continue;
            }

            // Interleave one prefill chunk with a batched decode step over all
            // currently decoding sequences.
            int ps = -1;
            for (int i = 0; i < max_seqs; ++i) {
                int s = (next_prefill + i) % max_seqs;
                if (slots[s].state != Slot::PREFILL) continue;
                ps = s;
                next_prefill = (s + 1) % max_seqs;
                break;
            }
            if (ps >= 0) process_prefill_chunk(ps);

            std::vector<int> ids, toks, poss, idxs;
            for (int s = 0; s < max_seqs; ++s) {
                Slot& st = slots[size_t(s)];
                if (st.state != Slot::DECODE || !st.job) continue;
                if (st.job->is_cancelled()) continue;
                ids.push_back(s);
                toks.push_back(st.pending_tok);
                poss.push_back(st.pending_pos);
                idxs.push_back(s);
            }
            if (ids.size() == 1) {
                const int si = ids[0];
                if (ps < 0 && speculate(si)) continue;
                Slot& st = slots[size_t(si)];
                const int tok_in = toks[0];
                const int pos_in = poss[0];
                if (!r.forward_launch_slot(si, tok_in, pos_in)) {
                    finish_slot(si, "decode failed");
                } else {
                    note_kv(st, tok_in, pos_in);
                    st.logits_pos = pos_in;
                    const int tok = (st.job->gp.temperature <= 0.0f)
                                        ? r.sample_greedy_gpu_after_launch()
                                        : sample_token_gpu_from(r, r.d_logits, st.job->gp, st.rng);
                    if (!emit_token_slot(st, tok)) {
                        finish_slot(si);
                    } else {
                        st.pending_tok = tok;
                        st.pending_pos = pos_in + 1;
                        st.pos = st.pending_pos;
                    }
                }
            } else if (!ids.empty()) {
                if (!r.decode_batch_step(ids, toks, poss)) {
                    std::lock_guard<std::mutex> lk(g_log_mu);
                    std::fprintf(stderr, "decode_batch_step failed for T=%zu\n", ids.size());
                    for (int s : idxs) finish_slot(s, "decode failed");
                } else {
                    const int T = int(ids.size());
                    // A shared maximum k lets mixed rows use one launch and one D2H.
                    int width = 0;
                    for (int si : idxs) {
                        const auto& gp = slots[si].job->gp;
                        if (gp.temperature > 0)
                            width = std::max(width, gp.top_k > 0 ? gp.top_k : r.V);
                    }
                    std::vector<int> greedy;
                    if (!width) r.batch_argmax(T, greedy);
                    bool ranked = width > 0 && width < r.V && r.rank_rows(r.d_b_logits, T, width);
                    for (int t = 0; t < T; ++t) {
                        const int si = idxs[size_t(t)];
                        Slot& st = slots[size_t(si)];
                        note_kv(st, toks[size_t(t)], poss[size_t(t)]);
                        st.logits_pos = poss[size_t(t)];
                        const float* row = r.d_b_logits + static_cast<size_t>(t) * r.V;
                        const auto& gp = st.job->gp;
                        const int tok = !width ? greedy[t] : ranked
                            ? sample_rank(r.host_rank + t * width, gp.top_k, gp, st.rng)
                            : sample_token_gpu_from(r, row, gp, st.rng);
                        if (!emit_token_slot(st, tok)) {
                            finish_slot(si);
                        } else {
                            st.pending_tok = tok;
                            st.pending_pos = poss[size_t(t)] + 1;
                            st.pos = st.pending_pos;
                        }
                    }
                }
            }
        }
    }
};

static void handle_http(Runner& r, Engine& eng, int fd, const std::string& model_id) {
    HttpRequest req;
    if (!read_http(fd, req)) return;

    if (req.method == "GET" && req.path == "/health") {
        http_respond(fd, 200, "{\"status\":\"ok\"}");
        return;
    }
    if (req.method == "GET" && req.path == "/v1/models") {
        std::string body = "{\"object\":\"list\",\"data\":[{\"id\":\"" + model_id +
                           "\",\"object\":\"model\",\"created\":0,\"owned_by\":\"local\"}]}";
        http_respond(fd, 200, body);
        return;
    }

    const bool is_comp = req.path == "/v1/completions" || req.path == "/v1/text/completions";
    const bool is_chat = req.path == "/v1/chat/completions";
    if (req.method != "POST" || (!is_comp && !is_chat)) {
        http_error(fd, 404, "unknown endpoint");
        return;
    }

    Json body;
    std::string jerr;
    if (!json_parse(req.body, body, jerr)) {
        http_error(fd, 400, "invalid JSON: " + jerr);
        return;
    }
    const bool stream = body.get("stream") && body.get("stream")->as_bool(false);

    std::vector<int> prompt;
    if (is_comp) {
        const Json* p = body.get("prompt");
        std::string ptxt;
        if (p && p->type == Json::STR) ptxt = p->str;
        else if (p && p->type == Json::ARR && !p->arr.empty() && p->arr[0].type == Json::STR) ptxt = p->arr[0].str;
        else { http_error(fd, 400, "prompt must be a string"); return; }
        prompt = r.tok->encode(ptxt, r.g.add_bos, true);
    } else {
        std::string err;
        std::string ptxt = build_chat_prompt(body, err);
        if (ptxt.empty()) { http_error(fd, 400, err.empty() ? "bad chat request" : err); return; }
        prompt = r.tok->encode(ptxt, r.g.add_bos, true);
    }
    if (prompt.empty()) { http_error(fd, 400, "empty prompt"); return; }
    if (int(prompt.size()) >= r.slot_ctx) { http_error(fd, 400, "prompt exceeds context length"); return; }

    const GenParams gp = parse_gen_params(body, r.slot_ctx - int(prompt.size()));
    const long long created = (long long)std::time(nullptr);
    const std::string cid = std::string(is_chat ? "chatcmpl-" : "cmpl-") + std::to_string(created);

    auto job = std::make_shared<ClientJob>();
    job->prompt = prompt;
    job->gp = gp;
    job->stream = stream;
    job->special_pieces = is_chat && stream;
    eng.submit(job);

    // Wait for the next batch of streaming pieces or completion.
    auto wait_stream = [&](size_t& consumed, std::vector<std::string>& batch, bool& done) {
        std::unique_lock<std::mutex> lk(job->mu);
        job->cv.wait(lk, [&]() { return consumed < job->pieces.size() || job->done; });
        batch.assign(job->pieces.begin() + static_cast<std::ptrdiff_t>(consumed),
                     job->pieces.end());
        consumed = job->pieces.size();
        done = job->done;
    };
    auto wait_done = [&]() -> GenOut {
        std::unique_lock<std::mutex> lk(job->mu);
        job->cv.wait(lk, [&]() { return job->done; });
        return job->out;
    };

    if (is_comp) {
        if (stream) {
            std::string h = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
            if (!send_all(fd, h.data(), h.size())) { job->cancel(); return; }
            size_t consumed = 0;
            for (;;) {
                std::vector<std::string> batch;
                bool done = false;
                wait_stream(consumed, batch, done);
                for (const std::string& piece : batch) {
                    std::string chunk = "{\"id\":\"" + cid + "\",\"object\":\"text_completion\",\"created\":" +
                        std::to_string(created) + ",\"model\":\"" + model_id +
                        "\",\"choices\":[{\"text\":\"" + json_escape(piece) + "\",\"index\":0,\"finish_reason\":null}]}";
                    std::string ev = "data: " + chunk + "\n\n";
                    if (!send_all(fd, ev.data(), ev.size())) { job->cancel(); return; }
                }
                if (done) break;
            }
            GenOut out = wait_done();
            if (!out.ok) { std::string ev = "data: [DONE]\n\n"; send_all(fd, ev.data(), ev.size()); return; }
            std::string fin = "{\"id\":\"" + cid + "\",\"object\":\"text_completion\",\"created\":" +
                std::to_string(created) + ",\"model\":\"" + model_id +
                "\",\"choices\":[{\"text\":\"\",\"index\":0,\"finish_reason\":\"" + out.finish + "\"}]}";
            std::string ev = "data: " + fin + "\n\ndata: [DONE]\n\n";
            send_all(fd, ev.data(), ev.size());
        } else {
            GenOut out = wait_done();
            if (!out.ok) { http_error(fd, 500, out.error); return; }
            std::string body_out = "{\"id\":\"" + cid + "\",\"object\":\"text_completion\",\"created\":" +
                std::to_string(created) + ",\"model\":\"" + model_id +
                "\",\"choices\":[{\"text\":\"" + json_escape(out.text) + "\",\"index\":0,\"finish_reason\":\"" +
                out.finish + "\"}],\"usage\":{\"prompt_tokens\":" + std::to_string(prompt.size()) +
                ",\"completion_tokens\":" + std::to_string(out.ids.size()) + ",\"total_tokens\":" +
                std::to_string(prompt.size() + out.ids.size()) + "}}";
            http_respond(fd, 200, body_out);
        }
        return;
    }

    // Chat completions.
    if (stream) {
        std::string h = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
        if (!send_all(fd, h.data(), h.size())) { job->cancel(); return; }
        auto send_chunk = [&](const std::string& delta) -> bool {
            std::string c = "{\"id\":\"" + cid + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                std::to_string(created) + ",\"model\":\"" + model_id +
                "\",\"choices\":[{\"index\":0,\"delta\":" + delta + ",\"finish_reason\":null}]}";
            std::string ev = "data: " + c + "\n\n";
            return send_all(fd, ev.data(), ev.size());
        };
        if (!send_chunk("{\"role\":\"assistant\"}")) { job->cancel(); return; }
        ChatStreamState css;
        size_t consumed = 0;
        for (;;) {
            std::vector<std::string> batch;
            bool done = false;
            wait_stream(consumed, batch, done);
            for (const std::string& piece : batch) {
                std::vector<std::pair<std::string, std::string>> deltas;
                css.feed(piece, deltas);
                for (const auto& d : deltas) {
                    if (!send_chunk("{\"" + d.first + "\":\"" + json_escape(d.second) + "\"}")) {
                        job->cancel();
                        return;
                    }
                }
            }
            if (done) break;
        }
        GenOut out = wait_done();
        if (out.ok) {
            std::string fallback;
            for (int id : out.ids) fallback += r.tok->decode_token(id, false);
            std::vector<std::pair<std::string, std::string>> deltas;
            css.finish(fallback, deltas);
            for (const auto& d : deltas) {
                if (!send_chunk("{\"" + d.first + "\":\"" + json_escape(d.second) + "\"}")) {
                    job->cancel();
                    return;
                }
            }
            std::string c2 = "{\"id\":\"" + cid + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                std::to_string(created) + ",\"model\":\"" + model_id +
                "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"" + out.finish + "\"}]}";
            std::string ev = "data: " + c2 + "\n\ndata: [DONE]\n\n";
            send_all(fd, ev.data(), ev.size());
        } else {
            std::string ev = "data: [DONE]\n\n";
            send_all(fd, ev.data(), ev.size());
        }
        return;
    }

    GenOut out = wait_done();
    if (!out.ok) { http_error(fd, 500, out.error); return; }
    std::string content, reasoning;
    extract_chat(r, out, content, reasoning);

    {
        std::string msg = "{\"role\":\"assistant\",\"content\":\"" + json_escape(content) + "\"";
        if (!reasoning.empty()) msg += ",\"reasoning_content\":\"" + json_escape(reasoning) + "\"";
        msg += "}";
        std::string body_out = "{\"id\":\"" + cid + "\",\"object\":\"chat.completion\",\"created\":" +
            std::to_string(created) + ",\"model\":\"" + model_id +
            "\",\"choices\":[{\"index\":0,\"message\":" + msg + ",\"finish_reason\":\"" + out.finish +
            "\"}],\"usage\":{\"prompt_tokens\":" + std::to_string(prompt.size()) +
            ",\"completion_tokens\":" + std::to_string(out.ids.size()) + ",\"total_tokens\":" +
            std::to_string(prompt.size() + out.ids.size()) + "}}";
        http_respond(fd, 200, body_out);
    }
}

static void serve_http(Runner& r, int port, const std::string& model_id, int max_seqs) {
    Engine eng(r, max_seqs);
    eng.start();

    int srv = ::socket(AF_INET, SOCK_STREAM, 0);
    if (srv < 0) { std::perror("socket"); std::exit(1); }
    int one = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_ANY);
    addr.sin_port = htons(uint16_t(port));
    if (::bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) { std::perror("bind"); std::exit(1); }
    if (::listen(srv, 16) != 0) { std::perror("listen"); std::exit(1); }
    std::printf("serving %s on 0.0.0.0:%d (max-seqs=%d, slot-ctx=%d)\n",
                model_id.c_str(), port, max_seqs, r.slot_ctx);
    std::fflush(stdout);
    for (;;) {
        int cfd = ::accept(srv, nullptr, nullptr);
        if (cfd < 0) { if (errno == EINTR) continue; break; }
        std::string mid = model_id;
        std::thread([&r, &eng, cfd, mid]() {
            try {
                handle_http(r, eng, cfd, mid);
            } catch (const std::exception& e) {
                std::lock_guard<std::mutex> lk(g_log_mu);
                std::fprintf(stderr, "request thread error: %s\n", e.what());
            } catch (...) {
                std::lock_guard<std::mutex> lk(g_log_mu);
                std::fprintf(stderr, "request thread error\n");
            }
            ::close(cfd);
        }).detach();
    }
    ::close(srv);
}

int main(int argc, char** argv) {
    std::string model_path;
    std::string prompt_ids_text;
    std::string prompt_text;
    std::string ids_file;
    std::string dump_path;
    int ctx = 16384;
    int max_tokens = 0;
    bool tokenize_only = false;
    bool serve = false;
    bool kernel_bench = false;
    int port = 8080;
    bool slot_spec = false;
    int spec_lookahead = 4;
    int spec_min_ngram = 5;
    int prefill_chunk = 64;
    int max_seqs = 2;
    int slot_ctx_arg = 0;
    std::string model_id = "muse-glimmer-1.5-30b";

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) { std::fprintf(stderr, "missing arg for %s\n", a.c_str()); std::exit(1); } return argv[++i]; };
        if (a == "--model") model_path = next();
        else if (a == "--ctx") ctx = std::atoi(next().c_str());
        else if (a == "--prompt-ids") prompt_ids_text = next();
        else if (a == "--prompt-ids-file") ids_file = next();
        else if (a == "--prompt") prompt_text = next();
        else if (a == "--dump-logits") dump_path = next();
        else if (a == "--max-tokens") max_tokens = std::atoi(next().c_str());
        else if (a == "--tokenize-only") tokenize_only = true;
        else if (a == "--serve") serve = true;
        else if (a == "--kernel-bench") kernel_bench = true;
        else if (a == "--port") port = std::atoi(next().c_str());
        else if (a == "--model-id") model_id = next();
        else if (a == "--slot-spec") slot_spec = true;
        else if (a == "--spec") spec_lookahead = std::atoi(next().c_str());
        else if (a == "--spec-min-ngram") spec_min_ngram = std::atoi(next().c_str());
        else if (a == "--prefill-chunk") prefill_chunk = std::atoi(next().c_str());
        else if (a == "--max-seqs") max_seqs = std::atoi(next().c_str());
        else if (a == "--slot-ctx") slot_ctx_arg = std::atoi(next().c_str());
        else if (a == "--help") {
            std::printf("usage: %s --model M.gguf --ctx N [--serve --port 8080] [--max-seqs N] [--slot-ctx N] [--prompt TEXT | --prompt-ids IDS | --prompt-ids-file F] [--max-tokens N] [--dump-logits F] [--tokenize-only] [--slot-spec] [--spec N] [--spec-min-ngram N] [--prefill-chunk N] [--kernel-bench]\n", argv[0]);
            return 0;
        } else { std::fprintf(stderr, "unknown arg %s\n", a.c_str()); return 1; }
    }
    if (model_path.empty()) { std::fprintf(stderr, "--model required\n"); return 1; }

    if (tokenize_only) {
        Gguf g;
        g.load(model_path.c_str());
        Tokenizer tk(g.tokens, g.merges, g.token_types, g.tok_bos);
        auto ids = tk.encode(prompt_text, g.add_bos, true);
        std::printf("ids:");
        for (int id : ids) std::printf(" %d", id);
        std::printf("\ndecoded: [%s]\n", tk.decode(ids).c_str());
        return 0;
    }

    std::vector<int> prompt_ids = parse_ids(prompt_ids_text);
    if (!ids_file.empty()) {
        std::ifstream f(ids_file);
        if (!f) { std::fprintf(stderr, "cannot open %s\n", ids_file.c_str()); return 1; }
        std::string all((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        auto ids2 = parse_ids(all);
        prompt_ids.insert(prompt_ids.end(), ids2.begin(), ids2.end());
    }

    Runner r;
    r.slot_spec = slot_spec;
    r.spec_lookahead = spec_lookahead;
    r.spec_min_ngram = spec_min_ngram;
    r.prefill_chunk = std::max(1, prefill_chunk);
    const int load_seqs = (serve && !kernel_bench) ? max_seqs : 1;
    r.load(model_path.c_str(), ctx, true, load_seqs, slot_ctx_arg);
    if (kernel_bench) { r.bench_kernels(); return 0; }
    if (serve) {
        serve_http(r, port, model_id, r.num_slots);
        return 0;
    }
    if (prompt_ids.empty() && !prompt_text.empty()) {
        prompt_ids = r.tok->encode(prompt_text, r.g.add_bos, true);
    }
    if (prompt_ids.empty()) prompt_ids.push_back(200000);
    if ((int)prompt_ids.size() > ctx) { std::fprintf(stderr, "prompt too long (%zu > %d)\n", prompt_ids.size(), ctx); return 1; }

    auto t_start = std::chrono::steady_clock::now();
    {
        int pos = 0;
        int i = 0;
        const int n = int(prompt_ids.size());
        while (i < n) {
            const int rem = n - i;
            const int T = std::min(std::min(Runner::kMaxBatch, r.prefill_chunk), rem);
            if (T == 1) {
                const int tok = prompt_ids[size_t(i)];
                const bool last = (i + 1 == n);
                if (!r.prefill_batch(&tok, 1, pos, last)) return 1;
                r.note_kv_token(tok, pos);
                ++pos;
                ++i;
                r.logits_pos = last ? (pos - 1) : -1;
                continue;
            }
            const bool last = (i + T == n);
            if (!r.prefill_batch(&prompt_ids[size_t(i)], T, pos, last)) return 1;
            r.note_kv_tokens(&prompt_ids[size_t(i)], T, pos);
            pos += T;
            i += T;
            r.logits_pos = last ? (pos - 1) : -1;
        }
    }
    r.sync_logits();
    auto t_after_prompt = std::chrono::steady_clock::now();
    double prefill_s = std::chrono::duration<double>(t_after_prompt - t_start).count();
    std::printf("prompt tokens=%zu prefill=%.3f s (%.2f tok/s)  pos=%d\n",
                prompt_ids.size(), prefill_s, prompt_ids.size() / std::max(prefill_s, 1e-9),
                (int)prompt_ids.size() - 1);

    auto print_top = [&](const char* tag) {
        int idx[5] = {0, 1, 2, 3, 4};
        for (int i = 5; i < r.V; ++i) {
            if (r.hlog[i] > r.hlog[idx[4]]) {
                idx[4] = i;
                for (int j = 4; j > 0 && r.hlog[idx[j]] > r.hlog[idx[j - 1]]; --j) std::swap(idx[j], idx[j - 1]);
            }
        }
        std::printf("%s top5:", tag);
        for (int j = 0; j < 5; ++j) std::printf(" %d=%.5f", idx[j], r.hlog[idx[j]]);
        std::printf("\n");
    };
    print_top("last-prompt");

    if (!dump_path.empty()) {
        FILE* f = std::fopen(dump_path.c_str(), "wb");
        if (!f) { std::perror("fopen dump"); return 1; }
        std::fwrite(r.hlog.data(), sizeof(float), size_t(r.V), f);
        std::fclose(f);
        std::printf("dumped %d logits to %s\n", r.V, dump_path.c_str());
    }

    int position = int(prompt_ids.size());
    auto t_gen0 = std::chrono::steady_clock::now();
    int generated = 0;
    for (int i = 0; i < max_tokens; ++i) {
        int tok = r.argmax();
        std::printf("gen[%d]=%d\n", i, tok);
        std::fflush(stdout);
        if (tok == 200001) break;
        ++generated;
        if (!r.forward(tok, position++)) break;
    }
    if (max_tokens > 0) {
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_gen0).count();
        std::printf("generated=%d decode=%.3f s (%.2f tok/s)\n", generated, sec, generated / std::max(sec, 1e-9));
    }
    return 0;
}
