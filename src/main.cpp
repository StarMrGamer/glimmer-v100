#include "kernels.h"
#include "tokenizer.h"
#include "json.h"

#include <algorithm>
#include <arpa/inet.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <fstream>
#include <functional>
#include <memory>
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
    Gguf g;
    std::unique_ptr<Tokenizer> tok;
    int ctx = 4096;
    int E = 0, FF = 0, NQ = 0, NKV = 0, D = 0, V = 0, L = 0;
    int local_cap = 2048;
    float eps = 1e-5f;
    float attn_scale = 0.0f;

    void* weight_arena = nullptr;
    std::unordered_map<std::string, DevTensor> dt;
    std::vector<Layer> layers;
    const Q4KBlock* w_emb = nullptr;
    const Q4KBlock* w_out = nullptr;
    const float* output_norm = nullptr;

    void* kv_arena = nullptr;
    std::vector<__half*> kcache, vcache;
    std::vector<int> kcap;

    float *d_embed = nullptr, *d_resid_a = nullptr, *d_resid_b = nullptr;
    float *d_norm = nullptr, *d_norm2 = nullptr;
    float *d_q = nullptr, *d_k = nullptr, *d_v = nullptr;
    float *d_gate = nullptr, *d_attn = nullptr, *d_gated = nullptr, *d_o = nullptr;
    float *d_post = nullptr, *d_post2 = nullptr, *d_ffn_inp = nullptr;
    float *d_fg = nullptr, *d_fu = nullptr, *d_fa = nullptr, *d_fo = nullptr;
    float *d_logits = nullptr;
    int8_t* d_xq = nullptr;
    float* d_xd = nullptr;
    float *d_cos = nullptr, *d_sin = nullptr;

    std::vector<float> hlog;
    int pos = 0;

    cudaStream_t stream = nullptr;
    int* d_ctl = nullptr;               // [token, position]
    cudaGraphExec_t graph_exec = nullptr;
    bool use_graph = true;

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
        const size_t chunk_blocks = (64ull << 20) / 144; // ~466k blocks, 64 MiB
        const size_t chunk_bytes = chunk_blocks * 144;
        void* stage = nullptr;
        CK(cudaHostAlloc(&stage, chunk_bytes, cudaHostAllocDefault));

        size_t done = 0;
        while (done < nblocks) {
            const size_t nb = std::min(chunk_blocks, nblocks - done);
            const size_t bytes = nb * 144;
            std::memcpy(stage, src + done * 144, bytes);
            copy_block_ranges(nullptr, static_cast<uint8_t*>(stage), nb);
            CK(cudaMemcpyAsync(static_cast<uint8_t*>(dst) + done * 144, stage, bytes,
                               cudaMemcpyHostToDevice, 0));
            CK(cudaStreamSynchronize(0));
            done += nb;
        }
        CK(cudaFreeHost(stage));
    }

    void load(const char* model_path, int ctx_, bool do_upload = true) {
        ctx = ctx_;
        auto t0 = std::chrono::steady_clock::now();
        g.load(model_path);
        tok = std::make_unique<Tokenizer>(g.tokens, g.merges, g.token_types, g.tok_bos);
        L = g.n_layer; E = g.n_embd; FF = g.n_ff;
        NQ = g.n_head; NKV = g.n_head_kv; D = g.n_embd_head; V = g.n_vocab;
        eps = g.rms_eps;
        local_cap = g.n_swa;
        attn_scale = 1.0f / std::sqrt(float(D));
        if (NQ != 32 || NKV != 2 || D != 128 || E != 6656 || FF != 19968 || L != 52) {
            std::fprintf(stderr, "unexpected model geometry\n"); std::exit(1);
        }

        // Device arena layout.
        struct Placement { const GgufTensor* t; uint64_t off; };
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
                } else {
                    CK(cudaMemcpy(d.ptr, g.data(t), t.nbytes, cudaMemcpyHostToDevice));
                }
                dt.emplace(t.name, d);
            }
            double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - tu0).count();
            std::printf("weights uploaded in %.1f s\n", sec);
            std::fflush(stdout);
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

        // KV cache: local layers keep n_swa tokens, global layers keep ctx.
        std::vector<uint64_t> koff(L), voff(L);
        uint64_t kv_total = 0;
        kcache.resize(L); vcache.resize(L); kcap.resize(L);
        for (int l = 0; l < L; ++l) {
            const int cap = layers[l].swa ? local_cap : ctx;
            kcap[l] = cap;
            const uint64_t bytes = uint64_t(NKV) * cap * D * sizeof(__half);
            koff[l] = align_up(kv_total, 256); kv_total = koff[l] + bytes;
            voff[l] = align_up(kv_total, 256); kv_total = voff[l] + bytes;
        }
        CK(cudaMemGetInfo(&free_b, &total_b));
        std::printf("VRAM after weights: free=%.1f MiB; KV cache=%.1f MiB\n",
                    free_b / 1048576.0, kv_total / 1048576.0);
        if (kv_total + (64ull << 20) > free_b) {
            std::fprintf(stderr, "not enough VRAM for KV cache at ctx=%d\n", ctx); std::exit(1);
        }
        CK(cudaMalloc(&kv_arena, kv_total));
        for (int l = 0; l < L; ++l) {
            kcache[l] = reinterpret_cast<__half*>(static_cast<uint8_t*>(kv_arena) + koff[l]);
            vcache[l] = reinterpret_cast<__half*>(static_cast<uint8_t*>(kv_arena) + voff[l]);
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
        d_post = allocf(E);
        d_post2 = allocf(E);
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

        if (use_graph) {
            std::printf("capturing CUDA graph...\n");
            std::fflush(stdout);
            if (capture_graph()) {
                std::printf("CUDA graph captured (%d layers)\n", L);
            } else {
                std::printf("CUDA graph capture unavailable; using direct launches\n");
            }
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
        // Initial embedding RMSNorm without gamma -> residual stream.
        rmsnorm_f32_launch(d_embed, nullptr, d_resid_a, 1, E, eps, stream);
        // Prepare layer-0 pre-attention norm + Q8_1 quantization.
        rmsnorm_f32_quant_launch(d_resid_a, layers[0].an, d_norm, d_xq, d_xd, E, eps, stream);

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

            // Fused per-head QK RMSNorm + optional local-layer RoPE.
            qk_norm_rope_f32_launch(d_q, d_k, ly.qn, ly.kn, d_cos, d_sin, d_pos,
                                    NQ, NKV, D, g.rope_dim, ly.swa ? 1 : 0,
                                    eps, stream);

            const int cap = kcap[l];
            kv_append_f16_launch(d_k, d_v, kcache[l], vcache[l], d_pos,
                                 ly.swa ? 1 : 0, NKV, D, cap, stream);

            attn_decode_f16_launch(d_q, kcache[l], vcache[l], d_attn, d_pos,
                                   NQ, NKV, D, cap, ly.swa ? 1 : 0,
                                   attn_scale, stream);

            // attn_out * sigmoid(gate), then quantize for wo.
            sigmoid_mul_quant_f32_launch(d_attn, d_gate, d_gated, d_xq, d_xd,
                                         NQ * D, stream);
            gemv_q4k_f32_q8_launch(ly.wo, d_xq, d_xd, d_o, E, NQ * D, stream);

            // Post-attention norm (eps 1e-8), residual add, pre-FFN norm + quant.
            rmsnorm_f32_launch(d_o, ly.pan, d_post, 1, E, 1e-8f, stream);
            add_rmsnorm_f32_quant_launch(resid, d_post, ly.fn, d_ffn_inp, d_norm2,
                                         d_xq, d_xd, E, eps, stream);

            // Fused FFN gate+up projections, SwiGLU + quant, down projection.
            gemv_q4k_f32_q8_multi_launch(
                ly.wfg, d_fg, FF,
                ly.wfu, d_fu, FF,
                nullptr, nullptr, 0,
                nullptr, nullptr, 0,
                d_xq, d_xd, E, stream);
            swiglu_quant_f32_launch(d_fg, d_fu, d_fa, d_xq, d_xd, FF, stream);
            gemv_q4k_f32_q8_launch(ly.wfd, d_xq, d_xd, d_fo, E, FF, stream);

            // Post-FFN norm (eps 1e-8); then fused add + next norm + quant.
            rmsnorm_f32_launch(d_fo, ly.pfn, d_post2, 1, E, 1e-8f, stream);
            const float* next_gamma = (l == L - 1) ? output_norm : layers[l + 1].an;
            add_rmsnorm_f32_quant_launch(d_ffn_inp, d_post2, next_gamma, other, d_norm,
                                         d_xq, d_xd, E, eps, stream);
            std::swap(resid, other);
        }

        // d_xq/d_xd already hold final output_norm(x) quantized to Q8_1.
        gemv_q4k_f32_q8_launch(w_out, d_xq, d_xd, d_logits, V, E, stream);
        finalize_logits_launch(d_logits, V, g.logit_scale, g.logit_softcap, stream);
    }

    bool capture_graph() {
        int ctl[2] = {0, 0};
        CK(cudaMemcpy(d_ctl, ctl, sizeof(ctl), cudaMemcpyHostToDevice));
        cudaError_t e = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
        if (e != cudaSuccess) { cudaGetLastError(); return false; }
        forward_kernels();
        cudaGraph_t graph = nullptr;
        e = cudaStreamEndCapture(stream, &graph);
        if (e != cudaSuccess) { cudaGetLastError(); return false; }
        e = cudaGraphInstantiate(&graph_exec, graph, 0);
        cudaGraphDestroy(graph);
        if (e != cudaSuccess) { cudaGetLastError(); graph_exec = nullptr; return false; }
        return true;
    }

    bool forward(int token, int position) {
        if (position >= ctx) { std::fprintf(stderr, "context overflow pos=%d ctx=%d\n", position, ctx); return false; }
        int ctl[2] = {token, position};
        CK(cudaMemcpyAsync(d_ctl, ctl, sizeof(ctl), cudaMemcpyHostToDevice, stream));
        if (graph_exec) {
            CK(cudaGraphLaunch(graph_exec, stream));
        } else {
            forward_kernels();
        }
        CK(cudaMemcpyAsync(hlog.data(), d_logits, size_t(V) * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CK(cudaStreamSynchronize(stream));
        return true;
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

static GenOut run_generation(Runner& r, const std::vector<int>& prompt,
                             const GenParams& gp,
                             const std::function<void(const std::string&)>& on_piece) {
    GenOut out;
    int pos = 0;
    for (int tok : prompt) {
        if (pos >= r.ctx) { out.ok = false; out.error = "prompt exceeds context"; return out; }
        if (!r.forward(tok, pos++)) { out.ok = false; out.error = "forward failed"; return out; }
    }
    std::mt19937_64 rng(gp.has_seed ? gp.seed : (uint64_t(std::random_device{}()) << 32) ^ uint64_t(std::time(nullptr)));
    int budget = std::min(gp.max_tokens, r.ctx - pos);
    for (int i = 0; i < budget; ++i) {
        const int tok = sample_token(r.hlog, gp, rng);
        if (tok == r.g.tok_eos || tok == r.g.tok_eot) { out.finish = "stop"; break; }
        out.ids.push_back(tok);
        const std::string piece = r.tok->decode_token(tok, false);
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
            break;
        }
        if (!piece.empty()) {
            out.text += piece;
            if (on_piece) on_piece(piece);
        }
        if (i + 1 >= budget) { out.finish = "length"; break; }
        if (pos >= r.ctx) { out.finish = "length"; break; }
        if (!r.forward(tok, pos++)) { out.finish = "length"; break; }
    }
    if (budget <= 0) out.finish = "length";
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

static void handle_http(Runner& r, int fd, const std::string& model_id) {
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
    if (int(prompt.size()) >= r.ctx) { http_error(fd, 400, "prompt exceeds context length"); return; }

    const GenParams gp = parse_gen_params(body, r.ctx - int(prompt.size()));
    const long long created = (long long)std::time(nullptr);
    const std::string cid = std::string(is_chat ? "chatcmpl-" : "cmpl-") + std::to_string(created);

    if (is_comp) {
        if (stream) {
            std::string h = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
            send_all(fd, h.data(), h.size());
            auto on_piece = [&](const std::string& piece) {
                std::string chunk = "{\"id\":\"" + cid + "\",\"object\":\"text_completion\",\"created\":" +
                    std::to_string(created) + ",\"model\":\"" + model_id +
                    "\",\"choices\":[{\"text\":\"" + json_escape(piece) + "\",\"index\":0,\"finish_reason\":null}]}";
                std::string ev = "data: " + chunk + "\n\n";
                send_all(fd, ev.data(), ev.size());
            };
            GenOut out = run_generation(r, prompt, gp, on_piece);
            if (!out.ok) { std::string ev = "data: [DONE]\n\n"; send_all(fd, ev.data(), ev.size()); return; }
            std::string fin = "{\"id\":\"" + cid + "\",\"object\":\"text_completion\",\"created\":" +
                std::to_string(created) + ",\"model\":\"" + model_id +
                "\",\"choices\":[{\"text\":\"\",\"index\":0,\"finish_reason\":\"" + out.finish + "\"}]}";
            std::string ev = "data: " + fin + "\n\ndata: [DONE]\n\n";
            send_all(fd, ev.data(), ev.size());
        } else {
            GenOut out = run_generation(r, prompt, gp, nullptr);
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
    GenOut out = run_generation(r, prompt, gp, nullptr);
    if (!out.ok) { http_error(fd, 500, out.error); return; }
    std::string content, reasoning;
    extract_chat(r, out, content, reasoning);

    if (stream) {
        std::string h = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
        send_all(fd, h.data(), h.size());
        std::string delta = "{\"role\":\"assistant\",\"content\":\"" + json_escape(content) + "\"";
        if (!reasoning.empty()) delta += ",\"reasoning_content\":\"" + json_escape(reasoning) + "\"";
        delta += "}";
        std::string c1 = "{\"id\":\"" + cid + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
            std::to_string(created) + ",\"model\":\"" + model_id +
            "\",\"choices\":[{\"index\":0,\"delta\":" + delta + ",\"finish_reason\":null}]}";
        std::string c2 = "{\"id\":\"" + cid + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
            std::to_string(created) + ",\"model\":\"" + model_id +
            "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"" + out.finish + "\"}]}";
        std::string ev = "data: " + c1 + "\n\ndata: " + c2 + "\n\ndata: [DONE]\n\n";
        send_all(fd, ev.data(), ev.size());
    } else {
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

static void serve_http(Runner& r, int port, const std::string& model_id) {
    int srv = ::socket(AF_INET, SOCK_STREAM, 0);
    if (srv < 0) { std::perror("socket"); std::exit(1); }
    int one = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_ANY);
    addr.sin_port = htons(uint16_t(port));
    if (::bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) { std::perror("bind"); std::exit(1); }
    if (::listen(srv, 8) != 0) { std::perror("listen"); std::exit(1); }
    std::printf("serving %s on 0.0.0.0:%d (single-batch)\n", model_id.c_str(), port);
    std::fflush(stdout);
    for (;;) {
        int cfd = ::accept(srv, nullptr, nullptr);
        if (cfd < 0) { if (errno == EINTR) continue; break; }
        handle_http(r, cfd, model_id);
        ::close(cfd);
    }
    ::close(srv);
}

int main(int argc, char** argv) {
    std::string model_path;
    std::string prompt_ids_text;
    std::string prompt_text;
    std::string ids_file;
    std::string dump_path;
    int ctx = 4096;
    int max_tokens = 0;
    bool tokenize_only = false;
    bool serve = false;
    int port = 8080;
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
        else if (a == "--port") port = std::atoi(next().c_str());
        else if (a == "--model-id") model_id = next();
        else if (a == "--help") {
            std::printf("usage: %s --model M.gguf --ctx N [--serve --port 8080] [--prompt TEXT | --prompt-ids IDS | --prompt-ids-file F] [--max-tokens N] [--dump-logits F] [--tokenize-only]\n", argv[0]);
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
    r.load(model_path.c_str(), ctx);
    if (serve) {
        serve_http(r, port, model_id);
        return 0;
    }
    if (prompt_ids.empty() && !prompt_text.empty()) {
        prompt_ids = r.tok->encode(prompt_text, r.g.add_bos, true);
    }
    if (prompt_ids.empty()) prompt_ids.push_back(200000);
    if ((int)prompt_ids.size() > ctx) { std::fprintf(stderr, "prompt too long (%zu > %d)\n", prompt_ids.size(), ctx); return 1; }

    auto t_start = std::chrono::steady_clock::now();
    for (int i = 0; i < (int)prompt_ids.size(); ++i) {
        if (!r.forward(prompt_ids[i], i)) return 1;
    }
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
