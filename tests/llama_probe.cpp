#include "llama.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

static void print_piece(const llama_vocab* vocab, int tok) {
    char buf[256];
    int n = llama_token_to_piece(vocab, tok, buf, sizeof(buf), 0, false);
    if (n > 0) { buf[n] = 0; std::printf("%s", buf); }
}

int main(int argc, char** argv) {
    std::string model_path, prompt = "The capital of France is", ids_out, logits_out, logits_dir;
    int ctx = 4096, max_tokens = 0;
    bool add_special = true, tokenize_only = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() { if (i + 1 >= argc) std::exit(1); return std::string(argv[++i]); };
        if (a == "--model") model_path = next();
        else if (a == "--ctx") ctx = std::atoi(next().c_str());
        else if (a == "--prompt") prompt = next();
        else if (a == "--ids-out") ids_out = next();
        else if (a == "--logits-out") logits_out = next();
        else if (a == "--logits-dir") logits_dir = next();
        else if (a == "--max-tokens") max_tokens = std::atoi(next().c_str());
        else if (a == "--no-add-special") add_special = false;
        else if (a == "--tokenize-only") tokenize_only = true;
    }

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 999;
    mp.vocab_only = tokenize_only;
    llama_model* model = llama_model_load_from_file(model_path.c_str(), mp);
    if (!model) { std::fprintf(stderr, "model load failed\n"); return 1; }
    const llama_vocab* vocab = llama_model_get_vocab(model);
    std::printf("vocab n=%d bos=%d eos=%d\n", llama_vocab_n_tokens(vocab),
                llama_vocab_bos(vocab), llama_vocab_eos(vocab));

    std::vector<llama_token> toks(prompt.size() + 16);
    int nt = llama_tokenize(vocab, prompt.c_str(), int(prompt.size()), toks.data(), int(toks.size()), add_special, true);
    if (nt < 0) { toks.resize(-nt); nt = llama_tokenize(vocab, prompt.c_str(), int(prompt.size()), toks.data(), int(toks.size()), add_special, true); }
    toks.resize(nt);
    std::printf("prompt tokens (%d):", nt);
    for (int t : toks) std::printf(" %d", t);
    std::printf("\n");
    if (!ids_out.empty()) {
        std::ofstream f(ids_out);
        for (int t : toks) f << t << "\n";
    }

    if (tokenize_only) {
        llama_model_free(model);
        llama_backend_free();
        return 0;
    }

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = ctx;
    cp.n_batch = 512;
    cp.n_ubatch = 512;
    cp.n_threads = 4;
    cp.n_threads_batch = 4;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_k = GGML_TYPE_F16;
    cp.type_v = GGML_TYPE_F16;
    llama_context* lctx = llama_init_from_model(model, cp);
    if (!lctx) { std::fprintf(stderr, "context init failed\n"); return 1; }

    float* logits = nullptr;
    auto dump_logits = [&](const std::string& path) {
        std::ofstream f(path, std::ios::binary);
        f.write(reinterpret_cast<const char*>(logits), sizeof(float) * llama_vocab_n_tokens(vocab));
    };

    int pos = 0;
    for (int i = 0; i < nt; ++i) {
        llama_token tok = toks[i];
        llama_batch batch = llama_batch_get_one(&tok, 1);
        if (llama_decode(lctx, batch) != 0) { std::fprintf(stderr, "decode failed at %d\n", i); return 1; }
        ++pos;
        logits = llama_get_logits_ith(lctx, -1);
        if (logits == nullptr) { std::fprintf(stderr, "null logits\n"); return 1; }
    }

    auto print_top = [&](const char* tag) {
        const int V = llama_vocab_n_tokens(vocab);
        std::vector<int> idx(V);
        for (int i = 0; i < V; ++i) idx[i] = i;
        std::partial_sort(idx.begin(), idx.begin() + 5, idx.end(), [&](int a, int b) { return logits[a] > logits[b]; });
        std::printf("%s top5:", tag);
        for (int j = 0; j < 5; ++j) std::printf(" %d=%.5f", idx[j], logits[idx[j]]);
        std::printf("\n");
    };
    print_top("llama-last-prompt");
    if (!logits_out.empty()) {
        dump_logits(logits_out);
        std::printf("dumped logits to %s\n", logits_out.c_str());
    }

    std::string out_text;
    int gen = 0;
    for (int i = 0; i < max_tokens; ++i) {
        const int V = llama_vocab_n_tokens(vocab);
        int best = 0;
        for (int j = 1; j < V; ++j) if (logits[j] > logits[best]) best = j;
        std::printf("llama-gen[%d]=%d piece=[", i, best);
        print_piece(vocab, best);
        std::printf("]\n");
        std::fflush(stdout);
        if (!logits_dir.empty()) {
            char buf[512];
            std::snprintf(buf, sizeof(buf), "%s/llama_%03d.f32", logits_dir.c_str(), i);
            dump_logits(buf);
        }
        if (best == llama_vocab_eos(vocab)) break;
        ++gen;
        llama_token tok = best;
        llama_batch batch = llama_batch_get_one(&tok, 1);
        if (llama_decode(lctx, batch) != 0) { std::fprintf(stderr, "decode gen failed\n"); return 1; }
        ++pos;
        logits = llama_get_logits_ith(lctx, -1);
    }
    std::printf("llama generated=%d\n", gen);

    llama_free(lctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
