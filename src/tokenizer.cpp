#include "tokenizer.h"

#include <algorithm>
#include <clocale>
#include <cmath>
#include <cstring>
#include <cwctype>
#include <limits>

static void append_utf8(std::string& out, uint32_t cp) {
    if (cp < 0x80) out.push_back(char(cp));
    else if (cp < 0x800) {
        out.push_back(char(0xC0 | (cp >> 6)));
        out.push_back(char(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out.push_back(char(0xE0 | (cp >> 12)));
        out.push_back(char(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(char(0x80 | (cp & 0x3F)));
    } else {
        out.push_back(char(0xF0 | (cp >> 18)));
        out.push_back(char(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(char(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(char(0x80 | (cp & 0x3F)));
    }
}

static void utf8_decode(const std::string& s, std::vector<uint32_t>& cps,
                        std::vector<size_t>& offs) {
    cps.clear(); offs.clear();
    size_t i = 0;
    while (i < s.size()) {
        offs.push_back(i);
        const unsigned char c = static_cast<unsigned char>(s[i]);
        uint32_t cp = c;
        size_t len = 1;
        if (c >= 0xF0 && i + 3 < s.size()) {
            cp = (uint32_t(c & 0x07) << 18) | (uint32_t(s[i + 1] & 0x3F) << 12) |
                 (uint32_t(s[i + 2] & 0x3F) << 6) | uint32_t(s[i + 3] & 0x3F);
            len = 4;
        } else if (c >= 0xE0 && i + 2 < s.size()) {
            cp = (uint32_t(c & 0x0F) << 12) | (uint32_t(s[i + 1] & 0x3F) << 6) |
                 uint32_t(s[i + 2] & 0x3F);
            len = 3;
        } else if (c >= 0xC0 && i + 1 < s.size()) {
            cp = (uint32_t(c & 0x1F) << 6) | uint32_t(s[i + 1] & 0x3F);
            len = 2;
        }
        cps.push_back(cp);
        i += len;
    }
    offs.push_back(s.size());
}

static bool ascii_ci_match(const std::vector<uint32_t>& cps, int pos,
                           const char* pat) {
    const int n = int(cps.size());
    int i = 0;
    while (pat[i]) {
        if (pos + i >= n) return false;
        uint32_t a = cps[pos + i];
        if (a >= 'A' && a <= 'Z') a += 32;
        uint32_t b = static_cast<unsigned char>(pat[i]);
        if (a != b) return false;
        ++i;
    }
    return true;
}

Tokenizer::Tokenizer(const std::vector<std::string>& tokens,
                     const std::vector<std::string>& merges,
                     const std::vector<int32_t>& token_types,
                     int bos_id)
    : tokens_(tokens), merges_(merges), types_(token_types), bos_(bos_id) {
    std::setlocale(LC_CTYPE, "C.UTF-8");

    // GPT-2 byte -> unicode codepoint map.
    for (int i = 0; i < 512; ++i) cp_to_byte_[i] = -1;
    bool printable[256] = {};
    for (int b = 33; b <= 126; ++b) printable[b] = true;
    for (int b = 161; b <= 172; ++b) printable[b] = true;
    for (int b = 174; b <= 255; ++b) printable[b] = true;
    int next = 256;
    for (int b = 0; b < 256; ++b) {
        byte_to_cp_[b] = printable[b] ? uint32_t(b) : uint32_t(next++);
        cp_to_byte_[byte_to_cp_[b]] = b;
    }

    token_to_id_.reserve(tokens_.size() * 2);
    for (int i = 0; i < int(tokens_.size()); ++i) {
        token_to_id_.emplace(tokens_[i], i);
        if (i < int(types_.size()) && types_[i] == 3) control_map_.emplace(tokens_[i], i);
    }
    merge_rank_.reserve(merges_.size() * 2);
    for (int i = 0; i < int(merges_.size()); ++i) merge_rank_.emplace(merges_[i], i);

    eos_ = 200001;
    eot_ = 200008;
}

void Tokenizer::encode_pretoken(const std::string& raw, std::vector<int>& out) const {
    std::string enc;
    enc.reserve(raw.size() * 2);
    for (unsigned char c : raw) append_utf8(enc, byte_to_cp_[c]);

    // ignore_merges = true for this tokenizer.
    auto direct = token_to_id_.find(enc);
    if (direct != token_to_id_.end() && types_[direct->second] != 3) {
        out.push_back(direct->second);
        return;
    }

    std::vector<uint32_t> cps;
    std::vector<size_t> offs;
    utf8_decode(enc, cps, offs);
    std::vector<std::string> syms;
    syms.reserve(cps.size());
    for (size_t i = 0; i < cps.size(); ++i) {
        syms.push_back(enc.substr(offs[i], offs[i + 1] - offs[i]));
    }

    while (syms.size() > 1) {
        int best_rank = std::numeric_limits<int>::max();
        int best_i = -1;
        for (int i = 0; i + 1 < int(syms.size()); ++i) {
            std::string key = syms[i] + " " + syms[i + 1];
            auto it = merge_rank_.find(key);
            if (it != merge_rank_.end() && it->second < best_rank) {
                best_rank = it->second;
                best_i = i;
            }
        }
        if (best_i < 0) break;
        syms[best_i] += syms[best_i + 1];
        syms.erase(syms.begin() + best_i + 1);
    }

    for (const std::string& sym : syms) {
        auto it = token_to_id_.find(sym);
        if (it != token_to_id_.end()) {
            out.push_back(it->second);
            continue;
        }
        // Broken token: fall back to byte-encoded character tokens.
        std::vector<uint32_t> cc;
        std::vector<size_t> oo;
        utf8_decode(sym, cc, oo);
        for (size_t i = 0; i < cc.size(); ++i) {
            auto jt = token_to_id_.find(sym.substr(oo[i], oo[i + 1] - oo[i]));
            if (jt != token_to_id_.end()) out.push_back(jt->second);
        }
    }
}

void Tokenizer::encode_normal(const std::string& text, std::vector<int>& out) const {
    if (text.empty()) return;

    std::vector<uint32_t> cps;
    std::vector<size_t> offs;
    utf8_decode(text, cps, offs);
    const int n = int(cps.size());

    std::vector<char> is_sp(n, 0), is_let(n, 0), is_num(n, 0);
    for (int i = 0; i < n; ++i) {
        const uint32_t c = cps[i];
        if (c < 128) {
            is_sp[i]  = (c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f');
            is_let[i] = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
            is_num[i] = (c >= '0' && c <= '9');
        } else {
            is_sp[i]  = std::iswspace(static_cast<wint_t>(c)) != 0;
            is_let[i] = std::iswalpha(static_cast<wint_t>(c)) != 0;
            is_num[i] = std::iswdigit(static_cast<wint_t>(c)) != 0;
        }
    }

    auto upper_ascii = [&](int i) { return is_let[i] && !(cps[i] >= 'a' && cps[i] <= 'z'); };
    auto lower_ascii = [&](int i) { return is_let[i] && !(cps[i] >= 'A' && cps[i] <= 'Z'); };

    auto contraction_end = [&](int e) -> int {
        if (e < n && cps[e] == '\'') {
            static const char* pats[] = {"'s", "'t", "'re", "'ve", "'m", "'ll", "'d"};
            for (const char* pat : pats) {
                if (ascii_ci_match(cps, e, pat)) {
                    return e + int(std::strlen(pat));
                }
            }
        }
        return e;
    };

    auto word_core = [&](int i) -> int {
        // Branch A: upper_ascii* lower_ascii+ (greedy, with backtracking)
        int upper_run = 0;
        while (i + upper_run < n && upper_ascii(i + upper_run)) ++upper_run;
        for (int k = upper_run; k >= 0; --k) {
            const int p = i + k;
            if (p < n && lower_ascii(p)) {
                int q = p;
                while (q < n && lower_ascii(q)) ++q;
                return contraction_end(q);
            }
        }
        // Branch B: upper_ascii+ lower_ascii*
        if (upper_run >= 1) {
            int q = i + upper_run;
            while (q < n && lower_ascii(q)) ++q;
            return contraction_end(q);
        }
        return -1;
    };

    auto word_at = [&](int i) -> int {
        if (i >= n) return -1;
        const bool prefix = !(cps[i] == '\r' || cps[i] == '\n' || is_let[i] || is_num[i]);
        if (prefix && i + 1 < n) {
            const int e = word_core(i + 1);
            if (e != -1) return e;
        }
        return word_core(i);
    };

    int i = 0;
    while (i < n) {
        int e = -1;

        // 1. tekken_words_c
        e = word_at(i);

        // 2. \p{N}{1,3}
        if (e == -1 && is_num[i]) {
            e = i;
            while (e < n && is_num[e] && e - i < 3) ++e;
        }

        // 3. ' ?[^\s\p{L}\p{N}]+[\r\n/]*'
        if (e == -1) {
            int j = i;
            bool lead_space = false;
            if (cps[j] == ' ') { ++j; lead_space = true; }
            if (j < n && !is_sp[j] && !is_let[j] && !is_num[j]) {
                int q = j;
                while (q < n && !is_sp[q] && !is_let[q] && !is_num[q]) ++q;
                while (q < n && (cps[q] == '\r' || cps[q] == '\n' || cps[q] == '/')) ++q;
                e = q;
            }
            (void)lead_space;
        }

        // 4. whitespace: \\s*[\\r\\n]+ | \\s+(?!\\S) | \\s+
        if (e == -1 && is_sp[i]) {
            int j = i;
            while (j < n && is_sp[j]) ++j;
            int last_nl = -1;
            for (int k = i; k < j; ++k) {
                if (cps[k] == '\r' || cps[k] == '\n') last_nl = k;
            }
            if (last_nl >= 0) e = last_nl + 1;
            else if (j == n) e = j;
            else e = (j - i >= 2) ? j - 1 : j;
        }

        if (e == -1 || e <= i) e = i + 1;
        encode_pretoken(text.substr(offs[i], offs[e] - offs[i]), out);
        i = e;
    }
}

std::vector<int> Tokenizer::encode(const std::string& text, bool add_bos,
                                   bool parse_special) const {
    std::vector<int> out;
    if (add_bos) out.push_back(bos_);
    if (text.empty()) return out;

    if (!parse_special) {
        encode_normal(text, out);
        return out;
    }

    size_t last = 0;
    size_t pos = 0;
    while (pos + 1 < text.size()) {
        if (text[pos] == '<' && text[pos + 1] == '|') {
            const size_t end = text.find("|>", pos + 2);
            if (end != std::string::npos) {
                const std::string cand = text.substr(pos, end + 2 - pos);
                auto it = control_map_.find(cand);
                if (it != control_map_.end()) {
                    if (pos > last) encode_normal(text.substr(last, pos - last), out);
                    out.push_back(it->second);
                    pos = end + 2;
                    last = pos;
                    continue;
                }
            }
        }
        ++pos;
    }
    if (last < text.size()) encode_normal(text.substr(last), out);
    return out;
}

std::string Tokenizer::decode_token(int id, bool special) const {
    if (id < 0 || id >= int(tokens_.size())) return "";
    if (id < int(types_.size()) && types_[id] == 3) {
        return special ? tokens_[id] : "";
    }
    const std::string& s = tokens_[id];
    std::vector<uint32_t> cps;
    std::vector<size_t> offs;
    utf8_decode(s, cps, offs);
    std::string out;
    for (uint32_t cp : cps) {
        if (cp < 512 && cp_to_byte_[cp] >= 0) out.push_back(char(cp_to_byte_[cp]));
        else append_utf8(out, cp);
    }
    return out;
}

std::string Tokenizer::decode(const std::vector<int>& ids) const {
    std::string out;
    for (int id : ids) out += decode_token(id, false);
    return out;
}
