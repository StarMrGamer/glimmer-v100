#pragma once

#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <unordered_map>
#include <vector>

struct Json {
    enum Type { NUL, BOOL, NUM, STR, ARR, OBJ } type = NUL;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<Json> arr;
    std::unordered_map<std::string, Json> obj;

    const Json* get(const std::string& key) const {
        if (type != OBJ) return nullptr;
        auto it = obj.find(key);
        return it == obj.end() ? nullptr : &it->second;
    }
    bool has(const std::string& key) const { return get(key) != nullptr; }
    std::string as_str(const std::string& def = "") const { return type == STR ? str : def; }
    double as_num(double def = 0.0) const { return type == NUM ? num : def; }
    bool as_bool(bool def = false) const { return type == BOOL ? b : def; }
};

static inline void json_utf8(std::string& out, uint32_t cp) {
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

struct JsonParser {
    const std::string& s;
    size_t p = 0;
    std::string err;

    explicit JsonParser(const std::string& src) : s(src) {}

    void ws() { while (p < s.size() && (s[p] == ' ' || s[p] == '\t' || s[p] == '\n' || s[p] == '\r')) ++p; }
    bool lit(const char* t) {
        size_t n = std::char_traits<char>::length(t);
        if (s.compare(p, n, t) == 0) { p += n; return true; }
        return false;
    }
    bool parse_hex4(uint32_t& v) {
        if (p + 4 > s.size()) return false;
        v = 0;
        for (int i = 0; i < 4; ++i) {
            char c = s[p + i];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= uint32_t(c - '0');
            else if (c >= 'a' && c <= 'f') v |= uint32_t(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= uint32_t(c - 'A' + 10);
            else return false;
        }
        p += 4;
        return true;
    }
    bool parse_string(std::string& out) {
        if (p >= s.size() || s[p] != '"') { err = "expected string"; return false; }
        ++p;
        out.clear();
        while (p < s.size()) {
            unsigned char c = static_cast<unsigned char>(s[p++]);
            if (c == '"') return true;
            if (c != '\\') { out.push_back(char(c)); continue; }
            if (p >= s.size()) { err = "bad escape"; return false; }
            char e = s[p++];
            switch (e) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    uint32_t cp = 0;
                    if (!parse_hex4(cp)) { err = "bad unicode"; return false; }
                    if (cp >= 0xD800 && cp <= 0xDBFF) {
                        if (p + 2 <= s.size() && s[p] == '\\' && s[p + 1] == 'u') {
                            p += 2;
                            uint32_t lo = 0;
                            if (!parse_hex4(lo) || lo < 0xDC00 || lo > 0xDFFF) { err = "bad surrogate"; return false; }
                            cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                        }
                    }
                    json_utf8(out, cp);
                    break;
                }
                default: err = "bad escape"; return false;
            }
        }
        err = "unterminated string";
        return false;
    }
    bool parse_value(Json& out) {
        ws();
        if (p >= s.size()) { err = "eof"; return false; }
        char c = s[p];
        if (c == '{') {
            ++p; out.type = Json::OBJ;
            ws();
            if (p < s.size() && s[p] == '}') { ++p; return true; }
            while (true) {
                ws();
                std::string k;
                if (!parse_string(k)) return false;
                ws();
                if (p >= s.size() || s[p] != ':') { err = "expected :"; return false; }
                ++p;
                Json v;
                if (!parse_value(v)) return false;
                out.obj[k] = std::move(v);
                ws();
                if (p < s.size() && s[p] == ',') { ++p; continue; }
                if (p < s.size() && s[p] == '}') { ++p; return true; }
                err = "expected , or }"; return false;
            }
        }
        if (c == '[') {
            ++p; out.type = Json::ARR;
            ws();
            if (p < s.size() && s[p] == ']') { ++p; return true; }
            while (true) {
                Json v;
                if (!parse_value(v)) return false;
                out.arr.push_back(std::move(v));
                ws();
                if (p < s.size() && s[p] == ',') { ++p; continue; }
                if (p < s.size() && s[p] == ']') { ++p; return true; }
                err = "expected , or ]"; return false;
            }
        }
        if (c == '"') { out.type = Json::STR; return parse_string(out.str); }
        if (lit("true")) { out.type = Json::BOOL; out.b = true; return true; }
        if (lit("false")) { out.type = Json::BOOL; out.b = false; return true; }
        if (lit("null")) { out.type = Json::NUL; return true; }
        char* endp = nullptr;
        double v = std::strtod(s.c_str() + p, &endp);
        if (endp && endp != s.c_str() + p) {
            out.type = Json::NUM; out.num = v; p = size_t(endp - s.c_str()); return true;
        }
        err = "bad value";
        return false;
    }
};

static inline bool json_parse(const std::string& src, Json& out, std::string& err) {
    JsonParser p(src);
    if (!p.parse_value(out)) { err = p.err; return false; }
    return true;
}

static inline std::string json_escape(const std::string& in) {
    std::string out;
    out.reserve(in.size() + 16);
    for (unsigned char c : in) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(char(c));
                }
        }
    }
    return out;
}
