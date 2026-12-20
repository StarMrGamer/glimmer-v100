#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

class Tokenizer {
public:
    Tokenizer(const std::vector<std::string>& tokens,
              const std::vector<std::string>& merges,
              const std::vector<int32_t>& token_types,
              int bos_id);

    std::vector<int> encode(const std::string& text, bool add_bos = true,
                            bool parse_special = true) const;

    std::string decode(const std::vector<int>& ids) const;
    std::string decode_token(int id, bool special = false) const;

    int bos() const { return bos_; }
    int eos() const { return eos_; }
    int eot() const { return eot_; }
    int vocab_size() const { return int(tokens_.size()); }

private:
    std::vector<std::string> tokens_;
    std::vector<std::string> merges_;
    std::vector<int32_t> types_;

    std::unordered_map<std::string, int> token_to_id_;
    std::unordered_map<std::string, int> merge_rank_;
    std::unordered_map<std::string, int> control_map_;

    uint32_t byte_to_cp_[256]{};
    int cp_to_byte_[512]{};

    int bos_ = 200000, eos_ = 200001, eot_ = 200008;

    void encode_normal(const std::string& text, std::vector<int>& out) const;
    void encode_pretoken(const std::string& raw, std::vector<int>& out) const;
};
