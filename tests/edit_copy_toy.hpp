// A small tokenizer for the host tests of include/ds41_edit_copy.hpp.
#pragma once
#include "../include/ds41_edit_copy.hpp"

#include <algorithm>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

// Splits as the real tokenizer does at the places the cursor relies on: a word with the space in front of it, up to
// three digits, a run of other characters.
struct Toy {
    std::unordered_map<std::string, int32_t> id;
    std::vector<std::string> tok{"", "", "", ""}; // special tokens: a tag of tool calls, and the three below
    static constexpr int32_t kEnd = 1, kUser = 2, kAssistant = 3;
    int32_t get(const std::string& s) { auto [it, isnew] = id.emplace(s, static_cast<int32_t>(tok.size())); if (isnew) tok.push_back(s); return it->second; }
    std::vector<int32_t> encode(const std::string& s) {
        std::vector<int32_t> out;
        const auto alpha = [](char c) { return ds41::edit_copy::is_alpha(static_cast<uint8_t>(c)); };
        const auto digit = [](char c) { return ds41::edit_copy::is_digit(static_cast<uint8_t>(c)); };
        for (size_t i = 0; i < s.size();) {
            size_t e = i;
            if (alpha(s[i]) || (s[i] == ' ' && i + 1 < s.size() && alpha(s[i + 1]))) { ++e; while (e < s.size() && alpha(s[e])) ++e; }
            else if (digit(s[i])) while (e < s.size() && digit(s[e]) && e - i < 3) ++e;
            else { ++e; while (e < s.size() && !alpha(s[e]) && !digit(s[e]) && s[e] != ' ' && s[e - 1] != '\n') ++e; }
            out.push_back(get(s.substr(i, e - i)));
            i = e;
        }
        return out;
    }
};
static std::string_view toy_text(void* c, int32_t id) { return static_cast<Toy*>(c)->tok[static_cast<size_t>(id)]; }
static int toy_encode(void* c, const uint8_t* s, int n, int32_t* out, int cap) {
    const auto v = static_cast<Toy*>(c)->encode(std::string(reinterpret_cast<const char*>(s), static_cast<size_t>(n)));
    if (static_cast<int>(v.size()) > cap) return -1;
    std::copy(v.begin(), v.end(), out);
    return static_cast<int>(v.size());
}
static ds41::edit_copy::Tokenizer tokenizer(Toy& toy) { return {&toy, toy_text, toy_encode, Toy::kEnd, Toy::kUser, Toy::kAssistant}; }
