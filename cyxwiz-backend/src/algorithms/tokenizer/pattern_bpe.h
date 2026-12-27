#pragma once

// Byte BPE by settings (BPEPatternSettings): added tokens are found first, what
// lies between them is normalized, cut by the split patterns, and merged.

#include "cyxwiz/tokenizer.h"
#include "split_pattern.h"

#include <array>
#include <bitset>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace cyxwiz {

struct PatternBPE {
    struct Added {
        std::string text;
        int id = 0;
        bool special = true;
    };
    struct AddedTokens {
        std::vector<Added> tokens;  // the longest first
        std::bitset<256> starts;    // the first byte of each
    };

    BPEPatternSettings settings;
    std::vector<split_pattern::Split> splits;
    std::array<int, 256> byte_ids{};                         // -1: the vocabulary has no such byte
    std::unordered_map<uint64_t, std::pair<int, int>> ranks; // left << 32 | right -> {rank, result}
    AddedTokens before, after;                               // looked for before and after the normalizer
    std::vector<bool> special;                               // by id: Decode leaves it out

    // The parts as one text; special tokens count in the parts that allow them.
    std::vector<int> Encode(const std::vector<TextPart>& parts, const std::function<void()>& check) const;

private:
    struct Part {
        int id, next, previous;
    };
    struct Join {  // two neighbours that can become one token
        int rank, place, left, right, result;
        bool operator<(const Join& other) const {  // std::push_heap keeps the largest on top
            return rank != other.rank ? rank > other.rank : place > other.place;
        }
    };
    struct Buffers {
        std::vector<Part> parts;
        std::vector<Join> joins;
    };
    void EncodePiece(std::string_view piece, std::vector<int>& ids, Buffers& buffers) const;
};

// The settings as one line of JSON. Reading refuses a key or value it does not know.
std::string WritePatternSettings(const BPEPatternSettings& settings);
bool ReadPatternSettings(const std::string& line, BPEPatternSettings& settings, std::string& error);

}  // namespace cyxwiz
