#include "words.h"

#include <cstdio>

namespace cyxwiz::text_runtime {

void WriteWords(const char* text, uint64_t text_bytes, char* words, uint64_t words_bytes) {
    if (words == nullptr || words_bytes == 0) return;
    uint64_t count = text_bytes;
    if (count > words_bytes - 1) {
        count = words_bytes - 1;
        // Back to the start of the character the cut falls into: its later bytes are 10xxxxxx
        while (count > 0 && (static_cast<unsigned char>(text[count]) & 0xC0u) == 0x80u) --count;
    }
    for (uint64_t i = 0; i < count; ++i) words[i] = text[i];
    words[count] = '\0';
}

bool IsUtf8(std::string_view text) {
    size_t i = 0;
    const auto follows = [&](size_t at, unsigned low, unsigned high) {
        if (at >= text.size()) return false;
        const auto byte = static_cast<unsigned char>(text[at]);
        return byte >= low && byte <= high;
    };
    while (i < text.size()) {
        const auto first = static_cast<unsigned char>(text[i]);
        if (first < 0x80) {
            i += 1;
        } else if (first >= 0xC2 && first <= 0xDF) {
            if (!follows(i + 1, 0x80, 0xBF)) return false;
            i += 2;
        } else if (first >= 0xE0 && first <= 0xEF) {
            // No longer form of a shorter character, no half of a surrogate pair
            const unsigned low = first == 0xE0 ? 0xA0u : 0x80u;
            const unsigned high = first == 0xED ? 0x9Fu : 0xBFu;
            if (!follows(i + 1, low, high) || !follows(i + 2, 0x80, 0xBF)) return false;
            i += 3;
        } else if (first >= 0xF0 && first <= 0xF4) {
            const unsigned low = first == 0xF0 ? 0x90u : 0x80u;
            const unsigned high = first == 0xF4 ? 0x8Fu : 0xBFu;
            if (!follows(i + 1, low, high) || !follows(i + 2, 0x80, 0xBF) || !follows(i + 3, 0x80, 0xBF)) return false;
            i += 4;
        } else {
            return false;
        }
    }
    return true;
}

std::string BytesText(uint64_t bytes) {
    static constexpr const char* kUnits[] = {"KB", "MB", "GB", "TB", "PB", "EB"};
    const std::string exact = std::to_string(bytes) + (bytes == 1 ? " byte" : " bytes");
    if (bytes < 1024) return exact;
    double amount = static_cast<double>(bytes) / 1024.0;
    size_t unit = 0;
    while (amount >= 1024.0 && unit + 1 < sizeof(kUnits) / sizeof(kUnits[0])) {
        amount /= 1024.0;
        ++unit;
    }
    char text[64];
    std::snprintf(text, sizeof(text), "%.2f %s", amount, kUnits[unit]);
    return std::string(text) + " (" + exact + ")";
}

}  // namespace cyxwiz::text_runtime
