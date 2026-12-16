#include "paired_speech_text.h"

#include <cyxwiz/text_processing.h>

#include <limits>

namespace cyxwiz {

std::string NormalizeSpeechText(std::string_view cell, bool lowercase) {
    const auto first = cell.find_first_not_of(" \t\r\n");
    if (first == std::string_view::npos) return {};
    std::string text(cell.substr(first, cell.find_last_not_of(" \t\r\n") - first + 1));
    return lowercase ? TextProcessing::ToLowercase(text) : text;
}

size_t SpeechCharacterCount(std::string_view text) {
    size_t count = 0;
    for (const char c : text)
        if ((static_cast<unsigned char>(c) & 0xC0) != 0x80) ++count;  // not a continuation byte
    return count;
}

std::optional<std::vector<int32_t>> ParseSpeechDurations(std::string_view cell) {
    std::vector<int32_t> durations;
    size_t i = 0;
    while (i < cell.size()) {
        if (cell[i] == ' ' || cell[i] == '\t') {
            ++i;
            continue;
        }
        int64_t value = 0;
        size_t digits = 0;
        while (i < cell.size() && cell[i] != ' ' && cell[i] != '\t') {
            if (cell[i] < '0' || cell[i] > '9') return std::nullopt;
            value = value * 10 + (cell[i] - '0');
            if (value > std::numeric_limits<int32_t>::max()) return std::nullopt;
            ++digits;
            ++i;
        }
        if (digits == 0) return std::nullopt;
        durations.push_back(static_cast<int32_t>(value));
    }
    return durations;
}

std::string SpeechDurationsText(const std::vector<int32_t>& durations) {
    std::string text;
    for (const int32_t d : durations) text += (text.empty() ? "" : " ") + std::to_string(d);
    return text;
}

}  // namespace cyxwiz
