#pragma once

// Paths and text. File dialogs, typed fields, CSV and JSON files give UTF-8;
// std::filesystem::path reads a std::string in the platform's narrow encoding,
// which on Windows is the system code page, so a UTF-8 name with letters
// outside ASCII names another file there (or none), and path::string() throws
// for a letter the code page lacks. These two go through UTF-8 instead.

#include <cstdint>
#include <algorithm>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace cyxwiz {

// Every character by its shortest bytes, no half of a UTF-16 pair and none past
// U+10FFFF: what the JSON of a model's file takes.
inline bool IsUtf8(std::string_view s) {
    size_t i = 0;
    while (i < s.size()) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        const size_t n = c < 0x80 ? 1 : (c >> 5) == 0x6 ? 2 : (c >> 4) == 0xE ? 3 : (c >> 3) == 0x1E ? 4 : 0;
        if (n == 0 || i + n > s.size()) return false;
        uint32_t character = n == 1 ? c : c & (0x7Fu >> n);
        for (size_t k = 1; k < n; ++k) {
            if ((static_cast<unsigned char>(s[i + k]) >> 6) != 0x2) return false;
            character = character << 6 | (static_cast<unsigned char>(s[i + k]) & 0x3Fu);
        }
        constexpr uint32_t kLeast[] = {0, 0, 0x80, 0x800, 0x10000};
        if (character < kLeast[n] || (character >= 0xD800 && character < 0xE000) || character > 0x10FFFF) return false;
        i += n;
    }
    return true;
}

inline bool AllUtf8(const std::vector<std::string>& texts) {
    return std::all_of(texts.begin(), texts.end(), [](const std::string& text) { return IsUtf8(text); });
}

// The path `text` names: UTF-8, or the platform's narrow encoding for text
// that is not valid UTF-8 (what path::string() gives on Windows).
inline std::filesystem::path PathFromText(const std::string& text) {
    if (!IsUtf8(text)) return std::filesystem::path(text);
    return std::filesystem::path(std::u8string(text.begin(), text.end()));
}

// The path as UTF-8 text, for messages, files and the GUI.
inline std::string PathText(const std::filesystem::path& path) {
    const std::u8string text = path.u8string();
    return std::string(text.begin(), text.end());
}

// The same with "/" separators on every platform.
inline std::string GenericPathText(const std::filesystem::path& path) {
    const std::u8string text = path.generic_u8string();
    return std::string(text.begin(), text.end());
}

}  // namespace cyxwiz
