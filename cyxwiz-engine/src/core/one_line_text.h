#pragma once

#include <cstddef>
#include <string>

namespace cyxwiz {

// UTF-8 text on one line: every control character (a line break, a tab, a
// terminal's escape code) becomes one space, so the number of characters stays
// the same.
inline std::string OneLineText(const std::string& text) {
    std::string line;
    line.reserve(text.size());
    for (size_t i = 0; i < text.size(); ++i) {
        const auto c = static_cast<unsigned char>(text[i]);
        const unsigned char next = i + 1 < text.size() ? static_cast<unsigned char>(text[i + 1]) : 0;
        if (c == 0xC2 && next >= 0x80 && next < 0xA0) {  // U+0080 to U+009F, two bytes
            line += ' ';
            ++i;
        } else {
            line += c < 0x20 || c == 0x7F ? ' ' : text[i];
        }
    }
    return line;
}

}  // namespace cyxwiz
