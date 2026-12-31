// utf8_text.h - text from outside, for whoever takes valid UTF-8 only: a message
// with one other byte in it does not arrive at all.
#pragma once

#include <cstddef>
#include <string>

namespace cyxwiz::servernode::core {

// `text` with a '?' for each byte that is no part of a UTF-8 character. A system,
// a library or a file can name things in another encoding.
inline std::string Utf8(const std::string& text) {
    std::string valid;
    valid.reserve(text.size());
    for (std::size_t i = 0; i < text.size();) {
        const auto lead = static_cast<unsigned char>(text[i]);
        const std::size_t length = lead < 0x80 ? 1 : lead >= 0xC2 && lead < 0xE0 ? 2 : (lead & 0xF0) == 0xE0 ? 3
                                 : lead >= 0xF0 && lead < 0xF5 ? 4 : 0;
        bool whole = length > 0 && i + length <= text.size();
        for (std::size_t k = 1; whole && k < length; ++k) whole = (static_cast<unsigned char>(text[i + k]) & 0xC0) == 0x80;
        if (whole && length > 2) {
            const auto second = static_cast<unsigned char>(text[i + 1]);
            whole = !(lead == 0xE0 && second < 0xA0) && !(lead == 0xED && second > 0x9F) &&
                    !(lead == 0xF0 && second < 0x90) && !(lead == 0xF4 && second > 0x8F);
        }
        if (whole) valid.append(text, i, length);
        else valid += '?';
        i += whole ? length : 1;
    }
    return valid;
}

}  // namespace cyxwiz::servernode::core
