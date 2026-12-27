#pragma once

// The Unicode the split patterns of tokenizer files need: general categories
// (\p{L}, \p{Nd}), white space (\s) and canonical composition (NFC). Its own tables
// (unicode_tables.inc), so the backend, the Python package and the SDK give
// the same token ids on every system.

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace cyxwiz::unicode {

// A byte that is no part of a valid UTF-8 sequence: kInvalid + the byte.
constexpr uint32_t kInvalid = 0x110000;

struct Scalar {
    uint32_t code = 0;
    size_t bytes = 0;  // 1 for an invalid byte
};

// The character at `offset` (< text.size()). Overlong forms and surrogates are invalid.
Scalar Read(std::string_view text, size_t offset);
void Append(std::string& text, uint32_t code);

// Unicode's general categories; an invalid byte is Cn (not assigned).
enum class Category : uint8_t {
    Lu, Ll, Lt, Lm, Lo, Mn, Mc, Me, Nd, Nl, No, Pc, Pd, Ps, Pe, Pi, Pf, Po, Sm, Sc, Sk, So, Zs, Zl, Zp, Cc, Cf, Cs, Co, Cn
};
Category CategoryOf(uint32_t code);
// The categories "L", "Lu", "Nd" name, a bit each; 0 when there is no such category.
uint32_t CategoryMask(std::string_view name);
bool IsWhiteSpace(uint32_t code);

// Canonical composition; invalid bytes stay as they are.
std::string ToNfc(const std::string& text);

}  // namespace cyxwiz::unicode
