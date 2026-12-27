#include "unicode_text.h"

#include <algorithm>
#include <iterator>
#include <utility>
#include <vector>

namespace cyxwiz::unicode {
namespace {

struct CodeRange { uint32_t first, last; };
struct ValueRange { uint32_t first, last, value; };
struct Decomposition { uint32_t code, first, second; };  // second 0: a single character
struct Composition { uint32_t first, second, code; };

#include "unicode_tables.inc"

template <class Range, size_t N>
const Range* Find(const Range (&table)[N], uint32_t code) {
    const Range* after = std::upper_bound(std::begin(table), std::end(table), code,
                                          [](uint32_t value, const Range& range) { return value < range.first; });
    if (after == std::begin(table)) return nullptr;
    const Range* range = after - 1;
    return code <= range->last ? range : nullptr;
}

uint32_t CombiningClass(uint32_t code) {
    if (code < 0x300) return 0;
    const ValueRange* range = Find(kCombiningClasses, code);
    return range ? range->value : 0;
}

// Hangul syllables are composed by arithmetic (Unicode 3.12).
constexpr uint32_t kSBase = 0xAC00, kLBase = 0x1100, kVBase = 0x1161, kTBase = 0x11A7;
constexpr uint32_t kLCount = 19, kVCount = 21, kTCount = 28, kSCount = kLCount * kVCount * kTCount;

void Decompose(uint32_t code, std::vector<uint32_t>& out) {
    if (code < 0xC0) {
        out.push_back(code);
        return;
    }
    if (code >= kSBase && code < kSBase + kSCount) {
        const uint32_t index = code - kSBase;
        out.push_back(kLBase + index / (kVCount * kTCount));
        out.push_back(kVBase + index % (kVCount * kTCount) / kTCount);
        if (index % kTCount) out.push_back(kTBase + index % kTCount);
        return;
    }
    const auto* found = std::lower_bound(std::begin(kDecompositions), std::end(kDecompositions), code,
                                         [](const Decomposition& row, uint32_t value) { return row.code < value; });
    if (found == std::end(kDecompositions) || found->code != code) {
        out.push_back(code);
        return;
    }
    Decompose(found->first, out);
    if (found->second) Decompose(found->second, out);
}

// 0 when the pair does not compose.
uint32_t Compose(uint32_t first, uint32_t second) {
    if (first >= kLBase && first < kLBase + kLCount && second >= kVBase && second < kVBase + kVCount)
        return kSBase + ((first - kLBase) * kVCount + second - kVBase) * kTCount;
    if (first >= kSBase && first < kSBase + kSCount && (first - kSBase) % kTCount == 0 && second > kTBase &&
        second < kTBase + kTCount)
        return first + second - kTBase;
    const auto key = std::make_pair(first, second);
    const auto* found = std::lower_bound(
        std::begin(kCompositions), std::end(kCompositions), key,
        [](const Composition& row, const auto& value) { return std::make_pair(row.first, row.second) < value; });
    return found != std::end(kCompositions) && found->first == first && found->second == second ? found->code : 0;
}

}  // namespace

Scalar Read(std::string_view text, size_t offset) {
    const auto first = static_cast<unsigned char>(text[offset]);
    if (first < 0x80) return {first, 1};
    const Scalar invalid{kInvalid + first, 1};
    size_t size = 0;
    uint32_t code = 0, minimum = 0;
    if (first >= 0xC2 && first <= 0xDF) { size = 2; code = first & 0x1F; minimum = 0x80; }
    else if (first >= 0xE0 && first <= 0xEF) { size = 3; code = first & 0x0F; minimum = 0x800; }
    else if (first >= 0xF0 && first <= 0xF4) { size = 4; code = first & 0x07; minimum = 0x10000; }
    if (size == 0 || size > text.size() - offset) return invalid;
    for (size_t i = 1; i < size; ++i) {
        const auto next = static_cast<unsigned char>(text[offset + i]);
        if ((next & 0xC0) != 0x80) return invalid;
        code = (code << 6) | (next & 0x3F);
    }
    if (code < minimum || code > 0x10FFFF || (code >= 0xD800 && code <= 0xDFFF)) return invalid;
    return {code, size};
}

void Append(std::string& text, uint32_t code) {
    const auto put = [&text](uint32_t byte) { text.push_back(static_cast<char>(byte)); };
    if (code >= kInvalid) {
        put(code - kInvalid);
    } else if (code < 0x80) {
        put(code);
    } else if (code < 0x800) {
        put(0xC0 | code >> 6);
        put(0x80 | (code & 0x3F));
    } else if (code < 0x10000) {
        put(0xE0 | code >> 12);
        put(0x80 | (code >> 6 & 0x3F));
        put(0x80 | (code & 0x3F));
    } else {
        put(0xF0 | code >> 18);
        put(0x80 | (code >> 12 & 0x3F));
        put(0x80 | (code >> 6 & 0x3F));
        put(0x80 | (code & 0x3F));
    }
}

Category CategoryOf(uint32_t code) {
    const ValueRange* range = Find(kCategories, code);
    return range ? static_cast<Category>(range->value) : Category::Cn;
}

uint32_t CategoryMask(std::string_view name) {
    static constexpr std::string_view kNames[] = {"Lu", "Ll", "Lt", "Lm", "Lo", "Mn", "Mc", "Me", "Nd", "Nl",
                                                  "No", "Pc", "Pd", "Ps", "Pe", "Pi", "Pf", "Po", "Sm", "Sc",
                                                  "Sk", "So", "Zs", "Zl", "Zp", "Cc", "Cf", "Cs", "Co", "Cn"};
    uint32_t mask = 0;
    if (name.empty() || name.size() > 2) return 0;
    for (size_t i = 0; i < std::size(kNames); ++i)
        if (kNames[i].substr(0, name.size()) == name) mask |= 1u << i;
    return mask;
}

bool IsWhiteSpace(uint32_t code) {
    if (code < 0x80) return code == ' ' || (code >= '\t' && code <= '\r');
    return Find(kWhiteSpace, code) != nullptr;
}

std::string ToNfc(const std::string& text) {
    // Below U+0300 every text is composed already.
    if (std::none_of(text.begin(), text.end(), [](char c) { return static_cast<unsigned char>(c) >= 0xCC; })) return text;
    std::vector<uint32_t> codes;
    codes.reserve(text.size());
    for (size_t at = 0; at < text.size();) {
        const Scalar scalar = Read(text, at);
        Decompose(scalar.code, codes);
        at += scalar.bytes;
    }
    // Marks in canonical order: stable, by class, between two starters
    for (size_t at = 0; at < codes.size();) {
        if (CombiningClass(codes[at]) == 0) {
            ++at;
            continue;
        }
        size_t end = at;
        while (end < codes.size() && CombiningClass(codes[end]) != 0) ++end;
        std::stable_sort(codes.begin() + static_cast<std::ptrdiff_t>(at), codes.begin() + static_cast<std::ptrdiff_t>(end),
                         [](uint32_t a, uint32_t b) { return CombiningClass(a) < CombiningClass(b); });
        at = end;
    }
    // Each mark joins the last starter unless one of its class or higher stands between them
    std::vector<uint32_t> out;
    out.reserve(codes.size());
    size_t starter = codes.size();  // none yet
    uint32_t last_class = 0;
    for (const uint32_t code : codes) {
        const uint32_t cls = CombiningClass(code);
        if (starter < out.size()) {
            const bool adjacent = starter + 1 == out.size();
            const uint32_t joined = adjacent || last_class < cls ? Compose(out[starter], code) : 0;
            if (joined) {
                out[starter] = joined;
                continue;
            }
        }
        out.push_back(code);
        if (cls == 0) starter = out.size() - 1;
        last_class = cls;
    }
    std::string result;
    result.reserve(text.size());
    for (const uint32_t code : out) Append(result, code);
    return result;
}

}  // namespace cyxwiz::unicode
