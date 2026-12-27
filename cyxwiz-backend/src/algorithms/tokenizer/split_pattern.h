#pragma once

// The split patterns of tokenizer files. A file says how a text is cut into
// pieces with regular expressions over Unicode categories; this runs them as
// they stand, so no tokenizer needs code of its own.
//
// The syntax: | () (?:) (?i:) (?i) (?=) (?!) (?>), classes [..] [^..], ranges,
// \s \S \d \D \w \W, \p{L} \p{Lu} \P{..}, \r \n \t \f \v \xHH \x{..} \uHHHH, the dot,
// and ? * + {m} {m,} {m,n}, lazy (??) or possessive (?+, *+, ++). Anything else
// is refused with its place, not guessed.

#include <bitset>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace cyxwiz::split_pattern {

class Pattern {
public:
    // False with the reason; the pattern is then left as it was.
    static bool Compile(std::string_view source, Pattern& pattern, std::string& error);

    // The places a match can still go back to; kept by the caller from match to match.
    using Ways = std::vector<std::pair<int, size_t>>;

    // The end of the match that starts at `at`, npos when there is none.
    // Throws when a match takes more than kMostSteps.
    size_t Match(std::string_view text, size_t at, Ways& ways) const;

    static constexpr size_t npos = static_cast<size_t>(-1);
    static constexpr size_t kMostSteps = 200'000'000;

private:
    friend class Compiler;

    struct Item {
        enum class Kind { Range, Categories, WhiteSpace } kind = Kind::Range;
        bool negated = false;
        uint32_t first = 0, last = 0;  // Range
        uint32_t categories = 0;       // Categories: a bit each
    };
    struct Set {
        std::vector<Item> items;
        bool negated = false;
        bool any_case = false;
        std::bitset<128> ascii;
        bool Has(uint32_t code) const;
        bool HasExact(uint32_t code) const;
    };
    struct Step {
        // Take: one character of a set. Fork: first `to`, then `other`. Ahead and
        // Atomic: the steps up to their own Accept are matched first, then `to`.
        enum class Op { Take, Fork, Jump, Ahead, NotAhead, Atomic, Accept } op = Op::Accept;
        int set = 0;
        int to = 0;
        int other = 0;
    };

    size_t Run(std::string_view text, size_t at, int from, size_t& steps, Ways& ways) const;

    std::vector<Set> sets_;
    std::vector<Step> steps_;
};

// What a split does with the pieces its pattern matches.
enum class Behavior { Isolated, Removed, Contiguous, MergedWithPrevious, MergedWithNext };

struct Split {
    Pattern pattern;
    Behavior behavior = Behavior::Isolated;
    bool invert = false;  // the pattern matches what lies between the pieces
};

// `text` cut by each split in turn, every piece as a text of its own.
std::vector<std::string_view> Pieces(std::string_view text, const std::vector<Split>& splits);

}  // namespace cyxwiz::split_pattern
