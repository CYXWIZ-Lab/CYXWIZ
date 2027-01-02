#pragma once

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace cyxwiz::preference {

inline constexpr char kGainHelp[] =
    "Share of pairs where the chosen answer gained ground against the rejected answer compared with the "
    "frozen reference. Ties do not count. Both models may still favor the rejected answer.";
inline constexpr char kMarginHelp[] =
    "Mean change in the chosen minus rejected log probability gap from the frozen reference. "
    "Each answer sums only its supervised tokens.";

struct Columns {
    std::string_view text, document, split, label, chosen, rejected;
};

// Shared by the editor and the Arrow operator. A null result permits Apply.
inline const char* ColumnError(bool causal, const Columns& c) {
    if (causal && (c.text.empty() || c.document.empty() || c.split.empty() ||
                   c.text == c.document || c.text == c.split || c.document == c.split || !c.label.empty()))
        return "Causal windows require distinct text/document_id_col/split_col and no classification label_col";
    const auto collides = [&](std::string_view s) {
        return s == c.text || s == c.document || s == c.split;
    };
    if (!c.chosen.empty() && (!causal || collides(c.chosen)))
        return "TextTokenizer: target_text_col requires causal_windows and a column distinct from text/document_id_col/split_col";
    if (!c.rejected.empty() && (c.chosen.empty() || c.rejected == c.chosen || collides(c.rejected)))
        return "TextTokenizer: rejected_text_col requires target_text_col and a column distinct from text/target_text_col/document_id_col/split_col";
    return nullptr;
}

int UniqueTokenizer(int loss, const std::vector<std::pair<int, int>>& edges, const std::vector<int>& tokenizers);
double LogitMiB(int batch, int context, size_t vocabulary);

struct Run {
    std::string reference, device, beta;
    std::vector<std::string> layers;
    int batch_size = 0;
    float learning_rate = 0;
};

struct Split {
    size_t pairs = 0;
    std::optional<double> loss, margin, gains_percent, token_percent;
};

struct Summary {
    std::string loss, margin, gains, tokens;
};
Summary Describe(const Split& split);
}  // namespace cyxwiz::preference
