#include "preference_presentation.h"

#include <cmath>
#include <unordered_map>
#include <unordered_set>
#include <cstdio>

namespace cyxwiz::preference {
namespace {
std::string Metric(const std::optional<double>& value, const char* format) {
    if (!value || !std::isfinite(*value)) return "No data";
    char buffer[64]{};
    std::snprintf(buffer, sizeof(buffer), format, *value);
    return buffer;
}
}  // namespace

int UniqueTokenizer(int loss, const std::vector<std::pair<int, int>>& edges, const std::vector<int>& tokenizers) {
    std::unordered_multimap<int, int> upstream;
    for (const auto& [from, to] : edges) upstream.emplace(to, from);
    std::vector<int> pending{loss};
    std::unordered_set<int> seen{loss};
    while (!pending.empty()) {
        const auto [first, last] = upstream.equal_range(pending.back());
        pending.pop_back();
        for (auto it = first; it != last; ++it)
            if (seen.insert(it->second).second) pending.push_back(it->second);
    }
    int result = -1;
    for (int id : tokenizers) {
        if (!seen.count(id)) continue;
        if (result >= 0) return -1;
        result = id;
    }
    return result;
}

double LogitMiB(int batch, int context, size_t vocabulary) {
    if (batch < 1 || context < 1) return 0;
    return static_cast<double>(batch) * context * static_cast<double>(vocabulary) * 4.0 / 1048576.0;
}

Summary Describe(const Split& split) {
    return {Metric(split.loss, "%.5f"), Metric(split.margin, "%+.5f"),
            Metric(split.gains_percent, "%.1f%%"), Metric(split.token_percent, "%.2f%%")};
}
}  // namespace cyxwiz::preference
