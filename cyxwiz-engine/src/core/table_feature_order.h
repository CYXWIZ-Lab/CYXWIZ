#pragma once

#include "graph_compiler.h"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace cyxwiz {

// Input positions belong to the weights, even with no Normalize or a single
// shared mean and scale. The table batcher's selection excludes the targets
// and non-feature roles. A checkpoint stores it in preparation.json.
inline constexpr const char* kTableFeatureOrder = "table_feature_order";

inline const std::vector<std::string>& TrainedFeatureNames(const TrainingConfiguration& source) {
    static const std::vector<std::string> unknown;
    if (const auto* step = FindFittedStep(source.fitted_steps, kTableFeatureOrder)) {
        const auto names = step->text.find("columns");
        return names == step->text.end() ? unknown : names->second;
    }
    // Older checkpoints only recorded names for per-column statistics.
    return source.preprocessing.norm_per_column ? source.preprocessing.norm_channel_names : unknown;
}

// Throws with the first column that differs, also where their numbers do.
inline void CheckTableFeatureOrder(const std::vector<std::string>& expected, const std::vector<std::string>& actual,
                                  const std::string& role) {
    if (expected.empty() || expected == actual) return;
    const size_t at = static_cast<size_t>(
        std::mismatch(expected.begin(), expected.end(), actual.begin(), actual.end()).first - expected.begin());
    const std::string number = std::to_string(at + 1);
    if (expected.size() != actual.size())
        throw std::invalid_argument(role + " has " + std::to_string(actual.size()) +
                                    " feature columns, but the model trained on " + std::to_string(expected.size()) +
                                    (at < actual.size() ? ": column " + number + " is '" + actual[at] + "'"
                                                        : ": column " + number + ", '" + expected[at] + "', is missing"));
    throw std::invalid_argument(role + " feature column " + number + " is '" + actual[at] +
                                "', but the model trained on '" + expected[at] +
                                "'. Use the same feature columns in the same order");
}

inline void ValidateTableFeatureNames(const std::vector<std::string>& names) {
    std::unordered_set<std::string_view> seen;
    seen.reserve(names.size());
    for (const auto& name : names) {
        if (name.empty()) throw std::invalid_argument("A table feature has no column name");
        if (!seen.insert(name).second)
            throw std::invalid_argument("The table has more than one feature named '" + name + "'");
    }
}

// A v2 checkpoint records these steps before its graph is rebuilt. Older
// checkpoints may have only the column list on Normalize, or neither list.
inline const std::vector<std::string>* CheckedTableFeatureOrder(const std::vector<FittedStep>& steps) {
    const std::vector<std::string>* order = nullptr;
    const std::vector<std::string>* measured = nullptr;
    for (const auto& step : steps) {
        if (step.kind == kTableFeatureOrder) {
            if (order) throw std::invalid_argument("The checkpoint has two table feature orders");
            const auto columns = step.text.find("columns");
            if (columns == step.text.end() || columns->second.empty())
                throw std::invalid_argument("The checkpoint's table feature order has no columns");
            order = &columns->second;
            ValidateTableFeatureNames(*order);
        } else if (step.kind == kNormalizeTrainingStatistics) {
            const auto columns = step.text.find("columns");
            if (columns != step.text.end() && !columns->second.empty()) measured = &columns->second;
        }
    }
    if (order && measured) CheckTableFeatureOrder(*order, *measured, "Checkpoint Normalize");
    return order ? order : measured;
}

}  // namespace cyxwiz
