#pragma once

// Normalize's one rule for a std it cannot divide by (0, below 0, not a
// number): divide by 1, still subtracting the mean. A feature whose std is 0
// holds one value, so it becomes 0 like every centred feature (scikit-learn's
// StandardScaler treats a constant column so) instead of passing through raw,
// possibly far from 0, beside features scaled to about 1. Every batcher and
// the helper that scales raw rows outside training
// (model_input_normalization.h) take their divisor from here, so a row is
// scaled alike in training, Run Test and the plots. A typed std of 0 or below
// is refused at Compile, and a measured std of 0 before the run
// (normalize_from_training.h): this covers what reaches a batcher otherwise
// (a model saved before those checks, a direct caller). Per: Each column keeps
// std 1 for a constant column when it measures, the same result.

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace cyxwiz {

inline float NormalizeDivisor(float std_dev) {
    return std::isfinite(std_dev) && std_dev > 0.0f ? std_dev : 1.0f;
}

// Why Each column's values do not fit rows whose feature columns are
// `names`: they were measured on `measured`, and the first column that
// differs is named. "" when they match, or when either side is not known or
// the widths differ (the count is checked on its own). The one name check
// for the table batchers (TableNormalize) and the model's own scaling of raw
// rows (NormalizeModelInput).
inline std::string ColumnNamesChange(const std::vector<std::string>& measured, const std::vector<std::string>& names) {
    if (measured.empty() || measured.size() != names.size()) return {};
    for (size_t c = 0; c < names.size(); ++c) {
        if (measured[c] == names[c]) continue;
        return "Normalize's values are for other columns: feature column " + std::to_string(c + 1) + " was '" +
               measured[c] + "' when they were measured, and is '" + names[c] +
               "' in this table. Use a table with the same feature columns in the same order";
    }
    return {};
}

// A table's Normalize as both table batchers apply it to their row-major
// [rows, columns] values: one pair for every value, or one pair per feature
// column (Per: Each column, gap 20 of TOFIX270), each divisor by the rule
// above.
struct TableNormalize {
    bool active = false;
    float mean = 0.0f;
    float scale = 1.0f;
    std::vector<float> column_mean, column_scale;  // empty: the one pair

    // The role transform's values for rows of `columns` feature columns: one
    // pair per column when `per_column` and measured (`means` / `stds`; a
    // batcher made before the run measures holds none yet), else the one
    // pair, whatever channel values the transform holds (an image's, never a
    // table's). Throws std::invalid_argument, in the user's words, when the
    // column values are not one per column, or when both the names they were
    // measured on (`measured_names`) and the table's (`names`) are known and
    // differ: a table with the same width but other or reordered columns
    // would take another column's pair.
    void Set(float one_mean, float one_std, bool per_column, const std::vector<float>& means,
             const std::vector<float>& stds, size_t columns, const std::vector<std::string>& measured_names = {},
             const std::vector<std::string>& names = {}) {
        per_column = per_column && !means.empty();
        if (per_column && (means.size() != columns || stds.size() != columns))
            throw std::invalid_argument("Normalize has values for " + std::to_string(means.size()) +
                                        " columns, but the table has " + std::to_string(columns) +
                                        " feature columns");
        if (per_column)
            if (const std::string change = ColumnNamesChange(measured_names, names); !change.empty())
                throw std::invalid_argument(change);
        active = true;
        mean = one_mean;
        scale = NormalizeDivisor(one_std);
        column_mean.clear();
        column_scale.clear();
        if (!per_column) return;
        column_mean = means;
        for (const float s : stds) column_scale.push_back(NormalizeDivisor(s));
    }

    // (x - mean) / std in place over `count` values, rows of `columns`.
    void Apply(float* values, size_t count, size_t columns) const {
        if (!active) return;
        if (column_mean.empty() || columns == 0) {
            for (size_t i = 0; i < count; ++i) values[i] = (values[i] - mean) / scale;
            return;
        }
        for (size_t row = 0; row < count; row += columns) {
            float* v = values + row;
            const size_t width = count - row < columns ? count - row : columns;
            for (size_t c = 0; c < width; ++c) v[c] = (v[c] - column_mean[c]) / column_scale[c];
        }
    }
};

}  // namespace cyxwiz
