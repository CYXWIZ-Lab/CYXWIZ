#pragma once

#include "gradient_boosting_model.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace cyxwiz {

// How one tree grows on the gradients (g) and second derivatives (h) of a loss.
struct GradientTreeOptions {
    int max_depth = 3;
    int min_samples_split = 2;
    int min_samples_leaf = 1;
    double min_child_weight = 0.0;  // least sum of h in a child; 0 = no limit
    double l2 = 0.0;                // lambda on leaf values
    double colsample = 1.0;         // share of the features one tree may split on
};

// Fits regression trees on one feature table for any loss that gives per-row g and h (TOFIX274).
// The constructor sorts each feature's rows once; every tree fitted afterwards sweeps those orders with
// running sums, so a tree level costs rows x features instead of a new sort or partition per threshold.
// The table is kept by reference: it must outlive the learner and must not change while it is used.
class GradientTreeLearner {
public:
    explicit GradientTreeLearner(const std::vector<std::vector<double>>& features);  // rows x features

    // One tree from per-row g and h at the current scores. Node value -G / (H + l2); a split's gain is
    // GL^2 / (HL + l2) + GR^2 / (HR + l2) - G^2 / (H + l2). With h = 1 and l2 = 0 these are the mean
    // residual and the drop in squared error of the classic boosting tree.
    // A node splits on the first split, in (feature, threshold) order, with the largest gain; gains
    // that differ by less than a billionth of the node's sum of g^2 / (mean h + l2) count as equal, and one
    // that small as none (a leaf), so splits that are equal up to rounding are not told apart by it.
    // `rows`: the rows this tree learns from, a row listed twice counting twice (row sampling is the
    // caller's); empty = every row. `column_seed` draws the tree's features when colsample < 1.
    GradientBoostingRegressionTree Fit(const std::vector<double>& g,
                                       const std::vector<double>& h,
                                       const GradientTreeOptions& options,
                                       const std::vector<size_t>& rows = {},
                                       uint64_t column_seed = 0) const;

private:
    const std::vector<std::vector<double>>* features_ = nullptr;
    size_t feature_count_ = 0;
    // Per feature: every row index sorted by that feature's value, ties by row index, NaN last.
    std::vector<std::vector<uint32_t>> sorted_rows_;
};

} // namespace cyxwiz
