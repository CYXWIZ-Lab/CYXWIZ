#include "gradient_tree_learner.h"

#include "cyxwiz/portable_random.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <utility>

namespace cyxwiz {

namespace {

// A gain counts only above this share of the node's sum of g^2 / (mean h + l2): with one h for every
// row, the most its rows could gain if each had a leaf of its own. The mean, not each row's own h: a
// row whose h is almost 0 (an early event with a far lower risk than the rest, in the time-to-event
// objective) would alone make that sum, and so the floor, larger than every real gain of its node. Two
// features that cut a node into the same two groups give gains that differ only in the order their sums
// were added, and a node whose rows all carry the same g "gains" a few units in the last place however
// it is cut. So a later candidate replaces the best so far only when it is better by more than this
// floor, and a node splits only on a gain above it: splits that are equal up to rounding go to the
// first in (feature, threshold) order with every compiler, and a gain this small is no split. The floor
// is far above the rounding of these sums (at worst about rows x 1e-16 of the same scale) and far below
// a gain that moves a prediction. It is measured against g as it is, not g about its mean, so a node
// whose g differ by less than about 3e-5 of their size is a leaf.
constexpr double kGainTolerance = 1e-9;

// Grows one tree depth first, numbering nodes as the model stores them: a node, its whole left subtree,
// then its right subtree.
//
// Invariant: a node that may split owns the same slot range [begin, end) in every row list. In `order_`
// that range holds the node's rows in the node's row order (the caller's order at the root, kept by
// stable partitions), and in `by_feature_[slot]` the same rows sorted by that feature's value with NaN
// last. Splitting a node stably partitions the range of every list, so each child again owns one
// contiguous range and nothing is sorted again: a node costs its rows x the tree's features. (A node at
// the depth limit owns its range of `order_` only.)
class TreeGrower {
public:
    TreeGrower(const std::vector<std::vector<double>>& features,
               const std::vector<double>& g,
               const std::vector<double>& h,
               const GradientTreeOptions& options,
               const std::vector<size_t>& active_features,
               std::vector<uint32_t> order,
               std::vector<std::vector<uint32_t>> by_feature)
        : features_(features),
          g_(g),
          h_(h),
          options_(options),
          active_features_(active_features),
          order_(std::move(order)),
          by_feature_(std::move(by_feature)),
          goes_left_(features.size(), uint8_t{0}) {}

    std::vector<GradientBoostingRegressionNode> Run() {
        GrowNode(0, order_.size(), 0);
        return std::move(nodes_);
    }

private:
    struct BestSplit {
        bool found = false;
        size_t slot = 0;        // index into active_features_ and by_feature_
        size_t left_count = 0;  // rows of the node that go left
        double threshold = 0.0;
        double gain = 0.0;
    };

    int GrowNode(size_t begin, size_t end, int depth);
    BestSplit FindSplit(size_t begin, size_t end, double sum_g, double sum_h, double gain_floor) const;
    void Partition(std::vector<uint32_t>& list, size_t begin, size_t end);

    const std::vector<std::vector<double>>& features_;
    const std::vector<double>& g_;
    const std::vector<double>& h_;
    const GradientTreeOptions& options_;
    const std::vector<size_t>& active_features_;
    std::vector<uint32_t> order_;
    std::vector<std::vector<uint32_t>> by_feature_;
    std::vector<uint8_t> goes_left_;  // per row, set for the node being split
    std::vector<uint32_t> scratch_;
    std::vector<GradientBoostingRegressionNode> nodes_;
};

int TreeGrower::GrowNode(size_t begin, size_t end, int depth) {
    const size_t count = end - begin;

    // G and H in the node's row order: with h = 1 the value is then the very double the old mean of the
    // residuals gave, since g = -residual and the sums run in the same order (0 - G, not -G: a sum of
    // exactly 0 stays +0, as the old sum of the residuals was).
    double sum_g = 0.0;
    double sum_h = 0.0;
    double sum_g_squared = 0.0;
    for (size_t i = begin; i < end; ++i) {
        const double g = g_[order_[i]];
        sum_g += g;
        sum_h += h_[order_[i]];
        sum_g_squared += g * g;
    }
    const double denominator = sum_h + options_.l2;

    GradientBoostingRegressionNode node;
    node.value = denominator > 0.0 ? (0.0 - sum_g) / denominator : 0.0;
    const int node_index = static_cast<int>(nodes_.size());
    nodes_.push_back(node);

    // The stop rules of the classic boosting tree, kept exactly (rows <= 2 * min_samples_leaf included);
    // its "no split with a gain above 0" is FindSplit's "none above the floor". Without a positive
    // H + l2 no value or gain is defined, so such a node stays a leaf.
    if (depth >= options_.max_depth ||
        count < static_cast<size_t>(options_.min_samples_split) ||
        count <= static_cast<size_t>(options_.min_samples_leaf * 2) ||
        !(denominator > 0.0)) {
        return node_index;
    }

    const double mean_denominator = sum_h / static_cast<double>(count) + options_.l2;  // above 0, as H + l2 is
    const double gain_floor = kGainTolerance * (sum_g_squared / mean_denominator);     // see kGainTolerance
    const BestSplit split = FindSplit(begin, end, sum_g, sum_h, gain_floor);
    if (!split.found) {
        return node_index;
    }

    // The split feature's list holds the left rows first, so mark them there, then partition the lists.
    // Children at the depth limit are leaves: they read their rows for their value and no sorted list.
    const size_t middle = begin + split.left_count;
    const auto& split_rows = by_feature_[split.slot];
    for (size_t i = begin; i < end; ++i) {
        goes_left_[split_rows[i]] = static_cast<uint8_t>(i < middle);
    }
    Partition(order_, begin, end);
    if (depth + 1 < options_.max_depth) {
        for (auto& list : by_feature_) {
            Partition(list, begin, end);
        }
    }

    const int left_child = GrowNode(begin, middle, depth + 1);
    const int right_child = GrowNode(middle, end, depth + 1);

    auto& stored = nodes_[static_cast<size_t>(node_index)];
    stored.is_leaf = false;
    stored.feature_index = static_cast<int>(active_features_[split.slot]);
    stored.threshold = split.threshold;
    stored.left_child = left_child;
    stored.right_child = right_child;
    return node_index;
}

// Sweeps each feature's sorted rows once with running sums of g and h. Candidates lie between adjacent
// distinct values, in ascending order; the first candidate with the largest gain, in (feature, threshold)
// order, wins, as in the old exhaustive search, with `gain_floor` deciding what "larger" and "above 0"
// mean (see kGainTolerance).
TreeGrower::BestSplit TreeGrower::FindSplit(size_t begin, size_t end, double sum_g, double sum_h,
                                            double gain_floor) const {
    const size_t count = end - begin;
    const auto min_leaf = static_cast<size_t>(options_.min_samples_leaf);
    const double min_weight = options_.min_child_weight;
    const double parent_score = sum_g * sum_g / (sum_h + options_.l2);

    BestSplit best;
    for (size_t slot = 0; slot < by_feature_.size(); ++slot) {
        const size_t feature = active_features_[slot];
        const auto& rows = by_feature_[slot];
        double left_g = 0.0;
        double left_h = 0.0;
        double next_value = features_[rows[begin]][feature];
        for (size_t i = begin; i + 1 < end; ++i) {
            const uint32_t row = rows[i];
            const double value = next_value;
            next_value = features_[rows[i + 1]][feature];
            left_g += g_[row];
            left_h += h_[row];
            // A missing value (NaN) sorts last and always goes right, as PredictValue sends it (NaN <= t
            // is false), so a NaN never bounds a candidate.
            if (std::isnan(next_value)) {
                break;
            }
            if (!(value < next_value)) {
                continue;  // equal values cannot be separated
            }
            const size_t left_count = i + 1 - begin;
            if (left_count < min_leaf || count - left_count < min_leaf) {
                continue;
            }
            const double right_g = sum_g - left_g;
            const double right_h = sum_h - left_h;
            if (min_weight > 0.0 && (left_h < min_weight || right_h < min_weight)) {
                continue;
            }
            const double left_denominator = left_h + options_.l2;
            const double right_denominator = right_h + options_.l2;
            if (!(left_denominator > 0.0) || !(right_denominator > 0.0)) {
                continue;
            }
            const double gain = left_g * left_g / left_denominator +
                                right_g * right_g / right_denominator - parent_score;
            if (gain > best.gain + gain_floor) {
                // The midpoint, as before. When it does not land in [value, next_value) (it rounds up to
                // the upper value, or the sum overflows), the lower value itself keeps the partition
                // this sweep scored.
                double threshold = (value + next_value) * 0.5;
                if (!(threshold >= value && threshold < next_value)) {
                    threshold = value;
                }
                best = BestSplit{true, slot, left_count, threshold, gain};
            }
        }
    }
    return best;
}

// Stable, so `order_` stays in the node's row order and each feature list stays sorted.
void TreeGrower::Partition(std::vector<uint32_t>& list, size_t begin, size_t end) {
    scratch_.clear();
    size_t write = begin;
    for (size_t i = begin; i < end; ++i) {
        const uint32_t row = list[i];
        if (goes_left_[row] != 0) {
            list[write++] = row;
        } else {
            scratch_.push_back(row);
        }
    }
    std::copy(scratch_.begin(), scratch_.end(),
              list.begin() + static_cast<std::ptrdiff_t>(write));
}

} // namespace

GradientTreeLearner::GradientTreeLearner(const std::vector<std::vector<double>>& features)
    : features_(&features) {
    if (features.empty()) {
        throw std::runtime_error("GradientTreeLearner: no training rows");
    }
    // Row lists hold 32-bit indexes: half the memory of size_t on the largest tables.
    if (features.size() > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
        throw std::runtime_error("GradientTreeLearner: too many training rows");
    }
    feature_count_ = features.front().size();
    if (feature_count_ == 0) {
        throw std::runtime_error("GradientTreeLearner: no feature columns");
    }
    for (const auto& row : features) {
        if (row.size() != feature_count_) {
            throw std::runtime_error(
                "GradientTreeLearner: every row needs the same number of features");
        }
    }

    // A stable sort from row order makes the order of equal values (and so the rounding of the running
    // sums) the same with every standard library. NaN sorts last.
    sorted_rows_.resize(feature_count_);
    for (size_t feature = 0; feature < feature_count_; ++feature) {
        auto& order = sorted_rows_[feature];
        order.resize(features.size());
        std::iota(order.begin(), order.end(), uint32_t{0});
        std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
            const double left = features[a][feature];
            const double right = features[b][feature];
            return !std::isnan(left) && (std::isnan(right) || left < right);
        });
    }
}

GradientBoostingRegressionTree GradientTreeLearner::Fit(const std::vector<double>& g,
                                                        const std::vector<double>& h,
                                                        const GradientTreeOptions& options,
                                                        const std::vector<size_t>& rows,
                                                        uint64_t column_seed) const {
    const auto& features = *features_;
    const size_t row_count = features.size();
    if (g.size() != row_count || h.size() != row_count) {
        throw std::runtime_error("GradientTreeLearner: g and h need one value per row");
    }
    if (!(options.colsample > 0.0 && options.colsample <= 1.0)) {
        throw std::runtime_error("GradientTreeLearner: colsample must be in (0, 1]");
    }
    if (!(options.l2 >= 0.0) || !(options.min_child_weight >= 0.0)) {
        throw std::runtime_error("GradientTreeLearner: l2 and min_child_weight must be >= 0");
    }

    // The features this tree may split on, ascending. Portable draws, so one seed picks the same
    // features with every compiler and standard library.
    std::vector<size_t> active(feature_count_);
    std::iota(active.begin(), active.end(), size_t{0});
    if (options.colsample < 1.0) {
        const long long wanted = std::max(
            1LL, std::llround(options.colsample * static_cast<double>(feature_count_)));
        std::mt19937_64 rng(column_seed);
        portable::Shuffle(active.begin(), active.end(), rng);
        active.resize(std::min(static_cast<size_t>(wanted), feature_count_));
        std::sort(active.begin(), active.end());
    }

    std::vector<uint32_t> order;
    std::vector<std::vector<uint32_t>> by_feature(active.size());
    if (rows.empty()) {
        order.resize(row_count);
        std::iota(order.begin(), order.end(), uint32_t{0});
        for (size_t slot = 0; slot < active.size(); ++slot) {
            by_feature[slot] = sorted_rows_[active[slot]];
        }
    } else {
        // A row listed k times counts k times in every sum and row count. Filtering the sorted lists
        // keeps them sorted without a new sort.
        std::vector<uint32_t> copies(row_count, 0);
        order.reserve(rows.size());
        for (size_t row : rows) {
            if (row >= row_count) {
                throw std::runtime_error("GradientTreeLearner: row index out of range");
            }
            ++copies[row];
            order.push_back(static_cast<uint32_t>(row));
        }
        for (size_t slot = 0; slot < active.size(); ++slot) {
            auto& list = by_feature[slot];
            list.reserve(rows.size());
            for (uint32_t row : sorted_rows_[active[slot]]) {
                for (uint32_t copy = 0; copy < copies[row]; ++copy) {
                    list.push_back(row);
                }
            }
        }
    }

    TreeGrower grower(features, g, h, options, active, std::move(order), std::move(by_feature));
    GradientBoostingRegressionTree tree;
    tree.SetNodes(grower.Run());
    return tree;
}

} // namespace cyxwiz
