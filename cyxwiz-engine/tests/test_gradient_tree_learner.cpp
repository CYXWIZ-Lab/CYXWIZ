// Checks the gradient tree learner (TOFIX274 slice 1) against slow reference searches written here:
// the classic boosting tree (every threshold tried by partitioning the rows, squared error on residuals),
// the second-order formulas, row subsets and column sampling; that splits equal up to rounding go to the
// first one; that one row with almost no second derivative hides no split; that the classes trainer's
// trees are those trees on its residuals; and it prints the time of one large tree.
#include "../src/core/node_executors/gradient_boosting_trainer.h"
#include "../src/core/node_executors/gradient_tree_learner.h"

#include "cyxwiz/portable_random.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace {

using Table = std::vector<std::vector<double>>;
using Node = cyxwiz::GradientBoostingRegressionNode;

int failure_count = 0;

void Check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << "\n";
        ++failure_count;
    }
}

std::string Num(double value) {
    std::ostringstream out;
    out << std::setprecision(17) << value;
    return out.str();
}

// SplitMix64: a small generator whose numbers are the same with every compiler.
class TestRandom {
public:
    explicit TestRandom(uint64_t seed) : state_(seed) {}

    uint64_t Next() {
        uint64_t z = (state_ += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    double Unit() { return static_cast<double>(Next() >> 11) / 9007199254740992.0; }  // [0, 1)
    uint64_t Below(uint64_t bound) { return Next() % bound; }

private:
    uint64_t state_;
};

// One letter per feature: 'c' continuous, 'r' six repeated levels, 'k' constant, 'd' a copy of feature 0
// (two features with the same partitions: the lower index must win, as in the old search), 'm' minus
// feature 0 (the same partitions, found from the other end), 'n' continuous with about one value in
// nine missing (NaN).
Table MakeTable(size_t rows, const std::string& kinds, uint64_t seed) {
    TestRandom random(seed);
    Table table(rows, std::vector<double>(kinds.size(), 0.0));
    for (size_t row = 0; row < rows; ++row) {
        for (size_t feature = 0; feature < kinds.size(); ++feature) {
            double& cell = table[row][feature];
            switch (kinds[feature]) {
            case 'c': cell = random.Unit() * 10.0 - 5.0; break;
            case 'r': cell = static_cast<double>(random.Below(6)); break;
            case 'k': cell = 2.5; break;
            case 'd': cell = table[row][0]; break;
            case 'm': cell = -table[row][0]; break;
            case 'n':
                cell = random.Below(9) == 0 ? std::nan("") : random.Unit() * 10.0 - 5.0;
                break;
            default: break;
            }
        }
    }
    return table;
}

// Gradients with some signal in every feature plus noise, so trees have real splits and gains rarely tie.
std::vector<double> MakeGradients(const Table& table, uint64_t seed) {
    TestRandom random(seed);
    std::vector<double> g(table.size(), 0.0);
    for (size_t row = 0; row < table.size(); ++row) {
        double signal = 0.0;
        for (size_t feature = 0; feature < table[row].size(); ++feature) {
            if (std::isnan(table[row][feature])) continue;
            const double sign = feature % 2 == 0 ? 1.0 : -1.0;
            signal += sign * 0.1 * static_cast<double>(feature + 1) * table[row][feature];
        }
        g[row] = signal + random.Unit() - 0.5;
    }
    return g;
}

std::vector<size_t> AllFeatures(const Table& table) {
    std::vector<size_t> features(table.front().size());
    std::iota(features.begin(), features.end(), size_t{0});
    return features;
}

std::vector<size_t> AllRows(const Table& table) {
    std::vector<size_t> rows(table.size());
    std::iota(rows.begin(), rows.end(), size_t{0});
    return rows;
}

// The rules a reference applies. first_order: the classic tree (leaf = mean residual r = -g, gain = drop
// in squared error, h ignored); otherwise the second-order formulas with h, l2 and min_child_weight.
struct Rules {
    bool first_order = true;
    int max_depth = 3;
    int min_samples_split = 2;
    int min_samples_leaf = 1;
    double min_child_weight = 0.0;
    double l2 = 0.0;
    std::vector<size_t> allowed;  // features the tree may split on, ascending
};

cyxwiz::GradientTreeOptions ToOptions(const Rules& rules) {
    cyxwiz::GradientTreeOptions options;
    options.max_depth = rules.max_depth;
    options.min_samples_split = rules.min_samples_split;
    options.min_samples_leaf = rules.min_samples_leaf;
    options.min_child_weight = rules.min_child_weight;
    options.l2 = rules.l2;
    return options;
}

struct Problem {
    const Table& table;
    const std::vector<double>& g;
    const std::vector<double>& h;
    const Rules& rules;
};

double ReferenceValue(const Problem& p, const std::vector<size_t>& rows) {
    if (p.rules.first_order) {
        double sum = 0.0;
        for (size_t row : rows) sum += -p.g[row];
        return sum / static_cast<double>(rows.size());
    }
    double sum_g = 0.0;
    double sum_h = 0.0;
    for (size_t row : rows) {
        sum_g += p.g[row];
        sum_h += p.h[row];
    }
    return -sum_g / (sum_h + p.rules.l2);
}

// Squared error of the residuals r = -g of the rows on one side (all rows when side is 0), in row order,
// as the old trainer computed it.
double SquaredError(const Problem& p, const std::vector<size_t>& rows, size_t feature,
                    double threshold, int side) {
    auto counts = [&](size_t row) {
        if (side == 0) return true;
        const bool left = p.table[row][feature] <= threshold;
        return side < 0 ? left : !left;
    };
    double sum = 0.0;
    size_t count = 0;
    for (size_t row : rows) {
        if (counts(row)) {
            sum += -p.g[row];
            ++count;
        }
    }
    if (count == 0) return 0.0;
    const double mean = sum / static_cast<double>(count);
    double error = 0.0;
    for (size_t row : rows) {
        if (counts(row)) {
            const double delta = -p.g[row] - mean;
            error += delta * delta;
        }
    }
    return error;
}

// The scale of the learner's gain tolerance: the squared gradients over the rows' average weight (with one
// weight for all, the most the rows could gain, each in a leaf of its own). First order: the sum of the
// squared residuals.
double ReferenceGainScale(const Problem& p, const std::vector<size_t>& rows) {
    double squares = 0.0;
    double weights = 0.0;
    for (size_t row : rows) {
        squares += p.g[row] * p.g[row];
        weights += p.h[row];
    }
    const double mean = weights / static_cast<double>(rows.size()) + p.rules.l2;
    return p.rules.first_order ? squares : squares / mean;
}

struct Scored {
    bool valid = false;
    double gain = 0.0;
};

// Scores one split by partitioning the rows, with no running sums.
Scored ScoreSplit(const Problem& p, const std::vector<size_t>& rows, size_t feature,
                  double threshold) {
    size_t left_count = 0;
    double left_g = 0.0;
    double left_h = 0.0;
    double right_g = 0.0;
    double right_h = 0.0;
    double all_g = 0.0;
    double all_h = 0.0;
    for (size_t row : rows) {
        all_g += p.g[row];
        all_h += p.h[row];
        if (p.table[row][feature] <= threshold) {
            ++left_count;
            left_g += p.g[row];
            left_h += p.h[row];
        } else {
            right_g += p.g[row];
            right_h += p.h[row];
        }
    }
    const size_t right_count = rows.size() - left_count;
    const auto min_leaf = static_cast<size_t>(p.rules.min_samples_leaf);
    if (left_count < min_leaf || right_count < min_leaf) return {};
    if (p.rules.first_order) {
        return {true, SquaredError(p, rows, feature, threshold, 0) -
                          SquaredError(p, rows, feature, threshold, -1) -
                          SquaredError(p, rows, feature, threshold, 1)};
    }
    const double weight = p.rules.min_child_weight;
    if (weight > 0.0 && (left_h < weight || right_h < weight)) return {};
    const double l2 = p.rules.l2;
    return {true, left_g * left_g / (left_h + l2) + right_g * right_g / (right_h + l2) -
                      all_g * all_g / (all_h + l2)};
}

struct Split {
    bool valid = false;
    size_t feature = 0;
    double threshold = 0.0;
    double gain = 0.0;
};

// The old exhaustive search: every midpoint between distinct values, first strictly largest gain. A
// missing value (NaN) is no end of a threshold, and its row goes right (NaN <= t is false).
Split ReferenceBestSplit(const Problem& p, const std::vector<size_t>& rows) {
    Split best;
    for (size_t feature : p.rules.allowed) {
        std::vector<double> values;
        values.reserve(rows.size());
        for (size_t row : rows) {
            if (!std::isnan(p.table[row][feature])) values.push_back(p.table[row][feature]);
        }
        std::sort(values.begin(), values.end());
        values.erase(std::unique(values.begin(), values.end()), values.end());
        for (size_t i = 1; i < values.size(); ++i) {
            double threshold = (values[i - 1] + values[i]) * 0.5;
            if (!(threshold >= values[i - 1] && threshold < values[i])) threshold = values[i - 1];
            const Scored scored = ScoreSplit(p, rows, feature, threshold);
            if (scored.valid && (!best.valid || scored.gain > best.gain)) {
                best = Split{true, feature, threshold, scored.gain};
            }
        }
    }
    return best;
}

bool ReferenceStops(const Problem& p, size_t row_count, int depth) {
    return depth >= p.rules.max_depth ||
           row_count < static_cast<size_t>(p.rules.min_samples_split) ||
           row_count <= static_cast<size_t>(p.rules.min_samples_leaf * 2);
}

struct WalkState {
    std::string name;
    int next_index = 0;
    int equal_gain_choices = 0;
    int floor_leaves = 0;
};

// Walks the learner's tree in depth-first order and checks every node against the reference applied to
// the rows that reach it: its value (the same double: the sums run in the same order), whether it
// splits, and its split. The learner counts gains within a billionth of ReferenceGainScale as
// equal (the first split in feature, threshold order wins) and a gain that small as none (a leaf); the
// reference compares exactly, as the old search did. So a different split, or a leaf where the
// reference splits, is accepted only when the reference's own gains say it is such a case (within that
// tolerance plus a hundredth of it for the rounding between the two ways of summing) and, for a split,
// when the learner's is the earlier one; it is printed and counted. Following the learner's own splits
// keeps the rest of the tree checked below such a node. With none the walk proves the tree is node for
// node the reference tree, numbering included.
void Walk(const Problem& p, const std::vector<Node>& nodes, int index,
          const std::vector<size_t>& rows, int depth, WalkState& state) {
    const std::string where = state.name + ": node " + std::to_string(index);
    if (index != state.next_index || index < 0 || index >= static_cast<int>(nodes.size())) {
        Check(false, state.name + ": expected node " + std::to_string(state.next_index) +
                         " next in depth-first order, found a link to node " +
                         std::to_string(index) + " of " + std::to_string(nodes.size()));
        return;
    }
    ++state.next_index;
    const Node& node = nodes[static_cast<size_t>(index)];

    const double expected_value = ReferenceValue(p, rows);
    Check(node.value == expected_value,
          where + ": expected value " + Num(expected_value) + ", found " + Num(node.value));

    Split best;
    if (!ReferenceStops(p, rows.size(), depth)) best = ReferenceBestSplit(p, rows);
    const double tolerance = 1.01e-9 * ReferenceGainScale(p, rows);
    const bool reference_splits = best.valid && best.gain > 0.0;
    if (!reference_splits) {
        Check(node.is_leaf, where + " (" + std::to_string(rows.size()) +
                                " rows): expected a leaf, found a split on feature " +
                                std::to_string(node.feature_index));
        return;
    }
    if (node.is_leaf) {
        const bool below_floor = best.gain <= tolerance;
        Check(below_floor, where + " (" + std::to_string(rows.size()) +
                               " rows): expected a split on feature " + std::to_string(best.feature) +
                               " at " + Num(best.threshold) + " (gain " + Num(best.gain) +
                               ", above the tolerance " + Num(tolerance) + "), found a leaf");
        if (below_floor) {
            ++state.floor_leaves;
            std::cout << "  " << where << ": a leaf, the best gain " << Num(best.gain)
                      << " is below the tolerance " << Num(tolerance) << "\n";
        }
        return;
    }
    const auto& allowed = p.rules.allowed;
    if (node.feature_index < 0 ||
        std::find(allowed.begin(), allowed.end(), static_cast<size_t>(node.feature_index)) ==
            allowed.end()) {
        Check(false, where + ": expected a split on an allowed feature, found feature " +
                         std::to_string(node.feature_index));
        return;
    }
    const auto feature = static_cast<size_t>(node.feature_index);
    if (feature != best.feature || node.threshold != best.threshold) {
        const Scored chosen = ScoreSplit(p, rows, feature, node.threshold);
        const bool equal_gain = chosen.valid && std::fabs(chosen.gain - best.gain) <= tolerance;
        Check(equal_gain, where + ": expected feature " + std::to_string(best.feature) + " at " +
                              Num(best.threshold) + " (gain " + Num(best.gain) +
                              "), found feature " + std::to_string(feature) + " at " +
                              Num(node.threshold) + " (gain " + Num(chosen.gain) +
                              "), further apart than the tolerance " + Num(tolerance));
        if (!equal_gain) return;
        const bool earlier = feature < best.feature ||
                             (feature == best.feature && node.threshold < best.threshold);
        Check(earlier, where + ": expected the first of the equal splits in (feature, threshold) "
                               "order, found feature " + std::to_string(feature) + " at " +
                               Num(node.threshold) + ", which comes after feature " +
                               std::to_string(best.feature) + " at " + Num(best.threshold));
        ++state.equal_gain_choices;
        std::cout << "  " << where << ": equal-gain choice, feature " << feature << " at "
                  << Num(node.threshold) << " instead of feature " << best.feature << " at "
                  << Num(best.threshold) << " (gains " << Num(chosen.gain) << " and "
                  << Num(best.gain) << ")\n";
    }

    std::vector<size_t> left;
    std::vector<size_t> right;
    for (size_t row : rows) {
        (p.table[row][feature] <= node.threshold ? left : right).push_back(row);
    }
    Walk(p, nodes, node.left_child, left, depth + 1, state);
    Walk(p, nodes, node.right_child, right, depth + 1, state);
}

// Checks one learner tree against the reference; returns how many of its nodes the gain tolerance
// settled (equal-gain choices and leaves on a gain below it).
int CheckTree(const std::string& name, const Problem& p,
              const cyxwiz::GradientBoostingRegressionTree& tree, const std::vector<size_t>& rows) {
    const int failures_before = failure_count;
    WalkState state;
    state.name = name;
    const auto& nodes = tree.Nodes();
    Check(!nodes.empty(), name + ": expected at least a root node, found an empty tree");
    if (nodes.empty()) return 0;
    Walk(p, nodes, 0, rows, 0, state);
    Check(state.next_index == static_cast<int>(nodes.size()),
          name + ": expected all " + std::to_string(nodes.size()) +
              " nodes reachable from the root, found " + std::to_string(state.next_index));
    std::cout << name << ": " << nodes.size() << " nodes, depth " << tree.MaxDepth() << ", "
              << (failure_count != failures_before
                      ? std::string("differs from the reference")
                  : (state.equal_gain_choices + state.floor_leaves == 0
                         ? std::string("identical to the reference")
                         : std::to_string(state.equal_gain_choices) + " equal-gain choice(s), " +
                               std::to_string(state.floor_leaves) + " leaf(s) below the tolerance"))
              << "\n";
    return state.equal_gain_choices + state.floor_leaves;
}

bool SameTree(const cyxwiz::GradientBoostingRegressionTree& a,
              const cyxwiz::GradientBoostingRegressionTree& b) {
    const auto& x = a.Nodes();
    const auto& y = b.Nodes();
    if (x.size() != y.size()) return false;
    for (size_t i = 0; i < x.size(); ++i) {
        if (x[i].is_leaf != y[i].is_leaf || x[i].feature_index != y[i].feature_index ||
            x[i].threshold != y[i].threshold || x[i].left_child != y[i].left_child ||
            x[i].right_child != y[i].right_child || x[i].value != y[i].value) {
            return false;
        }
    }
    return true;
}

std::set<int> UsedFeatures(const cyxwiz::GradientBoostingRegressionTree& tree) {
    std::set<int> used;
    for (const auto& node : tree.Nodes()) {
        if (!node.is_leaf) used.insert(node.feature_index);
    }
    return used;
}

std::string Join(const std::set<int>& values) {
    std::string out;
    for (int value : values) out += (out.empty() ? "" : ",") + std::to_string(value);
    return "{" + out + "}";
}

int total_tolerance_choices = 0;

// 1. With h = 1 and l2 = 0 the learner grows the classic boosting tree.
void TestEqualToPlainSearch() {
    struct Case {
        size_t rows;
        std::string kinds;
        int min_samples_leaf;
        int max_depth;
        int min_samples_split;
        uint64_t seed;
    };
    const std::vector<Case> cases = {
        {200, "c", 1, 1, 2, 11},
        {200, "crkd", 1, 6, 2, 12},
        {600, "ccr", 5, 3, 2, 13},
        {1000, "crkdccrc", 1, 6, 2, 14},
        {2000, "rcrcd", 5, 6, 2, 15},
        {2000, "cc", 1, 3, 2, 16},
        {300, "rrr", 1, 6, 2, 17},
        {250, "k", 1, 3, 2, 18},
        {400, "cr", 1, 6, 20, 19},
        {800, "cn", 1, 6, 2, 20},
        {500, "nrn", 3, 4, 2, 21},
    };
    for (const Case& c : cases) {
        const Table table = MakeTable(c.rows, c.kinds, c.seed);
        const std::vector<double> g = MakeGradients(table, c.seed + 100);
        const std::vector<double> h(table.size(), 1.0);
        Rules rules;
        rules.max_depth = c.max_depth;
        rules.min_samples_split = c.min_samples_split;
        rules.min_samples_leaf = c.min_samples_leaf;
        rules.allowed = AllFeatures(table);
        const cyxwiz::GradientTreeLearner learner(table);
        const auto tree = learner.Fit(g, h, ToOptions(rules));
        const std::string name = "plain search, " + std::to_string(c.rows) + " rows \"" + c.kinds +
                                 "\" leaf " + std::to_string(c.min_samples_leaf) + " depth " +
                                 std::to_string(c.max_depth);
        total_tolerance_choices += CheckTree(name, Problem{table, g, h, rules}, tree, AllRows(table));
        if (c.kinds == "k") {
            Check(tree.Nodes().size() == 1,
                  name + ": expected a single leaf on a constant feature, found " +
                      std::to_string(tree.Nodes().size()) + " nodes");
        }
    }
}

// 2. Non-constant h, l2 and min_child_weight follow the second-order formulas.
void TestSecondOrder() {
    const Table table = MakeTable(160, "crc", 21);
    const std::vector<double> g = MakeGradients(table, 121);
    std::vector<double> h(table.size(), 0.0);
    TestRandom random(221);
    for (double& value : h) value = 0.2 + 1.8 * random.Unit();

    const struct {
        double l2;
        double min_child_weight;
        int min_samples_leaf;
        int max_depth;
    } settings[] = {{1.0, 4.0, 1, 4}, {0.5, 12.0, 2, 6}, {3.0, 0.0, 1, 3}};
    for (const auto& s : settings) {
        Rules rules;
        rules.first_order = false;
        rules.max_depth = s.max_depth;
        rules.min_samples_leaf = s.min_samples_leaf;
        rules.min_child_weight = s.min_child_weight;
        rules.l2 = s.l2;
        rules.allowed = AllFeatures(table);
        const cyxwiz::GradientTreeLearner learner(table);
        const auto tree = learner.Fit(g, h, ToOptions(rules));
        const std::string name = "second order, l2 " + Num(s.l2) + " min_child_weight " +
                                 Num(s.min_child_weight) + " depth " + std::to_string(s.max_depth);
        total_tolerance_choices += CheckTree(name, Problem{table, g, h, rules}, tree, AllRows(table));
        Check(tree.Nodes().size() > 1, name + ": expected at least one split, found a single leaf");
    }
}

// 3. A tree on a subset of rows, some listed twice, equals the reference on that subset.
void TestRowsSubset() {
    const Table table = MakeTable(1500, "crcr", 31);
    const std::vector<double> g = MakeGradients(table, 131);
    const std::vector<double> h(table.size(), 1.0);
    std::vector<size_t> rows;
    for (size_t row = 0; row < table.size(); ++row) {
        if (row % 3 == 0) continue;
        rows.push_back(row);
        if (row % 7 == 0) rows.push_back(row);
    }
    Rules rules;
    rules.max_depth = 5;
    rules.min_samples_leaf = 3;
    rules.allowed = AllFeatures(table);
    const cyxwiz::GradientTreeLearner learner(table);
    const auto tree = learner.Fit(g, h, ToOptions(rules), rows);
    total_tolerance_choices +=
        CheckTree("rows subset", Problem{table, g, h, rules}, tree, rows);
    const auto all_rows_tree = learner.Fit(g, h, ToOptions(rules));
    Check(!SameTree(tree, all_rows_tree),
          "rows subset: expected a tree different from the all-rows tree, found the same tree");
}

// The features the learner must draw: the portable draw is part of its contract, so a seed picks the
// same features everywhere.
std::vector<size_t> DrawnFeatures(size_t feature_count, double colsample, uint64_t seed) {
    std::vector<size_t> features(feature_count);
    std::iota(features.begin(), features.end(), size_t{0});
    std::mt19937_64 rng(seed);
    cyxwiz::portable::Shuffle(features.begin(), features.end(), rng);
    const long long wanted =
        std::max(1LL, std::llround(colsample * static_cast<double>(feature_count)));
    features.resize(static_cast<size_t>(wanted));
    std::sort(features.begin(), features.end());
    return features;
}

// 4. colsample < 1 splits only on the drawn features, the same seed gives the same tree, and two
// seeds with different strongest features give trees on different features.
void TestColumnSampling() {
    const Table table = MakeTable(400, "cccccccc", 41);
    // Feature f moves g by (f + 1) at its middle, so the strongest drawn feature takes the root.
    std::vector<double> g(table.size(), 0.0);
    TestRandom random(141);
    for (size_t row = 0; row < table.size(); ++row) {
        double signal = 0.0;
        for (size_t feature = 0; feature < table[row].size(); ++feature) {
            signal += static_cast<double>(feature + 1) * (table[row][feature] > 0.0 ? 1.0 : -1.0);
        }
        g[row] = -signal + 0.1 * (random.Unit() - 0.5);
    }
    const std::vector<double> h(table.size(), 1.0);
    const cyxwiz::GradientTreeLearner learner(table);

    const uint64_t seed_a = 1;
    const std::vector<size_t> drawn_a = DrawnFeatures(8, 0.5, seed_a);
    uint64_t seed_b = 2;
    while (seed_b < 100 && DrawnFeatures(8, 0.5, seed_b).back() == drawn_a.back()) ++seed_b;
    const std::vector<size_t> drawn_b = DrawnFeatures(8, 0.5, seed_b);
    Check(drawn_b.back() != drawn_a.back(),
          "column sampling: expected a second seed whose strongest drawn feature differs, found none");

    std::set<int> used[2];
    const uint64_t seeds[2] = {seed_a, seed_b};
    const std::vector<size_t>* drawn[2] = {&drawn_a, &drawn_b};
    for (int k = 0; k < 2; ++k) {
        Rules rules;
        rules.max_depth = 3;
        rules.allowed = *drawn[k];
        cyxwiz::GradientTreeOptions options = ToOptions(rules);
        options.colsample = 0.5;
        const auto tree = learner.Fit(g, h, options, {}, seeds[k]);
        const std::string name = "column sampling, seed " + std::to_string(seeds[k]);
        Check(drawn[k]->size() == 4, name + ": expected 4 drawn features of 8, found " +
                                         std::to_string(drawn[k]->size()));
        total_tolerance_choices += CheckTree(name, Problem{table, g, h, rules}, tree, AllRows(table));
        used[k] = UsedFeatures(tree);
        for (int feature : used[k]) {
            Check(std::find(drawn[k]->begin(), drawn[k]->end(), static_cast<size_t>(feature)) !=
                      drawn[k]->end(),
                  name + ": expected splits on drawn features only, found feature " +
                      std::to_string(feature));
        }
        const auto again = learner.Fit(g, h, options, {}, seeds[k]);
        Check(SameTree(tree, again), name + ": expected the same tree from the same seed, found another");
    }
    Check(used[0] != used[1], "column sampling: expected different features for seeds " +
                                  std::to_string(seed_a) + " and " + std::to_string(seed_b) +
                                  ", found " + Join(used[0]) + " for both");

    cyxwiz::GradientTreeOptions one_feature;
    one_feature.colsample = 0.01;
    const auto narrow = learner.Fit(g, h, one_feature, {}, 7);
    Check(UsedFeatures(narrow).size() <= 1,
          "column sampling: expected colsample 0.01 to split on at most 1 feature, found " +
              Join(UsedFeatures(narrow)));

    cyxwiz::GradientTreeOptions every_feature;
    Check(SameTree(learner.Fit(g, h, every_feature, {}, 1), learner.Fit(g, h, every_feature, {}, 99)),
          "column sampling: expected the seed to be unused at colsample 1, found different trees");
}

// 5. Splits that are equal up to rounding go to the first one, and rounding alone makes no split.
void TestRoundingPicksNothing() {
    // Feature 1 is minus feature 0: it cuts every node into the same two groups, found from the other
    // end, so its sums are added in another order and its gains differ in the last places. Feature 0,
    // the first of the two, must take every split.
    {
        const Table table = MakeTable(2000, "cm", 61);
        std::vector<double> g(table.size(), 0.0);
        TestRandom random(161);
        for (size_t row = 0; row < table.size(); ++row) {
            g[row] = 0.3 * table[row][0] + random.Unit() - 0.5;
        }
        const std::vector<double> h(table.size(), 1.0);
        Rules rules;
        rules.max_depth = 6;
        rules.allowed = AllFeatures(table);
        const cyxwiz::GradientTreeLearner learner(table);
        const auto tree = learner.Fit(g, h, ToOptions(rules));
        total_tolerance_choices +=
            CheckTree("mirrored feature", Problem{table, g, h, rules}, tree, AllRows(table));
        const std::set<int> used = UsedFeatures(tree);
        Check(used == std::set<int>{0},
              "mirrored feature: expected every split on feature 0, the first of two features that "
              "cut alike, found splits on " + Join(used));
        Check(tree.Nodes().size() > 31,
              "mirrored feature: expected a deep tree (more than 31 nodes), found " +
                  std::to_string(tree.Nodes().size()));
    }
    // g takes one value on each side of feature 0's middle (the first round of boosting on rows a
    // feature separates): after the root each child holds one value of g, and cutting it gains nothing
    // but rounding, so it stays a leaf.
    {
        const Table table = MakeTable(600, "cc", 62);
        std::vector<double> g(table.size(), 0.0);
        for (size_t row = 0; row < table.size(); ++row) g[row] = table[row][0] < 0.0 ? -0.3 : 0.7;
        const std::vector<double> h(table.size(), 1.0);
        Rules rules;
        rules.max_depth = 6;
        rules.allowed = AllFeatures(table);
        const cyxwiz::GradientTreeLearner learner(table);
        const auto tree = learner.Fit(g, h, ToOptions(rules));
        total_tolerance_choices +=
            CheckTree("two values of g", Problem{table, g, h, rules}, tree, AllRows(table));
        Check(tree.Nodes().size() == 3 && UsedFeatures(tree) == std::set<int>{0},
              "two values of g: expected the root split on feature 0 and two leaves, found " +
                  std::to_string(tree.Nodes().size()) + " nodes on features " +
                  Join(UsedFeatures(tree)));
    }
    // Values whose sum overflows: the midpoint is no number between them, and the lower value stands
    // in, so every stored threshold still parts the rows as the sweep scored them.
    {
        const double levels[4] = {-1.5e308, -1.0e308, 1.0e308, 1.5e308};
        TestRandom random(63);
        Table table(400, std::vector<double>(1, 0.0));
        std::vector<double> g(table.size(), 0.0);
        for (size_t row = 0; row < table.size(); ++row) {
            const uint64_t level = random.Below(4);
            table[row][0] = levels[level];
            g[row] = static_cast<double>(level * level) + random.Unit() - 0.5;
        }
        const std::vector<double> h(table.size(), 1.0);
        Rules rules;
        rules.max_depth = 4;
        rules.allowed = AllFeatures(table);
        const cyxwiz::GradientTreeLearner learner(table);
        const auto tree = learner.Fit(g, h, ToOptions(rules));
        total_tolerance_choices +=
            CheckTree("huge values", Problem{table, g, h, rules}, tree, AllRows(table));
        size_t splits = 0;
        for (const auto& node : tree.Nodes()) {
            if (node.is_leaf) continue;
            ++splits;
            Check(std::isfinite(node.threshold),
                  "huge values: expected a finite threshold, found " + Num(node.threshold));
        }
        Check(splits == 3, "huge values: expected 3 splits between the 4 levels, found " +
                               std::to_string(splits));
    }
}

// 6. One row with almost no second derivative does not hide the splits of the rows around it: 100 rows on
// each side of the middle pull apart, and the right side also holds an early event whose h is near 0.
void TestRowWithAlmostNoWeight() {
    Table table(201, std::vector<double>(1, 1.0));
    std::vector<double> g(table.size(), -0.5);
    std::vector<double> h(table.size(), 0.25);
    for (size_t row = 0; row < 100; ++row) {
        table[row][0] = 0.0;
        g[row] = 0.5;
    }
    g[200] = -1.0;
    h[200] = 1e-12;
    for (const double min_child_weight : {0.0, 1.0}) {
        Rules rules;
        rules.first_order = false;
        rules.max_depth = 1;
        rules.min_child_weight = min_child_weight;
        rules.allowed = AllFeatures(table);
        const cyxwiz::GradientTreeLearner learner(table);
        const auto tree = learner.Fit(g, h, ToOptions(rules));
        const std::string name = "a row with almost no weight, min_child_weight " + Num(min_child_weight);
        total_tolerance_choices += CheckTree(name, Problem{table, g, h, rules}, tree, AllRows(table));
        Check(tree.Nodes().size() == 3, name + ": expected the split at the middle, found " +
                                            std::to_string(tree.Nodes().size()) + " node(s)");
    }
}

// 7. The classes trainer: each tree of a fitted model is the classic boosting tree on the residuals of
// the model so far (g = p - y, h = 1), stored round by round and class by class.
void TestTrainerTrees() {
    const Table table = MakeTable(500, "ccr", 71);
    const size_t class_count = 3;
    std::vector<int> labels(table.size(), 0);
    TestRandom random(171);
    for (size_t row = 0; row < table.size(); ++row) {
        const double score = table[row][0] - 0.5 * table[row][1] + 3.0 * (random.Unit() - 0.5);
        labels[row] = score < -1.5 ? 0 : (score < 1.5 ? 1 : 2);
    }
    cyxwiz::GradientBoostingTrainingOptions options;
    options.n_estimators = 4;
    options.learning_rate = 0.3;
    options.max_depth = 3;
    options.min_samples_split = 4;
    options.min_samples_leaf = 2;
    const cyxwiz::GradientBoostingTrainer trainer(options);
    const cyxwiz::GradientBoostingModel model =
        trainer.Fit(table, labels, class_count, {"a", "b", "c"}, {"0", "1", "2"}, true);

    Rules rules;
    rules.max_depth = options.max_depth;
    rules.min_samples_split = options.min_samples_split;
    rules.min_samples_leaf = options.min_samples_leaf;
    rules.allowed = AllFeatures(table);
    const std::vector<double> h(table.size(), 1.0);
    const auto& rounds = model.Trees();
    Check(rounds.size() == 4 && model.InitialScores().size() == class_count,
          "trainer: expected 4 rounds and 3 initial scores, found " + std::to_string(rounds.size()) +
              " rounds and " + std::to_string(model.InitialScores().size()) + " scores");
    if (model.InitialScores().size() != class_count) return;

    std::vector<std::vector<double>> scores(table.size(), model.InitialScores());
    std::vector<double> g(table.size(), 0.0);
    size_t splits = 0;
    for (size_t round = 0; round < rounds.size(); ++round) {
        Check(rounds[round].size() == class_count,
              "trainer: expected one tree per class in round " + std::to_string(round + 1) +
                  ", found " + std::to_string(rounds[round].size()));
        if (rounds[round].size() != class_count) return;
        for (size_t cls = 0; cls < class_count; ++cls) {
            for (size_t row = 0; row < table.size(); ++row) {
                const double y = labels[row] == static_cast<int>(cls) ? 1.0 : 0.0;
                g[row] = 1.0 / (1.0 + std::exp(-scores[row][cls])) - y;
            }
            const auto& tree = rounds[round][cls];
            const std::string name = "trainer, round " + std::to_string(round + 1) + " class " +
                                     std::to_string(cls);
            total_tolerance_choices +=
                CheckTree(name, Problem{table, g, h, rules}, tree, AllRows(table));
            if (!UsedFeatures(tree).empty()) ++splits;
            for (size_t row = 0; row < table.size(); ++row) {
                scores[row][cls] += model.LearningRate() * tree.PredictValue(table[row]);
            }
        }
    }
    Check(splits == rounds.size() * class_count,
          "trainer: expected every tree to split, found " + std::to_string(splits) + " of " +
              std::to_string(rounds.size() * class_count));

    // A sum of exactly 0 gives the value +0, as the old mean of the residuals did (not -0, which a
    // saved model would write differently).
    const Table four = {{0.0}, {1.0}, {2.0}, {3.0}};
    const std::vector<double> balanced = {0.5, -0.5, 0.5, -0.5};
    const std::vector<double> ones(four.size(), 1.0);
    cyxwiz::GradientTreeOptions root_only;
    root_only.max_depth = 0;
    const auto leaf = cyxwiz::GradientTreeLearner(four).Fit(balanced, ones, root_only);
    Check(leaf.Nodes().size() == 1 && leaf.Nodes().front().value == 0.0 &&
              !std::signbit(leaf.Nodes().front().value),
          "zero sum: expected one leaf of value +0, found " + std::to_string(leaf.Nodes().size()) +
              " node(s), the first " + Num(leaf.Nodes().empty() ? 0.0 : leaf.Nodes().front().value) +
              (!leaf.Nodes().empty() && std::signbit(leaf.Nodes().front().value) ? " (negative zero)"
                                                                                   : ""));
}

// 8. Speed of one depth-3 tree on 100,000 rows x 20 features. Printed; only a far slower run fails.
void TestSpeed() {
    const Table table = MakeTable(100000, std::string(20, 'c'), 51);
    const std::vector<double> g = MakeGradients(table, 151);
    const std::vector<double> h(table.size(), 1.0);
    cyxwiz::GradientTreeOptions options;
    options.max_depth = 3;

    const auto start = std::chrono::steady_clock::now();
    const cyxwiz::GradientTreeLearner learner(table);
    const auto sorted = std::chrono::steady_clock::now();
    const auto tree = learner.Fit(g, h, options);
    const auto fitted = std::chrono::steady_clock::now();

    using Ms = std::chrono::duration<double, std::milli>;
    const double sort_ms = Ms(sorted - start).count();
    const double fit_ms = Ms(fitted - sorted).count();
    std::cout << "speed: 100000 rows x 20 features, depth 3: sorting " << sort_ms << " ms, one tree "
              << fit_ms << " ms, " << tree.Nodes().size() << " nodes\n";
    Check(tree.Nodes().size() == 15,
          "speed: expected a full depth-3 tree of 15 nodes, found " +
              std::to_string(tree.Nodes().size()));
    Check(sort_ms + fit_ms < 20000.0,
          "speed: expected under 20000 ms for sorting and one tree, found " + Num(sort_ms + fit_ms));
}

} // namespace

int main() {
    TestEqualToPlainSearch();
    TestSecondOrder();
    TestRowsSubset();
    TestColumnSampling();
    TestRoundingPicksNothing();
    TestRowWithAlmostNoWeight();
    TestTrainerTrees();
    TestSpeed();
    std::cout << "nodes the gain tolerance settled in all reference comparisons: "
              << total_tolerance_choices
              << "\n";
    if (failure_count != 0) {
        std::cerr << failure_count << " check(s) failed\n";
        return 1;
    }
    std::cout << "Gradient tree learner passed\n";
    return 0;
}
