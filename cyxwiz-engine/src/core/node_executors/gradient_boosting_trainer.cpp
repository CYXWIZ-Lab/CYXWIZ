#include "gradient_boosting_trainer.h"
#include "gradient_tree_learner.h"
#include "seed_mix.h"

#include "../cox_model.h"

#include "cyxwiz/portable_random.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>

namespace cyxwiz {

namespace {

using Scores = std::vector<std::vector<double>>;  // [row][score column]
using Rounds = std::vector<std::vector<GradientBoostingRegressionTree>>;

double Sigmoid(double value) {
    if (value >= 35.0) {
        return 1.0;
    }
    if (value <= -35.0) {
        return 0.0;
    }
    return 1.0 / (1.0 + std::exp(-value));
}

// What every objective needs of its rows and its options.
void CheckFitInput(const std::vector<std::vector<double>>& features,
                   size_t targets,
                   const GradientBoostingTrainingOptions& options) {
    if (features.empty()) {
        throw std::runtime_error("GradientBoosting: no training rows");
    }
    if (features.size() != targets) {
        throw std::runtime_error("GradientBoosting: feature/target row mismatch");
    }
    if (features.front().empty()) {
        throw std::runtime_error("GradientBoosting: no feature columns");
    }
    if (options.n_estimators < 1) {
        throw std::runtime_error(
            "GradientBoosting: n_estimators must be >= 1");
    }
    if (!(options.learning_rate > 0.0)) {
        throw std::runtime_error(
            "GradientBoosting: learning_rate must be > 0");
    }
    if (!(options.l2 >= 0.0)) {
        throw std::runtime_error("GradientBoosting: l2 must be >= 0");
    }
    if (!(options.subsample > 0.0 && options.subsample <= 1.0)) {
        throw std::runtime_error(
            "GradientBoosting: subsample must be above 0 and at most 1");
    }
    if (!(options.colsample > 0.0 && options.colsample <= 1.0)) {
        throw std::runtime_error(
            "GradientBoosting: colsample must be above 0 and at most 1");
    }
}

// What an objective gives the round loop besides its gradients.
struct RoundRules {
    double min_child_weight;  // the least sum of h in a leaf; 0 = no limit (min_samples_leaf is it when h = 1)
    const char* advice;       // the settings to change when the scores run away, in the words of the node's fields
};

// Classes and numbers: h is 1 for each row.
constexpr RoundRules kEveryRowWeighsOne{0.0, "raise L2 on leaves or lower Learning rate"};

// Ends the fit when a value of the round is no longer a finite number.
void CheckFinite(double value, int round_index, const RoundRules& rules) {
    if (!std::isfinite(value)) {
        throw std::runtime_error(
            "GradientBoosting: the scores ran away in round " + std::to_string(round_index + 1) +
            " (a value is no longer a finite number); " + rules.advice);
    }
}

// The round loop of every objective. `initial_scores` holds each score column's start (its size is the
// trees per round); gradient_of(column, scores, g, h) writes every row's g for one column at the current
// scores, and every row's h unless it stays the 1 it holds at the start. h = 1 with l2 = 0, both shares 1
// gives the classic boosting trees (mean residual leaves, squared-error splits) that saved models hold.
template <typename GradientOf>
Rounds BoostRounds(const std::vector<std::vector<double>>& features,
                   const std::vector<double>& initial_scores,
                   const GradientBoostingTrainingOptions& options,
                   const RoundRules& rules,
                   GradientOf&& gradient_of) {
    const size_t row_count = features.size();
    const size_t width = initial_scores.size();
    Scores scores(row_count, initial_scores);

    // One learner for the whole fit: the features are sorted once, not once per tree.
    const GradientTreeLearner learner(features);
    GradientTreeOptions tree_options;
    tree_options.max_depth = options.max_depth;
    tree_options.min_samples_split = options.min_samples_split;
    tree_options.min_samples_leaf = options.min_samples_leaf;
    tree_options.min_child_weight = rules.min_child_weight;
    tree_options.l2 = options.l2;
    tree_options.colsample = options.colsample;
    std::vector<double> gradients(row_count, 0.0);
    std::vector<double> hessians(row_count, 1.0);

    // Below 1 each round learns from a draw of the rows; at 1 the learner takes every row (no list).
    const bool draw_rows = options.subsample < 1.0;
    const size_t drawn_rows = std::max<size_t>(
        1, static_cast<size_t>(std::floor(options.subsample * static_cast<double>(row_count))));
    std::vector<size_t> shuffled;
    std::vector<size_t> round_rows;

    Rounds trees;
    trees.reserve(static_cast<size_t>(options.n_estimators));
    for (int round_index = 0; round_index < options.n_estimators; ++round_index) {
        const uint32_t round_seed = MixSeed(options.seed, round_index);
        if (draw_rows) {
            shuffled.resize(row_count);
            std::iota(shuffled.begin(), shuffled.end(), size_t{0});
            std::mt19937 rng(round_seed);
            portable::Shuffle(shuffled.begin(), shuffled.end(), rng);
            round_rows.assign(shuffled.begin(),
                              shuffled.begin() + static_cast<std::ptrdiff_t>(drawn_rows));
            std::sort(round_rows.begin(), round_rows.end());
        }
        std::vector<GradientBoostingRegressionTree> round_trees;
        round_trees.reserve(width);
        for (size_t column = 0; column < width; ++column) {
            gradient_of(column, scores, gradients, hessians);
            for (size_t row = 0; row < row_count; ++row) {
                CheckFinite(gradients[row], round_index, rules);
                CheckFinite(hessians[row], round_index, rules);
            }
            // Each tree's columns: from the round's seed and its column (a class), so the trees of
            // one round draw different features.
            const uint64_t column_seed =
                MixSeed(static_cast<int>(round_seed), static_cast<int>(column));
            auto tree = learner.Fit(gradients, hessians, tree_options, round_rows, column_seed);
            for (size_t row = 0; row < row_count; ++row) {
                scores[row][column] +=
                    options.learning_rate * tree.PredictValue(features[row]);
                CheckFinite(scores[row][column], round_index, rules);
            }
            round_trees.push_back(std::move(tree));
        }
        trees.push_back(std::move(round_trees));
    }
    return trees;
}

} // namespace

GradientBoostingTrainer::GradientBoostingTrainer(
    GradientBoostingTrainingOptions options)
    : options_(std::move(options)) {}

GradientBoostingModel GradientBoostingTrainer::Fit(
    const std::vector<std::vector<double>>& features,
    const std::vector<int>& labels,
    size_t class_count,
    const std::vector<std::string>& feature_names,
    const std::vector<std::string>& class_labels,
    bool numeric_labels) const {
    CheckFitInput(features, labels.size(), options_);
    if (class_count < 2) {
        throw std::runtime_error(
            "GradientBoosting: at least two classes are required");
    }

    std::vector<size_t> class_counts(class_count, 0);
    for (int label : labels) {
        if (label < 0 || label >= static_cast<int>(class_count)) {
            throw std::runtime_error("GradientBoosting: label id is out of range");
        }
        ++class_counts[static_cast<size_t>(label)];
    }

    const double eps = 1.0e-6;
    std::vector<double> initial_scores(class_count, 0.0);
    for (size_t cls = 0; cls < class_count; ++cls) {
        const double positives = static_cast<double>(class_counts[cls]) + eps;
        const double negatives =
            static_cast<double>(features.size() - class_counts[cls]) + eps;
        initial_scores[cls] = std::log(positives / negatives);
    }

    // Log loss on a sigmoid, one against the rest: g = p - y.
    Rounds trees = BoostRounds(
        features, initial_scores, options_, kEveryRowWeighsOne,
        [&labels](size_t cls, const Scores& scores, std::vector<double>& g, std::vector<double>&) {
            for (size_t row = 0; row < g.size(); ++row) {
                const double y =
                    labels[row] == static_cast<int>(cls) ? 1.0 : 0.0;
                g[row] = Sigmoid(scores[row][cls]) - y;
            }
        });

    GradientBoostingModel model;
    model.SetObjective(GradientBoostingObjective::Classes);
    model.SetInitialScores(std::move(initial_scores));
    model.SetTrees(std::move(trees));
    model.SetLearningRate(options_.learning_rate);
    model.SetFeatureNames(feature_names);
    model.SetClassLabels(class_labels, numeric_labels);
    return model;
}

GradientBoostingModel GradientBoostingTrainer::FitNumbers(
    const std::vector<std::vector<double>>& features,
    const std::vector<double>& targets,
    const std::vector<std::string>& feature_names) const {
    CheckFitInput(features, targets.size(), options_);
    double sum = 0.0;
    for (const double target : targets) {
        if (!std::isfinite(target)) {
            throw std::runtime_error(
                "GradientBoosting: every target must be a finite number");
        }
        sum += target;
    }
    std::vector<double> initial_scores = {sum / static_cast<double>(targets.size())};

    // Squared error: g = score - y, so -G / H is the mean residual of a leaf's rows.
    Rounds trees = BoostRounds(
        features, initial_scores, options_, kEveryRowWeighsOne,
        [&targets](size_t, const Scores& scores, std::vector<double>& g, std::vector<double>&) {
            for (size_t row = 0; row < g.size(); ++row) {
                g[row] = scores[row][0] - targets[row];
            }
        });

    GradientBoostingModel model;
    model.SetObjective(GradientBoostingObjective::Numbers);
    model.SetInitialScores(std::move(initial_scores));
    model.SetTrees(std::move(trees));
    model.SetLearningRate(options_.learning_rate);
    model.SetFeatureNames(feature_names);
    return model;
}

GradientBoostingModel GradientBoostingTrainer::FitTimeToEvent(
    const std::vector<std::vector<double>>& features,
    const std::vector<double>& times,
    const std::vector<double>& events,
    const std::vector<std::string>& feature_names) const {
    CheckFitInput(features, times.size(), options_);
    if (events.size() != times.size()) {
        throw std::runtime_error("GradientBoosting: one time and one event a row are needed");
    }
    if (!(options_.min_child_weight >= 0.0)) {
        throw std::runtime_error("GradientBoosting: min_child_weight must be >= 0");
    }
    bool any_event = false;
    for (size_t row = 0; row < times.size(); ++row) {
        if (!(times[row] > 0.0) || !std::isfinite(times[row])) {
            throw std::runtime_error("GradientBoosting: every time must be a number above 0");
        }
        if (events[row] != 0.0 && events[row] != 1.0) {
            throw std::runtime_error("GradientBoosting: every event must be 0 or 1");
        }
        any_event = any_event || events[row] == 1.0;
    }
    if (!any_event) {
        throw std::runtime_error("GradientBoosting: the rows hold no event (1)");
    }

    // A constant added to every risk changes no gradient, so the risks start at 0. The rows are sorted by
    // time once, for every round.
    std::vector<double> initial_scores = {0.0};
    const CoxRowGradients cox(times, events);
    std::vector<double> margins(times.size());
    Rounds trees = BoostRounds(
        features, initial_scores, options_,
        RoundRules{options_.min_child_weight,
                   "raise Min leaf weight or L2 on leaves, or lower Learning rate"},
        [&cox, &margins](size_t, const Scores& scores, std::vector<double>& g, std::vector<double>& h) {
            for (size_t row = 0; row < margins.size(); ++row) {
                margins[row] = scores[row][0];
            }
            cox.At(margins, g, h);
        });

    GradientBoostingModel model;
    model.SetObjective(GradientBoostingObjective::TimeToEvent);
    model.SetInitialScores(std::move(initial_scores));
    model.SetTrees(std::move(trees));
    model.SetLearningRate(options_.learning_rate);
    model.SetFeatureNames(feature_names);
    return model;
}

} // namespace cyxwiz
