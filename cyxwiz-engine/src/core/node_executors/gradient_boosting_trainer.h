#pragma once

#include "gradient_boosting_model.h"

#include <cstddef>
#include <string>
#include <vector>

namespace cyxwiz {

// The default of min_child_weight below, and of the node's Min leaf weight: the node registry reads it here,
// so this is its only copy. At 0 (with no l2) a leaf that holds one row whose event came early has a
// second derivative near 0 and takes a value about as large as the number of rows, and the scores run away.
inline constexpr double kDefaultMinChildWeight = 1.0;

struct GradientBoostingTrainingOptions {
    int n_estimators = 100;
    double learning_rate = 0.1;
    int max_depth = 3;
    int min_samples_split = 2;
    int min_samples_leaf = 1;
    // TOFIX274 274.2b1, for every objective:
    double l2 = 0.0;         // lambda on each leaf's value; 0 = none
    double subsample = 1.0;  // share of the rows each round draws, without replacement; 1 = all, no draw
    double colsample = 1.0;  // share of the features each tree may split on; 1 = all
    int seed = 42;           // seeds the row and column draws; not used when both shares are 1
    // Time to event only (274.2b2): the least sum of h a leaf may hold; 0 = no limit. With classes and
    // numbers h is 1 for each row, so min_samples_leaf is that limit and this is not read.
    double min_child_weight = kDefaultMinChildWeight;
};

// One round loop for every objective (TOFIX274 274.2b1): each round fits a tree per score column on the
// gradients g and second derivatives h at the current scores (h = 1 with classes and numbers) and adds
// learning_rate x its value to every row's score. A round whose scores or gradients are not finite numbers
// ends the fit: it throws std::runtime_error with the round and the settings to change, so no such model is
// ever returned.
// With subsample below 1 a round's trees learn from max(1, floor(subsample x rows)) rows drawn without
// replacement (a portable draw seeded from seed and the round; the trees of one round share it); every
// row's score is still updated. With colsample below 1 each tree draws its features from seed, the round
// and its column. With both shares 1 nothing is drawn and the seed has no effect.
class GradientBoostingTrainer {
public:
    explicit GradientBoostingTrainer(GradientBoostingTrainingOptions options);

    // Classes: one score column per class, starting at the log odds of the class, g = sigmoid(score) - y.
    GradientBoostingModel Fit(
        const std::vector<std::vector<double>>& features,
        const std::vector<int>& labels,
        size_t class_count,
        const std::vector<std::string>& feature_names,
        const std::vector<std::string>& class_labels,
        bool numeric_labels) const;

    // Numbers: one score column starting at the mean of `targets`, g = score - y (squared error), so each
    // leaf is the mean residual of its rows (with l2: their sum / (rows + l2)). Every target must be a
    // finite number.
    GradientBoostingModel FitNumbers(
        const std::vector<std::vector<double>>& features,
        const std::vector<double>& targets,
        const std::vector<std::string>& feature_names) const;

    // Time to event (274.2b2): one score column, each row's risk, starting at 0; g and h are those of the
    // Breslow negative log partial likelihood summed over the events (CoxRowGradients, core/cox_model.h),
    // the loss xgboost's survival:cox learns. `times` are numbers above 0 and `events` 1 (the event
    // happened) or 0 (censored), with at least one event. With subsample below 1 the gradients are still
    // those of every row given, and a round's tree learns from the rows drawn.
    GradientBoostingModel FitTimeToEvent(
        const std::vector<std::vector<double>>& features,
        const std::vector<double>& times,
        const std::vector<double>& events,
        const std::vector<std::string>& feature_names) const;

private:
    GradientBoostingTrainingOptions options_;
};

} // namespace cyxwiz
