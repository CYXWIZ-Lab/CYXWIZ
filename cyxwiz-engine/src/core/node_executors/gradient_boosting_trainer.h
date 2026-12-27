#pragma once

#include "gradient_boosting_model.h"

#include <cstddef>
#include <string>
#include <vector>

namespace cyxwiz {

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
};

// One round loop for every objective (TOFIX274 274.2b1): each round fits a tree per score column on the
// gradients g at the current scores (h = 1) and adds learning_rate x its value to every row's score.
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

private:
    GradientBoostingTrainingOptions options_;
};

} // namespace cyxwiz
