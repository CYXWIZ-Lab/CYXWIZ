#include "gradient_boosting_trainer.h"
#include "gradient_tree_learner.h"

#include <cmath>
#include <stdexcept>
#include <utility>

namespace cyxwiz {

namespace {

double Sigmoid(double value) {
    if (value >= 35.0) {
        return 1.0;
    }
    if (value <= -35.0) {
        return 0.0;
    }
    return 1.0 / (1.0 + std::exp(-value));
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
    if (features.empty()) {
        throw std::runtime_error("GradientBoosting: no training rows");
    }
    if (features.size() != labels.size()) {
        throw std::runtime_error("GradientBoosting: feature/label row mismatch");
    }
    if (features.front().empty()) {
        throw std::runtime_error("GradientBoosting: no feature columns");
    }
    if (class_count < 2) {
        throw std::runtime_error(
            "GradientBoosting: at least two classes are required");
    }
    if (options_.n_estimators < 1) {
        throw std::runtime_error(
            "GradientBoosting: n_estimators must be >= 1");
    }
    if (options_.learning_rate <= 0.0) {
        throw std::runtime_error(
            "GradientBoosting: learning_rate must be > 0");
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

    std::vector<std::vector<double>> scores(
        features.size(), std::vector<double>(class_count, 0.0));
    for (auto& row_scores : scores) {
        row_scores = initial_scores;
    }

    // One learner for the whole fit: the features are sorted once, not once per tree. Log loss on a
    // sigmoid gives g = p - y; h = 1 with l2 = 0 keeps the classic trees (mean residual leaves,
    // squared-error splits) that saved models already hold.
    const GradientTreeLearner learner(features);
    GradientTreeOptions tree_options;
    tree_options.max_depth = options_.max_depth;
    tree_options.min_samples_split = options_.min_samples_split;
    tree_options.min_samples_leaf = options_.min_samples_leaf;
    std::vector<double> gradients(features.size(), 0.0);
    const std::vector<double> hessians(features.size(), 1.0);

    std::vector<std::vector<GradientBoostingRegressionTree>> trees;
    trees.reserve(static_cast<size_t>(options_.n_estimators));
    for (int estimator = 0; estimator < options_.n_estimators; ++estimator) {
        std::vector<GradientBoostingRegressionTree> round;
        round.reserve(class_count);
        for (size_t cls = 0; cls < class_count; ++cls) {
            for (size_t row = 0; row < features.size(); ++row) {
                const double y =
                    labels[row] == static_cast<int>(cls) ? 1.0 : 0.0;
                gradients[row] = Sigmoid(scores[row][cls]) - y;
            }
            auto tree = learner.Fit(gradients, hessians, tree_options);
            for (size_t row = 0; row < features.size(); ++row) {
                scores[row][cls] +=
                    options_.learning_rate * tree.PredictValue(features[row]);
            }
            round.push_back(std::move(tree));
        }
        trees.push_back(std::move(round));
    }

    GradientBoostingModel model;
    model.SetInitialScores(std::move(initial_scores));
    model.SetTrees(std::move(trees));
    model.SetLearningRate(options_.learning_rate);
    model.SetFeatureNames(feature_names);
    model.SetClassLabels(class_labels, numeric_labels);
    return model;
}

} // namespace cyxwiz
