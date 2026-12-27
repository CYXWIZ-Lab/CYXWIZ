#pragma once

#include <string>
#include <vector>

namespace cyxwiz {

struct GradientBoostingRegressionNode {
    bool is_leaf = true;
    int feature_index = -1;
    double threshold = 0.0;
    int left_child = -1;
    int right_child = -1;
    double value = 0.0;
};

class GradientBoostingRegressionTree {
public:
    double PredictValue(const std::vector<double>& row) const;

    void SetNodes(std::vector<GradientBoostingRegressionNode> nodes);
    const std::vector<GradientBoostingRegressionNode>& Nodes() const {
        return nodes_;
    }
    int MaxDepth() const;

private:
    int MaxDepthFromNode(int node_index) const;

    std::vector<GradientBoostingRegressionNode> nodes_;
};

// What a boosted model predicts (TOFIX274 274.2b1). Classes: one tree per class each round, one against
// the rest, and the class with the largest score wins. Numbers: one tree each round, and the number is the
// starting score plus the learning rate times each tree's value. TimeToEvent (274.2b2): the same sum, read
// as a risk (higher = the event is expected sooner).
enum class GradientBoostingObjective { Classes, Numbers, TimeToEvent };

// The objective's word, as the node's `objective` and a saved model's "objective" write it: "classes",
// "numbers", "time_to_event".
const char* GradientBoostingObjectiveName(GradientBoostingObjective objective);
// The objective a word names; false for a word this Engine does not know.
bool ParseGradientBoostingObjective(const std::string& name, GradientBoostingObjective& objective);

class GradientBoostingModel {
public:
    // A classes model's class (an index into ClassLabels) for each row. A model of another objective has
    // no classes: asking it for one throws std::logic_error.
    int PredictClass(const std::vector<double>& row) const;
    std::vector<int> PredictClasses(
        const std::vector<std::vector<double>>& rows) const;
    // One number for each row: a numbers model's number, a time-to-event model's risk. A classes model
    // gives classes: asking it for a number throws std::logic_error.
    double PredictNumber(const std::vector<double>& row) const;
    std::vector<double> PredictNumbers(
        const std::vector<std::vector<double>>& rows) const;

    void SetObjective(GradientBoostingObjective objective);
    void SetInitialScores(std::vector<double> scores);
    void SetTrees(std::vector<std::vector<GradientBoostingRegressionTree>> trees);
    void SetLearningRate(double learning_rate);
    void SetFeatureNames(std::vector<std::string> feature_names);
    void SetClassLabels(std::vector<std::string> labels, bool numeric_labels);

    GradientBoostingObjective Objective() const { return objective_; }
    // trees[round][class]; a numbers or time-to-event model has one tree a round.
    const std::vector<std::vector<GradientBoostingRegressionTree>>& Trees() const {
        return trees_;
    }
    // One per class; a numbers model's one starting score (the mean of the targets it learned from), a
    // time-to-event model's one starting score (0).
    const std::vector<double>& InitialScores() const { return initial_scores_; }
    // Empty for a numbers or time-to-event model.
    const std::vector<std::string>& ClassLabels() const { return class_labels_; }
    const std::vector<std::string>& FeatureNames() const { return feature_names_; }
    double LearningRate() const { return learning_rate_; }
    bool HasNumericLabels() const { return numeric_labels_; }
    int MaxDepth() const;

private:
    GradientBoostingObjective objective_ = GradientBoostingObjective::Classes;
    std::vector<double> initial_scores_;
    std::vector<std::vector<GradientBoostingRegressionTree>> trees_;
    std::vector<std::string> class_labels_;
    std::vector<std::string> feature_names_;
    double learning_rate_ = 0.1;
    bool numeric_labels_ = false;
};

} // namespace cyxwiz
