#pragma once

// The answer a graph that trains nothing gives: which of its steps' columns a
// cross-validation scores (TOFIX274 274.2c, 274.4b). One rule, read by the
// Data Split's policy (training_input_preparation.h), the cross-validation
// (cross_validation_runner.h) and its view.
//
// Answers are the prediction column of each model step before the Data Split
// that learns from the Train rows (Cox Model, Gradient Boosting, Random Forest,
// Decision Tree) and the combined column of each Combine Predictions made from
// such a step's answer. An answer is used when a later step names it: a model
// step in its feature columns, a Combine Predictions in its prediction columns.
// (A model step with no feature list leaves the model outputs out, so it uses
// none.) The one answer no later step uses is the one scored. It is refused
// when a step behind it reads what a step that learns from every row gave (a
// KNN's class, a cluster id): that step has seen the rows a fold holds out.

#include "graph_model.h"

#include <optional>
#include <string>
#include <vector>

namespace cyxwiz {

// What a graph's folds are scored by: its target's kind.
enum class CrossValidationTarget { Classes, Numbers, TimeToEvent };

// The model steps whose answers can be scored, as the refusals list them:
// they learn from the Train rows only and predict every row.
inline constexpr const char* kFittedModelNames = "Cox Model, Gradient Boosting, Random Forest or Decision Tree";

// How the words of a fitted-model graph name its model. The words of a graph
// with one Cox Model are the defaults.
struct FittedModelWords {
    // What is fitted, after "the graph's": the kind of model as its node is
    // called ("Cox Model", "Random Forest"); "model steps" for a blend.
    std::string fitted = "Cox Model";
    bool several = false;  // "model steps are", not "Cox Model is"
    // The Combine Predictions node's name, where the words speak of the score
    // and not of the fit; "" when the answer is the model's own.
    std::string blend{};

    const char* Is() const { return several ? "are" : "is"; }
    const char* Has() const { return several ? "have" : "has"; }
};

// One model step behind the answer.
struct FittedModelMember {
    int node = -1;
    std::string name;
    std::string model;  // the kind of model, as its node is called: "Gradient Boosting"
    CrossValidationTarget kind = CrossValidationTarget::TimeToEvent;
    std::string target_column;  // time to event: the time column
    std::string event_column;   // time to event only
};

// The answer a fitted-model graph's folds are scored by. `refusal` says in
// words why the graph's answer cannot be scored; the other fields then describe
// its first time-to-event model step (whose event shares a Data Split keeps
// either way), else its first model step.
struct FittedModelStep {
    int node = -1;  // the step that gives the answer: a model step, or a Combine Predictions
    std::string name;
    std::string model;  // the kind of step, as its node is called: "Cox Model", "Combine Predictions"
    CrossValidationTarget kind = CrossValidationTarget::TimeToEvent;
    std::string target_column;              // classes and numbers
    std::string time_column, event_column;  // time to event
    // The answer's column: a risk, a predicted number or class, or the
    // combined column.
    std::string risk_column = "risk";
    // The model steps behind the answer: the step itself, or those a blend
    // is made from (through other blends too), each once.
    std::vector<FittedModelMember> members;
    std::string refusal;

    bool IsBlend() const { return !members.empty() && members.front().node != node; }
    FittedModelWords Words() const;
};

// None for a graph that trains (a loss: its model steps before the Data Split
// refit per fold through RunCrossValidation), for one with no Data Split whose
// parts are drawn (a time series splits itself), and for one with no model
// step before it. A graph whose only answers come from steps that learn from
// every row (PipelineStepLearnsFromEveryRow) gives a refusal, and so does an
// answer made from one of theirs: such a step has seen the rows a fold holds
// out.
std::optional<FittedModelStep> FittedModelStepOf(const std::vector<gui::MLNode>& nodes,
                                                 const std::vector<gui::NodeLink>& links);

}  // namespace cyxwiz
