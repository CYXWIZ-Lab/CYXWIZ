#pragma once

// The loss against the model's last operation (TOFIX242 2.7a, TRN-18): what
// each loss takes (raw scores, probabilities, log-probabilities) against what
// the last op on the prediction path gives. Pure: the graph compiler runs it
// over its compiled plan and turns the verdict into a compile issue.

#include "compiled_graph_plan.h"
#include "graph_model.h"

#include <cstddef>
#include <string>

namespace cyxwiz {

// What the last op on the prediction path gives the loss.
enum class PredictionForm {
    Unknown,       // an extension or Python layer, a graph op, a tensor op: no check
    Scores,        // a layer (Dense, Conv, ...) or Tanh / the ReLU family: any real value
    Probability,   // Sigmoid, Hardsigmoid: 0..1 per value
    Softmax,       // Softmax: a probability distribution over the last axis
    LogSoftmax,    // Softmax then Tensor Log: log-probabilities (0 or less)
};

struct TrainingConfiguration;

// The output the trained classifier actually produces. The canvas can
// contain a final activation that Compile omitted from the executable.
PredictionForm ModelPredictionForm(const TrainingConfiguration& config);
std::string DecisionScoresForModel(const TrainingConfiguration& config);

// The last op found by walking back from a loss's prediction pin (`head`, one
// of plan.heads) over the shape-only nodes (Output, Identity, Dropout,
// Flatten, Reshape, View, Squeeze, Unsqueeze).
struct LastPredictionOp {
    PredictionForm form = PredictionForm::Unknown;
    int node_id = -1;          // the op (the Tensor Log for LogSoftmax)
    std::string node_name;
    gui::NodeType node_type = gui::NodeType::Unknown;
    int softmax_node_id = -1;  // LogSoftmax: the Softmax before the Tensor Log
};

LastPredictionOp FindLastPredictionOp(const CompiledGraphPlan& plan, const CompiledLossHead& head);

// The form one node gives, on its own (Tensor Log is Unknown here: it is
// LogSoftmax only after a Softmax, which FindLastPredictionOp decides).
PredictionForm PredictionFormOfNode(gui::NodeType type);

enum class LossFormVerdict {
    Ok,
    NoCheck,   // the loss takes any form (embeddings), or an extension loss
    LeftOut,   // the loss applies this activation itself: it is left out of the trained model (Info)
    Warning,   // trains, worse than intended
    Error,     // the run would refuse it, or the loss is not what the node says
};

struct LossFormCheck {
    LossFormVerdict verdict = LossFormVerdict::Ok;
    // Where the issue goes: the last op's node (LeftOut, an activation to
    // remove, a Softmax over one value) or the loss node.
    bool on_last_op = false;
    std::string message;
};

// The loss's name as the user reads it ("Cross Entropy", "BCE with Logits").
std::string LossDisplayName(gui::NodeType loss_type);

// One cell of the table. output_width is the model's output width (0 when
// unknown); a Softmax over one value is refused for every loss.
LossFormCheck CheckLossPredictionForm(gui::NodeType loss_type,
                                      const LastPredictionOp& last_op,
                                      size_t output_width);

// True when the loss applies this last op itself (Softmax before Cross
// Entropy / Focal, Sigmoid or Hardsigmoid before BCE with Logits): the graph
// compiler and every code export leave that one node out.
bool LossAppliesLastOp(gui::NodeType loss_type, const LastPredictionOp& last_op);

}  // namespace cyxwiz
