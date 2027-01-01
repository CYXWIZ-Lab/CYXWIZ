#include "loss_prediction_form.h"
#include "graph_compiler.h"

#include <unordered_map>
#include <unordered_set>

namespace cyxwiz {

namespace {

// Nodes that hand their input on without changing what the values mean.
bool IsShapeOnly(gui::NodeType type) {
    switch (type) {
        case gui::NodeType::Output:
        case gui::NodeType::Identity:
        case gui::NodeType::Dropout:
        case gui::NodeType::Flatten:
        case gui::NodeType::Reshape:
        case gui::NodeType::View:
        case gui::NodeType::Squeeze:
        case gui::NodeType::Unsqueeze:
            return true;
        default:
            return false;
    }
}

const CompiledGraphNode* FindPlanNode(const CompiledGraphPlan& plan, int node_id) {
    for (const auto& node : plan.nodes) {
        if (node.node_id == node_id) return &node;
    }
    return nullptr;
}

// The node feeding `node`'s first Tensor input (the one edge into its first
// input pin; a node without one has nothing before it).
const CompiledGraphNode* FeedingNode(const CompiledGraphPlan& plan, const CompiledGraphNode& node) {
    if (node.input_pin_ids.empty()) return nullptr;
    const int first_pin = node.input_pin_ids.front();
    for (const auto& edge : plan.edges) {
        if (edge.to_node_id == node.node_id && edge.to_pin_id == first_pin) {
            return FindPlanNode(plan, edge.from_node_id);
        }
    }
    return nullptr;
}

const CompiledGraphNode* SkipShapeOnly(const CompiledGraphPlan& plan, const CompiledGraphNode* node) {
    std::unordered_set<int> seen;
    while (node && IsShapeOnly(node->type) && seen.insert(node->node_id).second) {
        node = FeedingNode(plan, *node);
    }
    return node;
}

bool IsProbabilityMaskLoss(gui::NodeType type) {
    return type == gui::NodeType::SoftDiceLoss || type == gui::NodeType::TverskyLoss ||
           type == gui::NodeType::JaccardLoss;
}

bool IsContinuousLoss(gui::NodeType type) {
    return type == gui::NodeType::MSELoss || type == gui::NodeType::L1Loss ||
           type == gui::NodeType::SmoothL1Loss || type == gui::NodeType::HuberLoss;
}

std::string Quoted(const LastPredictionOp& op) {
    return op.node_name.empty() ? std::string("the last layer") : "'" + op.node_name + "'";
}

}  // namespace

PredictionForm PredictionFormOfNode(gui::NodeType type) {
    switch (type) {
        case gui::NodeType::Sigmoid:
        case gui::NodeType::Hardsigmoid:
            return PredictionForm::Probability;
        case gui::NodeType::Softmax:
            return PredictionForm::Softmax;
        // Activations whose values are not 0..1 probabilities.
        case gui::NodeType::Tanh:
        case gui::NodeType::ReLU:
        case gui::NodeType::LeakyReLU:
        case gui::NodeType::PReLU:
        case gui::NodeType::ELU:
        case gui::NodeType::SELU:
        case gui::NodeType::GELU:
        case gui::NodeType::Swish:
        case gui::NodeType::Mish:
        case gui::NodeType::Hardswish:
        case gui::NodeType::ReLU6:
        // Layers: their outputs are raw scores.
        case gui::NodeType::Dense:
        case gui::NodeType::TimeDistributed:
        case gui::NodeType::Conv1D:
        case gui::NodeType::Conv2D:
        case gui::NodeType::Conv3D:
        case gui::NodeType::DepthwiseConv2D:
        case gui::NodeType::ConvTranspose2D:
        case gui::NodeType::MaxPool2D:
        case gui::NodeType::AvgPool2D:
        case gui::NodeType::MaxPool1D:
        case gui::NodeType::AvgPool1D:
        case gui::NodeType::GlobalMaxPool:
        case gui::NodeType::GlobalAvgPool:
        case gui::NodeType::AdaptiveAvgPool:
        case gui::NodeType::BatchNorm:
        case gui::NodeType::LayerNorm:
        case gui::NodeType::RNN:
        case gui::NodeType::LSTM:
        case gui::NodeType::GRU:
        case gui::NodeType::Embedding:
        case gui::NodeType::MultiHeadAttention:
        case gui::NodeType::CrossAttention:
        case gui::NodeType::LengthRegulator:
        case gui::NodeType::MonotonicAlignment:
        case gui::NodeType::DurationAverage:
        case gui::NodeType::ApplyMask:
        case gui::NodeType::LinearAttention:
        case gui::NodeType::TransformerEncoder:
        case gui::NodeType::TransformerDecoder:
        case gui::NodeType::PositionalEncoding:
        case gui::NodeType::SqueezeExcitation:
        case gui::NodeType::AttentivePool:
        case gui::NodeType::CosineDense:
        case gui::NodeType::Upsample:
        case gui::NodeType::PixelShuffle:
            return PredictionForm::Scores;
        default:
            return PredictionForm::Unknown;
    }
}

LastPredictionOp FindLastPredictionOp(const CompiledGraphPlan& plan, const CompiledLossHead& head) {
    LastPredictionOp out;
    if (!plan.available || head.loss_node_id < 0 || head.prediction_pin_id < 0) return out;
    const CompiledGraphNode* node = nullptr;
    for (const auto& edge : plan.edges) {
        if (edge.to_node_id == head.loss_node_id && edge.to_pin_id == head.prediction_pin_id) {
            node = FindPlanNode(plan, edge.from_node_id);
            break;
        }
    }
    node = SkipShapeOnly(plan, node);
    if (!node || node->node_id == plan.data_node_id) return out;
    out.node_id = node->node_id;
    out.node_name = node->name;
    out.node_type = node->type;
    out.form = PredictionFormOfNode(node->type);
    if (node->type == gui::NodeType::TensorLog) {
        const CompiledGraphNode* before = SkipShapeOnly(plan, FeedingNode(plan, *node));
        if (before && before->type == gui::NodeType::Softmax) {
            out.form = PredictionForm::LogSoftmax;
            out.softmax_node_id = before->node_id;
        }
    }
    return out;
}

PredictionForm ModelPredictionForm(const TrainingConfiguration& config) {
    using Type = gui::NodeType;
    if (config.loss_type == Type::BCELoss) return PredictionForm::Probability;
    if (config.loss_type == Type::BCEWithLogits || config.output_activation_left_out_node_id >= 0)
        return PredictionForm::Scores;
    PredictionForm last = PredictionForm::Unknown;
    if (config.graph_plan.available && !config.graph_plan.heads.empty()) {
        // A later layer in the plan can belong to a different loss.
        last = FindLastPredictionOp(config.graph_plan, config.graph_plan.heads.front()).form;
    } else {
        for (auto it = config.layers.rbegin(); it != config.layers.rend(); ++it) {
            if (IsShapeOnly(it->type)) continue;
            last = PredictionFormOfNode(it->type);
            break;
        }
    }
    if (last == PredictionForm::Softmax) return last;
    if (config.loss_type == Type::NLLLoss) return PredictionForm::LogSoftmax;
    // CE and Focal apply softmax even to bounded inputs such as a Sigmoid.
    if (config.loss_type == Type::CrossEntropyLoss || config.loss_type == Type::FocalLoss ||
        config.loss_type == Type::PreferencePairLoss) return PredictionForm::Scores;
    return last;
}

std::string DecisionScoresForModel(const TrainingConfiguration& config) {
    if (config.loss_type == gui::NodeType::BCEWithLogits) return "sigmoid";
    switch (ModelPredictionForm(config)) {
        case PredictionForm::Probability:
        case PredictionForm::Softmax: return "probabilities";
        case PredictionForm::LogSoftmax: return "log_probabilities";
        case PredictionForm::Scores: return "logits";
        default: return config.decision.scores;
    }
}

std::string LossDisplayName(gui::NodeType loss_type) {
    switch (loss_type) {
        case gui::NodeType::CrossEntropyLoss: return "Cross Entropy";
        case gui::NodeType::FocalLoss: return "Focal Loss";
        case gui::NodeType::BCELoss: return "BCE Loss";
        case gui::NodeType::BCEWithLogits: return "BCE with Logits";
        case gui::NodeType::NLLLoss: return "NLL Loss";
        case gui::NodeType::PreferencePairLoss: return "Preference Loss (DPO)";
        case gui::NodeType::CoxLoss: return "Cox Loss";
        case gui::NodeType::SISDRLoss: return "SI-SDR Loss";
        case gui::NodeType::MultiResolutionStftLoss: return "Multi-Resolution STFT Loss";
        case gui::NodeType::MSELoss: return "MSE Loss";
        case gui::NodeType::L1Loss: return "L1 Loss";
        case gui::NodeType::SmoothL1Loss: return "Smooth L1 Loss";
        case gui::NodeType::HuberLoss: return "Huber Loss";
        case gui::NodeType::SoftDiceLoss: return "Soft Dice Loss";
        case gui::NodeType::TverskyLoss: return "Tversky Loss";
        case gui::NodeType::JaccardLoss: return "Jaccard Loss";
        case gui::NodeType::TripletLoss: return "Triplet Loss";
        case gui::NodeType::ContrastiveLoss: return "Contrastive Loss";
        case gui::NodeType::CosineEmbeddingLoss: return "Cosine Embedding Loss";
        case gui::NodeType::AngularMarginLoss: return "Angular Margin Loss";
        case gui::NodeType::MatchingPairsLoss: return "Matching Pairs Loss";
        default: return "The loss";
    }
}

bool LossAppliesLastOp(gui::NodeType loss_type, const LastPredictionOp& last_op) {
    if (last_op.node_id < 0) return false;
    if (last_op.form == PredictionForm::Softmax)
        return loss_type == gui::NodeType::CrossEntropyLoss || loss_type == gui::NodeType::FocalLoss ||
               loss_type == gui::NodeType::PreferencePairLoss;
    if (last_op.form == PredictionForm::Probability) return loss_type == gui::NodeType::BCEWithLogits;
    return false;
}

LossFormCheck CheckLossPredictionForm(gui::NodeType loss_type,
                                      const LastPredictionOp& last_op,
                                      size_t output_width) {
    LossFormCheck out;
    if (last_op.form == PredictionForm::Unknown) {
        out.verdict = LossFormVerdict::NoCheck;
        return out;
    }
    const std::string op = Quoted(last_op);

    // A Softmax over one value is always 1, whatever the loss (embedding
    // losses and extension losses too).
    if (last_op.form == PredictionForm::Softmax && output_width == 1) {
        out.verdict = LossFormVerdict::Error;
        out.on_last_op = true;
        out.message = "Softmax " + op +
                      " runs over one value, which is always 1: the model cannot learn. Use a Sigmoid, "
                      "or no activation";
        return out;
    }

    const bool checked = loss_type == gui::NodeType::CrossEntropyLoss || loss_type == gui::NodeType::FocalLoss ||
                         loss_type == gui::NodeType::BCELoss || loss_type == gui::NodeType::BCEWithLogits ||
                         loss_type == gui::NodeType::NLLLoss || loss_type == gui::NodeType::PreferencePairLoss ||
                         loss_type == gui::NodeType::CoxLoss || IsContinuousLoss(loss_type) ||
                         IsProbabilityMaskLoss(loss_type);
    if (!checked) {
        out.verdict = LossFormVerdict::NoCheck;
        return out;
    }
    const std::string loss = LossDisplayName(loss_type);

    switch (loss_type) {
        case gui::NodeType::CrossEntropyLoss:
        case gui::NodeType::FocalLoss:
        case gui::NodeType::PreferencePairLoss:
            if (last_op.form == PredictionForm::Probability) {
                out.verdict = LossFormVerdict::Warning;
                out.on_last_op = true;
                out.message = loss + " applies softmax itself; " + op +
                              " squeezes its scores to 0..1 first, so the model learns worse. Remove it";
            } else if (last_op.form == PredictionForm::Softmax) {
                out.verdict = LossFormVerdict::LeftOut;
                out.on_last_op = true;
                out.message = "Softmax " + op + " is left out of the trained model: " + loss + " applies it";
            }
            return out;
        case gui::NodeType::BCEWithLogits:
            if (last_op.form == PredictionForm::Probability) {
                out.verdict = LossFormVerdict::LeftOut;
                out.on_last_op = true;
                out.message = op + " is left out of the trained model: BCE with Logits applies the sigmoid";
            } else if (last_op.form == PredictionForm::LogSoftmax) {
                out.verdict = LossFormVerdict::Error;
                out.message = "Softmax then Tensor Log gives log-probabilities, and BCE with Logits takes raw "
                              "scores: remove the Softmax and the Tensor Log";
            }
            return out;
        case gui::NodeType::BCELoss:
            if (last_op.form == PredictionForm::Scores) {
                out.verdict = LossFormVerdict::Error;
                out.message = "BCE Loss takes probabilities 0..1, and " + op +
                              " gives raw scores: put a Sigmoid right before the loss, or use BCE with Logits "
                              "on the raw scores";
            } else if (last_op.form == PredictionForm::LogSoftmax) {
                out.verdict = LossFormVerdict::Error;
                out.message = "BCE Loss takes probabilities 0..1, and Softmax then Tensor Log gives "
                              "log-probabilities (0 or less): put a Sigmoid right before the loss instead";
            }
            return out;
        // A log risk: any real number, no activation.
        case gui::NodeType::CoxLoss:
            if (last_op.form == PredictionForm::Probability || last_op.form == PredictionForm::LogSoftmax) {
                out.verdict = LossFormVerdict::Warning;
                out.message = "Cox Loss reads a log risk (any number, no activation), and " + op +
                              " bounds it: remove it, so the model can rank the rows freely";
            }
            return out;
        case gui::NodeType::NLLLoss:
            if (last_op.form != PredictionForm::LogSoftmax) {
                out.verdict = LossFormVerdict::Error;
                out.message = "NLL Loss takes log-probabilities, and " + op +
                              " does not give them: put Softmax then Tensor Log right before the loss, or use "
                              "Cross Entropy (the same maths on raw scores)";
            }
            return out;
        default:
            break;
    }
    if (IsProbabilityMaskLoss(loss_type) &&
        (last_op.form == PredictionForm::Scores || last_op.form == PredictionForm::LogSoftmax)) {
        out.verdict = LossFormVerdict::Warning;
        out.message = loss + " takes probability masks (0..1), and " + op +
                      " does not give them: put a Sigmoid (or a Softmax) right before the loss";
    }
    return out;
}

}  // namespace cyxwiz
