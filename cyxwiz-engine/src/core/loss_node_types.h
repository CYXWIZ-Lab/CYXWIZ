#pragma once

#include "graph_model.h"

#include <cmath>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace cyxwiz {

// The built-in loss nodes: one list for the compiler, the code export and the
// debugger (the export's own copy left the metric-learning losses out, so such
// a graph exported a cross-entropy criterion).
inline bool IsBuiltInLossNodeType(gui::NodeType type) {
    switch (type) {
        case gui::NodeType::MSELoss:
        case gui::NodeType::CrossEntropyLoss:
        case gui::NodeType::FocalLoss:
        case gui::NodeType::BCELoss:
        case gui::NodeType::BCEWithLogits:
        case gui::NodeType::L1Loss:
        case gui::NodeType::SmoothL1Loss:
        case gui::NodeType::HuberLoss:
        case gui::NodeType::NLLLoss:
        case gui::NodeType::SoftDiceLoss:
        case gui::NodeType::TverskyLoss:
        case gui::NodeType::JaccardLoss:
        case gui::NodeType::TripletLoss:
        case gui::NodeType::ContrastiveLoss:
        case gui::NodeType::CosineEmbeddingLoss:
        case gui::NodeType::PreferencePairLoss:
        case gui::NodeType::CoxLoss:
        case gui::NodeType::SISDRLoss:
        case gui::NodeType::MultiResolutionStftLoss:
        case gui::NodeType::AngularMarginLoss:
        case gui::NodeType::MatchingPairsLoss:
            return true;
        default:
            return false;
    }
}

// A loss node's Targets input: the Labels pin every loss makes, or in an
// older graph the input named Targets; null when it has none.
inline const gui::NodePin* LossTargetsPin(const gui::MLNode& loss) {
    for (const auto& pin : loss.inputs)
        if (pin.type == gui::PinType::Labels) return &pin;
    for (const auto& pin : loss.inputs)
        if (pin.name == "Targets") return &pin;
    return nullptr;
}

// A loss node's Predictions input: the pin named so, or its first input; null
// when it has none.
inline const gui::NodePin* LossPredictionsPin(const gui::MLNode& loss) {
    for (const auto& pin : loss.inputs)
        if (pin.name == "Predictions") return &pin;
    return loss.inputs.empty() ? nullptr : &loss.inputs.front();
}

// The node that feeds a loss node's Predictions; null when none does.
inline const gui::MLNode* PredictionSourceOf(const gui::MLNode& loss, const std::vector<gui::MLNode>& nodes,
                                             const std::vector<gui::NodeLink>& links) {
    const gui::NodePin* predictions = LossPredictionsPin(loss);
    if (!predictions) return nullptr;
    for (const auto& link : links) {
        if (link.to_node != loss.id || link.to_pin != predictions->id) continue;
        for (const auto& node : nodes)
            if (node.id == link.from_node) return &node;
    }
    return nullptr;
}

// The losses that compare a sound with the sound it should be (TOFIX251
// 251.21d): their targets are the clean clips of a noise removal run, each
// read over its own samples, and nothing else.
inline bool IsSoundLossType(gui::NodeType type) {
    return type == gui::NodeType::SISDRLoss || type == gui::NodeType::MultiResolutionStftLoss;
}

// The loss nodes that read each row's length (TOFIX251 251.14): MSE, L1,
// Smooth L1 and Huber Loss take a padded target (a paired speech set's audio
// or durations) and average over its real steps only. One list for Compile,
// Properties and the code export; every other loss, extension losses too,
// reads each position of its targets, the padding too. The sound losses
// (251.21d) read each clip's own samples. The run finds them all by their SDK
// class (SequenceLengthReader).
inline bool LossReadsTargetLengths(gui::NodeType type) {
    switch (type) {
        case gui::NodeType::MSELoss:
        case gui::NodeType::L1Loss:
        case gui::NodeType::SmoothL1Loss:
        case gui::NodeType::HuberLoss:
            return true;
        default:
            return IsSoundLossType(type);
    }
}

// The words for a padded part's real steps: the audio's frames, a clean
// clip's samples, the text's and the durations' tokens (the durations carry the
// text's lengths).
inline const char* PaddedPartStepsWord(const std::string& part) {
    return part == "audio" ? "frames" : part == "clean" ? "samples" : "tokens";
}

// A regression loss node's `targets` parameter (TOFIX251 251.14, ruling Q4):
// "as_is" (the default) or "log1p", log(1 + target) applied on the device in
// the step's target cast (the durations as log frames; Compile accepts it on
// the durations part only).
inline constexpr const char* kLossTargetsParameter = "targets";
inline constexpr const char* kLossTargetsLog1p = "log1p";
inline bool LossTargetsLog1p(const std::map<std::string, std::string>& loss_params) {
    const auto it = loss_params.find(kLossTargetsParameter);
    return it != loss_params.end() && it->second == kLossTargetsLog1p;
}

// A built-in loss node's weight in the graph's objective (TOFIX251 251.15):
// the graph trains on the sum of each loss times its weight. The key is not
// "weight", which Cross Entropy reads as its class weights (torch's weight=).
// Read by the objective, never by the SDK loss.
inline constexpr const char* kLossWeightParameter = "loss_weight";
// The weight a loss node's parameters give: 1 when unset; empty when it is
// not a finite number above 0 (Compile refuses it by name).
inline std::optional<float> LossWeightOf(const std::map<std::string, std::string>& loss_params) {
    const auto it = loss_params.find(kLossWeightParameter);
    if (it == loss_params.end() || it->second.empty()) return 1.0f;
    try {
        size_t used = 0;
        const float weight = std::stof(it->second, &used);
        if (used != it->second.size() || !std::isfinite(weight) || !(weight > 0.0f)) return std::nullopt;
        return weight;
    } catch (const std::exception&) {
        return std::nullopt;
    }
}

// The metric-learning losses train on stacked pairs or triplets (the Pair /
// Triplet Dataset Builder's batch): such a loss trains alone.
inline bool IsMetricLearningLossType(gui::NodeType type) {
    return type == gui::NodeType::TripletLoss || type == gui::NodeType::ContrastiveLoss ||
           type == gui::NodeType::CosineEmbeddingLoss;
}

// The time-to-event losses (TOFIX269 269.1): their targets are a time and an
// event column, [B, 2], and their risk sets are the batch, so such a loss
// trains alone.
inline bool IsTimeToEventLossType(gui::NodeType type) { return type == gui::NodeType::CoxLoss; }

// The losses that learn which rows of two sides belong together (TOFIX222):
// each row of the batch is compared with every other, so such a loss trains
// alone. Its targets say which rows are the same thing: a part of the batch it
// compares with itself, row by row, and never with the prediction, so the part
// may also be what the model reads, and may be padded token ids.
inline bool LossComparesPairs(gui::NodeType type) { return type == gui::NodeType::MatchingPairsLoss; }

// A comparison across batch rows needs peers even for a single selected
// sample. Pairs packed inside one item do not have this requirement.
inline bool LossComparesRows(gui::NodeType type) { return IsTimeToEventLossType(type) || LossComparesPairs(type); }

}  // namespace cyxwiz
