#pragma once

#include "graph_model.h"

#include <cmath>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>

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
            return true;
        default:
            return false;
    }
}

// The loss nodes that read each row's length (TOFIX251 251.14): MSE, L1,
// Smooth L1 and Huber Loss take a padded target (a paired speech set's audio
// or durations) and average over its real steps only. One list for Compile,
// Properties and the code export; every other loss, extension losses too,
// reads each position of its targets, the padding too. The run finds the same
// four by their SDK class (SequenceLengthReader).
inline bool LossReadsTargetLengths(gui::NodeType type) {
    switch (type) {
        case gui::NodeType::MSELoss:
        case gui::NodeType::L1Loss:
        case gui::NodeType::SmoothL1Loss:
        case gui::NodeType::HuberLoss:
            return true;
        default:
            return false;
    }
}

// The words for a padded part's real steps: the audio's frames, the text's
// and the durations' tokens (the durations carry the text's lengths).
inline const char* PaddedPartStepsWord(const std::string& part) {
    return part == "audio" ? "frames" : "tokens";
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

// A comparison across batch rows needs peers even for a single selected
// sample. Pairs packed inside one item do not have this requirement.
inline bool LossComparesRows(gui::NodeType type) { return IsTimeToEventLossType(type); }

}  // namespace cyxwiz
