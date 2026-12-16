#pragma once

#include "graph_model.h"

#include <map>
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
            return true;
        default:
            return false;
    }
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

}  // namespace cyxwiz
