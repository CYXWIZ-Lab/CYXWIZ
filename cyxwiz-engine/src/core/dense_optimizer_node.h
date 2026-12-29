#pragma once

#include "graph_model.h"
#include <cyxwiz/optimizers/dense.h>
#include <optional>

namespace cyxwiz {

inline std::optional<OptimizerType> DenseOptimizerType(gui::NodeType type) {
    switch (type) {
        case gui::NodeType::Lion: return OptimizerType::Lion;
        case gui::NodeType::Adamax: return OptimizerType::Adamax;
        case gui::NodeType::RAdam: return OptimizerType::RAdam;
        case gui::NodeType::Adafactor: return OptimizerType::Adafactor;
        case gui::NodeType::Muon: return OptimizerType::Muon;
        case gui::NodeType::ASGD: return OptimizerType::ASGD;
        case gui::NodeType::Rprop: return OptimizerType::Rprop;
        case gui::NodeType::LARS: return OptimizerType::LARS;
        default: return std::nullopt;
    }
}

inline bool IsSupportedOptimizerNodeType(gui::NodeType type) {
    return type == gui::NodeType::SGD ||
           type == gui::NodeType::Adam ||
           type == gui::NodeType::AdamW ||
           type == gui::NodeType::RMSprop ||
           type == gui::NodeType::Adagrad ||
           type == gui::NodeType::NAdam ||
           type == gui::NodeType::Adadelta ||
           type == gui::NodeType::LAMB || DenseOptimizerType(type).has_value();
}

}  // namespace cyxwiz
