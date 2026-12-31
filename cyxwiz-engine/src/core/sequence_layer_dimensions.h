#pragma once

#include "sequence_projection_configuration_policy.h"

namespace cyxwiz {

// Keep legacy graphs with absent settings consistent with the editor
// and model construction. Explicit sizes must fit the signed parser.
inline constexpr int kDefaultEmbeddingWidth = 256;
inline constexpr int kDefaultRecurrentWidth = 128;

inline std::optional<std::string> InvalidRecurrentDimensions(
    gui::NodeType type, const std::map<std::string, std::string>& parameters) {
    const char* name = nullptr;
    switch (type) {
        case gui::NodeType::LSTM: name = "LSTM"; break;
        case gui::NodeType::GRU: name = "GRU"; break;
        case gui::NodeType::RNN: name = "RNN"; break;
        default: return std::nullopt;
    }
    using sequence_projection_configuration_policy_detail::ValidatePositiveInt;
    if (auto error = ValidatePositiveInt(parameters, "hidden_size", 1, name)) return error;
    return ValidatePositiveInt(parameters, "num_layers", 1, name);
}

}  // namespace cyxwiz
