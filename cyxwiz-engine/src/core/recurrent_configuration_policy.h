#pragma once

#include "graph_model.h"

#include <algorithm>
#include <cerrno>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <map>
#include <optional>
#include <string>

namespace cyxwiz {
namespace recurrent_configuration_policy_detail {

inline std::string TrimLower(std::string value) {
    const auto first = std::find_if_not(
        value.begin(), value.end(),
        [](unsigned char c) { return std::isspace(c) != 0; });
    const auto last = std::find_if_not(
        value.rbegin(), value.rend(),
        [](unsigned char c) { return std::isspace(c) != 0; }).base();
    value = first < last ? std::string(first, last) : std::string{};
    std::transform(value.begin(), value.end(), value.begin(),
                   [](unsigned char c) {
                       return static_cast<char>(std::tolower(c));
                   });
    return value;
}

} // namespace recurrent_configuration_policy_detail

// The RNN cell activation as every reader takes it: the setting trimmed and
// lower-cased ("ReLU" is relu), "tanh" when it is absent or empty. The
// compile check refuses anything else.
inline std::string RnnNonlinearity(const std::map<std::string, std::string>& parameters) {
    const auto it = parameters.find("nonlinearity");
    if (it == parameters.end()) return "tanh";
    const std::string value = recurrent_configuration_policy_detail::TrimLower(it->second);
    return value.empty() ? std::string("tanh") : value;
}

// The LSTM / GRU / RNN dropout as every reader takes it (the model builder,
// the provider placement, the compile warning): the setting as a number, 0
// when it is absent, empty or not a number (the compile check refuses that).
// PyTorch's rule: dropped on every stacked layer's output but the last, while
// training only.
inline float RecurrentDropout(const std::map<std::string, std::string>& parameters) {
    const auto it = parameters.find("dropout");
    if (it == parameters.end()) return 0.0f;
    const std::string text = recurrent_configuration_policy_detail::TrimLower(it->second);
    if (text.empty()) return 0.0f;
    char* end = nullptr;
    const double value = std::strtod(text.c_str(), &end);
    if (end != text.c_str() + text.size() || !std::isfinite(value)) return 0.0f;
    return static_cast<float>(value);
}

// A warning for a recurrent dropout that does nothing: one stacked layer has
// no output between layers to drop (PyTorch warns the same).
inline std::optional<std::string> RecurrentDropoutWarning(gui::NodeType node_type,
                                                          const std::map<std::string, std::string>& parameters) {
    if (node_type != gui::NodeType::LSTM && node_type != gui::NodeType::GRU && node_type != gui::NodeType::RNN)
        return std::nullopt;
    const float dropout = RecurrentDropout(parameters);
    const auto layers = parameters.find("num_layers");
    const int num_layers = layers == parameters.end() ? 1 : std::atoi(layers->second.c_str());
    if (dropout <= 0.0f || num_layers > 1) return std::nullopt;
    const char* layer_name =
        node_type == gui::NodeType::LSTM ? "LSTM" : (node_type == gui::NodeType::GRU ? "GRU" : "RNN");
    return std::string(layer_name) +
           " dropout drops the outputs between stacked layers, so with 1 layer it does nothing. Set Layers "
           "to 2 or more, or add a Dropout node after the layer.";
}

// Parameter-dependent gaps for otherwise supported recurrent model layers.
// Header-only by design: focused model tests compile ModelBuilder directly and
// must receive the same fail-closed policy without linking the full Engine
// runtime-capability catalog.
inline std::optional<std::string>
ResolvePipelineUnsupportedSequentialModelConfigurationReason(
    gui::NodeType node_type,
    const std::map<std::string, std::string>& parameters) {
    if (node_type != gui::NodeType::LSTM &&
        node_type != gui::NodeType::GRU &&
        node_type != gui::NodeType::RNN) {
        return std::nullopt;
    }

    const char* layer_name = node_type == gui::NodeType::LSTM
        ? "LSTM"
        : (node_type == gui::NodeType::GRU ? "GRU" : "RNN");
    // Bidirectional RNN/LSTM/GRU training all run as split forward/reverse
    // branches (RNNModule/LSTMModule/GRUModule), each a proven
    // single-direction layer, so no directionality fails closed here.

    if (node_type == gui::NodeType::RNN) {
        const auto nonlinearity = parameters.find("nonlinearity");
        if (nonlinearity != parameters.end()) {
            const std::string value =
                recurrent_configuration_policy_detail::TrimLower(
                    nonlinearity->second);
            if (!value.empty() && value != "tanh" && value != "relu") {
                return std::string(
                    "RNN nonlinearity must be \"tanh\" or \"relu\"; the simple "
                    "RNN layer implements no other cell activation.");
            }
        }
    }

    const auto dropout = parameters.find("dropout");
    if (dropout == parameters.end()) {
        return std::nullopt;
    }
    const std::string dropout_text =
        recurrent_configuration_policy_detail::TrimLower(dropout->second);
    if (dropout_text.empty()) return std::nullopt;

    errno = 0;
    char* end = nullptr;
    const double dropout_value = std::strtod(dropout_text.c_str(), &end);
    if (errno == ERANGE || end != dropout_text.c_str() + dropout_text.size() ||
        !std::isfinite(dropout_value) || dropout_value < 0.0 || dropout_value >= 1.0) {
        return std::string(layer_name) + " dropout must be a number from 0 up to (not including) 1, got '" +
            dropout->second + "': the share of each stacked layer's outputs dropped while training.";
    }

    return std::nullopt;
}

} // namespace cyxwiz
