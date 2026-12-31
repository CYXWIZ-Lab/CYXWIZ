#pragma once

#include "dense_activation_configuration_policy.h"

namespace cyxwiz {

// PReLU is a trainable layer. Its count and initial slope must agree across
// compilation, model construction and Python exports, including legacy text.
struct PReLUConfiguration {
    int slopes = 1;
    float initial = 0.25f;
    std::string error;
};

inline PReLUConfiguration ReadPReLUConfiguration(const std::map<std::string, std::string>& parameters) {
    using namespace dense_activation_configuration_policy_detail;
    PReLUConfiguration result;
    if (const auto* text = FindNonEmpty(parameters, "num_parameters")) {
        const auto count = ParseInteger(*text);
        if (!count || *count < 1 || *count > (std::numeric_limits<int>::max)()) {
            result.error = "PReLU num_parameters must be a positive int32";
            return result;
        }
        result.slopes = static_cast<int>(*count);
    }
    if (const auto* text = FindNonEmpty(parameters, "init")) {
        const auto value = ParseFiniteFloat(*text);
        if (!value) {
            result.error = "PReLU init must be a finite Float32 value";
            return result;
        }
        result.initial = static_cast<float>(*value);
    }
    return result;
}

} // namespace cyxwiz
