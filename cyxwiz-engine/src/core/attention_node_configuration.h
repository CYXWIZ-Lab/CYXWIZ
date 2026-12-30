#pragma once

#include "transformer_configuration_policy.h"
#include <stdexcept>

namespace cyxwiz {

// Cross and linear attention have distinct scalar parameters but share
// the same width and head defaults at compilation and construction.
struct AttentionNodeConfiguration {
    int width = 512;
    int heads = 8;
    float dropout = 0.0f;
    float eps = 1e-6f;
};

inline AttentionNodeConfiguration ReadAttentionNodeConfiguration(
    gui::NodeType type, const std::map<std::string, std::string>& parameters) {
    using namespace transformer_configuration_policy_detail;
    const bool linear = type == gui::NodeType::LinearAttention;
    const std::string name = linear ? "Linear Attention " : "Cross Attention ";
    AttentionNodeConfiguration out;
    const auto dimension = [&](const char* key, int& value) {
        if (const auto* text = FindNonEmpty(parameters, key)) {
            const auto n = ParseInteger(*text);
            if (!n || *n <= 0 || *n > (std::numeric_limits<int>::max)())
                throw std::invalid_argument(name + key + " must be a positive int32");
            value = static_cast<int>(*n);
        }
    };
    dimension("embed_dim", out.width);
    dimension("num_heads", out.heads);
    if (out.width % out.heads != 0)
        throw std::invalid_argument(name + "embed_dim " + std::to_string(out.width) +
                                    " must divide evenly into num_heads " + std::to_string(out.heads));
    if (const auto* text = FindNonEmpty(parameters, linear ? "eps" : "dropout")) {
        const auto x = ParseFiniteDouble(*text);
        if (linear) {
            if (!x || *x <= 0.0) throw std::invalid_argument(name + "eps must be a positive Float32 number");
            out.eps = static_cast<float>(*x);
        } else {
            if (!x || *x < 0.0 || static_cast<float>(*x) >= 1.0f)
                throw std::invalid_argument(name + "dropout must be a Float32 number in [0, 1)");
            out.dropout = static_cast<float>(*x);
        }
    }
    return out;
}

}  // namespace cyxwiz
