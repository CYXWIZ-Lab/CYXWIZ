#pragma once

// The small models a text plan is tried with: every block form, every
// activation, every layer a text model is stacked from. Used by the test of
// the plan (test_text_plan.cpp) and by the test of the module that runs a plan
// (test_text_runtime_module.cpp), so both try the same models.

#include "core/text_runtime/text_plan.h"

#include <cyxwiz/layers/transformer.h>
#include <cyxwiz/sequential.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace text_plan_cases {

inline constexpr size_t kVocab = 11, kWidth = 16, kHeads = 4, kFeedForward = 24, kLongest = 64;

// The token that a table with a zero row gives zeros for, 3, is in it twice
inline const std::vector<int64_t> kTokens = {1, 4, 7, 2, 9, 3, 3, 5, 10, 0, 6, 8};

inline bool IsGradient(const std::string& name) { return name.find("grad") != std::string::npos; }

// Makes a layer's weights whose name ends with one of `keys` larger, so that what they feed (an activation) is
// tried far from 0 too: activations that agree near 0 differ there
inline void Widen(cyxwiz::Module& module, const std::vector<std::string>& keys, float times) {
    auto weights = module.GetParameters();
    for (auto& [name, tensor] : weights) {
        const bool wanted = std::any_of(keys.begin(), keys.end(), [&](const std::string& key) {
            return name.size() >= key.size() && name.compare(name.size() - key.size(), key.size(), key) == 0;
        });
        if (!wanted || IsGradient(name) || tensor.GetDataType() != cyxwiz::DataType::Float32) continue;
        float* values = tensor.MutableData<float>();
        for (size_t i = 0; i < tensor.NumElements(); ++i) values[i] *= times;
    }
    module.SetParameters(weights);
}

// A model of two blocks
struct Variant {
    std::string label;
    cyxwiz::TransformerBlockOptions options;
    bool pre_norm = true;
    int positions = 0;  // 0 none, 1 sine, 2 learned
    bool tied = false;
    int padding = -1;  // the token the table gives zeros for
    float feed_forward_times = 1.0f;  // the weights before the feed-forward activation, made this much larger
    int activation = -1;              // the plan's activation the blocks must have (a TextPlanActivation); -1: not looked at
};

// `longest`: the positions its position table reaches, when it has one
inline void Build(cyxwiz::SequentialModel& model, const Variant& variant, size_t longest = kLongest) {
    model.Add<cyxwiz::EmbeddingModule>(kVocab, kWidth, variant.padding);
    if (variant.positions == 1) model.Add<cyxwiz::PositionalEncodingModule>(kWidth, longest);
    if (variant.positions == 2) model.Add<cyxwiz::LearnedPositionalEmbeddingModule>(kWidth, longest);
    for (int block = 0; block < 2; ++block) {
        // Dropout of both kinds is set: it must do nothing when text is written
        model.Add<cyxwiz::TransformerDecoderModule>(kWidth, kHeads, kFeedForward, 0.1f, variant.pre_norm, 0.1f, variant.options);
        if (variant.feed_forward_times != 1.0f)
            Widen(*model.GetModule(model.Size() - 1), {"linear1.weights", "ffn_gate.weights"}, variant.feed_forward_times);
    }
    model.Add<cyxwiz::LayerNormModule>(std::vector<int>{static_cast<int>(kWidth)});
    if (variant.tied) model.Add<cyxwiz::TiedOutputProjectionModule>(*dynamic_cast<cyxwiz::EmbeddingModule*>(model.GetModule(0)), false);
    else model.Add<cyxwiz::TimeDistributedDenseModule>(kWidth, kVocab);
}

inline std::vector<Variant> BlockVariants() {
    using cyxwiz::ActivationType;
    using cyxwiz::TransformerBlockOptions;
    std::vector<Variant> variants;
    variants.push_back({"classic block, sine positions", {}, false, 1});
    TransformerBlockOptions rms_gated_rotary;
    rms_gated_rotary.norm_type = cyxwiz::TransformerNormType::RMSNorm;
    rms_gated_rotary.ffn_type = cyxwiz::TransformerFeedForwardType::Gated;
    rms_gated_rotary.ffn_activation = ActivationType::SiLU;
    rms_gated_rotary.ffn_bias = false;
    rms_gated_rotary.attention_bias = false;
    rms_gated_rotary.position_encoding = cyxwiz::TransformerPositionEncoding::Rope;
    variants.push_back({"RMS norm, gated SiLU, no bias, rotary positions", rms_gated_rotary});
    TransformerBlockOptions sandwich = rms_gated_rotary;
    sandwich.position_encoding = cyxwiz::TransformerPositionEncoding::Alibi;
    sandwich.sandwich_norm = true;
    sandwich.qk_norm = true;
    sandwich.num_kv_heads = 2;
    sandwich.sliding_window = 4;
    sandwich.attn_logit_softcap = 3.0f;
    variants.push_back({"distance slopes, key head groups, window, soft cap, sandwich norms, query and key gains", sandwich});
    TransformerBlockOptions parallel = rms_gated_rotary;
    parallel.block_layout = cyxwiz::TransformerBlockLayout::Parallel;
    parallel.num_kv_heads = 1;
    parallel.rope_fraction = 0.5f;
    variants.push_back({"parallel block, one key head, rotary on half a head, learned positions, tied output", parallel, true, 2, true});
    TransformerBlockOptions looped = rms_gated_rotary;
    looped.qk_norm = true;
    looped.repeat = 3;
    looped.step_signal = cyxwiz::TransformerStepSignal::StepEmbedding;
    variants.push_back({"looped 3 times with a step table", looped});
    TransformerBlockOptions injected;
    injected.repeat = 3;  // at 2 passes, the block's input and the pass before are the same thing
    injected.step_signal = cyxwiz::TransformerStepSignal::InputInjection;
    variants.push_back({"looped 3 times with the input added again, sine positions", injected, false, 1});
    TransformerBlockOptions plain_loop;
    plain_loop.repeat = 2;
    variants.push_back({"looped twice, nothing added", plain_loop});
    TransformerBlockOptions biased = rms_gated_rotary;
    biased.ffn_bias = true;
    biased.attention_bias = true;
    biased.norm_type = cyxwiz::TransformerNormType::LayerNorm;
    biased.norm_eps = 1e-3f;
    biased.rope_base = 500.0f;
    variants.push_back({"layer norm with another eps, every bias, gated, another rotary base", biased});
    // The token a table gives zeros for is in the text twice, and its row is not zeros
    variants.push_back({"a token that gives zeros, tied output", rms_gated_rotary, true, 0, true, 3});
    variants.push_back({"a token that gives zeros, classic block", {}, false, 2, false, 3});
    // Every activation a block's feed-forward part can have, plain and gated
    using Planned = cyxwiz::TextPlanActivation;
    struct BlockActivation {
        ActivationType type;
        const char* name;
        Planned planned;
    };
    const std::vector<BlockActivation> activations = {
        {ActivationType::ReLU, "ReLU", Planned::Relu}, {ActivationType::Sigmoid, "Sigmoid", Planned::Sigmoid},
        {ActivationType::Tanh, "Tanh", Planned::Tanh}, {ActivationType::LeakyReLU, "LeakyReLU", Planned::LeakyRelu},
        {ActivationType::ELU, "ELU", Planned::Elu}, {ActivationType::GELU, "GELU", Planned::GeluTanh},
        {ActivationType::Swish, "Swish", Planned::Silu}, {ActivationType::SiLU, "SiLU", Planned::Silu},
        {ActivationType::Mish, "Mish", Planned::Mish}, {ActivationType::Hardswish, "Hardswish", Planned::HardSwish},
        {ActivationType::SELU, "SELU", Planned::Selu}, {ActivationType::SquaredReLU, "SquaredReLU", Planned::SquaredRelu},
        {ActivationType::GELUExact, "GELUExact", Planned::Gelu}};
    for (const BlockActivation& activation : activations)
        for (const bool gated : {false, true}) {
            TransformerBlockOptions options;
            options.ffn_activation = activation.type;
            options.ffn_type = gated ? cyxwiz::TransformerFeedForwardType::Gated : cyxwiz::TransformerFeedForwardType::Mlp;
            variants.push_back({std::string(activation.name) + (gated ? " in a gated block" : " in a block"), options, !gated, 0, false, -1, 8.0f,
                                static_cast<int>(activation.planned)});
        }
    return variants;
}

// A token table, layers that are not in a block, and a linear map to the scores
struct Stack {
    std::string label;
    std::function<void(cyxwiz::SequentialModel&, size_t longest)> middle;
    bool tied_with_bias = false;  // the scores are made by the token table, with a bias of their own
    // An activation layer after a linear one: the activation the plan must have, and its number
    int activation = -1;
    float alpha = 0.0f;
    size_t attentions = 0;
};

inline void Build(cyxwiz::SequentialModel& model, const Stack& stack, size_t longest = kLongest) {
    model.Add<cyxwiz::EmbeddingModule>(kVocab, kWidth);
    stack.middle(model, longest);
    if (stack.tied_with_bias) model.Add<cyxwiz::TiedOutputProjectionModule>(*dynamic_cast<cyxwiz::EmbeddingModule*>(model.GetModule(0)), true);
    else model.Add<cyxwiz::TimeDistributedDenseModule>(kWidth, kVocab, false);
}

inline std::vector<Stack> LayerStacks() {
    using cyxwiz::SequentialModel;
    using Planned = cyxwiz::TextPlanActivation;
    std::vector<Stack> stacks;
    struct ActivationLayer {
        std::string name;
        std::function<void(SequentialModel&)> add;
        Planned planned;
        float alpha;
    };
    const std::vector<ActivationLayer> activations = {
        {"ReLU", [](auto& model) { model.template Add<cyxwiz::ReLUModule>(); }, Planned::Relu, 0.0f},
        {"Sigmoid", [](auto& model) { model.template Add<cyxwiz::SigmoidModule>(); }, Planned::Sigmoid, 0.0f},
        {"Tanh", [](auto& model) { model.template Add<cyxwiz::TanhModule>(); }, Planned::Tanh, 0.0f},
        {"LeakyReLU", [](auto& model) { model.template Add<cyxwiz::LeakyReLUModule>(0.2f); }, Planned::LeakyRelu, 0.2f},
        {"ELU", [](auto& model) { model.template Add<cyxwiz::ELUModule>(0.7f); }, Planned::Elu, 0.7f},
        {"SELU", [](auto& model) { model.template Add<cyxwiz::SELUModule>(); }, Planned::Selu, 0.0f},
        {"GELU", [](auto& model) { model.template Add<cyxwiz::GELUModule>(); }, Planned::GeluTanh, 0.0f},
        {"Swish", [](auto& model) { model.template Add<cyxwiz::SwishModule>(); }, Planned::Silu, 0.0f},
        {"Mish", [](auto& model) { model.template Add<cyxwiz::MishModule>(); }, Planned::Mish, 0.0f},
        {"Hardswish", [](auto& model) { model.template Add<cyxwiz::HardswishModule>(); }, Planned::HardSwish, 0.0f},
        {"Hardsigmoid", [](auto& model) { model.template Add<cyxwiz::HardsigmoidModule>(); }, Planned::HardSigmoid, 0.0f},
        {"ReLU6", [](auto& model) { model.template Add<cyxwiz::ReLU6Module>(); }, Planned::Relu6, 0.0f}};
    for (const ActivationLayer& activation : activations)
        stacks.push_back({activation.name + " layer after a linear layer",
                          [add = activation.add](SequentialModel& model, size_t) {
                              model.Add<cyxwiz::TimeDistributedDenseModule>(kWidth, kWidth);
                              Widen(*model.GetModule(model.Size() - 1), {"weight"}, 12.0f);
                              add(model);
                              model.Add<cyxwiz::DropoutModule>(0.3f);
                          },
                          false, static_cast<int>(activation.planned), activation.alpha});
    const std::vector<int> width = {static_cast<int>(kWidth)};
    stacks.push_back({"layer norm without gain, RMS norm with one, tied output with a bias",
                      [width](SequentialModel& model, size_t longest) {
                          model.Add<cyxwiz::LearnedPositionalEmbeddingModule>(kWidth, longest);
                          model.Add<cyxwiz::LayerNormModule>(width, 1e-4f, false);
                          model.Add<cyxwiz::TimeDistributedDenseModule>(kWidth, kWidth);
                          model.Add<cyxwiz::RMSNormModule>(width, 1e-3f, true);
                      },
                      true});
    stacks.push_back({"RMS norm without gain, layer norm with one", [width](SequentialModel& model, size_t) {
                          model.Add<cyxwiz::TimeDistributedDenseModule>(kWidth, kWidth);
                          model.Add<cyxwiz::RMSNormModule>(width, 1e-5f, false);
                          model.Add<cyxwiz::TimeDistributedDenseModule>(kWidth, kWidth);
                          model.Add<cyxwiz::LayerNormModule>(width);
                      }});
    for (const bool rotary : {true, false}) {
        cyxwiz::MultiHeadAttentionOptions options;
        options.causal = true;
        options.num_kv_heads = 2;
        options.qk_norm = true;
        options.rope = rotary;
        options.rope_fraction = 0.5f;
        options.alibi = !rotary;
        options.sliding_window = rotary ? 0 : 5;
        options.logit_softcap = rotary ? 0.0f : 2.0f;
        Stack stack;
        stack.label = std::string("an attention layer of its own, ") + (rotary ? "rotary" : "distance slopes, window, soft cap");
        stack.attentions = 1;
        stack.middle = [options, rotary](SequentialModel& model, size_t longest) {
            model.Add<cyxwiz::PositionalEncodingModule>(kWidth, longest);
            const bool with_bias = rotary;  // one of the two has a bias on its four maps
            model.Add<cyxwiz::MultiHeadAttentionModule>(kWidth, kHeads, 0.1f, with_bias, options);
        };
        stacks.push_back(stack);
    }
    return stacks;
}

}  // namespace text_plan_cases
