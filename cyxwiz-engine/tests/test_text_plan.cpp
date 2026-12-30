// A model's text plan says what the model computes: a plain reference that
// runs the plan gives the model's scores, for every block setting, every
// activation and every layer a text model is built from. A model the plan
// cannot say gets no plan, with the layer's name; a damaged plan is refused.

#include "core/text_runtime/text_plan.h"
#include "text_plan_reference.h"

#include <cyxwiz/layers/transformer.h>
#include <cyxwiz/sequential.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using cyxwiz::ActivationType;
using cyxwiz::TextPlan;
using cyxwiz::TextPlanOp;
using cyxwiz::TransformerBlockOptions;

constexpr size_t kVocab = 11, kWidth = 16, kHeads = 4, kFeedForward = 24, kLongest = 64;

void Check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: text plan: " << message << "\n";
        std::exit(1);
    }
}

// What is being checked, for the message when a layer or the reference throws
std::string g_checking;

bool IsGradient(const std::string& name) { return name.find("grad") != std::string::npos; }

// Every weight gets values of its own, so a bias, a gain or a table left out of a plan changes the scores
void GiveEveryWeightValues(cyxwiz::SequentialModel& model) {
    for (size_t m = 0; m < model.Size(); ++m) {
        auto weights = model.GetModule(m)->GetParameters();
        size_t number = 0;
        for (auto& [name, tensor] : weights) {
            ++number;
            if (IsGradient(name) || tensor.GetDataType() != cyxwiz::DataType::Float32 || tensor.NumElements() == 0) continue;
            float* values = tensor.MutableData<float>();
            for (size_t i = 0; i < tensor.NumElements(); ++i)
                values[i] += 0.08f * std::sin(0.37f * static_cast<float>(i) + static_cast<float>(3 * m + number));
        }
        if (!weights.empty()) model.GetModule(m)->SetParameters(weights);
    }
    model.SetTraining(false);
}

// Makes a layer's weights whose name ends with one of `keys` larger, so that what they feed (an activation) is
// tried far from 0 too: activations that agree near 0 differ there
void Widen(cyxwiz::Module& module, const std::vector<std::string>& keys, float times) {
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

text_plan_reference::Weights WeightsOf(cyxwiz::SequentialModel& model) {
    text_plan_reference::Weights weights;
    for (const auto& [name, tensor] : model.GetParameters()) {
        if (IsGradient(name) || tensor.GetDataType() != cyxwiz::DataType::Float32) continue;
        const float* values = tensor.ReadData<float>();
        weights[name].assign(values, values + tensor.NumElements());
    }
    return weights;
}

const std::vector<int64_t> kTokens = {1, 4, 7, 2, 9, 3, 3, 5, 10, 0, 6, 8};

// The plan of `model`, checked against the model: its weights are the model's, and a plain run of it gives the model's scores
TextPlan PlanGivesTheModelsScores(cyxwiz::SequentialModel& model, const std::string& label) {
    g_checking = label;
    GiveEveryWeightValues(model);
    const cyxwiz::TextPlanMade made = cyxwiz::MakeTextPlan(model);
    Check(made.made, label + ": no plan: " + made.reason);
    const TextPlan& plan = made.plan;
    Check(cyxwiz::CheckTextPlan(plan).empty(), label + ": the plan passes its own check: " + cyxwiz::CheckTextPlan(plan));

    // The plan names every weight of the model once, in the model's shape, and nothing else
    std::map<std::string, std::vector<size_t>> of_model;
    for (const auto& [name, tensor] : model.GetParameters())
        if (!IsGradient(name)) of_model[name] = tensor.Shape();
    std::map<std::string, std::vector<size_t>> of_plan;
    for (const auto& weight : plan.weights) of_plan[weight.name] = weight.shape;
    for (const auto& [name, shape] : of_model)
        Check(of_plan.count(name) == 1 && of_plan[name] == shape, label + ": the plan names the model's weight " + name + " in its shape");
    Check(of_plan.size() == of_model.size(), label + ": the plan names no weight the model does not have");

    // A short text, one token alone, and the longest text the plan's tables reach (40 tokens without a table)
    std::vector<int64_t> longest(plan.longest_text ? plan.longest_text : 40);
    for (size_t i = 0; i < longest.size(); ++i) longest[i] = static_cast<int64_t>((7 * i + 3) % kVocab);
    const text_plan_reference::Weights weights = WeightsOf(model);
    for (const std::vector<int64_t>& tokens : {kTokens, std::vector<int64_t>{5}, longest}) {
        const std::string text = label + ", " + std::to_string(tokens.size()) + " tokens";
        const cyxwiz::Tensor scores = model.Forward(cyxwiz::Tensor({1, tokens.size()}, tokens.data(), cyxwiz::DataType::Int64));
        Check(scores.Shape() == std::vector<size_t>({1, tokens.size(), plan.score_width}) && plan.vocabulary == kVocab,
              text + ": the plan's score width and vocabulary are the model's");
        const std::vector<double> reference = text_plan_reference::Run(plan, weights, tokens);
        const float* model_scores = scores.ReadData<float>();
        double worst = 0.0;
        for (size_t i = 0; i < reference.size(); ++i) worst = (std::max)(worst, std::fabs(reference[i] - static_cast<double>(model_scores[i])));
        Check(worst <= 1e-4, text + ": a plain run of the plan gives the model's scores; the largest difference is " + std::to_string(worst) +
                                 "\n" + plan.Text());
        for (size_t position = 0; position < tokens.size(); ++position) {
            const auto best = [&](const auto& at) {
                size_t best_token = 0;
                for (size_t token = 1; token < plan.score_width; ++token)
                    if (at(token) > at(best_token)) best_token = token;
                return best_token;
            };
            const size_t of_reference = best([&](size_t token) { return reference[position * plan.score_width + token]; });
            const size_t of_the_model = best([&](size_t token) { return static_cast<double>(model_scores[position * plan.score_width + token]); });
            Check(of_reference == of_the_model ||
                      std::fabs(reference[position * plan.score_width + of_reference] - reference[position * plan.score_width + of_the_model]) < 1e-4,
                  text + ": the same best token at position " + std::to_string(position));
        }
    }
    return plan;
}

struct Variant {
    std::string label;
    TransformerBlockOptions options;
    bool pre_norm = true;
    int positions = 0;  // 0 none, 1 sine, 2 learned
    bool tied = false;
    int padding = -1;  // the token the table gives zeros for
    float feed_forward_times = 1.0f;  // the weights before the feed-forward activation, made this much larger
    int activation = -1;              // the plan's activation the blocks must have (a TextPlanActivation); -1: not looked at
};

void Build(cyxwiz::SequentialModel& model, const Variant& variant) {
    model.Add<cyxwiz::EmbeddingModule>(kVocab, kWidth, variant.padding);
    if (variant.positions == 1) model.Add<cyxwiz::PositionalEncodingModule>(kWidth, kLongest);
    if (variant.positions == 2) model.Add<cyxwiz::LearnedPositionalEmbeddingModule>(kWidth, kLongest);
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

size_t Count(const TextPlan& plan, TextPlanOp::Kind kind) {
    return static_cast<size_t>(std::count_if(plan.ops.begin(), plan.ops.end(), [&](const TextPlanOp& op) { return op.kind == kind; }));
}

void TestBlocks() {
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

    for (const Variant& variant : variants) {
        g_checking = variant.label;
        cyxwiz::SequentialModel model;
        Build(model, variant);
        const TextPlan plan = PlanGivesTheModelsScores(model, variant.label);
        const size_t repeat = static_cast<size_t>(variant.options.repeat);
        Check(plan.caches == 2 * repeat && Count(plan, TextPlanOp::Kind::Attention) == 2 * repeat,
              variant.label + ": an attention and a cache for each pass of each block");
        Check(plan.longest_text == (variant.positions ? kLongest : 0), variant.label + ": the longest text is the position table's");
        // Numbers the scores hardly show: the eps of each block norm (every norm but the last, which is the stack's
        // own) and which activation it is
        size_t last_norm = 0;
        for (const TextPlanOp& op : plan.ops)
            if (op.kind == TextPlanOp::Kind::Norm) last_norm = static_cast<size_t>(op.out);
        for (const TextPlanOp& op : plan.ops) {
            if (op.kind == TextPlanOp::Kind::Norm && static_cast<size_t>(op.out) != last_norm)
                Check(op.eps == variant.options.norm_eps && op.centered == (variant.options.norm_type == cyxwiz::TransformerNormType::LayerNorm),
                      variant.label + ": a block norm has the block's eps and kind");
            if (op.kind == TextPlanOp::Kind::Activation && variant.activation >= 0)
                Check(static_cast<int>(op.activation) == variant.activation, variant.label + ": the plan has the block's activation");
        }
        // The plan says which token the table gives zeros for, and that token's row is then never read: the model
        // keeps the row at zeros, so only a row that is not zeros shows that the plan says it
        Check(plan.ops.front().zero_row == variant.padding, variant.label + ": the plan says the token its table gives zeros for");
        if (variant.padding >= 0 && !variant.tied) {
            text_plan_reference::Weights weights = WeightsOf(model);
            const std::vector<double> before = text_plan_reference::Run(plan, weights, kTokens);
            std::vector<float>& table = weights.at(plan.ops.front().weight);
            for (size_t i = 0; i < kWidth; ++i) table[static_cast<size_t>(variant.padding) * kWidth + i] = 5.0f;
            Check(text_plan_reference::Run(plan, weights, kTokens) == before, variant.label + ": the row of the token that gives zeros is never read");
        }
        // The plan is the same each time it is made, and its text says every operation and weight
        cyxwiz::SequentialModel again;
        Build(again, variant);
        const std::string text = plan.Text();
        Check(cyxwiz::MakeTextPlan(again).plan.Text() == text, variant.label + ": the same model gives the same plan");
        Check(static_cast<size_t>(std::count(text.begin(), text.end(), '\n')) == 1 + plan.ops.size() + plan.weights.size(),
              variant.label + ": the plan's text has a line for each operation and weight");
    }
}

// The layers a text model is stacked from, outside a block
void TestLayers() {
    const auto stack = [](const std::string& label, const std::function<void(cyxwiz::SequentialModel&)>& middle, bool tied_with_bias = false) {
        g_checking = label;
        cyxwiz::SequentialModel model;
        model.Add<cyxwiz::EmbeddingModule>(kVocab, kWidth);
        middle(model);
        if (tied_with_bias) model.Add<cyxwiz::TiedOutputProjectionModule>(*dynamic_cast<cyxwiz::EmbeddingModule*>(model.GetModule(0)), true);
        else model.Add<cyxwiz::TimeDistributedDenseModule>(kWidth, kVocab, false);
        return PlanGivesTheModelsScores(model, label);
    };
    const std::vector<int> width = {static_cast<int>(kWidth)};
    using Planned = cyxwiz::TextPlanActivation;
    struct ActivationLayer {
        std::string name;
        std::function<void(cyxwiz::SequentialModel&)> add;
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
    for (const ActivationLayer& activation : activations) {
        const TextPlan plan = stack(activation.name + " layer after a linear layer", [&](cyxwiz::SequentialModel& model) {
            model.Add<cyxwiz::TimeDistributedDenseModule>(kWidth, kWidth);
            Widen(*model.GetModule(model.Size() - 1), {"weight"}, 12.0f);
            activation.add(model);
            model.Add<cyxwiz::DropoutModule>(0.3f);
        });
        Check(plan.ops.size() == 4, activation.name + ": the table, a linear map, the activation and the scores; dropout adds nothing");
        Check(plan.ops[2].activation == activation.planned && plan.ops[2].alpha == activation.alpha,
              activation.name + ": the plan has the layer's activation and its number");
    }
    stack("layer norm without gain, RMS norm with one, tied output with a bias", [&](cyxwiz::SequentialModel& model) {
        model.Add<cyxwiz::LearnedPositionalEmbeddingModule>(kWidth, kLongest);
        model.Add<cyxwiz::LayerNormModule>(width, 1e-4f, false);
        model.Add<cyxwiz::TimeDistributedDenseModule>(kWidth, kWidth);
        model.Add<cyxwiz::RMSNormModule>(width, 1e-3f, true);
    }, true);
    stack("RMS norm without gain, layer norm with one", [&](cyxwiz::SequentialModel& model) {
        model.Add<cyxwiz::TimeDistributedDenseModule>(kWidth, kWidth);
        model.Add<cyxwiz::RMSNormModule>(width, 1e-5f, false);
        model.Add<cyxwiz::TimeDistributedDenseModule>(kWidth, kWidth);
        model.Add<cyxwiz::LayerNormModule>(width);
    });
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
        const TextPlan plan = stack(std::string("an attention layer of its own, ") + (rotary ? "rotary" : "distance slopes, window, soft cap"),
                                    [&](cyxwiz::SequentialModel& model) {
                                        model.Add<cyxwiz::PositionalEncodingModule>(kWidth, kLongest);
                                        const bool with_bias = rotary;  // one of the two has a bias on its four maps
                                        model.Add<cyxwiz::MultiHeadAttentionModule>(kWidth, kHeads, 0.1f, with_bias, options);
                                    });
        Check(plan.caches == 1, "an attention layer of its own has a cache");
    }
}

// Classes made from layers a plan knows. Such a class can compute something else in a Forward of its own, so a plan
// does not take it for the layer it is made from
class OtherTable : public cyxwiz::EmbeddingModule {
public:
    using cyxwiz::EmbeddingModule::EmbeddingModule;
    std::string GetName() const override { return "A table of another kind"; }
};

class OtherRelu : public cyxwiz::ReLUModule {
public:
    std::string GetName() const override { return "A ReLU of another kind"; }
};

class Unknown : public cyxwiz::Module {
public:
    cyxwiz::Tensor Forward(const cyxwiz::Tensor& input) override { return input; }
    cyxwiz::Tensor Backward(const cyxwiz::Tensor& gradient) override { return gradient; }
    std::string GetName() const override { return "A layer of another kind"; }
};

// No plan, with the layer and the reason, for what a plan cannot say
void TestNoPlan() {
    const auto refused = [](const std::string& word, const std::function<void(cyxwiz::SequentialModel&)>& build) {
        g_checking = "no plan for: " + word;
        cyxwiz::SequentialModel model;
        build(model);
        const cyxwiz::TextPlanMade made = cyxwiz::MakeTextPlan(model);
        Check(!made.made && made.reason.find(word) != std::string::npos, "no plan, and the reason has \"" + word + "\": " + made.reason);
    };
    const std::vector<int> width = {static_cast<int>(kWidth)};
    refused("has no layer", [](auto&) {});
    refused("does not start with a token table", [](auto& model) { model.template Add<cyxwiz::TimeDistributedDenseModule>(kWidth, kVocab); });
    refused("A layer of another kind (layer 1)", [](auto& model) {
        model.template Add<cyxwiz::EmbeddingModule>(kVocab, kWidth);
        model.template Add<Unknown>();
        model.template Add<cyxwiz::TimeDistributedDenseModule>(kWidth, kVocab);
    });
    refused("(layer 2): a second token table", [](auto& model) {
        model.template Add<cyxwiz::EmbeddingModule>(kVocab, kWidth);
        model.template Add<cyxwiz::TimeDistributedDenseModule>(kWidth, kVocab);
        model.template Add<cyxwiz::EmbeddingModule>(kVocab, kWidth);
    });
    refused("max norm", [](auto& model) { model.template Add<cyxwiz::EmbeddingModule>(kVocab, kWidth, -1, 1.0f); });
    refused("(layer 1): it takes 8 numbers for a position and is given 16", [](auto& model) {
        model.template Add<cyxwiz::EmbeddingModule>(kVocab, kWidth);
        model.template Add<cyxwiz::TimeDistributedDenseModule>(8, kVocab);
    });
    refused("more than a position's numbers", [](auto& model) {
        model.template Add<cyxwiz::EmbeddingModule>(kVocab, kWidth);
        model.template Add<cyxwiz::LayerNormModule>(std::vector<int>{4, 4});
    });
    refused("see the ones after it", [](auto& model) {
        model.template Add<cyxwiz::EmbeddingModule>(kVocab, kWidth);
        model.template Add<cyxwiz::MultiHeadAttentionModule>(kWidth, kHeads);
    });
    refused("no operation for this layer", [](auto& model) {
        model.template Add<cyxwiz::EmbeddingModule>(kVocab, kWidth);
        model.template Add<cyxwiz::SoftmaxModule>();
    });
    refused("(layer 1): it takes 32 numbers", [&](auto& model) {
        model.template Add<cyxwiz::EmbeddingModule>(kVocab, kWidth);
        model.template Add<cyxwiz::TransformerDecoderModule>(32, kHeads, kFeedForward);
    });
    refused("A table of another kind (layer 0): a model that does not start with a token table", [](auto& model) {
        model.template Add<OtherTable>(kVocab, kWidth);
        model.template Add<cyxwiz::TimeDistributedDenseModule>(kWidth, kVocab);
    });
    refused("A ReLU of another kind (layer 1): a text plan has no operation for this layer", [](auto& model) {
        model.template Add<cyxwiz::EmbeddingModule>(kVocab, kWidth);
        model.template Add<OtherRelu>();
    });
    refused("layer 1 is missing", [](auto& model) {
        model.template Add<cyxwiz::EmbeddingModule>(kVocab, kWidth);
        model.AddModule(nullptr);
    });
    refused("(layer 1): it has more positions than a size can count", [](auto& model) {
        model.template Add<cyxwiz::EmbeddingModule>(kVocab, kWidth);
        model.template Add<cyxwiz::PositionalEncodingModule>(kWidth, static_cast<size_t>(-1));
    });
    // A tied output must be tied to this model's own table
    cyxwiz::EmbeddingModule elsewhere(kVocab, kWidth);
    refused("not the one this model starts with", [&](auto& model) {
        model.template Add<cyxwiz::EmbeddingModule>(kVocab, kWidth);
        model.template Add<cyxwiz::TiedOutputProjectionModule>(elsewhere, false);
    });
}

// A plan that is wrong is refused for what is wrong with it, and the reference does not run it.
// `word`: what the reason must say, so that a damage cannot pass because of another check.
void Damage(const TextPlan& good, const text_plan_reference::Weights& weights, const std::string& what, const std::string& word,
            const std::function<void(TextPlan&)>& damage) {
    g_checking = "a plan with " + what;
    TextPlan plan = good;
    damage(plan);
    const std::string wrong = cyxwiz::CheckTextPlan(plan);
    Check(wrong.find(word) != std::string::npos, "a plan with " + what + " is refused, and the reason has \"" + word + "\": " + wrong);
    bool ran = true;
    try {
        (void)text_plan_reference::Run(plan, weights, kTokens);
    } catch (const std::invalid_argument&) {
        ran = false;
    }
    Check(!ran, "a plan with " + what + " is not run");
}

// The place of the `skip`-th operation of a kind
size_t Find(const TextPlan& plan, TextPlanOp::Kind kind, size_t skip = 0) {
    for (size_t i = 0; i < plan.ops.size(); ++i)
        if (plan.ops[i].kind == kind && skip-- == 0) return i;
    Check(false, "the plan to damage has the kind of operation that is damaged");
    return 0;
}

void TestDamagedPlans() {
    using Kind = TextPlanOp::Kind;
    const float not_a_number = std::nanf("");
    const size_t most = static_cast<size_t>(-1);
    {
        // Learned positions, rotary, gains, two key heads, every bias
        cyxwiz::SequentialModel model;
        TransformerBlockOptions options;
        options.position_encoding = cyxwiz::TransformerPositionEncoding::Rope;
        options.qk_norm = true;
        options.num_kv_heads = 2;
        const Variant variant{"the plan to damage", options, true, 2, false};
        Build(model, variant);
        const TextPlan good = PlanGivesTheModelsScores(model, variant.label);
        const text_plan_reference::Weights weights = WeightsOf(model);
        const size_t attention = Find(good, Kind::Attention), other_attention = Find(good, Kind::Attention, 1);
        const size_t norm = Find(good, Kind::Norm), linear = Find(good, Kind::Linear), add = Find(good, Kind::Add);
        const size_t later_add = Find(good, Kind::Add, 1), activation = Find(good, Kind::Activation), rows = Find(good, Kind::AddPositionRows);
        Check(activation < later_add && good.ops[activation].width != good.ops[later_add].width, "the plan to damage has an earlier value of another width");
        const auto refused = [&](const std::string& what, const std::string& word, const std::function<void(TextPlan&)>& damage) {
            Damage(good, weights, what, word, damage);
        };
        const auto of = [&](TextPlan& plan) -> cyxwiz::TextPlanAttention& { return plan.ops[attention].attention; };

        refused("another version", "it is version 2", [](TextPlan& plan) { plan.version = 2; });
        refused("no operation", "it has no operation", [](TextPlan& plan) { plan.ops.clear(); });
        refused("no vocabulary", "its vocabulary is empty", [](TextPlan& plan) { plan.vocabulary = 0; });
        refused("another vocabulary than its table", "rows for a vocabulary of", [](TextPlan& plan) { ++plan.vocabulary; });
        refused("a value number out of place", "makes value 0", [&](TextPlan& plan) { plan.ops[norm].out = 0; });
        refused("an operation that reads itself", "reads value " + std::to_string(norm), [&](TextPlan& plan) { plan.ops[norm].a = static_cast<int>(norm); });
        refused("an operation that reads a later value", "reads a second value", [&](TextPlan& plan) { plan.ops[add].b = static_cast<int>(add) + 1; });
        refused("an operation that reads no value", "reads value -1", [&](TextPlan& plan) { plan.ops[linear].a = -1; });
        refused("a second value where one is read", "reads a second value 0", [&](TextPlan& plan) { plan.ops[norm].b = 0; });
        refused("a token table that reads a value", "reads a value", [](TextPlan& plan) { plan.ops[0].a = 0; });
        refused("a value without width", "without width", [&](TextPlan& plan) { plan.ops[norm].width = 0; });
        refused("a norm that changes the width", "numbers from", [&](TextPlan& plan) { ++plan.ops[norm].width; });
        refused("a norm without eps", "normalises with eps", [&](TextPlan& plan) { plan.ops[norm].eps = 0.0f; });
        refused("a norm with an eps below 0", "normalises with eps", [&](TextPlan& plan) { plan.ops[norm].eps = -1e-5f; });
        refused("a norm whose eps is not a number", "normalises with eps", [&](TextPlan& plan) { plan.ops[norm].eps = not_a_number; });
        refused("a second token table", "is a second token table", [&](TextPlan& plan) { plan.ops[norm].kind = Kind::Tokens; });
        refused("no token table at its start", "does not start with the token table", [](TextPlan& plan) { plan.ops[0].kind = Kind::Norm; });
        refused("an unknown kind of operation", "of a kind this program does not know", [&](TextPlan& plan) {
            plan.ops[norm].kind = static_cast<Kind>(99);
            plan.ops[norm].weight.clear();
            plan.ops[norm].bias.clear();
        });
        refused("an unknown activation", "an activation this program does not know",
                [&](TextPlan& plan) { plan.ops[activation].activation = static_cast<cyxwiz::TextPlanActivation>(99); });
        refused("an activation number that is not a number", "an activation number", [&](TextPlan& plan) { plan.ops[activation].alpha = not_a_number; });
        refused("a weight that is not listed", "is not among the plan's weights", [&](TextPlan& plan) { plan.ops[linear].weight = "no such weight"; });
        refused("a linear map without a weight", "the weight has no name", [&](TextPlan& plan) { plan.ops[linear].weight.clear(); });
        refused("a weight of another shape", "and must be", [](TextPlan& plan) { ++plan.weights.front().shape.back(); });
        refused("a weight with an empty shape", "has the shape []", [](TextPlan& plan) { plan.weights.front().shape.clear(); });
        refused("a weight with a zero in its shape", "has the shape [0", [](TextPlan& plan) { plan.weights.front().shape.front() = 0; });
        refused("a weight with three sizes", "has the shape [2, 2, 2]", [](TextPlan& plan) { plan.weights.front().shape = {2, 2, 2}; });
        refused("a weight whose count of numbers overflows", "has the shape", [&](TextPlan& plan) { plan.weights.front().shape = {most / 2 + 1, 4}; });
        refused("a weight without a name", "a weight has no name", [](TextPlan& plan) { plan.weights.front().name.clear(); });
        refused("a weight listed twice", "out of order or listed twice", [](TextPlan& plan) { plan.weights.push_back(plan.weights.back()); });
        refused("weights out of order", "out of order or listed twice", [](TextPlan& plan) { std::swap(plan.weights[0], plan.weights[1]); });
        refused("a weight no operation uses", "a weight no operation uses", [](TextPlan& plan) { plan.weights.push_back({"zz unused", {1}}); });
        refused("a weight named by an operation that reads none", "names a weight it does not use",
                [&](TextPlan& plan) { plan.ops[add].weight = plan.ops[linear].weight; });
        refused("a bias named by an operation that reads none", "names a weight it does not use",
                [&](TextPlan& plan) { plan.ops[activation].bias = plan.ops[linear].weight; });
        refused("zeros for a token outside the vocabulary", "gives zeros for token", [](TextPlan& plan) { plan.ops[0].zero_row = static_cast<int>(kVocab); });
        refused("zeros for a token below -1", "gives zeros for token -2", [](TextPlan& plan) { plan.ops[0].zero_row = -2; });
        refused("zeros for a token on another operation", "gives zeros for token 0", [&](TextPlan& plan) { plan.ops[norm].zero_row = 0; });
        refused("a position table shorter than it says", "the position table", [&](TextPlan& plan) { ++plan.ops[rows].rows; });
        refused("a longest text that is not its table's", "its longest text is 0", [](TextPlan& plan) { plan.longest_text = 0; });
        refused("values of two widths added", "joins values of two widths", [&](TextPlan& plan) { plan.ops[later_add].b = static_cast<int>(activation); });
        refused("an attention without heads", "do not fit a width", [&](TextPlan& plan) { of(plan).heads = 0; });
        refused("heads that do not fill the width", "do not fit a width", [&](TextPlan& plan) { of(plan).head_width = 3; });
        refused("key heads that do not divide the heads", "do not fit a width", [&](TextPlan& plan) { of(plan).kv_heads = 3; });
        refused("heads whose count overflows", "do not fit a width", [&](TextPlan& plan) {
            of(plan).heads = most / 2 + 1;
            of(plan).head_width = 2;
        });
        refused("a cache that is not there", "which is not there", [&](TextPlan& plan) { of(plan).cache = plan.caches; });
        refused("a cache used by two attentions", "is another attention's",
                [&](TextPlan& plan) { plan.ops[other_attention].attention.cache = of(plan).cache; });
        refused("two attentions that share the only cache", "is another attention's", [&](TextPlan& plan) {
            plan.ops[other_attention].attention.cache = of(plan).cache = 0;
            plan.caches = 1;
        });
        refused("a cache no attention uses", "a cache no attention uses", [](TextPlan& plan) { ++plan.caches; });
        refused("more caches than operations", "caches for", [&](TextPlan& plan) { plan.caches = most; });
        refused("a rotary width that is odd", "turns 3 numbers", [&](TextPlan& plan) { of(plan).rotary_width = 3; });
        refused("a rotary width above the head's", "turns 6 numbers", [&](TextPlan& plan) { of(plan).rotary_width = 6; });
        refused("a rotary base of 1", "the rotary base", [&](TextPlan& plan) { of(plan).rotary_base = 1.0f; });
        refused("a rotary base that is not a number", "the rotary base", [&](TextPlan& plan) { of(plan).rotary_base = not_a_number; });
        refused("a scale of 0", "has the scale", [&](TextPlan& plan) { of(plan).scale = 0.0f; });
        refused("a scale that is not a number", "has the scale", [&](TextPlan& plan) { of(plan).scale = not_a_number; });
        refused("a soft cap below 0", "the soft cap", [&](TextPlan& plan) { of(plan).soft_cap = -1.0f; });
        refused("a soft cap that is not a number", "the soft cap", [&](TextPlan& plan) { of(plan).soft_cap = not_a_number; });
        refused("distance slopes for another number of heads", "distance slopes for", [&](TextPlan& plan) { of(plan).distance_slopes = {0.5f}; });
        refused("a distance slope that is not a number", "a distance slope that is not finite",
                [&](TextPlan& plan) { of(plan).distance_slopes.assign(kHeads, not_a_number); });
        refused("one gain of two", "the key gain has no name", [&](TextPlan& plan) { of(plan).k_gain.clear(); });
        refused("gains without eps", "gains with eps", [&](TextPlan& plan) { of(plan).gain_eps = 0.0f; });
        refused("gains whose eps is not a number", "gains with eps", [&](TextPlan& plan) { of(plan).gain_eps = not_a_number; });
        refused("three biases of four", "the query bias has no name", [&](TextPlan& plan) { of(plan).q_bias.clear(); });
        refused("a bias of another shape", "the query bias", [&](TextPlan& plan) { of(plan).q_bias = of(plan).q_gain; });
        refused("a key weight of the query's shape", "the key weight", [&](TextPlan& plan) { of(plan).k_weight = of(plan).q_weight; });
        refused("scores that are no value", "its scores are value", [](TextPlan& plan) { plan.scores = static_cast<int>(plan.ops.size()); });
        refused("scores below 0", "its scores are value -1", [](TextPlan& plan) { plan.scores = -1; });
        refused("another score width", "wide, not", [](TextPlan& plan) { ++plan.score_width; });

        // What the reference needs beyond the plan's form
        const auto not_run = [&](const std::string& what, const text_plan_reference::Weights& given, const std::vector<int64_t>& tokens) {
            bool ran = true;
            try {
                (void)text_plan_reference::Run(good, given, tokens);
            } catch (const std::invalid_argument&) {
                ran = false;
            }
            Check(!ran, what + " is refused");
        };
        not_run("no token", weights, {});
        not_run("a token outside the vocabulary", weights, {1, static_cast<int64_t>(kVocab)});
        not_run("a token below 0", weights, {-1});
        not_run("a text longer than the position table", weights, std::vector<int64_t>(kLongest + 1, 1));
        text_plan_reference::Weights fewer = weights;
        fewer.erase(good.weights.front().name);
        not_run("a weight that is not given", fewer, kTokens);
        text_plan_reference::Weights shorter = weights;
        shorter[good.weights.front().name].pop_back();
        not_run("a weight of another size", shorter, kTokens);
    }
    {
        // The operations the plan above does not have: sine positions, one row of a step table, a multiply
        cyxwiz::SequentialModel model;
        TransformerBlockOptions options;
        options.repeat = 2;
        options.step_signal = cyxwiz::TransformerStepSignal::StepEmbedding;
        options.ffn_type = cyxwiz::TransformerFeedForwardType::Gated;
        const Variant variant{"the looped plan to damage", options, true, 1, false};
        Build(model, variant);
        const TextPlan good = PlanGivesTheModelsScores(model, variant.label);
        const text_plan_reference::Weights weights = WeightsOf(model);
        const size_t sine = Find(good, Kind::AddSinePositions), row = Find(good, Kind::AddRow), multiply = Find(good, Kind::Multiply);
        const size_t norm = Find(good, Kind::Norm);
        Check(good.ops[0].width != good.ops[multiply].width, "the looped plan to damage multiplies values wider than its table's");
        const auto refused = [&](const std::string& what, const std::string& word, const std::function<void(TextPlan&)>& damage) {
            Damage(good, weights, what, word, damage);
        };
        refused("sine positions for no position", "has no position", [&](TextPlan& plan) { plan.ops[sine].rows = 0; });
        refused("more sine positions than a size can count", "more positions than a size can count", [&](TextPlan& plan) { plan.ops[sine].rows = most; });
        refused("sine positions that name a weight", "names a weight it does not use", [&](TextPlan& plan) { plan.ops[sine].weight = plan.ops[row].weight; });
        refused("a longest text that is not the sine positions'", "its longest text is", [](TextPlan& plan) { ++plan.longest_text; });
        refused("a row the step table does not have", "of a table that does not have it", [&](TextPlan& plan) { plan.ops[row].rows = 2; });
        refused("a row of a weight that is no table", "of a table that does not have it", [&](TextPlan& plan) { plan.ops[row].weight = plan.ops[norm].weight; });
        refused("a row of no weight", "of a table that does not have it", [&](TextPlan& plan) { plan.ops[row].weight.clear(); });
        refused("a multiply that reads a later value", "reads a second value", [&](TextPlan& plan) { plan.ops[multiply].b = static_cast<int>(multiply); });
        refused("values of two widths multiplied", "joins values of two widths", [&](TextPlan& plan) { plan.ops[multiply].b = 0; });
    }
}

}  // namespace

void TestTextPlan() {
    try {
        TestBlocks();
        TestLayers();
        TestNoPlan();
        TestDamagedPlans();
    } catch (const std::exception& thrown) {
        Check(false, g_checking + ": " + thrown.what());
    }
}
