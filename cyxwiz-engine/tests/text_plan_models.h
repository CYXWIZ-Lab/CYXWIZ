#pragma once

// The small models of text_plan_cases.h with weights filled by one rule
// (cyxwiz-text-runtime/tests/fixtures/README.md), so that they are the same in
// every run. Used by the tests of the text runtime module, alone
// (test_text_runtime_module.cpp) and as the Engine uses it
// (test_module_runtime.cpp).

#include "text_plan_cases.h"

#include "core/text_runtime/text_plan.h"

#include <cyxwiz/sequential.h>
#include <cyxwiz/tensor.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace text_plan_models {

using cyxwiz::TextPlan;
using cyxwiz::TextPlanActivation;
using cyxwiz::TextPlanOp;

// The plan, the fixed cases and the module count a weight row after row: number (r, c) of a [rows, columns] weight
// is at r * columns + c. A Tensor keeps its numbers in that order in the computer's memory; only the device's array
// is column after column, and the Tensor turns it. So these two are the only place where a test hands a weight over, and
// CheckOrder() in test_text_runtime_module.cpp holds them against what a layer computes.
inline std::vector<float> Numbers(const cyxwiz::Tensor& weight) {
    if (weight.GetDataType() != cyxwiz::DataType::Float32) throw std::runtime_error("a weight that is not Float32");
    const float* numbers = weight.ReadData<float>();
    return std::vector<float>(numbers, numbers + weight.NumElements());
}

inline cyxwiz::Tensor WeightOf(const std::vector<size_t>& shape, const std::vector<float>& numbers) {
    return cyxwiz::Tensor(shape, numbers.data());
}

struct Case {
    std::string label;
    std::function<void(cyxwiz::SequentialModel&, size_t longest)> build;
};

inline std::vector<Case> Cases() {
    std::vector<Case> cases;
    for (const auto& variant : text_plan_cases::BlockVariants())
        cases.push_back({variant.label, [variant](cyxwiz::SequentialModel& model, size_t longest) { text_plan_cases::Build(model, variant, longest); }});
    for (const auto& stack : text_plan_cases::LayerStacks())
        cases.push_back({stack.label, [stack](cyxwiz::SequentialModel& model, size_t longest) { text_plan_cases::Build(model, stack, longest); }});
    return cases;
}

// Lower case, words joined by '-'
inline std::string NameOf(const std::string& label) {
    std::string name;
    for (const char c : label) {
        const bool letter = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9');
        if (letter) name += c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c;
        else if (!name.empty() && name.back() != '-') name += '-';
    }
    while (!name.empty() && name.back() == '-') name.pop_back();
    return name;
}

inline uint64_t Fnv1a(const std::string& text) {
    uint64_t hash = 14695981039346656037ull;
    for (const char c : text) hash = (hash ^ static_cast<unsigned char>(c)) * 1099511628211ull;
    return hash;
}

inline uint64_t Mixed(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

// Halves, quarters and whole numbers only: written with %.9g they read back as the same number, whether a reader
// takes them as 32 or as 64 bits
struct Fill {
    std::string name;
    float offset = 0.0f;
    float amplitude = 0.0f;
};

inline std::vector<float> Filled(const Fill& fill, size_t count, uint64_t seed) {
    const uint64_t start = Fnv1a(fill.name) ^ seed;
    std::vector<float> values(count);
    for (size_t i = 0; i < count; ++i) {
        const double u = static_cast<double>(Mixed(start + i) >> 11) / 9007199254740992.0;  // 2^53
        values[i] = static_cast<float>(static_cast<double>(fill.offset) + static_cast<double>(fill.amplitude) * (2.0 * u - 1.0));
    }
    return values;
}

// How large each weight's numbers are, by what the plan does with it: gains around 1, shifts and biases around 0, and
// what feeds an activation wide, so that it is tried far from 0 on both sides. The two forms of GELU are the exception:
// they differ by at most 0.0005, and only where a number is between about 0.5 and 4, so wide numbers would hide it.
inline std::vector<Fill> FillsOf(const TextPlan& plan) {
    using Kind = TextPlanOp::Kind;
    std::map<std::string, Fill> fills;
    const auto fill = [&](const std::string& name, float offset, float amplitude) {
        if (!name.empty()) fills.emplace(name, Fill{name, offset, amplitude});  // a weight used twice: its first use
    };
    std::vector<float> feeds(plan.ops.size(), 0.5f);  // the amplitude of a linear map's weight, by its value
    for (const TextPlanOp& op : plan.ops)
        if (op.kind == Kind::Activation)
            feeds[static_cast<size_t>(op.a)] = op.activation == TextPlanActivation::Gelu || op.activation == TextPlanActivation::GeluTanh ? 1.0f : 4.0f;
    feeds[static_cast<size_t>(plan.scores)] = 2.0f;
    for (const TextPlanOp& op : plan.ops) {
        switch (op.kind) {
            case Kind::Tokens: fill(op.weight, 0.0f, 1.0f); break;
            case Kind::AddPositionRows:
            case Kind::AddRow: fill(op.weight, 0.0f, 0.5f); break;
            case Kind::Norm:
                fill(op.weight, 1.0f, 0.5f);
                fill(op.bias, 0.0f, 0.25f);
                break;
            case Kind::Linear:
                fill(op.weight, 0.0f, feeds[static_cast<size_t>(op.out)]);
                fill(op.bias, 0.0f, 0.5f);
                break;
            case Kind::Attention: {
                const auto& attention = op.attention;
                for (const std::string* weight : {&attention.q_weight, &attention.k_weight, &attention.v_weight, &attention.out_weight})
                    fill(*weight, 0.0f, 0.5f);
                for (const std::string* bias : {&attention.q_bias, &attention.k_bias, &attention.v_bias, &attention.out_bias})
                    fill(*bias, 0.0f, 0.25f);
                fill(attention.q_gain, 1.0f, 0.5f);
                fill(attention.k_gain, 1.0f, 0.5f);
                break;
            }
            default: break;
        }
    }
    std::vector<Fill> in_order;
    for (const auto& weight : plan.weights) in_order.push_back(fills.at(weight.name));
    return in_order;
}

inline size_t CountOf(const std::vector<size_t>& shape) {
    size_t count = 1;
    for (const size_t size : shape) count *= size;
    return count;
}

// Gives the layers the rule's numbers, and returns them: what the layers hold, row after row
inline std::map<std::string, std::vector<float>> GiveFilled(cyxwiz::SequentialModel& layers, const TextPlan& plan, const std::vector<Fill>& fills,
                                                            uint64_t seed) {
    std::map<std::string, std::vector<float>> weights;
    std::map<std::string, cyxwiz::Tensor> given;
    for (size_t i = 0; i < plan.weights.size(); ++i) {
        const std::vector<float>& numbers = weights[plan.weights[i].name] = Filled(fills[i], CountOf(plan.weights[i].shape), seed);
        given.emplace(plan.weights[i].name, WeightOf(plan.weights[i].shape, numbers));
    }
    layers.SetParameters(given);
    // A table that is given its weights puts zeros in the row of the token it gives zeros for. The rule fills that row
    // too, so that a runtime that reads it is seen; it is put back here, and the layer still gives zeros for the token.
    if (const int zero_row = plan.ops.front().zero_row; zero_row >= 0) {
        const size_t width = plan.ops.front().width;
        const float* row = weights.at(plan.ops.front().weight).data() + static_cast<size_t>(zero_row) * width;
        dynamic_cast<cyxwiz::EmbeddingModule&>(*layers.GetModule(0)).GetLayer().SetEmbedding(zero_row, cyxwiz::Tensor({width}, row));
    }
    const auto held = layers.GetParameters();
    for (const auto& [name, numbers] : weights)
        if (Numbers(held.at(name)) != numbers) throw std::runtime_error("the layers do not hold the weight " + name + " they were given");
    return weights;
}

struct Model {
    std::string label, name;
    uint64_t seed = 0;
    cyxwiz::SequentialModel layers;
    TextPlan plan;
    std::string plan_text;
    std::vector<Fill> fills;
    std::map<std::string, std::vector<float>> weights;  // what the layers hold, row after row
};

inline std::unique_ptr<Model> Make(const Case& from, size_t longest = text_plan_cases::kLongest) {
    auto model = std::make_unique<Model>();
    model->label = from.label;
    model->name = NameOf(from.label);
    model->seed = Fnv1a(model->name);
    from.build(model->layers, longest);
    model->layers.SetTraining(false);
    cyxwiz::TextPlanMade made = cyxwiz::MakeTextPlan(model->layers);
    if (!made.made) throw std::runtime_error("no plan: " + made.reason);
    model->plan = std::move(made.plan);
    const TextPlan& plan = model->plan;
    if (const std::string wrong = cyxwiz::CheckTextPlan(plan); !wrong.empty()) throw std::runtime_error("its plan does not pass: " + wrong);
    model->plan_text = plan.Text();
    model->fills = FillsOf(plan);
    model->weights = GiveFilled(model->layers, plan, model->fills, model->seed);
    return model;
}

}  // namespace text_plan_models
