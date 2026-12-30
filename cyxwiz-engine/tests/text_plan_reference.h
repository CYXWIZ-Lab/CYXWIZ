#pragma once

// A text plan run with plain loops, in double precision: what each operation
// of a plan means, written out once. Slow on purpose, and for tests only: a
// runtime that runs plans must give these scores.

#include "core/text_runtime/text_plan.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace text_plan_reference {

// A weight's values, row after row
using Weights = std::map<std::string, std::vector<float>>;

inline double Activate(cyxwiz::TextPlanActivation activation, double alpha, double x) {
    using Activation = cyxwiz::TextPlanActivation;
    const auto relu6 = [](double value) { return value < 0.0 ? 0.0 : value > 6.0 ? 6.0 : value; };
    switch (activation) {
        case Activation::Relu: return x > 0.0 ? x : 0.0;
        case Activation::Sigmoid: return 1.0 / (1.0 + std::exp(-x));
        case Activation::Tanh: return std::tanh(x);
        case Activation::LeakyRelu: return x > 0.0 ? x : alpha * x;
        case Activation::Elu: return x > 0.0 ? x : alpha * (std::exp(x) - 1.0);
        case Activation::GeluTanh: return 0.5 * x * (1.0 + std::tanh(std::sqrt(2.0 / 3.14159265358979323846) * (x + 0.044715 * x * x * x)));
        case Activation::Gelu: return 0.5 * x * (1.0 + std::erf(x / std::sqrt(2.0)));
        case Activation::Silu: return x / (1.0 + std::exp(-x));
        case Activation::Mish: return x * std::tanh(std::log1p(std::exp(x)));
        case Activation::HardSwish: return x * relu6(x + 3.0) / 6.0;
        case Activation::Selu: return 1.0507009873554804934193349852946 * (x > 0.0 ? x : 1.6732632423543772848170429916717 * (std::exp(x) - 1.0));
        case Activation::SquaredRelu: return x > 0.0 ? x * x : 0.0;
        case Activation::HardSigmoid: return relu6(x + 3.0) / 6.0;
        case Activation::Relu6: return relu6(x);
    }
    throw std::invalid_argument("an activation the reference does not know");
}

// The scores of every position of `tokens`: [tokens, plan.score_width].
inline std::vector<double> Run(const cyxwiz::TextPlan& plan, const Weights& weights, const std::vector<int64_t>& tokens) {
    using Kind = cyxwiz::TextPlanOp::Kind;
    const std::string wrong = cyxwiz::CheckTextPlan(plan);
    if (!wrong.empty()) throw std::invalid_argument("the plan cannot be run: " + wrong);
    if (tokens.empty()) throw std::invalid_argument("no token");
    const size_t count = tokens.size();
    if (plan.longest_text != 0 && count > plan.longest_text) throw std::invalid_argument("the text is longer than the plan's tables");
    const auto weight = [&](const std::string& name, size_t values) -> const std::vector<float>& {
        const auto found = weights.find(name);
        if (found == weights.end()) throw std::invalid_argument("the weight " + name + " was not given");
        if (found->second.size() != values) throw std::invalid_argument("the weight " + name + " has another size than the plan says");
        return found->second;
    };
    // out[position][o] = sum over i of in[position][i] * w[o][i], plus bias[o]
    const auto linear = [&](const std::vector<double>& in, size_t in_width, size_t out_width, const std::string& w_name,
                            const std::string& bias_name) {
        const std::vector<float>& w = weight(w_name, out_width * in_width);
        const std::vector<float>* bias = bias_name.empty() ? nullptr : &weight(bias_name, out_width);
        std::vector<double> out(count * out_width);
        for (size_t position = 0; position < count; ++position)
            for (size_t o = 0; o < out_width; ++o) {
                double sum = bias ? static_cast<double>((*bias)[o]) : 0.0;
                for (size_t i = 0; i < in_width; ++i) sum += in[position * in_width + i] * static_cast<double>(w[o * in_width + i]);
                out[position * out_width + o] = sum;
            }
        return out;
    };

    std::vector<std::vector<double>> values(plan.ops.size());
    for (const cyxwiz::TextPlanOp& op : plan.ops) {
        const size_t width = op.width;
        const std::vector<double>* a = op.a >= 0 ? &values[static_cast<size_t>(op.a)] : nullptr;
        std::vector<double> out(count * width, 0.0);
        switch (op.kind) {
            case Kind::Tokens: {
                const std::vector<float>& table = weight(op.weight, op.rows * width);
                for (size_t position = 0; position < count; ++position) {
                    if (tokens[position] < 0 || static_cast<uint64_t>(tokens[position]) >= op.rows) throw std::invalid_argument("a token outside the vocabulary");
                    if (tokens[position] == op.zero_row) continue;  // zeros, whatever the row holds
                    for (size_t i = 0; i < width; ++i) out[position * width + i] = table[static_cast<size_t>(tokens[position]) * width + i];
                }
                break;
            }
            case Kind::AddPositionRows: {
                const std::vector<float>& table = weight(op.weight, op.rows * width);
                for (size_t position = 0; position < count; ++position)
                    for (size_t i = 0; i < width; ++i) out[position * width + i] = (*a)[position * width + i] + table[position * width + i];
                break;
            }
            case Kind::AddSinePositions:
                for (size_t position = 0; position < count; ++position)
                    for (size_t i = 0; i < width; ++i) {
                        const double angle = static_cast<double>(position) /
                                             std::pow(10000.0, 2.0 * std::floor(static_cast<double>(i) / 2.0) / static_cast<double>(width));
                        out[position * width + i] = (*a)[position * width + i] + (i % 2 == 0 ? std::sin(angle) : std::cos(angle));
                    }
                break;
            case Kind::AddRow: {
                size_t table_rows = 0;
                for (const cyxwiz::TextPlanWeight& listed : plan.weights)
                    if (listed.name == op.weight) table_rows = listed.shape.front();
                const std::vector<float>& table = weight(op.weight, table_rows * width);
                for (size_t position = 0; position < count; ++position)
                    for (size_t i = 0; i < width; ++i) out[position * width + i] = (*a)[position * width + i] + table[op.rows * width + i];
                break;
            }
            case Kind::Norm: {
                const std::vector<float>* gain = op.weight.empty() ? nullptr : &weight(op.weight, width);
                const std::vector<float>* shift = op.bias.empty() ? nullptr : &weight(op.bias, width);
                for (size_t position = 0; position < count; ++position) {
                    const double* x = a->data() + position * width;
                    double mean = 0.0;
                    if (op.centered) {
                        for (size_t i = 0; i < width; ++i) mean += x[i];
                        mean /= static_cast<double>(width);
                    }
                    double square = 0.0;
                    for (size_t i = 0; i < width; ++i) square += (x[i] - mean) * (x[i] - mean);
                    const double inverse = 1.0 / std::sqrt(square / static_cast<double>(width) + static_cast<double>(op.eps));
                    for (size_t i = 0; i < width; ++i)
                        out[position * width + i] = (x[i] - mean) * inverse * (gain ? static_cast<double>((*gain)[i]) : 1.0) +
                                                    (shift ? static_cast<double>((*shift)[i]) : 0.0);
                }
                break;
            }
            case Kind::Linear:
                out = linear(*a, a->size() / count, width, op.weight, op.bias);
                break;
            case Kind::Activation:
                for (size_t i = 0; i < out.size(); ++i) out[i] = Activate(op.activation, static_cast<double>(op.alpha), (*a)[i]);
                break;
            case Kind::Add:
            case Kind::Multiply: {
                const std::vector<double>& b = values[static_cast<size_t>(op.b)];
                for (size_t i = 0; i < out.size(); ++i) out[i] = op.kind == Kind::Add ? (*a)[i] + b[i] : (*a)[i] * b[i];
                break;
            }
            case Kind::Attention: {
                const cyxwiz::TextPlanAttention& attention = op.attention;
                const size_t heads = attention.heads, head = attention.head_width, kv_heads = attention.kv_heads;
                const size_t kv_width = kv_heads * head, group = heads / kv_heads;
                std::vector<double> q = linear(*a, width, width, attention.q_weight, attention.q_bias);
                std::vector<double> k = linear(*a, width, kv_width, attention.k_weight, attention.k_bias);
                const std::vector<double> v = linear(*a, width, kv_width, attention.v_weight, attention.v_bias);
                // Each head's vector of every position, in place
                const auto each_head = [&](std::vector<double>& vectors, size_t head_count, const auto& change) {
                    for (size_t position = 0; position < count; ++position)
                        for (size_t h = 0; h < head_count; ++h) change(vectors.data() + position * head_count * head + h * head, position);
                };
                if (!attention.q_gain.empty()) {
                    const auto normalise = [&](const std::vector<float>& gain) {
                        return [&, head](double* x, size_t) {
                            double square = 0.0;
                            for (size_t i = 0; i < head; ++i) square += x[i] * x[i];
                            const double inverse = 1.0 / std::sqrt(square / static_cast<double>(head) + static_cast<double>(attention.gain_eps));
                            for (size_t i = 0; i < head; ++i) x[i] = x[i] * inverse * static_cast<double>(gain[i]);
                        };
                    };
                    each_head(q, heads, normalise(weight(attention.q_gain, head)));
                    each_head(k, kv_heads, normalise(weight(attention.k_gain, head)));
                }
                if (attention.rotary_width > 0) {
                    const size_t turned = attention.rotary_width, half = turned / 2;
                    const auto turn = [&](double* x, size_t position) {
                        for (size_t i = 0; i < half; ++i) {
                            const double angle = static_cast<double>(position) *
                                                 std::pow(static_cast<double>(attention.rotary_base), -2.0 * static_cast<double>(i) / static_cast<double>(turned));
                            const double first = x[i], second = x[half + i];
                            x[i] = first * std::cos(angle) - second * std::sin(angle);
                            x[half + i] = second * std::cos(angle) + first * std::sin(angle);
                        }
                    };
                    each_head(q, heads, turn);
                    each_head(k, kv_heads, turn);
                }
                std::vector<double> context(count * width, 0.0);
                std::vector<double> scores(count);
                for (size_t h = 0; h < heads; ++h) {
                    const size_t kv = h / group;
                    for (size_t query = 0; query < count; ++query) {
                        const size_t first_key = attention.window > 0 && query + 1 > attention.window ? query + 1 - attention.window : 0;
                        double largest = -INFINITY;
                        for (size_t key = first_key; key <= query; ++key) {
                            double score = 0.0;
                            for (size_t i = 0; i < head; ++i) score += q[query * width + h * head + i] * k[key * kv_width + kv * head + i];
                            score *= static_cast<double>(attention.scale);
                            if (attention.soft_cap > 0.0f) score = attention.soft_cap * std::tanh(score / attention.soft_cap);
                            if (!attention.distance_slopes.empty())
                                score += static_cast<double>(attention.distance_slopes[h]) * (static_cast<double>(key) - static_cast<double>(query));
                            scores[key] = score;
                            largest = (std::max)(largest, score);
                        }
                        double total = 0.0;
                        for (size_t key = first_key; key <= query; ++key) total += scores[key] = std::exp(scores[key] - largest);
                        for (size_t key = first_key; key <= query; ++key)
                            for (size_t i = 0; i < head; ++i)
                                context[query * width + h * head + i] += scores[key] / total * v[key * kv_width + kv * head + i];
                    }
                }
                out = linear(context, width, width, attention.out_weight, attention.out_bias);
                break;
            }
        }
        values[static_cast<size_t>(op.out)] = std::move(out);
    }
    return values[static_cast<size_t>(plan.scores)];
}

}  // namespace text_plan_reference
