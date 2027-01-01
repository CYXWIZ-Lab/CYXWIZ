#include "plain_runtime.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace {

namespace module = cyxwiz::text_runtime;
using Rows = std::vector<std::vector<double>>;  // a row of numbers for each token

constexpr double kPi = 3.14159265358979323846;

const std::vector<float>* Find(const module::Plan& plan, const Weights& weights, int weight) {
    return weight == module::kNoWeight ? nullptr : &weights.at(plan.weights[static_cast<size_t>(weight)].name);
}

Rows Map(const Rows& in, size_t out_width, const std::vector<float>& weight, const std::vector<float>* bias) {
    Rows out;
    for (const std::vector<double>& x : in) {
        std::vector<double> y(out_width, 0.0);
        for (size_t o = 0; o < out_width; ++o) {
            for (size_t i = 0; i < x.size(); ++i) y[o] += x[i] * static_cast<double>(weight[o * x.size() + i]);
            if (bias != nullptr) y[o] += static_cast<double>((*bias)[o]);
        }
        out.push_back(std::move(y));
    }
    return out;
}

void Normalise(double* x, size_t count, bool centered, double eps) {
    double mean = 0.0;
    if (centered)
        for (size_t i = 0; i < count; ++i) mean += x[i] / static_cast<double>(count);
    double square = 0.0;
    for (size_t i = 0; i < count; ++i) square += (x[i] - mean) * (x[i] - mean) / static_cast<double>(count);
    for (size_t i = 0; i < count; ++i) x[i] = (x[i] - mean) / std::sqrt(square + eps);
}

void Turn(double* x, size_t width, double base, double position) {
    const size_t half = width / 2;
    for (size_t i = 0; i < half; ++i) {
        const double angle = position * std::pow(base, -2.0 * static_cast<double>(i) / static_cast<double>(width));
        const double first = x[i];
        const double second = x[half + i];
        x[i] = first * std::cos(angle) - second * std::sin(angle);
        x[half + i] = second * std::cos(angle) + first * std::sin(angle);
    }
}

Rows Attend(const module::Plan& plan, const Weights& weights, const module::Op& op, const Rows& in) {
    const module::Attention& attention = op.attention;
    const auto weight = [&](int which) { return Find(plan, weights, which); };
    const auto head_width = static_cast<size_t>(attention.head_width);
    const auto heads = static_cast<size_t>(attention.heads);
    const auto kv_heads = static_cast<size_t>(attention.kv_heads);
    Rows q = Map(in, heads * head_width, *weight(attention.q_weight), weight(attention.q_bias));
    Rows k = Map(in, kv_heads * head_width, *weight(attention.k_weight), weight(attention.k_bias));
    const Rows v = Map(in, kv_heads * head_width, *weight(attention.v_weight), weight(attention.v_bias));
    const auto prepare = [&](Rows& rows, size_t count, int gain) {
        for (size_t position = 0; position < rows.size(); ++position)
            for (size_t head = 0; head < count; ++head) {
                double* const x = rows[position].data() + head * head_width;
                if (gain != module::kNoWeight) {
                    Normalise(x, head_width, false, static_cast<double>(attention.gain_eps));
                    for (size_t i = 0; i < head_width; ++i) x[i] *= static_cast<double>((*weight(gain))[i]);
                }
                if (attention.rotary_width > 0)
                    Turn(x, static_cast<size_t>(attention.rotary_width), static_cast<double>(attention.rotary_base), static_cast<double>(position));
            }
    };
    prepare(q, heads, attention.q_gain);
    prepare(k, kv_heads, attention.k_gain);

    Rows sums(in.size(), std::vector<double>(heads * head_width, 0.0));
    for (size_t head = 0; head < heads; ++head) {
        const size_t kv = head / (heads / kv_heads);
        for (size_t query = 0; query < in.size(); ++query) {
            std::vector<double> scores;
            size_t first = 0;
            if (attention.window > 0 && query + 1 > attention.window) first = query + 1 - static_cast<size_t>(attention.window);
            for (size_t key = first; key <= query; ++key) {
                double score = 0.0;
                for (size_t i = 0; i < head_width; ++i) score += q[query][head * head_width + i] * k[key][kv * head_width + i];
                score *= static_cast<double>(attention.scale);
                const auto cap = static_cast<double>(attention.soft_cap);
                if (cap > 0.0) score = cap * std::tanh(score / cap);
                if (!attention.distance_slopes.empty())
                    score += static_cast<double>(attention.distance_slopes[head]) * (static_cast<double>(key) - static_cast<double>(query));
                scores.push_back(score);
            }
            const double largest = *std::max_element(scores.begin(), scores.end());
            double all = 0.0;
            for (double& score : scores) all += score = std::exp(score - largest);
            for (size_t key = first; key <= query; ++key)
                for (size_t i = 0; i < head_width; ++i)
                    sums[query][head * head_width + i] += scores[key - first] / all * v[key][kv * head_width + i];
        }
    }
    return Map(sums, heads * head_width, *weight(attention.out_weight), weight(attention.out_bias));
}

}  // namespace

double PlainActivation(module::Activation activation, double alpha, double x) {
    using module::Activation;
    const double between = (std::min)((std::max)(x + 3.0, 0.0), 6.0);  // relu6(x + 3)
    switch (activation) {
        case Activation::Relu: return (std::max)(x, 0.0);
        case Activation::Sigmoid: return 1.0 / (1.0 + std::exp(-x));
        case Activation::Tanh: return std::tanh(x);
        case Activation::LeakyRelu: return x > 0.0 ? x : alpha * x;
        case Activation::Elu: return x > 0.0 ? x : alpha * std::expm1(x);
        case Activation::GeluTanh: return 0.5 * x * (1.0 + std::tanh(std::sqrt(2.0 / kPi) * (x + 0.044715 * x * x * x)));
        case Activation::Gelu: return 0.5 * x * std::erfc(-x / std::sqrt(2.0));
        case Activation::Silu: return x / (1.0 + std::exp(-x));
        case Activation::Mish: return x * std::tanh(std::log1p(std::exp(x)));
        case Activation::HardSwish: return x * between / 6.0;
        case Activation::Selu: return 1.0507009873554805 * (x > 0.0 ? x : 1.6732632423543772 * std::expm1(x));
        case Activation::SquaredRelu: return x > 0.0 ? x * x : 0.0;
        case Activation::HardSigmoid: return between / 6.0;
        case Activation::Relu6: return (std::min)((std::max)(x, 0.0), 6.0);
    }
    throw std::logic_error("an activation without its plain form");
}

std::vector<std::vector<double>> PlainScores(const module::Plan& plan, const Weights& weights, const std::vector<int64_t>& tokens) {
    using Kind = module::Op::Kind;
    std::vector<Rows> values;
    for (const module::Op& op : plan.ops) {
        const auto width = static_cast<size_t>(op.width);
        const std::vector<float>* const weight = Find(plan, weights, op.weight);
        const std::vector<float>* const bias = Find(plan, weights, op.bias);
        Rows out;
        if (op.kind == Kind::Tokens) {
            for (const int64_t token : tokens) {
                std::vector<double> row(width, 0.0);
                if (token != op.zero_row)
                    for (size_t i = 0; i < width; ++i) row[i] = static_cast<double>((*weight)[static_cast<size_t>(token) * width + i]);
                out.push_back(std::move(row));
            }
            values.push_back(std::move(out));
            continue;
        }
        const Rows& a = values[static_cast<size_t>(op.a)];
        if (op.kind == Kind::Linear) out = Map(a, width, *weight, bias);
        else if (op.kind == Kind::Attention) out = Attend(plan, weights, op, a);
        else out = a;
        for (size_t position = 0; position < out.size(); ++position) {
            std::vector<double>& x = out[position];
            if (op.kind == Kind::Norm) Normalise(x.data(), width, op.centered, static_cast<double>(op.eps));
            for (size_t i = 0; i < width; ++i) switch (op.kind) {
                    case Kind::AddPositionRows: x[i] += static_cast<double>((*weight)[position * width + i]); break;
                    case Kind::AddSinePositions: {
                        const double angle = static_cast<double>(position) / std::pow(10000.0, static_cast<double>(i - i % 2) / static_cast<double>(width));
                        x[i] += i % 2 == 0 ? std::sin(angle) : std::cos(angle);
                        break;
                    }
                    case Kind::AddRow: x[i] += static_cast<double>((*weight)[static_cast<size_t>(op.rows) * width + i]); break;
                    case Kind::Norm:
                        if (weight != nullptr) x[i] *= static_cast<double>((*weight)[i]);
                        if (bias != nullptr) x[i] += static_cast<double>((*bias)[i]);
                        break;
                    case Kind::Activation: x[i] = PlainActivation(op.activation, static_cast<double>(op.alpha), x[i]); break;
                    case Kind::Add: x[i] += values[static_cast<size_t>(op.b)][position][i]; break;
                    case Kind::Multiply: x[i] *= values[static_cast<size_t>(op.b)][position][i]; break;
                    default: break;
                }
        }
        values.push_back(std::move(out));
    }
    return values[static_cast<size_t>(plan.scores)];
}
