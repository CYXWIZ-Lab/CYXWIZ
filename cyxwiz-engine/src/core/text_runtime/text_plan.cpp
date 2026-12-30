#include "core/text_runtime/text_plan.h"

#include <cyxwiz/sequential.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <map>
#include <set>
#include <typeinfo>
#include <utility>

namespace cyxwiz {
namespace {

using Kind = TextPlanOp::Kind;
using Shape = std::vector<size_t>;

std::string Number(float value) {
    char text[32];
    std::snprintf(text, sizeof text, "%.9g", static_cast<double>(value));
    return text;
}

std::string Number(size_t value) { return std::to_string(value); }

std::string ShapeText(const Shape& shape) {
    std::string text = "[";
    for (size_t i = 0; i < shape.size(); ++i) text += (i ? ", " : "") + std::to_string(shape[i]);
    return text + "]";
}

std::string Value(int number) { return "v" + std::to_string(number); }

// Why a model gets no plan
struct Refused {
    std::string reason;
};

// The module when it is exactly a T. A class made from T can compute something else in its own Forward, so it is not
// a T here: it gets no plan, like any layer the plan does not know.
template <typename T>
const T* Exactly(const Module& module) {
    return typeid(module) == typeid(T) ? static_cast<const T*>(&module) : nullptr;
}

// The plan's activation for a built activation of this type; false: the plan has none for it.
bool PlanActivation(ActivationType type, const Activation* built, TextPlanActivation& activation, float& alpha) {
    alpha = 0.0f;
    switch (type) {
        case ActivationType::ReLU: activation = TextPlanActivation::Relu; return true;
        case ActivationType::Sigmoid: activation = TextPlanActivation::Sigmoid; return true;
        case ActivationType::Tanh: activation = TextPlanActivation::Tanh; return true;
        case ActivationType::LeakyReLU: {
            const auto* leaky = dynamic_cast<const LeakyReLUActivation*>(built);
            if (leaky == nullptr) return false;
            activation = TextPlanActivation::LeakyRelu;
            alpha = leaky->GetAlpha();
            return true;
        }
        case ActivationType::ELU: {
            const auto* elu = dynamic_cast<const ELUActivation*>(built);
            if (elu == nullptr) return false;
            activation = TextPlanActivation::Elu;
            alpha = elu->GetAlpha();
            return true;
        }
        case ActivationType::GELU: activation = TextPlanActivation::GeluTanh; return true;
        case ActivationType::GELUExact: activation = TextPlanActivation::Gelu; return true;
        case ActivationType::Swish:
        case ActivationType::SiLU: activation = TextPlanActivation::Silu; return true;
        case ActivationType::Mish: activation = TextPlanActivation::Mish; return true;
        case ActivationType::Hardswish: activation = TextPlanActivation::HardSwish; return true;
        case ActivationType::SELU: activation = TextPlanActivation::Selu; return true;
        case ActivationType::SquaredReLU: activation = TextPlanActivation::SquaredRelu; return true;
        case ActivationType::Hardsigmoid: activation = TextPlanActivation::HardSigmoid; return true;
        case ActivationType::ReLU6: activation = TextPlanActivation::Relu6; return true;
        default: return false;  // one with weights of its own, or over all positions
    }
}

class Maker {
public:
    explicit Maker(const SequentialModel& model) : model_(model) {}

    TextPlan Make() {
        if (model_.Size() == 0) throw Refused{"the model has no layer"};
        for (size_t index = 0; index < model_.Size(); ++index) {
            const Module* module = model_.GetModule(index);
            if (module == nullptr) throw Refused{"layer " + std::to_string(index) + " is missing"};
            index_ = index;
            module_ = module;
            prefix_ = "layer" + std::to_string(index) + ".";
            Translate(*module);
        }
        plan_.scores = value_;
        plan_.score_width = width_;
        for (auto& [name, shape] : weights_) plan_.weights.push_back({name, shape});
        const std::string wrong = CheckTextPlan(plan_);
        if (!wrong.empty()) throw Refused{"the plan of this model is not one that can be run: " + wrong};
        return std::move(plan_);
    }

private:
    const SequentialModel& model_;
    TextPlan plan_;
    std::map<std::string, Shape> weights_;
    int value_ = -1;    // the value the next layer reads
    size_t width_ = 0;  // its width
    size_t index_ = 0;
    const Module* module_ = nullptr;
    std::string prefix_;

    [[noreturn]] void Refuse(const std::string& why) const {
        throw Refused{module_->GetName() + " (layer " + std::to_string(index_) + "): " + why};
    }

    void Takes(size_t width) const {
        if (width != width_)
            Refuse("it takes " + std::to_string(width) + " numbers for a position and is given " + std::to_string(width_));
    }

    // Names a weight of this layer, with the shape the layer was built with
    std::string Weight(const std::string& key, Shape shape) { return Named(prefix_ + key, std::move(shape)); }

    std::string Named(const std::string& name, Shape shape) {
        const auto [found, added] = weights_.emplace(name, shape);
        if (!added && found->second != shape) Refuse("the weight " + name + " is used in two shapes");
        return name;
    }

    int Push(TextPlanOp op) {
        op.out = static_cast<int>(plan_.ops.size());
        plan_.ops.push_back(std::move(op));
        return plan_.ops.back().out;
    }

    int Norm(int a, size_t width, bool centered, float eps, std::string gain, std::string shift) {
        TextPlanOp op;
        op.kind = Kind::Norm;
        op.a = a;
        op.width = width;
        op.centered = centered;
        op.eps = eps;
        op.weight = std::move(gain);
        op.bias = std::move(shift);
        return Push(std::move(op));
    }

    int Linear(int a, size_t out, std::string weight, std::string bias) {
        TextPlanOp op;
        op.kind = Kind::Linear;
        op.a = a;
        op.width = out;
        op.weight = std::move(weight);
        op.bias = std::move(bias);
        return Push(std::move(op));
    }

    int Activate(int a, size_t width, TextPlanActivation activation, float alpha) {
        TextPlanOp op;
        op.kind = Kind::Activation;
        op.a = a;
        op.width = width;
        op.activation = activation;
        op.alpha = alpha;
        return Push(std::move(op));
    }

    int Two(Kind kind, int a, int b, size_t width) {
        TextPlanOp op;
        op.kind = kind;
        op.a = a;
        op.b = b;
        op.width = width;
        return Push(std::move(op));
    }

    int Table(Kind kind, int a, size_t width, std::string weight, size_t rows) {
        TextPlanOp op;
        op.kind = kind;
        op.a = a;
        op.width = width;
        op.weight = std::move(weight);
        op.rows = rows;
        return Push(std::move(op));
    }

    // `keys`: the layer's weight names start with this, after the layer's own prefix
    int Attention(int a, const MultiHeadAttentionLayer& layer, const std::string& keys, int window) {
        if (layer.GetEmbedDim() <= 0 || layer.GetNumHeads() <= 0 || layer.GetNumKvHeads() <= 0 || layer.GetHeadDim() <= 0 ||
            window < 0)
            Refuse("its attention has a size that is not positive");
        const size_t width = static_cast<size_t>(layer.GetEmbedDim());
        const size_t head = static_cast<size_t>(layer.GetHeadDim());
        const size_t kv_width = static_cast<size_t>(layer.GetNumKvHeads()) * head;
        TextPlanOp op;
        op.kind = Kind::Attention;
        op.a = a;
        op.width = width;
        TextPlanAttention& attention = op.attention;
        attention.q_weight = Weight(keys + "W_q", {width, width});
        attention.k_weight = Weight(keys + "W_k", {kv_width, width});
        attention.v_weight = Weight(keys + "W_v", {kv_width, width});
        attention.out_weight = Weight(keys + "W_o", {width, width});
        if (layer.UsesBias()) {
            attention.q_bias = Weight(keys + "b_q", {width});
            attention.k_bias = Weight(keys + "b_k", {kv_width});
            attention.v_bias = Weight(keys + "b_v", {kv_width});
            attention.out_bias = Weight(keys + "b_o", {width});
        }
        attention.heads = static_cast<size_t>(layer.GetNumHeads());
        attention.kv_heads = static_cast<size_t>(layer.GetNumKvHeads());
        attention.head_width = head;
        attention.scale = layer.GetScale();
        if (layer.UsesQKNorm()) {
            attention.q_gain = Weight(keys + "q_norm_gamma", {head});
            attention.k_gain = Weight(keys + "k_norm_gamma", {head});
            attention.gain_eps = layer.GetQKNormEps();
        }
        if (layer.UsesRotaryEmbedding()) {
            if (layer.RotaryDims() <= 0) Refuse("its rotary positions turn no number");
            attention.rotary_width = static_cast<size_t>(layer.RotaryDims());
            attention.rotary_base = layer.GetRotaryBase();
        }
        attention.soft_cap = layer.GetLogitSoftcap();
        if (layer.UsesAlibi()) attention.distance_slopes = layer.AlibiSlopes();
        attention.window = static_cast<size_t>(window);
        attention.cache = plan_.caches++;
        return Push(std::move(op));
    }

    void Block(const TransformerDecoderLayer& layer) {
        const TransformerBlockOptions& options = layer.GetBlockOptions();
        if (layer.GetModelSize() <= 0 || layer.GetFeedForwardSize() <= 0 || options.repeat < 1)
            Refuse("it has a size that is not positive");
        const size_t width = static_cast<size_t>(layer.GetModelSize());
        const size_t hidden = static_cast<size_t>(layer.GetFeedForwardSize());
        Takes(width);
        if (layer.HasCrossAttention()) Refuse("it reads a second text, which a plan for one text cannot say");
        const bool parallel = options.block_layout == TransformerBlockLayout::Parallel;
        if (!layer.IsNormFirst() && (parallel || options.sandwich_norm))
            Refuse("a parallel or sandwich block that normalises after its parts");

        TextPlanActivation activation = TextPlanActivation::Relu;  // a block without an activation of its own
        float alpha = 0.0f;
        if (const Activation* built = layer.GetFeedForwardActivation();
            built != nullptr && !PlanActivation(options.ffn_activation, built, activation, alpha))
            Refuse("the activation " + built->GetName() + " of its feed-forward part has no operation in a text plan");

        const bool centered = options.norm_type == TransformerNormType::LayerNorm;
        const auto norm = [&](int a, const std::string& key) {
            return Norm(a, width, centered, options.norm_eps, Weight(key + ".gamma", {width}),
                        centered ? Weight(key + ".beta", {width}) : std::string());
        };
        const auto linear = [&](int a, const std::string& key, size_t in, size_t out) {
            return Linear(a, out, Weight(key + ".weights", {out, in}),
                          options.ffn_bias ? Weight(key + ".bias", {out}) : std::string());
        };
        const auto feed_forward = [&](int a) {
            if (options.ffn_type == TransformerFeedForwardType::Gated) {
                const int up = linear(a, "linear1", width, hidden);
                const int gate = Activate(linear(a, "ffn_gate", width, hidden), hidden, activation, alpha);
                return linear(Two(Kind::Multiply, gate, up, hidden), "linear2", hidden, width);
            }
            return linear(Activate(linear(a, "linear1", width, hidden), hidden, activation, alpha), "linear2", hidden, width);
        };
        const auto attention = [&](int a) { return Attention(a, layer.GetSelfAttention(), "self_attn.", options.sliding_window); };
        const auto add = [&](int a, int b) { return Two(Kind::Add, a, b, width); };
        const auto once = [&](int x) {
            if (!layer.IsNormFirst()) {
                const int first = norm(add(x, attention(x)), "norm1");
                return norm(add(first, feed_forward(first)), "norm2");
            }
            if (parallel) {
                const int normed = norm(x, "norm1");
                // One operation after the other: the order two arguments are worked out in is the compiler's choice,
                // and a plan's value numbers must be the same from every compiler
                const int attended = add(x, attention(normed));
                const int fed = feed_forward(normed);
                return add(attended, fed);
            }
            if (options.sandwich_norm) {
                const int first = add(x, norm(attention(norm(x, "norm1")), "post_attn_norm"));
                return add(first, norm(feed_forward(norm(first, "norm2")), "post_ffn_norm"));
            }
            const int first = add(x, attention(norm(x, "norm1")));
            return add(first, feed_forward(norm(first, "norm2")));
        };

        // A looped block: the same weights `repeat` times, each time with a cache of its own
        const int input = value_;
        const bool looped = options.repeat > 1;
        const size_t repeat = static_cast<size_t>(options.repeat);
        int x = input;
        for (size_t pass = 0; pass < repeat; ++pass) {
            if (looped && options.step_signal == TransformerStepSignal::StepEmbedding)
                x = Table(Kind::AddRow, x, width, Weight("step_embedding", {repeat, width}), pass);
            else if (looped && options.step_signal == TransformerStepSignal::InputInjection && pass > 0)
                x = add(x, input);
            x = once(x);
        }
        value_ = x;
    }

    void Translate(const Module& module) {
        if (const auto* table = Exactly<EmbeddingModule>(module)) {
            if (index_ != 0) Refuse("a second token table");
            if (table->MaxNorm() > 0.0f) Refuse("its rows are cut to a largest length (max norm)");
            plan_.vocabulary = table->NumEmbeddings();
            width_ = table->EmbeddingDim();
            value_ = Table(Kind::Tokens, -1, width_, Weight("weight", {plan_.vocabulary, width_}), plan_.vocabulary);
            plan_.ops.back().zero_row = table->PaddingIndex();
            return;
        }
        if (index_ == 0) Refuse("a model that does not start with a token table has no text plan");

        if (const auto* sine = Exactly<PositionalEncodingModule>(module)) {
            Takes(sine->Width());
            Positions(sine->MaxSequenceLength());
            value_ = Table(Kind::AddSinePositions, value_, width_, {}, sine->MaxSequenceLength());
        } else if (const auto* rows = Exactly<LearnedPositionalEmbeddingModule>(module)) {
            Takes(rows->Width());
            Positions(rows->MaxSequenceLength());
            value_ = Table(Kind::AddPositionRows, value_, width_, Weight("weight", {rows->MaxSequenceLength(), width_}),
                           rows->MaxSequenceLength());
        } else if (const auto* block = Exactly<TransformerDecoderModule>(module)) {
            Block(block->GetLayer());
        } else if (const auto* attention = Exactly<MultiHeadAttentionModule>(module)) {
            if (!attention->Options().causal) Refuse("it lets a position see the ones after it");
            Takes(static_cast<size_t>((std::max)(attention->GetLayer().GetEmbedDim(), 0)));
            value_ = Attention(value_, attention->GetLayer(), {}, attention->Options().sliding_window);
        } else if (const auto* dense = Exactly<TimeDistributedDenseModule>(module)) {
            Takes(dense->InFeatures());
            const size_t out = dense->OutFeatures();
            value_ = Linear(value_, out, Weight("weight", {out, width_}), dense->HasBias() ? Weight("bias", {out}) : std::string());
            width_ = out;
        } else if (const auto* tied = Exactly<TiedOutputProjectionModule>(module)) {
            // Its weight is the token table: the plan names the table, and holds it once
            if (&tied->Embedding() != model_.GetModule(0)) Refuse("its token table is not the one this model starts with");
            Takes(tied->Embedding().EmbeddingDim());
            const size_t out = tied->Embedding().NumEmbeddings();
            value_ = Linear(value_, out, Named("layer0.weight", {out, width_}), tied->HasBias() ? Weight("bias", {out}) : std::string());
            width_ = out;
        } else if (const auto* layer_norm = Exactly<LayerNormModule>(module)) {
            LastAxis(layer_norm->NormalizedShape());
            const bool affine = layer_norm->IsAffine();
            value_ = Norm(value_, width_, true, layer_norm->Eps(), affine ? Weight("gamma", {width_}) : std::string(),
                          affine ? Weight("beta", {width_}) : std::string());
        } else if (const auto* rms_norm = Exactly<RMSNormModule>(module)) {
            LastAxis(rms_norm->NormalizedShape());
            value_ = Norm(value_, width_, false, rms_norm->Eps(), rms_norm->IsAffine() ? Weight("gamma", {width_}) : std::string(), {});
        } else if (Exactly<DropoutModule>(module) != nullptr) {
            // Nothing when text is written
        } else if (const auto* leaky = Exactly<LeakyReLUModule>(module)) {
            value_ = Activate(value_, width_, TextPlanActivation::LeakyRelu, leaky->NegativeSlope());
        } else if (const auto* elu = Exactly<ELUModule>(module)) {
            value_ = Activate(value_, width_, TextPlanActivation::Elu, elu->Alpha());
        } else if (Exactly<ReLUModule>(module) != nullptr) {
            value_ = Activate(value_, width_, TextPlanActivation::Relu, 0.0f);
        } else if (Exactly<SigmoidModule>(module) != nullptr) {
            value_ = Activate(value_, width_, TextPlanActivation::Sigmoid, 0.0f);
        } else if (Exactly<TanhModule>(module) != nullptr) {
            value_ = Activate(value_, width_, TextPlanActivation::Tanh, 0.0f);
        } else if (Exactly<SELUModule>(module) != nullptr) {
            value_ = Activate(value_, width_, TextPlanActivation::Selu, 0.0f);
        } else if (Exactly<GELUModule>(module) != nullptr) {
            value_ = Activate(value_, width_, TextPlanActivation::GeluTanh, 0.0f);
        } else if (Exactly<SwishModule>(module) != nullptr) {
            value_ = Activate(value_, width_, TextPlanActivation::Silu, 0.0f);
        } else if (Exactly<MishModule>(module) != nullptr) {
            value_ = Activate(value_, width_, TextPlanActivation::Mish, 0.0f);
        } else if (Exactly<HardswishModule>(module) != nullptr) {
            value_ = Activate(value_, width_, TextPlanActivation::HardSwish, 0.0f);
        } else if (Exactly<HardsigmoidModule>(module) != nullptr) {
            value_ = Activate(value_, width_, TextPlanActivation::HardSigmoid, 0.0f);
        } else if (Exactly<ReLU6Module>(module) != nullptr) {
            value_ = Activate(value_, width_, TextPlanActivation::Relu6, 0.0f);
        } else {
            Refuse("a text plan has no operation for this layer");
        }
    }

    void LastAxis(const std::vector<int>& normalized) const {
        if (normalized.size() != 1) Refuse("it normalises over more than a position's numbers");
        Takes(static_cast<size_t>((std::max)(normalized.front(), 0)));
    }

    void Positions(size_t longest) {
        if (longest == 0) Refuse("its table of positions is empty");
        if (longest > (std::numeric_limits<size_t>::max)() / width_) Refuse("it has more positions than a size can count numbers for");
        plan_.longest_text = plan_.longest_text == 0 ? longest : (std::min)(plan_.longest_text, longest);
    }
};

}  // namespace

const char* TextPlanActivationName(TextPlanActivation activation) {
    switch (activation) {
        case TextPlanActivation::Relu: return "relu";
        case TextPlanActivation::Sigmoid: return "sigmoid";
        case TextPlanActivation::Tanh: return "tanh";
        case TextPlanActivation::LeakyRelu: return "leaky_relu";
        case TextPlanActivation::Elu: return "elu";
        case TextPlanActivation::GeluTanh: return "gelu_tanh";
        case TextPlanActivation::Gelu: return "gelu";
        case TextPlanActivation::Silu: return "silu";
        case TextPlanActivation::Mish: return "mish";
        case TextPlanActivation::HardSwish: return "hard_swish";
        case TextPlanActivation::Selu: return "selu";
        case TextPlanActivation::SquaredRelu: return "squared_relu";
        case TextPlanActivation::HardSigmoid: return "hard_sigmoid";
        case TextPlanActivation::Relu6: return "relu6";
    }
    return nullptr;
}

std::string TextPlan::Text() const {
    std::string text = "text plan " + std::to_string(version) + ": vocabulary " + Number(vocabulary) + ", scores " + Value(scores) +
                       " of " + Number(score_width) + ", longest text " + (longest_text ? Number(longest_text) : "any") + ", caches " +
                       Number(caches) + "\n";
    const auto named = [](const char* word, const std::string& name) { return name.empty() ? std::string() : " " + std::string(word) + " " + name; };
    for (const TextPlanOp& op : ops) {
        text += Value(op.out) + " [" + Number(op.width) + "] = ";
        switch (op.kind) {
            case Kind::Tokens:
                text += "tokens " + op.weight + ", " + Number(op.rows) + " rows";
                if (op.zero_row >= 0) text += ", zeros for token " + std::to_string(op.zero_row);
                break;
            case Kind::AddPositionRows: text += Value(op.a) + " + position rows " + op.weight + ", " + Number(op.rows) + " rows"; break;
            case Kind::AddSinePositions: text += Value(op.a) + " + sine positions, up to " + Number(op.rows); break;
            case Kind::AddRow: text += Value(op.a) + " + row " + Number(op.rows) + " of " + op.weight; break;
            case Kind::Norm:
                text += std::string(op.centered ? "layer" : "rms") + " norm(" + Value(op.a) + ") eps " + Number(op.eps) +
                        named("gain", op.weight) + named("shift", op.bias);
                break;
            case Kind::Linear: text += "linear(" + Value(op.a) + ") " + op.weight + named("bias", op.bias); break;
            case Kind::Activation: {
                const char* name = TextPlanActivationName(op.activation);
                text += std::string(name ? name : "unknown") + "(" + Value(op.a) +
                        (op.activation == TextPlanActivation::LeakyRelu || op.activation == TextPlanActivation::Elu
                             ? ", " + Number(op.alpha) : std::string()) + ")";
                break;
            }
            case Kind::Add: text += Value(op.a) + " + " + Value(op.b); break;
            case Kind::Multiply: text += Value(op.a) + " * " + Value(op.b); break;
            case Kind::Attention: {
                const TextPlanAttention& attention = op.attention;
                text += "attention(" + Value(op.a) + ") cache " + Number(attention.cache) + ", heads " + Number(attention.heads) +
                        ", key heads " + Number(attention.kv_heads) + ", head width " + Number(attention.head_width) + ", scale " +
                        Number(attention.scale) + ", q " + attention.q_weight + named("bias", attention.q_bias) + ", k " +
                        attention.k_weight + named("bias", attention.k_bias) + ", v " + attention.v_weight +
                        named("bias", attention.v_bias) + ", out " + attention.out_weight + named("bias", attention.out_bias);
                if (!attention.q_gain.empty() || !attention.k_gain.empty())
                    text += ", gains " + attention.q_gain + " " + attention.k_gain + " eps " + Number(attention.gain_eps);
                if (attention.rotary_width) text += ", rotary " + Number(attention.rotary_width) + " base " + Number(attention.rotary_base);
                if (attention.soft_cap != 0.0f) text += ", soft cap " + Number(attention.soft_cap);
                if (!attention.distance_slopes.empty()) {
                    text += ", distance slopes";
                    for (const float slope : attention.distance_slopes) text += " " + Number(slope);
                }
                if (attention.window) text += ", window " + Number(attention.window);
                break;
            }
            default: text += "unknown"; break;
        }
        text += "\n";
    }
    for (const TextPlanWeight& weight : weights) text += "weight " + weight.name + " " + ShapeText(weight.shape) + "\n";
    return text;
}

std::string CheckTextPlan(const TextPlan& plan) {
    constexpr size_t kMostOps = 1'000'000;  // far above any model; keeps value numbers in an int
    if (plan.version != TextPlan::kVersion)
        return "it is version " + std::to_string(plan.version) + ", and this program reads version " + std::to_string(TextPlan::kVersion);
    if (plan.ops.empty()) return "it has no operation";
    if (plan.ops.size() > kMostOps) return "it has more than " + std::to_string(kMostOps) + " operations";
    if (plan.vocabulary == 0) return "its vocabulary is empty";

    std::map<std::string, const Shape*> shapes;
    for (size_t i = 0; i < plan.weights.size(); ++i) {
        const TextPlanWeight& weight = plan.weights[i];
        if (weight.name.empty()) return "a weight has no name";
        if (i > 0 && !(plan.weights[i - 1].name < weight.name)) return "the weight " + weight.name + " is out of order or listed twice";
        if (weight.shape.empty() || weight.shape.size() > 2 || std::find(weight.shape.begin(), weight.shape.end(), size_t{0}) != weight.shape.end() ||
            (weight.shape.size() == 2 && weight.shape[0] > (std::numeric_limits<size_t>::max)() / weight.shape[1]))  // its count of numbers fits a size
            return "the weight " + weight.name + " has the shape " + ShapeText(weight.shape);
        shapes.emplace(weight.name, &weight.shape);
    }

    std::set<std::string> used;
    std::string wrong;
    // The weight `name` is listed with this shape. An empty name passes only when `needed` is false.
    const auto is = [&](const std::string& what, const std::string& name, const Shape& shape, bool needed = true) {
        if (name.empty()) {
            if (needed) wrong = what + " has no name";
            return !needed;
        }
        const auto found = shapes.find(name);
        if (found == shapes.end()) wrong = what + " " + name + " is not among the plan's weights";
        else if (*found->second != shape)
            wrong = what + " " + name + " is " + ShapeText(*found->second) + " and must be " + ShapeText(shape);
        else used.insert(name);
        return wrong.empty();
    };
    const auto finite = [](float value) { return std::isfinite(value); };

    if (plan.caches > plan.ops.size()) return "it has " + std::to_string(plan.caches) + " caches for " + std::to_string(plan.ops.size()) + " operations";
    std::vector<size_t> widths;
    widths.reserve(plan.ops.size());
    std::vector<bool> cache_used(plan.caches, false);
    size_t longest = 0;
    for (size_t i = 0; i < plan.ops.size(); ++i) {
        const TextPlanOp& op = plan.ops[i];
        const std::string here = "operation " + std::to_string(i);
        if (op.out != static_cast<int>(i)) return here + " makes value " + std::to_string(op.out);
        if (op.width == 0) return here + " makes a value without width";
        const auto reads = [&](int value) { return value >= 0 && static_cast<size_t>(value) < i; };
        const bool first = op.kind == Kind::Tokens;
        if (first != (i == 0)) return i == 0 ? "it does not start with the token table" : here + " is a second token table";
        if (!first && !reads(op.a)) return here + " reads value " + std::to_string(op.a);
        const bool two = op.kind == Kind::Add || op.kind == Kind::Multiply;
        if (two ? !reads(op.b) : op.b != -1) return here + " reads a second value " + std::to_string(op.b);
        // A name or a zero row on an operation that does not read it would be a weight used by nothing
        const bool names_weight = first || op.kind == Kind::AddPositionRows || op.kind == Kind::AddRow || op.kind == Kind::Norm ||
                                  op.kind == Kind::Linear;
        if ((!names_weight && !op.weight.empty()) || (op.kind != Kind::Norm && op.kind != Kind::Linear && !op.bias.empty()))
            return here + " names a weight it does not use";
        if (first ? op.zero_row < -1 || (op.zero_row >= 0 && static_cast<size_t>(op.zero_row) >= op.rows) : op.zero_row != -1)
            return here + " gives zeros for token " + std::to_string(op.zero_row);
        const size_t in = first ? 0 : widths[static_cast<size_t>(op.a)];
        const bool same_width = !first && op.kind != Kind::Linear;
        if (same_width && in != op.width)
            return here + " makes " + std::to_string(op.width) + " numbers from " + std::to_string(in);
        switch (op.kind) {
            case Kind::Tokens:
                if (op.a != -1) return here + " reads a value";
                if (op.rows != plan.vocabulary) return here + " has " + std::to_string(op.rows) + " rows for a vocabulary of " + std::to_string(plan.vocabulary);
                if (!is(here + ": the token table", op.weight, {op.rows, op.width})) return wrong;
                break;
            case Kind::AddPositionRows:
            case Kind::AddSinePositions:
                if (op.rows == 0) return here + " has no position";
                if (op.rows > (std::numeric_limits<size_t>::max)() / op.width)
                    return here + " has more positions than a size can count numbers for";
                longest = longest == 0 ? op.rows : (std::min)(longest, op.rows);
                if (op.kind == Kind::AddPositionRows && !is(here + ": the position table", op.weight, {op.rows, op.width})) return wrong;
                break;
            case Kind::AddRow: {
                const auto found = shapes.find(op.weight);
                if (found == shapes.end() || found->second->size() != 2 || op.rows >= found->second->front())
                    return here + " adds row " + std::to_string(op.rows) + " of a table that does not have it";
                if (!is(here + ": the row table", op.weight, {found->second->front(), op.width})) return wrong;
                break;
            }
            case Kind::Norm:
                if (!finite(op.eps) || op.eps <= 0.0f) return here + " normalises with eps " + Number(op.eps);
                if (!is(here + ": the gain", op.weight, {op.width}, false) || !is(here + ": the shift", op.bias, {op.width}, false)) return wrong;
                break;
            case Kind::Linear:
                if (!is(here + ": the weight", op.weight, {op.width, in}) || !is(here + ": the bias", op.bias, {op.width}, false)) return wrong;
                break;
            case Kind::Activation:
                if (TextPlanActivationName(op.activation) == nullptr) return here + " has an activation this program does not know";
                if (!finite(op.alpha)) return here + " has an activation number that is not finite";
                break;
            case Kind::Add:
            case Kind::Multiply:
                if (widths[static_cast<size_t>(op.b)] != op.width) return here + " joins values of two widths";
                break;
            case Kind::Attention: {
                const TextPlanAttention& attention = op.attention;
                if (attention.heads == 0 || attention.kv_heads == 0 || attention.head_width == 0 || op.width % attention.heads != 0 ||
                    op.width / attention.heads != attention.head_width || attention.heads % attention.kv_heads != 0)
                    return here + ": " + std::to_string(attention.heads) + " heads of " + std::to_string(attention.head_width) + " with " +
                           std::to_string(attention.kv_heads) + " key heads do not fit a width of " + std::to_string(op.width);
                const size_t kv_width = attention.kv_heads * attention.head_width;
                const bool biased = !attention.q_bias.empty() || !attention.k_bias.empty() || !attention.v_bias.empty() ||
                                    !attention.out_bias.empty();
                if (!is(here + ": the query weight", attention.q_weight, {op.width, op.width}) ||
                    !is(here + ": the key weight", attention.k_weight, {kv_width, op.width}) ||
                    !is(here + ": the value weight", attention.v_weight, {kv_width, op.width}) ||
                    !is(here + ": the output weight", attention.out_weight, {op.width, op.width}) ||
                    !is(here + ": the query bias", attention.q_bias, {op.width}, biased) ||
                    !is(here + ": the key bias", attention.k_bias, {kv_width}, biased) ||
                    !is(here + ": the value bias", attention.v_bias, {kv_width}, biased) ||
                    !is(here + ": the output bias", attention.out_bias, {op.width}, biased))
                    return wrong;
                if (!finite(attention.scale) || attention.scale <= 0.0f) return here + " has the scale " + Number(attention.scale);
                const bool gains = !attention.q_gain.empty() || !attention.k_gain.empty();
                if (!is(here + ": the query gain", attention.q_gain, {attention.head_width}, gains) ||
                    !is(here + ": the key gain", attention.k_gain, {attention.head_width}, gains))
                    return wrong;
                if (gains && (!finite(attention.gain_eps) || attention.gain_eps <= 0.0f)) return here + " has gains with eps " + Number(attention.gain_eps);
                if (attention.rotary_width % 2 != 0 || attention.rotary_width > attention.head_width)
                    return here + " turns " + std::to_string(attention.rotary_width) + " numbers of a head of " + std::to_string(attention.head_width);
                if (attention.rotary_width > 0 && (!finite(attention.rotary_base) || attention.rotary_base <= 1.0f))
                    return here + " has the rotary base " + Number(attention.rotary_base);
                if (!finite(attention.soft_cap) || attention.soft_cap < 0.0f) return here + " has the soft cap " + Number(attention.soft_cap);
                if (!attention.distance_slopes.empty() && attention.distance_slopes.size() != attention.heads)
                    return here + " has " + std::to_string(attention.distance_slopes.size()) + " distance slopes for " + std::to_string(attention.heads) + " heads";
                if (!std::all_of(attention.distance_slopes.begin(), attention.distance_slopes.end(), finite))
                    return here + " has a distance slope that is not finite";
                if (attention.cache >= plan.caches || cache_used[attention.cache])
                    return here + " uses cache " + std::to_string(attention.cache) + ", which is not there or is another attention's";
                cache_used[attention.cache] = true;
                break;
            }
            default:
                return here + " is of a kind this program does not know";
        }
        widths.push_back(op.width);
    }
    if (std::find(cache_used.begin(), cache_used.end(), false) != cache_used.end()) return "it has a cache no attention uses";
    if (plan.scores < 0 || static_cast<size_t>(plan.scores) >= plan.ops.size()) return "its scores are value " + std::to_string(plan.scores);
    if (widths[static_cast<size_t>(plan.scores)] != plan.score_width)
        return "its scores are " + std::to_string(widths[static_cast<size_t>(plan.scores)]) + " wide, not " + std::to_string(plan.score_width);
    if (plan.longest_text != longest) return "its longest text is " + std::to_string(plan.longest_text) + ", and its position tables reach " + std::to_string(longest);
    if (used.size() != plan.weights.size()) return "it lists a weight no operation uses";
    return {};
}

TextPlanMade MakeTextPlan(const SequentialModel& model) {
    TextPlanMade made;
    try {
        made.plan = Maker(model).Make();
        made.made = true;
    } catch (const Refused& refused) {
        made.reason = refused.reason;
    }
    return made;
}

}  // namespace cyxwiz
