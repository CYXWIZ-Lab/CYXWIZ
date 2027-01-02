#include "cyxwiz/layers/transformer.h"
#include <cyxwiz/attention_dimensions.h>
#include <cyxwiz/neural_provider.h>
#include "cyxwiz/activations/relu.h"
#include "../arrayfire_backend_utils.h"
#include "attention_mask.h"

#include <arrayfire.h>

#include <algorithm>
#include <cmath>
#include <map>
#include <memory>
#include <limits>
#include <stdexcept>
#include <string>

#ifdef max
#undef max
#endif
#ifdef min
#undef min
#endif

namespace cyxwiz {

bool TransformerFfnActivationFromName(const std::string& name, ActivationType& out) {
    static const std::map<std::string, ActivationType> names = {
        {"relu", ActivationType::ReLU}, {"gelu", ActivationType::GELU},
        {"gelu_exact", ActivationType::GELUExact}, {"silu", ActivationType::SiLU},
        {"mish", ActivationType::Mish}, {"elu", ActivationType::ELU},
        {"selu", ActivationType::SELU}, {"leaky_relu", ActivationType::LeakyReLU},
        {"sigmoid", ActivationType::Sigmoid}, {"tanh", ActivationType::Tanh},
        {"hardswish", ActivationType::Hardswish}, {"squared_relu", ActivationType::SquaredReLU}};
    const auto it = names.find(name);
    if (it == names.end()) return false;
    out = it->second;
    return true;
}

bool TransformerStepSignalFromName(const std::string& name, TransformerStepSignal& out) {
    if (name == "none") { out = TransformerStepSignal::None; return true; }
    if (name == "step_embedding") { out = TransformerStepSignal::StepEmbedding; return true; }
    if (name == "input_injection") { out = TransformerStepSignal::InputInjection; return true; }
    return false;
}

const char* TransformerStepSignalName(TransformerStepSignal signal) {
    switch (signal) {
        case TransformerStepSignal::StepEmbedding: return "step_embedding";
        case TransformerStepSignal::InputInjection: return "input_injection";
        case TransformerStepSignal::None: break;
    }
    return "none";
}

namespace {

// Gradient entries of a layer's GetParameters map: "grad_x" or "prefix.grad_x".
bool IsGradientKey(const std::string& key) {
    return key.rfind("grad_", 0) == 0 || key.find(".grad_") != std::string::npos;
}

void ValidateTransformerSequence(const Tensor& input, int width, int feedforward) {
    const auto& shape = input.Shape();
    if (input.GetDataType() != DataType::Float32 || shape.size() != 3 ||
        shape[0] == 0 || shape[1] == 0 || shape[2] != static_cast<size_t>(width)) {
        throw std::invalid_argument("Transformer expects nonempty Float32 [batch, seq_len, d_model]");
    }
    attention_dimensions::Elements({shape[0], shape[1], shape[2]}, "Transformer input");
    attention_dimensions::Elements({shape[0], shape[1], static_cast<size_t>(feedforward)}, "Transformer FFN");
}

// Check a complete update before any sub-layer changes. GetParameters()
// would also copy the old weights and gradients just to obtain their shapes.
void ValidateBlockWeights(const std::map<std::string, Tensor>& params, size_t width, size_t heads,
                          size_t kv_heads, size_t hidden, bool gated, bool bias, bool cross,
                          std::map<std::string, Tensor>* shared = nullptr) {
    const size_t head_width = width / heads;
    const size_t kv_width = head_width * kv_heads;
    const auto check = [&](const std::string& name, std::initializer_list<size_t> dims) {
        const auto it = params.find(name);
        if (it == params.end()) return;
        if (it->second.GetDataType() != DataType::Float32 ||
            it->second.Shape() != std::vector<size_t>(dims))
            throw std::invalid_argument("Transformer invalid Float32 shape or type for " + name);
        // Upload each host-loaded weight just once for all loop passes.
        if (shared) shared->emplace(name, Tensor::FromSemanticArray(it->second.GetSemanticArray(), it->second.Shape()));
    };
    const auto attention = [&](const std::string& prefix, size_t kv) {
        for (const char letter : {'q', 'k', 'v', 'o'}) {
            const size_t rows = letter == 'k' || letter == 'v' ? kv : width;
            check(prefix + "W_" + letter, {rows, width});
            check(prefix + "b_" + letter, {rows});
        }
    };
    attention("self_attn.", kv_width);
    check("self_attn.q_norm_gamma", {head_width});
    check("self_attn.k_norm_gamma", {head_width});
    if (cross) attention("cross_attn.", width);
    for (const std::string prefix : {"norm1.", "norm2.", "norm3.", "post_attn_norm.", "post_ffn_norm."}) {
        if (!cross && prefix == "norm3.") continue;
        check(prefix + "gamma", {width});
        check(prefix + "beta", {width});
    }
    const auto dense = [&](const std::string& prefix, size_t rows, size_t cols) {
        check(prefix + "weights", {rows, cols});
        if (!bias && params.count(prefix + "bias"))
            throw std::invalid_argument("Transformer bias supplied to a bias-free layer");
        check(prefix + "bias", {rows});
    };
    dense("linear1.", hidden, width);
    dense("linear2.", width, hidden);
    if (gated) dense("ffn_gate.", hidden, width);
}

Tensor FlattenTransformerSequenceForDense(const Tensor& input) {
    const auto& shape = input.Shape();
    if (shape.size() != 3) {
        return input;
    }
    return input.Reshape({input.NumElements() / shape[2], shape[2]});
}

Tensor RestoreTransformerSequenceFromDense(const Tensor& input,
                                           size_t batch,
                                           size_t seq_len) {
    const auto& shape = input.Shape();
    if (shape.size() != 2) {
        return input;
    }
    return input.Reshape({batch, seq_len, shape[1]});
}

Tensor AddSameShape(const Tensor& lhs, const Tensor& rhs) {
    if (lhs.GetDataType() != DataType::Float32 ||
        rhs.GetDataType() != DataType::Float32 ||
        lhs.Shape() != rhs.Shape()) {
        throw std::runtime_error("Transformer residual backward shape mismatch");
    }

    return lhs + rhs;
}

void ReleaseNorm(Layer* norm) {
    if (auto* layer_norm = dynamic_cast<LayerNormLayer*>(norm)) layer_norm->ReleaseGradients();
    if (auto* rms_norm = dynamic_cast<RMSNormLayer*>(norm)) rms_norm->ReleaseGradients();
}

} // namespace

TransformerEncoderLayer::TransformerEncoderLayer(int d_model, int nhead,
                                                   int dim_feedforward, float dropout,
                                                   bool norm_first)
    : TransformerEncoderLayer(d_model, nhead, dim_feedforward, dropout, norm_first, 0.0f) {}

TransformerEncoderLayer::TransformerEncoderLayer(int d_model, int nhead,
    int dim_feedforward, float dropout, bool norm_first, float ffn_dropout)
    : d_model_(d_model), nhead_(nhead), dim_feedforward_(dim_feedforward),
      dropout_(dropout), norm_first_(norm_first) {
    if (dim_feedforward <= 0) {
        throw std::invalid_argument("Transformer dim_feedforward must be positive");
    }
    if (!std::isfinite(ffn_dropout) || ffn_dropout < 0.0f || ffn_dropout >= 1.0f) {
        throw std::invalid_argument("Transformer ffn_dropout must be finite and in [0,1)");
    }
    ffn_dropout_ = std::make_unique<DropoutLayer>(ffn_dropout);

    self_attn_ = std::make_unique<MultiHeadAttentionLayer>(d_model, nhead, dropout);
    // Unmasked bidirectional attention can use the fused provider. Explicit
    // source masks still select the additive-mask ArrayFire implementation.
    self_attn_->DeclareStandardMask(false, 0);
    norm1_ = std::make_unique<LayerNormLayer>(std::vector<int>{d_model});
    norm2_ = std::make_unique<LayerNormLayer>(std::vector<int>{d_model});
    linear1_ = std::make_unique<DenseLayer>(d_model, dim_feedforward);
    linear2_ = std::make_unique<DenseLayer>(dim_feedforward, d_model);
    dropout1_ = std::make_unique<DropoutLayer>(dropout);
    dropout2_ = std::make_unique<DropoutLayer>(dropout);
}

Tensor TransformerEncoderLayer::Forward(const Tensor& input) {
    return Forward(input, nullptr);
}

Tensor TransformerEncoderLayer::Forward(const Tensor& input, const Tensor* src_mask) try {
    ValidateTransformerSequence(input, d_model_, dim_feedforward_);

    if (norm_first_) {
        // Pre-LN: x + attn(norm(x))
        Tensor normed = norm1_->Forward(input);
        Tensor attn_out = self_attn_->Forward(normed, normed, normed, src_mask);
        attn_out = dropout1_->Forward(attn_out);

        // Add residual
        const auto& shape = input.Shape();
        Tensor x = AddSameShape(input, attn_out);

        // FFN
        Tensor normed2 = norm2_->Forward(x);
        Tensor ffn_out = linear1_->Forward(
            FlattenTransformerSequenceForDense(normed2));

        // ReLU activation
        ffn_out = ReLU().Forward(ffn_out);
        cached_ffn_mid_ = ffn_out;
        ffn_out = ffn_dropout_->Forward(ffn_out);

        ffn_out = linear2_->Forward(ffn_out);
        ffn_out = RestoreTransformerSequenceFromDense(ffn_out, shape[0], shape[1]);
        ffn_out = dropout2_->Forward(ffn_out);

        // Add residual
        Tensor result = AddSameShape(x, ffn_out);

        return result;
    } else {
        // Post-LN: norm(x + attn(x))
        Tensor attn_out = self_attn_->Forward(input, input, input, src_mask);
        attn_out = dropout1_->Forward(attn_out);

        // Add residual and norm
        const auto& shape = input.Shape();
        Tensor x = AddSameShape(input, attn_out);

        x = norm1_->Forward(x);

        // FFN
        Tensor ffn_out = linear1_->Forward(
            FlattenTransformerSequenceForDense(x));

        // ReLU activation
        ffn_out = ReLU().Forward(ffn_out);
        cached_ffn_mid_ = ffn_out;
        ffn_out = ffn_dropout_->Forward(ffn_out);

        ffn_out = linear2_->Forward(ffn_out);
        ffn_out = RestoreTransformerSequenceFromDense(ffn_out, shape[0], shape[1]);
        ffn_out = dropout2_->Forward(ffn_out);

        // Add residual and norm
        Tensor result = AddSameShape(x, ffn_out);

        return norm2_->Forward(result);
    }
} catch (...) {
    cached_ffn_mid_ = Tensor();
    throw;
}

Tensor TransformerEncoderLayer::Backward(const Tensor& grad_output) {
    if (cached_ffn_mid_.Shape().empty()) {
        throw std::logic_error("TransformerEncoderLayer backward requires a successful full forward");
    }
    Tensor grad = grad_output;

    if (!norm_first_) {
        grad = norm2_->Backward(grad);
    }

    Tensor grad_ffn = dropout2_->Backward(grad);
    const auto& grad_shape = grad_output.Shape();
    if (grad_shape.size() == 3) {
        grad_ffn = FlattenTransformerSequenceForDense(grad_ffn);
    }
    grad_ffn = linear2_->Backward(grad_ffn);
    grad_ffn = ffn_dropout_->Backward(grad_ffn);

    grad_ffn = ReLU().Backward(grad_ffn, cached_ffn_mid_);

    grad_ffn = linear1_->Backward(grad_ffn);
    if (grad_shape.size() == 3) {
        grad_ffn = RestoreTransformerSequenceFromDense(
            grad_ffn, grad_shape[0], grad_shape[1]);
    }

    if (norm_first_) {
        grad_ffn = norm2_->Backward(grad_ffn);
    }

    Tensor grad_after_ffn_residual = AddSameShape(grad, grad_ffn);
    Tensor grad_before_attn_residual = grad_after_ffn_residual;
    if (!norm_first_) {
        grad_before_attn_residual = norm1_->Backward(grad_after_ffn_residual);
    }

    Tensor grad_attn = dropout1_->Backward(grad_before_attn_residual);
    grad_attn = self_attn_->Backward(grad_attn);
    if (norm_first_) {
        grad_attn = norm1_->Backward(grad_attn);
    }

    return AddSameShape(grad_before_attn_residual, grad_attn);
}

std::map<std::string, Tensor> TransformerEncoderLayer::GetParameters() {
    std::map<std::string, Tensor> params;
    const auto append = [&](const char* prefix, Layer& layer) {
        for (auto& [key, value] : layer.GetParameters())
            params.emplace(prefix + key, std::move(value));
    };
    append("self_attn.", *self_attn_);
    append("norm1.", *norm1_);
    append("norm2.", *norm2_);
    append("linear1.", *linear1_);
    append("linear2.", *linear2_);
    return params;
}

void TransformerEncoderLayer::ReleaseGradients() {
    self_attn_->ReleaseGradients();
    norm1_->ReleaseGradients();
    norm2_->ReleaseGradients();
    linear1_->ReleaseGradients();
    linear2_->ReleaseGradients();
}

void TransformerEncoderLayer::SetParameters(const std::map<std::string, Tensor>& params) {
    ValidateBlockWeights(params, d_model_, nhead_, nhead_, dim_feedforward_, false, true, false);
    std::map<std::string, Tensor> attn_params, norm1_params, norm2_params;
    std::map<std::string, Tensor> linear1_params, linear2_params;

    for (const auto& [key, val] : params) {
        if (key.find("self_attn.") == 0) {
            attn_params[key.substr(10)] = val;
        } else if (key.find("norm1.") == 0) {
            norm1_params[key.substr(6)] = val;
        } else if (key.find("norm2.") == 0) {
            norm2_params[key.substr(6)] = val;
        } else if (key.find("linear1.") == 0) {
            linear1_params[key.substr(8)] = val;
        } else if (key.find("linear2.") == 0) {
            linear2_params[key.substr(8)] = val;
        }
    }

    self_attn_->SetParameters(attn_params);
    norm1_->SetParameters(norm1_params);
    norm2_->SetParameters(norm2_params);
    linear1_->SetParameters(linear1_params);
    linear2_->SetParameters(linear2_params);
}

void TransformerEncoderLayer::SetTraining(bool training) {
    training_ = training;
    self_attn_->SetTraining(training);
    norm1_->SetTraining(training);
    norm2_->SetTraining(training);
    linear1_->SetTraining(training);
    linear2_->SetTraining(training);
    ffn_dropout_->SetTraining(training);
    dropout1_->SetTraining(training);
    dropout2_->SetTraining(training);
}

// ============================================================================
// TransformerDecoderLayer Implementation
// ============================================================================

TransformerDecoderLayer::TransformerDecoderLayer(int d_model, int nhead,
                                                   int dim_feedforward, float dropout,
                                                   bool norm_first)
    : TransformerDecoderLayer(d_model, nhead, dim_feedforward, dropout, norm_first, 0.0f) {}

TransformerDecoderLayer::TransformerDecoderLayer(int d_model, int nhead,
    int dim_feedforward, float dropout, bool norm_first, float ffn_dropout)
    : TransformerDecoderLayer(d_model, nhead, dim_feedforward, dropout, norm_first,
                              ffn_dropout, TransformerBlockOptions{}) {}

std::unique_ptr<Layer> TransformerDecoderLayer::MakeNorm() const {
    if (options_.norm_type == TransformerNormType::RMSNorm) {
        return std::make_unique<RMSNormLayer>(d_model_, options_.norm_eps);
    }
    return std::make_unique<LayerNormLayer>(std::vector<int>{d_model_}, options_.norm_eps);
}

TransformerDecoderLayer::TransformerDecoderLayer(int d_model, int nhead,
    int dim_feedforward, float dropout, bool norm_first, float ffn_dropout,
    const TransformerBlockOptions& options)
    : d_model_(d_model), nhead_(nhead), dim_feedforward_(dim_feedforward),
      dropout_(dropout), norm_first_(norm_first), options_(options) {
    if (!std::isfinite(options_.norm_eps) || options_.norm_eps <= 0.0f) {
        throw std::invalid_argument("Transformer norm_eps must be finite and positive");
    }
    switch (options_.ffn_activation) {
        case ActivationType::ReLU: case ActivationType::GELU: case ActivationType::Swish:
        case ActivationType::SiLU: case ActivationType::Mish: case ActivationType::ELU:
        case ActivationType::SELU: case ActivationType::LeakyReLU: case ActivationType::Sigmoid:
        case ActivationType::Tanh: case ActivationType::Hardswish:
        case ActivationType::SquaredReLU: case ActivationType::GELUExact:
            break;
        default:
            throw std::invalid_argument(
                "Transformer ffn_activation must be an elementwise activation without learned parameters");
    }
    if (dim_feedforward <= 0) {
        throw std::invalid_argument("Transformer dim_feedforward must be positive");
    }
    if (!std::isfinite(ffn_dropout) || ffn_dropout < 0.0f || ffn_dropout >= 1.0f) {
        throw std::invalid_argument("Transformer ffn_dropout must be finite and in [0,1)");
    }
    ffn_dropout_ = std::make_unique<DropoutLayer>(ffn_dropout);

    const bool pre_norm_only = options_.block_layout == TransformerBlockLayout::Parallel || options_.sandwich_norm;
    if (pre_norm_only && !norm_first) {
        throw std::invalid_argument("Transformer block_layout=parallel and sandwich_norm need norm_first (pre-norm)");
    }
    if (options_.block_layout == TransformerBlockLayout::Parallel && options_.sandwich_norm) {
        throw std::invalid_argument("Transformer block_layout=parallel cannot be combined with sandwich_norm");
    }
    if (!std::isfinite(options_.residual_init_scale) || options_.residual_init_scale <= 0.0f) {
        throw std::invalid_argument("Transformer residual_init_scale must be finite and positive");
    }
    if (options_.sliding_window < 0) {
        throw std::invalid_argument("Transformer sliding_window must be >= 0 (0 disables)");
    }
    if (options_.repeat < 1 || options_.repeat > kTransformerMaxRepeat) {
        throw std::invalid_argument("Transformer repeat must be in [1, " +
                                    std::to_string(kTransformerMaxRepeat) + "]");
    }
    if (options_.repeat == 1 && options_.step_signal != TransformerStepSignal::None) {
        throw std::invalid_argument("Transformer step_signal needs repeat > 1");
    }
    if (options_.num_kv_heads < 0) throw std::invalid_argument("Transformer num_kv_heads must be nonnegative");
    const int kv_heads = options_.num_kv_heads > 0 ? options_.num_kv_heads : nhead;
    self_attn_ = std::make_unique<MultiHeadAttentionLayer>(d_model, nhead, dropout, options_.attention_bias, kv_heads);
    cross_attn_ = std::make_unique<MultiHeadAttentionLayer>(d_model, nhead, dropout, options_.attention_bias);
    // Position and score options apply to self-attention only.
    if (options_.position_encoding == TransformerPositionEncoding::Rope) {
        self_attn_->SetRotaryEmbedding(true, options_.rope_base, options_.rope_fraction);
    } else if (options_.position_encoding == TransformerPositionEncoding::Alibi) {
        self_attn_->SetAlibi(true);
    }
    if (options_.qk_norm) {
        self_attn_->SetQKNorm(true, options_.norm_eps);
    }
    self_attn_->SetLogitSoftcap(options_.attn_logit_softcap);
    // Declare the standard causal window for fused and ArrayFire attention.
    self_attn_->DeclareStandardMask(true, options_.sliding_window);
    norm1_ = MakeNorm();
    norm2_ = MakeNorm();
    norm3_ = MakeNorm();
    // Construction order (and therefore weight initialization order) of the
    // classic layers is unchanged; the gate projection is created last.
    linear1_ = std::make_unique<DenseLayer>(d_model, dim_feedforward, options_.ffn_bias);
    linear2_ = std::make_unique<DenseLayer>(dim_feedforward, d_model, options_.ffn_bias);
    if (options_.ffn_type == TransformerFeedForwardType::Gated) {
        ffn_gate_ = std::make_unique<DenseLayer>(d_model, dim_feedforward, options_.ffn_bias);
    }
    if (options_.ffn_type == TransformerFeedForwardType::Gated ||
        options_.ffn_activation != ActivationType::ReLU) {
        // ELU uses the standard alpha=1 (the factory default 0.01 is LeakyReLU's).
        ffn_activation_ = options_.ffn_activation == ActivationType::ELU
            ? std::make_unique<ELUActivation>(1.0f)
            : CreateActivation(options_.ffn_activation);
    }
    dropout1_ = std::make_unique<DropoutLayer>(dropout);
    dropout2_ = std::make_unique<DropoutLayer>(dropout);
    dropout3_ = std::make_unique<DropoutLayer>(dropout);
    if (options_.sandwich_norm) {
        post_attn_norm_ = MakeNorm();
        post_ffn_norm_ = MakeNorm();
    }
    if (options_.residual_init_scale != 1.0f) {
        // Scale after construction so the random stream (and therefore every
        // other initial weight) is the same as without the option.
        auto attn = self_attn_->GetParameters();
        self_attn_->SetParameters({{"W_o", attn.at("W_o") * options_.residual_init_scale}});
        auto down = linear2_->GetParameters();
        linear2_->SetParameters({{"weights", down.at("weights") * options_.residual_init_scale}});
    }
    if (options_.repeat > 1) {
        // Built after every weight of the first pass, so a repeat-1 block's
        // random stream is unchanged. The replicas then take this block's
        // weights, so their own random draws are discarded.
        TransformerBlockOptions one_pass = options_;
        one_pass.repeat = 1;
        one_pass.step_signal = TransformerStepSignal::None;
        // Tie one replica at a time. Preserve the seeded construction order,
        // but never retain all the disposable initial weights and gradients.
        auto weights = GetBlockParameters();
        for (auto it = weights.begin(); it != weights.end();) {
            if (IsGradientKey(it->first) || it->first.rfind("cross_attn.", 0) == 0 ||
                it->first.rfind("norm3.", 0) == 0)
                it = weights.erase(it);
            else
                ++it;
        }
        replicas_.reserve(static_cast<size_t>(options_.repeat - 1));
        for (int pass = 1; pass < options_.repeat; ++pass) {
            auto replica = std::make_unique<TransformerDecoderLayer>(
                d_model, nhead, dim_feedforward, dropout, norm_first, ffn_dropout, one_pass);
            replica->DisableCrossAttention();
            replica->ReleaseBlockGradients();
            replica->SetBlockParameters(weights);
            replicas_.push_back(std::move(replica));
        }
        if (options_.step_signal == TransformerStepSignal::StepEmbedding) {
            const std::vector<size_t> shape{static_cast<size_t>(options_.repeat),
                                            static_cast<size_t>(d_model)};
            step_embedding_ = Tensor::Zeros(shape);
            grad_step_embedding_ = Tensor::Zeros(shape);
        }
    }
}

void TransformerDecoderLayer::PushToReplicas(const std::map<std::string, Tensor>& weights) {
    for (auto& replica : replicas_) replica->SetBlockParameters(weights);
}

Tensor TransformerDecoderLayer::AddStepSignal(const Tensor& x, const Tensor& block_input, size_t pass) {
    switch (options_.step_signal) {
        case TransformerStepSignal::InputInjection:
            return pass == 0 ? x : AddSameShape(x, block_input);
        case TransformerStepSignal::StepEmbedding: {
            const auto& shape = x.Shape();
            try {
                const double row = static_cast<double>(pass);
                const af::array step = step_embedding_.GetSemanticArray()(af::seq(row, row), af::span);
                const af::array out = x.GetSemanticArray() +
                    af::tile(af::moddims(step, af::dim4(1, 1, static_cast<dim_t>(d_model_))),
                             af::dim4(static_cast<dim_t>(shape[0]), static_cast<dim_t>(shape[1])));
                out.eval();
                return Tensor::FromSemanticArray(out, shape);
            } catch (const af::exception& e) {
                throw std::runtime_error(std::string("TransformerDecoderLayer step embedding failed on the ArrayFire device: ") + e.what());
            }
        }
        case TransformerStepSignal::None:
            break;
    }
    return x;
}

Tensor TransformerDecoderLayer::SequenceFeedForward(const Tensor& input) {
    const auto& shape = input.Shape();
    Tensor out = FeedForward(FlattenTransformerSequenceForDense(input));
    return dropout3_->Forward(RestoreTransformerSequenceFromDense(out, shape[0], shape[1]));
}

Tensor TransformerDecoderLayer::SequenceFeedForwardBackward(const Tensor& grad) {
    const auto& shape = grad.Shape();
    Tensor g = FeedForwardBackward(FlattenTransformerSequenceForDense(dropout3_->Backward(grad)));
    return RestoreTransformerSequenceFromDense(g, shape[0], shape[1]);
}

// Pre-norm variants beyond the sequential block (decoder-only path):
//   parallel: y = x + attn(n1(x)) + ffn(n1(x))
//   sandwich: h = x + pn_a(attn(n1(x))),  y = h + pn_f(ffn(n2(h)))
Tensor TransformerDecoderLayer::ForwardModernPreNorm(const Tensor& input, const Tensor& mask) {
    const Tensor* explicit_mask = mask.Shape().empty() ? nullptr : &mask;
    if (options_.block_layout == TransformerBlockLayout::Parallel) {
        Tensor normed = norm1_->Forward(input);
        Tensor attn = dropout1_->Forward(self_attn_->Forward(normed, normed, normed, explicit_mask));
        Tensor ffn = SequenceFeedForward(normed);
        Tensor result = AddSameShape(AddSameShape(input, attn), ffn);
        return result;
    }
    Tensor normed = norm1_->Forward(input);
    Tensor attn = self_attn_->Forward(normed, normed, normed, explicit_mask);
    attn = dropout1_->Forward(post_attn_norm_->Forward(attn));
    Tensor x = AddSameShape(input, attn);
    const auto& shape = x.Shape();
    Tensor ffn = FeedForward(FlattenTransformerSequenceForDense(norm2_->Forward(x)));
    ffn = RestoreTransformerSequenceFromDense(ffn, shape[0], shape[1]);
    ffn = dropout3_->Forward(post_ffn_norm_->Forward(ffn));
    return AddSameShape(x, ffn);
}

Tensor TransformerDecoderLayer::BackwardModernPreNorm(const Tensor& grad_output) {
    if (options_.block_layout == TransformerBlockLayout::Parallel) {
        Tensor grad_attn = self_attn_->Backward(dropout1_->Backward(grad_output));
        Tensor grad_ffn = SequenceFeedForwardBackward(grad_output);
        Tensor grad_normed = norm1_->Backward(AddSameShape(grad_attn, grad_ffn));
        return AddSameShape(grad_output, grad_normed);
    }
    const auto& shape = grad_output.Shape();
    Tensor grad_ffn = post_ffn_norm_->Backward(dropout3_->Backward(grad_output));
    grad_ffn = FeedForwardBackward(FlattenTransformerSequenceForDense(grad_ffn));
    grad_ffn = norm2_->Backward(RestoreTransformerSequenceFromDense(grad_ffn, shape[0], shape[1]));
    Tensor grad_x = AddSameShape(grad_output, grad_ffn);
    Tensor grad_attn = post_attn_norm_->Backward(dropout1_->Backward(grad_x));
    grad_attn = norm1_->Backward(self_attn_->Backward(grad_attn));
    return AddSameShape(grad_x, grad_attn);
}

Tensor TransformerDecoderLayer::FeedForward(const Tensor& flat_input) {
    if (options_.ffn_type == TransformerFeedForwardType::Gated) {
        Tensor up = linear1_->Forward(flat_input);
        Tensor gate = ffn_gate_->Forward(flat_input);
        Tensor gate_act = ffn_activation_->Forward(gate);
        cached_ffn_mid_ = gate;
        cached_ffn_up_ = up;
        cached_ffn_gate_act_ = gate_act;
        Tensor mid = ffn_dropout_->Forward(gate_act * up);
        return linear2_->Forward(mid);
    }
    Tensor mid = linear1_->Forward(flat_input);
    if (ffn_activation_) {
        cached_ffn_mid_ = mid;  // activation input
        mid = ffn_activation_->Forward(mid);
    } else {
        mid = ReLU().Forward(mid);
        cached_ffn_mid_ = mid;  // classic path: ReLU output (legacy cache)
    }
    mid = ffn_dropout_->Forward(mid);
    return linear2_->Forward(mid);
}

Tensor TransformerDecoderLayer::FeedForwardBackward(const Tensor& grad_flat) {
    Tensor grad_mid = linear2_->Backward(grad_flat);
    grad_mid = ffn_dropout_->Backward(grad_mid);
    if (options_.ffn_type == TransformerFeedForwardType::Gated) {
        Tensor grad_up = grad_mid * cached_ffn_gate_act_;
        Tensor grad_gate = ffn_activation_->Backward(grad_mid * cached_ffn_up_, cached_ffn_mid_);
        return AddSameShape(linear1_->Backward(grad_up), ffn_gate_->Backward(grad_gate));
    }
    if (ffn_activation_) {
        grad_mid = ffn_activation_->Backward(grad_mid, cached_ffn_mid_);
    } else {
        grad_mid = ReLU().Backward(grad_mid, cached_ffn_mid_);
    }
    return linear1_->Backward(grad_mid);
}

namespace {
// Every decoder FFN saves its middle activation. An empty middle tensor
// invalidates backward even if the input was rejected before attention ran.
void ClearDecoderActivations(Tensor& mid, Tensor& up, Tensor& gate) {
    mid = Tensor();
    up = Tensor();
    gate = Tensor();
}
} // namespace

Tensor TransformerDecoderLayer::Forward(const Tensor& input) try {
    if (!IsLooped()) return ForwardBlock(input);
    ValidateTransformerSequence(input, d_model_, dim_feedforward_);
    // Borrow the original input, including when it has a current host mirror.
    // Only step embeddings change the first pass's input.
    Tensor x = options_.step_signal == TransformerStepSignal::StepEmbedding
        ? ForwardBlock(AddStepSignal(input, input, 0)) : ForwardBlock(input);
    for (size_t pass = 1; pass <= replicas_.size(); ++pass) {
        auto& replica = *replicas_[pass - 1];
        x = options_.step_signal == TransformerStepSignal::None
            ? replica.Forward(x) : replica.Forward(AddStepSignal(x, input, pass));
    }
    return x;
} catch (...) {
    ClearDecoderActivations(cached_ffn_mid_, cached_ffn_up_, cached_ffn_gate_act_);
    throw;
}

Tensor TransformerDecoderLayer::ForwardBlock(const Tensor& input) {
    // Decoder-only mode: causal self-attention + feed-forward, no encoder memory.
    const auto& shape = input.Shape();
    if (shape.size() != 3) {
        throw std::invalid_argument("TransformerDecoderLayer expects [batch, seq_len, d_model] input");
    }
    ValidateTransformerSequence(input, d_model_, dim_feedforward_);
    cached_has_cross_attention_ = false;

    if (shape[1] > static_cast<size_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("TransformerDecoderLayer sequence exceeds causal-mask size limit");
    }
    // Fused and incremental paths apply their own masks. The ArrayFire
    // fallback constructs exclusions on device from the same declaration.
    self_attn_->DeclareStandardMask(true, options_.sliding_window);

    if (UsesModernPreNormPath()) {
        return ForwardModernPreNorm(input, Tensor{});
    }

    if (norm_first_) {
        Tensor normed;
        {
            ScopedProfileSpan span("Decoder.norm1");
            normed = norm1_->Forward(input);
        }
        Tensor self_attn_out;
        {
            ScopedProfileSpan span("Decoder.attention");
            self_attn_out = self_attn_->Forward(normed, normed, normed, nullptr);
        }
        self_attn_out = dropout1_->Forward(self_attn_out);

        Tensor x = AddSameShape(input, self_attn_out);

        ScopedProfileSpan ffn_span("Decoder.norm2_ffn");
        Tensor normed2 = norm2_->Forward(x);
        Tensor ffn_out = FeedForward(FlattenTransformerSequenceForDense(normed2));

        ffn_out = RestoreTransformerSequenceFromDense(ffn_out, shape[0], shape[1]);
        ffn_out = dropout3_->Forward(ffn_out);

        Tensor result = AddSameShape(x, ffn_out);
        return result;
    }

    Tensor self_attn_out = self_attn_->Forward(input, input, input, nullptr);
    self_attn_out = dropout1_->Forward(self_attn_out);

    Tensor x = AddSameShape(input, self_attn_out);
    x = norm1_->Forward(x);

    Tensor ffn_out = FeedForward(FlattenTransformerSequenceForDense(x));

    ffn_out = RestoreTransformerSequenceFromDense(ffn_out, shape[0], shape[1]);
    ffn_out = dropout3_->Forward(ffn_out);

    Tensor result = AddSameShape(x, ffn_out);

    return norm2_->Forward(result);
}

Tensor TransformerDecoderLayer::Forward(const Tensor& tgt, const Tensor& memory,
                                         const Tensor* tgt_mask, const Tensor* memory_mask) try {
    ValidateTransformerSequence(tgt, d_model_, dim_feedforward_);
    ValidateTransformerSequence(memory, d_model_, d_model_);
    if (!cross_attn_) {
        throw std::logic_error(
            "TransformerDecoderLayer cross-attention was disabled (decoder-only block)");
    }
    if (IsLooped()) {
        throw std::invalid_argument(
            "TransformerDecoderLayer repeat > 1 supports the decoder-only path only");
    }
    if (UsesModernPreNormPath()) {
        throw std::invalid_argument(
            "TransformerDecoderLayer block_layout=parallel and sandwich_norm support the decoder-only path only");
    }
    // Unlike decoder-only mode, an absent target mask means bidirectional
    // attention. Each explicit additive mask needs the ArrayFire path only
    // for its own attention block.
    if (tgt_mask) self_attn_->ClearStandardMaskDeclaration();
    else self_attn_->DeclareStandardMask(false);
    if (memory_mask) cross_attn_->ClearStandardMaskDeclaration();
    else cross_attn_->DeclareStandardMask(false);
    cached_has_cross_attention_ = true;

    const auto& shape = tgt.Shape();

    if (norm_first_) {
        // Pre-LN decoder

        // Self-attention
        Tensor normed = norm1_->Forward(tgt);
        Tensor self_attn_out = self_attn_->Forward(normed, normed, normed, tgt_mask);
        self_attn_out = dropout1_->Forward(self_attn_out);

        // Residual
        Tensor x = AddSameShape(tgt, self_attn_out);

        // Cross-attention
        Tensor normed2 = norm2_->Forward(x);
        Tensor cross_attn_out = cross_attn_->Forward(normed2, memory, memory, memory_mask);
        cross_attn_out = dropout2_->Forward(cross_attn_out);

        // Residual
        Tensor x2 = AddSameShape(x, cross_attn_out);

        // FFN
        Tensor normed3 = norm3_->Forward(x2);
        Tensor ffn_out = FeedForward(FlattenTransformerSequenceForDense(normed3));

        ffn_out = RestoreTransformerSequenceFromDense(ffn_out, shape[0], shape[1]);
        ffn_out = dropout3_->Forward(ffn_out);

        // Residual
        Tensor result = AddSameShape(x2, ffn_out);

        return result;
    } else {
        // Post-LN decoder

        // Self-attention
        Tensor self_attn_out = self_attn_->Forward(tgt, tgt, tgt, tgt_mask);
        self_attn_out = dropout1_->Forward(self_attn_out);

        // Residual + norm
        Tensor x = AddSameShape(tgt, self_attn_out);
        x = norm1_->Forward(x);

        // Cross-attention
        Tensor cross_attn_out = cross_attn_->Forward(x, memory, memory, memory_mask);
        cross_attn_out = dropout2_->Forward(cross_attn_out);

        // Residual + norm
        Tensor x2 = AddSameShape(x, cross_attn_out);
        x2 = norm2_->Forward(x2);

        // FFN
        Tensor ffn_out = FeedForward(FlattenTransformerSequenceForDense(x2));

        ffn_out = RestoreTransformerSequenceFromDense(ffn_out, shape[0], shape[1]);
        ffn_out = dropout3_->Forward(ffn_out);

        // Residual + norm
        Tensor result = AddSameShape(x2, ffn_out);

        return norm3_->Forward(result);
    }
} catch (...) {
    ClearDecoderActivations(cached_ffn_mid_, cached_ffn_up_, cached_ffn_gate_act_);
    throw;
}

Tensor TransformerDecoderLayer::Backward(const Tensor& grad_output) {
    if (cached_ffn_mid_.Shape().empty()) {
        throw std::logic_error("TransformerDecoderLayer backward requires a successful full forward");
    }
    if (!IsLooped()) return BackwardBlock(grad_output);
    const bool step_embedding = options_.step_signal == TransformerStepSignal::StepEmbedding;
    const bool inject = options_.step_signal == TransformerStepSignal::InputInjection;
    af::array step_grad;
    if (step_embedding) {
        step_grad = af::constant(0.0f, af::dim4(static_cast<dim_t>(options_.repeat),
                                                static_cast<dim_t>(d_model_)));
    }
    Tensor grad = grad_output;
    Tensor injected;
    bool has_injected = false;
    std::map<std::string, Tensor> accumulated;
    loop_gradients_.clear();
    for (size_t pass = replicas_.size() + 1; pass-- > 0;) {
        // grad becomes the gradient at this pass's input (x + step signal).
        grad = pass == 0 ? BackwardBlock(grad) : replicas_[pass - 1]->Backward(grad);
        if (step_embedding) {
            try {
                const double row = static_cast<double>(pass);
                step_grad(af::seq(row, row), af::span) = af::moddims(
                    af::sum(af::sum(grad.GetSemanticArray(), 0), 1),
                    af::dim4(1, static_cast<dim_t>(d_model_)));
            } catch (const af::exception& e) {
                throw std::runtime_error(std::string("TransformerDecoderLayer step embedding backward failed on the ArrayFire device: ") + e.what());
            }
        }
        if (inject && pass > 0) {
            injected = has_injected ? AddSameShape(injected, grad) : grad;
            has_injected = true;
        }
        // Shared weights receive a sum over passes. Tensor addition evaluates
        // on device, so each pass can release its gradients before the next.
        auto& block = pass == 0 ? *this : *replicas_[pass - 1];
        for (auto& [key, value] : block.GetBlockParameters()) {
            if (!IsGradientKey(key) || value.Shape().empty()) continue;
            auto [entry, inserted] = accumulated.try_emplace(key, std::move(value));
            if (inserted) continue;
            if (entry->second.Shape() != value.Shape())
                throw std::runtime_error("TransformerDecoderLayer repeat: gradient shape mismatch for '" + key + "'");
            entry->second = entry->second + value;
        }
        block.ReleaseBlockGradients();
    }
    if (step_embedding) {
        step_grad.eval();
        grad_step_embedding_ = Tensor::FromSemanticArray(
            step_grad, {static_cast<size_t>(options_.repeat), static_cast<size_t>(d_model_)});
    }
    loop_gradients_ = std::move(accumulated);
    return has_injected ? AddSameShape(grad, injected) : grad;
}

void TransformerDecoderLayer::ReleaseBlockGradients() {
    // Only what every decoder-only Backward makes again: an unused
    // cross-attention keeps its zero gradients.
    self_attn_->ReleaseGradients();
    linear1_->ReleaseGradients();
    linear2_->ReleaseGradients();
    if (ffn_gate_) ffn_gate_->ReleaseGradients();
    for (Layer* norm : {norm1_.get(), norm2_.get(), post_attn_norm_.get(), post_ffn_norm_.get()}) ReleaseNorm(norm);
}

void TransformerDecoderLayer::ReleaseGradients() {
    ReleaseBlockGradients();
    if (cached_has_cross_attention_) {
        cross_attn_->ReleaseGradients();
        ReleaseNorm(norm3_.get());
    }
    loop_gradients_.clear();
    grad_step_embedding_ = Tensor();
}

Tensor TransformerDecoderLayer::BackwardBlock(const Tensor& grad_output) {
    if (!cached_has_cross_attention_ && UsesModernPreNormPath()) {
        return BackwardModernPreNorm(grad_output);
    }
    Tensor grad = grad_output;

    if (!norm_first_) {
        grad = (cached_has_cross_attention_ ? norm3_ : norm2_)->Backward(grad);
    }

    Tensor grad_ffn = dropout3_->Backward(grad);
    const auto& grad_shape = grad_output.Shape();
    if (grad_shape.size() == 3) {
        grad_ffn = FlattenTransformerSequenceForDense(grad_ffn);
    }
    grad_ffn = FeedForwardBackward(grad_ffn);
    if (grad_shape.size() == 3) {
        grad_ffn = RestoreTransformerSequenceFromDense(
            grad_ffn, grad_shape[0], grad_shape[1]);
    }

    if (norm_first_) {
        grad_ffn = (cached_has_cross_attention_ ? norm3_ : norm2_)->Backward(grad_ffn);
    }

    Tensor grad_after_ffn_residual = AddSameShape(grad, grad_ffn);
    Tensor grad_before_self_residual = grad_after_ffn_residual;

    if (cached_has_cross_attention_) {
        Tensor grad_cross_norm_input = grad_after_ffn_residual;
        if (!norm_first_) {
            grad_cross_norm_input = norm2_->Backward(grad_after_ffn_residual);
        }

        Tensor grad_cross = dropout2_->Backward(grad_cross_norm_input);
        grad_cross = cross_attn_->Backward(grad_cross);
        if (norm_first_) {
            grad_cross = norm2_->Backward(grad_cross);
        }

        grad_before_self_residual = AddSameShape(grad_cross_norm_input, grad_cross);
    }

    if (!norm_first_) {
        grad_before_self_residual = norm1_->Backward(grad_before_self_residual);
    }

    Tensor grad_self = dropout1_->Backward(grad_before_self_residual);
    grad_self = self_attn_->Backward(grad_self);
    if (norm_first_) {
        grad_self = norm1_->Backward(grad_self);
    }

    return AddSameShape(grad_before_self_residual, grad_self);
}

Tensor TransformerDecoderLayer::GetLastMemoryGradient() const {
    if (!cross_attn_ || !cached_has_cross_attention_ || cached_ffn_mid_.Shape().empty()) {
        throw std::runtime_error(
            "TransformerDecoderLayer memory gradient requires a forward pass with encoder memory");
    }

    const Tensor grad_key = cross_attn_->GetLastKeyGradient();
    const Tensor grad_value = cross_attn_->GetLastValueGradient();
    if (grad_key.Shape().empty() || grad_value.Shape().empty()) {
        throw std::runtime_error(
            "TransformerDecoderLayer memory gradient requires backward after forward_with_memory");
    }

    return AddSameShape(grad_key, grad_value);
}

void TransformerDecoderLayer::DisableCrossAttention() {
    cross_attn_.reset();
    norm3_.reset();
    for (auto& replica : replicas_) replica->DisableCrossAttention();
}

std::map<std::string, Tensor> TransformerDecoderLayer::GetParameters() {
    auto params = GetBlockParameters();
    if (!IsLooped()) return params;
    for (const auto& [key, value] : loop_gradients_) params[key] = value;
    if (options_.step_signal == TransformerStepSignal::StepEmbedding) {
        params["step_embedding"] = step_embedding_;
        params["grad_step_embedding"] = grad_step_embedding_;
    }
    return params;
}

void TransformerDecoderLayer::SetParameters(const std::map<std::string, Tensor>& params) {
    if (params.empty()) return;
    std::map<std::string, Tensor> weights;
    ValidateBlockWeights(params, d_model_, nhead_, self_attn_->GetNumKvHeads(), dim_feedforward_,
                         ffn_gate_ != nullptr, options_.ffn_bias, cross_attn_ != nullptr,
                         IsLooped() ? &weights : nullptr);
    if (!IsLooped()) {
        SetBlockParameters(params);
        ResetIncrementalState();
        return;
    }

    // Check the complete update before mutating any pass. In particular, a
    // rejected step embedding must not leave already-updated projections.
    Tensor step;
    const auto it = params.find("step_embedding");
    if (options_.step_signal == TransformerStepSignal::StepEmbedding && it != params.end()) {
        const auto& value = it->second;
        if (value.GetDataType() != DataType::Float32 || value.Shape() != step_embedding_.Shape())
            throw std::invalid_argument("TransformerDecoderLayer step_embedding must be Float32 [repeat, d_model]");
        step = Tensor::FromSemanticArray(value.GetSemanticArray(), value.Shape());
    }
    if (weights.empty() && step.Shape().empty()) return;
    SetBlockParameters(weights);
    PushToReplicas(weights);
    if (!step.Shape().empty()) step_embedding_ = std::move(step);
    ResetIncrementalState();
}

std::map<std::string, Tensor> TransformerDecoderLayer::GetBlockParameters() {
    std::map<std::string, Tensor> params;
    const auto append = [&](const char* prefix, Layer* layer) {
        if (!layer) return;
        for (auto& [key, value] : layer->GetParameters())
            params.emplace(prefix + key, std::move(value));
    };
    append("self_attn.", self_attn_.get());
    append("cross_attn.", cross_attn_.get());
    append("norm1.", norm1_.get());
    // Parallel blocks share norm1 between attention and FFN.
    if (options_.block_layout != TransformerBlockLayout::Parallel) append("norm2.", norm2_.get());
    append("norm3.", norm3_.get());
    append("linear1.", linear1_.get());
    append("linear2.", linear2_.get());
    append("ffn_gate.", ffn_gate_.get());
    append("post_attn_norm.", post_attn_norm_.get());
    append("post_ffn_norm.", post_ffn_norm_.get());
    return params;
}

void TransformerDecoderLayer::SetBlockParameters(const std::map<std::string, Tensor>& params) {
    std::map<std::string, Tensor> self_attn_params, cross_attn_params;
    std::map<std::string, Tensor> norm1_params, norm2_params, norm3_params;
    std::map<std::string, Tensor> linear1_params, linear2_params, gate_params;
    std::map<std::string, Tensor> post_attn_params, post_ffn_params;

    for (const auto& [key, val] : params) {
        if (key.find("self_attn.") == 0) {
            self_attn_params[key.substr(10)] = val;
        } else if (key.find("cross_attn.") == 0) {
            cross_attn_params[key.substr(11)] = val;
        } else if (key.find("norm1.") == 0) {
            norm1_params[key.substr(6)] = val;
        } else if (key.find("norm2.") == 0) {
            norm2_params[key.substr(6)] = val;
        } else if (key.find("norm3.") == 0) {
            norm3_params[key.substr(6)] = val;
        } else if (key.find("linear1.") == 0) {
            linear1_params[key.substr(8)] = val;
        } else if (key.find("linear2.") == 0) {
            linear2_params[key.substr(8)] = val;
        } else if (key.find("ffn_gate.") == 0) {
            gate_params[key.substr(9)] = val;
        } else if (key.find("post_attn_norm.") == 0) {
            post_attn_params[key.substr(15)] = val;
        } else if (key.find("post_ffn_norm.") == 0) {
            post_ffn_params[key.substr(14)] = val;
        }
    }

    self_attn_->SetParameters(self_attn_params);
    // Without cross-attention, older models' cross_attn./norm3. keys are ignored.
    if (cross_attn_) cross_attn_->SetParameters(cross_attn_params);
    norm1_->SetParameters(norm1_params);
    norm2_->SetParameters(norm2_params);
    if (norm3_) norm3_->SetParameters(norm3_params);
    linear1_->SetParameters(linear1_params);
    linear2_->SetParameters(linear2_params);
    if (ffn_gate_) ffn_gate_->SetParameters(gate_params);
    if (post_attn_norm_) {
        post_attn_norm_->SetParameters(post_attn_params);
        post_ffn_norm_->SetParameters(post_ffn_params);
    }
}

void TransformerDecoderLayer::SetTraining(bool training) {
    training_ = training;
    self_attn_->SetTraining(training);
    if (cross_attn_) cross_attn_->SetTraining(training);
    norm1_->SetTraining(training);
    norm2_->SetTraining(training);
    if (norm3_) norm3_->SetTraining(training);
    linear1_->SetTraining(training);
    linear2_->SetTraining(training);
    if (ffn_gate_) ffn_gate_->SetTraining(training);
    if (post_attn_norm_) {
        post_attn_norm_->SetTraining(training);
        post_ffn_norm_->SetTraining(training);
    }
    ffn_dropout_->SetTraining(training);
    dropout1_->SetTraining(training);
    dropout2_->SetTraining(training);
    dropout3_->SetTraining(training);
    for (auto& replica : replicas_) replica->SetTraining(training);
}

Tensor TransformerDecoderLayer::ForwardIncremental(const Tensor& input, size_t position_offset) {
    // Incremental decoding is inference-only, including a rejected step.
    ClearDecoderActivations(cached_ffn_mid_, cached_ffn_up_, cached_ffn_gate_act_);
    if (!IsLooped()) return ForwardIncrementalBlock(input, position_offset);
    // Each pass keeps its own key/value cache (pass 1 here, the others in the
    // replicas), so a looped block decodes like `repeat` stacked blocks.
    ValidateTransformerSequence(input, d_model_, dim_feedforward_);
    const auto run_passes = [&](const Tensor& tokens, size_t offset) {
        Tensor x = options_.step_signal == TransformerStepSignal::StepEmbedding
            ? ForwardIncrementalBlock(AddStepSignal(tokens, tokens, 0), offset)
            : ForwardIncrementalBlock(tokens, offset);
        for (size_t pass = 1; pass <= replicas_.size(); ++pass) {
            auto& replica = *replicas_[pass - 1];
            x = options_.step_signal == TransformerStepSignal::None
                ? replica.ForwardIncremental(x, offset)
                : replica.ForwardIncremental(AddStepSignal(x, tokens, pass), offset);
        }
        return x;
    };

    // The ArrayFire fallback masks a dense score matrix even for a local
    // window. Limit prefill to 256 queries and at most one window of history
    // per pass. Leave providers that can fuse attention the original request.
    constexpr size_t chunk = 256;
    const auto& shape = input.Shape();
    const size_t steps = shape[1];
    if (training_ || steps <= chunk || !options_.sliding_window ||
        static_cast<size_t>(options_.sliding_window) > steps / 2 ||
        !NeuralProviderRegistry::Instance().ListServing(CaptureCurrentNeuralDeviceTarget(),
                                                        NeuralOp::AttentionForward).empty()) {
        return run_passes(input, position_offset);
    }
    if (steps > static_cast<size_t>(std::numeric_limits<int>::max()) ||
        position_offset > static_cast<size_t>(std::numeric_limits<dim_t>::max()) - steps) {
        throw std::invalid_argument("TransformerDecoderLayer incremental position exceeds the device index range");
    }
    const size_t previous = self_attn_->CachedPositions();
    const af::array source = input.GetSemanticArray();
    af::array output(source.dims(), f32);
    try {
        for (size_t first = 0; first < steps; first += chunk) {
            const size_t count = std::min(chunk, steps - first);
            const af::seq rows(static_cast<double>(first), static_cast<double>(first + count - 1));
            const Tensor tokens = Tensor::FromSemanticArray(source(af::span, rows, af::span),
                                                           {shape[0], count, shape[2]});
            const Tensor result = run_passes(tokens, position_offset + first);
            output(af::span, rows, af::span) = result.GetSemanticArray();
        }
        return Tensor::FromSemanticArray(output, shape);
    } catch (...) {
        // A bad continuation offset leaves the existing history usable. A
        // partially consumed prompt must never leave the passes out of sync.
        if (!position_offset || self_attn_->CachedPositions() != previous) ResetIncrementalState();
        throw;
    }
}

Tensor TransformerDecoderLayer::ForwardIncrementalBlock(const Tensor& input, size_t position_offset) {
    // The normal decoder-only path runs unchanged; self-attention reads and
    // extends its key/value cache and builds the offset causal mask itself.
    self_attn_->BeginIncremental(position_offset, options_.sliding_window);
    try {
        Tensor out = ForwardBlock(input);
        self_attn_->EndIncremental();
        ClearDecoderActivations(cached_ffn_mid_, cached_ffn_up_, cached_ffn_gate_act_);
        return out;
    } catch (...) {
        self_attn_->EndIncremental();
        ClearDecoderActivations(cached_ffn_mid_, cached_ffn_up_, cached_ffn_gate_act_);
        throw;
    }
}

void TransformerDecoderLayer::ResetIncrementalState() {
    self_attn_->ResetKvCache();
    for (auto& replica : replicas_) replica->ResetIncrementalState();
}

Tensor TransformerDecoderLayer::GenerateCausalMask(int size) {
    return GenerateCausalMask(size, 0);
}

Tensor TransformerDecoderLayer::GenerateCausalMask(int size, int window) {
    if (size <= 0) {
        throw std::invalid_argument("TransformerDecoderLayer causal mask size must be positive");
    }

    try {
        const af::dim4 dims(size, size);
        const af::array hidden = attention_detail::CausalExclusions(size, size, 0, window);
        const af::array mask = af::select(hidden, -std::numeric_limits<float>::infinity(),
                                          af::constant(0.0f, dims, f32));
        mask.eval(); // Complete mask generation inside its fallback boundary.
        return Tensor::FromSemanticArray(mask, {static_cast<size_t>(size), static_cast<size_t>(size)});
    } catch (const af::exception& e) {
        throw std::runtime_error(std::string("TransformerDecoderLayer::GenerateCausalMask failed on the ArrayFire device: ") + e.what());
    }
}

} // namespace cyxwiz
