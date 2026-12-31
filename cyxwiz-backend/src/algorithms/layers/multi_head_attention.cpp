#include "cyxwiz/layers/attention.h"
#include <algorithm>
#include "../arrayfire_backend_utils.h"
#include "layer_arrayfire_utils.h"

#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>

#include <spdlog/spdlog.h>

#ifdef max
#undef max
#endif
#ifdef min
#undef min
#endif

namespace cyxwiz {
namespace {

// One ArrayFire path (the CPU is ArrayFire's CPU backend): a device error is
// reported, not hidden behind host loops.
[[noreturn]] void ThrowAttentionDeviceError(const char* operation, const af::exception& error) {
    throw std::runtime_error(std::string(operation) + " failed on the ArrayFire device: " + error.what());
}

} // namespace

MultiHeadAttentionLayer::MultiHeadAttentionLayer(int embed_dim, int num_heads,
                                                   float dropout, bool use_bias)
    : MultiHeadAttentionLayer(embed_dim, num_heads, dropout, use_bias, num_heads) {}

MultiHeadAttentionLayer::MultiHeadAttentionLayer(int embed_dim, int num_heads, float dropout,
                                                 bool use_bias, int num_kv_heads)
    : embed_dim_(embed_dim), num_heads_(num_heads), dropout_(dropout), use_bias_(use_bias),
      num_kv_heads_(num_kv_heads) {

    if (embed_dim_ <= 0 || num_heads_ <= 0 || !std::isfinite(dropout_) || dropout_ < 0.0f || dropout_ >= 1.0f ||
        embed_dim_ % num_heads_ != 0) {
        throw std::invalid_argument("MultiHeadAttention requires positive divisible dims and dropout in [0, 1)");
    }
    if (num_kv_heads_ <= 0 || num_kv_heads_ > num_heads_ || num_heads_ % num_kv_heads_ != 0) {
        throw std::invalid_argument("MultiHeadAttention num_kv_heads must be positive and divide num_heads");
    }

    head_dim_ = embed_dim / num_heads;
    scale_ = 1.0f / std::sqrt(static_cast<float>(head_dim_));

    InitializeWeights();
}

void MultiHeadAttentionLayer::InitializeWeights() {
    // Key/value projections are [num_kv_heads * head_dim, embed_dim] (GQA).
    const int kv_dim = num_kv_heads_ * head_dim_;
    const std::vector<size_t> kv_weight_shape{static_cast<size_t>(kv_dim), static_cast<size_t>(embed_dim_)};
    const std::vector<size_t> kv_bias_shape{static_cast<size_t>(kv_dim)};
    try {
        // Xavier initialization for projection weights
        const float limit = std::sqrt(3.0f / static_cast<float>(embed_dim_));

        af::array w_q = af::randu(af::dim4(embed_dim_, embed_dim_)) * 2.0f * limit - limit;
        const float kv_limit = std::sqrt(6.0f / (static_cast<float>(embed_dim_) + static_cast<float>(kv_dim)));
        af::array w_k = af::randu(af::dim4(kv_dim, embed_dim_)) * 2.0f * kv_limit - kv_limit;
        af::array w_v = af::randu(af::dim4(kv_dim, embed_dim_)) * 2.0f * kv_limit - kv_limit;
        af::array w_o = af::randu(af::dim4(embed_dim_, embed_dim_)) * 2.0f * limit - limit;
        w_q.eval();
        w_k.eval();
        w_v.eval();
        w_o.eval();

        // ArrayFire omits trailing singleton dimensions. A width-one
        // projection is still a matrix for forward, backward and checkpoints.
        const std::vector<size_t> weight_shape{static_cast<size_t>(embed_dim_), static_cast<size_t>(embed_dim_)};
        W_q_ = Tensor::FromSemanticArray(w_q, weight_shape);
        W_k_ = Tensor::FromSemanticArray(w_k, kv_weight_shape);
        W_v_ = Tensor::FromSemanticArray(w_v, kv_weight_shape);
        W_o_ = Tensor::FromSemanticArray(w_o, weight_shape);

        if (use_bias_) {
            const std::vector<size_t> bias_shape{
                static_cast<size_t>(embed_dim_)};
            b_q_ = Tensor::Zeros(bias_shape, DataType::Float32);
            b_k_ = Tensor::Zeros(kv_bias_shape, DataType::Float32);
            b_v_ = Tensor::Zeros(kv_bias_shape, DataType::Float32);
            b_o_ = Tensor::Zeros(bias_shape, DataType::Float32);
        }

        // Initialize gradient tensors
        grad_W_q_ = Tensor(std::vector<size_t>{static_cast<size_t>(embed_dim_), static_cast<size_t>(embed_dim_)});
        grad_W_k_ = Tensor(kv_weight_shape);
        grad_W_v_ = Tensor(kv_weight_shape);
        grad_W_o_ = Tensor(std::vector<size_t>{static_cast<size_t>(embed_dim_), static_cast<size_t>(embed_dim_)});

        if (use_bias_) {
            grad_b_q_ = Tensor(std::vector<size_t>{static_cast<size_t>(embed_dim_)});
            grad_b_k_ = Tensor(kv_bias_shape);
            grad_b_v_ = Tensor(kv_bias_shape);
            grad_b_o_ = Tensor(std::vector<size_t>{static_cast<size_t>(embed_dim_)});
        }

        return;
    } catch (const af::exception& e) {
        ThrowAttentionDeviceError("MultiHeadAttentionLayer::InitializeWeights", e);
    }
}

Tensor MultiHeadAttentionLayer::Forward(const Tensor& input) {
    // Self-attention: Q = K = V = input
    return Forward(input, input, input, nullptr);
}

void MultiHeadAttentionLayer::SetRotaryEmbedding(bool enabled, float base, float fraction) {
    if (enabled && (!std::isfinite(base) || base <= 1.0f)) {
        throw std::invalid_argument("Rotary position embedding base must be finite and greater than 1");
    }
    if (enabled && (!std::isfinite(fraction) || fraction <= 0.0f || fraction > 1.0f)) {
        throw std::invalid_argument("Rotary position embedding fraction must be in (0, 1]");
    }
    const int dims = enabled ? static_cast<int>(std::floor(static_cast<double>(fraction) * head_dim_ / 2 + 1e-6)) * 2 : 0;
    if (enabled && fraction == 1.0f && head_dim_ % 2 != 0) {
        throw std::invalid_argument("Rotary position embedding requires an even head dimension (d_model / num_heads)");
    }
    if (enabled && dims < 2) {
        throw std::invalid_argument("Rotary position embedding fraction leaves fewer than two rotary features per head");
    }
    rope_ = enabled;
    rope_base_ = base;
    rope_dims_ = dims;
}

void MultiHeadAttentionLayer::BeginIncremental(size_t position_offset, int sliding_window) {
    if (position_offset != 0 && position_offset != cache_positions_) {
        throw std::runtime_error("MultiHeadAttention incremental decoding must continue at position " +
                                 std::to_string(cache_positions_) + " (got " + std::to_string(position_offset) + ")");
    }
    incremental_ = true;
    incremental_offset_ = position_offset;
    incremental_window_ = sliding_window;
}

void MultiHeadAttentionLayer::ResetKvCache() {
    cache_k_ = Tensor();
    cache_v_ = Tensor();
    cache_positions_ = 0;
}

void MultiHeadAttentionLayer::DeclareStandardMask(bool causal, int sliding_window) {
    fused_declared_ = true;
    fused_causal_ = causal;
    fused_window_ = causal ? std::max(0, sliding_window) : 0;
}

void MultiHeadAttentionLayer::SetAlibi(bool enabled) {
    alibi_ = enabled;
}

std::vector<float> MultiHeadAttentionLayer::AlibiSlopes() const {
    // Press et al.: for n a power of two, slopes 2^(-8/n * i), i = 1..n; else
    // those of the closest lower power of two plus every other slope of 2x it.
    const size_t heads = static_cast<size_t>(num_heads_);
    size_t closest = 1;
    while (closest <= heads / 2) closest *= 2;
    std::vector<float> slopes;
    slopes.reserve(heads);
    const double start = std::pow(2.0, -8.0 / closest);
    for (size_t i = 1; i <= closest; ++i)
        slopes.push_back(static_cast<float>(std::pow(start, i)));
    // Only the odd powers from the next power-of-two schedule are used.
    const double extra = std::pow(2.0, -4.0 / closest);
    for (size_t i = 1; slopes.size() < heads; i += 2)
        slopes.push_back(static_cast<float>(std::pow(extra, i)));
    return slopes;
}

void MultiHeadAttentionLayer::SetLogitSoftcap(float cap) {
    if (!std::isfinite(cap) || cap < 0.0f) {
        throw std::invalid_argument("Attention logit soft-cap must be finite and non-negative (0 disables)");
    }
    logit_softcap_ = cap;
}

void MultiHeadAttentionLayer::SetQKNorm(bool enabled, float eps) {
    if (enabled && (!std::isfinite(eps) || eps <= 0.0f)) {
        throw std::invalid_argument("QK normalization epsilon must be finite and positive");
    }
    qk_norm_ = enabled;
    qk_norm_eps_ = eps;
    const std::vector<size_t> shape{static_cast<size_t>(head_dim_)};
    q_norm_gamma_ = enabled ? Tensor::Ones(shape) : Tensor();
    k_norm_gamma_ = enabled ? Tensor::Ones(shape) : Tensor();
    grad_q_norm_gamma_ = enabled ? Tensor::Zeros(shape) : Tensor();
    grad_k_norm_gamma_ = enabled ? Tensor::Zeros(shape) : Tensor();
}

void MultiHeadAttentionLayer::ClearForwardState() {
    cached_query_ = cached_key_ = cached_value_ = Tensor();
    cached_Q_ = cached_K_ = cached_V_ = Tensor();
    cached_attn_weights_ = cached_context_ = dropout_mask_ = Tensor();
    cached_grad_key_ = cached_grad_value_ = Tensor();
    cached_fused_q_ = cached_fused_k_ = cached_fused_v_ = Tensor();
    cached_fused_o_ = cached_fused_lse_ = cached_fused_lengths_ = Tensor();
    cached_fused_ = cached_fused_has_lengths_ = cached_self_attention_ = cached_attention_dropout_ = false;
}

Tensor MultiHeadAttentionLayer::Forward(const Tensor& query, const Tensor& key,
                                         const Tensor& value, const Tensor* attn_mask) {
    // A new attempt invalidates the last backward, including when validation
    // fails or decoding switches to the KV cache. Leave the decode cache alone.
    ClearForwardState();
    // Consume lengths even if this step is incremental or rejected.
    auto lengths = std::move(key_lengths_);
    if (incremental_) {
        lengths.reset();  // one decoded step reads no padding
        return ForwardIncrementalArrayFire(query);
    }
    const auto& q_shape = query.Shape();
    const auto& k_shape = key.Shape();
    const auto& v_shape = value.Shape();
    if (query.GetDataType() != DataType::Float32 || key.GetDataType() != DataType::Float32 ||
        value.GetDataType() != DataType::Float32) {
        throw std::runtime_error("MultiHeadAttention forward requires Float32 inputs");
    }
    if (q_shape.size() != 3 || k_shape.size() != 3 || v_shape.size() != 3) {
        throw std::invalid_argument("MultiHeadAttention expects [batch, seq_len, embed_dim] tensors");
    }
    if (q_shape[0] == 0 || q_shape[1] == 0 || k_shape[1] == 0 ||
        q_shape[0] != k_shape[0] || k_shape[0] != v_shape[0] ||
        k_shape[1] != v_shape[1] ||
        q_shape[2] != static_cast<size_t>(embed_dim_) ||
        k_shape[2] != static_cast<size_t>(embed_dim_) ||
        v_shape[2] != static_cast<size_t>(embed_dim_)) {
        throw std::runtime_error("MultiHeadAttention forward shape mismatch");
    }
    if (attn_mask != nullptr &&
        (attn_mask->GetDataType() != DataType::Float32 ||
         attn_mask->Shape() != std::vector<size_t>{q_shape[1], k_shape[1]})) {
        throw std::runtime_error("MultiHeadAttention mask must be Float32 [seq_len_q, seq_len_kv]");
    }

    const std::vector<size_t> weight_shape{static_cast<size_t>(embed_dim_), static_cast<size_t>(embed_dim_)};
    const std::vector<size_t> bias_shape{static_cast<size_t>(embed_dim_)};
    const size_t kv_dim = static_cast<size_t>(num_kv_heads_ * head_dim_);
    const std::vector<size_t> kv_weight_shape{kv_dim, static_cast<size_t>(embed_dim_)};
    const std::vector<size_t> kv_bias_shape{kv_dim};
    if (W_q_.GetDataType() != DataType::Float32 || W_k_.GetDataType() != DataType::Float32 ||
        W_v_.GetDataType() != DataType::Float32 || W_o_.GetDataType() != DataType::Float32 ||
        W_q_.Shape() != weight_shape || W_k_.Shape() != kv_weight_shape ||
        W_v_.Shape() != kv_weight_shape || W_o_.Shape() != weight_shape) {
        throw std::runtime_error("MultiHeadAttention forward projection weight mismatch");
    }
    if (use_bias_ &&
        (b_q_.GetDataType() != DataType::Float32 || b_k_.GetDataType() != DataType::Float32 ||
         b_v_.GetDataType() != DataType::Float32 || b_o_.GetDataType() != DataType::Float32 ||
         b_q_.Shape() != bias_shape || b_k_.Shape() != kv_bias_shape ||
         b_v_.Shape() != kv_bias_shape || b_o_.Shape() != bias_shape)) {
        throw std::runtime_error("MultiHeadAttention forward bias mismatch");
    }
    if (qk_norm_) {
        const std::vector<size_t> gamma_shape{static_cast<size_t>(head_dim_)};
        if (q_norm_gamma_.GetDataType() != DataType::Float32 || q_norm_gamma_.Shape() != gamma_shape ||
            k_norm_gamma_.GetDataType() != DataType::Float32 || k_norm_gamma_.Shape() != gamma_shape) {
            throw std::runtime_error("MultiHeadAttention forward QK-norm gamma mismatch");
        }
    }

    if (lengths && (lengths->Batch() != k_shape[0] || lengths->MaxLength() != k_shape[1])) {
        throw std::invalid_argument("MultiHeadAttention: the key lengths are for " +
                                    std::to_string(lengths->Batch()) + " rows of " +
                                    std::to_string(lengths->MaxLength()) + " keys, the keys are " +
                                    std::to_string(k_shape[0]) + " rows of " + std::to_string(k_shape[1]));
    }

    try {
        forward_key_lengths_ = std::move(lengths);
        return ForwardArrayFire(query, key, value, attn_mask);
    } catch (const af::exception& e) {
        ClearForwardState();
        ThrowAttentionDeviceError("MultiHeadAttentionLayer::Forward", e);
    } catch (...) {
        ClearForwardState();
        throw;
    }
}

Tensor MultiHeadAttentionLayer::Backward(const Tensor& grad_output) {
    const auto& shape = grad_output.Shape();
    if (grad_output.GetDataType() != DataType::Float32 || shape.size() != 3 ||
        cached_query_.Shape().size() != 3 || cached_key_.Shape().size() != 3 ||
        cached_value_.Shape().size() != 3) {
        throw std::runtime_error("MultiHeadAttention backward requires cached 3D Float32 tensors");
    }

    const size_t batch_size = shape[0];
    const size_t seq_len_q = shape[1];
    const size_t seq_len_kv = cached_key_.Shape()[1];
    const size_t embed_dim = static_cast<size_t>(embed_dim_);
    const size_t num_heads = static_cast<size_t>(num_heads_);
    const size_t head_dim = static_cast<size_t>(head_dim_);
    const std::vector<size_t> q_shape{batch_size, seq_len_q, embed_dim};
    const std::vector<size_t> kv_shape{batch_size, seq_len_kv, embed_dim};
    const std::vector<size_t> weight_shape{embed_dim, embed_dim};
    // Projected keys/values and their weights are num_kv_heads * head_dim wide (GQA).
    const size_t kv_dim = static_cast<size_t>(num_kv_heads_) * head_dim;
    const std::vector<size_t> projected_kv_shape{batch_size, seq_len_kv, kv_dim};
    const std::vector<size_t> kv_weight_shape{kv_dim, embed_dim};
    if (shape != q_shape || cached_query_.Shape() != q_shape ||
        cached_key_.Shape() != kv_shape || cached_value_.Shape() != kv_shape ||
        ((!cached_fused_ || qk_norm_) &&
         (cached_Q_.Shape() != q_shape || cached_K_.Shape() != projected_kv_shape)) ||
        (!cached_fused_ && cached_V_.Shape() != projected_kv_shape) || cached_context_.Shape() != q_shape ||
        (!cached_fused_ &&
         cached_attn_weights_.Shape() != std::vector<size_t>{seq_len_q, seq_len_kv, batch_size, num_heads}) ||
        W_q_.Shape() != weight_shape || W_k_.Shape() != kv_weight_shape ||
        W_v_.Shape() != kv_weight_shape || W_o_.Shape() != weight_shape) {
        throw std::runtime_error("MultiHeadAttention backward cache/parameter shape mismatch");
    }
    if (cached_attention_dropout_ && !cached_fused_ &&
        (dropout_mask_.GetDataType() != DataType::Float32 ||
         dropout_mask_.Shape() != std::vector<size_t>{seq_len_q, seq_len_kv, batch_size, num_heads})) {
        throw std::runtime_error("MultiHeadAttention backward dropout mask shape mismatch");
    }

    try {
        return BackwardArrayFire(grad_output);
    } catch (const af::exception& e) {
        ThrowAttentionDeviceError("MultiHeadAttentionLayer::Backward", e);
    }
}

std::map<std::string, Tensor> MultiHeadAttentionLayer::GetParameters() {
    std::map<std::string, Tensor> params;
    params["W_q"] = W_q_;
    params["W_k"] = W_k_;
    params["W_v"] = W_v_;
    params["W_o"] = W_o_;
    params["grad_W_q"] = grad_W_q_;
    params["grad_W_k"] = grad_W_k_;
    params["grad_W_v"] = grad_W_v_;
    params["grad_W_o"] = grad_W_o_;

    if (use_bias_) {
        params["b_q"] = b_q_;
        params["b_k"] = b_k_;
        params["b_v"] = b_v_;
        params["b_o"] = b_o_;
        params["grad_b_q"] = grad_b_q_;
        params["grad_b_k"] = grad_b_k_;
        params["grad_b_v"] = grad_b_v_;
        params["grad_b_o"] = grad_b_o_;
    }

    if (qk_norm_) {
        params["q_norm_gamma"] = q_norm_gamma_;
        params["k_norm_gamma"] = k_norm_gamma_;
        params["grad_q_norm_gamma"] = grad_q_norm_gamma_;
        params["grad_k_norm_gamma"] = grad_k_norm_gamma_;
    }

    return params;
}

void MultiHeadAttentionLayer::ReleaseGradients() {
    for (Tensor* gradient : {&grad_W_q_, &grad_W_k_, &grad_W_v_, &grad_W_o_, &grad_b_q_, &grad_b_k_, &grad_b_v_,
                             &grad_b_o_, &grad_q_norm_gamma_, &grad_k_norm_gamma_})
        *gradient = Tensor();
}

void MultiHeadAttentionLayer::SetParameters(const std::map<std::string, Tensor>& params) {
    if (params.empty()) return;
    // Stage only supplied weights. The layer's tensors already have the
    // exact projection widths, including reduced K/V heads and singleton axes.
    // A rejected update must preserve the whole block and its cached prefix.
    std::vector<std::pair<Tensor*, Tensor>> updates;
    updates.reserve(std::min<size_t>(params.size(), 10));
    const auto stage = [&](const char* name, Tensor& destination) {
        const auto found = params.find(name);
        if (found == params.end()) return;
        const auto& value = found->second;
        if (value.GetDataType() != DataType::Float32 || value.Shape() != destination.Shape()) {
            throw std::invalid_argument(std::string("MultiHeadAttention invalid Float32 shape or type for ") + name);
        }
        updates.emplace_back(&destination, value);
    };
    stage("W_q", W_q_);
    stage("W_k", W_k_);
    stage("W_v", W_v_);
    stage("W_o", W_o_);
    if (use_bias_) {
        stage("b_q", b_q_);
        stage("b_k", b_k_);
        stage("b_v", b_v_);
        stage("b_o", b_o_);
    }
    if (qk_norm_) {
        stage("q_norm_gamma", q_norm_gamma_);
        stage("k_norm_gamma", k_norm_gamma_);
    }
    if (updates.empty()) return;
    if (incremental_ && incremental_offset_ != 0)
        throw std::logic_error("MultiHeadAttention cannot replace parameters during a KV continuation");
    for (auto& [destination, value] : updates) *destination = std::move(value);
    ResetKvCache();
    ClearForwardState();
}

} // namespace cyxwiz
