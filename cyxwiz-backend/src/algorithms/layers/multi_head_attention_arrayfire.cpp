#include "cyxwiz/layers/attention.h"
#include <cyxwiz/attention_dimensions.h>
#include "cyxwiz/neural_provider.h"
#include "cyxwiz/neural_provider_dispatch.h"
#include "../arrayfire_backend_utils.h"
#include <spdlog/spdlog.h>
#include <atomic>
#include <cstdint>
#include <limits>
#include <cmath>
#include <vector>

#include <arrayfire.h>
#include "../arrayfire_matmul.h"
#include "attention_mask.h"
#ifdef max
#undef max
#endif

namespace cyxwiz {
namespace {

// Semantic [B,S,E] -> [S,D,B,H]. Only head factorization is owned here;
// Tensor owns the host/device layout and residency contract.
af::array SplitHeads(const af::array& sequence, int head_dim, int heads) {
    return af::reorder(af::moddims(sequence,
        af::dim4(sequence.dims(0), sequence.dims(1), head_dim, heads)), 1, 2, 0, 3);
}

// Rotate the first rot_dim head features of [S, D, B, H] by position (dim 0)
// using the half-split convention within those features:
// x*cos + rotate_half(x)*sin, rotate_half(x) = [-x2, x1]; features past rot_dim
// pass through (partial RoPE, GPT-NeoX rotary_pct). direction = +1 applies the
// rotation, -1 its inverse (the transpose), which backward needs because the
// rotation is orthogonal.
af::array ApplyRotary(const af::array& x, float base, float direction, dim_t rot_dim, dim_t offset = 0) {
    const dim_t seq = x.dims(0);
    const dim_t dim = x.dims(1);
    const dim_t half = rot_dim / 2;
    const af::array positions = af::range(af::dim4(seq, half), 0, f32) + static_cast<float>(offset);
    const af::array index = af::range(af::dim4(seq, half), 1, f32);
    const af::array inv_freq = af::exp(index * (-2.0f * std::log(base) / static_cast<float>(rot_dim)));
    const af::array angle = positions * inv_freq;
    const af::array cos_half = af::cos(angle);
    const af::array sin_half = af::sin(angle) * direction;
    const af::dim4 spread(1, 1, x.dims(2), x.dims(3));
    const af::array cos_full = af::tile(af::join(1, cos_half, cos_half), spread);
    const af::array sin_full = af::tile(af::join(1, sin_half, sin_half), spread);
    const af::array x1 = x(af::span, af::seq(0, static_cast<double>(half - 1)), af::span, af::span);
    const af::array x2 = x(af::span, af::seq(static_cast<double>(half), static_cast<double>(rot_dim - 1)), af::span, af::span);
    const af::array prefix = rot_dim == dim ? x : af::join(1, x1, x2);
    const af::array rotated = prefix * cos_full + af::join(1, -x2, x1) * sin_full;
    if (rot_dim == dim) {
        return rotated;
    }
    return af::join(1, rotated, x(af::span, af::seq(static_cast<double>(rot_dim), static_cast<double>(dim - 1)),
                                  af::span, af::span));
}

// Per-head RMS normalization over head features (dim 1 of [S, D, B, H]):
// n = x / sqrt(mean(x^2) + eps). Returns n; inv_rms receives [S, 1, B, H].
af::array RmsNormalizeHeads(const af::array& x, float eps, af::array& inv_rms) {
    inv_rms = 1.0f / af::sqrt(af::mean(x * x, 1) + eps);
    return x * af::tile(inv_rms, af::dim4(1, x.dims(1)));
}

af::array TileHeadGamma(const Tensor& gamma, const af::array& like) {
    return af::tile(af::moddims(gamma.GetSemanticArray(), 1, like.dims(1)),
                    af::dim4(like.dims(0), 1, like.dims(2), like.dims(3)));
}

// Backward of y = n * gamma, n = RmsNormalizeHeads(x): returns dx and
// sum(dy * n) over positions, batch and heads into grad_gamma ([D]).
af::array RmsNormalizeHeadsBackward(const af::array& dy, const af::array& n,
                                    const af::array& inv_rms, const Tensor& gamma,
                                    af::array& grad_gamma) {
    grad_gamma = af::flat(af::sum(af::sum(af::sum(dy * n, 0), 2), 3));
    const af::array dn = dy * TileHeadGamma(gamma, dy);
    const af::array proj = af::tile(af::mean(dn * n, 1), af::dim4(1, n.dims(1)));
    return af::tile(inv_rms, af::dim4(1, n.dims(1))) * (dn - n * proj);
}

// Grouped-query attention: key/value head j serves query heads
// j*groups .. (j+1)*groups-1 (LLaMA repeat_kv / torch repeat_interleave).
af::array ExpandKvHeads(const af::array& kv, int groups) {
    if (groups == 1) return kv;
    const af::dim4 d = kv.dims();
    const af::array flat = af::moddims(kv, af::dim4(d[0] * d[1] * d[2], 1, d[3]));
    return af::moddims(af::tile(flat, af::dim4(1, groups, 1)), af::dim4(d[0], d[1], d[2], d[3] * groups));
}

// Inverse of ExpandKvHeads for gradients: sum each group of query heads.
af::array ReduceKvHeads(const af::array& heads, int groups) {
    if (groups == 1) return heads;
    const af::dim4 d = heads.dims();
    const dim_t kv = d[3] / groups;
    const af::array grouped = af::moddims(heads, af::dim4(d[0] * d[1] * d[2], groups, kv));
    return af::moddims(af::sum(grouped, 1), af::dim4(d[0], d[1], d[2], kv));
}

af::array JoinHeads(const af::array& heads) {
    return af::moddims(af::reorder(heads, 2, 0, 1, 3),
        af::dim4(heads.dims(2), heads.dims(0), heads.dims(1) * heads.dims(3)));
}

// ALiBi bias slope(h) * (j - i) on [Sq, Sk, 1, H] scores (Press et al. 2022);
// query i sits at position q_offset + i.
af::array AlibiBias(const std::vector<float>& slopes, dim_t sq, dim_t sk, dim_t q_offset = 0) {
    const af::array distance = af::range(af::dim4(sq, sk), 1, f32) -
        (af::range(af::dim4(sq, sk), 0, f32) + static_cast<float>(q_offset));
    const af::array slope = af::moddims(af::array(static_cast<dim_t>(slopes.size()), slopes.data()),
                                        af::dim4(1, 1, 1, static_cast<dim_t>(slopes.size())));
    return af::tile(distance, af::dim4(1, 1, 1, static_cast<dim_t>(slopes.size()))) *
           af::tile(slope, af::dim4(sq, sk, 1, 1));
}

} // namespace

bool MultiHeadAttentionLayer::TryFusedAttention(const void* qh_ptr, const void* kh_ptr, const void* vh_ptr,
                                                size_t batch, size_t sq, size_t sk, size_t query_offset,
                                                bool causal, int window, const SequenceLengths* key_lengths,
                                                void* context_ptr) {
    if (fused_disabled_ || !fused_declared_) return false;
    const af::array& qh = *static_cast<const af::array*>(qh_ptr);  // [Sq, D, B, H]
    const af::array& kh = *static_cast<const af::array*>(kh_ptr);  // [Sk, D, B, KVH]
    const af::array& vh = *static_cast<const af::array*>(vh_ptr);
    AttentionProviderShape shape;
    shape.batch = batch;
    shape.heads = static_cast<size_t>(num_heads_);
    shape.kv_heads = static_cast<size_t>(num_kv_heads_);
    shape.seq = sq;
    shape.kv_seq = sk;
    shape.head_dim = static_cast<size_t>(head_dim_);
    shape.query_offset = query_offset;
    shape.causal = causal;
    shape.sliding_window = window > 0 ? static_cast<size_t>(window) : 0;
    shape.logit_softcap = logit_softcap_;
    shape.softmax_scale = scale_;
    shape.alibi = alibi_;
    shape.training = training_;
    shape.key_lengths = key_lengths != nullptr;
    const bool drop = training_ && dropout_ > 0.0f && !incremental_;
    if (drop) {
        // Reproducible per run: ArrayFire's training seed plus a call counter
        // that the seed resets (the same op sequence gives the same masks).
        uint64_t z = static_cast<uint64_t>(af::getSeed()) + 0x9E3779B97F4A7C15ull * NextAttentionDropoutStream();
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        shape.attention_dropout = dropout_;
        shape.dropout_seed = z ^ (z >> 31);
    }
    const NeuralOpRequest request =
        AttentionProviderRequest(NeuralOp::AttentionForward, CaptureCurrentNeuralDeviceTarget(), shape);
    const size_t d = static_cast<size_t>(head_dim_), h = request.heads, kvh = request.kv_heads;
    Tensor q, k, v, lengths;
    std::vector<Tensor> outputs;
    std::string provider_id;
    if (!DispatchNeuralProviderOp(request, "MultiHeadAttention", [&](INeuralNetworkProvider& provider) {
            provider_id = provider.ProviderId();
            // Avoid packing device buffers when the registry declines this request.
            q = Tensor::FromSemanticArray(af::reorder(qh, 1, 0, 2, 3), {d, sq, batch, h});
            k = Tensor::FromSemanticArray(af::reorder(kh, 1, 0, 2, 3), {d, sk, batch, kvh});
            v = Tensor::FromSemanticArray(af::reorder(vh, 1, 0, 2, 3), {d, sk, batch, kvh});
            std::vector<const Tensor*> inputs{&q, &k, &v};
            if (alibi_) {
                if (fused_slopes_.Shape() != std::vector<size_t>{h}) {
                    const std::vector<float> slopes = AlibiSlopes();
                    fused_slopes_ = Tensor::FromSemanticArray(af::array(static_cast<dim_t>(h), slopes.data()), {h});
                }
                inputs.push_back(&fused_slopes_);
            }
            // The kernels read the lengths as whole Float32 numbers (every
            // device-resident input is Float32), converted on the device.
            if (key_lengths) {
                lengths = Tensor::FromSemanticArray(key_lengths->Lengths().GetSemanticArray().as(f32), {batch});
                inputs.push_back(&lengths);
            }
            return ExecuteNeuralOpOnDevice(provider, request, inputs, {{d, sq, batch, h}, {sq, batch, h}}, outputs);
        })) {
        // A provider that failed is not asked again in this layer
        if (!provider_id.empty()) fused_disabled_ = true;
        return false;
    }
    if (!fused_logged_) {
        fused_logged_ = true;
        spdlog::info("MultiHeadAttention: fused attention via {} (heads={}, kv_heads={}, head_dim={})",
                     provider_id, h, kvh, d);
    }
    *static_cast<af::array*>(context_ptr) = af::reorder(outputs[0].GetSemanticArray(), 1, 0, 2, 3);
    if (!incremental_) {
        fused_dropout_seed_ = drop ? request.dropout_seed : 0;
        cached_fused_q_ = std::move(q);
        cached_fused_k_ = std::move(k);
        cached_fused_v_ = std::move(v);
        cached_fused_o_ = std::move(outputs[0]);
        cached_fused_lse_ = std::move(outputs[1]);
        cached_fused_lengths_ = std::move(lengths);
        cached_fused_has_lengths_ = key_lengths != nullptr;
    }
    return true;
}

Tensor MultiHeadAttentionLayer::ForwardArrayFire(
    const Tensor& query, const Tensor& key, const Tensor& value, const Tensor* mask) {
    const auto lengths = std::move(forward_key_lengths_);
    // Keep references to the actual projection inputs. Tensor copy assignment
    // also copies a current host mirror three times for self-attention.
    const auto save_inputs = [&] {
        cached_query_ = Tensor::FromSemanticArray(query.GetSemanticArray(), query.Shape());
        cached_key_ = Tensor::FromSemanticArray(key.GetSemanticArray(), key.Shape());
        cached_value_ = Tensor::FromSemanticArray(value.GetSemanticArray(), value.Shape());
    };
    const auto project = [this](const Tensor& input, const Tensor& weight,
                                const Tensor& bias) {
        const af::array x = input.GetSemanticArray();
        const dim_t rows = x.elements() / embed_dim_;
        const dim_t out = static_cast<dim_t>(weight.Shape()[0]);
        af::array result = cyxwiz::DeviceMatMul(af::moddims(x, rows, embed_dim_),
                                     weight.GetSemanticArray(), AF_MAT_NONE, AF_MAT_TRANS);
        if (use_bias_) {
            result = result + af::tile(af::moddims(bias.GetSemanticArray(), 1, out), af::dim4(rows));
        }
        return Tensor::FromSemanticArray(af::moddims(result, af::dim4(x.dims(0), x.dims(1), out)),
            {input.Shape()[0], input.Shape()[1], static_cast<size_t>(out)});
    };
    const int groups = num_heads_ / num_kv_heads_;
    // Commit caches only after all ArrayFire work succeeds. Compatibility may
    // restart a failed forward; no parameters have been updated at this boundary.
    Tensor q = project(query, W_q_, b_q_);
    Tensor k = project(key, W_k_, b_k_);
    Tensor v = project(value, W_v_, b_v_);
    af::array qh = SplitHeads(q.GetSemanticArray(), head_dim_, num_heads_);
    af::array kh = SplitHeads(k.GetSemanticArray(), head_dim_, num_kv_heads_);
    af::array vh = SplitHeads(v.GetSemanticArray(), head_dim_, num_kv_heads_);
    if (qk_norm_) {
        af::array inv_rms;
        qh = RmsNormalizeHeads(qh, qk_norm_eps_, inv_rms) * TileHeadGamma(q_norm_gamma_, qh);
        kh = RmsNormalizeHeads(kh, qk_norm_eps_, inv_rms) * TileHeadGamma(k_norm_gamma_, kh);
    }
    if (rope_) {
        qh = ApplyRotary(qh, rope_base_, 1.0f, RotaryDims());
        kh = ApplyRotary(kh, rope_base_, 1.0f, RotaryDims());
    }
    // Fused provider path: the declared mask is rebuilt inside the kernel, and
    // the keys' lengths bound each row's keys there (TOFIX242 2.5h); a
    // provider that does not take them declines, and the masked path below runs.
    if (fused_declared_ && (fused_causal_ || mask == nullptr)) {
        af::array context_heads;
        if (TryFusedAttention(&qh, &kh, &vh, query.Shape()[0], query.Shape()[1], key.Shape()[1], 0,
                              fused_causal_, fused_window_, lengths.get(), &context_heads)) {
            Tensor context = Tensor::FromSemanticArray(JoinHeads(context_heads), query.Shape());
            Tensor output = project(context, W_o_, b_o_);
            output.GetSemanticArray().eval();
            save_inputs();
            // Fused backward consumes packed heads. Only RMS normalization
            // needs the raw Q/K projections, and nothing needs raw V.
            cached_Q_ = qk_norm_ ? std::move(q) : Tensor();
            cached_K_ = qk_norm_ ? std::move(k) : Tensor();
            cached_V_ = Tensor();
            cached_context_ = std::move(context);
            cached_attn_weights_ = Tensor();
            cached_self_attention_ = (&query == &key && &key == &value);
            cached_attention_dropout_ = training_ && dropout_ > 0.0f;  // regenerated from the seed, not stored
            dropout_mask_ = Tensor();
            cached_grad_key_ = Tensor();
            cached_grad_value_ = Tensor();
            cached_fused_ = true;
            return output;
        }
    }
    // Only the unfused path materializes the full score matrix.
    attention_dimensions::Elements({query.Shape()[0], static_cast<size_t>(num_heads_), query.Shape()[1],
                                    key.Shape()[1]}, "MultiHeadAttention scores");
    kh = ExpandKvHeads(kh, groups);
    vh = ExpandKvHeads(vh, groups);
    af::array scores = cyxwiz::DeviceMatMul(qh, kh, AF_MAT_NONE, AF_MAT_TRANS) * scale_;
    if (logit_softcap_ > 0.0f) {
        scores = logit_softcap_ * af::tanh(scores / logit_softcap_);
    }
    if (alibi_) {
        scores = scores + af::tile(AlibiBias(AlibiSlopes(), qh.dims(0), kh.dims(0)), af::dim4(1, 1, qh.dims(2), 1));
    }
    constexpr float absent = -std::numeric_limits<float>::infinity();
    const bool causal = fused_declared_ && fused_causal_ && mask == nullptr;
    const af::dim4 spread(1, 1, qh.dims(2), num_heads_);
    af::array excluded;
    if (mask) {
        const af::array offsets = mask->GetSemanticArray();
        scores = scores + af::tile(offsets, spread);
        excluded = offsets == absent;
    } else if (causal) {
        excluded = attention_detail::CausalExclusions(qh.dims(0), kh.dims(0), 0, fused_window_);
        scores = af::select(af::tile(excluded, spread), absent, scores);
    }
    if (lengths) {
        const af::array valid = af::reorder(lengths->Valid().GetSemanticArray(), 2, 1, 0);
        const af::array padded = af::tile(valid <= 0.5f, af::dim4(qh.dims(0)));
        scores = af::select(af::tile(padded, af::dim4(1, 1, 1, num_heads_)), absent, scores);
        excluded = mask || causal ? (af::tile(excluded, af::dim4(1, 1, qh.dims(2))) || padded) : padded;
    }
    // An unpadded causal self-attention row always sees its own key.
    // Otherwise only *mask* exclusions count, never nonfinite model logits.
    const bool may_be_empty = mask || lengths || (causal && qh.dims(0) > kh.dims(0));
    af::array row_max = af::max(scores, 1);
    af::array fully_blocked;
    if (may_be_empty) {
        fully_blocked = af::tile(af::allTrue(excluded, 1),
            af::dim4(1, 1, lengths ? 1 : qh.dims(2), num_heads_));
        row_max = af::select(fully_blocked, 0.0, row_max);
    }
    af::array exps = af::exp(scores - af::tile(row_max, af::dim4(1, kh.dims(0))));
    if (may_be_empty) {
        exps = af::select(af::tile(fully_blocked, af::dim4(1, kh.dims(0))), 0.0, exps);
    }
    af::array denominator = af::sum(exps, 1);
    if (may_be_empty) {
        denominator = af::select(fully_blocked, 1.0, denominator);
    }
    const af::array attention = exps / af::tile(denominator, af::dim4(1, kh.dims(0)));
    const bool use_dropout = training_ && dropout_ > 0.0f;
    af::array used_attention = attention;
    Tensor dropout_mask;
    if (use_dropout) {
        // Same selected-backend random stream as DropoutLayer. Cache the mask
        // before use so backward never samples a second mask.
        af::array keep = (af::randu(attention.dims(), f32) > dropout_).as(f32);
        keep.eval();
        dropout_mask = Tensor::FromSemanticArray(keep,
            {query.Shape()[1], key.Shape()[1], query.Shape()[0], static_cast<size_t>(num_heads_)});
        used_attention = attention * keep * (1.0f / (1.0f - dropout_));
    }
    Tensor context = Tensor::FromSemanticArray(JoinHeads(cyxwiz::DeviceMatMul(used_attention, vh)), query.Shape());
    Tensor output = project(context, W_o_, b_o_);
    // Realize the returned projection at the exception boundary; this is also
    // the last projection consumed by subsequent layers, not a host readback.
    output.GetSemanticArray().eval();
    cached_fused_ = false;
    save_inputs();
    cached_Q_ = std::move(q);
    cached_K_ = std::move(k);
    cached_V_ = std::move(v);
    cached_context_ = std::move(context);
    cached_attn_weights_ = Tensor::FromSemanticArray(attention,
        {query.Shape()[1], key.Shape()[1], query.Shape()[0], static_cast<size_t>(num_heads_)});
    cached_self_attention_ = (&query == &key && &key == &value);
    cached_attention_dropout_ = use_dropout;
    dropout_mask_ = std::move(dropout_mask);
    cached_grad_key_ = Tensor();
    cached_grad_value_ = Tensor();
    return output;
}

Tensor MultiHeadAttentionLayer::BackwardArrayFire(const Tensor& grad_output) {
    // Projection rows flatten B and S in the same semantic device order in
    // both directions. Weights remain [out,in], as in the native/checkpoint API.
    const auto backward_project = [this](const Tensor& input, const af::array& grad,
                                         const Tensor& weight, Tensor& grad_weight,
                                         Tensor& grad_bias) {
        const dim_t out = static_cast<dim_t>(weight.Shape()[0]);
        const dim_t rows = grad.elements() / out;
        const af::array dy = af::moddims(grad, rows, out);
        const af::array x = af::moddims(input.GetSemanticArray(), rows, embed_dim_);
        grad_weight = Tensor::FromSemanticArray(
            cyxwiz::DeviceMatMul(dy, x, AF_MAT_TRANS), weight.Shape());
        if (use_bias_) {
            grad_bias = Tensor::FromSemanticArray(af::flat(af::sum(dy, 0)),
                                                 {static_cast<size_t>(out)});
        }
        return Tensor::FromSemanticArray(
            af::moddims(cyxwiz::DeviceMatMul(dy, weight.GetSemanticArray()), input.GetSemanticArray().dims()),
            input.Shape());
    };
    const int groups = num_heads_ / num_kv_heads_;
    Tensor gwo, gbo, gwq, gbq, gwk, gbk, gwv, gbv;
    const Tensor dc = backward_project(cached_context_, grad_output.GetSemanticArray(), W_o_, gwo, gbo);
    const af::array dch = SplitHeads(dc.GetSemanticArray(), head_dim_, num_heads_);
    // Fused backward already has the rotated heads. Only RMS backward
    // needs the unscaled normalized projections on both routes.
    af::array q, k, q_n, k_n, q_inv_rms, k_inv_rms;
    if (!cached_fused_ || qk_norm_) {
        q = SplitHeads(cached_Q_.GetSemanticArray(), head_dim_, num_heads_);
        k = SplitHeads(cached_K_.GetSemanticArray(), head_dim_, num_kv_heads_);
    }
    if (qk_norm_) {
        q_n = RmsNormalizeHeads(q, qk_norm_eps_, q_inv_rms);
        k_n = RmsNormalizeHeads(k, qk_norm_eps_, k_inv_rms);
    }
    if (!cached_fused_) {
        if (qk_norm_) {
            q = q_n * TileHeadGamma(q_norm_gamma_, q_n);
            k = k_n * TileHeadGamma(k_norm_gamma_, k_n);
        }
        if (rope_) {
            q = ApplyRotary(q, rope_base_, 1.0f, RotaryDims());
            k = ApplyRotary(k, rope_base_, 1.0f, RotaryDims());
        }
    }
    af::array dq_heads, dk_heads, dv_heads;
    if (cached_fused_) {
        // Fused backward: recomputes probabilities from Q, K and the saved
        // log-sum-exp; dK/dV come back already summed per kv head.
        const size_t d = static_cast<size_t>(head_dim_);
        const size_t batch = cached_query_.Shape()[0], sq = cached_query_.Shape()[1], sk = cached_key_.Shape()[1];
        AttentionProviderShape shape;
        shape.batch = batch;
        shape.heads = static_cast<size_t>(num_heads_);
        shape.kv_heads = static_cast<size_t>(num_kv_heads_);
        shape.seq = sq;
        shape.kv_seq = sk;
        shape.head_dim = d;
        shape.causal = fused_causal_;
        shape.sliding_window = fused_window_ > 0 ? static_cast<size_t>(fused_window_) : 0;
        shape.logit_softcap = logit_softcap_;
        shape.softmax_scale = scale_;
        shape.alibi = alibi_;
        shape.training = true;
        shape.key_lengths = cached_fused_has_lengths_;
        if (cached_attention_dropout_) {
            shape.attention_dropout = dropout_;
            shape.dropout_seed = fused_dropout_seed_;
        }
        const NeuralOpRequest request =
            AttentionProviderRequest(NeuralOp::AttentionBackward, CaptureCurrentNeuralDeviceTarget(), shape);
        const Tensor grad_heads = Tensor::FromSemanticArray(af::reorder(dch, 1, 0, 2, 3),
                                                            {d, sq, batch, request.heads});
        std::vector<const Tensor*> inputs{&cached_fused_q_, &cached_fused_k_, &cached_fused_v_,
                                          &cached_fused_o_, &grad_heads, &cached_fused_lse_};
        if (alibi_) inputs.push_back(&fused_slopes_);
        if (cached_fused_has_lengths_) inputs.push_back(&cached_fused_lengths_);
        std::vector<Tensor> grads;
        // The forward cached only the fused state: there is no ArrayFire
        // backward to fall back to.
        if (!DispatchNeuralProviderOp(request, "MultiHeadAttention", [&](INeuralNetworkProvider& provider) {
                return ExecuteNeuralOpOnDevice(
                    provider, request, inputs,
                    {{d, sq, batch, request.heads}, {d, sk, batch, request.kv_heads}, {d, sk, batch, request.kv_heads},
                     {sq, batch, request.heads}},
                    grads);
            })) {
            throw std::runtime_error("MultiHeadAttention: the fused attention backward did not run on a provider");
        }
        dq_heads = af::reorder(grads[0].GetSemanticArray(), 1, 0, 2, 3);
        dk_heads = af::reorder(grads[1].GetSemanticArray(), 1, 0, 2, 3);
        dv_heads = af::reorder(grads[2].GetSemanticArray(), 1, 0, 2, 3);
    } else {
    k = ExpandKvHeads(k, groups);
    const af::array v = ExpandKvHeads(SplitHeads(cached_V_.GetSemanticArray(), head_dim_, num_kv_heads_), groups);
    const af::array a = cached_attn_weights_.GetSemanticArray();
    af::array da = cyxwiz::DeviceMatMul(dch, v, AF_MAT_NONE, AF_MAT_TRANS);
    af::array used_attention = a;
    if (cached_attention_dropout_) {
        const af::array multiplier = dropout_mask_.GetSemanticArray() * (1.0f / (1.0f - dropout_));
        da = da * multiplier;
        used_attention = a * multiplier;
    }
    af::array ds = a * (da - af::tile(af::sum(a * da, 1), af::dim4(1, k.dims(0)))) * scale_;
    if (logit_softcap_ > 0.0f) {
        // scores = cap * tanh(raw / cap): d raw = d scores * (1 - tanh^2).
        const af::array t = af::tanh(cyxwiz::DeviceMatMul(q, k, AF_MAT_NONE, AF_MAT_TRANS) * (scale_ / logit_softcap_));
        ds = ds * (1.0f - t * t);
    }
    dq_heads = cyxwiz::DeviceMatMul(ds, k);
    dk_heads = ReduceKvHeads(cyxwiz::DeviceMatMul(ds, q, AF_MAT_TRANS), groups);
    dv_heads = ReduceKvHeads(cyxwiz::DeviceMatMul(used_attention, dch, AF_MAT_TRANS), groups);
    }
    if (rope_) {
        dq_heads = ApplyRotary(dq_heads, rope_base_, -1.0f, RotaryDims());
        dk_heads = ApplyRotary(dk_heads, rope_base_, -1.0f, RotaryDims());
    }
    af::array grad_q_gamma, grad_k_gamma;
    if (qk_norm_) {
        dq_heads = RmsNormalizeHeadsBackward(dq_heads, q_n, q_inv_rms, q_norm_gamma_, grad_q_gamma);
        dk_heads = RmsNormalizeHeadsBackward(dk_heads, k_n, k_inv_rms, k_norm_gamma_, grad_k_gamma);
        grad_q_gamma.eval();
        grad_k_gamma.eval();
    }
    Tensor dq = backward_project(cached_query_, JoinHeads(dq_heads), W_q_, gwq, gbq);
    Tensor dk = backward_project(cached_key_, JoinHeads(dk_heads), W_k_, gwk, gbk);
    Tensor dv = backward_project(cached_value_, JoinHeads(dv_heads), W_v_, gwv, gbv);
    Tensor result = dq;
    if (cached_self_attention_) {
        result = Tensor::FromSemanticArray(
            dq.GetSemanticArray() + dk.GetSemanticArray() + dv.GetSemanticArray(), dq.Shape());
    }
    // Bias reductions and the returned residual sum are lazy. Realize them
    // before publishing gradients, so fallback cannot expose partial results.
    result.GetSemanticArray().eval();
    if (use_bias_) {
        gbo.GetSemanticArray().eval();
        gbq.GetSemanticArray().eval();
        gbk.GetSemanticArray().eval();
        gbv.GetSemanticArray().eval();
    }
    grad_W_o_ = std::move(gwo); grad_b_o_ = std::move(gbo);
    grad_W_q_ = std::move(gwq); grad_b_q_ = std::move(gbq);
    grad_W_k_ = std::move(gwk); grad_b_k_ = std::move(gbk);
    grad_W_v_ = std::move(gwv); grad_b_v_ = std::move(gbv);
    if (qk_norm_) {
        const std::vector<size_t> gamma_shape{static_cast<size_t>(head_dim_)};
        grad_q_norm_gamma_ = Tensor::FromSemanticArray(grad_q_gamma, gamma_shape);
        grad_k_norm_gamma_ = Tensor::FromSemanticArray(grad_k_gamma, gamma_shape);
    }
    // Self-attention's are in the result already
    cached_grad_key_ = cached_self_attention_ ? Tensor() : std::move(dk);
    cached_grad_value_ = cached_self_attention_ ? Tensor() : std::move(dv);
    return result;
}

namespace {

// A cached step works on whole steps of positions, so its arrays have the same
// sizes for 64 tokens. Arrays one position longer for every token would fit no
// buffer that came free, and all of them would be kept.
constexpr dim_t kKvCacheStep = 64;

// The key or value cache [positions, head_dim, batch, heads] with `fresh`
// written after its first `held` positions. It has room for more than it holds,
// zeros, and doubles when that is used up.
Tensor ExtendKvCache(Tensor& cache, const af::array& fresh, dim_t held) {
    af::array room = held > 0 ? cache.GetSemanticArray() : af::array();
    cache = Tensor();  // the only owner now, so the write below is in place
    const dim_t total = held + fresh.dims(0);
    if (held == 0 || room.dims(0) < total) {
        dim_t positions = kKvCacheStep;
        while (positions < total) positions *= 2;
        af::array larger = af::constant(0.0f, af::dim4(positions, fresh.dims(1), fresh.dims(2), fresh.dims(3)), f32);
        larger.eval();
        if (held > 0) larger(af::seq(static_cast<double>(held)), af::span, af::span, af::span) =
            room(af::seq(static_cast<double>(held)), af::span, af::span, af::span);
        room = larger;
    }
    room(af::seq(static_cast<double>(held), static_cast<double>(total - 1)), af::span, af::span, af::span) = fresh;
    room.eval();
    return Tensor::FromSemanticArray(room, {static_cast<size_t>(room.dims(0)), static_cast<size_t>(room.dims(1)),
                                            static_cast<size_t>(room.dims(2)), static_cast<size_t>(room.dims(3))});
}

af::array FirstPositions(const Tensor& cache, dim_t count) {
    return cache.GetSemanticArray()(af::seq(static_cast<double>(count)), af::span, af::span, af::span);
}

// A copy of the last `count` positions, so the cache does not keep the rest alive.
Tensor LastPositions(const af::array& all, dim_t count) {
    const dim_t total = all.dims(0);
    af::array last = all(af::seq(static_cast<double>(total - count), static_cast<double>(total - 1)),
                         af::span, af::span, af::span).copy();
    last.eval();
    return Tensor::FromSemanticArray(last, {static_cast<size_t>(count), static_cast<size_t>(all.dims(1)),
                                            static_cast<size_t>(all.dims(2)), static_cast<size_t>(all.dims(3))});
}

}  // namespace

Tensor MultiHeadAttentionLayer::ForwardIncrementalArrayFire(const Tensor& input) {
    const auto project = [this](const Tensor& x_tensor, const Tensor& weight, const Tensor& bias) {
        const af::array x = x_tensor.GetSemanticArray();
        const dim_t rows = x.elements() / embed_dim_;
        const dim_t out = static_cast<dim_t>(weight.Shape()[0]);
        af::array result = cyxwiz::DeviceMatMul(af::moddims(x, rows, embed_dim_), weight.GetSemanticArray(),
                                      AF_MAT_NONE, AF_MAT_TRANS);
        if (use_bias_) {
            result = result + af::tile(af::moddims(bias.GetSemanticArray(), 1, out), af::dim4(rows));
        }
        return af::moddims(result, af::dim4(x.dims(0), x.dims(1), out));
    };
    const auto& shape = input.Shape();
    if (input.GetDataType() != DataType::Float32 || shape.size() != 3 || shape[2] != static_cast<size_t>(embed_dim_)) {
        throw std::runtime_error("MultiHeadAttention incremental input must be Float32 [batch, seq_len, embed_dim]");
    }
    if (!shape[0] || !shape[1] || shape[1] > (std::numeric_limits<size_t>::max)() - incremental_offset_)
        throw std::invalid_argument("MultiHeadAttention incremental position count is invalid");
    const size_t next_position = incremental_offset_ + shape[1];
    // The cache may have room for more than it holds; with a window it may hold less than came before.
    const size_t history = incremental_offset_ ? (std::min)(cache_k_.Shape().at(0), incremental_offset_) : 0;
    if (history < incremental_offset_ &&
        (incremental_window_ <= 0 || history < static_cast<size_t>(incremental_window_ - 1))) {
        throw std::invalid_argument("MultiHeadAttention wider window needs discarded history, reset the KV cache");
    }
    // The attention mask uses signed 32-bit local positions. RoPE uses
    // absolute positions, even after older keys fall outside the window.
    const size_t local_count = history + shape[1];
    if (local_count > static_cast<size_t>((std::numeric_limits<int>::max)()) ||
        next_position > static_cast<size_t>((std::numeric_limits<dim_t>::max)()))
        throw std::invalid_argument("MultiHeadAttention incremental position exceeds the device index range");
    attention_dimensions::Elements({shape[0], local_count, shape[2]}, "Attention KV cache");
    const dim_t offset = static_cast<dim_t>(incremental_offset_);
    const dim_t new_positions = static_cast<dim_t>(shape[1]);
    const int groups = num_heads_ / num_kv_heads_;
    af::array qh = SplitHeads(project(input, W_q_, b_q_), head_dim_, num_heads_);
    af::array kh = SplitHeads(project(input, W_k_, b_k_), head_dim_, num_kv_heads_);
    af::array vh = SplitHeads(project(input, W_v_, b_v_), head_dim_, num_kv_heads_);
    if (qk_norm_) {
        af::array inv_rms;
        qh = RmsNormalizeHeads(qh, qk_norm_eps_, inv_rms) * TileHeadGamma(q_norm_gamma_, qh);
        kh = RmsNormalizeHeads(kh, qk_norm_eps_, inv_rms) * TileHeadGamma(k_norm_gamma_, kh);
    }
    if (rope_) {
        qh = ApplyRotary(qh, rope_base_, 1.0f, RotaryDims(), offset);
        kh = ApplyRotary(kh, rope_base_, 1.0f, RotaryDims(), offset);
    }
    if (offset > 0 && cache_k_.GetSemanticArray().dims(2) != kh.dims(2)) {
        throw std::runtime_error("MultiHeadAttention incremental batch size changed within a sequence");
    }
    const dim_t held = static_cast<dim_t>(history);
    const dim_t total = held + new_positions;
    // What the next step can still see. A window counts the current position;
    // one row stays for a unit window, so that step can check the batch size.
    const dim_t kept = incremental_window_ > 0 ? std::max<dim_t>(incremental_window_ - 1, 1) : total;
    af::array keys, values;
    dim_t read = total;
    cache_positions_ = 0;  // nothing valid is held if a write fails
    if (total <= kept) {
        cache_k_ = ExtendKvCache(cache_k_, kh, held);
        cache_v_ = ExtendKvCache(cache_v_, vh, held);
        // The causal rule hides the room after the last position
        read = (total + kKvCacheStep - 1) / kKvCacheStep * kKvCacheStep;
        keys = FirstPositions(cache_k_, read);
        values = FirstPositions(cache_v_, read);
    } else {
        keys = held > 0 ? af::join(0, FirstPositions(cache_k_, held), kh) : kh;
        values = held > 0 ? af::join(0, FirstPositions(cache_v_, held), vh) : vh;
        cache_k_ = LastPositions(keys, kept);
        cache_v_ = LastPositions(values, kept);
    }
    cache_positions_ = next_position;
    af::array fused_context;
    if (fused_declared_ &&
        TryFusedAttention(&qh, &keys, &values, shape[0], static_cast<size_t>(new_positions),
                          static_cast<size_t>(read), history, true, incremental_window_,
                          nullptr, &fused_context)) {
        const af::array output = project(Tensor::FromSemanticArray(JoinHeads(fused_context), shape), W_o_, b_o_);
        output.eval();
        return Tensor::FromSemanticArray(output, shape);
    }
    attention_dimensions::Elements({shape[0], static_cast<size_t>(num_heads_), shape[1],
                                    static_cast<size_t>(read)}, "Incremental attention scores");
    const af::array k_all = ExpandKvHeads(keys, groups);
    const af::array v_all = ExpandKvHeads(values, groups);
    af::array scores = cyxwiz::DeviceMatMul(qh, k_all, AF_MAT_NONE, AF_MAT_TRANS) * scale_;
    if (logit_softcap_ > 0.0f) {
        scores = logit_softcap_ * af::tanh(scores / logit_softcap_);
    }
    if (alibi_) {
        scores = scores + af::tile(AlibiBias(AlibiSlopes(), new_positions, read, held), af::dim4(1, 1, qh.dims(2), 1));
    }
    const af::array hidden = attention_detail::CausalExclusions(new_positions, read, held, incremental_window_);
    scores = af::select(af::tile(hidden, af::dim4(1, 1, qh.dims(2), num_heads_)),
                        -std::numeric_limits<float>::infinity(), scores);
    const af::array row_max = af::max(scores, 1);
    const af::array exps = af::exp(scores - af::tile(row_max, af::dim4(1, read)));
    const af::array attention = exps / af::tile(af::sum(exps, 1), af::dim4(1, read));
    const af::array context = JoinHeads(cyxwiz::DeviceMatMul(attention, v_all));
    const af::array output = project(Tensor::FromSemanticArray(context, shape), W_o_, b_o_);
    output.eval();
    return Tensor::FromSemanticArray(output, shape);
}

} // namespace cyxwiz
