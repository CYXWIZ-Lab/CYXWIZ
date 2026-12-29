#include "cyxwiz/layers/normalization.h"
#include "layer_arrayfire_utils.h"
#include "layer_utils.h"
#include "sequence_steps_mask.h"
#include "sequence_time_axis.h"
#include "../arrayfire_eval.h"
#include "../arrayfire_host_values.h"

#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

#include <spdlog/spdlog.h>

#ifdef max
#undef max
#endif
#ifdef min
#undef min
#endif

namespace cyxwiz {

namespace {

// Semantic [H, W, C, B] as [H*W*B, C]: one column per channel.
af::array ChannelColumns(const af::array& x) {
    const af::dim4 d = x.dims();
    return af::moddims(af::reorder(x, 0, 1, 3, 2), d[0] * d[1] * d[3], d[2]);
}

af::array FromChannelColumns(const af::array& columns, const af::dim4& d) {
    return af::reorder(af::moddims(columns, d[0], d[1], d[3], d[2]), 0, 1, 3, 2);
}

af::array ChannelRow(const Tensor& vector) {
    return af::moddims(vector.GetSemanticArray(), 1, vector.GetSemanticArray().elements());
}

}  // namespace

BatchNorm2DLayer::BatchNorm2DLayer(int num_features, float eps, float momentum)
    : num_features_(num_features), eps_(eps), momentum_(momentum) {
    if (num_features_ <= 0 || !std::isfinite(eps_) || eps_ <= 0.0f || !std::isfinite(momentum_) ||
        momentum_ < 0.0f || momentum_ > 1.0f) {
        throw std::invalid_argument("BatchNorm2D requires positive features/eps and momentum in [0, 1]");
    }

    // Initialize gamma (scale) to ones
    gamma_ = Tensor::Ones({static_cast<size_t>(num_features)});

    // Initialize beta (shift) to zeros
    beta_ = Tensor::Zeros({static_cast<size_t>(num_features)});

    // Initialize running statistics
    running_mean_ = Tensor::Zeros({static_cast<size_t>(num_features)});
    running_var_ = Tensor::Ones({static_cast<size_t>(num_features)});

    // Initialize gradient accumulators
    grad_gamma_ = Tensor::Zeros({static_cast<size_t>(num_features)});
    grad_beta_ = Tensor::Zeros({static_cast<size_t>(num_features)});
}

Tensor BatchNorm2DLayer::Forward(const Tensor& input) {
    // A failed forward must not leave the previous batch available to backward.
    normalized_ = Tensor();
    std_inv_ = Tensor();

    ValidateSpatial4DInput(input, "BatchNorm2D");
    if (gamma_.GetDataType() != DataType::Float32 || beta_.GetDataType() != DataType::Float32 ||
        running_mean_.GetDataType() != DataType::Float32 || running_var_.GetDataType() != DataType::Float32) {
        throw std::runtime_error("BatchNorm2D forward requires Float32 parameters");
    }
    const std::vector<size_t> channel_shape{static_cast<size_t>(num_features_)};
    if (gamma_.Shape() != channel_shape || beta_.Shape() != channel_shape ||
        running_mean_.Shape() != channel_shape || running_var_.Shape() != channel_shape) {
        throw std::runtime_error("BatchNorm2D forward parameter shape mismatch");
    }

    const size_t channels = input.Shape()[2];
    if (channels != static_cast<size_t>(num_features_)) {
        throw std::runtime_error("BatchNorm2D forward channel mismatch");
    }

    try {
        const af::array x4 = input.GetSemanticArray();
        const af::array x = ChannelColumns(x4);
        const af::dim4 down(x.dims(0));
        af::array mean, var;
        if (training_) {
            mean = af::mean(x, 0);
            const af::array centered = x - af::tile(mean, down);
            var = af::mean(centered * centered, 0);
        } else {
            mean = ChannelRow(running_mean_);
            var = ChannelRow(running_var_);
        }
        const af::array inverse = 1.0f / af::sqrt(var + eps_);
        const af::array normalized = (x - af::tile(mean, down)) * af::tile(inverse, down);
        const af::array y = normalized * af::tile(ChannelRow(gamma_), down) + af::tile(ChannelRow(beta_), down);
        const af::array y4 = FromChannelColumns(y, x4.dims());
        const af::array normalized4 = FromChannelColumns(normalized, x4.dims());
        EvalArrays(y4, normalized4);
        Tensor output = Tensor::FromSemanticArray(y4, input.Shape());
        // Publish state only once every device result exists.
        if (training_) {
            const af::array next_mean = af::flat((1.0f - momentum_) * ChannelRow(running_mean_) + momentum_ * mean);
            // PyTorch keeps the unbiased variance in the running estimate.
            const dim_t count = x.dims(0);
            const float unbiased = count > 1 ? static_cast<float>(count) / static_cast<float>(count - 1) : 1.0f;
            const af::array next_var =
                af::flat((1.0f - momentum_) * ChannelRow(running_var_) + momentum_ * unbiased * var);
            // Evaluated here: left lazy, each estimate is an expression over
            // the previous one, a kernel that grows every batch.
            EvalArrays(next_mean, next_var);
            running_mean_ = Tensor::FromSemanticArray(next_mean, channel_shape);
            running_var_ = Tensor::FromSemanticArray(next_var, channel_shape);
        }
        std_inv_ = Tensor::FromSemanticArray(af::flat(inverse), channel_shape);
        normalized_ = Tensor::FromSemanticArray(normalized4, input.Shape());
        forward_training_ = training_;
        return output;
    } catch (const af::exception& e) {
        throw std::runtime_error(DeviceError("BatchNorm2DLayer::Forward", e));
    }
}

Tensor BatchNorm2DLayer::Backward(const Tensor& grad_output) {
    if (normalized_.Shape().size() != 4)
        throw std::logic_error("BatchNorm2DLayer::Backward requires a successful Forward call");
    if (grad_output.GetDataType() != DataType::Float32 ||
        normalized_.GetDataType() != DataType::Float32 ||
        std_inv_.GetDataType() != DataType::Float32 ||
        gamma_.GetDataType() != DataType::Float32) {
        throw std::runtime_error("BatchNorm2D backward requires Float32 tensors");
    }
    if (grad_output.Shape() != normalized_.Shape()) {
        throw std::runtime_error("BatchNorm2D backward gradient/cache shape mismatch");
    }

    const size_t channels = normalized_.Shape()[2];
    const std::vector<size_t> channel_shape{channels};
    if (channels != static_cast<size_t>(num_features_) ||
        gamma_.Shape() != channel_shape || std_inv_.Shape() != channel_shape) {
        throw std::runtime_error("BatchNorm2D backward parameter/cache shape mismatch");
    }

    try {
        const af::array dy4 = grad_output.GetSemanticArray();
        const af::array dy = ChannelColumns(dy4);
        const af::array normalized = ChannelColumns(normalized_.GetSemanticArray());
        const af::dim4 down(dy.dims(0));
        const float count = static_cast<float>(dy.dims(0));
        const af::array sum_dy = af::sum(dy, 0);
        const af::array sum_dy_norm = af::sum(dy * normalized, 0);
        // Batch statistics depend on every element, running ones are constants:
        // in eval the input gradient is only the per-channel scale.
        const af::array dx = forward_training_
            ? af::tile(ChannelRow(gamma_) * ChannelRow(std_inv_) / count, down) *
                  (count * dy - af::tile(sum_dy, down) - normalized * af::tile(sum_dy_norm, down))
            : dy * af::tile(ChannelRow(gamma_) * ChannelRow(std_inv_), down);
        const af::array dx4 = FromChannelColumns(dx, dy4.dims());
        dx4.eval();
        Tensor grad_input = Tensor::FromSemanticArray(dx4, grad_output.Shape());
        grad_gamma_ = Tensor::FromSemanticArray(af::flat(sum_dy_norm), channel_shape);
        grad_beta_ = Tensor::FromSemanticArray(af::flat(sum_dy), channel_shape);
        return grad_input;
    } catch (const af::exception& e) {
        throw std::runtime_error(DeviceError("BatchNorm2DLayer::Backward", e));
    }
}

std::map<std::string, Tensor> BatchNorm2DLayer::GetParameters() {
    std::map<std::string, Tensor> params;
    params["gamma"] = gamma_;
    params["beta"] = beta_;
    params["running_mean"] = running_mean_;
    params["running_var"] = running_var_;
    params["grad_gamma"] = grad_gamma_;
    params["grad_beta"] = grad_beta_;
    return params;
}

void BatchNorm2DLayer::SetParameters(const std::map<std::string, Tensor>& params) {
    const std::pair<const char*, Tensor*> targets[] = {
        {"gamma", &gamma_}, {"beta", &beta_}, {"running_mean", &running_mean_}, {"running_var", &running_var_}};
    const std::vector<size_t> channels{static_cast<size_t>(num_features_)};
    bool changed = false;
    for (const auto& entry : targets) {
        const auto it = params.find(entry.first);
        if (it == params.end()) continue;
        if (it->second.GetDataType() != DataType::Float32 || it->second.Shape() != channels)
            throw std::invalid_argument(std::string("BatchNorm2D: ") + entry.first + " must be Float32 [" +
                                        std::to_string(num_features_) + "]");
        changed = true;
    }
    if (!changed) return;
    normalized_ = Tensor();
    std_inv_ = Tensor();
    for (const auto& [key, target] : targets) {
        const auto it = params.find(key);
        if (it != params.end()) *target = it->second;
    }
}

// ============================================================================
// SequenceBatchNormLayer: BatchNorm1d on [L, C, N] over each row's own steps
// ============================================================================

namespace {

// A [C] vector as [1, C, 1], the channel axis of [L, C, N].
af::array ChannelAxis(const Tensor& vector, af::dtype type) {
    const af::array values = vector.GetSemanticArray();
    return af::moddims(values, 1, values.elements(), 1).as(type);
}

af::array OverSteps(const af::array& per_channel, dim_t steps, dim_t batch) {
    return af::tile(per_channel, static_cast<unsigned>(steps), 1, static_cast<unsigned>(batch));
}

// Sum over the steps and the rows: [L, C, N] -> [1, C, 1].
af::array SumPerChannel(const af::array& x) { return af::sum(af::sum(x, 0), 2); }

}  // namespace

SequenceBatchNormLayer::SequenceBatchNormLayer(int num_features, float eps, float momentum, SequenceTimeAxis axis)
    : num_features_(num_features), eps_(eps), momentum_(momentum), axis_(axis) {
    if (num_features_ <= 0 || !std::isfinite(eps_) || eps_ <= 0.0f || !std::isfinite(momentum_) ||
        momentum_ < 0.0f || momentum_ > 1.0f) {
        throw std::invalid_argument("SequenceBatchNorm requires positive features and eps, and momentum in [0, 1]");
    }
    const std::vector<size_t> channels{static_cast<size_t>(num_features)};
    gamma_ = Tensor::Ones(channels);
    beta_ = Tensor::Zeros(channels);
    running_mean_ = Tensor::Zeros(channels);
    running_var_ = Tensor::Ones(channels);
    grad_gamma_ = Tensor::Zeros(channels);
    grad_beta_ = Tensor::Zeros(channels);
}

Tensor SequenceBatchNormLayer::Forward(const Tensor& input) {
    has_forward_ = false;
    if (axis_ == SequenceTimeAxis::TimeFirst) return ForwardTimeFirst(input);
    return TimeFirstToBatchFirst(ForwardTimeFirst(BatchFirstToTimeFirst(input, "SequenceBatchNorm")));
}

Tensor SequenceBatchNormLayer::ForwardTimeFirst(const Tensor& input) {
    forward_lengths_.reset();
    const auto& shape = input.Shape();
    if (input.GetDataType() != DataType::Float32 || shape.size() != 3 || shape[0] == 0 || shape[2] == 0 ||
        shape[1] != static_cast<size_t>(num_features_)) {
        throw std::invalid_argument("SequenceBatchNorm: input must be Float32 [L, " + std::to_string(num_features_) +
                                    ", N]");
    }
    const std::vector<size_t> channel_shape{static_cast<size_t>(num_features_)};
    for (const Tensor* parameter : {&gamma_, &beta_, &running_mean_, &running_var_}) {
        if (parameter->GetDataType() != DataType::Float32 || parameter->Shape() != channel_shape)
            throw std::runtime_error("SequenceBatchNorm: its parameters must be Float32 [" +
                                     std::to_string(num_features_) + "]");
    }
    const auto steps = static_cast<dim_t>(shape[0]);
    const auto channels = static_cast<dim_t>(shape[1]);
    const auto batch = static_cast<dim_t>(shape[2]);
    try {
        const af::dtype wide = DeviceHasDouble() ? f64 : f32;
        const af::array x = input.GetSemanticArray().as(wide);
        // The real steps (none of the padding is read: selected out).
        af::array real;
        af::array count;  // [1, C, 1]: R
        if (lengths_) {
            real = TimeFirstRealSteps(*lengths_, steps, channels, batch, "SequenceBatchNorm");
            count = SumPerChannel(real.as(wide));
        } else {
            count = af::constant(static_cast<double>(steps * batch), af::dim4(1, channels, 1), wide);
        }
        const af::array divisor = af::max(count, 1.0);
        af::array mean = ChannelAxis(running_mean_, wide);
        af::array var = ChannelAxis(running_var_, wide);
        if (training_) {
            mean = SumPerChannel(lengths_ ? af::select(real, x, 0.0) : x) / divisor;
            af::array centred = x - OverSteps(mean, steps, batch);
            if (lengths_) centred = af::select(real, centred, 0.0);
            var = SumPerChannel(centred * centred) / divisor;
        }
        const af::array inverse = 1.0 / af::sqrt(var + static_cast<double>(eps_));
        af::array normalized = (x - OverSteps(mean, steps, batch)) * OverSteps(inverse, steps, batch);
        af::array y = normalized * OverSteps(ChannelAxis(gamma_, wide), steps, batch) +
                      OverSteps(ChannelAxis(beta_, wide), steps, batch);
        if (lengths_) {
            normalized = af::select(real, normalized, 0.0);
            y = af::select(real, y, 0.0);
        }
        const af::array y32 = y.as(f32);
        const af::array normalized32 = normalized.as(f32);
        EvalArrays(y32, normalized32);
        // Publish state only once every device result exists.
        if (training_) {
            // torch keeps the unbiased variance (R / (R - 1)) in the running
            // estimate; one real step in all keeps the factor 1, and a batch
            // with none leaves the estimates as they are.
            const af::array unbiased = af::select(count > 1.0, count / af::max(count - 1.0, 1.0), 1.0);
            const af::array old_mean = ChannelAxis(running_mean_, wide);
            const af::array old_var = ChannelAxis(running_var_, wide);
            af::array next_mean = (1.0 - momentum_) * old_mean + momentum_ * mean;
            af::array next_var = (1.0 - momentum_) * old_var + momentum_ * unbiased * var;
            next_mean = af::flat(af::select(count > 0.0, next_mean, old_mean)).as(f32);
            next_var = af::flat(af::select(count > 0.0, next_var, old_var)).as(f32);
            // Evaluated here: left lazy, each estimate would be an expression
            // over every batch so far (arrayfire_eval.h).
            EvalArrays(next_mean, next_var);
            running_mean_ = Tensor::FromSemanticArray(next_mean, channel_shape);
            running_var_ = Tensor::FromSemanticArray(next_var, channel_shape);
        }
        af::array inverse32 = af::flat(inverse).as(f32);
        inverse32.eval();
        std_inv_ = Tensor::FromSemanticArray(inverse32, channel_shape);
        normalized_ = Tensor::FromSemanticArray(normalized32, shape);
        forward_lengths_ = lengths_;
        forward_training_ = training_;
        has_forward_ = true;
        return Tensor::FromSemanticArray(y32, shape);
    } catch (const af::exception& e) {
        throw std::runtime_error(DeviceError("SequenceBatchNormLayer::Forward", e));
    }
}

Tensor SequenceBatchNormLayer::Backward(const Tensor& grad_output) {
    if (!has_forward_) throw std::logic_error("SequenceBatchNormLayer::Backward requires a successful Forward call");
    if (axis_ == SequenceTimeAxis::TimeFirst) return BackwardTimeFirst(grad_output);
    return TimeFirstToBatchFirst(BackwardTimeFirst(BatchFirstToTimeFirst(grad_output, "SequenceBatchNorm")));
}

Tensor SequenceBatchNormLayer::BackwardTimeFirst(const Tensor& grad_output) {
    if (grad_output.GetDataType() != DataType::Float32 || grad_output.Shape() != normalized_.Shape())
        throw std::invalid_argument("SequenceBatchNorm: the gradient must be Float32 shaped as the last Forward's input");
    const auto& shape = grad_output.Shape();
    const auto steps = static_cast<dim_t>(shape[0]);
    const auto channels = static_cast<dim_t>(shape[1]);
    const auto batch = static_cast<dim_t>(shape[2]);
    const std::vector<size_t> channel_shape{static_cast<size_t>(num_features_)};
    try {
        const af::dtype wide = DeviceHasDouble() ? f64 : f32;
        af::array dy = grad_output.GetSemanticArray().as(wide);
        af::array real;
        af::array count;
        if (forward_lengths_) {
            // No gradient comes from a padded step, whatever the caller sent.
            real = TimeFirstRealSteps(*forward_lengths_, steps, channels, batch, "SequenceBatchNorm");
            dy = af::select(real, dy, 0.0);
            count = SumPerChannel(real.as(wide));
        } else {
            count = af::constant(static_cast<double>(steps * batch), af::dim4(1, channels, 1), wide);
        }
        const af::array normalized = normalized_.GetSemanticArray().as(wide);  // 0 at the padding
        const af::array sum_dy = SumPerChannel(dy);
        const af::array sum_dy_normalized = SumPerChannel(dy * normalized);
        const af::array scale = ChannelAxis(gamma_, wide) * ChannelAxis(std_inv_, wide);
        // Batch statistics depend on every real step; running ones (eval)
        // are constants, so the input gradient is only the per-channel scale.
        af::array dx;
        if (forward_training_) {
            const af::array divisor = af::max(count, 1.0);
            dx = OverSteps(scale / divisor, steps, batch) *
                 (OverSteps(divisor, steps, batch) * dy - OverSteps(sum_dy, steps, batch) -
                  normalized * OverSteps(sum_dy_normalized, steps, batch));
        } else {
            dx = dy * OverSteps(scale, steps, batch);
        }
        if (forward_lengths_) dx = af::select(real, dx, 0.0);
        af::array dx32 = dx.as(f32);
        af::array grad_gamma = af::flat(sum_dy_normalized).as(f32);
        af::array grad_beta = af::flat(sum_dy).as(f32);
        dx32.eval();  // apart: arrays evaluated together must have one shape
        EvalArrays(grad_gamma, grad_beta);
        grad_gamma_ = Tensor::FromSemanticArray(grad_gamma, channel_shape);
        grad_beta_ = Tensor::FromSemanticArray(grad_beta, channel_shape);
        return Tensor::FromSemanticArray(dx32, shape);
    } catch (const af::exception& e) {
        throw std::runtime_error(DeviceError("SequenceBatchNormLayer::Backward", e));
    }
}

std::map<std::string, Tensor> SequenceBatchNormLayer::GetParameters() {
    return {{"gamma", gamma_},           {"beta", beta_},
            {"running_mean", running_mean_}, {"running_var", running_var_},
            {"grad_gamma", grad_gamma_}, {"grad_beta", grad_beta_}};
}

void SequenceBatchNormLayer::SetParameters(const std::map<std::string, Tensor>& params) {
    const std::pair<const char*, Tensor*> targets[] = {
        {"gamma", &gamma_}, {"beta", &beta_}, {"running_mean", &running_mean_}, {"running_var", &running_var_}};
    for (const auto& [key, target] : targets) {
        const auto it = params.find(key);
        if (it != params.end()) *target = it->second;
    }
    has_forward_ = false;
}

} // namespace cyxwiz
