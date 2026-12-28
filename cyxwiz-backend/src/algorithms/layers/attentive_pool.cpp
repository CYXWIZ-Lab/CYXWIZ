#include "cyxwiz/layers/linear.h"
#include "cyxwiz/layers/pooling.h"

#include "../arrayfire_matmul.h"
#include "layer_arrayfire_utils.h"
#include "sequence_steps_mask.h"

#include <arrayfire.h>

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace cyxwiz {
namespace {

[[noreturn]] void ThrowAttentivePoolDeviceError(const char* operation, const af::exception& error) {
    throw std::runtime_error(std::string(operation) + " failed on the ArrayFire device: " + error.what());
}

struct AttentivePoolDims {
    dim_t n = 0, t = 0, c = 0;
};

AttentivePoolDims AttentivePoolDimsOf(const std::vector<size_t>& shape, SequenceTimeAxis axis) {
    const auto dim = [&](size_t i) { return static_cast<dim_t>(shape[i]); };
    if (axis == SequenceTimeAxis::TimeFirst) return {dim(2), dim(0), dim(1)};
    return {dim(0), dim(1), dim(2)};
}

// One value per row and channel [N,C], laid over the row's steps [N,T,C].
af::array OverSteps(const af::array& rows, dim_t steps) {
    return af::tile(af::moddims(rows, rows.dims(0), 1, rows.dims(1)), 1, static_cast<unsigned>(steps));
}

af::array Columns(const af::array& matrix, dim_t first, dim_t end) {
    return matrix(af::span, af::seq(static_cast<double>(first), static_cast<double>(end - 1)));
}

void TakeParameter(const std::map<std::string, Tensor>& params, const char* name, Tensor& held) {
    const auto found = params.find(name);
    if (found == params.end()) return;
    if (found->second.Shape() != held.Shape() || found->second.GetDataType() != DataType::Float32) {
        throw std::invalid_argument(std::string("AttentivePool: ") + name +
                                    " must be Float32 with the shape the layer was made with");
    }
    held = found->second.Clone();
}

}  // namespace

AttentivePoolLayer::AttentivePoolLayer(size_t channels, size_t attention_size, bool context, SequenceTimeAxis axis,
                                       float std_epsilon)
    : channels_(channels), attention_size_(attention_size), axis_(axis), std_epsilon_(std_epsilon) {
    if (channels == 0) throw std::invalid_argument("AttentivePool channels must be at least 1");
    if (attention_size == 0) throw std::invalid_argument("AttentivePool attention_size must be at least 1");
    if (!(std_epsilon > 0.0f) || !std::isfinite(std_epsilon)) {
        throw std::invalid_argument("AttentivePool std_epsilon must be a finite value above 0");
    }
    if (context) {
        context_ = std::make_unique<SequencePoolLayer>(SequencePoolStatistic::MeanStd, SequenceTimeAxis::BatchFirst,
                                                       std_epsilon);
    }
    // Two Dense layers' weights, made as Dense makes them.
    const size_t read = context ? 3 * channels : channels;
    auto attention = LinearLayer(read, attention_size).GetParameters();
    auto score = LinearLayer(attention_size, channels).GetParameters();
    attention_weight_ = attention.at("weight");
    attention_bias_ = attention.at("bias");
    score_weight_ = score.at("weight");
    score_bias_ = score.at("bias");
    attention_weight_grad_ = Tensor(attention_weight_.Shape(), DataType::Float32);
    attention_bias_grad_ = Tensor(attention_bias_.Shape(), DataType::Float32);
    score_weight_grad_ = Tensor(score_weight_.Shape(), DataType::Float32);
    score_bias_grad_ = Tensor(score_bias_.Shape(), DataType::Float32);
}

std::string AttentivePoolLayer::GetName() const {
    std::string name = "AttentivePool(channels=" + std::to_string(channels_) +
                       ", attention=" + std::to_string(attention_size_);
    if (!context_) name += ", context=off";
    if (axis_ == SequenceTimeAxis::TimeFirst) name += ", time first";
    return name + ")";
}

Tensor AttentivePoolLayer::Forward(const Tensor& input) {
    has_forward_ = false;
    const auto& shape = input.Shape();
    const bool time_first = axis_ == SequenceTimeAxis::TimeFirst;
    if (input.GetDataType() != DataType::Float32 || shape.size() != 3 || shape[0] == 0 || shape[1] == 0 ||
        shape[2] == 0 || shape[time_first ? 1 : 2] != channels_) {
        throw std::invalid_argument(std::string("AttentivePool expects a Float32 ") +
                                    (time_first ? "[T,C,N]" : "[N,T,C]") + " input with no empty axis and C = " +
                                    std::to_string(channels_));
    }
    const auto [n, t, c] = AttentivePoolDimsOf(shape, axis_);
    const dim_t width = static_cast<dim_t>(attention_size_);
    const std::vector<size_t> steps_shape = {static_cast<size_t>(n), static_cast<size_t>(t), channels_};
    try {
        af::array x = TensorToAf(input);
        if (time_first) x = af::reorder(x, 2, 0, 1);  // [N,T,C]
        af::array valid;
        if (lengths_) {
            // The padded steps are never read: selected out, not multiplied by 0.
            valid = BatchFirstRealSteps(*lengths_, n, t, c, "AttentivePool");
            x = af::select(valid, x, 0.0);
        }
        x.eval();
        steps_ = Tensor::FromSemanticArray(x, steps_shape);

        // W h + b. The context is the same at every step of a row, so its part
        // is made once per row, not from a [N,T,3C] copy.
        const af::array w = TensorToAf(attention_weight_);
        af::array per_row = af::tile(af::moddims(TensorToAf(attention_bias_), 1, width), static_cast<unsigned>(n));
        if (context_) {
            context_->SetSequenceLengths(lengths_);
            context_stats_ = context_->Forward(steps_);
            per_row = per_row + DeviceMatMulNT(TensorToAf(context_stats_), Columns(w, c, 3 * c));
        }
        const af::array own = DeviceMatMulNT(af::moddims(x, n * t, c), context_ ? Columns(w, 0, c) : w);
        af::array hidden = af::tanh(af::moddims(own, n, t, width) + OverSteps(per_row, t));
        hidden.eval();
        hidden_ = Tensor::FromSemanticArray(hidden, {steps_shape[0], steps_shape[1], attention_size_});

        af::array score =
            af::moddims(DeviceMatMulNT(af::moddims(hidden, n * t, width), TensorToAf(score_weight_)), n, t, c) +
            af::tile(af::moddims(TensorToAf(score_bias_), 1, 1, c), static_cast<unsigned>(n), static_cast<unsigned>(t));
        // A pad's score is the lowest number there is: its exponential below is
        // exactly 0. (Not -inf: in a row with no step inf - inf would be NaN.)
        if (lengths_) score = af::select(valid, score, -static_cast<double>((std::numeric_limits<float>::max)()));
        score.eval();
        // Less the row's largest score: no overflow, and the sum is at least 1.
        af::array weights = af::exp(score - af::tile((af::max)(score, 1), 1, static_cast<unsigned>(t)));
        weights = weights / af::tile(af::sum(weights, 1), 1, static_cast<unsigned>(t));
        weights.eval();
        weights_ = Tensor::FromSemanticArray(weights, steps_shape);

        af::array mean = af::moddims(af::sum(weights * x, 1), n, c);
        const af::array centred = x - OverSteps(mean, t);
        af::array deviation =
            af::sqrt(af::moddims(af::sum(weights * centred * centred, 1), n, c) + std_epsilon_);
        mean.eval();
        deviation.eval();
        mean_ = Tensor::FromSemanticArray(mean, {steps_shape[0], channels_});
        std_ = Tensor::FromSemanticArray(deviation, {steps_shape[0], channels_});

        af::array output = af::join(1, mean, deviation);
        if (lengths_) {
            const af::array any = af::moddims(af::anyTrue(valid, 1), n, c);
            output = af::select(af::tile(any, 1, 2), output, 0.0);
        }
        output.eval();
        input_shape_ = shape;
        has_forward_ = true;
        return Tensor::FromSemanticArray(output, {steps_shape[0], 2 * channels_});
    } catch (const af::exception& e) {
        ThrowAttentivePoolDeviceError("AttentivePoolLayer::Forward", e);
    }
}

Tensor AttentivePoolLayer::Backward(const Tensor& grad_output) {
    if (!has_forward_) {
        throw std::logic_error("AttentivePoolLayer::Backward requires a successful Forward call");
    }
    const auto [n, t, c] = AttentivePoolDimsOf(input_shape_, axis_);
    const std::vector<size_t> output_shape = {static_cast<size_t>(n), 2 * channels_};
    if (grad_output.GetDataType() != DataType::Float32 || grad_output.Shape() != output_shape) {
        throw std::invalid_argument("AttentivePool backward needs a Float32 [" + std::to_string(n) + ", " +
                                    std::to_string(2 * channels_) + "] gradient");
    }
    const dim_t width = static_cast<dim_t>(attention_size_);
    const unsigned tile_steps = static_cast<unsigned>(t);
    try {
        const af::array x = TensorToAf(steps_), weights = TensorToAf(weights_), hidden = TensorToAf(hidden_);
        af::array g = TensorToAf(grad_output);
        af::array valid;
        if (lengths_) {
            valid = BatchFirstRealSteps(*lengths_, n, t, c, "AttentivePool");
            g = af::select(af::tile(af::moddims(af::anyTrue(valid, 1), n, c), 1, 2), g, 0.0);  // a row with no step
        }
        const af::array g_mean = OverSteps(Columns(g, 0, c), t);
        const af::array centred = x - OverSteps(TensorToAf(mean_), t);
        // The mean's own part of d std / d x cancels: the weighted centred
        // steps sum to 0.
        const af::array pull = OverSteps(Columns(g, c, 2 * c) / TensorToAf(std_), t) * centred;
        af::array grad_input = weights * (g_mean + pull);  // through the statistics, the weights held
        grad_input.eval();

        // To the weights, then through the softmax to the scores. (Of the
        // centred step, not the step: one value less at every step of a row
        // and channel goes nowhere through a softmax, and this rounds less.)
        const af::array to_weights = centred * (g_mean + 0.5f * pull);
        af::array to_scores =
            weights * (to_weights - af::tile(af::sum(weights * to_weights, 1), 1, tile_steps));
        to_scores = af::moddims(to_scores, n * t, c);
        to_scores.eval();
        const af::array hidden_rows = af::moddims(hidden, n * t, width);
        af::array score_grad = DeviceMatMulTN(to_scores, hidden_rows);
        score_grad.eval();
        score_weight_grad_ = Tensor::FromSemanticArray(score_grad, score_weight_.Shape());
        score_bias_grad_ = Tensor(score_bias_.Shape(), DataType::Float32);  // exactly 0 (the class comment)

        // Through the tanh to W, b, the step and the context.
        af::array to_hidden = DeviceMatMul(to_scores, TensorToAf(score_weight_)) * (1.0f - hidden_rows * hidden_rows);
        to_hidden.eval();
        const af::array w = TensorToAf(attention_weight_);
        af::array per_row = af::moddims(af::sum(af::moddims(to_hidden, n, t, width), 1), n, width);
        per_row.eval();
        af::array weight_grad = DeviceMatMulTN(to_hidden, af::moddims(x, n * t, c));
        grad_input = grad_input + af::moddims(DeviceMatMul(to_hidden, context_ ? Columns(w, 0, c) : w), n, t, c);
        if (context_) {
            weight_grad = af::join(1, weight_grad, DeviceMatMulTN(per_row, TensorToAf(context_stats_)));
            af::array to_context = DeviceMatMul(per_row, Columns(w, c, 3 * c));
            to_context.eval();
            grad_input =
                grad_input + TensorToAf(context_->Backward(Tensor::FromSemanticArray(to_context, output_shape)));
        }
        weight_grad.eval();
        attention_weight_grad_ = Tensor::FromSemanticArray(weight_grad, attention_weight_.Shape());
        af::array bias_grad = af::flat(af::sum(per_row, 0));
        bias_grad.eval();
        attention_bias_grad_ = Tensor::FromSemanticArray(bias_grad, attention_bias_.Shape());

        // Exactly 0 at the pads, whatever a NaN among the real steps did.
        if (lengths_) grad_input = af::select(valid, grad_input, 0.0);
        if (axis_ == SequenceTimeAxis::TimeFirst) grad_input = af::reorder(grad_input, 1, 2, 0);  // [T,C,N]
        grad_input.eval();
        return Tensor::FromSemanticArray(grad_input, input_shape_);
    } catch (const af::exception& e) {
        ThrowAttentivePoolDeviceError("AttentivePoolLayer::Backward", e);
    }
}

std::map<std::string, Tensor> AttentivePoolLayer::GetParameters() {
    return {{"attention_weight", attention_weight_},
            {"attention_bias", attention_bias_},
            {"score_weight", score_weight_},
            {"score_bias", score_bias_}};
}

void AttentivePoolLayer::SetParameters(const std::map<std::string, Tensor>& params) {
    TakeParameter(params, "attention_weight", attention_weight_);
    TakeParameter(params, "attention_bias", attention_bias_);
    TakeParameter(params, "score_weight", score_weight_);
    TakeParameter(params, "score_bias", score_bias_);
}

std::map<std::string, Tensor> AttentivePoolLayer::GetGradients() {
    return {{"attention_weight", attention_weight_grad_},
            {"attention_bias", attention_bias_grad_},
            {"score_weight", score_weight_grad_},
            {"score_bias", score_bias_grad_}};
}

}  // namespace cyxwiz
