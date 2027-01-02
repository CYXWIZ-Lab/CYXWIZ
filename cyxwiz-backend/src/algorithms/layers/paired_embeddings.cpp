// Paired Embeddings: two encoders' rows as unit rows with a learned scale (and
// bias), laid out so that the loss after it makes every score with one product.

#include "cyxwiz/layers/paired_embeddings.h"

#include "../arrayfire_eval.h"
#include "../pair_sides.h"
#include "../shape_text.h"
#include "layer_arrayfire_utils.h"
#include "unit_rows.h"

#include <arrayfire.h>

#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace cyxwiz {

namespace {

[[noreturn]] void ThrowDeviceError(const char* what, const af::exception& e) {
    throw std::runtime_error(std::string("Paired Embeddings: ") + what + " failed on the ArrayFire device: " + e.what());
}

Tensor OneValue(float value) { return Tensor({1}, &value, DataType::Float32); }

// A [1] value on every value of [rows, columns].
af::array Everywhere(const af::array& value, dim_t rows, dim_t columns) {
    return af::tile(value, static_cast<unsigned>(rows), static_cast<unsigned>(columns));
}

}  // namespace

PairedEmbeddings::PairedEmbeddings(MatchingPairsForm form, float start_scale, float start_bias) : form_(form) {
    if (!(start_scale > 0.0f) || !(start_scale <= kMostScale)) {
        throw std::invalid_argument("Paired Embeddings: the start scale must be above 0 and at most " +
                                    std::to_string(static_cast<int>(kMostScale)) + ", got " +
                                    std::to_string(start_scale));
    }
    log_scale_ = OneValue(std::log(start_scale));
    log_scale_grad_ = OneValue(0.0f);
    if (!HasBias()) return;
    if (!std::isfinite(start_bias)) {
        throw std::invalid_argument("Paired Embeddings: the start bias must be a finite number, got " +
                                    std::to_string(start_bias));
    }
    bias_ = OneValue(start_bias);
    bias_grad_ = OneValue(0.0f);
}

std::vector<size_t> PairedEmbeddings::OutputShape(const std::vector<size_t>& input) const {
    return {input[0], 2, input[1] + (HasBias() ? 1 : 0)};
}

Tensor PairedEmbeddings::Forward(const Tensor& /*input*/) {
    throw std::invalid_argument("Paired Embeddings needs its two inputs, A and B (ForwardInputs)");
}

Tensor PairedEmbeddings::Backward(const Tensor& /*grad_output*/) {
    throw std::invalid_argument("Paired Embeddings returns one gradient per input (BackwardInputs)");
}

Tensor PairedEmbeddings::ForwardInputs(const std::vector<Tensor>& inputs) {
    if (inputs.size() != 2) {
        throw std::invalid_argument("Paired Embeddings takes 2 inputs (A, B), got " + std::to_string(inputs.size()));
    }
    const std::vector<size_t>& shape = inputs[0].Shape();
    for (const Tensor& input : inputs) {
        if (input.GetDataType() != DataType::Float32 || shape.size() != 2 || input.Shape() != shape ||
            input.NumElements() == 0) {
            throw std::invalid_argument("Paired Embeddings compares A and B number by number: both must be float32 "
                                        "[batch, numbers] of one size, got " +
                                        ShapeText(shape) + " and " + ShapeText(inputs[1].Shape()) +
                                        "; end both encoders with a Dense layer of the same size");
        }
    }
    try {
        const UnitRows u(TensorToAf(inputs[0]));
        const UnitRows v(TensorToAf(inputs[1]));
        const dim_t rows = u.rows.dims(0), width = u.rows.dims(1);
        af::array p = u.rows * Everywhere(af::exp(TensorToAf(log_scale_)), rows, width);
        af::array q = v.rows;
        if (HasBias()) {
            p = af::join(1, p, Everywhere(TensorToAf(bias_), rows, 1));
            q = af::join(1, q, af::constant(1.0, rows, 1, f32));
        }
        const af::array pairs = JoinPairSides(p, q);
        a_ = inputs[0];
        b_ = inputs[1];
        return Tensor::FromSemanticArray(pairs, OutputShape(shape));
    } catch (const af::exception& e) {
        ThrowDeviceError("the two sides", e);
    }
}

std::vector<Tensor> PairedEmbeddings::BackwardInputs(const Tensor& grad_output) {
    const std::vector<size_t>& shape = a_.Shape();
    if (shape.size() != 2) throw std::logic_error("Paired Embeddings' backward needs a forward first");
    const std::vector<size_t> expected = OutputShape(shape);
    if (grad_output.Shape() != expected || grad_output.GetDataType() != DataType::Float32) {
        throw std::invalid_argument("Paired Embeddings' output gradient must be float32 " + ShapeText(expected) +
                                    ", got " + ShapeText(grad_output.Shape()));
    }
    try {
        const UnitRows u(TensorToAf(a_));
        const UnitRows v(TensorToAf(b_));
        const af::array gradient = TensorToAf(grad_output);
        const dim_t rows = u.rows.dims(0), width = u.rows.dims(1);
        // The numbers of the embedding; the bias has its own column behind them.
        const af::seq numbers(0.0, static_cast<double>(width - 1));
        const af::array to_p = PairSide(gradient, 0);
        const af::array to_u =
            to_p(af::span, numbers) * Everywhere(af::exp(TensorToAf(log_scale_)), rows, width);
        const af::array to_v = PairSide(gradient, 1)(af::span, numbers);
        af::array to_a = u.Through(to_u), to_b = v.Through(to_v);
        // d exp(s) u / ds = exp(s) u.
        af::array to_log_scale = af::sum(af::flat(u.rows * to_u));
        EvalArrays(to_a, to_b);
        to_log_scale.eval();
        log_scale_grad_ = Tensor::FromSemanticArray(to_log_scale, {1});
        if (HasBias()) {
            af::array to_bias = af::sum(to_p.col(static_cast<int>(width)));
            to_bias.eval();
            bias_grad_ = Tensor::FromSemanticArray(to_bias, {1});
        }
        return {Tensor::FromSemanticArray(to_a, shape), Tensor::FromSemanticArray(to_b, shape)};
    } catch (const af::exception& e) {
        ThrowDeviceError("the gradients of the two inputs", e);
    }
}

std::map<std::string, Tensor> PairedEmbeddings::GetParameters() {
    std::map<std::string, Tensor> parameters{{"log_scale", log_scale_}};
    if (HasBias()) parameters.emplace("bias", bias_);
    return parameters;
}

std::map<std::string, Tensor> PairedEmbeddings::GetGradients() {
    std::map<std::string, Tensor> gradients{{"log_scale", log_scale_grad_}};
    if (HasBias()) gradients.emplace("bias", bias_grad_);
    return gradients;
}

std::vector<std::string> PairedEmbeddings::GetNoDecayNames() const {
    return HasBias() ? std::vector<std::string>{"log_scale", "bias"} : std::vector<std::string>{"log_scale"};
}

void PairedEmbeddings::SetParameters(const std::map<std::string, Tensor>& params) {
    const auto given = [&params](const char* name) -> const Tensor* {
        const auto found = params.find(name);
        if (found == params.end()) return nullptr;
        if (found->second.Shape() != std::vector<size_t>{1} || found->second.GetDataType() != DataType::Float32) {
            throw std::invalid_argument(std::string("Paired Embeddings: ") + name + " must be float32 [1], got " +
                                        ShapeText(found->second.Shape()));
        }
        return &found->second;
    };
    const Tensor* log_scale = given("log_scale");
    const Tensor* bias = HasBias() ? given("bias") : nullptr;
    if (log_scale) {
        try {
            // Selected, not af::clamp or af::min: on CUDA and OpenCL those make a
            // number of a NaN, and a run that broke down would look sound.
            const double most = std::log(static_cast<double>(kMostScale));
            const af::array value = TensorToAf(*log_scale);
            af::array held = af::select(value > most, most, value);
            held.eval();
            log_scale_ = Tensor::FromSemanticArray(held, {1});
        } catch (const af::exception& e) {
            ThrowDeviceError("holding the scale", e);
        }
    }
    if (bias) bias_ = bias->Clone();
}

std::string PairedEmbeddings::GetName() const {
    return HasBias() ? "PairedEmbeddings(sigmoid)" : "PairedEmbeddings(softmax)";
}

size_t PairedEmbeddings::BackwardWorkingElementsPerSample(const std::vector<size_t>& sample_input_shape) const {
    return sample_input_shape.empty() ? 0 : 4 * sample_input_shape.back() + (HasBias() ? 2 : 0);
}

}  // namespace cyxwiz
