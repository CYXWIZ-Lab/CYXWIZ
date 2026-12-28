#include <cyxwiz/sequential.h>
#include "../softmax_arrayfire.h"
#include <spdlog/spdlog.h>
#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>

#include <arrayfire.h>

namespace cyxwiz {
namespace {

int NormalizeSoftmaxDimension(int dimension, int rank) {
    if (rank <= 0) {
        throw std::runtime_error("SoftmaxModule requires at least one dimension");
    }
    const int normalized = dimension < 0 ? dimension + rank : dimension;
    if (normalized < 0 || normalized >= rank) {
        throw std::runtime_error("SoftmaxModule dimension is out of range");
    }
    return normalized;
}

} // namespace

// ============================================================================
// SoftmaxModule Implementation (ArrayFire)
// ============================================================================

SoftmaxModule::SoftmaxModule(int dim) : dim_(dim) {}

Tensor SoftmaxModule::Forward(const Tensor& input) {
    // A failed attempt must not expose a previous batch to Backward.
    output_cache_ = Tensor();
    if (input.GetDataType() != DataType::Float32) {
        throw std::runtime_error("SoftmaxModule only supports Float32 tensors");
    }
    const int actual_dim = NormalizeSoftmaxDimension(
        dim_, static_cast<int>(input.Shape().size()));
    if (input.NumElements() == 0) {
        output_cache_ = input.Clone();
        return output_cache_;
    }

    const auto probabilities = softmax_detail::Probabilities(input.GetSemanticArray(), actual_dim);
    output_cache_ = Tensor::FromSemanticArray(probabilities, input.Shape());
    return output_cache_;
}

Tensor SoftmaxModule::Backward(const Tensor& grad_output) {
    if (grad_output.GetDataType() != DataType::Float32 ||
        output_cache_.Shape() != grad_output.Shape()) {
        throw std::runtime_error(
            "SoftmaxModule backward requires a matching successful forward");
    }
    const int actual_dim = NormalizeSoftmaxDimension(
        dim_, static_cast<int>(grad_output.Shape().size()));
    if (grad_output.NumElements() == 0) {
        return grad_output.Clone();
    }
    const auto dx = softmax_detail::Gradient(grad_output.GetSemanticArray(),
                                              output_cache_.GetSemanticArray(), actual_dim);
    return Tensor::FromSemanticArray(dx, grad_output.Shape());
}

// ============================================================================
// DropoutModule Implementation (ArrayFire)
// ============================================================================

DropoutModule::DropoutModule(float p) : p_(p), layer_(p) {
    if (!std::isfinite(p_) || p_ < 0.0f || p_ > 1.0f) {
        throw std::invalid_argument(
            "DropoutModule: p must be a finite probability in [0, 1]");
    }
}

Tensor DropoutModule::Forward(const Tensor& input) {
    return layer_.Forward(input);
}

Tensor DropoutModule::Backward(const Tensor& grad_output) {
    return layer_.Backward(grad_output);
}

void DropoutModule::SetTraining(bool training) {
    Module::SetTraining(training);
    layer_.SetTraining(training);
}

std::string DropoutModule::GetName() const {
    return "Dropout(p=" + std::to_string(p_) + ")";
}

// ============================================================================
// FlattenModule Implementation (ArrayFire)
// ============================================================================

FlattenModule::FlattenModule(int start_dim) : start_dim_(start_dim) {}

Tensor FlattenModule::Forward(const Tensor& input) {
    Tensor output = input.Flatten(start_dim_);
    original_shape_ = input.Shape();
    output_shape_ = output.Shape();
    output_dtype_ = output.GetDataType();
    return output;
}

Tensor FlattenModule::Backward(const Tensor& grad_output) {
    if (original_shape_.empty()) {
        throw std::logic_error(
            "FlattenModule::Backward requires a successful Forward call");
    }
    if (grad_output.Shape() != output_shape_) {
        throw std::runtime_error(
            "FlattenModule::Backward gradient shape does not match Forward output");
    }
    if (grad_output.GetDataType() != output_dtype_) {
        throw std::runtime_error(
            "FlattenModule::Backward gradient dtype does not match Forward output");
    }
    return grad_output.Reshape(original_shape_);
}

} // namespace cyxwiz
