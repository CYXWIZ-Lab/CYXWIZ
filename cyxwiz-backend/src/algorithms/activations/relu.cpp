// Prevent Windows.h from defining min/max macros that conflict with ArrayFire
#ifdef _WIN32
#define NOMINMAX
#endif

#include "cyxwiz/activations/relu.h"
#include "../arrayfire_nan_bounds.h"
#include <stdexcept>
#include <string>

#include <arrayfire.h>

namespace cyxwiz {
Tensor ReLU::Forward(const Tensor& input) {
    if (input.GetDataType() != DataType::Float32) {
        throw std::runtime_error("ReLU only supports Float32 tensors");
    }

    try {
        af::array input_gpu = input.GetSemanticArray();

        // ReLU: max(0, x); NaN stays NaN on every device (as torch).
        af::array output_gpu = MaxKeepingNaN(input_gpu, 0.0f);
        output_gpu.eval();

        return Tensor::FromSemanticArray(output_gpu, input.Shape());
    } catch (const af::exception& e) {
        throw std::runtime_error(std::string("ReLU::Forward failed on the ArrayFire device: ") + e.what());
    }
}

Tensor ReLU::Backward(const Tensor& grad_output, const Tensor& input) {
    if (grad_output.Shape() != input.Shape()) {
        throw std::runtime_error("ReLU::Backward: gradient and input shapes must match");
    }

    try {
        af::array grad_gpu = grad_output.GetSemanticArray();
        af::array input_gpu = input.GetSemanticArray();

        // Gradient: 0 where input <= 0, grad elsewhere; NaN passes grad (as torch).
        af::array mask = !(input_gpu <= 0.0f);
        af::array grad_input_gpu = grad_gpu * mask.as(f32);
        grad_input_gpu.eval();

        return Tensor::FromSemanticArray(
            grad_input_gpu, grad_output.Shape());
    } catch (const af::exception& e) {
        throw std::runtime_error(std::string("ReLU::Backward failed on the ArrayFire device: ") + e.what());
    }
}

} // namespace cyxwiz
