#include "cyxwiz/activation.h"
#include "cyxwiz/tensor.h"
#include "arrayfire_backend_utils.h"
#include "arrayfire_nan_bounds.h"
#include <stdexcept>
#include <algorithm>
#include <cmath>

#include <arrayfire.h>

// Undefine Windows macros that conflict with ArrayFire functions
// Must be AFTER all includes (Windows headers define these)
#ifdef max
#undef max
#endif
#ifdef min
#undef min
#endif

namespace cyxwiz {

namespace {

void ValidateFloat32UnaryActivation(const Tensor& input, const char* name) {
    if (input.GetDataType() != DataType::Float32) {
        throw std::runtime_error(std::string(name) + " only supports Float32 tensors");
    }
}

void ValidateFloat32ActivationBackward(const Tensor& grad_output,
                                       const Tensor& input,
                                       const char* name) {
    ValidateFloat32UnaryActivation(input, name);
    if (grad_output.GetDataType() != DataType::Float32) {
        throw std::runtime_error(std::string(name) + " gradient only supports Float32 tensors");
    }
    if (grad_output.Shape() != input.Shape()) {
        throw std::runtime_error(std::string(name) + " backward requires matching gradient and input shapes");
    }
}

int NormalizeActivationAxis(int axis, int rank, const char* name) {
    if (rank <= 0) {
        throw std::runtime_error(std::string(name) + " requires at least one tensor dimension");
    }
    int normalized = axis < 0 ? axis + rank : axis;
    if (normalized < 0 || normalized >= rank) {
        throw std::runtime_error(std::string(name) + " axis is out of range");
    }
    return normalized;
}

} // namespace

// ============================================================================
// Helper Functions for ArrayFire Integration
// ============================================================================


// Helper: Create ArrayFire array from Tensor
static af::array TensorToAf(const Tensor& t) {
    return t.GetArray();
}

// Helper: Create Tensor from ArrayFire array
// The result keeps the input's shape: ArrayFire drops trailing 1 dimensions,
// so a [rows, 1] input would come back as [rows] and the next layer would
// read it as one row.
static Tensor AfToTensor(const af::array& arr, const Tensor& like) {
    af::array materialized = arr;
    materialized.eval();
    Tensor out(materialized);
    if (out.Shape() != like.Shape() && out.NumElements() == like.NumElements()) return out.Reshape(like.Shape());
    return out;
}

// One ArrayFire path (the CPU is ArrayFire's CPU backend): a device error is
// reported, not hidden behind host loops.
[[noreturn]] static void ThrowActivationDeviceError(const char* operation, const af::exception& error) {
    throw std::runtime_error(std::string(operation) + " failed on the ArrayFire device: " + error.what());
}

// Constants for GELU approximation
static const float SQRT_2_OVER_PI = 0.7978845608028654f;  // sqrt(2/pi)
static const float GELU_CONST = 0.044715f;


// ============================================================================
// Factory Function
// ============================================================================

std::unique_ptr<Activation> CreateActivation(ActivationType type, float alpha) {
    switch (type) {
        case ActivationType::ReLU:
            return std::make_unique<ReLUActivation>();
        case ActivationType::Sigmoid:
            return std::make_unique<SigmoidActivation>();
        case ActivationType::Tanh:
            return std::make_unique<TanhActivation>();
        case ActivationType::Softmax:
            return std::make_unique<SoftmaxActivation>();
        case ActivationType::LeakyReLU:
            return std::make_unique<LeakyReLUActivation>(alpha);
        case ActivationType::ELU:
            return std::make_unique<ELUActivation>(alpha);
        case ActivationType::GELU:
            return std::make_unique<GELUActivation>();
        case ActivationType::Swish:
        case ActivationType::SiLU:
            return std::make_unique<SwishActivation>();
        case ActivationType::Mish:
            return std::make_unique<MishActivation>();
        case ActivationType::Hardswish:
            return std::make_unique<HardswishActivation>();
        case ActivationType::Hardsigmoid:
            return std::make_unique<HardsigmoidActivation>();
        case ActivationType::ReLU6:
            return std::make_unique<ReLU6Activation>();
        case ActivationType::SELU:
            return std::make_unique<SELUActivation>();
        case ActivationType::PReLU:
            return std::make_unique<PReLUActivation>(1, alpha);
        case ActivationType::SquaredReLU:
            return std::make_unique<SquaredReLUActivation>();
        case ActivationType::GELUExact:
            return std::make_unique<GELUExactActivation>();
        default:
            throw std::runtime_error("Unknown activation type");
    }
}

// ============================================================================
// ReLU Implementation
// ============================================================================

Tensor ReLUActivation::Forward(const Tensor& input) {
    try {
        af::array x = TensorToAf(input);
        // ReLU: max(0, x); NaN stays NaN on every device (as torch).
        af::array output = MaxKeepingNaN(x, 0.0f);
        return AfToTensor(output, input);
    } catch (const af::exception& e) {
        ThrowActivationDeviceError("ReLU::Forward", e);
    }
}

Tensor ReLUActivation::Backward(const Tensor& grad_output, const Tensor& input) {
    try {
        af::array grad_out = TensorToAf(grad_output);
        af::array x = TensorToAf(input);
        // Gradient: 0 where x <= 0, grad elsewhere; NaN passes grad (as torch's threshold_backward).
        af::array dx = grad_out * (!(x <= 0.0f)).as(af::dtype::f32);
        return AfToTensor(dx, input);
    } catch (const af::exception& e) {
        ThrowActivationDeviceError("ReLU::Backward", e);
    }
}

// ============================================================================
// LeakyReLU Implementation
// ============================================================================

Tensor LeakyReLUActivation::Forward(const Tensor& input) {
    try {
        af::array x = TensorToAf(input);
        // LeakyReLU: max(alpha*x, x) = x if x > 0 else alpha*x
        af::array positive = MaxKeepingNaN(x, 0.0f);
        af::array negative = MinKeepingNaN(x, 0.0f) * alpha_;
        af::array output = positive + negative;
        return AfToTensor(output, input);
    } catch (const af::exception& e) {
        ThrowActivationDeviceError("LeakyReLU::Forward", e);
    }
}

Tensor LeakyReLUActivation::Backward(const Tensor& grad_output, const Tensor& input) {
    try {
        af::array grad_out = TensorToAf(grad_output);
        af::array x = TensorToAf(input);
        // Use array expression instead of af::select with two scalars
        af::array mask = (x > 0).as(af::dtype::f32);
        af::array dx = grad_out * (mask + (1.0f - mask) * alpha_);
        return AfToTensor(dx, input);
    } catch (const af::exception& e) {
        ThrowActivationDeviceError("LeakyReLU::Backward", e);
    }
}

// ============================================================================
// ELU Implementation
// ============================================================================

Tensor ELUActivation::Forward(const Tensor& input) {
    try {
        af::array x = TensorToAf(input);
        // ELU: x if x > 0 else alpha * (exp(x) - 1)
        af::array negative = alpha_ * (af::exp(MinKeepingNaN(x, 0.0f)) - 1.0f);
        // Only apply negative part where x <= 0 (a NaN stays NaN)
        af::array output = af::select(x > 0, x, negative);
        return AfToTensor(output, input);
    } catch (const af::exception& e) {
        ThrowActivationDeviceError("ELU::Forward", e);
    }
}

Tensor ELUActivation::Backward(const Tensor& grad_output, const Tensor& input) {
    try {
        af::array grad_out = TensorToAf(grad_output);
        af::array x = TensorToAf(input);
        // Gradient: grad * (alpha * exp(x) if x <= 0 else 1); NaN gives grad (as torch).
        af::array dx = grad_out * af::select(x <= 0, alpha_ * af::exp(x), 1.0f);
        return AfToTensor(dx, input);
    } catch (const af::exception& e) {
        ThrowActivationDeviceError("ELU::Backward", e);
    }
}

// ============================================================================
// GELU Implementation (Gaussian Error Linear Unit)
// ============================================================================

Tensor GELUActivation::Forward(const Tensor& input) {
    try {
        af::array x = TensorToAf(input);
        // GELU approximation: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
        af::array inner = SQRT_2_OVER_PI * (x + GELU_CONST * af::pow(x, 3));
        af::array output = 0.5f * x * (1.0f + af::tanh(inner));
        return AfToTensor(output, input);
    } catch (const af::exception& e) {
        ThrowActivationDeviceError("GELU::Forward", e);
    }
}

Tensor GELUActivation::Backward(const Tensor& grad_output, const Tensor& input) {
    try {
        af::array grad_out = TensorToAf(grad_output);
        af::array x = TensorToAf(input);

        // GELU derivative (using approximation)
        // d/dx [0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))]
        af::array x3 = af::pow(x, 3);
        af::array inner = SQRT_2_OVER_PI * (x + GELU_CONST * x3);
        af::array tanh_inner = af::tanh(inner);
        af::array sech2_inner = 1.0f - tanh_inner * tanh_inner;

        // Derivative of tanh(inner) w.r.t. x
        af::array d_inner = SQRT_2_OVER_PI * (1.0f + 3.0f * GELU_CONST * x * x);

        // Full derivative
        af::array dx = grad_out * (0.5f * (1.0f + tanh_inner) +
                                    0.5f * x * sech2_inner * d_inner);

        return AfToTensor(dx, input);
    } catch (const af::exception& e) {
        ThrowActivationDeviceError("GELU::Backward", e);
    }
}

// ============================================================================
// Swish / SiLU Implementation
// ============================================================================

Tensor SwishActivation::Forward(const Tensor& input) {
    try {
        af::array x = TensorToAf(input);
        // Swish: x * sigmoid(x)
        af::array sigmoid_x = af::sigmoid(x);
        af::array output = x * sigmoid_x;
        return AfToTensor(output, input);
    } catch (const af::exception& e) {
        ThrowActivationDeviceError("Swish::Forward", e);
    }
}

Tensor SwishActivation::Backward(const Tensor& grad_output, const Tensor& input) {
    try {
        af::array grad_out = TensorToAf(grad_output);
        af::array x = TensorToAf(input);

        // Swish derivative: sigmoid(x) + x * sigmoid(x) * (1 - sigmoid(x))
        //                 = sigmoid(x) * (1 + x * (1 - sigmoid(x)))
        af::array sigmoid_x = af::sigmoid(x);
        af::array dx = grad_out * sigmoid_x * (1.0f + x * (1.0f - sigmoid_x));

        return AfToTensor(dx, input);
    } catch (const af::exception& e) {
        ThrowActivationDeviceError("Swish::Backward", e);
    }
}

// ============================================================================
// Sigmoid Implementation
// ============================================================================

Tensor SigmoidActivation::Forward(const Tensor& input) {
    try {
        af::array x = TensorToAf(input);
        // Sigmoid: 1 / (1 + exp(-x))
        af::array output = af::sigmoid(x);
        return AfToTensor(output, input);
    } catch (const af::exception& e) {
        ThrowActivationDeviceError("Sigmoid::Forward", e);
    }
}

Tensor SigmoidActivation::Backward(const Tensor& grad_output, const Tensor& input) {
    try {
        af::array grad_out = TensorToAf(grad_output);
        af::array x = TensorToAf(input);

        // Sigmoid derivative: sigmoid(x) * (1 - sigmoid(x))
        af::array sigmoid_x = af::sigmoid(x);
        af::array dx = grad_out * sigmoid_x * (1.0f - sigmoid_x);

        return AfToTensor(dx, input);
    } catch (const af::exception& e) {
        ThrowActivationDeviceError("Sigmoid::Backward", e);
    }
}

// ============================================================================
// Tanh Implementation
// ============================================================================

Tensor TanhActivation::Forward(const Tensor& input) {
    try {
        af::array x = TensorToAf(input);
        af::array output = af::tanh(x);
        return AfToTensor(output, input);
    } catch (const af::exception& e) {
        ThrowActivationDeviceError("Tanh::Forward", e);
    }
}

Tensor TanhActivation::Backward(const Tensor& grad_output, const Tensor& input) {
    try {
        af::array grad_out = TensorToAf(grad_output);
        af::array x = TensorToAf(input);

        // Tanh derivative: 1 - tanh(x)^2
        af::array tanh_x = af::tanh(x);
        af::array dx = grad_out * (1.0f - tanh_x * tanh_x);

        return AfToTensor(dx, input);
    } catch (const af::exception& e) {
        ThrowActivationDeviceError("Tanh::Backward", e);
    }
}

// ============================================================================
// Softmax Implementation
// ============================================================================

Tensor SoftmaxActivation::Forward(const Tensor& input) {
    ValidateFloat32UnaryActivation(input, "Softmax");
    const int actual_axis = NormalizeActivationAxis(
        axis_, static_cast<int>(input.Shape().size()), "Softmax");
    if (input.NumElements() == 0) {
        cached_output_ = input.Clone();
        return cached_output_;
    }
    try {
        af::array x = input.GetSemanticArray();

        // For numerical stability, subtract max before exp
        af::array max_vals = af::max(x, actual_axis);
        max_vals.eval();

        // Tile max_vals to match x dimensions for subtraction
        af::dim4 tile_dims(1, 1, 1, 1);
        tile_dims[actual_axis] = x.dims(actual_axis);
        af::array x_stable = x - af::tile(max_vals, tile_dims);
        x_stable.eval();

        // Compute softmax: exp(x - max) / sum(exp(x - max))
        af::array exp_x = af::exp(x_stable);
        exp_x.eval();
        af::array sum_exp = af::sum(exp_x, actual_axis);
        sum_exp.eval();
        af::array output = exp_x / af::tile(sum_exp, tile_dims);
        output.eval();

        cached_output_ =
            Tensor::FromSemanticArray(output, input.Shape());
        return cached_output_;
    } catch (const af::exception& e) {
        ThrowActivationDeviceError("Softmax::Forward", e);
    }
}

Tensor SoftmaxActivation::Backward(const Tensor& grad_output, const Tensor& input) {
    ValidateFloat32ActivationBackward(grad_output, input, "Softmax");
    const int actual_axis = NormalizeActivationAxis(
        axis_, static_cast<int>(input.Shape().size()), "Softmax");
    if (input.NumElements() == 0) {
        return grad_output.Clone();
    }
    try {
        af::array grad_out = grad_output.GetSemanticArray();
        af::array x = input.GetSemanticArray();

        af::array max_vals = af::max(x, actual_axis);
        af::dim4 tile_dims(1, 1, 1, 1);
        tile_dims[actual_axis] = x.dims(actual_axis);
        af::array exp_x = af::exp(x - af::tile(max_vals, tile_dims));
        af::array softmax_out =
            exp_x / af::tile(af::sum(exp_x, actual_axis), tile_dims);

        // Softmax backward: softmax * (grad - sum(grad * softmax))
        af::array grad_softmax = grad_out * softmax_out;
        grad_softmax.eval();
        af::array sum_grad_softmax = af::sum(grad_softmax, actual_axis);
        sum_grad_softmax.eval();

        af::array dx = softmax_out * (grad_out - af::tile(sum_grad_softmax, tile_dims));
        dx.eval();

        return Tensor::FromSemanticArray(dx, input.Shape());
    } catch (const af::exception& e) {
        ThrowActivationDeviceError("Softmax::Backward", e);
    }
}

// ============================================================================
// Mish Implementation
// ============================================================================

Tensor MishActivation::Forward(const Tensor& input) {
    try {
        af::array x = TensorToAf(input);
        // Stable softplus avoids exp overflow for large finite inputs.
        af::array softplus_x =
            af::max(x, 0.0f) + af::log(1.0f + af::exp(-af::abs(x)));
        af::array output = x * af::tanh(softplus_x);
        return AfToTensor(output, input);
    } catch (const af::exception& e) {
        ThrowActivationDeviceError("Mish::Forward", e);
    }
}

Tensor MishActivation::Backward(const Tensor& grad_output, const Tensor& input) {
    try {
        af::array grad_out = TensorToAf(grad_output);
        af::array x = TensorToAf(input);

        // Mish derivative is complex:
        // d/dx [x * tanh(softplus(x))]
        // = tanh(softplus(x)) + x * sech^2(softplus(x)) * sigmoid(x)
        af::array softplus_x =
            af::max(x, 0.0f) + af::log(1.0f + af::exp(-af::abs(x)));
        af::array tanh_sp = af::tanh(softplus_x);
        af::array sech2_sp = 1.0f - tanh_sp * tanh_sp;
        af::array sigmoid_x = af::sigmoid(x);

        af::array dx = grad_out * (tanh_sp + x * sech2_sp * sigmoid_x);

        return AfToTensor(dx, input);
    } catch (const af::exception& e) {
        ThrowActivationDeviceError("Mish::Backward", e);
    }
}

// ============================================================================
// Hardswish Implementation
// ============================================================================

Tensor HardswishActivation::Forward(const Tensor& input) {
    try {
        af::array x = TensorToAf(input);
        // Hardswish: x * ReLU6(x + 3) / 6
        // = 0                   if x <= -3
        // = x                   if x >= 3
        // = x * (x + 3) / 6     otherwise

        // Use mask-based approach instead of nested af::select with scalars
        af::array mask_low = (x <= -3.0f).as(af::dtype::f32);
        af::array mask_high = (x >= 3.0f).as(af::dtype::f32);
        af::array mask_mid = (1.0f - mask_low) * (1.0f - mask_high);
        af::array output = mask_high * x + mask_mid * (x * (x + 3.0f) / 6.0f);
        return AfToTensor(output, input);
    } catch (const af::exception& e) {
        ThrowActivationDeviceError("Hardswish::Forward", e);
    }
}

Tensor HardswishActivation::Backward(const Tensor& grad_output, const Tensor& input) {
    try {
        af::array grad_out = TensorToAf(grad_output);
        af::array x = TensorToAf(input);

        // Hardswish derivative:
        // = 0                   if x <= -3
        // = 1                   if x >= 3
        // = (2x + 3) / 6        otherwise

        // Use mask-based approach instead of nested af::select with scalars
        af::array mask_low = (x <= -3.0f).as(af::dtype::f32);
        af::array mask_high = (x >= 3.0f).as(af::dtype::f32);
        af::array mask_mid = (1.0f - mask_low) * (1.0f - mask_high);
        af::array dx = grad_out * (mask_high + mask_mid * ((2.0f * x + 3.0f) / 6.0f));
        return AfToTensor(dx, input);
    } catch (const af::exception& e) {
        ThrowActivationDeviceError("Hardswish::Backward", e);
    }
}


// ============================================================================
// Hardsigmoid Implementation
// ============================================================================

Tensor HardsigmoidActivation::Forward(const Tensor& input) {
    try {
        af::array x = TensorToAf(input);
        // 0 at and below -3, 1 at and above 3, (x + 3) / 6 between.
        af::array mask_low = (x <= -3.0f).as(af::dtype::f32);
        af::array mask_high = (x >= 3.0f).as(af::dtype::f32);
        af::array mask_mid = (1.0f - mask_low) * (1.0f - mask_high);
        return AfToTensor(mask_high + mask_mid * ((x + 3.0f) / 6.0f), input);
    } catch (const af::exception& e) {
        ThrowActivationDeviceError("Hardsigmoid::Forward", e);
    }
}

Tensor HardsigmoidActivation::Backward(const Tensor& grad_output, const Tensor& input) {
    try {
        af::array grad_out = TensorToAf(grad_output);
        af::array x = TensorToAf(input);
        // 1 / 6 strictly between -3 and 3, 0 elsewhere (as torch).
        af::array mask_mid = ((x > -3.0f) && (x < 3.0f)).as(af::dtype::f32);
        return AfToTensor(grad_out * mask_mid / 6.0f, input);
    } catch (const af::exception& e) {
        ThrowActivationDeviceError("Hardsigmoid::Backward", e);
    }
}


// ============================================================================
// ReLU6 Implementation
// ============================================================================

Tensor ReLU6Activation::Forward(const Tensor& input) {
    try {
        af::array x = TensorToAf(input);
        // 0 at and below 0, 6 at and above 6, x between; NaN stays NaN.
        return AfToTensor(ClampKeepingNaN(x, 0.0f, 6.0f), input);
    } catch (const af::exception& e) {
        ThrowActivationDeviceError("ReLU6::Forward", e);
    }
}

Tensor ReLU6Activation::Backward(const Tensor& grad_output, const Tensor& input) {
    try {
        af::array grad_out = TensorToAf(grad_output);
        af::array x = TensorToAf(input);
        // 0 at and below 0 and at and above 6, 1 elsewhere, NaN included (as torch's hardtanh_backward).
        af::array mask_mid = (!((x <= 0.0f) || (x >= 6.0f))).as(af::dtype::f32);
        return AfToTensor(grad_out * mask_mid, input);
    } catch (const af::exception& e) {
        ThrowActivationDeviceError("ReLU6::Backward", e);
    }
}


// ============================================================================
// SquaredReLU Implementation
// ============================================================================

Tensor SquaredReLUActivation::Forward(const Tensor& input) {
    try {
        af::array r = MaxKeepingNaN(TensorToAf(input), 0.0f);
        return AfToTensor(r * r, input);
    } catch (const af::exception& e) {
        ThrowActivationDeviceError("SquaredReLU::Forward", e);
    }
}

Tensor SquaredReLUActivation::Backward(const Tensor& grad_output, const Tensor& input) {
    try {
        af::array dx = TensorToAf(grad_output) * (2.0f * MaxKeepingNaN(TensorToAf(input), 0.0f));
        return AfToTensor(dx, input);
    } catch (const af::exception& e) {
        ThrowActivationDeviceError("SquaredReLU::Backward", e);
    }
}

// ============================================================================
// GELUExact Implementation (erf form)
// ============================================================================

namespace {
constexpr float kInvSqrt2 = 0.70710678118654752f;
constexpr float kInvSqrt2Pi = 0.39894228040143268f;  // 1 / sqrt(2*pi)
}

Tensor GELUExactActivation::Forward(const Tensor& input) {
    try {
        af::array x = TensorToAf(input);
        return AfToTensor(0.5f * x * (1.0f + af::erf(x * kInvSqrt2)), input);
    } catch (const af::exception& e) {
        ThrowActivationDeviceError("GELUExact::Forward", e);
    }
}

Tensor GELUExactActivation::Backward(const Tensor& grad_output, const Tensor& input) {
    // d/dx x*Phi(x) = Phi(x) + x*phi(x)
    try {
        af::array x = TensorToAf(input);
        af::array cdf = 0.5f * (1.0f + af::erf(x * kInvSqrt2));
        af::array pdf = kInvSqrt2Pi * af::exp(-0.5f * x * x);
        return AfToTensor(TensorToAf(grad_output) * (cdf + x * pdf), input);
    } catch (const af::exception& e) {
        ThrowActivationDeviceError("GELUExact::Backward", e);
    }
}

// ============================================================================
// SELU Implementation - Scaled Exponential Linear Unit
// ============================================================================

Tensor SELUActivation::Forward(const Tensor& input) {
    try {
        af::array x = TensorToAf(input);
        // SELU: scale * (max(0, x) + alpha * min(0, exp(x) - 1))
        af::array positive = MaxKeepingNaN(x, 0.0f);
        af::array negative = MinKeepingNaN(x, 0.0f);
        af::array output = SCALE * (positive + ALPHA * (af::exp(negative) - 1.0f));
        return AfToTensor(output, input);
    } catch (const af::exception& e) {
        ThrowActivationDeviceError("SELU::Forward", e);
    }
}

Tensor SELUActivation::Backward(const Tensor& grad_output, const Tensor& input) {
    try {
        af::array grad = TensorToAf(grad_output);
        af::array x = TensorToAf(input);
        // d(SELU)/dx = scale * alpha * exp(x) for x <= 0, scale elsewhere (NaN included, as torch)
        af::array grad_input = grad * SCALE * af::select(x <= 0, ALPHA * af::exp(x), 1.0f);
        return AfToTensor(grad_input, input);
    } catch (const af::exception& e) {
        ThrowActivationDeviceError("SELU::Backward", e);
    }
}

// ============================================================================
// PReLU Implementation - Parametric ReLU
// ============================================================================

PReLUActivation::PReLUActivation(int num_parameters, float init)
    : num_parameters_(num_parameters) {
    if (num_parameters_ <= 0 || !std::isfinite(init)) {
        throw std::invalid_argument(
            "PReLU requires a positive parameter count and finite initial value");
    }
    // Initialize alpha with the init value
    alpha_ = Tensor({static_cast<size_t>(num_parameters)}, DataType::Float32);
    float* alpha_data = alpha_.MutableData<float>();
    for (int i = 0; i < num_parameters; ++i) {
        alpha_data[i] = init;
    }
    grad_alpha_ = Tensor::Zeros({static_cast<size_t>(num_parameters)});
}

void PReLUActivation::SetAlpha(const Tensor& alpha) {
    if (alpha.GetDataType() != DataType::Float32 ||
        alpha.Shape() != std::vector<size_t>{
                             static_cast<size_t>(num_parameters_)}) {
        throw std::invalid_argument(
            "PReLU alpha must be Float32 with shape [num_parameters]");
    }
    alpha_ = alpha;
}

Tensor PReLUActivation::Forward(const Tensor& input) {
    ValidateFloat32UnaryActivation(input, "PReLU");
    if (num_parameters_ != 1 &&
        (input.Shape().size() < 2 ||
         input.Shape()[1] != static_cast<size_t>(num_parameters_))) {
        throw std::invalid_argument(
            "PReLU channel parameters must match input dimension 1");
    }
    try {
        af::array x = input.GetSemanticArray();
        af::array alpha = alpha_.GetSemanticArray();

        // PReLU: max(0, x) + alpha * min(0, x); NaN stays NaN.
        af::array positive = MaxKeepingNaN(x, 0.0f);
        af::array negative = MinKeepingNaN(x, 0.0f);

        af::array output;
        if (num_parameters_ == 1) {
            // Shared alpha across all channels
            output = positive + alpha(0) * negative;
        } else {
            // Per-channel alpha (for CNNs)
            // Input shape assumed: [batch, channels, ...] or similar
            // Reshape alpha for broadcasting
            af::dim4 alpha_shape(1, 1, 1, 1);
            // Assume channels are in dim 1 (after batch in dim 0 for AF column-major)
            alpha_shape[1] = static_cast<dim_t>(num_parameters_);
            af::array alpha_bc = af::moddims(alpha, alpha_shape);

            // Tile to match input dimensions
            af::dim4 tile_dims = x.dims();
            tile_dims[1] = 1;  // Don't tile along channel dimension
            alpha_bc = af::tile(alpha_bc, tile_dims);

            output = positive + alpha_bc * negative;
        }

        return Tensor::FromSemanticArray(output, input.Shape());
    } catch (const af::exception& e) {
        ThrowActivationDeviceError("PReLU::Forward", e);
    }
}

Tensor PReLUActivation::Backward(const Tensor& grad_output, const Tensor& input) {
    ValidateFloat32ActivationBackward(grad_output, input, "PReLU");
    if (num_parameters_ != 1 &&
        (input.Shape().size() < 2 ||
         input.Shape()[1] != static_cast<size_t>(num_parameters_))) {
        throw std::invalid_argument(
            "PReLU channel parameters must match input dimension 1");
    }
    try {
        af::array grad = grad_output.GetSemanticArray();
        af::array x = input.GetSemanticArray();
        af::array alpha = alpha_.GetSemanticArray();

        // Gradient w.r.t input: 1 for x > 0, alpha elsewhere (NaN included, as torch)
        af::array positive_mask = (x > 0).as(af::dtype::f32);
        af::array negative_mask = 1.0f - positive_mask;

        af::array grad_input;
        if (num_parameters_ == 1) {
            grad_input = grad * (positive_mask + alpha(0) * negative_mask);

            // Gradient w.r.t alpha: sum of grad * min(0, x)
            af::array grad_alpha_arr =
                af::sum(af::flat(grad * MinKeepingNaN(x, 0.0f)));
            grad_alpha_ = Tensor::FromSemanticArray(
                af::moddims(grad_alpha_arr, af::dim4(1)), {1});
        } else {
            // Per-channel
            af::dim4 alpha_shape(1, 1, 1, 1);
            alpha_shape[1] = static_cast<dim_t>(num_parameters_);
            af::array alpha_bc = af::moddims(alpha, alpha_shape);
            af::dim4 tile_dims = x.dims();
            tile_dims[1] = 1;
            alpha_bc = af::tile(alpha_bc, tile_dims);

            grad_input = grad * (positive_mask + alpha_bc * negative_mask);

            // Gradient w.r.t alpha per channel
            af::array negative = MinKeepingNaN(x, 0.0f);
            af::array grad_times_neg = grad * negative;
            // Sum over every semantic dimension except channel dimension 1.
            af::array grad_alpha_arr = grad_times_neg;
            for (int dimension = 3; dimension >= 0; --dimension) {
                if (dimension != 1) {
                    grad_alpha_arr = af::sum(grad_alpha_arr, dimension);
                }
            }
            grad_alpha_ = Tensor::FromSemanticArray(
                af::moddims(grad_alpha_arr, af::dim4(num_parameters_)),
                {static_cast<size_t>(num_parameters_)});
        }

        return Tensor::FromSemanticArray(grad_input, input.Shape());
    } catch (const af::exception& e) {
        ThrowActivationDeviceError("PReLU::Backward", e);
    }
}

} // namespace cyxwiz
