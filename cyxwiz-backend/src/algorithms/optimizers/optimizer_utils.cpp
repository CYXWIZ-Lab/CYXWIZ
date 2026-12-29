#include "optimizer_utils.h"

#include "cyxwiz/tensor.h"

#include <cmath>
#include <limits>
#include <stdexcept>

#include <arrayfire.h>

namespace cyxwiz {
namespace optimizer_detail {

bool ValidNonNegative(double value) {
    return std::isfinite(value) && value >= 0.0 && value <= (std::numeric_limits<float>::max)() &&
           (value == 0.0 || static_cast<float>(value) > 0.0f);
}

void ValidateNonNegative(double value, const char* optimizer, const char* field) {
    if (!ValidNonNegative(value)) {
        throw std::invalid_argument(std::string(optimizer) + " requires finite non-negative " + field +
                                    " representable in Float32");
    }
}

void ValidateBeta(double value, const char* optimizer, const char* field) {
    if (!ValidNonNegative(value) || static_cast<float>(value) >= 1.0f)
        throw std::invalid_argument(std::string(optimizer) + " requires " + field + " in [0, 1) in Float32");
}

void ValidateStep(int step, double learning_rate, const char* operation) {
    // A scheduler may have replaced the constructor's rate since the last step.
    ValidateNonNegative(learning_rate, operation, "learning rate");
    if (step == (std::numeric_limits<int>::max)())
        throw std::overflow_error(std::string(operation) + " update count overflow");
}

bool ValidateStateRate(double value, const char* optimizer, std::string& error) {
    if (ValidNonNegative(value)) return true;
    error = std::string(optimizer) + " optimizer state has an invalid Float32 learning rate.";
    return false;
}

void ThrowOptimizerDeviceError(const char* operation_name, const af::exception& error) {
    throw std::runtime_error(std::string(operation_name) + " failed on the ArrayFire device: " + error.what());
}

void ValidateOptimizerStepTensors(
    const char* operation_name,
    const std::string& parameter_name,
    const Tensor& parameter,
    const Tensor& gradient) {
    const bool wrong_type = parameter.GetDataType() != DataType::Float32 || gradient.GetDataType() != DataType::Float32;
    if (!wrong_type && parameter.Shape() == gradient.Shape()) return;
    const std::string operation = operation_name ? operation_name : "Optimizer::Step";
    const std::string name = parameter_name.empty() ? "parameter" : parameter_name;
    if (wrong_type) {
        throw std::invalid_argument(
            operation + " requires Float32 parameter and gradient tensors for '" +
            name + "'.");
    }
    throw std::invalid_argument(operation + " gradient shape does not match parameter '" + name + "'.");
}

} // namespace optimizer_detail
} // namespace cyxwiz
