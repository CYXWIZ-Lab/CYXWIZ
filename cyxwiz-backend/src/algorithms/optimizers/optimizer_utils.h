#pragma once

#include <string>

#include <arrayfire.h>

namespace cyxwiz {

class Tensor;

namespace optimizer_detail {

// The public settings are doubles but every optimizer kernel consumes Float32.
// Zero is meaningful (warmup, no momentum). Nonzero settings must survive narrowing.
bool ValidNonNegative(double value);
void ValidateNonNegative(double value, const char* optimizer, const char* field);
void ValidateBeta(double value, const char* optimizer, const char* field);
void ValidateStep(int step, double learning_rate, const char* operation);
bool ValidateStateRate(double value, const char* optimizer, std::string& error);

// One ArrayFire path (the CPU is ArrayFire's CPU backend): a device error is
// reported, not hidden behind host loops.
[[noreturn]] void ThrowOptimizerDeviceError(const char* operation_name, const af::exception& error);
void ValidateOptimizerStepTensors(
    const char* operation_name,
    const std::string& parameter_name,
    const Tensor& parameter,
    const Tensor& gradient);

} // namespace optimizer_detail
} // namespace cyxwiz
