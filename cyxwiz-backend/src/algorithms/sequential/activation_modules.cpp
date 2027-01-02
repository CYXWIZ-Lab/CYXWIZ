#include <cyxwiz/sequential.h>

#include <arrayfire.h>
#include <stdexcept>

namespace cyxwiz {
namespace {

// The debugger can differentiate an evaluation more than once. Keep the
// ArrayFire buffer used by Forward until the next attempt, without cloning
// a current host mirror or retaining the previous batch during execution.
template <class Op>
Tensor ForwardActivation(Op& op, const Tensor& input, Tensor& saved, bool semantic) {
    saved = Tensor();
    Tensor output = op.Forward(input);
    if (semantic) {
        saved = Tensor::FromSemanticArray(input.GetSemanticArray(), input.Shape());
    } else {
        Tensor snapshot(input.GetArray());
        // Native ArrayFire shapes omit trailing singleton dimensions.
        if (snapshot.Shape() != input.Shape()) snapshot = snapshot.Reshape(input.Shape());
        saved = std::move(snapshot);
    }
    return output;
}

template <class Op>
Tensor BackwardActivation(Op& op, const Tensor& grad, const Tensor& saved) {
    if (saved.Shape().empty()) throw std::logic_error("Activation backward requires a successful forward");
    return op.Backward(grad, saved);
}

}  // namespace

// ============================================================================
// ReLUModule Implementation
// ============================================================================

ReLUModule::ReLUModule() {
    activation_ = std::make_unique<ReLU>();
}

Tensor ReLUModule::Forward(const Tensor& input) {
    return ForwardActivation(*activation_, input, input_cache_, true);
}

Tensor ReLUModule::Backward(const Tensor& grad_output) {
    return BackwardActivation(*activation_, grad_output, input_cache_);
}

// ============================================================================
// PReLUModule Implementation
// ============================================================================

PReLUModule::PReLUModule(int num_parameters, float init)
    : activation_(
          std::make_unique<PReLUActivation>(num_parameters, init))
    , num_parameters_(num_parameters) {}

Tensor PReLUModule::Forward(const Tensor& input) {
    return ForwardActivation(*activation_, input, input_cache_, true);
}

Tensor PReLUModule::Backward(const Tensor& grad_output) {
    return BackwardActivation(*activation_, grad_output, input_cache_);
}

std::map<std::string, Tensor> PReLUModule::GetParameters() {
    return {{"alpha", activation_->GetAlpha()}};
}

void PReLUModule::SetParameters(
    const std::map<std::string, Tensor>& params) {
    const auto alpha = params.find("alpha");
    if (alpha != params.end()) {
        activation_->SetAlpha(alpha->second);
    }
}

std::map<std::string, Tensor> PReLUModule::GetGradients() {
    return {{"alpha", activation_->GetAlphaGradient()}};
}

void PReLUModule::ReleaseGradients() { activation_->ReleaseGradients(); }

std::string PReLUModule::GetName() const {
    return "PReLU(num_parameters=" + std::to_string(num_parameters_) + ")";
}

// ============================================================================
// SigmoidModule Implementation
// ============================================================================

SigmoidModule::SigmoidModule() {
    activation_ = std::make_unique<Sigmoid>();
}

Tensor SigmoidModule::Forward(const Tensor& input) {
    return ForwardActivation(*activation_, input, input_cache_, true);
}

Tensor SigmoidModule::Backward(const Tensor& grad_output) {
    return BackwardActivation(*activation_, grad_output, input_cache_);
}

// ============================================================================
// TanhModule Implementation
// ============================================================================

TanhModule::TanhModule() {
    activation_ = std::make_unique<Tanh>();
}

Tensor TanhModule::Forward(const Tensor& input) {
    return ForwardActivation(*activation_, input, input_cache_, true);
}

Tensor TanhModule::Backward(const Tensor& grad_output) {
    return BackwardActivation(*activation_, grad_output, input_cache_);
}

// ============================================================================
// LeakyReLUModule Implementation
// ============================================================================

LeakyReLUModule::LeakyReLUModule(float negative_slope)
    : negative_slope_(negative_slope)
{
    activation_ = std::make_unique<LeakyReLUActivation>(negative_slope);
}

Tensor LeakyReLUModule::Forward(const Tensor& input) {
    return ForwardActivation(*activation_, input, input_cache_, false);
}

Tensor LeakyReLUModule::Backward(const Tensor& grad_output) {
    return BackwardActivation(*activation_, grad_output, input_cache_);
}

std::string LeakyReLUModule::GetName() const {
    return "LeakyReLU(slope=" + std::to_string(negative_slope_) + ")";
}

// ============================================================================
// ELUModule Implementation
// ============================================================================

ELUModule::ELUModule(float alpha)
    : alpha_(alpha)
{
    activation_ = std::make_unique<ELUActivation>(alpha);
}

Tensor ELUModule::Forward(const Tensor& input) {
    return ForwardActivation(*activation_, input, input_cache_, false);
}

Tensor ELUModule::Backward(const Tensor& grad_output) {
    return BackwardActivation(*activation_, grad_output, input_cache_);
}

std::string ELUModule::GetName() const {
    return "ELU(alpha=" + std::to_string(alpha_) + ")";
}

// ============================================================================
// SELUModule Implementation (TOFIX140 A2)
// ============================================================================

SELUModule::SELUModule() : activation_(std::make_unique<SELUActivation>()) {}

Tensor SELUModule::Forward(const Tensor& input) {
    return ForwardActivation(*activation_, input, input_cache_, false);
}

Tensor SELUModule::Backward(const Tensor& grad_output) {
    return BackwardActivation(*activation_, grad_output, input_cache_);
}

// ============================================================================
// GELUModule Implementation
// ============================================================================

GELUModule::GELUModule() {
    activation_ = std::make_unique<GELUActivation>();
}

Tensor GELUModule::Forward(const Tensor& input) {
    return ForwardActivation(*activation_, input, input_cache_, false);
}

Tensor GELUModule::Backward(const Tensor& grad_output) {
    return BackwardActivation(*activation_, grad_output, input_cache_);
}

// ============================================================================
// SwishModule Implementation
// ============================================================================

SwishModule::SwishModule() {
    activation_ = std::make_unique<SwishActivation>();
}

Tensor SwishModule::Forward(const Tensor& input) {
    return ForwardActivation(*activation_, input, input_cache_, false);
}

Tensor SwishModule::Backward(const Tensor& grad_output) {
    return BackwardActivation(*activation_, grad_output, input_cache_);
}

// ============================================================================
// MishModule Implementation
// ============================================================================

MishModule::MishModule() {
    activation_ = std::make_unique<MishActivation>();
}

Tensor MishModule::Forward(const Tensor& input) {
    return ForwardActivation(*activation_, input, input_cache_, false);
}

Tensor MishModule::Backward(const Tensor& grad_output) {
    return BackwardActivation(*activation_, grad_output, input_cache_);
}

// ============================================================================
// HardswishModule Implementation
// ============================================================================

HardswishModule::HardswishModule() {
    activation_ = std::make_unique<HardswishActivation>();
}

Tensor HardswishModule::Forward(const Tensor& input) {
    return ForwardActivation(*activation_, input, input_cache_, false);
}

Tensor HardswishModule::Backward(const Tensor& grad_output) {
    return BackwardActivation(*activation_, grad_output, input_cache_);
}

// ============================================================================
// HardsigmoidModule Implementation
// ============================================================================

HardsigmoidModule::HardsigmoidModule() {
    activation_ = std::make_unique<HardsigmoidActivation>();
}

Tensor HardsigmoidModule::Forward(const Tensor& input) {
    return ForwardActivation(*activation_, input, input_cache_, false);
}

Tensor HardsigmoidModule::Backward(const Tensor& grad_output) {
    return BackwardActivation(*activation_, grad_output, input_cache_);
}

// ============================================================================
// ReLU6Module Implementation
// ============================================================================

ReLU6Module::ReLU6Module() {
    activation_ = std::make_unique<ReLU6Activation>();
}

Tensor ReLU6Module::Forward(const Tensor& input) {
    return ForwardActivation(*activation_, input, input_cache_, false);
}

Tensor ReLU6Module::Backward(const Tensor& grad_output) {
    return BackwardActivation(*activation_, grad_output, input_cache_);
}

} // namespace cyxwiz
