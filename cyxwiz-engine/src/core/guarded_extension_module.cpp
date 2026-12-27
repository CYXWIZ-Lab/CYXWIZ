#include "guarded_extension_module.h"

#include <set>
#include <stdexcept>
#include <utility>

namespace cyxwiz {

std::string FormatTensorShape(const std::vector<size_t>& shape) {
    std::string text = "[";
    for (size_t i = 0; i < shape.size(); ++i) {
        if (i > 0) text += ", ";
        text += std::to_string(shape[i]);
    }
    return text + "]";
}

GuardedExtensionModule::GuardedExtensionModule(std::unique_ptr<Module> inner,
                                               std::string node_name, std::string type_id,
                                               std::vector<size_t> expected_sample_shape,
                                               std::shared_ptr<void> lease)
    : inner_(std::move(inner)),
      node_name_(std::move(node_name)),
      type_id_(std::move(type_id)),
      expected_sample_shape_(std::move(expected_sample_shape)),
      lease_(std::move(lease)) {
    if (!inner_) {
        throw std::invalid_argument("extension node '" + node_name_ + "' (" + type_id_ +
                                    ") has no module");
    }
}

void GuardedExtensionModule::Fail(const std::string& what) const {
    throw std::runtime_error("Extension node '" + node_name_ + "' (" + type_id_ + "): " + what);
}

void GuardedExtensionModule::CheckOutput(const Tensor& input, const Tensor& output) const {
    const auto& in = input.Shape();
    const auto& out = output.Shape();
    // The batch dimension, when the input has one beyond the sample shape,
    // must survive the node.
    if (out.empty()) Fail("returned an empty tensor");
    if (expected_sample_shape_.empty()) return;
    const bool batched = out.size() == expected_sample_shape_.size() + 1;
    const std::vector<size_t> sample(batched ? out.begin() + 1 : out.begin(), out.end());
    if (sample != expected_sample_shape_) {
        Fail("expected output shape " + FormatTensorShape(expected_sample_shape_) + " per sample, got " +
             FormatTensorShape(out) + " for input " + FormatTensorShape(in));
    }
    if (batched && !in.empty() && in[0] != out[0]) {
        Fail("changed the batch size from " + std::to_string(in[0]) + " to " + std::to_string(out[0]));
    }
}

Tensor GuardedExtensionModule::Forward(const Tensor& input) {
    Tensor output;
    try {
        output = inner_->Forward(input);
    } catch (const std::exception& e) {
        Fail(std::string("forward failed: ") + e.what());
    }
    CheckOutput(input, output);
    last_input_shape_ = input.Shape();
    return output;
}

Tensor GuardedExtensionModule::Backward(const Tensor& grad_output) {
    Tensor grad_input;
    try {
        grad_input = inner_->Backward(grad_output);
    } catch (const std::exception& e) {
        Fail(std::string("backward failed: ") + e.what());
    }
    if (!last_input_shape_.empty() && grad_input.Shape() != last_input_shape_) {
        Fail("backward returned gradient shape " + FormatTensorShape(grad_input.Shape()) +
             ", expected the input shape " + FormatTensorShape(last_input_shape_));
    }
    return grad_input;
}

std::map<std::string, Tensor> GuardedExtensionModule::GetParameters() {
    return inner_->GetParameters();
}

void GuardedExtensionModule::SetParameters(const std::map<std::string, Tensor>& params) {
    inner_->SetParameters(params);
}

std::map<std::string, Tensor> GuardedExtensionModule::GetGradients() {
    auto gradients = inner_->GetGradients();
    if (!gradients_checked_) {
        // State the module keeps without training it takes no gradient.
        auto parameters = inner_->GetParameters();
        for (const auto& name : inner_->GetStateNames()) parameters.erase(name);
        std::set<std::string> parameter_keys;
        std::set<std::string> gradient_keys;
        for (const auto& [key, value] : parameters) parameter_keys.insert(key);
        for (const auto& [key, value] : gradients) gradient_keys.insert(key);
        if (parameter_keys != gradient_keys) {
            Fail("its gradients do not match its parameters (" + std::to_string(parameter_keys.size()) +
                 " parameters, " + std::to_string(gradient_keys.size()) + " gradients)");
        }
        for (const auto& [key, value] : parameters) {
            if (gradients.at(key).Shape() != value.Shape()) {
                Fail("gradient of '" + key + "' has shape " + FormatTensorShape(gradients.at(key).Shape()) +
                     ", the parameter has " + FormatTensorShape(value.Shape()));
            }
        }
        gradients_checked_ = true;
    }
    return gradients;
}

bool GuardedExtensionModule::HasParameters() const { return inner_->HasParameters(); }

std::vector<std::string> GuardedExtensionModule::GetStateNames() const { return inner_->GetStateNames(); }

std::vector<std::string> GuardedExtensionModule::GetNoDecayNames() const { return inner_->GetNoDecayNames(); }

size_t GuardedExtensionModule::CachedElementsPerSample(const std::vector<size_t>& sample_input_shape) const {
    return inner_->CachedElementsPerSample(sample_input_shape);
}

size_t GuardedExtensionModule::BackwardWorkingElementsPerSample(const std::vector<size_t>& sample_input_shape) const {
    return inner_->BackwardWorkingElementsPerSample(sample_input_shape);
}

std::string GuardedExtensionModule::GetName() const { return inner_->GetName(); }

void GuardedExtensionModule::SetTraining(bool training) {
    Module::SetTraining(training);
    inner_->SetTraining(training);
}

Module::IncrementalDecoding GuardedExtensionModule::GetIncrementalDecoding() const {
    return inner_->GetIncrementalDecoding();
}

Tensor GuardedExtensionModule::ForwardIncremental(const Tensor& input, size_t position_offset) {
    try {
        return inner_->ForwardIncremental(input, position_offset);
    } catch (const std::exception& e) {
        Fail(std::string("incremental forward failed: ") + e.what());
    }
}

void GuardedExtensionModule::ResetIncrementalState() { inner_->ResetIncrementalState(); }

GuardedExtensionLoss::GuardedExtensionLoss(std::unique_ptr<Loss> inner,
                                           std::string node_name, std::string type_id,
                                           std::shared_ptr<void> lease)
    : Loss(inner ? inner->GetReduction() : Reduction::Mean),
      inner_(std::move(inner)),
      node_name_(std::move(node_name)),
      type_id_(std::move(type_id)),
      lease_(std::move(lease)) {
    if (!inner_) {
        throw std::invalid_argument("extension loss '" + node_name_ + "' (" + type_id_ + ") has no loss");
    }
}

void GuardedExtensionLoss::Fail(const std::string& what) const {
    throw std::runtime_error("Extension loss '" + node_name_ + "' (" + type_id_ + "): " + what);
}

Tensor GuardedExtensionLoss::Forward(const Tensor& predictions, const Tensor& targets) {
    Tensor loss;
    try {
        loss = inner_->Forward(predictions, targets);
    } catch (const std::exception& e) {
        Fail(std::string("forward failed: ") + e.what());
    }
    if (loss.NumElements() != 1) {
        Fail("forward must return one value, got shape " + FormatTensorShape(loss.Shape()));
    }
    return loss;
}

Tensor GuardedExtensionLoss::Backward(const Tensor& predictions, const Tensor& targets) {
    Tensor gradient;
    try {
        gradient = inner_->Backward(predictions, targets);
    } catch (const std::exception& e) {
        Fail(std::string("backward failed: ") + e.what());
    }
    if (gradient.Shape() != predictions.Shape()) {
        Fail("backward returned gradient shape " + FormatTensorShape(gradient.Shape()) +
             ", expected the predictions' shape " + FormatTensorShape(predictions.Shape()));
    }
    return gradient;
}

std::string GuardedExtensionLoss::GetName() const { return inner_->GetName(); }

const Tensor* GuardedExtensionLoss::GetLastMeanReductionDenominator() const {
    return inner_->GetLastMeanReductionDenominator();
}

}  // namespace cyxwiz
