#include "executable_model.h"

#include "dense_chain_runner.h"

#include <chrono>
#include <stdexcept>
#include <string>

namespace cyxwiz {

SequentialExecutableModel::SequentialExecutableModel(std::shared_ptr<SequentialModel> model)
    : model_(std::move(model)) {
    if (!model_) {
        throw std::invalid_argument("SequentialExecutableModel requires a model");
    }
}

Tensor SequentialExecutableModel::Forward(const Tensor& input) {
    ReadSequenceLengthsFromInput(input);
    if (stop_) return model_->ForwardModules(input, 0, *stop_);
    if (dense_chains_) {
        if (!layer_forward_observer_ && !layer_backward_observer_ && !history_) return dense_chains_->Forward(input);
        dense_chains_->NoteObserved();  // every layer below, where the observers see it
    }
    if (!layer_forward_observer_) return model_->Forward(input);
    // Module by module, so the observer sees each layer (Backward reads only
    // what each module kept from its own forward). The first module reads the
    // input as it is, as SequentialModel::Forward does (no host copy).
    if (model_->Size() == 0) return input;
    Tensor current;
    for (size_t i = 0; i < model_->Size(); ++i) {
        const Tensor& layer_input = i == 0 ? input : current;
        const auto start = std::chrono::steady_clock::now();
        Tensor output = model_->GetModule(i)->Forward(layer_input);
        layer_forward_observer_(
            i, layer_input, output,
            std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - start).count());
        current = std::move(output);
    }
    return current;
}

Tensor SequentialExecutableModel::Backward(const Tensor& grad_output) {
    size_t lowest = 0;
    if (MayStopEarly())
        while (lowest < model_->Size() && !Trains(*model_->GetModule(lowest))) ++lowest;
    // After a Forward that ran a chain fused (no observer was set then)
    if (dense_chains_ && dense_chains_->Pending()) {
        Tensor grad = dense_chains_->Backward(grad_output, lowest);
        for (size_t i = 0; i < model_->Size(); ++i)
            if (Module* module = model_->GetModule(i); !module->IsTrainable()) ReleaseModuleGradients(*module);
        return grad;
    }
    if (!layer_backward_observer_ && !history_) {
        Tensor grad = model_->BackwardModules(grad_output, lowest, model_->Size());
        return lowest == 0 ? grad : Tensor();
    }
    const size_t count = model_->Size();
    if (count == 0) return grad_output;
    Tensor grad;
    for (size_t i = count; i-- > 0;) {
        const Tensor& layer_grad = i + 1 == count ? grad_output : grad;
        if (layer_backward_observer_) layer_backward_observer_(i, layer_grad);
        if (history_) history_->Sequential(i, false, layer_grad);
        grad = model_->GetModule(i)->Backward(layer_grad);
        if (!model_->GetModule(i)->IsTrainable()) ReleaseModuleGradients(*model_->GetModule(i));
        if (history_) history_->Sequential(i, true, grad);
    }
    return grad;
}

bool SequentialExecutableModel::SupportsSparseCsrInput() const {
    return model_->SupportsSparseCsrInput();
}

Tensor SequentialExecutableModel::ForwardSparseCsr(
    const LinearSparseCsrBatchView& input) {
    if (stop_) return model_->ForwardSparseCsr(input, *stop_);
    if (dense_chains_) dense_chains_->NoteSparseBatch();
    return model_->ForwardSparseCsr(input);
}

void SequentialExecutableModel::BackwardSparseCsr(
    const LinearSparseCsrBatchView& input,
    const Tensor& grad_output) {
    model_->BackwardSparseCsr(input, grad_output);
}

void SequentialExecutableModel::StopAfterNode(std::optional<int> node_id) {
    stop_.reset();
    if (!node_id) return;
    const auto end = node_ends_.find(*node_id);
    if (end == node_ends_.end())
        throw std::invalid_argument("the model has no layer of node " + std::to_string(*node_id) + " to stop after");
    stop_ = end->second;
}

void SequentialExecutableModel::SetTraining(bool training) {
    model_->SetTraining(training);
}

std::map<std::string, Tensor> SequentialExecutableModel::GetParameters() {
    return model_->GetParameters();
}

void SequentialExecutableModel::SetParameters(const std::map<std::string, Tensor>& params) {
    model_->SetParameters(params);
}

std::vector<ModelStateEntry> SequentialExecutableModel::GetState() {
    return model_->GetState();
}

std::map<std::string, Tensor> SequentialExecutableModel::GetGradients() {
    return model_->GetGradients();
}

void SequentialExecutableModel::UpdateParameters(Optimizer* optimizer) {
    model_->UpdateParameters(optimizer);
}

} // namespace cyxwiz
