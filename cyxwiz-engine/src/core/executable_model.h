#pragma once

#include "token_lengths.h"

#include <cyxwiz/optimizer.h>
#include <cyxwiz/sequence_lengths.h>
#include <cyxwiz/sequential.h>
#include <cyxwiz/tensor.h>

#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace cyxwiz {

struct Batch;  // dataset_batcher.h

// Synchronous observations on the training thread. The recorder never owns a
// model tensor. Observe the return before it joins any other consumer's value.
struct BackwardObserver {
    virtual ~BackwardObserver() = default;
    virtual void LossReturn(size_t head, const Tensor& value) noexcept = 0;
    virtual void Sequential(size_t module, bool input, const Tensor& value) noexcept = 0;
    virtual void Graph(int node, int pin, int slot, bool input, int source, int output,
                       const Tensor* value, int axis = -1, const char* note = "") noexcept = 0;
};

// A layer module that reads a padded batch's lengths, and the input they come
// from (TOFIX251 251.13): 0 for the one input of a run; a part's index in
// TrainingConfiguration::fields for a source with named parts.
// A module that reads by slot (SequenceLengthsBySlotReader, TOFIX251 251.16)
// takes the input's lengths on `slot`; a module after a layer that makes its
// lengths (SequenceLengthsMaker) reads them, made_by that layer's module
// (`field` then names the part they stand for), handed on after its forward.
struct SequenceLengthsRoute {
    size_t module_index = 0;
    size_t field = 0;
    size_t slot = 0;
    std::optional<size_t> made_by = std::nullopt;

    bool operator==(const SequenceLengthsRoute&) const = default;
};

/**
 * Narrow training-runtime model interface.
 *
 * Existing training still owns SequentialModel directly. This interface is the
 * compatibility bridge for future graph execution, where a model may need to
 * execute by node/pin plan instead of a single ordered module list.
 */
class IExecutableModel {
public:
    // Called after each layer module's forward, in run order: the module's
    // index in the model, its (first) input, its output and the time it took
    // (Local Debug's per-layer trace, TOFIX178 6.0a). While unset nothing is
    // called and the forward runs as usual.
    using LayerForwardObserver = std::function<void(
        size_t module_index, const Tensor& input, const Tensor& output, float forward_ms)>;
    // Called in Backward with the gradient that reached each layer module's
    // output (summed over its consumers), before the module's own backward
    // (the Studio Debugger's gradient at a layer, TOFIX204). While unset
    // nothing is called and the backward runs as usual.
    using LayerBackwardObserver = std::function<void(size_t module_index, const Tensor& grad_output)>;

    virtual ~IExecutableModel() = default;

    virtual Tensor Forward(const Tensor& input) = 0;
    // A batch from a source with several named parts (Batch::fields, a
    // paired speech set; TOFIX251 251.13): each part bound as an input on its
    // own pin. A model that takes one input refuses it (Compile builds a graph
    // model for such a source).
    virtual Tensor ForwardFields(const Batch& /*batch*/) {
        throw std::runtime_error("this model takes one input; the batch has named parts");
    }
    virtual Tensor Backward(const Tensor& grad_output) = 0;
    // A graph with several losses (TOFIX251 251.15): one forward makes every
    // loss's prediction (a head each, in the losses' order; the forward
    // returns the first's), and one backward takes a gradient per head, the
    // consumers' gradients summed where the heads share layers. A model of
    // one loss has one head: BackwardHeads({g}) is Backward(g).
    virtual size_t HeadCount() const { return 1; }
    // Head `head`'s prediction from the last forward (head 0 is what the
    // forward returned).
    virtual Tensor Prediction(size_t /*head*/) const {
        throw std::runtime_error("this model has one prediction: the forward's output");
    }
    // What left output pin `pin_id` of node `node_id` in the last forward
    // (TOFIX251 251.16a: a loss target made inside the model, a Monotonic
    // Alignment's Durations, read after the forward). A model that keeps no
    // node's output refuses it.
    virtual Tensor OutputOf(int /*node_id*/, int /*pin_id*/) const {
        throw std::runtime_error("this model keeps no node's output: a target made inside the model needs a graph "
                                 "model");
    }
    // One gradient per head (fewer: the heads after them get none; an empty
    // tensor: that head gets none). Returns the input gradient.
    virtual Tensor BackwardHeads(const std::vector<Tensor>& head_gradients) {
        if (head_gradients.size() != 1) throw std::runtime_error("this model has one head and takes one gradient");
        return Backward(head_gradients.front());
    }
    virtual bool SupportsSparseCsrInput() const { return false; }
    virtual Tensor ForwardSparseCsr(
        const LinearSparseCsrBatchView& /*input*/) {
        throw std::runtime_error(
            "Executable model does not support sparse CSR input");
    }
    virtual void BackwardSparseCsr(
        const LinearSparseCsrBatchView& /*input*/,
        const Tensor& /*grad_output*/) {
        throw std::runtime_error(
            "Executable model does not support sparse CSR input");
    }
    // From now on a forward runs only what node `node_id`'s output needs and
    // returns that output (a layer inside the model whose numbers are compared:
    // ForwardEmbeddings, training_pass.h); nullopt: the whole model again. No
    // backward follows a forward that stopped. Throws std::invalid_argument
    // for a node that is no part of the model.
    virtual void StopAfterNode(std::optional<int> node_id) = 0;
    virtual void SetTraining(bool training) = 0;

    virtual std::map<std::string, Tensor> GetParameters() = 0;
    virtual void SetParameters(const std::map<std::string, Tensor>& params) = 0;
    virtual std::map<std::string, Tensor> GetGradients() = 0;
    // The GetParameters() keys that are state, not trained (BatchNorm's
    // running statistics): no gradient is expected for them.
    virtual std::set<std::string> GetStateParameterNames() const { return {}; }
    // GetParameters() without the frozen layers: what the optimizer steps.
    virtual std::map<std::string, Tensor> GetTrainableParameters() { return GetParameters(); }
    // The GetParameters() keys of frozen layers: kept and saved, never
    // stepped, and no gradient is expected for them.
    virtual std::set<std::string> GetFrozenParameterNames() const { return {}; }
    virtual void UpdateParameters(Optimizer* optimizer) = 0;
    // Every stored value, frozen layers and statistics included, in layer
    // order (SequentialModel::GetState). SetParameters accepts these names.
    virtual std::vector<ModelStateEntry> GetState() = 0;
    // Layers that hold parameters (graph operations such as Add are not counted).
    virtual size_t LayerCount() const = 0;
    // The layer module at a module index (BuiltModuleProvenance::module_index).
    virtual Module* LayerModule(size_t module_index) = 0;

    // The layer modules that read a padded batch's lengths, each with the
    // input they come from (TOFIX242 2.5f, Q21: the builder routes them,
    // sequence_length_readers.h; TOFIX251 251.13: per input).
    void RouteSequenceLengths(std::vector<SequenceLengthsRoute> routes) { length_readers_ = std::move(routes); }
    bool ReadsSequenceLengths() const { return !length_readers_.empty(); }
    // A padded batch's lengths of input `field` to the modules routed to it,
    // before a forward: each uses them for its next forward only, so no other
    // forward inherits them. `field`: a part's index in
    // TrainingConfiguration::fields; 0 for the one input of a run.
    void SetSequenceLengths(size_t field, const std::shared_ptr<const SequenceLengths>& lengths) {
        for (const SequenceLengthsRoute& route : length_readers_) {
            if (route.field != field || route.made_by) continue;
            Module* module = LayerModule(route.module_index);
            if (auto* reader = dynamic_cast<SequenceLengthReader*>(module))
                reader->SetSequenceLengths(lengths);
            else if (auto* slots = dynamic_cast<SequenceLengthsBySlotReader*>(module))
                slots->SetSequenceLengthsAt(route.slot, lengths);
        }
        lengths_given_ = true;  // null: this forward reads none
    }
    // After module `maker_module`'s forward (a SequenceLengthsMaker, TOFIX251
    // 251.16): the lengths it made to the modules routed made_by it, for
    // their next forward. Nothing for any other module.
    void HandOnMadeSequenceLengths(size_t maker_module) {
        const auto* maker = dynamic_cast<const SequenceLengthsMaker*>(LayerModule(maker_module));
        if (!maker) return;
        for (const SequenceLengthsRoute& route : length_readers_)
            if (route.made_by == maker_module)
                if (auto* reader = dynamic_cast<SequenceLengthReader*>(LayerModule(route.module_index)))
                    reader->SetSequenceLengths(maker->MadeSequenceLengths());
    }
    // The one input's lengths (field 0): a run without named parts.
    void SetSequenceLengths(const std::shared_ptr<const SequenceLengths>& lengths) { SetSequenceLengths(0, lengths); }
    // The pad id of the run's token ids (TOFIX242 2.5i): a forward given no
    // lengths (every forward outside training, Run Test and the smoke run:
    // the Studio Debugger, explanations, layer views) reads them from its
    // input's ids (SequenceLengthsFromTokenIds), so it runs as training did.
    void SetTokenPadId(std::optional<int64_t> pad_id) { token_pad_id_ = pad_id; }
    std::optional<int64_t> TokenPadId() const { return token_pad_id_; }

    LayerForwardObserver ExchangeForwardObserver(LayerForwardObserver observer) {
        layer_forward_observer_.swap(observer);
        return observer;
    }
    void SetLayerForwardObserver(LayerForwardObserver observer) {
        layer_forward_observer_ = std::move(observer);
    }
    LayerBackwardObserver ExchangeBackwardObserver(LayerBackwardObserver observer) {
        layer_backward_observer_.swap(observer);
        return observer;
    }
    void SetLayerBackwardObserver(LayerBackwardObserver observer) {
        layer_backward_observer_ = std::move(observer);
    }
    // Whether Backward's caller uses the gradient it returns, the input's. A
    // training step does not: the pass then ends at the lowest layer that
    // trains, and the tensor returned may be empty. An observer sees every
    // layer, so with one the whole pass runs.
    bool ExchangeInputGradientWanted(bool wanted) { return std::exchange(input_gradient_wanted_, wanted); }
    BackwardObserver* ExchangeHistory(BackwardObserver* observer) {
        return std::exchange(history_, observer);
    }
    BackwardObserver* History() const { return history_; }

    // For checkpoint / export / save paths that still need a real
    // SequentialModel; a graph model (GraphExecutableModel) returns nullptr.
    virtual SequentialModel* AsSequentialModel() { return nullptr; }
    virtual const SequentialModel* AsSequentialModel() const { return nullptr; }

protected:
    // At the start of every Forward: lengths given for it are used (and
    // spent); otherwise a model that reads them counts them from the input.
    void ReadSequenceLengthsFromInput(const Tensor& input) {
        if (!lengths_given_ && token_pad_id_ && !length_readers_.empty())
            SetSequenceLengths(SequenceLengthsFromTokenIds(input, *token_pad_id_));
        lengths_given_ = false;
    }

    bool MayStopEarly() const { return !input_gradient_wanted_ && !layer_backward_observer_ && !history_; }

    bool input_gradient_wanted_ = true;
    LayerForwardObserver layer_forward_observer_;
    LayerBackwardObserver layer_backward_observer_;
    BackwardObserver* history_ = nullptr;
    std::vector<SequenceLengthsRoute> length_readers_;
    std::optional<int64_t> token_pad_id_;
    bool lengths_given_ = false;
};

// For a training step: the input's gradient is not wanted while it lives
class InputGradientUnwanted {
public:
    explicit InputGradientUnwanted(IExecutableModel& model)
        : model_(model), before_(model.ExchangeInputGradientWanted(false)) {}
    ~InputGradientUnwanted() { model_.ExchangeInputGradientWanted(before_); }
    InputGradientUnwanted(const InputGradientUnwanted&) = delete;
    InputGradientUnwanted& operator=(const InputGradientUnwanted&) = delete;

private:
    IExecutableModel& model_;
    bool before_;
};

// Whether a step changes the module's weights
inline bool Trains(const Module& module) { return module.HasParameters() && module.IsTrainable(); }

class DenseChainRunner;

class SequentialExecutableModel final : public IExecutableModel {
public:
    // Owns the model, or shares it (a test of a model someone else holds).
    explicit SequentialExecutableModel(std::shared_ptr<SequentialModel> model);

    // A supervised run's fused chains of Dense layers (dense_chain_runner.h):
    // Forward and Backward go through them while no layer observer is set.
    // Off by default (a model built for reinforcement learning, a test, the
    // debugger). With chains, a chain at the model's input returns no dX: the
    // Backward of a training step returns an empty tensor then.
    void SetDenseChains(std::shared_ptr<DenseChainRunner> chains) { dense_chains_ = std::move(chains); }
    DenseChainRunner* DenseChains() const { return dense_chains_.get(); }

    Tensor Forward(const Tensor& input) override;
    Tensor Backward(const Tensor& grad_output) override;
    bool SupportsSparseCsrInput() const override;
    Tensor ForwardSparseCsr(
        const LinearSparseCsrBatchView& input) override;
    void BackwardSparseCsr(
        const LinearSparseCsrBatchView& input,
        const Tensor& grad_output) override;
    // Where each node's modules end, by node id (the builder gives it): what
    // StopAfterNode knows.
    void SetNodeEnds(std::map<int, size_t> node_ends) { node_ends_ = std::move(node_ends); }
    bool HasNodeEnds() const { return !node_ends_.empty(); }
    void StopAfterNode(std::optional<int> node_id) override;
    void SetTraining(bool training) override;

    std::map<std::string, Tensor> GetParameters() override;
    void SetParameters(const std::map<std::string, Tensor>& params) override;
    std::map<std::string, Tensor> GetGradients() override;
    std::set<std::string> GetStateParameterNames() const override { return model_->GetStateParameterNames(); }
    std::map<std::string, Tensor> GetTrainableParameters() override { return model_->GetTrainableParameters(); }
    std::set<std::string> GetFrozenParameterNames() const override { return model_->GetFrozenParameterNames(); }
    void UpdateParameters(Optimizer* optimizer) override;
    std::vector<ModelStateEntry> GetState() override;
    size_t LayerCount() const override { return model_->Size(); }
    Module* LayerModule(size_t module_index) override { return model_->GetModule(module_index); }

    SequentialModel* AsSequentialModel() override { return model_.get(); }
    const SequentialModel* AsSequentialModel() const override { return model_.get(); }

private:
    std::shared_ptr<SequentialModel> model_;
    std::shared_ptr<DenseChainRunner> dense_chains_;
    std::map<int, size_t> node_ends_;
    std::optional<size_t> stop_;  // the modules a forward runs; none: all
};

} // namespace cyxwiz
