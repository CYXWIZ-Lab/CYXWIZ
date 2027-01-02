#include "layer_capture.h"

#include "executable_model.h"
#include "graph_executable_model.h"
#include "captured_node_name.h"
#include "training_pass.h"

#include <cyxwiz/loss.h>
#include <cyxwiz/sequence_replay.h>

#include <algorithm>
#include <utility>

namespace cyxwiz {

const char* CapturedTensorRoleName(CapturedTensorRole role) {
    switch (role) {
        case CapturedTensorRole::Input:     return "input";
        case CapturedTensorRole::Output:    return "output";
        case CapturedTensorRole::Parameter: return "parameter";
        case CapturedTensorRole::State:     return "state";
        case CapturedTensorRole::Gradient:  return "gradient";
    }
    return "output";
}

const CapturedTensor* CapturedLayer::Find(CapturedTensorRole role, std::string_view name) const {
    for (const auto& t : tensors)
        if (t.role == role && (name.empty() || t.name == name)) return &t;
    return nullptr;
}

Tensor ImagesBatchLast(const Tensor& tensor) {
    return tensor.Shape().size() == 4 ? tensor.Permute({1, 2, 3, 0}) : tensor;
}

Tensor ImagesBatchFirst(const Tensor& tensor) {
    return tensor.Shape().size() == 4 ? tensor.Permute({3, 0, 1, 2}) : tensor;
}

LayerCapture::LayerCapture(LayerCaptureOptions options, const std::vector<BuiltModuleProvenance>& provenance)
    : options_(options), remaining_(options.selection.stars) {
    for (const auto& p : provenance)
        if (p.module_index)
            names_.push_back({*p.module_index, p.node_id, CapturedNodeName(p)});
}

LayerCapture::LayerCapture(LayerCaptureOptions options, std::vector<CapturedLayer> layers, size_t skipped_tensors,
                           size_t skipped_bytes)
    : options_(options), layers_(std::move(layers)), skipped_tensors_(skipped_tensors), skipped_bytes_(skipped_bytes) {
    for (const auto& layer : layers_)
        for (const auto& t : layer.tensors) bytes_held_ += t.tensor.NumBytes();
}

CapturedLayer& LayerCapture::LayerFor(size_t module_index, bool new_call, int node_id) {
    CapturedLayer layer;
    layer.module_index = module_index;
    layer.node_id = node_id;
    for (auto& prior : layers_) {
        if (prior.module_index != module_index || (!prior.HasModule() && prior.node_id != node_id)) continue;
        if (!new_call) return prior;
        ++layer.invocation;
    }
    for (const auto& n : names_) {
        if (n.module_index == module_index) {
            layer.node_id = n.node_id;
            layer.node_name = n.name;
            break;
        }
    }
    layers_.push_back(std::move(layer));
    return layers_.back();
}

void LayerCapture::Hold(CapturedLayer& layer, CapturedTensorRole role, std::string name,
                        const Tensor& tensor, int pin) {
    const size_t bytes = tensor.NumBytes();
    const auto limit = options_.byte_budget;
    size_t free = limit - std::min(limit, bytes_held_);
    bool starred = false;
    if (!remaining_.empty()) {
        const layer_capture::Key key{layer.module_index, layer.node_id, layer.invocation, pin,
                                     CapturedTensorRoleName(role), name};
        const auto match = std::find_if(remaining_.begin(), remaining_.end(),
                                        [&](const auto& p) { return p.key == key; });
        starred = match != remaining_.end();
        if (starred) {
            remaining_.erase(match);
        } else {
            // Reserve in capture order, without retaining a second set of tensors.
            // An unresolved priority reserves the remaining capacity until observed.
            for (const auto& p : remaining_) {
                if (!p.bytes) { free = 0; break; }
                const auto count = p.per_sample ? options_.samples : size_t{1};
                if (count && p.bytes <= free / count) free -= p.bytes * count;
            }
        }
    }
    if (bytes > free) {
        ++skipped_tensors_;
        skipped_bytes_ += bytes;
        return;
    }
    if (starred) ++priority_kept;
    bytes_held_ += bytes;
    const bool port = role == CapturedTensorRole::Input || role == CapturedTensorRole::Output;
    // Only rearrange image axes for tensors admitted to this snapshot.
    layer.tensors.push_back({role, std::move(name),
                             port && options_.images_batch_first ? ImagesBatchLast(tensor) : tensor});
}

void LayerCapture::RecordForward(size_t module_index, const Tensor& input, const Tensor& output) {
    if (!options_.activations) return;
    CapturedLayer& layer = LayerFor(module_index, true);
    RecordPort(layer, false, -1, 0, &input);
    RecordPort(layer, true, -1, 0, &output);
}

void LayerCapture::RecordPort(CapturedLayer& layer, bool output, int pin, size_t slot, const Tensor* tensor) {
    const auto role = output ? CapturedTensorRole::Output : CapturedTensorRole::Input;
    std::string key = CapturedTensorRoleName(role);
    if (slot) key += " " + std::to_string(slot + 1);
    CapturedPort port{output, pin, key, {}};
    if (!tensor) {
        port.unavailable = "Optional input not connected";
    } else {
        const auto count = layer.tensors.size();
        Hold(layer, role, key, *tensor, pin);
        if (count == layer.tensors.size()) port.unavailable = "Capture budget reached";
    }
    layer.ports.push_back(std::move(port));
}

Tensor LayerCapture::Forward(IExecutableModel& model, const Tensor& input) {
    return ObserveForward(model, [&] { return model.Forward(input); });
}

Tensor LayerCapture::ObserveForward(IExecutableModel& model, const std::function<Tensor()>& forward) {
    if (!options_.activations) return forward();
    LengthObservation lengths;
    auto record_lengths = [&](CapturedLayer& call) {
        if (!call.HasModule()) return;
        auto* reader = dynamic_cast<WindowedSequenceLengthReader*>(model.LayerModule(call.module_index));
        if (const auto* value = LengthObservation::For(reader))
            Hold(call, CapturedTensorRole::State, "effective_lengths", *value);
    };
    if (auto* graph = dynamic_cast<GraphExecutableModel*>(&model)) {
        // The graph caches a clone of each observed output under (node, pin).
        // Track only this forward. A later call can reuse both IDs.
        std::map<std::pair<int, int>, Slot> retained;
        GraphExecutableModel::CaptureObserver observer =
            [&](const CompiledGraphNode& node, std::optional<size_t> module,
                const std::vector<CompiledGraphEdge>& edges, int output_pin,
                const Tensor* outputs, size_t count) {
                auto& call = LayerFor(module.value_or(CapturedLayer::kGraphOperation), true, node.node_id);
                if (call.node_name.empty()) call.node_name = node.name.empty() ? "Graph operation" : node.name;
                for (size_t i = 0; i < edges.size(); ++i) {
                    const auto& edge = edges[i];
                    const Tensor* value = edge.from_node_id < 0 ? nullptr :
                        graph->FindCachedTensor(edge.from_node_id, edge.from_pin_id);
                    const auto before = call.tensors.size();
                    RecordPort(call, false, edge.to_pin_id, i, value);
                    if (call.tensors.size() != before) {
                        const auto source = retained.find({edge.from_node_id, edge.from_pin_id});
                        if (source != retained.end())
                            input_sources_.emplace(Slot{layers_.size() - 1, before}, source->second);
                    }
                }
                for (size_t i = 0; i < count; ++i) {
                    const int pin = output_pin < 0 && i < node.output_pin_ids.size() ? node.output_pin_ids[i] : output_pin;
                    const auto before = call.tensors.size();
                    RecordPort(call, true, pin, i, &outputs[i]);
                    if (node.node_id < 0 || pin < 0) continue;
                    const auto key = std::pair{node.node_id, pin};
                    if (call.tensors.size() != before)
                        retained.insert_or_assign(key, Slot{layers_.size() - 1, before});
                    else
                        retained.erase(key);  // The new output was over budget.
                }
                record_lengths(call);
            };
        struct Restore {
            GraphExecutableModel& graph;
            const GraphExecutableModel::CaptureObserver* prior;
            ~Restore() { graph.ExchangeCaptureObserver(prior); }
        } restore{*graph, graph->ExchangeCaptureObserver(&observer)};
        return forward();
    }
    struct Restore {
        IExecutableModel& model;
        IExecutableModel::LayerForwardObserver prior;
        ~Restore() { model.SetLayerForwardObserver(std::move(prior)); }
    } restore{model, model.ExchangeForwardObserver(nullptr)};
    // Only this implementation passes the exact previous output to the next
    // module. Bare RecordForward calls and other models carry no such guarantee.
    const bool sequential = dynamic_cast<SequentialExecutableModel*>(&model) != nullptr;
    std::optional<Slot> previous;
    model.SetLayerForwardObserver([&](size_t i, const Tensor& in, const Tensor& out, float ms) {
        if (restore.prior) restore.prior(i, in, out, ms);
        RecordForward(i, in, out);
        const auto& tensors = layers_.back().tensors;
        if (sequential) {
            const auto layer = layers_.size() - 1;
            if (i && previous && layers_[previous->first].module_index == i - 1 &&
                !tensors.empty() && tensors.front().role == CapturedTensorRole::Input)
                input_sources_.emplace(Slot{layer, 0}, *previous);
            previous.reset();
            if (!tensors.empty() && tensors.back().role == CapturedTensorRole::Output)
                previous.emplace(layer, tensors.size() - 1);
        }
        record_lengths(layers_.back());
    });
    return forward();
}

void LayerCapture::RecordModuleTensors(IExecutableModel& model) {
    if (!options_.parameters && !options_.gradients) return;
    for (size_t i = 0; i < model.LayerCount(); ++i) {
        Module* module = model.LayerModule(i);
        if (!module) continue;
        const auto parameters = module->GetParameters();
        if (parameters.empty()) continue;
        const auto state = module->GetStateNames();
        const auto is_state = [&](const std::string& name) {
            return std::find(state.begin(), state.end(), name) != state.end();
        };
        CapturedLayer& layer = LayerFor(i);
        if (options_.parameters) {
            for (const auto& [name, tensor] : parameters)
                Hold(layer, is_state(name) ? CapturedTensorRole::State : CapturedTensorRole::Parameter, name, tensor);
        }
        if (options_.gradients) {
            for (const auto& [name, tensor] : module->GetGradients())
                if (!is_state(name)) Hold(layer, CapturedTensorRole::Gradient, name, tensor);
        }
    }
}

template <typename Evaluate>
static std::shared_ptr<LayerCapture> EvaluateCapture(IExecutableModel& model, LayerCaptureOptions options,
                                                    const std::vector<BuiltModuleProvenance>& provenance,
                                                    Evaluate evaluate) {
    auto capture = std::make_shared<LayerCapture>(options, provenance);
    struct Restore {
        IExecutableModel& model;
        ~Restore() {
            model.SetTraining(true);
        }
    } restore{model};
    model.SetTraining(false);
    evaluate(*capture);
    capture->RecordModuleTensors(model);
    return capture;
}

std::shared_ptr<LayerCapture> CaptureStep(IExecutableModel& model, Loss& loss, const Tensor& input,
                                          const Tensor& labels, LayerCaptureOptions options,
                                          const std::vector<BuiltModuleProvenance>& provenance) {
    return EvaluateCapture(model, options, provenance, [&](LayerCapture& capture) {
        const Tensor prediction = capture.Forward(model, input);
        if (options.gradients) {
            loss.Forward(prediction, labels);
            const Tensor gradient = loss.Backward(prediction, labels);
            model.Backward(options.loss_weight == 1.0f ? gradient : gradient * options.loss_weight);
        }
    });
}

std::shared_ptr<LayerCapture> CaptureStep(IExecutableModel& model, Loss& loss, const TrainingConfiguration& config,
                                          const TrainingStepInput& step, LayerCaptureOptions options,
                                          const std::vector<BuiltModuleProvenance>& provenance) {
    return EvaluateCapture(model, options, provenance, [&](LayerCapture& capture) {
        const Tensor prediction = capture.ObserveForward(model, [&] { return ForwardStep(model, config, step); });
        if (options.gradients) {
            Tensor storage;
            auto resolved = step;
            TrainingPassBatches::ResolveSampleTarget(model, config, resolved, storage);
            StepLossForward(loss, prediction, resolved);
            BackwardStep(model, loss, prediction, resolved, options.loss_weight);
        }
    });
}

} // namespace cyxwiz
