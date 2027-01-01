#include "model_memory_estimate.h"

#include "materialization_memory_guard.h"
#include "model_builder.h"
#include "optimizer_step.h"
#include "provider_placement.h"

#include <arrayfire.h>

#include <algorithm>
#include <iterator>
#include <limits>
#include <numeric>
#include <set>
#include <stdexcept>

namespace cyxwiz {

namespace {

constexpr uint64_t kFloat = sizeof(float);

// Counts come from graph metadata and module workspaces. A wrapped
// intermediate must never make a training step appear to fit the device.
uint64_t MemorySum(uint64_t a, uint64_t b) {
    uint64_t result;
    if (!CheckedAddU64(a, b, result)) throw std::overflow_error("Training memory sum out of range");
    return result;
}

uint64_t MemoryProduct(uint64_t a, uint64_t b) {
    uint64_t result;
    if (!CheckedMulU64(a, b, result)) throw std::overflow_error("Training memory product out of range");
    return result;
}

uint64_t ElementCount(const std::vector<size_t>& shape) {
    if (shape.empty() || std::find(shape.begin(), shape.end(), 0) != shape.end()) return 0;
    uint64_t n = 1;
    for (size_t d : shape) n = MemoryProduct(n, d);
    return n;
}

bool StateShapesKnown(const CutUnit& unit) {
    return unit.state_known &&
           std::all_of(unit.state.begin(), unit.state.end(), [](const CutState& s) { return s.shape.has_value(); });
}

// Layers that keep nothing but their output for the backward pass, so once
// their tensors are known nothing is left to ask of the module. The builder
// makes the others: they are small beside these, or only they know.
bool KeepsOnlyItsOutput(gui::NodeType type) {
    return type == gui::NodeType::Dense || type == gui::NodeType::TimeDistributed || type == gui::NodeType::Embedding;
}

// The unit's outputs, one sample; a merge's come from the compiled graph.
std::vector<std::vector<size_t>> OutputShapes(const TrainingConfiguration& config, int node_id) {
    const auto shapes = config.graph_op_output_shapes.find(node_id);
    return shapes == config.graph_op_output_shapes.end() ? std::vector<std::vector<size_t>>{{}} : shapes->second;
}

// What crosses between the layers of one sample.
struct Outputs {
    uint64_t input = 0;
    std::vector<uint64_t> sizes;
    uint64_t parts = 0;  // of the batch, beside the model's input; no gradient
    std::vector<std::string> unknown;

    void Add(const std::string& name, const std::vector<size_t>& shape) {
        const uint64_t count = ElementCount(shape);
        if (count == 0) unknown.push_back("the output of '" + name + "'");
        sizes.push_back(count);
    }
};

Outputs OutputsOf(const TrainingConfiguration& config, const ModelLayers& layers) {
    Outputs out;
    if (layers.first_layer > 0) {
        const CompiledLayer& first = config.layers[layers.first_layer];
        out.input = ElementCount(first.input_shape);
        if (out.input == 0) out.unknown.push_back("the input of '" + first.name + "'");
    } else {
        out.input = config.input_shape.empty() ? config.input_size : ElementCount(config.input_shape);
    }
    if (UsesSoundTargets(config)) {
        // The features are the input above; the sounds beside them hold more.
        for (const CompiledFieldPin& field : config.fields) out.parts = MemorySum(out.parts, ElementCount(field.sample_shape));
        out.unknown.push_back("the spectra that Apply Mask and the losses on the sound make for a moment, a few clips at a "
                              "time");
    } else if (config.HasFields()) {
        out.unknown.push_back("the batch's named parts (" + std::to_string(config.fields.size()) + ")");
    }
    // A layer that makes several modules lists each; its output is kept once.
    std::set<size_t> seen;
    for (const auto& entry : layers.provenance)
        if (entry.created() && seen.insert(entry.compiled_layer_index).second) out.Add(entry.node_name, entry.output_shape);
    for (const CompiledGraphNode& node : config.graph_plan.nodes) {
        if (std::find(config.graph_op_node_ids.begin(), config.graph_op_node_ids.end(), node.node_id) ==
            config.graph_op_node_ids.end())
            continue;
        for (const auto& shape : OutputShapes(config, node.node_id)) out.Add(node.name, shape);
    }
    return out;
}

// One provider launch for the whole step (StepAdamTogether), as the run would
// decide it on this thread's device.
bool StepsTogether(const TrainingConfiguration& config, const std::map<std::string, uint64_t>& trained,
                   uint64_t trained_bytes) {
    return config.optimizer_type == gui::NodeType::Adam && !trained.empty() && trained_bytes < kJointAdamLimitBytes &&
           trained.size() <= NeuralOpRequest::kMaxAdamTensors &&
           NeuralProviderRegistry::Instance().FindSupporting(
               JointAdamRequest(config, CaptureCurrentNeuralDeviceTarget(), trained.size())) != nullptr;
}

// What the modules hold: per sample, and in bytes for the batch what a neural
// provider takes.
struct Held {
    uint64_t kept = 0, pass_gradients = 0, gradient_sums = 0;
    std::map<size_t, uint64_t> working;  // by compiled layer
    uint64_t provider_bytes = 0;
    std::vector<std::string> unknown;
};

Held HeldByModules(const TrainingConfiguration& config, const ModelLayers& layers) {
    Held held;
    const NeuralDeviceTarget target = CaptureCurrentNeuralDeviceTarget();
    for (const ModuleMemory& module : layers.memory) {
        // Repeated decoders finish one backward at a time.
        held.pass_gradients = (std::max)(held.pass_gradients, module.pass_gradients);
        uint64_t kept = module.kept, working = module.working, gradient_sums = module.gradient_sums;
        const gui::NodeType type = config.layers[module.compiled_layer_index].type;
        const auto requests = ProviderRequestsForLayer(config, module.compiled_layer_index, target);
        if (const auto provider = SelectLayerProvider(requests).provider) {
            uint64_t workspace = 0;
            for (const NeuralOpRequest& request : requests)
                workspace = (std::max<uint64_t>)(workspace, provider->EstimateResources(request).workspace_bytes);
            held.provider_bytes = (std::max)(held.provider_bytes, workspace);
            const bool recurrent =
                type == gui::NodeType::LSTM || type == gui::NodeType::GRU || type == gui::NodeType::RNN;
            if (recurrent || type == gui::NodeType::Conv2D) {
                // Its own buffers in place of the module's. A recurrent backward
                // pass runs the forward again: nothing is kept
                working = 0;
                if (recurrent) kept = gradient_sums = 0;
                // Each direction is a layer of its own to the provider; the
                // copies made around them stay on ArrayFire
                if (provider_placement_detail::BoolParam(config.layers[module.compiled_layer_index], "bidirectional"))
                    held.unknown.push_back("what '" + module.node_name + "' keeps around its two directions");
            } else {
                // Without the weights all it holds grows with the steps
                const uint64_t steps = config.layers[module.compiled_layer_index].input_shape.front();
                // The smaller bound is exact even when the other overflows.
                uint64_t bound;
                if (CheckedMulU64(module.kept_a_step, steps, bound)) kept = (std::min)(kept, bound);
                if (CheckedMulU64(module.working_a_step, steps, bound)) working = (std::min)(working, bound);
            }
            if (workspace == 0) held.unknown.push_back("what the device's neural provider holds for '" + module.node_name + "'");
        }
        held.kept = MemorySum(held.kept, kept);
        held.gradient_sums = (std::max)(held.gradient_sums, gradient_sums);
        uint64_t& most = held.working[module.compiled_layer_index];
        most = (std::max)(most, working);
    }
    return held;
}

// The most one layer's backward pass holds in a stack: the gradients of its
// output and input, and its module's own values.
uint64_t LargestBackward(const ModelLayers& layers, const Held& held) {
    uint64_t largest = 0;
    std::set<size_t> seen;
    for (const auto& entry : layers.provenance) {
        if (!entry.created() || !seen.insert(entry.compiled_layer_index).second) continue;
        const auto working = held.working.find(entry.compiled_layer_index);
        const auto gradients = MemorySum(ElementCount(entry.output_shape), ElementCount(entry.input_shape));
        largest = (std::max)(largest, MemorySum(gradients, working == held.working.end() ? 0 : working->second));
    }
    return largest;
}

// The steps of what a pin of `node` reads; 0 when they are not known.
size_t StepsInto(const TrainingConfiguration& config, const ModelLayers& layers, const CompiledGraphNode& node, int pin) {
    for (const CompiledGraphEdge& edge : config.graph_plan.edges) {
        if (edge.to_node_id != node.node_id || edge.to_pin_id != pin) continue;
        std::vector<size_t> shape;
        if (edge.from_node_id == config.graph_plan.data_node_id) shape = config.input_shape;
        for (const auto& entry : layers.provenance)
            if (entry.node_id == edge.from_node_id) shape = entry.output_shape;
        if (const auto op = config.graph_op_output_shapes.find(edge.from_node_id); op != config.graph_op_output_shapes.end())
            for (const CompiledGraphNode& from : config.graph_plan.nodes) {
                if (from.node_id != edge.from_node_id) continue;
                const auto at = std::find(from.output_pin_ids.begin(), from.output_pin_ids.end(), edge.from_pin_id);
                const size_t output = static_cast<size_t>(at - from.output_pin_ids.begin());
                if (output < op->second.size()) shape = op->second[output];
            }
        return shape.size() == 2 ? shape[0] : 0;
    }
    return 0;
}

// Cross attention is counted with as many keys as queries, all its module is
// told: the names of those with another number.
std::vector<std::string> OtherKeyCounts(const TrainingConfiguration& config, const ModelLayers& layers) {
    std::vector<std::string> names;
    for (const CompiledGraphNode& node : config.graph_plan.nodes) {
        if (node.type != gui::NodeType::CrossAttention || node.input_pin_ids.size() < 2) continue;
        const size_t queries = StepsInto(config, layers, node, node.input_pin_ids[0]);
        if (queries == 0 || StepsInto(config, layers, node, node.input_pin_ids[1]) != queries) names.push_back(node.name);
    }
    return names;
}

}  // namespace

ModelLayers::ModelLayers() = default;
ModelLayers::~ModelLayers() = default;

bool ReadModelLayers(const TrainingConfiguration& config, ModelLayers& layers, std::string& error,
                     const ModelStageRange* stage) {
    layers.first_layer = stage ? stage->first_layer : 0;
    layers.end_layer = stage ? stage->end_layer : config.layers.size();
    if (layers.first_layer > layers.end_layer || layers.end_layer > config.layers.size()) {
        error = "the stage is not a range of the model's layers";
        return false;
    }
    layers.contract.emplace();
    if (!DescribeModelCuts(config, *layers.contract, layers.no_contract)) layers.contract.reset();

    std::vector<const CutUnit*> known(config.layers.size(), nullptr);  // by compiled layer
    if (layers.contract) {
        std::map<std::string, const CutUnit*> units;
        for (const CutUnit& unit : layers.contract->units)
            if (unit.stable_id && KeepsOnlyItsOutput(unit.type) && StateShapesKnown(unit)) units[unit.id] = &unit;
        for (size_t i = 0; i < known.size(); ++i)
            if (const auto unit = units.find("node" + std::to_string(config.layers[i].node_id)); unit != units.end())
                known[i] = unit->second;
    }
    std::vector<bool> describe;
    for (size_t i = 0; i < layers.end_layer; ++i) describe.push_back(known[i] != nullptr);

    return VisitModelLayers(
        config, describe,
        [&](SequentialModel& layer, const std::vector<BuiltModuleProvenance>& provenance) {
            if (!provenance.empty() && provenance.front().compiled_layer_index < layers.first_layer) return;
            layers.provenance.insert(layers.provenance.end(), provenance.begin(), provenance.end());
            if (provenance.empty() || !provenance.front().created()) return;
            if (layer.Size() == 0) {  // described, not built
                if (const CutUnit* unit = known[provenance.front().compiled_layer_index])
                    layers.state.insert(layers.state.end(), unit->state.begin(), unit->state.end());
                return;
            }
            const size_t first = *provenance.front().module_index;
            for (const ModelStateEntry& entry : layer.GetState()) {
                // "layer<module>.<name>", counted from this layer's first module
                const size_t dot = entry.name.find('.');
                CutState tensor;
                tensor.name = "layer" + std::to_string(first + std::stoul(entry.name.substr(5, dot - 5))) +
                              entry.name.substr(dot);
                tensor.role = entry.role;
                tensor.dtype = entry.value.GetDataType();
                tensor.shape = entry.value.Shape();
                layers.state.push_back(std::move(tensor));
            }
            for (const BuiltModuleProvenance& entry : provenance) {
                const Module* module = layer.GetModule(*entry.module_index - first);
                ModuleMemory memory;
                memory.compiled_layer_index = entry.compiled_layer_index;
                memory.node_name = entry.node_name;
                memory.kept = module->CachedElementsPerSample(entry.input_shape);
                memory.working = module->BackwardWorkingElementsPerSample(entry.input_shape);
                const bool attention = entry.node_type == gui::NodeType::MultiHeadAttention ||
                                       entry.node_type == gui::NodeType::TransformerEncoder ||
                                       entry.node_type == gui::NodeType::CrossAttention ||
                                       entry.node_type == gui::NodeType::TransformerDecoder ||
                                       entry.node_type == gui::NodeType::CyxTransformerDecoder;
                if (attention && entry.input_shape.size() == 2) {
                    const std::vector<size_t> one_step{1, entry.input_shape[1]};
                    memory.kept_a_step = module->CachedElementsPerSample(one_step);
                    memory.working_a_step = module->BackwardWorkingElementsPerSample(one_step);
                }
                if (const auto* decoder = dynamic_cast<const TransformerDecoderModule*>(module))
                    memory.pass_gradients = decoder->PassGradientElements();
                if (const auto* lstm = dynamic_cast<const LSTMModule*>(module)) memory.gradient_sums = lstm->GradientSumElements();
                if (const auto* gru = dynamic_cast<const GRUModule*>(module)) memory.gradient_sums = gru->GradientSumElements();
                if (const auto* rnn = dynamic_cast<const RNNModule*>(module)) memory.gradient_sums = rnn->GradientSumElements();
                if (entry.node_type == gui::NodeType::PluginCustom && memory.kept == 0 && memory.working == 0)
                    layers.silent_extensions.push_back(entry.node_name);
                if (memory.kept || memory.working || memory.pass_gradients || memory.gradient_sums) layers.memory.push_back(std::move(memory));
            }
        },
        error);
}

uint64_t ModelMemoryEstimate::DevicePeakBytes(bool state_in_host) const {
    const uint64_t held = total_bytes - (std::max)(backward_bytes, optimizer_step_bytes);
    const uint64_t step = state_in_host ? host_state_step_bytes : optimizer_step_bytes;
    return held - (state_in_host ? host_state_bytes : 0) + (std::max)({backward_bytes, step, checkpoint_bytes / 2});
}

uint64_t LayerByLayerStepBytes(const std::map<std::string, uint64_t>& trained, size_t state_tensors, bool in_turn,
                               bool keeps_replaced, bool state_in_host) {
    // `replaced`: old values the queued work may still read, until the device
    // is waited for (Optimizer::ParameterStepped).
    uint64_t peak = 0, layer_new = 0, replaced = 0, unwaited = 0;
    for (auto it = trained.begin(); it != trained.end(); ++it) {
        const uint64_t bytes = it->second;
        const bool alone = in_turn && bytes >= Optimizer::kStepInTurnBytes;
        const bool from_host = state_in_host && bytes >= Optimizer::kHostStateBytes;
        // The state's bytes beside which the new ones are made: for one from the
        // host's memory the device was waited for, and its old state is there.
        if (from_host) replaced = MemoryProduct(state_tensors, bytes);
        const auto states = alone ? 0 : MemoryProduct(state_tensors, bytes);
        const auto live = MemorySum(replaced, layer_new);
        peak = (std::max)(peak, MemorySum(live, MemorySum(states, bytes)));
        // Each new state tensor takes its old one's place; the new weight
        // stays beside the old until its layer is stored.
        replaced = alone || from_host ? 0 : MemorySum(replaced, states);
        layer_new = MemorySum(layer_new, bytes);
        const auto next = std::next(it);
        const auto layer = [](const std::string& name) { return name.substr(0, name.find('.')); };
        if (next == trained.end() || layer(next->first) != layer(it->first)) {
            replaced = MemorySum(replaced, layer_new);
            layer_new = 0;
        }
        if (from_host) {
            // Waited for again, then a copy laid out for the host each
            replaced = unwaited = 0;
            peak = (std::max)(peak, MemorySum(layer_new, MemoryProduct(state_tensors + 1, bytes)));
            continue;
        }
        unwaited = MemorySum(unwaited, bytes);
        if (!keeps_replaced || unwaited >= Optimizer::kStepInTurnBytes) replaced = unwaited = 0;
    }
    return peak;
}

ModelMemoryEstimate EstimateTrainingMemory(const TrainingConfiguration& config, const ModelLayers& layers) try {
    ModelMemoryEstimate out;
    if (!layers.contract) {
        out.unavailable_reason = layers.no_contract;
        return out;
    }
    const auto optimizer = BuildOptimizerFromConfig(config);
    if (!optimizer) {
        out.unavailable_reason = "the graph's optimizer cannot be made";
        return out;
    }
    const ModelCutContract& contract = *layers.contract;
    out.batch_size = (std::max)(1, config.batch_size);
    const uint64_t batch = static_cast<uint64_t>(out.batch_size);

    std::map<std::string, uint64_t> trained;  // bytes by name, in the step's order
    out.optimizer_tensors_per_parameter = optimizer->StateTensorsPerParameter();
    const bool host_state = optimizer->SetStateInHostMemory(true, out.no_host_state);
    uint64_t frozen_elements = 0, largest_tensor = 0, muon_workspace = 0;
    for (const CutState& tensor : layers.state) {
        const auto limit = (std::numeric_limits<uint64_t>::max)();
        if (!tensor.shape || tensor.shape->empty()) {
            out.unavailable_reason = "Missing parameter shape for the memory estimate";
            return out;
        }
        const auto& shape = *tensor.shape;
        uint64_t count = 1;
        for (size_t axis : shape) {
            if (!axis || count > limit / kFloat / axis) {
                out.unavailable_reason = "Invalid or unrepresentable training tensor size";
                return out;
            }
            count *= axis;
        }
        const bool trains = tensor.role == ModelStateRole::Trainable;
        if (count > limit / kFloat - out.trained_elements - out.state_elements) {
            out.unavailable_reason = "Training tensors exceed the memory estimate range";
            return out;
        }
        (trains ? out.trained_elements : out.state_elements) += count;
        if (trains) {
            trained[tensor.name] = count * kFloat;
            auto copies = out.optimizer_tensors_per_parameter;
            uint64_t elements = count;
            if (config.optimizer_type == gui::NodeType::Adafactor) {
                // One vector, or the last two axes reduced separately.
                copies = 1;
                if (shape.size() >= 2 && count)
                    elements = count / shape.back() + count / shape[shape.size() - 2];
            } else if (config.optimizer_type == gui::NodeType::Muon && shape.size() == 2) {
                copies = 1;
                const uint64_t side = (std::min)(shape[0], shape[1]);
                // A direction and the smaller Gram matrix and its polynomial.
                if (count > limit / (3 * kFloat)) {
                    out.unavailable_reason = "Muon working space exceeds the memory estimate range";
                    return out;
                }
                muon_workspace = (std::max)(muon_workspace, (count + 2 * side * side) * kFloat);
            }
            if (copies && elements > (limit - out.optimizer_bytes) / kFloat / copies) {
                out.unavailable_reason = "Optimizer state exceeds the memory estimate range";
                return out;
            }
            out.optimizer_bytes += elements * copies * kFloat;
            if (host_state && count * kFloat >= Optimizer::kHostStateBytes) out.host_state_bytes += elements * copies * kFloat;
        }
        if (tensor.role == ModelStateRole::Frozen) frozen_elements += count;
        if (tensor.role != ModelStateRole::Statistic) largest_tensor = (std::max)(largest_tensor, count);
    }

    const Outputs outputs = OutputsOf(config, layers);
    const Held held = HeldByModules(config, layers);
    out.output_elements_per_sample = std::accumulate(outputs.sizes.begin(), outputs.sizes.end(), outputs.input, MemorySum);
    out.activation_elements_per_sample = MemorySum(out.output_elements_per_sample, MemorySum(outputs.parts, held.kept));
    // A stack passes one gradient back at a time. The graph runtime keeps the
    // gradient at every pin until its backward pass is over.
    if (config.RunsOnGraphRuntime()) {
        out.backward_elements_per_sample = out.output_elements_per_sample;
        uint64_t most = 0;
        for (const auto& [layer, working] : held.working) most = (std::max)(most, working);
        out.backward_elements_per_sample = MemorySum(out.backward_elements_per_sample, most);
    } else {
        out.backward_elements_per_sample = LargestBackward(layers, held);
    }

    out.parameter_bytes = out.trained_elements * kFloat;
    out.gradient_bytes = (out.trained_elements + frozen_elements) * kFloat;
    out.state_bytes = out.state_elements * kFloat;
    out.activation_bytes = MemoryProduct(MemoryProduct(out.activation_elements_per_sample, batch), kFloat);
    out.checkpoint_bytes = MemoryProduct(largest_tensor, 2 * kFloat);

    // A tensor's new gradient is made beside its last one, a recurrent level's
    // from sums over its steps. A projection that shares an Embedding's table
    // holds a gradient of its own for it until the Embedding's backward adds
    // the two.
    // Only the current pass's gradients coexist with a looped block's running sum.
    const auto new_gradients = MemorySum((std::max)(largest_tensor, held.gradient_sums), held.pass_gradients);
    const auto backward = MemorySum(MemoryProduct(out.backward_elements_per_sample, batch), new_gradients);
    out.backward_bytes = MemorySum(MemoryProduct(backward, kFloat), held.provider_bytes);
    size_t first_unit = 0, end_unit = contract.units.size();
    if (layers.first_layer > 0 || layers.end_layer < config.layers.size()) {
        first_unit = UnitsBeforeLayer(config, layers.first_layer);
        end_unit = UnitsBeforeLayer(config, layers.end_layer);
    }
    for (size_t u = first_unit; u < end_unit; ++u)
        if (const auto& tied_to = contract.units[u].tied_to)
            for (const CutState& table : contract.units[*tied_to].state)
                if (table.shape)
                    out.backward_bytes = MemorySum(out.backward_bytes, MemoryProduct(ElementCount(*table.shape), kFloat));

    // The accumulated gradients, and at the step their average, are kept
    // beside the modules' own; a penalty makes new gradients.
    const bool accumulates = contract.step.grad_accum_steps > 1;
    if (accumulates) {
        out.backward_bytes = MemorySum(out.backward_bytes, out.parameter_bytes);
        out.optimizer_step_bytes = MemoryProduct(2, out.parameter_bytes);
    } else if (contract.step.regularization_l1 > 0.0f || contract.step.regularization_l2 > 0.0f) {
        out.optimizer_step_bytes = out.parameter_bytes;
    }
    const bool in_turn =
        config.optimizer_type == gui::NodeType::Adam || config.optimizer_type == gui::NodeType::AdamW;
    out.optimizer_step_bytes = MemorySum(out.optimizer_step_bytes, muon_workspace);
    const bool keeps_replaced = af::getActiveBackend() == AF_BACKEND_CPU;
    // The joint step would hold the whole state on the device: never then
    if (host_state)
        out.host_state_step_bytes = MemorySum(
            out.optimizer_step_bytes,
            LayerByLayerStepBytes(trained, out.optimizer_tensors_per_parameter, in_turn, keeps_replaced, true));
    const auto step = StepsTogether(config, trained, out.parameter_bytes)
                          ? MemorySum(out.parameter_bytes, MemoryProduct(out.optimizer_tensors_per_parameter, out.parameter_bytes))
                          : LayerByLayerStepBytes(trained, out.optimizer_tensors_per_parameter, in_turn, keeps_replaced);
    out.optimizer_step_bytes = MemorySum(out.optimizer_step_bytes, step);

    for (uint64_t part : {out.parameter_bytes, out.gradient_bytes, out.optimizer_bytes, out.state_bytes,
                          out.activation_bytes, (std::max)(out.backward_bytes, out.optimizer_step_bytes)}) {
        if (part > (std::numeric_limits<uint64_t>::max)() - out.total_bytes) {
            out.unavailable_reason = "Training peak exceeds the memory estimate range";
            return out;
        }
        out.total_bytes += part;
    }

    out.not_counted = outputs.unknown;
    for (const std::string& name : layers.silent_extensions)
        out.not_counted.push_back("what the extension '" + name + "' keeps for the backward pass (it does not say)");
    for (const CutLoss& loss : contract.losses)
        if (loss.needs_reference_model)
            out.not_counted.push_back("the frozen reference model and the extra forward passes of '" + loss.label + "'");
    out.not_counted.insert(out.not_counted.end(), held.unknown.begin(), held.unknown.end());
    for (const std::string& name : OtherKeyCounts(config, layers))
        out.not_counted.push_back("the number of keys '" + name + "' reads (counted as many as its queries)");
    out.available = true;
    return out;
} catch (const std::overflow_error& error) {
    ModelMemoryEstimate unavailable;
    unavailable.unavailable_reason = error.what();
    return unavailable;
}

ModelMemoryEstimate EstimateTrainingMemory(const TrainingConfiguration& config, const ModelStageRange* stage) {
    ModelLayers layers;
    std::string error;
    if (ReadModelLayers(config, layers, error, stage)) return EstimateTrainingMemory(config, layers);
    ModelMemoryEstimate out;
    out.unavailable_reason = error;
    return out;
}

}  // namespace cyxwiz
