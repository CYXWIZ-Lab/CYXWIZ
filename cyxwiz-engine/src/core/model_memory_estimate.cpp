#include "model_memory_estimate.h"

#include "model_builder.h"
#include "optimizer_step.h"
#include "provider_placement.h"

#include <arrayfire.h>

#include <algorithm>
#include <iterator>
#include <set>

namespace cyxwiz {

namespace {

constexpr uint64_t kFloat = sizeof(float);

uint64_t ElementCount(const std::vector<size_t>& shape) {
    if (shape.empty()) return 0;
    uint64_t n = 1;
    for (size_t d : shape) n *= d;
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

// Layers that hold more inside their own forward or backward pass than their
// module says.
bool HoldsUnsaidValues(gui::NodeType type) {
    switch (type) {
        case gui::NodeType::RNN:
        case gui::NodeType::LSTM:
        case gui::NodeType::GRU:
        case gui::NodeType::MultiHeadAttention:
        case gui::NodeType::CrossAttention:
        case gui::NodeType::LinearAttention:
        case gui::NodeType::TransformerEncoder:
        case gui::NodeType::TransformerDecoder:
        case gui::NodeType::CyxTransformerDecoder:
            return true;
        default:
            return false;
    }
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
    std::vector<std::string> unknown;

    void Add(const std::string& name, const std::vector<size_t>& shape) {
        const uint64_t count = ElementCount(shape);
        if (count == 0) unknown.push_back("the output of '" + name + "'");
        sizes.push_back(count);
    }
};

Outputs OutputsOf(const TrainingConfiguration& config, const ModelLayers& layers) {
    Outputs out;
    out.input = config.input_shape.empty() ? config.input_size : ElementCount(config.input_shape);
    if (config.HasFields()) out.unknown.push_back("the batch's named parts (" + std::to_string(config.fields.size()) + ")");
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

}  // namespace

ModelLayers::ModelLayers() = default;
ModelLayers::~ModelLayers() = default;

bool ReadModelLayers(const TrainingConfiguration& config, ModelLayers& layers, std::string& error) {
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
    for (const CutUnit* unit : known) describe.push_back(unit != nullptr);

    return VisitModelLayers(
        config, describe,
        [&](SequentialModel& layer, const std::vector<BuiltModuleProvenance>& provenance) {
            layers.provenance.insert(layers.provenance.end(), provenance.begin(), provenance.end());
            if (provenance.empty() || !provenance.front().created()) return;
            if (layer.Size() == 0) {  // described, not built
                if (const CutUnit* unit = known[provenance.front().compiled_layer_index])
                    layers.state.insert(layers.state.end(), unit->state.begin(), unit->state.end());
                return;
            }
            if (HoldsUnsaidValues(provenance.front().node_type))
                layers.silent_passes.push_back(provenance.front().node_name);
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
                const uint64_t kept = module->CachedElementsPerSample(entry.input_shape);
                const uint64_t working = module->BackwardWorkingElementsPerSample(entry.input_shape);
                layers.kept_elements_per_sample += kept;
                layers.working_elements_per_sample = (std::max)(layers.working_elements_per_sample, working);
                if (entry.node_type == gui::NodeType::PluginCustom && kept == 0 && working == 0)
                    layers.silent_extensions.push_back(entry.node_name);
            }
        },
        error);
}

uint64_t LayerByLayerStepBytes(const std::map<std::string, uint64_t>& trained, size_t state_tensors, bool in_turn,
                               bool keeps_replaced) {
    // `replaced`: old values the queued work may still read, until the device
    // is waited for (Optimizer::ParameterStepped).
    uint64_t peak = 0, layer_new = 0, replaced = 0, unwaited = 0;
    for (auto it = trained.begin(); it != trained.end(); ++it) {
        const uint64_t bytes = it->second;
        const bool alone = in_turn && bytes >= Optimizer::kStepInTurnBytes;
        peak = (std::max)(peak, replaced + layer_new + (alone ? 1 : 1 + state_tensors) * bytes);
        // Each new state tensor takes its old one's place; the new weight
        // stays beside the old until its layer is stored.
        replaced = alone ? 0 : replaced + state_tensors * bytes;
        layer_new += bytes;
        const auto next = std::next(it);
        const auto layer = [](const std::string& name) { return name.substr(0, name.find('.')); };
        if (next == trained.end() || layer(next->first) != layer(it->first)) {
            replaced += layer_new;
            layer_new = 0;
        }
        unwaited += bytes;
        if (!keeps_replaced || unwaited >= Optimizer::kStepInTurnBytes) replaced = unwaited = 0;
    }
    return peak;
}

ModelMemoryEstimate EstimateTrainingMemory(const TrainingConfiguration& config, const ModelLayers& layers) {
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
    uint64_t frozen_elements = 0, largest_tensor = 0;
    for (const CutState& tensor : layers.state) {
        const uint64_t count = ElementCount(*tensor.shape);
        const bool trains = tensor.role == ModelStateRole::Trainable;
        (trains ? out.trained_elements : out.state_elements) += count;
        if (trains) trained[tensor.name] = count * kFloat;
        if (tensor.role == ModelStateRole::Frozen) frozen_elements += count;
        if (tensor.role != ModelStateRole::Statistic) largest_tensor = (std::max)(largest_tensor, count);
    }
    out.optimizer_tensors_per_parameter = optimizer->StateTensorsPerParameter();

    const Outputs outputs = OutputsOf(config, layers);
    uint64_t all = 0, largest = 0, second = 0;
    for (const uint64_t size : outputs.sizes) {
        all += size;
        if (size > largest) {
            second = largest;
            largest = size;
        } else {
            second = (std::max)(second, size);
        }
    }
    out.output_elements_per_sample = outputs.input + all;
    out.activation_elements_per_sample = out.output_elements_per_sample + layers.kept_elements_per_sample;
    // A stack passes one gradient back at a time. The graph runtime keeps the
    // gradient at every pin until its backward pass is over.
    out.backward_elements_per_sample =
        (config.RunsOnGraphRuntime() ? out.output_elements_per_sample : largest + second) +
        layers.working_elements_per_sample;

    out.parameter_bytes = out.trained_elements * kFloat;
    out.gradient_bytes = (out.trained_elements + frozen_elements) * kFloat;
    out.optimizer_bytes = out.trained_elements * out.optimizer_tensors_per_parameter * kFloat;
    out.state_bytes = out.state_elements * kFloat;
    out.activation_bytes = out.activation_elements_per_sample * batch * kFloat;

    // A tensor's new gradient is made beside its last one. A projection that
    // shares an Embedding's table holds a gradient of its own for it until the
    // Embedding's backward adds the two.
    out.backward_bytes = (out.backward_elements_per_sample * batch + largest_tensor) * kFloat;
    for (const CutUnit& unit : contract.units)
        if (unit.tied_to)
            for (const CutState& table : contract.units[*unit.tied_to].state)
                if (table.shape) out.backward_bytes += ElementCount(*table.shape) * kFloat;

    // The accumulated gradients, and at the step their average, are kept
    // beside the modules' own; a penalty makes new gradients.
    const bool accumulates = contract.step.grad_accum_steps > 1;
    if (accumulates) {
        out.backward_bytes += out.parameter_bytes;
        out.optimizer_step_bytes = 2 * out.parameter_bytes;
    } else if (contract.step.regularization_l1 > 0.0f || contract.step.regularization_l2 > 0.0f) {
        out.optimizer_step_bytes = out.parameter_bytes;
    }
    const bool in_turn =
        config.optimizer_type == gui::NodeType::Adam || config.optimizer_type == gui::NodeType::AdamW;
    out.optimizer_step_bytes += StepsTogether(config, trained, out.parameter_bytes)
                                    ? (1 + out.optimizer_tensors_per_parameter) * out.parameter_bytes
                                    : LayerByLayerStepBytes(trained, out.optimizer_tensors_per_parameter, in_turn,
                                                            af::getActiveBackend() == AF_BACKEND_CPU);

    out.total_bytes = out.parameter_bytes + out.gradient_bytes + out.optimizer_bytes + out.state_bytes +
                      out.activation_bytes + (std::max)(out.backward_bytes, out.optimizer_step_bytes);

    out.not_counted = outputs.unknown;
    for (const std::string& name : layers.silent_extensions)
        out.not_counted.push_back("what the extension '" + name + "' keeps for the backward pass (it does not say)");
    for (const CutLoss& loss : contract.losses)
        if (loss.needs_reference_model)
            out.not_counted.push_back("the frozen reference model and the extra forward passes of '" + loss.label + "'");
    for (const std::string& name : layers.silent_passes)
        out.not_counted.push_back("what '" + name + "' holds during its own pass");
    out.available = true;
    return out;
}

ModelMemoryEstimate EstimateTrainingMemory(const TrainingConfiguration& config) {
    ModelLayers layers;
    std::string error;
    if (ReadModelLayers(config, layers, error)) return EstimateTrainingMemory(config, layers);
    ModelMemoryEstimate out;
    out.unavailable_reason = error;
    return out;
}

}  // namespace cyxwiz
