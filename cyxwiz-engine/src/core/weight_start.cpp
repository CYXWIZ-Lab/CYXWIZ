#include "weight_start.h"

#include "model_memory_estimate.h"
#include "model_parameters.h"
#include "weight_file.h"

#include <cyxwiz/sequential.h>

#include <map>
#include <set>

namespace cyxwiz {

namespace {

size_t Elements(const std::vector<size_t>& shape) {
    size_t n = 1;
    for (const size_t d : shape) n *= d;
    return n;
}

// The channel count of the feature map flattened into this layer's input: the
// nearest layer before it is a Flatten of a 2-D feature map [H, W, C] with as
// many values as this layer reads, with only layers that keep the row as it
// is (activations, dropout) between. 0 otherwise. Only a 2-D map is flattened
// channels last by the Engine; a Conv1D section ([L, C]) and a Conv3D volume
// ([D, H, W, C]) are flattened channel first, as PyTorch's flatten(1) does, so
// their Dense columns need no reorder (TOFIX223 0.15: they were reordered as
// channels last, which scrambled the head; the Conv1D and Conv3D PyTorch
// parity tests set torch's own head weights and pass).
size_t FlattenedChannels(const std::vector<BuiltModuleProvenance>& provenance, size_t at) {
    const size_t width = Elements(provenance[at].input_shape);
    for (size_t i = at; i-- > 0;) {
        const auto& before = provenance[i];
        if (before.compiled_layer_index == provenance[at].compiled_layer_index) continue;
        if (before.node_type == gui::NodeType::Flatten) {
            const bool feature_map = before.input_shape.size() == 3 && Elements(before.input_shape) == width;
            return feature_map ? before.input_shape.back() : 0;
        }
        if (before.input_shape != before.output_shape || before.output_shape != provenance[at].input_shape) return 0;
    }
    return 0;
}

}  // namespace

std::vector<weight_match::LayerSlot> WeightSlots(IExecutableModel& model,
                                                 const std::vector<BuiltModuleProvenance>& provenance) {
    ModuleParameterShapes parameters;
    for (const auto& entry : provenance) {
        Module* module = entry.created() ? model.LayerModule(*entry.module_index) : nullptr;
        if (!module || !module->HasParameters()) continue;
        for (const auto& [key, tensor] : module->GetParameters())
            parameters[*entry.module_index].emplace_back(key, tensor.Shape());
    }
    return WeightSlots(parameters, provenance);
}

std::vector<weight_match::LayerSlot> WeightSlots(const ModuleParameterShapes& parameters,
                                                 const std::vector<BuiltModuleProvenance>& provenance) {
    std::vector<weight_match::LayerSlot> slots;
    for (size_t at = 0; at < provenance.size(); ++at) {
        const auto& entry = provenance[at];
        const auto own = entry.created() ? parameters.find(*entry.module_index) : parameters.end();
        if (own == parameters.end()) continue;
        weight_match::LayerSlot slot;
        slot.node_name = entry.node_name;
        slot.type = entry.node_type;
        slot.type_label = entry.module_name.substr(0, entry.module_name.find('('));
        slot.key_prefix = "layer" + std::to_string(*entry.module_index) + ".";
        slot.parameters = own->second;
        if (entry.node_type == gui::NodeType::Dense) slot.flattened_channels = FlattenedChannels(provenance, at);
        slots.push_back(std::move(slot));
    }
    return slots;
}

ModuleParameterShapes ParameterShapes(const ModelLayers& layers) {
    ModuleParameterShapes shapes;
    for (const CutState& tensor : layers.state) {  // "layer<module>.<name>"
        const size_t dot = tensor.name.find('.');
        shapes[std::stoul(tensor.name.substr(5, dot - 5))].emplace_back(tensor.name.substr(dot + 1), *tensor.shape);
    }
    return shapes;
}

bool StartFromWeightsFile(const std::filesystem::path& path, IExecutableModel& model,
                          const std::vector<BuiltModuleProvenance>& provenance, weight_match::Report& report,
                          std::string& error) {
    report = weight_match::Report{};
    weight_file::WeightFile file;
    if (!weight_file::Read(path, file, error, false)) return false;
    const auto slots = WeightSlots(model, provenance);
    report = weight_match::Match(file, slots);
    if (report.loaded == 0) {
        error = "no layer of this graph matches the file. A layer takes the entries named after its node "
                "(node conv1 takes conv1.weight); the file's first entry is " +
                (file.entries.empty() ? std::string("missing") : file.entries.front().name);
        return false;
    }
    // The report above says who takes what. The values follow a layer at a time, so only one layer's are held
    // beside the model.
    auto row = report.layers.begin();
    for (const auto& slot : slots) {
        if (slot.parameters.empty()) continue;  // the report has no row for it
        const weight_match::LayerRow& taken = *row++;
        if (!taken.loaded) continue;
        const std::set<std::string> names(taken.entry_names.begin(), taken.entry_names.end());
        if (!weight_file::Read(path, file, error, [&](const std::string& name) { return names.count(name) > 0; })) return false;
        std::map<std::string, Tensor> parameters;
        for (const auto& tensor : weight_match::Match(file, {slot}).tensors)
            parameters.emplace(tensor.key, OnTheDeviceAlone(Tensor(tensor.shape, tensor.values.data(), DataType::Float32)));
        model.SetParameters(parameters);
    }
    return true;
}

}  // namespace cyxwiz
