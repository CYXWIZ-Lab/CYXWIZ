#include "loaded_model.h"

#include "graph_compiler.h"
#include "model_graph_compile.h"

#include <exception>
#include <stdexcept>

namespace cyxwiz {

void RequireLoadGoesOn(const ModelCancel& cancel) {
    if (cancel && cancel()) throw std::runtime_error("Loading was cancelled");
}

bool CompileStoredGraph(const std::string& graph_json, TrainingConfiguration& config, std::string& why) {
    if (graph_json.empty()) {
        why = "its checkpoint does not hold the graph it was trained with (an older Engine saved it). Train again";
        return false;
    }
    std::string error;
    if (CompileModelGraph(WithoutDatasetNames(graph_json), config, error)) return true;
    why = "the graph in its checkpoint does not compile in this Engine. " + error;
    return false;
}

ModelDevice ModelDevice::Selected() {
    ModelDevice device;
    if (const auto selected = Device::GetProcessDevice()) {
        device.device_ = *selected;
        device.Activate();
    } else if (const auto* current = Device::GetCurrentDevice()) {
        device.device_ = {current->GetType(), current->GetDeviceId()};
    }
    return device;
}

void ModelDevice::Activate() const {
    const auto activation = Device(device_.type, device_.device_id).ActivateExact(false);
    if (!activation.success)
        throw std::runtime_error("Cannot use the model's device: " + activation.message +
                                 ". Choose an available device in Preferences > Devices and load the model again.");
}

void ModelDevice::ActivateToFree() const noexcept {
    try {
        Activate();
    } catch (const std::exception&) {
    }
}

}  // namespace cyxwiz
