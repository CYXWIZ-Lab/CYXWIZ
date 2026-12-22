#include "model_memory_estimate.h"

#include "model_builder.h"

#include <algorithm>
#include <memory>
#include <set>
#include <vector>

namespace cyxwiz {

namespace {

uint64_t ElementCount(const std::vector<size_t>& shape) {
    if (shape.empty()) return 0;
    uint64_t n = 1;
    for (size_t d : shape) n *= d;
    return n;
}

// What a model holds, added up model by model: a whole one, or the layers of
// a stage one at a time.
class HeldElements {
public:
    void Add(IExecutableModel& model, const std::vector<BuiltModuleProvenance>& provenance) {
        // A frozen layer is held like state: no gradient and no optimizer state.
        const std::set<std::string> state = model.GetStateParameterNames();
        const std::set<std::string> frozen = model.GetFrozenParameterNames();
        for (const auto& [name, tensor] : model.GetParameters()) {
            const bool kept = state.count(name) || frozen.count(name);
            (kept ? state_ : trained_).push_back(tensor.NumElements());
        }
        // A stage's model holds modules from its first index on.
        const SequentialModel* layers = model.AsSequentialModel();
        const size_t first_module = layers ? layers->FirstModuleIndex() : 0;
        // A layer that makes several modules lists each; its output is kept once.
        for (const auto& entry : provenance) {
            if (layers_seen_.insert(entry.compiled_layer_index).second) {
                const uint64_t output = ElementCount(entry.output_shape);
                outputs_ += output;
                if (output > largest_output_) {
                    second_output_ = largest_output_;
                    largest_output_ = output;
                } else if (output > second_output_) {
                    second_output_ = output;
                }
            }
            if (entry.created()) {
                if (const Module* module = model.LayerModule(*entry.module_index - first_module)) {
                    caches_ += module->CachedElementsPerSample(entry.input_shape);
                    working_ = std::max<uint64_t>(working_, module->BackwardWorkingElementsPerSample(entry.input_shape));
                }
            }
        }
    }

    ModelMemoryEstimate Estimate(const std::vector<size_t>& sample_input_shape, int batch_size,
                                 const Optimizer* optimizer) const {
        ModelMemoryEstimate out;
        out.batch_size = std::max(1, batch_size);
        for (const uint64_t count : trained_) out.trained_elements += count;
        for (const uint64_t count : state_) out.state_elements += count;
        out.optimizer_tensors_per_parameter = optimizer ? optimizer->StateTensorsPerParameter() : 0;
        out.output_elements_per_sample = ElementCount(sample_input_shape) + outputs_;
        out.activation_elements_per_sample = out.output_elements_per_sample + caches_;
        out.backward_elements_per_sample = largest_output_ + second_output_ + working_;

        constexpr uint64_t kFloat = sizeof(float);
        const uint64_t batch = static_cast<uint64_t>(out.batch_size);
        out.parameter_bytes = out.trained_elements * kFloat;
        out.gradient_bytes = out.trained_elements * kFloat;
        out.optimizer_bytes = out.trained_elements * out.optimizer_tensors_per_parameter * kFloat;
        out.state_bytes = out.state_elements * kFloat;
        out.activation_bytes = (out.activation_elements_per_sample + out.backward_elements_per_sample) * batch * kFloat;
        out.total_bytes = out.parameter_bytes + out.gradient_bytes + out.optimizer_bytes + out.state_bytes +
                          out.activation_bytes;

        uint64_t largest = 0, step_state = 0;
        for (const uint64_t count : trained_) {
            largest = std::max(largest, count * kFloat);
            if (optimizer) step_state = std::max<uint64_t>(step_state, optimizer->StepStateBytes(count * kFloat));
        }
        for (const uint64_t count : state_) largest = std::max(largest, count * kFloat);
        out.optimizer_step_bytes = optimizer ? out.parameter_bytes + step_state : 0;
        out.checkpoint_bytes = 2 * largest;
        out.available = true;
        return out;
    }

private:
    std::vector<uint64_t> trained_;  // each tensor's values
    std::vector<uint64_t> state_;
    std::set<size_t> layers_seen_;
    uint64_t outputs_ = 0, largest_output_ = 0, second_output_ = 0, working_ = 0, caches_ = 0;
};

}  // namespace

ModelMemoryEstimate EstimateTrainingMemory(BuiltExecutableModel& built,
                                           const std::vector<size_t>& sample_input_shape,
                                           int batch_size) {
    if (!built.ok()) return {};
    HeldElements held;
    held.Add(*built.model, built.module_provenance);
    return held.Estimate(sample_input_shape, batch_size, built.optimizer.get());
}

ModelMemoryEstimate EstimateStageTrainingMemory(const TrainingConfiguration& config, const ModelStageRange& stage,
                                                int batch_size, std::string& error) {
    const QuietModelBuildScope quiet;
    HeldElements held;
    const auto count = [&held](SequentialModel& layer, const std::vector<BuiltModuleProvenance>& provenance) {
        // Lent for the count: the builder keeps the layer.
        SequentialExecutableModel model(std::shared_ptr<SequentialModel>(&layer, [](SequentialModel*) {}));
        held.Add(model, provenance);
    };
    if (!VisitStageLayers(config, stage, count, error)) return {};
    const auto optimizer = BuildOptimizerFromConfig(config);
    return held.Estimate(config.layers[stage.first_layer].input_shape, batch_size, optimizer.get());
}

}  // namespace cyxwiz
