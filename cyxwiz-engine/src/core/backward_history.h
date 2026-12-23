#pragma once

#include "executable_model.h"
#include <cstdint>

namespace cyxwiz {
struct BuiltModuleProvenance;
struct StudioRecording;
class RunObjective;

namespace backward_history {
inline constexpr int kEpochs = 8;
inline constexpr size_t kEvents = 512, kValues = 128;
struct Event {
    int node = -1, module = -1, call = 1, pin = -1, slot = 0;
    int source = -1, output = -1, axis = -1, dtype = -1;
    bool input = false;
    std::string name, op, note;
    std::vector<size_t> shape;
    std::vector<float> values;
    size_t count = 0;
    bool Structural() const { return note == "No derivative" || note == "Unwired"; }
};

struct Pass {
    int version = 1, epoch = 0, batch = 0, update = 0, accumulation = 0, window = 1;
    bool truncated = false;
    std::string run, dataset, partition, device;
    std::vector<int64_t> rows;
    std::vector<float> weights;
    std::vector<Event> events;
    // Optional bounded, single-head classification evidence for this batch.
    std::vector<float> targets, scores;
    size_t columns = 0;
};

void Save(const Pass& pass);
std::optional<Pass> Load(const std::string& run, int epoch);
std::vector<int> Epochs(const std::string& run);
std::optional<size_t> MapIndex(const Pass& pass, size_t from, size_t to, size_t index);

// Scoped on one training batch. Bind before forward to prevent a fused
// forward from bypassing the individual backward calls.
class Recorder final : public BackwardObserver {
public:
    Recorder(IExecutableModel& model, const std::vector<BuiltModuleProvenance>& modules,
             const RunObjective& objective, const StudioRecording& graph, Pass pass);
    ~Recorder() override;
    Recorder(const Recorder&) = delete;
    Recorder& operator=(const Recorder&) = delete;
    void CaptureRows(const Tensor& targets, const Tensor& scores) noexcept;
    void Finish() noexcept;
    void LossReturn(size_t head, const Tensor& value) noexcept override;
    void Sequential(size_t module, bool input, const Tensor& value) noexcept override;
    void Graph(int node, int pin, int slot, bool input, int source, int output,
               const Tensor* value, int axis, const char* note) noexcept override;
private:
    void Append(Event e, const Tensor* tensor);
    IExecutableModel& model_;
    const std::vector<BuiltModuleProvenance>& modules_;
    const RunObjective& objective_;
    const StudioRecording& graph_;
    Pass pass_;
    BackwardObserver* prior_;
};
}  // namespace backward_history
}  // namespace cyxwiz
