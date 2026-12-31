#pragma once

#include "executable_model.h"
#include "sample_transform_history.h"
#include <cyxwiz/training_trace.h>
#include <cstdint>

namespace cyxwiz {
namespace update_history { struct Step; class BranchCollector; }
struct BuiltModuleProvenance;
struct StudioRecording;
class RunObjective;
class ObjectivePass;
struct TrainingStepInput;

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

// Optional evidence, scoped to this pass and indexed by batch slot.
struct RowLoss {
    int node = -1, pin = -1;
    bool mean = false;
    float denominator = 1.f, reduced = 0.f, smoothing = 0.f;
    std::vector<float> terms, mass, valid;
    std::vector<float> class_weights{};
    size_t class_weight_count = 0;
    std::string kind = "Cross-entropy";
    float parameter = 0;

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
    std::vector<RowLoss> losses;
    std::vector<TransformStep> transforms;
    BatchOrigin origin;
};

// Validation is forward only. It never fills backward events or fixed-evaluation samples.
inline constexpr size_t kValidationRows=128;
struct ValidationHead {
    int node=-1, pin=-1;
    std::string name;
    float weight=1, loss=0, metric=0;
    double divisor=0;
    bool regression=false;
};
struct ValidationBatch {
    int batch=0;
    std::vector<int64_t> rows;
    std::vector<TransformStep> transforms;
    struct Input {
        RowLoss reduction;
        double pass_weight=0;
        std::vector<float> targets, predictions, probabilities;
    };
    std::vector<Input> inputs;
    BatchOrigin origin;
};
struct Validation {
    std::string run;
    int epoch=0;
    size_t processed=0, batches=0;
    float total=0;
    std::vector<ValidationBatch> prefix;
    std::vector<ValidationHead> heads;
    size_t Retained() const noexcept;
    void Append(const RunObjective&, const TrainingStepInput&, const std::vector<Tensor>&,
                const Pass& observed) noexcept;
    void Finish(const RunObjective&, ObjectivePass&) noexcept;
};
std::optional<Validation> LoadValidation(const std::string& run,int epoch);
std::optional<double> EpochShare(const ValidationHead&,const ValidationBatch::Input&,size_t slot);

struct BranchCheck {
    double sum = 0, residual = 0, tolerance = 0;
    bool matches = false;
};
std::optional<BranchCheck> CheckBranch(const Pass& pass, size_t event, size_t index,
                                       const std::vector<size_t>& inputs);
std::optional<double> Contribution(const RowLoss& loss, size_t slot, float weight);
void Save(const Pass& pass);
std::optional<Pass> Load(const std::string& run, int epoch);
std::vector<int> Epochs(const std::string& run);
std::optional<size_t> MapIndex(const Pass& pass, size_t from, size_t to, size_t index);

// Scoped on one training batch. Bind before forward to prevent a fused
// forward from bypassing the individual backward calls.
class Recorder final : public BackwardObserver {
public:
    Recorder(IExecutableModel& model, const std::vector<BuiltModuleProvenance>& modules,
             const RunObjective& objective, const StudioRecording& graph, Pass pass,
             update_history::Step* update = nullptr);
    ~Recorder() override;
    Recorder(const Recorder&) = delete;
    Recorder& operator=(const Recorder&) = delete;
    void CaptureRows(const Tensor& targets, const Tensor& scores) noexcept;
    void Finish() noexcept;
    friend class LossCapture;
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
    std::unique_ptr<update_history::BranchCollector> branches_;
};
// Scope the observer to just the ordinary objective forward on this thread.
class LossCapture final : public LossTrace {
public:
    explicit LossCapture(Recorder& recorder) : LossCapture(recorder.objective_, recorder.pass_) {}
    LossCapture(const RunObjective& objective, Pass& pass)
        : objective_(objective), pass_(pass), prior_(ExchangeLossTrace(this)) {}
    ~LossCapture() { ExchangeLossTrace(prior_); }
    LossCapture(const LossCapture&) = delete;
    LossCapture& operator=(const LossCapture&) = delete;
    void OnCrossEntropy(const Loss*, const af::array&, const af::array&, const af::array&,
                        const af::array*, const af::array&, float) noexcept override;
    void OnRowReduction(const Loss*, const char*, const af::array&, const af::array&, const af::array&,
                        const af::array*, const af::array&) noexcept override;
private:
    void AddLoss(const Loss* owner, RowLoss&& loss) noexcept;
    const RunObjective& objective_;
    Pass& pass_;
    const char* kind_="Cross-entropy";
    LossTrace* prior_;
    size_t heads_ = 0;
};
}  // namespace backward_history
}  // namespace cyxwiz
