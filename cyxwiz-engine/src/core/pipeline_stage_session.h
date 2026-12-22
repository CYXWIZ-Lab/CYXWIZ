#pragma once

// One worker's stage of a pipeline job (pipeline model parallelism over the
// network): the stage of the job's model this worker holds (model_stage.h),
// kept for the whole job.
//
// The job is prepared as every group job is (PrepareGroupJob: the graph
// compiled against the sample part, every row a training row, in order, the
// labels read through the sample part's policy), then only the stage's
// layers are built, on the run's seed, so the stage starts at the whole
// model's weights. The first stage reads the rows it is given (a group's
// leases) into batches, as a round reads them; the batch's targets travel
// with the activation to the last stage, which owns the loss.
//
// What crosses the network is checked here before it is used: a tensor's
// type, shape and byte count against the stage's shapes (Accepts...). Each
// stage steps its own optimizer after every batch.
//
// Every call must come from the thread that opened the session: the session
// holds the run's compute device on it.

#include "model_stage.h"
#include "round_training_session.h"

#include <cyxwiz/tensor.h>

#include <cstdint>
#include <deque>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace cyxwiz {

class IBatcher;
class TrainingPassBatches;
struct ExecutionDeviceContext;
class ScopedExecutionDeviceContext;
class GpuRunLease;

struct PipelineStageOptions {
    ModelStageRange range;
    // The run's seed: every stage builds its part of one model from it. It
    // replaces the graph's own model seed.
    uint64_t model_seed = 0;
};

// A tensor as it travels between stages: little-endian, row-major, the batch
// first. Float32 or Int32.
struct StageTensorBytes {
    DataType type = DataType::Float32;
    std::vector<size_t> shape;
    std::string bytes;
};

class PipelineStageSession {
public:
    // Null with `failure` set when the job cannot be prepared, the stage is
    // refused (ModelStage::StageProblem, or what a pipeline does not carry
    // yet) or the device does not start.
    static std::unique_ptr<PipelineStageSession> Open(const GraphTrainingJobRequest& request,
                                                      const PipelineStageOptions& options, RoundFailure& failure);
    ~PipelineStageSession();
    PipelineStageSession(const PipelineStageSession&) = delete;
    PipelineStageSession& operator=(const PipelineStageSession&) = delete;

    bool IsFirst() const { return stage_->IsFirst(); }
    bool IsLast() const { return stage_->IsLast(); }
    // One sample's shape as the stage takes it and gives it
    const std::vector<size_t>& InputShape() const { return stage_->InputShape(); }
    const std::vector<size_t>& OutputShape() const { return stage_->OutputShape(); }
    // The stage's stored values: its own layout, the whole model's names
    const ModelStateLayout& Layout() const { return layout_; }
    int BatchSize() const { return batch_size_; }
    // The compute device the stage runs on, for people
    const std::string& DeviceName() const { return device_name_; }

    // Why a tensor with this header cannot be what the stage takes; empty
    // when it can. Checked before its bytes are read.
    //  - input: the activation of a later stage ([rows, InputShape], Float32,
    //    1 to BatchSize rows);
    //  - targets: the last stage's ([rows] or [rows, ...], Float32 or Int32,
    //    at most the model output's values a row);
    //  - output gradient: a stage that is not the last, the gradient of its
    //    last output (that output's shape, Float32).
    std::string InputProblem(DataType type, const std::vector<size_t>& shape) const;
    std::string TargetsProblem(DataType type, const std::vector<size_t>& shape, size_t rows) const;
    std::string OutputGradientProblem(DataType type, const std::vector<size_t>& shape) const;

    // The first stage: rows for the steps that follow, after the rows given
    // before; trained in this order, one batch a step.
    bool AddRows(const RoundData& data, RoundFailure& failure);
    // Batches left in the rows given
    uint64_t StepsReady() const;

    // The first stage: the next batch's forward. `output` is the stage's
    // output, `targets` what the loss reads (as the trainer reads a batch:
    // TrainingPassBatches). The first stage that is also the last (the whole
    // model) takes its own targets in LossAndBackward instead.
    bool ForwardNext(StageTensorBytes& output, StageTensorBytes& targets, RoundFailure& failure);
    // A later stage that is not the last: the forward of `input`.
    bool Forward(const StageTensorBytes& input, StageTensorBytes& output, RoundFailure& failure);
    // The last stage: the forward of `input` (none for the whole model: the
    // batch ForwardNext read), the loss on `targets` and the backward. Gives
    // the step's loss and, unless it is also the first, the gradient of its
    // input. A loss that is not a finite number is refused.
    bool LossAndBackward(const StageTensorBytes* input, const StageTensorBytes* targets, double& loss,
                         StageTensorBytes* input_gradient, RoundFailure& failure);
    // A stage that is not the last: the backward from the gradient of its
    // last output. Gives the gradient of its input unless it is the first.
    bool Backward(const StageTensorBytes& output_gradient, StageTensorBytes* input_gradient, RoundFailure& failure);
    // The optimizer step of the last backward's gradients.
    void Step();

    // The stage's whole state: its values in its layout's order (every
    // tensor), and its optimizer's state as a checkpoint writes it
    // (optimizer/state.bin, checkpoint_payload_io.h).
    bool SaveState(std::vector<float>& values, std::string& optimizer_bytes, std::string& error);
    // Puts a state SaveState gave back into the stage (a job resumed from a
    // checkpoint). Nothing is written unless both parts fit the stage.
    bool LoadState(std::span<const float> values, const std::string& optimizer_bytes, std::string& error);

private:
    PipelineStageSession();
    static bool ToBytes(const Tensor& tensor, StageTensorBytes& out, std::string& error);
    static Tensor FromBytes(const StageTensorBytes& tensor);

    PreparedGroupJob job_;
    std::unique_ptr<ExecutionDeviceContext> device_;
    std::unique_ptr<ScopedExecutionDeviceContext> device_scope_;
    std::unique_ptr<GpuRunLease> gpu_lease_;
    std::string device_name_;
    std::unique_ptr<ModelStage> stage_;
    ModelStateLayout layout_;
    int batch_size_ = 1;
    std::unique_ptr<LeasedRowsReader> rows_;
    // The first stage's batches, in order: one batcher for each AddRows
    struct Rows;
    std::deque<std::unique_ptr<Rows>> pending_;
    // The batch of the step in flight (the first stage) and its targets
    std::unique_ptr<Batch> batch_;
    TrainingStepInput step_;
    Tensor last_output_;  // the stage's output of the step in flight
};

}  // namespace cyxwiz
