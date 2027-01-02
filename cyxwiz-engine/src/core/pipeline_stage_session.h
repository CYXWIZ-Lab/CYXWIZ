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
// A batch may travel in pieces (ModelStage), which Open works out from the whole
// job, so every stage gives the same number. The forwards of a step's pieces come
// in order and so do their backwards, one or the other next as they arrive; then
// one Step. A piece out of turn is refused with the reason.
//
// Every call must come from the thread that opened the session: the session
// holds the run's compute device on it.

#include "model_cut_contract.h"
#include "model_stage.h"
#include "optimizer_state_place.h"
#include "round_training_session.h"

#include <cyxwiz/tensor.h>

#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace cyxwiz {

class IBatcher;
class TrainingPassBatches;
struct ExecutionDeviceContext;
class ScopedExecutionDeviceContext;
class GpuRunLease;

struct PipelineStageOptions {
    ModelStageRange range;  // one of the parts `cut_layers` makes, where several pieces are asked for
    // The run's seed: every stage builds its part of one model from it. It
    // replaces the graph's own model seed.
    uint64_t model_seed = 0;
    // The most memory the stage may hold for its tensors: on a compute device
    // with memory of its own in that memory alone, else on the device and in
    // the host's memory together; 0: no limit. The stage's training memory is
    // estimated before it is built, and a stage that needs more is refused;
    // what it holds is checked after every forward, backward and step.
    uint64_t memory_cap_bytes = 0;
    // Auto: this machine decides for its own stage (optimizer_state_place.h).
    OptimizerStateChoice optimizer_state = OptimizerStateChoice::Auto;
    // What a batch is cut by where the model allows it
    // (PiecesOfBatch), and for that the first layer of every stage of the job after
    // the first.
    size_t pieces = 1;
    std::vector<size_t> cut_layers = {};
};

// Where a stage's state goes (SendState). A call that returns false stops it.
struct StageStateSink {
    // First, once: the bytes of the values and of the optimizer's state.
    std::function<bool(uint64_t state_bytes, uint64_t optimizer_bytes)> begin;
    std::function<bool(std::string_view)> state;      // the values, a tensor at a time
    std::function<bool(std::string_view)> optimizer;  // then the optimizer's state
};

// Where a stage's state comes from (LoadState): the bytes SendState gave, the
// values and then the optimizer's state, and the hash each must have.
struct StageStateSource {
    uint64_t state_bytes = 0;
    uint64_t optimizer_bytes = 0;
    std::string state_sha256;
    std::string optimizer_sha256;
    // Fills the buffer with the next bytes; false: no more will come.
    std::function<bool(char*, size_t)> read;
};

enum class StageLoad {
    Loaded,
    Stopped,  // the source gave no more
    Damaged,  // the whole of it was read, and it does not have its hashes
    Failed,   // the state does not fit this stage, or its memory
};

// A tensor as it travels between stages: little-endian, row-major, the batch
// first (an image too, whose layers keep the batch last). Float32 or Int32.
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
    // What a batch is cut by: the number asked for, or 1 with the reason. Every
    // piece but a batch's last has RowsPerPiece rows, so its rows may make fewer.
    size_t Pieces() const { return pieces_.pieces; }
    const std::string& OnePieceReason() const { return pieces_.one_piece_reason; }
    size_t RowsPerPiece() const { return stage_->RowsPerPiece(); }
    // The compute device the stage runs on, for people
    const std::string& DeviceName() const { return device_name_; }

    // Why a tensor with this header cannot be what the stage takes now; empty
    // when it can. Checked before its bytes are read.
    //  - input: the activation of a later stage for the piece that is next
    //    ([rows, InputShape], Float32, the piece's rows);
    //  - targets: the last stage's ([rows] or [rows, ...], Float32 or Int32,
    //    at most the model output's values a row);
    //  - output gradient: a stage that is not the last, the gradient of its
    //    output for the piece whose backward is next (that output's shape, Float32).
    std::string InputProblem(const StagePiece& piece, DataType type, const std::vector<size_t>& shape) const;
    std::string TargetsProblem(DataType type, const std::vector<size_t>& shape, size_t rows) const;
    std::string OutputGradientProblem(const StagePiece& piece, DataType type, const std::vector<size_t>& shape) const;

    // The first stage: rows for the steps that follow, after the rows given
    // before; trained in this order, one batch a step.
    bool AddRows(const RoundData& data, RoundFailure& failure);
    // Batches left in the rows given
    uint64_t StepsReady() const;

    // The first stage: the forward of the next piece, of the batch in hand or the
    // next one; `piece` says which. `output` is the stage's output, `targets` what
    // the loss reads (as the trainer reads a batch: TrainingPassBatches), the
    // piece's rows of both. The first stage that is also the last (the whole
    // model) takes its own targets in LossAndBackward instead, which comes
    // before the next piece.
    bool ForwardNext(StagePiece& piece, StageTensorBytes& output, StageTensorBytes& targets, RoundFailure& failure);
    // A later stage that is not the last: the forward of `input`, the piece's.
    bool Forward(const StagePiece& piece, const StageTensorBytes& input, StageTensorBytes& output, RoundFailure& failure);
    // The last stage: the forward of `input` (none for the whole model: the
    // piece ForwardNext ran), the loss on `targets` and the backward. Gives the
    // loss (with the step's last piece the batch's, and the divisor every stage's
    // last backward takes) and, unless it is also the first, the gradient of its
    // input. A loss that is not a finite number is refused; a piece that counts
    // nothing is not, unless the whole batch does.
    bool LossAndBackward(const StagePiece& piece, const StageTensorBytes* input, const StageTensorBytes* targets,
                         StageLoss& loss, StageTensorBytes* input_gradient, RoundFailure& failure);
    // A stage that is not the last: the backward from the gradient of its
    // output for the piece. Gives the gradient of its input unless it is the
    // first. `divisor`: with the step's last piece the last stage's
    // (StageLoss::divisor); not read before.
    bool Backward(const StagePiece& piece, double divisor, const StageTensorBytes& output_gradient,
                  StageTensorBytes* input_gradient, RoundFailure& failure);
    // The optimizer step, after the backward of the step's last piece.
    bool Step(RoundFailure& failure);

    // Gives the stage's whole state to `sink`: its values in its layout's
    // order (every tensor, float32), then its optimizer's state as a
    // checkpoint writes it (optimizer/state.bin, checkpoint_payload_io.h). One
    // tensor at a time is in the host's memory, beside an optimizer's state
    // kept there. False with an empty `error` when the sink stopped it. Refused
    // while a step's pieces are on their way: the state is a finished step's.
    bool SendState(const StageStateSink& sink, std::string& error);
    // Puts a state SendState gave into the stage in place of what it holds: its
    // values, its optimizer's state, the rows it was given and the pieces of a
    // step in flight, with the gradients they added up. A tensor at a
    // time goes from the source to where the stage keeps it, and the optimizer's
    // old state is let go first, so this holds less than a step does. Unless it
    // is Loaded the stage holds a part of a state: it refuses every forward,
    // step and SendState until a state is Loaded. `failure` says why it Failed.
    StageLoad LoadState(const StageStateSource& source, RoundFailure& failure);
    // Nothing was trained or loaded: the stage is what Open built on the seed.
    bool AsBuilt() const { return as_built_; }

    // The most the stage was estimated to hold (0: not estimated, which takes a
    // cap or a device whose own memory is known), and the most it was seen to
    // hold; both as the cap counts them (memory_cap_bytes). With the optimizer's
    // state in the host's memory a step gives back what ArrayFire kept of it
    // before it is read, so the most it held for a moment may not be seen.
    uint64_t EstimatedMemoryBytes() const { return estimated_memory_; }
    uint64_t PeakMemoryBytes() const { return peak_memory_; }
    // The optimizer's state is in the host's memory between updates.
    bool OptimizerStateInHost() const { return stage_->StageOptimizer().StateInHostMemory(); }

private:
    PipelineStageSession();
    static bool ToBytes(const Tensor& tensor, StageTensorBytes& out, std::string& error);
    // images: laid out as the image layers take it
    static Tensor FromBytes(const StageTensorBytes& tensor, bool images = false);
    // The last stage's step on `targets`, which the session keeps.
    TrainingStepInput StepOn(Tensor targets);
    // Estimates the stage and chooses where its optimizer's state goes; false
    // when it is over the cap either way.
    bool PlaceInMemory(const PipelineStageOptions& options, RoundFailure& failure);
    // False after a LoadState that did not finish.
    bool HoldsState(RoundFailure& failure) const;
    // Notes what the stage holds after `what`; false when it is over the cap.
    bool WithinMemoryCap(const char* what, RoundFailure& failure);

    PreparedGroupJob job_;
    std::unique_ptr<ExecutionDeviceContext> device_;
    std::unique_ptr<ScopedExecutionDeviceContext> device_scope_;
    std::unique_ptr<GpuRunLease> gpu_lease_;
    std::string device_name_;
    std::unique_ptr<ModelStage> stage_;
    ModelStateLayout layout_;
    int batch_size_ = 1;
    BatchPieces pieces_;
    bool as_built_ = true;
    bool holds_state_ = true;
    uint64_t memory_cap_ = 0;
    bool cap_counts_device_alone_ = false;
    bool optimizer_state_to_host_ = false;  // what PlaceInMemory chose
    uint64_t estimated_memory_ = 0;
    uint64_t peak_memory_ = 0;
    std::unique_ptr<LeasedRowsReader> rows_;
    // The first stage's batches, in order: one batcher for each AddRows
    struct Rows;
    std::deque<std::unique_ptr<Rows>> pending_;
    TrainingStepInput step_;  // the first stage's batch in hand
    Tensor targets_;          // the last stage's, of the piece it trains
    Tensor predictions_;      // the whole model's, until its loss
    // A stage that is not the last: of the pieces run forward, until their backward
    std::deque<std::vector<size_t>> output_shapes_;
    // What the stage before sends, and what this one sends on, are images: the
    // layers on both sides of that cut take them as [H, W, C, rows].
    bool takes_images_ = false, gives_images_ = false;
};

}  // namespace cyxwiz
