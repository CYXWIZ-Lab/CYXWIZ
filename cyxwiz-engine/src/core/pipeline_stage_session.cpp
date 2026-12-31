#include "pipeline_stage_session.h"

#include "arrow_dataset.h"
#include "checkpoint_payload_io.h"
#include "data_budget.h"
#include "dataset_batcher.h"
#include "execution_device_context.h"
#include "model_memory_estimate.h"
#include "run_execution_device.h"
#include "sha256_digest.h"
#include "training_batcher_setup.h"
#include "training_pass.h"
#include "algorithms/arrayfire_backend_utils.h"

#include <cyxwiz/device_memory.h>
#include <cyxwiz/memory_manager.h>

#include <spdlog/spdlog.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <span>
#include <stdexcept>

namespace cyxwiz {

namespace {

RoundFailure Failure(TrainingFailureKind kind, std::string text) {
    spdlog::error("Pipeline stage: {}", text);
    return RoundFailure{kind, std::move(text)};
}

std::string ShapeText(const std::vector<size_t>& shape) {
    std::string text;
    for (const size_t dimension : shape) text += (text.empty() ? "" : ", ") + std::to_string(dimension);
    return "[" + text + "]";
}

size_t Product(const std::vector<size_t>& shape) {
    size_t count = 1;
    for (const size_t dimension : shape) count *= dimension;
    return count;
}

// What a pipeline does not carry yet, on top of ModelStage's refusals.
std::string PipelineRefusal(const PreparedGroupJob& job) {
    if (job.sequence) {
        return "a pipeline job trains rows of a table; a language model on token windows is not split into stages yet";
    }
    const TrainingConfiguration& config = job.config;
    if (config.scheduler.has_value() || config.lr_schedule != "none") {
        return "a learning-rate schedule is not supported across stages yet: remove it from the graph, or train "
               "in rounds";
    }
    return {};
}

// Whole megabytes, as a cap is given (up, so that a figure over the cap reads
// so), and gigabytes for people: two near figures must not read the same.
std::string MemoryText(uint64_t bytes) {
    constexpr uint64_t kMb = 1ull << 20;
    if (bytes < kMb) return std::to_string((bytes + 1023) / 1024) + " KB";
    const std::string text = std::to_string((bytes + kMb - 1) / kMb) + " MB";
    return bytes < 1024 * kMb ? text : text + " (" + FormatDataBytes(bytes) + ")";
}

// A loaded tensor to the compute device, in the layout its layer uses, its
// host copy let go. The small ones stay in the host's memory until they are
// used: they add up to little.
void KeepOnDevice(Tensor& tensor) {
    constexpr size_t kLarge = 1ull << 20;
    if (tensor.NumBytes() < kLarge || tensor.GetDataType() != DataType::Float32 || tensor.Shape().size() > 4) return;
    tensor.SetFromRowMajorFlatArray(tensor.GetRowMajorFlatArray(), tensor.Shape());
    tensor.GetSemanticArray();
}

// One part of a state on its way in: its bytes counted and hashed.
class HashedPart {
public:
    HashedPart(const StageStateSource& source, uint64_t bytes) : source_(source), left_(bytes) {}

    bool Read(char* to, size_t bytes) {
        std::string error;
        if (bytes > left_ || !source_.read(to, bytes)) return false;
        if (!hasher_.Update({to, bytes}, error)) throw std::runtime_error("the state cannot be hashed: " + error);
        left_ -= bytes;
        return true;
    }
    // Reads what is left; false when the source gave no more.
    bool ReadRest() {
        std::string unused(static_cast<size_t>(std::min<uint64_t>(left_, 1ull << 20)), '\0');
        while (left_ > 0) {
            if (!Read(unused.data(), static_cast<size_t>(std::min<uint64_t>(left_, unused.size())))) return false;
        }
        return true;
    }
    bool HasHash(const std::string& sha256) {
        std::string digest, error;
        return hasher_.Finish(digest, error) && digest == sha256;
    }

private:
    const StageStateSource& source_;
    uint64_t left_;
    Sha256Hasher hasher_;
};

}  // namespace

// One AddRows: its rows, batched as a round batches them.
struct PipelineStageSession::Rows {
    std::shared_ptr<ArrowDataset> dataset;
    TrainingBatcherSet batchers;
    std::unique_ptr<TrainingPassBatches> pass;
    uint64_t left = 0;  // batches not read yet
};

PipelineStageSession::PipelineStageSession() = default;
PipelineStageSession::~PipelineStageSession() {
    // The batches and the model go before the device they live on.
    pending_.clear();
    batch_.reset();
    last_output_ = Tensor();
    stage_.reset();
    gpu_lease_.reset();
    device_scope_.reset();
}

std::unique_ptr<PipelineStageSession> PipelineStageSession::Open(const GraphTrainingJobRequest& request,
                                                                 const PipelineStageOptions& options,
                                                                 RoundFailure& failure) {
    std::unique_ptr<PipelineStageSession> session(new PipelineStageSession());
    if (!PrepareGroupJob(request, session->job_, failure)) return nullptr;
    TrainingConfiguration& config = session->job_.config;
    if (const std::string refusal = PipelineRefusal(session->job_); !refusal.empty()) {
        failure = Failure(TrainingFailureKind::Refused, refusal);
        return nullptr;
    }
    // Kept a non-negative int like the graph's own.
    config.model_seed = static_cast<int>(options.model_seed & 0x7fffffffu);
    session->batch_size_ = std::max(1, config.batch_size);

    // The run's device, on this thread, as a training run takes it.
    try {
        const ExecutionPolicy policy = ResolveRunExecutionPolicy(config.strict_execution, "PipelineStage");
        session->device_ = std::make_unique<ExecutionDeviceContext>(PrepareRunExecutionDevice(policy, "PipelineStage"));
    } catch (const std::exception& e) {
        failure = Failure(TrainingFailureKind::DeviceError, std::string("the training device did not start: ") + e.what());
        return nullptr;
    }
    session->device_scope_ = std::make_unique<ScopedExecutionDeviceContext>(*session->device_);
    session->device_name_ = session->device_->device_name;
    auto lease = AcquireGpuRunLease(*session->device_, [] { return false; }, [](const std::string& message) {
        spdlog::info("Pipeline stage: {}", message);
    });
    session->gpu_lease_ = std::move(lease.lease);

    if (options.memory_cap_bytes > 0 && !session->FitsMemoryCap(options, failure)) return nullptr;

    // Every stage on the run's seed: the layers before the stage are built
    // and dropped in the whole model's order, so the stage starts at the
    // whole model's weights.
    SeedCurrentArrayFireRandomEngine(static_cast<uint64_t>(config.model_seed));
    std::string error;
    session->stage_ = ModelStage::Build(config, options.range, error, session->job_.labels.get());
    if (!session->stage_) {
        failure = Failure(TrainingFailureKind::Refused, "this stage cannot be built: " + error);
        return nullptr;
    }
    session->stage_->Model().SetTraining(true);
    if (!DescribeModelState(session->stage_->Model(), session->layout_, error)) {
        failure = Failure(TrainingFailureKind::Internal, "the stage's state cannot be described: " + error);
        return nullptr;
    }
    // The layers built for their random draws only are gone: so is their memory.
    FreeUnusedDeviceMemory();
    if (!session->WithinMemoryCap("building it", failure)) return nullptr;
    if (session->IsFirst()) session->rows_ = std::make_unique<LeasedRowsReader>(config.dataset_name);
    spdlog::info("Pipeline stage: layers {} to {} of {} built ({} values, layout {}), input {}, output {}, on {}",
                 options.range.first_layer, options.range.end_layer, config.layers.size(),
                 session->layout_.total_count, session->layout_.hash, ShapeText(session->InputShape()),
                 ShapeText(session->OutputShape()), session->device_name_);
    return session;
}

bool PipelineStageSession::FitsMemoryCap(const PipelineStageOptions& options, RoundFailure& failure) {
    const TrainingConfiguration& config = job_.config;
    memory_cap_ = options.memory_cap_bytes;
    const auto refuse = [&](const std::string& needs) {
        failure = Failure(TrainingFailureKind::OutOfMemory,
                          "layers " + std::to_string(options.range.first_layer) + " to " + std::to_string(options.range.end_layer) +
                              " need " + needs + " of memory to train at batch size " + std::to_string(batch_size_) +
                              "; this node allows " + MemoryText(memory_cap_));
        return false;
    };
    if (const std::string problem = ModelStage::StageProblem(config, options.range); !problem.empty()) {
        failure = Failure(TrainingFailureKind::Refused, "this stage cannot be built: " + problem);
        return false;
    }
    // The layers before the stage are built too, one at a time: one whose
    // weights are over the cap by themselves is not tried.
    for (size_t i = 0; i < options.range.end_layer; ++i) {
        const CompiledLayer& layer = config.layers[i];
        if (layer.type != gui::NodeType::Dense || layer.input_shape.empty() || layer.units <= 0) continue;
        if (layer.input_shape.back() > memory_cap_ / sizeof(float) / static_cast<uint64_t>(layer.units)) {
            return refuse("over " + MemoryText(memory_cap_) + " for the weights of '" + layer.name + "' alone");
        }
    }
    const ModelMemoryEstimate estimate = EstimateTrainingMemory(config, &options.range);
    FreeUnusedDeviceMemory();
    if (!estimate.available) {
        failure = Failure(ClassifyTrainingFailure(estimate.unavailable_reason),
                          "this stage's memory cannot be estimated: " + estimate.unavailable_reason);
        return false;
    }
    for (const std::string& unknown : estimate.not_counted)
        spdlog::warn("Pipeline stage: the memory estimate does not count {}", unknown);
    estimated_memory_ = estimate.PeakWithCheckpointBytes();
    spdlog::info("Pipeline stage: estimated to need {}: weights {}, gradients {}, optimizer {}, activations {}, and "
                 "on top of them, one at a time, {} for a backward pass, {} for an optimizer step, {} for a checkpoint; "
                 "the cap is {}",
                 MemoryText(estimated_memory_), FormatDataBytes(estimate.parameter_bytes + estimate.state_bytes),
                 FormatDataBytes(estimate.gradient_bytes), FormatDataBytes(estimate.optimizer_bytes),
                 FormatDataBytes(estimate.activation_bytes), FormatDataBytes(estimate.backward_bytes),
                 FormatDataBytes(estimate.optimizer_step_bytes), FormatDataBytes(estimate.checkpoint_bytes),
                 MemoryText(memory_cap_));
    return estimated_memory_ <= memory_cap_ || refuse("about " + MemoryText(estimated_memory_));
}

bool PipelineStageSession::HoldsState(RoundFailure& failure) const {
    if (holds_state_) return true;
    failure = Failure(TrainingFailureKind::Internal, "the stage holds a part of a state it was sent: it must be loaded whole first");
    return false;
}

bool PipelineStageSession::WithinMemoryCap(const char* what, RoundFailure& failure) {
    // The buffers ArrayFire keeps for reuse count: this process holds them,
    // and with them the reading after a phase shows the most it held in it.
    const uint64_t device = ReadDeviceMemoryHeld().allocated_bytes;
    const uint64_t host = MemoryManager::GetAllocatedBytes();
    const uint64_t held = device + host;
    const std::string text = MemoryText(held) + " of memory after " + what + ", " + MemoryText(device) + " on the device and " +
                             MemoryText(host) + " in the host's memory";
    if (held > peak_memory_) {
        spdlog::info("Pipeline stage: holds {}: the most so far", text);
        peak_memory_ = held;
    }
    if (memory_cap_ == 0 || held <= memory_cap_) return true;
    failure = Failure(TrainingFailureKind::OutOfMemory, "the stage holds " + text + "; this node allows " + MemoryText(memory_cap_) +
                                                            " (the estimate was " + MemoryText(estimated_memory_) + ")");
    return false;
}

std::string PipelineStageSession::InputProblem(DataType type, const std::vector<size_t>& shape) const {
    if (IsFirst()) return "the first stage takes rows, not an activation";
    const std::vector<size_t>& sample = InputShape();
    const bool fits = type == DataType::Float32 && shape.size() == sample.size() + 1 && shape[0] >= 1 &&
                      shape[0] <= static_cast<size_t>(batch_size_) &&
                      std::equal(sample.begin(), sample.end(), shape.begin() + 1);
    if (fits) return {};
    return "the activation is " + std::string(type == DataType::Float32 ? "float32 " : "not float32, ") +
           ShapeText(shape) + "; this stage takes float32 [1 to " + std::to_string(batch_size_) + " rows, " +
           ShapeText(sample).substr(1);
}

std::string PipelineStageSession::TargetsProblem(DataType type, const std::vector<size_t>& shape, size_t rows) const {
    if (!IsLast()) return "only the last stage takes the targets";
    if (type != DataType::Float32 && type != DataType::Int32) return "the targets are neither float32 nor int32";
    if (shape.empty() || shape[0] != rows) {
        return "the targets " + ShapeText(shape) + " are not one row for each of the batch's " + std::to_string(rows);
    }
    // At most the model's output values a row: a class number, or a target a value.
    size_t per_row = 1;
    for (size_t i = 1; i < shape.size(); ++i) {
        if (shape[i] == 0 || per_row > std::numeric_limits<size_t>::max() / shape[i]) return "the targets' shape is not usable";
        per_row *= shape[i];
    }
    const size_t allowed = std::max<size_t>(1, Product(OutputShape()));
    if (per_row > allowed) {
        return "the targets have " + std::to_string(per_row) + " values a row; the model gives " + std::to_string(allowed);
    }
    return {};
}

std::string PipelineStageSession::OutputGradientProblem(DataType type, const std::vector<size_t>& shape) const {
    if (IsLast()) return "the last stage's backward starts from its loss";
    if (last_output_.NumElements() == 0) return "a gradient came before the step's forward";
    if (type == DataType::Float32 && shape == last_output_.Shape()) return {};
    return "the gradient is " + std::string(type == DataType::Float32 ? "float32 " : "not float32, ") + ShapeText(shape) +
           "; the stage's output was float32 " + ShapeText(last_output_.Shape());
}

bool PipelineStageSession::ToBytes(const Tensor& tensor, StageTensorBytes& out, std::string& error) {
    out.shape = tensor.Shape();
    const size_t count = tensor.NumElements();
    switch (tensor.GetDataType()) {
        case DataType::Float32: {
            out.type = DataType::Float32;
            out.bytes.resize(count * sizeof(float));
            if (count) std::memcpy(out.bytes.data(), tensor.ReadData<float>(), out.bytes.size());
            return true;
        }
        case DataType::Int32: {
            out.type = DataType::Int32;
            out.bytes.resize(count * sizeof(int32_t));
            if (count) std::memcpy(out.bytes.data(), tensor.ReadData<int32_t>(), out.bytes.size());
            return true;
        }
        case DataType::Int64: {
            // Class numbers: int32 on the wire, refused when one does not fit.
            out.type = DataType::Int32;
            out.bytes.resize(count * sizeof(int32_t));
            const int64_t* values = count ? tensor.ReadData<int64_t>() : nullptr;
            for (size_t i = 0; i < count; ++i) {
                if (values[i] < std::numeric_limits<int32_t>::min() || values[i] > std::numeric_limits<int32_t>::max()) {
                    error = "a target does not fit in 32 bits";
                    return false;
                }
                const int32_t value = static_cast<int32_t>(values[i]);
                std::memcpy(out.bytes.data() + i * sizeof(int32_t), &value, sizeof(value));
            }
            return true;
        }
        default:
            error = "a tensor of this type does not travel between stages (float32 and int32 do)";
            return false;
    }
}

Tensor PipelineStageSession::FromBytes(const StageTensorBytes& tensor) {
    if (tensor.bytes.size() != Product(tensor.shape) * 4) {
        throw std::runtime_error("a tensor's bytes do not match its shape");
    }
    return Tensor(tensor.shape, tensor.bytes.data(), tensor.type);
}

bool PipelineStageSession::AddRows(const RoundData& data, RoundFailure& failure) {
    if (!IsFirst()) {
        failure = Failure(TrainingFailureKind::Internal, "only the first stage reads rows");
        return false;
    }
    if (!HoldsState(failure)) return false;
    as_built_ = false;
    std::vector<uint64_t> lease_rows;
    auto rows = std::make_unique<Rows>();
    rows->dataset = rows_->Read(data, lease_rows, failure);
    if (!rows->dataset) return false;
    try {
        rows->batchers = BuildArrowTrainingBatchers(job_.config, rows->dataset, job_.label_column, batch_size_, &job_.labels);
    } catch (const std::exception& e) {
        failure = Failure(TrainingFailureKind::DataError, std::string("the rows cannot be read into batches: ") + e.what());
        return false;
    }
    if (!rows->batchers.arrow_train) {
        failure = Failure(TrainingFailureKind::DataError, "the rows gave no training batches");
        return false;
    }
    rows->batchers.arrow_train->BeginEpoch(static_cast<uint64_t>(job_.config.model_seed));
    rows->left = rows->batchers.arrow_train->GetNumBatches();
    rows->pass = std::make_unique<TrainingPassBatches>(*rows->batchers.arrow_train, job_.config);
    pending_.push_back(std::move(rows));
    return true;
}

uint64_t PipelineStageSession::StepsReady() const {
    uint64_t steps = 0;
    for (const auto& rows : pending_) steps += rows->left;
    return steps;
}

bool PipelineStageSession::ForwardNext(StageTensorBytes& output, StageTensorBytes& targets, RoundFailure& failure) {
    if (!IsFirst()) {
        failure = Failure(TrainingFailureKind::Internal, "only the first stage reads rows");
        return false;
    }
    if (!HoldsState(failure)) return false;
    // The rows of the step before are done with now.
    while (!pending_.empty() && pending_.front()->left == 0) pending_.pop_front();
    if (pending_.empty()) {
        failure = Failure(TrainingFailureKind::DataError, "the stage was given no rows for this step");
        return false;
    }
    Rows& rows = *pending_.front();
    try {
        if (!rows.pass->Next(step_)) {
            failure = Failure(TrainingFailureKind::DataError, "the rows ended before their batches did");
            return false;
        }
        --rows.left;
        last_output_ = stage_->ForwardBatch(*step_.batch);
        if (!WithinMemoryCap("a forward", failure)) return false;
        if (IsLast()) return true;  // the whole model: its loss comes next, on its own targets
        std::string error;
        if (!ToBytes(last_output_, output, error) || !ToBytes(*step_.targets, targets, error)) {
            failure = Failure(TrainingFailureKind::Internal, error);
            return false;
        }
    } catch (const std::exception& e) {
        failure = Failure(ClassifyTrainingFailure(e.what()), std::string("the forward failed: ") + e.what());
        return false;
    }
    return true;
}

bool PipelineStageSession::Forward(const StageTensorBytes& input, StageTensorBytes& output, RoundFailure& failure) {
    if (const std::string problem = InputProblem(input.type, input.shape); !problem.empty() || IsLast()) {
        failure = Failure(TrainingFailureKind::Internal, problem.empty() ? "the last stage's forward comes with its loss" : problem);
        return false;
    }
    if (!HoldsState(failure)) return false;
    as_built_ = false;
    try {
        last_output_ = stage_->Forward(FromBytes(input));
        if (!WithinMemoryCap("a forward", failure)) return false;
        std::string error;
        if (!ToBytes(last_output_, output, error)) {
            failure = Failure(TrainingFailureKind::Internal, error);
            return false;
        }
    } catch (const std::exception& e) {
        failure = Failure(ClassifyTrainingFailure(e.what()), std::string("the forward failed: ") + e.what());
        return false;
    }
    return true;
}

bool PipelineStageSession::LossAndBackward(const StageTensorBytes* input, const StageTensorBytes* targets, double& loss,
                                           StageTensorBytes* input_gradient, RoundFailure& failure) {
    if (!IsLast()) {
        failure = Failure(TrainingFailureKind::Internal, "only the last stage owns the loss");
        return false;
    }
    if (!HoldsState(failure)) return false;
    as_built_ = false;
    try {
        if (!IsFirst()) {
            if (!input || !targets) {
                failure = Failure(TrainingFailureKind::Internal, "the last stage needs the activation and the targets");
                return false;
            }
            std::string problem = InputProblem(input->type, input->shape);
            if (problem.empty()) problem = TargetsProblem(targets->type, targets->shape, input->shape[0]);
            if (!problem.empty()) {
                failure = Failure(TrainingFailureKind::Internal, problem);
                return false;
            }
            last_output_ = stage_->Forward(FromBytes(*input));
            batch_ = std::make_unique<Batch>();
            batch_->labels = FromBytes(*targets);
            batch_->size = input->shape[0];
            step_ = TrainingStepInput{};
            step_.batch = batch_.get();
            step_.targets = &batch_->labels;
            step_.size = batch_->size;
        } else if (!step_.batch) {
            failure = Failure(TrainingFailureKind::Internal, "the loss came before the step's forward");
            return false;
        }
        const ModelStage::LossBackward result = stage_->LossAndBackward(last_output_, step_);
        loss = static_cast<double>(result.loss.ReadData<float>()[0]);
        if (!std::isfinite(loss)) {
            failure = Failure(TrainingFailureKind::Internal, "the loss is not a finite number");
            return false;
        }
        if (!WithinMemoryCap("a backward", failure)) return false;
        if (!IsFirst() && input_gradient) {
            std::string error;
            if (!ToBytes(result.input_gradient, *input_gradient, error)) {
                failure = Failure(TrainingFailureKind::Internal, error);
                return false;
            }
        }
    } catch (const std::exception& e) {
        failure = Failure(ClassifyTrainingFailure(e.what()), std::string("the loss and backward failed: ") + e.what());
        return false;
    }
    return true;
}

bool PipelineStageSession::Backward(const StageTensorBytes& output_gradient, StageTensorBytes* input_gradient,
                                    RoundFailure& failure) {
    if (const std::string problem = OutputGradientProblem(output_gradient.type, output_gradient.shape); !problem.empty()) {
        failure = Failure(TrainingFailureKind::Internal, problem);
        return false;
    }
    try {
        const Tensor gradient = stage_->Backward(FromBytes(output_gradient));
        if (!WithinMemoryCap("a backward", failure)) return false;
        if (!IsFirst() && input_gradient) {
            std::string error;
            if (!ToBytes(gradient, *input_gradient, error)) {
                failure = Failure(TrainingFailureKind::Internal, error);
                return false;
            }
        }
    } catch (const std::exception& e) {
        failure = Failure(ClassifyTrainingFailure(e.what()), std::string("the backward failed: ") + e.what());
        return false;
    }
    return true;
}

bool PipelineStageSession::Step(RoundFailure& failure) {
    if (!HoldsState(failure)) return false;
    try {
        stage_->Step();
    } catch (const std::exception& e) {
        failure = Failure(ClassifyTrainingFailure(e.what()), std::string("the optimizer step failed: ") + e.what());
        return false;
    }
    return WithinMemoryCap("an optimizer step", failure);
}

bool PipelineStageSession::SendState(const StageStateSink& sink, std::string& error) {
    if (RoundFailure failure; !HoldsState(failure)) {
        error = failure.text;
        return false;
    }
    // What the step kept for reuse makes room for the copies.
    FreeUnusedDeviceMemory();
    // The optimizer's size is known before any of the state is read; its
    // bytes come after the values.
    const auto values = [&](std::span<const float> tensor) {
        return sink.state({reinterpret_cast<const char*>(tensor.data()), tensor.size_bytes()});
    };
    const auto begin = [&](uint64_t optimizer_bytes) {
        return sink.begin(layout_.total_count * sizeof(float), optimizer_bytes) &&
               StreamModelState(stage_->Model(), layout_, true, values, error);
    };
    const bool sent = StreamOptimizerPayloadV2(stage_->StageOptimizer(), begin, sink.optimizer, error);
    FreeUnusedDeviceMemory();
    return sent;
}

StageLoad PipelineStageSession::LoadState(const StageStateSource& source, RoundFailure& failure) {
    if (source.state_bytes != layout_.total_count * sizeof(float)) {
        failure = Failure(TrainingFailureKind::Internal, "the state has " + std::to_string(source.state_bytes) + " bytes of values, the stage has " +
                                                             std::to_string(layout_.total_count * sizeof(float)));
        return StageLoad::Failed;
    }
    // Nothing of the run before stays: its rows, the step in flight and, first
    // of all, what the optimizer holds.
    holds_state_ = false;
    as_built_ = false;
    pending_.clear();
    batch_.reset();
    step_ = TrainingStepInput{};
    last_output_ = Tensor();
    bool over_cap = false;
    const auto take = [&](Tensor& tensor, std::string& error) {
        FreeUnusedDeviceMemory();  // the tensor this one's neighbour replaced
        KeepOnDevice(tensor);
        over_cap = !WithinMemoryCap("taking a tensor of its state", failure);
        if (over_cap) error = failure.text;
        return !over_cap;
    };
    const auto reader = [](HashedPart& part) { return [&part](char* to, size_t bytes) { return part.Read(to, bytes); }; };
    try {
        std::string error;
        Optimizer& optimizer = stage_->StageOptimizer();
        {
            OptimizerState empty;
            bool dropped = optimizer.ExportState(empty, error);
            empty.tensors.clear();
            empty.step_count = 0;
            if (!dropped || !optimizer.ImportState(empty, error)) {
                failure = Failure(TrainingFailureKind::Internal, "the optimizer's state cannot be replaced: " + error);
                return StageLoad::Failed;
            }
        }
        FreeUnusedDeviceMemory();
        HashedPart values(source, source.state_bytes);
        HashedPart optimizer_state(source, source.optimizer_bytes);
        const bool fits = LoadModelState(stage_->Model(), layout_, reader(values), take, error) &&
                          ReadOptimizerPayloadV2(source.optimizer_bytes, reader(optimizer_state), take, optimizer, error);
        if (over_cap) return StageLoad::Failed;
        if (!fits && error.empty()) return StageLoad::Stopped;
        // A state that does not fit may only be damaged: its hashes say.
        if (!values.ReadRest() || !optimizer_state.ReadRest()) return StageLoad::Stopped;
        if (!values.HasHash(source.state_sha256) || !optimizer_state.HasHash(source.optimizer_sha256)) {
            spdlog::error("Pipeline stage: the state arrived damaged: it does not have the hashes it was sent with");
            return StageLoad::Damaged;
        }
        if (!fits) {
            failure = Failure(TrainingFailureKind::Internal, "the state does not fit this stage: " + error);
            return StageLoad::Failed;
        }
    } catch (const std::exception& e) {
        failure = Failure(ClassifyTrainingFailure(e.what()), std::string("the state could not be loaded: ") + e.what());
        return StageLoad::Failed;
    }
    FreeUnusedDeviceMemory();
    holds_state_ = true;
    return StageLoad::Loaded;
}

}  // namespace cyxwiz
