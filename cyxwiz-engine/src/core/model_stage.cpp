#include "model_stage.h"

#include "dataset_batcher.h"
#include "model_cut_contract.h"
#include "optimizer_step.h"
#include "sequence_length_readers.h"
#include "training_parameter_contract.h"

#include "core/tensor_math_utils.h"

#include <arrayfire.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace cyxwiz {

namespace {

std::string LayerWords(const TrainingConfiguration& config, size_t i) {
    return "layer " + std::to_string(i) + " ('" + config.layers[i].name + "')";
}

std::string PieceWords(const StagePiece& piece) {
    return "piece " + std::to_string(piece.index) + " of " + std::to_string(piece.count);
}

void Refuse(const std::string& problem) {
    if (!problem.empty()) throw std::runtime_error(problem);
}

double HostScalar(const Tensor& value) { return static_cast<double>(value.ReadData<float>()[0]); }

}  // namespace

std::string ModelStage::StageProblem(const TrainingConfiguration& config, const ModelStageRange& range) {
    const size_t layers = config.layers.size();
    if (range.first_layer >= range.end_layer || range.end_layer > layers) {
        return "layers " + std::to_string(range.first_layer) + " to " + std::to_string(range.end_layer) +
               " are not a range of the model's " + std::to_string(layers) + " layers";
    }
    if (config.RunsOnGraphRuntime()) {
        return "the graph has merges or splits, a layer with several inputs, a source with named parts or several "
               "losses: only a plain layer stack can be cut into stages";
    }
    // The cuts this stage has: before its first layer and after its last.
    std::vector<size_t> cuts;
    if (range.first_layer > 0) cuts.push_back(range.first_layer);
    if (range.end_layer < layers) cuts.push_back(range.end_layer);
    if (cuts.empty()) return {};  // the whole model: nothing crosses a stage

    ModelCutContract contract;
    std::string error;
    if (!DescribeModelCuts(config, contract, error)) return error;
    for (const size_t cut : cuts) {
        const CutAnswer answer = MayCutBetweenMachines(contract, UnitsBeforeLayer(config, cut));
        if (answer.verdict != CutVerdict::No) continue;
        std::string why;
        for (const std::string& reason : answer.reasons) why += (why.empty() ? "" : "; ") + reason;
        return "the model cannot be cut before " + LayerWords(config, cut) + ": " + why;
    }
    // What a cut may need care for, and this version does not take care of.
    const auto reads = LayersReadingSequenceLengths(config);
    if (const auto reader = std::find(reads.begin(), reads.end(), true); reader != reads.end()) {
        return LayerWords(config, static_cast<size_t>(reader - reads.begin())) +
               " reads padded rows' lengths: a model with such layers cannot be cut into stages yet";
    }
    if (config.grad_clip_norm > 0.0f) {
        return "gradient clipping by global norm takes the gradients of every stage: it is not supported across "
               "stages yet";
    }
    if (training_contract::ClampGradientAccumulationSteps(config.grad_accum_steps) > 1) {
        return "gradient accumulation over " + std::to_string(config.grad_accum_steps) +
               " batches is not supported across stages yet: each stage steps after every batch";
    }
    if (config.weight_decay_exclude != "none") {
        return "weight decay exclusions ('" + config.weight_decay_exclude +
               "') are not supported across stages yet";
    }
    return {};
}

ModelStage::ModelStage(const TrainingConfiguration& config, const ModelStageRange& range, size_t pieces)
    : config_(config),
      range_(range),
      loss_weight_(RunLosses(config).front().weight),
      rows_per_piece_(cyxwiz::RowsPerPiece(static_cast<size_t>((std::max)(1, config.batch_size)), (std::max<size_t>)(1, pieces))) {}

std::unique_ptr<ModelStage> ModelStage::Build(const TrainingConfiguration& config, const ModelStageRange& range,
                                              std::string& error, const LabelPolicy* labels, size_t pieces) {
    error = StageProblem(config, range);
    if (!error.empty()) return nullptr;
    BuiltModel built = BuildSequentialFromConfig(config, labels, range);
    if (!built.ok()) {
        error = built.error_message;
        return nullptr;
    }
    std::unique_ptr<ModelStage> stage(new ModelStage(config, range, pieces));
    stage->model_ = std::make_unique<SequentialExecutableModel>(std::move(built.model));
    if (stage->IsLast()) stage->loss_ = std::move(built.loss);
    stage->optimizer_ = std::move(built.optimizer);
    stage->provenance_ = std::move(built.module_provenance);
    return stage;
}

size_t ModelStage::FirstModuleIndex() const {
    return model_->AsSequentialModel()->FirstModuleIndex();
}

Tensor ModelStage::RowsOf(const Tensor& batch, const StagePiece& piece) const {
    std::vector<size_t> shape = batch.Shape();
    const size_t rows = shape.empty() ? 0 : shape[0];
    const size_t first = (piece.index - 1) * rows_per_piece_;
    if (piece.index == 0 || first >= rows) throw std::runtime_error(PieceWords(piece) + " has no rows in a batch of " + std::to_string(rows));
    const size_t row_bytes = batch.NumBytes() / rows;
    shape[0] = (std::min)(rows_per_piece_, rows - first);
    return Tensor(shape, static_cast<const char*>(batch.ReadData()) + first * row_bytes, batch.GetDataType());
}

std::string ModelStage::ForwardProblem(const StagePiece& piece) const {
    if (unfinished_) return "a piece of this step failed: the step cannot go on";
    const StepInFlight& step = in_flight_;
    if (step.pieces > 0 && step.forwards == step.pieces) {
        return "the step's " + std::to_string(step.pieces) +
               " pieces have all run forward: their backwards and the optimizer step come first";
    }
    if (piece.index == 0 || piece.index > piece.count) return PieceWords(piece) + " is not a piece";
    if (step.pieces > 0 && piece.count != step.pieces) {
        return PieceWords(piece) + " came during a step of " + std::to_string(step.pieces) + " pieces";
    }
    if (piece.index != step.forwards + 1) {
        return PieceWords(piece) + " came for its forward; piece " + std::to_string(step.forwards + 1) + " is next";
    }
    if (IsLast() && step.forwards != step.backwards) {
        return PieceWords(piece) + " came before the loss and backward of piece " + std::to_string(step.forwards);
    }
    return {};
}

std::string ModelStage::BackwardProblem(const StagePiece& piece) const {
    if (unfinished_) return "a piece of this step failed: the step cannot go on";
    const StepInFlight& step = in_flight_;
    if (piece.index == 0 || piece.index > piece.count) return PieceWords(piece) + " is not a piece";
    if (step.pieces == 0) return piece.count == 1 ? std::string() : PieceWords(piece) + " came for its backward before its forward";
    if (piece.count != step.pieces) {
        return PieceWords(piece) + " came for its backward during a step of " + std::to_string(step.pieces) + " pieces";
    }
    if (piece.index != step.backwards + 1) {
        return PieceWords(piece) + " came for its backward; " +
               (step.backwards == step.pieces ? "every piece has had it"
                                              : "gradients are added in order, and piece " + std::to_string(step.backwards + 1) + " is next");
    }
    if (piece.index > step.forwards) return PieceWords(piece) + " came for its backward before its forward";
    return {};
}

void ModelStage::DropStepInFlight() {
    in_flight_ = {};
    unfinished_ = false;
    held_piece_ = 0;
    batch_ = nullptr;
    inputs_.clear();
    sums_.clear();
    counted_ = loss_sum_ = 0.0;
}

void ModelStage::BeginForward(const StagePiece& piece) {
    Refuse(ForwardProblem(piece));
    unfinished_ = true;
    in_flight_.pieces = piece.count;
}

Tensor ModelStage::RunKept(size_t index) {
    held_piece_ = 0;
    Tensor output;
    if (IsFirst()) {
        Batch rows;
        rows.data = RowsOf(batch_->data, {index, in_flight_.pieces});
        rows.size = rows.data.Shape()[0];
        output = ForwardRows(*model_, config_, rows);
    } else {
        output = model_->Forward(inputs_.at(index - in_flight_.backwards - 1));
    }
    held_piece_ = index;
    return output;
}

Tensor ModelStage::ForwardBatch(const Batch& batch, const StagePiece& piece) {
    if (!IsFirst()) throw std::runtime_error("only the first stage takes the batch; a later stage takes an activation");
    if (batch.HasSparseFeatures() || batch.HasFields())
        throw std::runtime_error("a batch with sparse features or named parts cannot be split into stages yet");
    if (piece.count == 1) {
        Refuse(ForwardProblem(piece));
        return ForwardRows(*model_, config_, batch);
    }
    if (piece.index > 1 && in_flight_.pieces > 0 && &batch != batch_)
        throw std::runtime_error(PieceWords(piece) + " is of another batch than the pieces before");
    BeginForward(piece);
    batch_ = &batch;
    Tensor output = RunKept(piece.index);
    in_flight_.forwards = piece.index;
    unfinished_ = false;
    return output;
}

Tensor ModelStage::Forward(Tensor input, const StagePiece& piece) {
    if (IsFirst()) throw std::runtime_error("the first stage takes the batch (ForwardBatch)");
    if (piece.count == 1) {
        Refuse(ForwardProblem(piece));
        return model_->Forward(input);
    }
    BeginForward(piece);
    Tensor output;
    if (IsLast()) {
        output = model_->Forward(input);
        held_piece_ = piece.index;
    } else {
        input.MoveToDevice();  // one copy: its modules share it
        inputs_.push_back(std::move(input));
        output = RunKept(piece.index);
    }
    in_flight_.forwards = piece.index;
    unfinished_ = false;
    return output;
}

Tensor ModelStage::Backward(const Tensor& output_gradient, const StagePiece& piece, double divisor) {
    if (IsLast()) throw std::runtime_error("the last stage's backward starts from its loss (LossAndBackward)");
    Refuse(BackwardProblem(piece));
    if (piece.IsLast() && !(std::isfinite(divisor) && static_cast<float>(divisor) > 0.0f)) {
        throw std::runtime_error("the divisor of the step's gradients (" + std::to_string(divisor) + ") is not a number above 0");
    }
    if (piece.count == 1) {
        if (divisor != 1.0) throw std::runtime_error("a step of one piece has the batch's gradient: its divisor is 1, not " + std::to_string(divisor));
        return model_->Backward(output_gradient);
    }
    unfinished_ = true;
    if (held_piece_ != piece.index) RunKept(piece.index);
    Tensor input_gradient = BackwardIntoSums(output_gradient, piece, divisor);
    unfinished_ = false;
    return input_gradient;
}

ModelStage::LossBackward ModelStage::LossAndBackward(const Tensor& predictions, const TrainingStepInput& step,
                                                     const StagePiece& piece) {
    if (!IsLast()) throw std::runtime_error("only the last stage owns the loss");
    Refuse(BackwardProblem(piece));
    LossBackward out;
    Tensor loss = StepLossForward(*loss_, predictions, step);
    if (loss_weight_ != 1.0f) loss = loss * loss_weight_;
    if (piece.count == 1) {
        out.input_gradient = model_->Backward(StepLossGradient(*loss_, predictions, step, loss_weight_));
        out.loss.sum = out.loss.batch_loss = HostScalar(loss);
        return out;
    }
    unfinished_ = true;
    // The weight after the loss: a Mean loss's denominator is its last forward's.
    const LossAggregationWeightValue weight = StepLossWeight(*loss_, step);
    const float counted = weight.device ? static_cast<float>(HostScalar(*weight.device)) : weight.host;
    const double value = HostScalar(loss);
    const bool counts = counted != 0.0f;  // the mean of nothing is no number
    out.loss.counted = counted;
    out.loss.sum = counts ? value * counted : 0.0;
    counted_ += out.loss.counted;
    loss_sum_ += out.loss.sum;
    if (piece.IsLast()) {
        // A batch that counts nothing ends as it does in one piece: with what the
        // loss says of it, and gradients of zero, which nothing divides.
        out.loss.divisor = loss_->GetReduction() == Reduction::Sum || counted_ == 0.0 ? 1.0 : counted_;
        out.loss.batch_loss = counted_ == 0.0 ? value : loss_sum_ / out.loss.divisor;
    }
    const Tensor gradient = counts ? StepLossGradient(*loss_, predictions, step, loss_weight_ * counted)
                                   : Tensor::Zeros(predictions.Shape());
    out.input_gradient = BackwardIntoSums(gradient, piece, out.loss.divisor);
    unfinished_ = false;
    return out;
}

Tensor ModelStage::BackwardIntoSums(const Tensor& output_gradient, const StagePiece& piece, double divisor) {
    size_t added = 0;
    Tensor input_gradient = model_->AsSequentialModel()->BackwardGivingGradients(
        output_gradient, [&](std::map<std::string, Tensor>&& gradients) {
            added += gradients.size();
            AddToSums(std::move(gradients), piece, static_cast<float>(divisor));
        });
    if (added != sums_.size()) {
        throw std::runtime_error(PieceWords(piece) + " gave " + std::to_string(added) + " gradients, the pieces before " +
                                 std::to_string(sums_.size()));
    }
    in_flight_.backwards = piece.index;
    if (!inputs_.empty()) inputs_.pop_front();
    return input_gradient;
}

void ModelStage::AddToSums(std::map<std::string, Tensor>&& gradients, const StagePiece& piece, float divisor) {
    for (auto& [name, gradient] : gradients) {
        if (piece.index == 1) {
            sums_.emplace(name, std::move(gradient));
            continue;
        }
        const auto sum = sums_.find(name);
        if (sum == sums_.end() || sum->second.Shape() != gradient.Shape()) {
            throw std::runtime_error(PieceWords(piece) + " gave a gradient of '" + name + "' that does not fit the pieces before");
        }
        af::array added = tensor_math_utils::ElementwiseArray(sum->second) + tensor_math_utils::ElementwiseArray(gradient);
        if (piece.IsLast() && divisor != 1.0f) added = added / divisor;
        added.eval();
        sum->second = tensor_math_utils::FromElementwiseArray(added, gradient.Shape());
        gradient = Tensor();
    }
    // The CPU's queue keeps the values it replaces until the work that reads them
    // has run; a graphics card has them back already.
    if (piece.index > 1 && af::getActiveBackend() == AF_BACKEND_CPU) af::sync();
}

void ModelStage::Step() {
    if (unfinished_ || in_flight_.backwards != in_flight_.pieces) {
        throw std::runtime_error("the optimizer step came after the backwards of " + std::to_string(in_flight_.backwards) +
                                 " of the step's " + std::to_string(in_flight_.pieces) + " pieces");
    }
    auto gradients = in_flight_.pieces > 0 ? std::move(sums_) : model_->GetGradients();
    DropStepInFlight();
    OptimizerStepSettings settings = OptimizerStepSettingsFor(config_);
    // As the trainer's step (TrainingExecutor::StepWith)
    if (config_.optimizer_type == gui::NodeType::Adam) settings.joint_adam = &joint_adam_;
    ApplyOptimizerStep(*model_, *optimizer_, gradients, settings);
}

}  // namespace cyxwiz
