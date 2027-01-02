#pragma once

// One stage of a model cut into consecutive stages (pipeline model
// parallelism): stage k holds the compiled layers [first, end) of a layer
// stack, takes the activation the stage before sent (the first stage: the
// batch), sends its output on, and on the way back takes the gradient of that
// output and sends the gradient of its input back. The last stage owns the
// loss. Each stage steps its own parameters with its own optimizer.
//
// Parameter names keep the whole model's module index ("layer<i>.<name>",
// SequentialModel::FirstModuleIndex), so the stages' states one after the
// other are the whole model's state, with its layout and hash
// (model_state_layout.h), and a checkpoint of the whole model holds them.
//
// The stage is built from the whole run's compiled TrainingConfiguration
// (BuildSequentialFromConfig with a ModelStageRange): its input shape is what
// the layer before the cut gives, worked out by the same builder.
//
// Not split in this version, each refused with why (StageProblem): a graph
// that runs on the graph runtime (merge / split ops, multi-input layers, a
// source with named parts, several losses); a cut that the model cut contract
// refuses (MayCutBetweenMachines: between a weight-tied output projection and
// its Embedding, for one); global-norm gradient clipping (it takes every stage's
// gradients). Nor, for the whole model as one stage too: layers that read padded
// rows' lengths; gradient accumulation over several batches; weight decay
// exclusions.
// A stage runs on ArrayFire (no fused Dense chains).
//
// A step's batch may come in pieces (StagePiece; how many: PiecesOfBatch), so
// that the stages work at the same time. A module keeps the values of its last
// forward only, so a stage holds those of one piece:
//  - the last stage trains a piece as soon as it comes: forward, loss, backward;
//  - an earlier stage keeps every piece's input (the first stage: the batch, on
//    the host) and runs a piece forward again before its backward, unless it was
//    the last one run.
// Each layer's gradients go into the step's sums right after its backward and the
// layer lets them go (SequentialModel::BackwardGivingGradients), always in the
// pieces' order, so the result does not depend on how forwards and backwards
// alternate. The last stage's gradient of a piece is that of the sum of its
// losses; the last piece's backward divides the sums by what the whole batch
// counts, in the same expression as its add, so there is never a second set of
// gradients. Then one optimizer step. One piece goes the way of a model that is
// trained whole: no sums, no division.

#include "compute_path_part.h"
#include "executable_model.h"
#include "graph_compiler.h"
#include "model_builder.h"
#include "training_pass.h"

#include <cyxwiz/loss.h>
#include <cyxwiz/optimizer.h>
#include <cyxwiz/tensor.h>

#include <cstddef>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace cyxwiz {

struct Batch;
struct LabelPolicy;

// One piece of a step's batch: some of its rows. 1 of 1 is the whole batch.
struct StagePiece {
    size_t index = 1;  // 1, 2, ...
    size_t count = 1;  // the step's pieces

    bool IsLast() const { return index == count; }
};

// What the last stage tells of a piece's loss, the loss node's weight in it.
struct StageLoss {
    double sum = 0.0;      // the piece's loss times `counted`
    double counted = 1.0;  // what the piece counts: its rows, its counted tokens, its class weights
                           // together (StepLossWeight); 1 for a loss that is a sum, and for one piece
    // With the step's last piece:
    double batch_loss = 0.0;  // the whole batch's
    double divisor = 1.0;     // what every stage divides its summed gradients by: all that is
                              // counted; 1 for a loss that is a sum, and for one piece
};

class ModelStage {
public:
    // Why stage `range` of `config` cannot be built; empty when it can.
    static std::string StageProblem(const TrainingConfiguration& config, const ModelStageRange& range);

    // Stage `range` of `config`: null, with why in `error`, when StageProblem
    // refuses it or the builder fails. `labels`: the run's label policy (the
    // last stage's loss takes its class weights, BuildLossFromConfig). `pieces`:
    // what a batch is cut by (PiecesOfBatch says whether the model allows it).
    static std::unique_ptr<ModelStage> Build(const TrainingConfiguration& config, const ModelStageRange& range,
                                             std::string& error, const LabelPolicy* labels = nullptr,
                                             size_t pieces = 1);

    ModelStage(const ModelStage&) = delete;
    ModelStage& operator=(const ModelStage&) = delete;

    const ModelStageRange& Range() const { return range_; }
    bool IsFirst() const { return range_.first_layer == 0; }
    bool IsLast() const { return range_.end_layer == config_.layers.size(); }
    // One sample's shape as the stage takes it and as it gives it (the
    // compiled shapes of its first layer's input and its last layer's output)
    const std::vector<size_t>& InputShape() const { return config_.layers[range_.first_layer].input_shape; }
    const std::vector<size_t>& OutputShape() const { return config_.layers[range_.end_layer - 1].output_shape; }
    // The whole model's index of the stage's first module
    size_t FirstModuleIndex() const;

    IExecutableModel& Model() { return *model_; }
    Optimizer& StageOptimizer() { return *optimizer_; }
    const std::vector<BuiltModuleProvenance>& Provenance() const { return provenance_; }

    // The rows of every piece but a batch's last; the run's batch size with one piece
    size_t RowsPerPiece() const { return rows_per_piece_; }
    // The pieces of a batch of `rows` rows: fewer when it is shorter than the run's
    size_t PiecesOf(size_t rows) const { return (rows + rows_per_piece_ - 1) / rows_per_piece_; }
    // A piece's rows of a host tensor that holds the batch's, batch first
    Tensor RowsOf(const Tensor& batch, const StagePiece& piece) const;

    // A step in several pieces that has begun and has not stepped its optimizer
    struct StepInFlight {
        size_t pieces = 0;  // 0: none, as always with one piece
        size_t forwards = 0, backwards = 0;
    };
    const StepInFlight& InFlight() const { return in_flight_; }
    // Why this piece's forward, or its backward, cannot run now; empty when it
    // can. Forwards come in order and so do backwards; the last stage trains a
    // piece before it takes the next. The calls below throw the same words.
    std::string ForwardProblem(const StagePiece& piece) const;
    std::string BackwardProblem(const StagePiece& piece) const;
    // Lets go of the step in flight: its pieces and what they added up.
    void DropStepInFlight();

    // The first stage's forward of a batch's piece, its rows laid out as the
    // whole model takes them (ForwardRows: image rows in the spatial layout). A
    // batch with sparse features or named parts is refused. With several pieces
    // it is the same `batch` for each, and it must live until the last backward.
    Tensor ForwardBatch(const Batch& batch, const StagePiece& piece = {});
    // A later stage's forward of the activation the stage before sent.
    Tensor Forward(Tensor input, const StagePiece& piece = {});
    // Not the last stage: the backward from the gradient of this stage's
    // output for the piece (sent by the stage after). Returns the gradient of the
    // stage's input; the first stage's is not needed (the model computes it
    // anyway). `divisor`: StageLoss::divisor, read with the last piece.
    Tensor Backward(const Tensor& output_gradient, const StagePiece& piece = {}, double divisor = 1.0);

    // The last stage's loss on `predictions` (its last forward's output) and the
    // targets of `step`, the piece's rows only, and its backward, as the trainer
    // takes them (StepLossForward, StepLossGradient), both times the loss node's
    // weight. `input_gradient` goes to the stage before. A piece that counts
    // nothing (every label ignored) adds zeros, whatever its loss says.
    struct LossBackward {
        StageLoss loss;
        Tensor input_gradient;
    };
    LossBackward LossAndBackward(const Tensor& predictions, const TrainingStepInput& step,
                                 const StagePiece& piece = {});

    // The optimizer step of the stage's parameters from the last backward's
    // gradients, or from the sums of the step's pieces, as the trainer steps a
    // window of one batch (ApplyOptimizerStep with the run's penalty; a plain
    // Adam through the joint route while the device's provider takes it).
    void Step();

private:
    ModelStage(const TrainingConfiguration& config, const ModelStageRange& range, size_t pieces);
    void BeginForward(const StagePiece& piece);
    // The piece's forward, from the input the stage keeps
    Tensor RunKept(size_t index);
    // The model's backward, each layer's gradients into the sums
    Tensor BackwardIntoSums(const Tensor& output_gradient, const StagePiece& piece, double divisor);
    void AddToSums(std::map<std::string, Tensor>&& gradients, const StagePiece& piece, float divisor);

    TrainingConfiguration config_;
    ModelStageRange range_;
    std::unique_ptr<IExecutableModel> model_;
    std::unique_ptr<Loss> loss_;  // the last stage's only
    float loss_weight_ = 1.0f;
    std::unique_ptr<Optimizer> optimizer_;
    std::vector<BuiltModuleProvenance> provenance_;
    AdamRoute joint_adam_;

    size_t rows_per_piece_ = 1;
    StepInFlight in_flight_;
    // A piece's forward or backward began and did not end: what it left cannot go on
    bool unfinished_ = false;
    size_t held_piece_ = 0;  // the piece whose values the modules hold
    const Batch* batch_ = nullptr;  // the first stage's
    std::deque<Tensor> inputs_;  // a stage in the middle: of the pieces without their backward
    std::map<std::string, Tensor> sums_;  // the step's gradients so far
    double counted_ = 0.0, loss_sum_ = 0.0;  // the last stage's, of the step so far
};

}  // namespace cyxwiz
