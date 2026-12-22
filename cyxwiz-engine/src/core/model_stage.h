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
// source with named parts, several losses); a cut between a weight-tied
// output projection and its Embedding; layers that read padded rows'
// lengths; global-norm gradient clipping (it takes every stage's gradients);
// gradient accumulation over several batches; weight decay exclusions.
// A stage runs on ArrayFire (no fused Dense chains), one micro-batch at a
// time (each module keeps its last input for its backward).

#include "compute_path_part.h"
#include "executable_model.h"
#include "graph_compiler.h"
#include "model_builder.h"
#include "training_pass.h"

#include <cyxwiz/loss.h>
#include <cyxwiz/optimizer.h>
#include <cyxwiz/tensor.h>

#include <memory>
#include <string>
#include <vector>

namespace cyxwiz {

struct Batch;
struct LabelPolicy;

class ModelStage {
public:
    // Why stage `range` of `config` cannot be built; empty when it can.
    static std::string StageProblem(const TrainingConfiguration& config, const ModelStageRange& range);

    // Stage `range` of `config`: null, with why in `error`, when StageProblem
    // refuses it or the builder fails. `labels`: the run's label policy (the
    // last stage's loss takes its class weights, BuildLossFromConfig).
    static std::unique_ptr<ModelStage> Build(const TrainingConfiguration& config, const ModelStageRange& range,
                                             std::string& error, const LabelPolicy* labels = nullptr);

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

    // The first stage's forward of a batch, its rows laid out as the whole
    // model takes them (ForwardRows: image rows in the spatial layout). A
    // batch with sparse features or named parts is refused.
    Tensor ForwardBatch(const Batch& batch);
    // A later stage's forward of the activation the stage before sent.
    Tensor Forward(const Tensor& input);
    // Not the last stage: the backward from the gradient of this stage's last
    // output (sent by the stage after). Returns the gradient of the stage's
    // input; the first stage's is not needed (the model computes it anyway).
    Tensor Backward(const Tensor& output_gradient);

    // The last stage's loss on `predictions` (its last forward's output) and
    // `step`'s targets, and its backward, as the trainer takes them
    // (StepLossForward, StepLossGradient): the batch's loss on the device and
    // the gradient of the stage's input, to send to the stage before.
    struct LossBackward {
        Tensor loss;
        Tensor input_gradient;
    };
    LossBackward LossAndBackward(const Tensor& predictions, const TrainingStepInput& step);
    // The last stage's loss, built from the run's configuration
    Loss& StageLoss();

    // The optimizer step of the stage's parameters from the last backward's
    // gradients, as the trainer steps a window of one batch (ApplyOptimizerStep
    // with the run's penalty; a plain Adam through the joint route while the
    // device's provider takes it).
    void Step();
    // From here on each tensor is stepped on its own: the joint route writes
    // every new tensor beside every old one, three times the parameters more
    // at once, and leaves the same values. `why`: for the log.
    void StepPerTensor(std::string why) { joint_adam_ = {false, std::move(why)}; }

private:
    ModelStage(const TrainingConfiguration& config, const ModelStageRange& range);

    TrainingConfiguration config_;
    ModelStageRange range_;
    std::unique_ptr<IExecutableModel> model_;
    std::unique_ptr<Loss> loss_;  // the last stage's only
    std::unique_ptr<Optimizer> optimizer_;
    std::vector<BuiltModuleProvenance> provenance_;
    AdamRoute joint_adam_;
};

}  // namespace cyxwiz
