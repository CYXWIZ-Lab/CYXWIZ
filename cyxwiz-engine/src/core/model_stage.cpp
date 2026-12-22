#include "model_stage.h"

#include "dataset_batcher.h"
#include "optimizer_step.h"
#include "sequence_length_readers.h"
#include "training_parameter_contract.h"

#include <algorithm>
#include <optional>
#include <stdexcept>
#include <utility>

namespace cyxwiz {

namespace {

// A TimeDistributed layer that shares the nearest Embedding's table
// (the builder's TiedOutputProjectionModule).
bool TiesEmbedding(const CompiledLayer& layer) {
    if (layer.type != gui::NodeType::TimeDistributed) return false;
    const auto tie = layer.parameters.find("tie_embedding");
    return tie != layer.parameters.end() && (tie->second == "true" || tie->second == "1" || tie->second == "True");
}

std::string LayerWords(const TrainingConfiguration& config, size_t i) {
    return "layer " + std::to_string(i) + " ('" + config.layers[i].name + "')";
}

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
    for (size_t j = 0; j < layers; ++j) {
        if (!TiesEmbedding(config.layers[j])) continue;
        std::optional<size_t> embedding;
        for (size_t e = j; e-- > 0 && !embedding;)
            if (config.layers[e].type == gui::NodeType::Embedding) embedding = e;
        if (!embedding) continue;  // the builder refuses it itself
        for (const size_t cut : cuts) {
            if (*embedding < cut && cut <= j) {
                return LayerWords(config, j) + " shares the Embedding table of " + LayerWords(config, *embedding) +
                       ": a cut between a tied output projection and its Embedding is not supported";
            }
        }
    }
    if (cuts.empty()) return {};  // the whole model: nothing crosses a stage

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

ModelStage::ModelStage(const TrainingConfiguration& config, const ModelStageRange& range)
    : config_(config), range_(range) {}

std::unique_ptr<ModelStage> ModelStage::Build(const TrainingConfiguration& config, const ModelStageRange& range,
                                              std::string& error, const LabelPolicy* labels) {
    error = StageProblem(config, range);
    if (!error.empty()) return nullptr;
    BuiltModel built = BuildSequentialFromConfig(config, labels, range);
    if (!built.ok()) {
        error = built.error_message;
        return nullptr;
    }
    std::unique_ptr<ModelStage> stage(new ModelStage(config, range));
    stage->model_ = std::make_unique<SequentialExecutableModel>(std::move(built.model));
    if (stage->IsLast()) stage->loss_ = std::move(built.loss);
    stage->optimizer_ = std::move(built.optimizer);
    stage->provenance_ = std::move(built.module_provenance);
    return stage;
}

size_t ModelStage::FirstModuleIndex() const {
    return model_->AsSequentialModel()->FirstModuleIndex();
}

Tensor ModelStage::ForwardBatch(const Batch& batch) {
    if (!IsFirst()) throw std::runtime_error("only the first stage takes the batch; a later stage takes an activation");
    if (batch.HasSparseFeatures() || batch.HasFields())
        throw std::runtime_error("a batch with sparse features or named parts cannot be split into stages yet");
    return ForwardRows(*model_, config_, batch);
}

Tensor ModelStage::Forward(const Tensor& input) {
    if (IsFirst()) throw std::runtime_error("the first stage takes the batch (ForwardBatch)");
    return model_->Forward(input);
}

Tensor ModelStage::Backward(const Tensor& output_gradient) {
    if (IsLast()) throw std::runtime_error("the last stage's backward starts from its loss (LossAndBackward)");
    return model_->Backward(output_gradient);
}

ModelStage::LossBackward ModelStage::LossAndBackward(const Tensor& predictions, const TrainingStepInput& step) {
    if (!IsLast()) throw std::runtime_error("only the last stage owns the loss");
    LossBackward out;
    out.loss = StepLossForward(*loss_, predictions, step);
    out.input_gradient = model_->Backward(StepLossGradient(*loss_, predictions, step, 1.0f));
    return out;
}

Loss& ModelStage::StageLoss() {
    if (!loss_) throw std::runtime_error("only the last stage owns the loss");
    return *loss_;
}

void ModelStage::Step() {
    auto gradients = model_->GetGradients();
    OptimizerStepSettings settings = OptimizerStepSettingsFor(config_);
    // As the trainer's step (TrainingExecutor::StepWith)
    if (config_.optimizer_type == gui::NodeType::Adam) settings.joint_adam = &joint_adam_;
    ApplyOptimizerStep(*model_, *optimizer_, gradients, settings);
}

}  // namespace cyxwiz
