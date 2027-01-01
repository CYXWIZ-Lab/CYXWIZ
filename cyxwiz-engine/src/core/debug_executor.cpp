#include "debug_executor.h"
#include "debug_numerics.h"
#include "error_codes.h"
#include "loss_node_types.h"
#include "model_builder.h"
#include "spatial_batch_layout.h"
#include "spatial_sequential_head.h"
#include "synthetic_batch.h"
#include "training_pass.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <cmath>
#include <exception>
#include <limits>
#include <string>
#include <utility>

namespace cyxwiz {

const char* ShapeMismatchKindName(ShapeMismatchKind kind) {
    switch (kind) {
        case ShapeMismatchKind::None:           return "none";
        case ShapeMismatchKind::Input:          return "input";
        case ShapeMismatchKind::Output:         return "output";
        case ShapeMismatchKind::InputAndOutput: return "input_and_output";
    }
    return "none";
}

namespace {

const char* StageName(DebugStage s) {
    switch (s) {
        case DebugStage::NotRun:        return "NotRun";
        case DebugStage::BuildModel:    return "BuildModel";
        case DebugStage::Forward:       return "Forward";
        case DebugStage::Loss:          return "Loss";
        case DebugStage::Backward:      return "Backward";
        case DebugStage::OptimizerStep: return "OptimizerStep";
        case DebugStage::Complete:      return "Complete";
    }
    return "?";
}

// L2 norm at the bounded Local Debug reporting boundary. The elementwise
// square and reduction stay on the selected Tensor backend; only the scalar
// reduction result crosses to the host.
float L2Norm(const Tensor& t) {
    if (t.GetDataType() != DataType::Float32) return 0.0f;
    Tensor sum_of_squares = (t * t).Sum();
    if (sum_of_squares.NumElements() != 1 ||
        sum_of_squares.GetDataType() != DataType::Float32) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    const float value = sum_of_squares.ReadData<float>()[0];
    if (!std::isfinite(value)) {
        return value;
    }
    return std::sqrt(std::max(0.0f, value));
}

float RelativeNorm(float numerator, float denominator) {
    if (!std::isfinite(numerator) || !std::isfinite(denominator)) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    return numerator /
        std::max(std::abs(denominator), kDebugNormDenominatorFloor);
}

bool ShapesMatchForTrace(const std::vector<size_t>& predicted,
                         const std::vector<size_t>& actual) {
    if (predicted.empty()) {
        return false;
    }
    if (actual == predicted) {
        return true;
    }

    // CompiledLayer::output_shape is per-sample, while DebugExecutor runs a
    // batch. Runtime tensors carry the batch axis first (tabular, sequence:
    // predicted [512,96] vs actual [1,512,96]) or last (spatial [H,W,C,N]:
    // predicted [64,64,3] vs actual [64,64,3,1]).
    if (actual.size() == predicted.size() + 1) {
        return std::equal(predicted.begin(), predicted.end(), actual.begin() + 1) ||
               std::equal(predicted.begin(), predicted.end(), actual.begin());
    }

    return false;
}

const BuiltModuleProvenance* FindModuleProvenance(
    const std::vector<BuiltModuleProvenance>& provenance,
    size_t module_index) {
    for (const auto& entry : provenance) {
        if (entry.module_index && *entry.module_index == module_index) {
            return &entry;
        }
    }
    return nullptr;
}

// The trained tensors; state the module keeps beside them (BatchNorm's
// running statistics) is counted apart.
struct ModuleParameterSummary {
    size_t tensor_count = 0;
    size_t element_count = 0;
    size_t state_tensor_count = 0;
    size_t state_element_count = 0;
    bool available = false;
    bool overflow = false;
};

ModuleParameterSummary SummarizeModuleParameters(Module* module) {
    ModuleParameterSummary summary;
    if (!module) {
        return summary;
    }

    try {
        const auto parameters = module->GetParameters();
        const auto state = module->GetStateNames();
        summary.available = true;
        for (const auto& [name, tensor] : parameters) {
            const size_t count = tensor.NumElements();
            if (std::find(state.begin(), state.end(), name) != state.end()) {
                ++summary.state_tensor_count;
                summary.state_element_count += count;
                continue;
            }
            ++summary.tensor_count;
            if (count > std::numeric_limits<size_t>::max() -
                            summary.element_count) {
                summary.element_count = std::numeric_limits<size_t>::max();
                summary.overflow = true;
                break;
            }
            summary.element_count += count;
        }
    } catch (...) {
        // Parameter summaries are bounded debugger metadata. Failure to inspect
        // them must not change whether a correctly built model can execute.
        summary = {};
    }
    return summary;
}

// The node feeding a layer's first input in the compiled graph: in a branched
// graph that can be an Add or a Split, not the layer run before it.
const CompiledGraphNode* FeedingNode(const CompiledGraphPlan& plan, int node_id) {
    if (!plan.available) return nullptr;
    const auto node = std::find_if(plan.nodes.begin(), plan.nodes.end(),
                                   [&](const CompiledGraphNode& n) { return n.node_id == node_id; });
    if (node == plan.nodes.end() || node->input_pin_ids.empty()) return nullptr;
    for (const auto& edge : plan.edges) {
        if (edge.to_node_id != node_id || edge.to_pin_id != node->input_pin_ids.front()) continue;
        for (const auto& from : plan.nodes)
            if (from.node_id == edge.from_node_id) return &from;
    }
    return nullptr;
}

DebugGraphTraceStep BuildModelConstructionTraceStep(
    const BuiltModuleProvenance& provenance,
    IExecutableModel* model) {
    DebugGraphTraceStep step;
    step.node_id = provenance.node_id;
    step.node_name = !provenance.node_name.empty()
        ? provenance.node_name
        : (!provenance.module_name.empty()
            ? provenance.module_name
            : "Compiled layer " +
                std::to_string(provenance.compiled_layer_index));
    step.node_type = std::to_string(static_cast<int>(provenance.node_type));
    step.phase = "BuildModel";
    step.role = provenance.created()
        ? DebugTraceRole::CompileArtifact
        : DebugTraceRole::Warning;
    step.input_shape = provenance.input_shape;
    step.output_shape = provenance.output_shape;
    step.dtype = "model";
    step.backend = "not_observed";
    step.status = provenance.created() ? "ok" : "skipped";
    step.payload["trace_producer"] = "DebugExecutor";
    step.payload["diagnostic_phase"] = "local_debug_build_model";
    step.payload["component"] = "ModelBuilder";
    step.payload["source_file"] =
        "cyxwiz-engine/src/core/model_builder.cpp";
    step.payload["source_symbol"] =
        "cyxwiz::BuildExecutableFromConfig";
    step.payload["compiled_layer_index"] =
        provenance.compiled_layer_index;
    step.payload["module_created"] = provenance.created();
    step.payload["module_name"] = provenance.module_name;
    step.payload["configured_parameters"] =
        provenance.configured_parameters;

    if (provenance.module_index) {
        const size_t module_index = *provenance.module_index;
        step.payload["module_index"] = module_index;
        const ModuleParameterSummary parameters = SummarizeModuleParameters(
            model ? model->LayerModule(module_index) : nullptr);
        step.payload["parameter_summary_available"] = parameters.available;
        step.payload["parameter_tensor_count"] = parameters.tensor_count;
        step.payload["parameter_numel"] = parameters.element_count;
        step.payload["parameter_numel_overflow"] = parameters.overflow;
        step.payload["state_tensor_count"] = parameters.state_tensor_count;
        step.payload["state_numel"] = parameters.state_element_count;
    } else {
        step.payload["module_index"] = nullptr;
        step.payload["parameter_summary_available"] = false;
        step.warnings.push_back(
            "Compiled layer did not create a SequentialModel module.");
    }
    return step;
}

} // namespace

DebugExecutor::DebugExecutor(TrainingConfiguration config)
    : config_(std::move(config)) {}

DebugExecutor::~DebugExecutor() = default;

void DebugExecutor::SetInputSample(Tensor features, Tensor labels, std::string description,
                                   std::shared_ptr<const LabelPolicy> label_policy) {
    named_sample_.reset();
    input_features_ = std::move(features);
    input_labels_ = std::move(labels);
    input_description_ = std::move(description);
    label_policy_ = std::move(label_policy);
}

void DebugExecutor::SetNamedSample(std::shared_ptr<const Batch> batch, std::string description) {
    named_sample_ = std::move(batch);
    input_description_ = std::move(description);
    label_policy_.reset();
}

void DebugExecutor::SetLayerCapture(LayerCaptureOptions options) {
    capture_options_ = options;
}

DebugResult DebugExecutor::Run() {
    DebugResult result;
    result.timestamp = std::chrono::steady_clock::now();
    result.reached = DebugStage::NotRun;

    try {
        // ---- Stage: BuildModel --------------------------------------------
        result.reached = DebugStage::BuildModel;
        if (LossComparesRows(config_.loss_type) && input_description_.empty() && !named_sample_) {
            result.failure_summary = "Gradient check unavailable. This loss requires real rows from one split.";
            result.issues.push_back({IssueLevel::Warning, config_.loss_node_id, config_.GetLossName(),
                                     result.failure_summary, errors::Runtime::UnsupportedNode});
            return result;
        }
        // Never substitute a synthetic single tensor for a named batch.
        if (config_.HasFields() && (!named_sample_ || !named_sample_->HasFields())) {
            result.failure_summary = kMissingDebugFields;
            result.issues.push_back({IssueLevel::Error, -1, "", result.failure_summary,
                                     errors::Training::ModelBuildFailed});
            return result;
        }
        // A graph with several losses (TOFIX251 251.15) steps in training.
        if (std::string refusal = OneLossFeatureRefusal(config_, "Local Debug"); !refusal.empty()) {
            result.failure_summary = std::move(refusal);
            result.issues.push_back({IssueLevel::Error, -1, "", result.failure_summary,
                                     errors::Training::ModelBuildFailed});
            return result;
        }
        spdlog::info("DebugExecutor: building model from config ({} layers)",
                     config_.layers.size());
        // The model training runs: a graph with branches (skips into Add,
        // Concatenate, Split, multi-input layers) runs by its graph plan. Its
        // loss takes the class weights of the sample's label policy, as the
        // run's does (L9: the debug step was unweighted on a balanced graph).
        auto built = BuildExecutableFromConfig(config_, label_policy_.get());
        result.model_build_traces.reserve(built.module_provenance.size());
        for (const auto& provenance : built.module_provenance) {
            result.model_build_traces.push_back(
                BuildModelConstructionTraceStep(
                    provenance, built.model.get()));
        }
        if (!built.ok()) {
            result.failure_summary = built.error_message.empty()
                ? "Model build failed (no layers produced or invalid config)"
                : built.error_message;
            result.issues.push_back({IssueLevel::Error, -1, "",
                                     result.failure_summary,
                                     errors::Training::ModelBuildFailed});
            return result;
        }
        model_     = std::move(built.model);
        loss_      = std::move(built.loss);
        optimizer_ = std::move(built.optimizer);
        model_->SetTraining(true);
        const auto module_provenance = std::move(built.module_provenance);
        std::shared_ptr<LayerCapture> capture;
        if (capture_options_) {
            LayerCaptureOptions options = *capture_options_;
            options.images_batch_first = !UsesSpatialSequentialInput(config_);  // TOFIX207
            options.input_channels = config_.image_channels;
            capture = std::make_shared<LayerCapture>(options, module_provenance);
            result.layer_capture = capture;
        }

        // ---- Synthetic batch ----------------------------------------------
        SyntheticBatch batch;
        TrainingStepInput step;
        Tensor target_storage;
        const bool own_answer = !config_.HasFields() && AnswerShapeOf(config_, 0) != AnswerShape::None;
        if (config_.HasFields()) {
            step = TrainingPassBatches::SampleStep(*named_sample_, config_, target_storage);
            result.input_description = input_description_;
        } else if (!input_description_.empty()) {
            // Batchers hand out batch-first rows; a spatial model takes them
            // through the same conversion training's Forward makes.
            batch.features = UsesSpatialSequentialInput(config_) && !own_answer
                                 ? SpatialBatchFromRows(input_features_, config_.input_shape)
                                 : input_features_;
            batch.labels = input_labels_;
            result.input_description = input_description_;
        } else {
            batch = MakeSyntheticBatch(config_, /*seed=*/1337);
            result.input_description = "a synthetic sample (seed 1337)";
        }
        Batch rows;
        if (!config_.HasFields()) {
            rows.data = std::move(batch.features);
            rows.labels = std::move(batch.labels);
            rows.size = rows.labels.Shape().empty() ? 1 : rows.labels.Shape().front();
            step.batch = &rows;
            step.targets = &rows.labels;
            step.size = rows.size;
            step.last = true;
        }
        if (own_answer) {
            rows.size = rows.data.Shape().front();
            step = TrainingPassBatches::SampleStep(rows, config_, target_storage);
        }

        // ---- Stage: Forward (per-layer shape capture) ---------------------
        result.reached = DebugStage::Forward;
        bool found_shape_mismatch = false;
        const BuiltModuleProvenance* previous_provenance = nullptr;

        // Each layer is recorded as it finishes (a throw keeps the layers
        // before it), in run order.
        model_->SetLayerForwardObserver([&](size_t i, const Tensor& input, const Tensor& output,
                                            float forward_ms) {
            Module* m = model_->LayerModule(i);
            LayerTrace trace;
            trace.module_index = i;
            trace.module_name = m ? m->GetName() : std::string();
            trace.name = trace.module_name;
            const auto* provenance = FindModuleProvenance(
                module_provenance, i);
            if (provenance) {
                trace.compiled_layer_index =
                    provenance->compiled_layer_index;
                trace.type = provenance->node_type;
                trace.node_id = provenance->node_id;
                trace.name = provenance->node_name.empty()
                    ? trace.module_name
                    : provenance->node_name;
                trace.predicted_input_shape = provenance->input_shape;
                trace.predicted_shape = provenance->output_shape;
            }
            if (const CompiledGraphNode* feeder = provenance
                    ? FeedingNode(config_.graph_plan, provenance->node_id)
                    : nullptr) {
                trace.upstream_node_id = feeder->node_id;
                trace.upstream_node_name = feeder->name;
            } else if (previous_provenance) {
                trace.upstream_node_id = previous_provenance->node_id;
                trace.upstream_node_name = previous_provenance->node_name;
            }

            trace.actual_input_shape = input.Shape();
            trace.input_shape_matches = ShapesMatchForTrace(
                trace.predicted_input_shape, trace.actual_input_shape);
            trace.forward_ms = forward_ms;

            trace.actual_shape = output.Shape();
            trace.shape_matches =
                ShapesMatchForTrace(trace.predicted_shape, trace.actual_shape);

            const bool input_mismatch =
                !trace.predicted_input_shape.empty() &&
                !trace.input_shape_matches;
            const bool output_mismatch = !trace.predicted_shape.empty() &&
                !trace.shape_matches;
            if (input_mismatch && output_mismatch) {
                trace.shape_mismatch = ShapeMismatchKind::InputAndOutput;
            } else if (input_mismatch) {
                trace.shape_mismatch = ShapeMismatchKind::Input;
            } else if (output_mismatch) {
                trace.shape_mismatch = ShapeMismatchKind::Output;
            }
            if (trace.has_shape_mismatch() && !found_shape_mismatch) {
                trace.is_first_shape_mismatch = true;
                found_shape_mismatch = true;
            }

            trace.numerics = ScanDebugTensorNumerics(output, trace.type);
            trace.has_nan = trace.numerics.nan_count > 0;
            trace.has_inf = trace.numerics.inf_count > 0;
            if (trace.has_nan) {
                result.issues.push_back({IssueLevel::Error,
                                         trace.node_id, trace.name,
                                         "Forward output contains NaN",
                                         errors::Training::TrainingExecutionFailed});
            } else if (trace.has_inf) {
                result.issues.push_back({IssueLevel::Error,
                                         trace.node_id, trace.name,
                                         "Forward output contains Inf",
                                         errors::Training::TrainingExecutionFailed});
            }

            result.layer_traces.push_back(std::move(trace));
            previous_provenance = provenance;
        });
        struct ObserverReset {
            IExecutableModel& model;
            ~ObserverReset() { model.SetLayerForwardObserver(nullptr); }
        } observer_reset{*model_};  // the observer refers to this frame
        auto fstart = std::chrono::steady_clock::now();
        auto forward = [&] {
            return config_.HasFields() || own_answer ? ForwardStep(*model_, config_, step) : model_->Forward(rows.data);
        };
        Tensor current = capture ? capture->ObserveForward(*model_, forward) : forward();
        auto fend = std::chrono::steady_clock::now();
        result.forward_total_ms =
            std::chrono::duration<float, std::milli>(fend - fstart).count();

        // ---- Stage: Loss --------------------------------------------------
        // One training step on the batch (TOFIX242 2.3e, training_pass.h):
        // the loss weighed and summed as a training pass does, the backward
        // and the optimizer step a training run takes on one batch.
        result.reached = DebugStage::Loss;
        result.loss_prediction_shape = current.Shape();
        TrainingPassBatches::ResolveSampleTarget(*model_, config_, step, target_storage);
        spdlog::info("DebugExecutor: {} items[{}] targets[{}]", result.input_description,
                     step.size, step.targets->NumElements());
        result.loss_target_shape = step.targets->Shape();
        result.loss_target_compatibility = CheckDebugPredictionTargetShapes(
            result.loss_prediction_shape,
            result.loss_target_shape,
            config_.loss_type);
        const Tensor loss_tensor = StepLossForward(*loss_, current, step);
        result.loss_batch = InspectDebugLossBatch(config_.loss_type, *step.targets);
        const bool informative = result.loss_batch.unavailable.empty();
        if (result.loss_batch.rows) {
            result.input_description += " · " + std::to_string(result.loss_batch.events) + " events";
            if (!informative) {
                const std::string reason = "Gradient check unavailable. " + result.loss_batch.unavailable;
                result.input_description += ". " + reason;
                result.issues.push_back({IssueLevel::Info, config_.loss_node_id, config_.GetLossName(), reason, ""});
            }
        }
        MetricAccumulator loss_sum;
        const LossAggregationWeightValue loss_weight = StepLossWeight(*loss_, step);
        loss_sum.AddLoss(loss_tensor, loss_weight.device, loss_weight.host);
        const MetricAccumulator::Totals loss_read =
            loss_sum.Read("DebugExecutor::ReadLoss", "DebugExecutor::ReadLossCounts");
        // Times the loss node's Weight, as a training run reports and steps it.
        const float loss_node_weight = RunLosses(config_).front().weight;
        result.loss_value = loss_node_weight * static_cast<float>(loss_read.Loss(loss_->GetReduction()));
        result.loss_finite = loss_read.finite && std::isfinite(result.loss_value);
        if (!result.loss_finite) {
            result.failure_summary = "Loss is not finite";
            result.issues.push_back({IssueLevel::Error, -1, "",
                                     "Loss is not finite (value=" +
                                     std::to_string(result.loss_value) + ")",
                                     errors::Training::TrainingExecutionFailed});
            return result;
        }

        // Preference Loss (DPO): the step has no reference model or pairs,
        // so its loss is not the graph's; it says so.
        if (config_.loss_type == gui::NodeType::PreferencePairLoss) {
            result.issues.push_back({IssueLevel::Info, -1, "",
                                     "The debug step scores the chosen window with cross-entropy; the preference "
                                     "loss needs a full run",
                                     ""});
        }

        // ---- Stage: Backward ----------------------------------------------
        result.reached = DebugStage::Backward;
        auto bstart = std::chrono::steady_clock::now();
        BackwardStep(*model_, *loss_, current, step, loss_node_weight);
        auto bend = std::chrono::steady_clock::now();
        result.backward_total_ms =
            std::chrono::duration<float, std::milli>(bend - bstart).count();

        if (capture) capture->RecordModuleTensors(*model_);

        // ---- Grad norms ---------------------------------------------------
        auto params = model_->GetParameters();
        auto grads  = model_->GetGradients();
        const auto state_names = model_->GetStateParameterNames();
        const auto frozen_names = model_->GetFrozenParameterNames();

        // Track which layers produced any grad so we can warn on
        // dead subgraphs (learnable layer with every grad == 0).
        std::map<int, bool> layer_any_nonzero;
        const auto* head = IsTimeToEventLossType(config_.loss_type)
            ? FeedingNode(config_.graph_plan, config_.loss_node_id) : nullptr;

        for (const auto& [param_name, param_tensor] : params) {
            if (frozen_names.count(param_name)) {
                ++result.frozen_tensors;
                continue;
            }
            if (state_names.count(param_name)) {
                ++result.state_tensors;
                continue;
            }
            GradNormEntry entry;
            entry.param_name = param_name;
            entry.parameter_shape = param_tensor.Shape();
            entry.parameter_l2_norm = L2Norm(param_tensor);

            // Parse layerN from "layerN.<field>"
            int layer_idx = -1;
            if (param_name.rfind("layer", 0) == 0) {
                size_t dot = param_name.find('.');
                if (dot != std::string::npos) {
                    try {
                        layer_idx = std::stoi(
                            param_name.substr(5, dot - 5));
                    } catch (...) { layer_idx = -1; }
                }
            }
            entry.layer_index = layer_idx;
            if (layer_idx >= 0) {
                if (const auto* provenance = FindModuleProvenance(
                        module_provenance,
                        static_cast<size_t>(layer_idx))) {
                    entry.compiled_layer_index =
                        provenance->compiled_layer_index;
                    entry.node_id = provenance->node_id;
                    entry.node_name = provenance->node_name;
                }
            }

            auto grad_it = grads.find(param_name);
            if (grad_it == grads.end()) {
                entry.has_gradient = false;
                entry.is_zero = true;
                entry.l2_norm = 0.0f;
                entry.missing_gradient_reason =
                    "No gradient tensor matched this trainable parameter "
                    "after backward.";
                ++result.params_missing_grad;
            } else {
                entry.has_gradient = true;
                const Tensor& g = grad_it->second;
                entry.gradient_shape = g.Shape();
                entry.numerics = ScanDebugTensorNumerics(
                    g, gui::NodeType::Dense);
                entry.is_nan = entry.numerics.nan_count > 0;
                entry.is_inf = entry.numerics.inf_count > 0;
                entry.l2_norm = static_cast<float>(entry.numerics.l2_norm);
                entry.grad_parameter_ratio = RelativeNorm(
                    entry.l2_norm, entry.parameter_l2_norm);
                entry.is_zero = (entry.l2_norm == 0.0f);
                // Adding the same offset to every log risk cancels from the
                // partial likelihood. Only the direct scalar output bias has
                // this guarantee. Keep its actual norm for inspection.
                if (IsTimeToEventLossType(config_.loss_type) && param_tensor.NumElements() == 1 &&
                    param_name == "layer" + std::to_string(layer_idx) + ".bias" && entry.compiled_layer_index < config_.layers.size()) {
                    const auto& layer = config_.layers[entry.compiled_layer_index];
                    entry.score_shift = layer.type == gui::NodeType::Dense && layer.units == 1 &&
                        (head ? entry.node_id == head->node_id :
                         !config_.RunsOnGraphRuntime() && &layer == &config_.layers.back());
                }
                ++result.params_with_grad;
                if (entry.is_nan) {
                    result.issues.push_back({IssueLevel::Error, -1,
                                             param_name,
                                             "Gradient contains NaN",
                                             errors::Training::TrainingExecutionFailed});
                } else if (entry.is_inf) {
                    result.issues.push_back({IssueLevel::Error, -1,
                                             param_name,
                                             "Gradient contains Inf",
                                             errors::Training::TrainingExecutionFailed});
                }
                if (informative && !entry.score_shift) {
                    layer_any_nonzero.try_emplace(layer_idx, false);
                    if (!entry.is_zero) layer_any_nonzero[layer_idx] = true;
                }
            }

            result.grad_norms.push_back(std::move(entry));
        }

        // Dead-subgraph detector: a learnable layer where every grad
        // came back zero is almost always a wiring bug (disconnected
        // subgraph or vanishing-at-init). Emit one Warning per dead
        // layer — grouping keeps the issue list readable.
        for (const auto& [layer_idx, any_nonzero] : layer_any_nonzero) {
            if (!any_nonzero) {
                const BuiltModuleProvenance* provenance = layer_idx >= 0
                    ? FindModuleProvenance(
                        module_provenance,
                        static_cast<size_t>(layer_idx))
                    : nullptr;
                result.issues.push_back({IssueLevel::Warning,
                                         provenance ? provenance->node_id : -1,
                                         provenance && !provenance->node_name.empty()
                                             ? provenance->node_name
                                             : "layer" + std::to_string(layer_idx),
                                         IsTimeToEventLossType(config_.loss_type)
                                             ? "Zero data gradient for this layer. Check the feature variation and loss path."
                                             : "All gradients are zero for this layer (possible dead subgraph or "
                                               "vanishing gradient at init)",
                                         errors::Training::TrainingExecutionFailed});
            }
        }

        // ---- Stage: OptimizerStep -----------------------------------------
        result.reached = DebugStage::OptimizerStep;
        const auto optimizer_start = std::chrono::steady_clock::now();
        auto settings = OptimizerStepSettingsFor(config_);
        if (settings.regularization_l1 > 0 || settings.regularization_l2 > 0) {
            settings.on_gradients = [&](const auto& regularized) {
                for (auto& entry : result.grad_norms) {
                    if (!entry.is_zero) continue;
                    const auto it = regularized.find(entry.param_name);
                    if (it == regularized.end()) continue;
                    const float norm = L2Norm(it->second);
                    entry.penalty_only = std::isfinite(norm) && norm > 0;
                }
            };
        }
        if (!grads.empty()) ApplyOptimizerStep(*model_, *optimizer_, grads, settings);
        result.optimizer_step_ms =
            std::chrono::duration<float, std::milli>(
                std::chrono::steady_clock::now() - optimizer_start).count();

        const auto updated_params = model_->GetParameters();
        for (auto& entry : result.grad_norms) {
            const bool penalty_gradient = entry.penalty_only;
            entry.penalty_only = false;
            const auto before = params.find(entry.param_name);
            const auto after = updated_params.find(entry.param_name);
            if (before == params.end() || after == updated_params.end() ||
                before->second.Shape() != after->second.Shape() ||
                before->second.GetDataType() != after->second.GetDataType()) {
                continue;
            }
            entry.update_l2_norm = L2Norm(after->second - before->second);
            entry.update_parameter_ratio = RelativeNorm(
                entry.update_l2_norm, entry.parameter_l2_norm);
            entry.update_observed = true;
            entry.penalty_only = penalty_gradient && std::isfinite(entry.update_l2_norm) && entry.update_l2_norm > 0;
        }

        // ---- Complete -----------------------------------------------------
        result.reached = DebugStage::Complete;

        // Success = reached Complete with zero Error-level issues.
        bool has_error = std::any_of(result.issues.begin(),
                                     result.issues.end(),
                                     [](const ValidationIssue& i) {
                                         return i.level == IssueLevel::Error;
                                     });
        result.success = !has_error;
        spdlog::info("DebugExecutor: reached={} success={} forward={:.2f}ms "
                     "backward={:.2f}ms loss={:.4f} "
                     "params_with_grad={} params_missing_grad={} state={} frozen={} issues={}",
                     StageName(result.reached), result.success,
                     result.forward_total_ms, result.backward_total_ms,
                     result.loss_value,
                     result.params_with_grad, result.params_missing_grad, result.state_tensors,
                     result.frozen_tensors,
                     result.issues.size());
    } catch (const std::exception& e) {
        result.failure_summary =
            std::string("Exception during ") + StageName(result.reached) +
            ": " + e.what();
        result.issues.push_back({IssueLevel::Error, -1, "",
                                 result.failure_summary,
                                 errors::Training::TrainingExecutionFailed});
        spdlog::error("DebugExecutor: {}", result.failure_summary);
    } catch (...) {
        result.failure_summary =
            std::string("Unknown exception during ") +
            StageName(result.reached);
        result.issues.push_back({IssueLevel::Error, -1, "",
                                 result.failure_summary,
                                 errors::Training::TrainingExecutionFailed});
        spdlog::error("DebugExecutor: {}", result.failure_summary);
    }

    return result;
}

} // namespace cyxwiz
