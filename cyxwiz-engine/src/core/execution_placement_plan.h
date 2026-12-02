#pragma once

#include "backend_placement_capabilities.h"
#include "execution_device_context.h"
#include "graph_compiler.h"
#include "provider_placement.h"

#include <cstdint>
#include <iomanip>
#include <optional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace cyxwiz {

namespace ExecutionPlacementStatus {
inline constexpr const char* ArrayFire = "arrayfire";
inline constexpr const char* DeclaredHostBoundary = "declared_host_boundary";
// A native neural provider on the bound device (TOFIX232): the registry was
// asked for that device, so the provider serves it by construction.
inline constexpr const char* Provider = "provider";
} // namespace ExecutionPlacementStatus

struct ExecutionPlacementPlan {
    std::vector<BackendPlacementEntry> entries;
    std::string compiler_fingerprint;
    std::string fingerprint;
    std::string summary;
    std::vector<std::string> fatal_blockers;
    std::vector<std::string> strict_blockers;

    bool IsExecutable() const { return fatal_blockers.empty(); }
    bool IsStrictlyExecutable() const { return strict_blockers.empty(); }
    std::string FatalBlockerSummary() const {
        std::ostringstream out;
        for (size_t i = 0; i < fatal_blockers.size(); ++i) {
            if (i > 0) {
                out << "; ";
            }
            out << fatal_blockers[i];
        }
        return out.str();
    }
    std::string StrictBlockerSummary() const {
        std::ostringstream out;
        for (size_t i = 0; i < strict_blockers.size(); ++i) {
            if (i > 0) {
                out << "; ";
            }
            out << strict_blockers[i];
        }
        return out.str();
    }
};

inline void HashExecutionPlacementField(uint64_t& hash,
                                        const std::string& value) {
    constexpr uint64_t kFnvPrime = 1099511628211ull;
    for (const unsigned char ch : value) {
        hash ^= static_cast<uint64_t>(ch);
        hash *= kFnvPrime;
    }
    hash ^= static_cast<uint64_t>('\x1f');
    hash *= kFnvPrime;
}

inline std::string FingerprintPlacementEntries(
    const std::vector<BackendPlacementEntry>& placements) {
    uint64_t hash = 14695981039346656037ull;
    HashExecutionPlacementField(hash, std::to_string(placements.size()));
    for (const auto& placement : placements) {
        HashExecutionPlacementField(hash, std::to_string(placement.node_id));
        HashExecutionPlacementField(hash, placement.node_name);
        HashExecutionPlacementField(hash, placement.node_type);
        HashExecutionPlacementField(hash, placement.requested_backend);
        HashExecutionPlacementField(hash, placement.expected_backend);
        HashExecutionPlacementField(hash, placement.fallback_backend);
        HashExecutionPlacementField(hash, placement.status);
        HashExecutionPlacementField(hash, placement.reason_code);
        HashExecutionPlacementField(hash, placement.observation_device);
        HashExecutionPlacementField(hash, placement.observation_dtype);
        HashExecutionPlacementField(
            hash, placement.observation_probe_outcome);
        HashExecutionPlacementField(hash, placement.observation_probe_scope);
        // The compute path standard: an entry with a family, only (an entry
        // without one hashes as it did before the standard)
        if (!placement.compute_family.empty()) {
            HashExecutionPlacementField(hash, placement.compute_family);
            HashExecutionPlacementField(hash, placement.expected_path);
            HashExecutionPlacementField(hash, placement.planned_path);
            HashExecutionPlacementField(hash, placement.path_reason);
        }
    }

    std::ostringstream out;
    out << "placement:" << std::hex << std::setw(16) << std::setfill('0')
        << hash;
    return out.str();
}

inline std::string SummarizePlacementEntries(
    const std::vector<BackendPlacementEntry>& placements) {
    constexpr size_t kMaxSummaryChars = 900;
    std::ostringstream out;
    size_t summary_chars = 0;
    bool first = true;
    for (const auto& placement : placements) {
        std::string item = placement.node_name + ":" +
            placement.node_type + "=" + placement.expected_backend +
            "(" + placement.reason_code + ")";
        if (!first) {
            item = "; " + item;
        }
        if (summary_chars + item.size() > kMaxSummaryChars) {
            out << "; ...";
            break;
        }
        out << item;
        summary_chars += item.size();
        first = false;
    }
    return out.str();
}

inline BackendPlacementEntry MakeExecutionPlacementEntry(
    int node_id,
    const std::string& name,
    const std::string& type,
    const ExecutionDeviceContext& context,
    const std::string& status,
    const std::string& reason,
    const std::string& expected_backend,
    const std::string& detail) {
    BackendPlacementEntry placement;
    placement.node_id = node_id;
    placement.node_name = name;
    placement.node_type = type;
    placement.requested_backend = context.requested_backend.empty()
        ? "arrayfire"
        : context.requested_backend;
    placement.expected_backend = expected_backend.empty()
        ? context.effective_backend
        : expected_backend;
    placement.fallback_backend.clear();
    placement.status = status;
    placement.reason_code = reason;
    placement.observation_device = context.device_name;
    placement.observation_dtype = "float32";
    placement.observation_probe_outcome = "runtime_trace_declared";
    placement.observation_probe_scope = "execution_placement_plan";
    placement.explanation = detail;
    return placement;
}

// The index in config.layers of the layer a placement entry is for.
inline std::optional<size_t> CompiledLayerIndexOfPlacement(
    const TrainingConfiguration& config,
    const BackendPlacementEntry& placement) {
    for (size_t i = 0; i < config.layers.size(); ++i) {
        if (config.layers[i].node_id == placement.node_id) {
            return i;
        }
    }
    return std::nullopt;
}

inline bool HasCompiledPlacementForLayer(
    const TrainingConfiguration& config,
    const CompiledLayer& layer) {
    for (const auto& placement : config.backend_placements) {
        if (placement.node_id == layer.node_id) {
            return true;
        }
    }
    return false;
}

// Strict runs every operation on the bound device by a declared route; the
// kernel's origin (ArrayFire or a CyxWiz provider) does not matter.
inline void AddStrictPlacementBlocker(ExecutionPlacementPlan& plan,
                                      const BackendPlacementEntry& placement) {
    if (placement.status == ExecutionPlacementStatus::ArrayFire ||
        placement.status == ExecutionPlacementStatus::DeclaredHostBoundary ||
        placement.status == ExecutionPlacementStatus::Provider) {
        return;
    }
    plan.strict_blockers.push_back(
        placement.node_name + ":" + placement.node_type + "=" +
        placement.status + "(" + placement.reason_code + ")");
}

// "arrayfire_cuda" / "cuda" -> "CUDA", for a line a person reads
inline std::string ComputeDeviceWord(DeviceType platform) {
    switch (platform) {
        case DeviceType::CUDA: return "CUDA";
        case DeviceType::OPENCL: return "OpenCL";
        case DeviceType::ONEAPI: return "oneAPI";
        case DeviceType::CPU: return "the CPU";
        default: return NeuralDevicePlatformName(platform);
    }
}

// The device a run was asked to train on, as a provider target: the route
// the expected compute path is judged against.
inline NeuralDeviceTarget RequestedNeuralTargetOfExecutionContext(const ExecutionDeviceContext& context) {
    NeuralDeviceTarget target;
    target.device_id = context.requested_device_id;
    if (context.requested_backend == "arrayfire_cuda") target.platform = DeviceType::CUDA;
    else if (context.requested_backend == "arrayfire_opencl") target.platform = DeviceType::OPENCL;
    else if (context.requested_backend == "arrayfire_oneapi") target.platform = DeviceType::ONEAPI;
    else target.platform = DeviceType::CPU;
    return target;
}

// Whether a placement keeps a Strict + path run from starting: its expected
// path is a shipped provider and it is placed on something else. An entry the
// run decides (no planned path yet) is judged by the run's record.
inline bool IsStrictPathBlocker(const BackendPlacementEntry& placement) {
    return IsProviderComputePath(placement.expected_path) &&
           placement.expected_path_status == ComputePathStatusName(ComputePathStatus::Shipped) &&
           !placement.planned_path.empty() && placement.planned_path != placement.expected_path;
}

// The refusal of one part, with its family, the expected path, the reason
// and what to do:
// "lstm_1: recurrent is expected on cyxwiz.nvidia-cublas-cell on CUDA and is
//  placed on ArrayFire (provider_disabled): Neural providers turned off. ..."
inline std::string StrictPathBlockerText(const BackendPlacementEntry& placement, DeviceType requested) {
    std::string text = placement.node_name + ": " + placement.compute_family + " is expected on " +
                       placement.expected_path + " on " + ComputeDeviceWord(requested) + " and is placed on " +
                       (placement.planned_path == "arrayfire" ? std::string("ArrayFire") : placement.planned_path);
    if (!placement.path_reason.empty()) text += " (" + placement.path_reason + ")";
    if (!placement.path_detail.empty()) text += ": " + placement.path_detail;
    return text;
}

// Strict + path (one more Strict placement blocker): every part whose
// expected path is a shipped provider must be placed on it.
inline void AddStrictPathBlockers(ExecutionPlacementPlan& plan, const ExecutionDeviceContext& context) {
    if (!RequiresExpectedComputePath(context.execution_policy)) return;
    const DeviceType requested = RequestedNeuralTargetOfExecutionContext(context).platform;
    for (const auto& placement : plan.entries) {
        if (IsStrictPathBlocker(placement)) plan.strict_blockers.push_back(StrictPathBlockerText(placement, requested));
    }
}

// A plan's last step, for every kind of run: where a run recovered on another
// device than it was asked for, that is why its parts are off their expected
// path; each entry gets the device identities; the Strict + path blockers are
// added; the plan is fingerprinted and summarised.
inline void FinishExecutionPlacementPlan(ExecutionPlacementPlan& plan, const ExecutionDeviceContext& context) {
    const NeuralDeviceTarget bound = NeuralTargetOfExecutionContext(context);
    const std::string runtime_device = NeuralProviderRuntimeDevice(nullptr, bound);
    for (auto& placement : plan.entries) {
        if (context.selection_fallback_applied && !placement.planned_path.empty() &&
            placement.planned_path != placement.expected_path) {
            placement.path_reason = BackendFallbackReasonName(BackendFallbackReason::BackendUnavailable);
            placement.path_detail = "the run recovered on " + context.effective_backend + " device " +
                                    std::to_string(context.effective_device_id) +
                                    (context.error.empty() ? std::string() : ": " + context.error);
        }
        placement.physical_device = context.physical_fingerprint;
        if (placement.runtime_device.empty()) placement.runtime_device = runtime_device;
    }
    AddStrictPathBlockers(plan, context);
    plan.fingerprint = FingerprintPlacementEntries(plan.entries);
    plan.summary = SummarizePlacementEntries(plan.entries);
}

inline void AddFatalPlacementBlocker(ExecutionPlacementPlan& plan,
                                     const BackendPlacementEntry& placement) {
    if (placement.status != BackendPlacementStatus::Unsupported) {
        return;
    }
    plan.fatal_blockers.push_back(
        placement.node_name + ":" + placement.node_type + "=" +
        placement.status + "(" + placement.reason_code + ")");
}

inline void AppendExecutionPlacement(
    ExecutionPlacementPlan& plan,
    BackendPlacementEntry placement) {
    AddFatalPlacementBlocker(plan, placement);
    AddStrictPlacementBlocker(plan, placement);
    plan.entries.push_back(std::move(placement));
}

inline bool IsRegressionTrainingLoss(gui::NodeType type) {
    return type == gui::NodeType::MSELoss ||
           type == gui::NodeType::L1Loss ||
           type == gui::NodeType::SmoothL1Loss ||
           type == gui::NodeType::HuberLoss;
}

inline bool IsArrayFireTrainingLoss(gui::NodeType type) {
    switch (type) {
        case gui::NodeType::MSELoss:
        case gui::NodeType::CrossEntropyLoss:
        case gui::NodeType::FocalLoss:
        case gui::NodeType::BCELoss:
        case gui::NodeType::BCEWithLogits:
        case gui::NodeType::L1Loss:
        case gui::NodeType::SmoothL1Loss:
        case gui::NodeType::HuberLoss:
        case gui::NodeType::NLLLoss:
        case gui::NodeType::TripletLoss:
        case gui::NodeType::ContrastiveLoss:
        case gui::NodeType::CosineEmbeddingLoss:
        case gui::NodeType::SoftDiceLoss:
        case gui::NodeType::TverskyLoss:
        case gui::NodeType::JaccardLoss:
            return true;
        default:
            return false;
    }
}

// Every training loss runs on ArrayFire (TOFIX140, 58a94b3c): no native CPU loss.
inline bool IsSupportedTrainingLoss(gui::NodeType type) {
    return IsArrayFireTrainingLoss(type);
}

// A loss node from a plugin or a Python bundle (TOFIX125 P7): its own code,
// placed like an extension layer.
inline bool IsExtensionTrainingLoss(const TrainingConfiguration& config) {
    return config.loss_type == gui::NodeType::PluginCustom &&
           !config.loss_extension_type_id.empty();
}

inline bool IsSupportedTrainingOptimizer(gui::NodeType type) {
    switch (type) {
        case gui::NodeType::SGD:
        case gui::NodeType::Adam:
        case gui::NodeType::AdamW:
        case gui::NodeType::RMSprop:
        case gui::NodeType::Adagrad:
        case gui::NodeType::NAdam:
            return true;
        default:
            return false;
    }
}

inline bool IsSupportedTrainingMetricContract(
    const TrainingConfiguration& config) {
    // The compiler set the value kind from the extension's target kind.
    if (IsExtensionTrainingLoss(config)) {
        return true;
    }
    if (!IsSupportedTrainingLoss(config.loss_type)) {
        return false;
    }
    if (config.target.value_kind == TargetValueKind::Unspecified) {
        return true;
    }
    if (config.target.value_kind == TargetValueKind::Continuous) {
        return IsRegressionTrainingLoss(config.loss_type);
    }
    if (config.target.value_kind == TargetValueKind::Categorical ||
        config.target.value_kind == TargetValueKind::TokenIds) {
        return !IsRegressionTrainingLoss(config.loss_type);
    }
    return false;
}

inline std::string TrainingLossPlacementName(
    const TrainingConfiguration& config) {
    return IsSupportedTrainingLoss(config.loss_type) || IsExtensionTrainingLoss(config)
        ? config.GetLossName()
        : "Unsupported(" +
              std::to_string(static_cast<int>(config.loss_type)) + ")";
}

inline std::string TrainingOptimizerPlacementName(
    const TrainingConfiguration& config) {
    return IsSupportedTrainingOptimizer(config.optimizer_type)
        ? config.GetOptimizerName()
        : "Unsupported(" +
              std::to_string(static_cast<int>(config.optimizer_type)) + ")";
}

inline ExecutionPlacementPlan BuildExecutionPlacementPlan(
    const TrainingConfiguration& config,
    const ExecutionDeviceContext& context) {
    ExecutionPlacementPlan plan;
    plan.compiler_fingerprint =
        FingerprintPlacementEntries(config.backend_placements);

    const std::string backend = context.effective_backend.empty()
        ? "arrayfire_unknown"
        : context.effective_backend;
    plan.entries.reserve(
        config.backend_placements.size() + config.layers.size() + 9);

    const NeuralDeviceTarget bound_target = NeuralTargetOfExecutionContext(context);
    // The expected compute path is judged against the device the run was asked for
    const DeviceType requested_platform = RequestedNeuralTargetOfExecutionContext(context).platform;
    for (const auto& compiler_placement : config.backend_placements) {
        auto placement = compiler_placement;
        const auto layer_index = CompiledLayerIndexOfPlacement(config, placement);
        if (layer_index && placement.node_type.rfind("ModelForward.", 0) != 0) {
            placement.node_type = "ModelForward." + placement.node_type;
        }
        // The Compile report asked the providers about the device active at
        // compile time; the bound device decides here.
        const std::vector<NeuralOpRequest> provider_requests =
            layer_index ? ProviderRequestsForLayer(config, *layer_index, bound_target) : std::vector<NeuralOpRequest>{};
        const LayerProviderSelection provider = SelectLayerProvider(provider_requests);
        // The Compile report stamped the path for its own device: the bound device decides here
        placement.compute_family.clear();
        placement.expected_path.clear();
        placement.expected_path_status.clear();
        placement.planned_path.clear();
        placement.path_reason.clear();
        placement.path_detail.clear();
        if (layer_index) {
            StampLayerComputePath(placement, config.layers[*layer_index].type, requested_platform, provider_requests,
                                  provider);
        } else if (placement.reason_code == BackendPlacementReason::GraphRuntimeArrayFire) {
            StampComputePath(placement, GpuOperationFamily::GraphTensorOp, requested_platform, "arrayfire");
        }
        if (provider.provider) {
            placement.runtime_device = NeuralProviderRuntimeDevice(provider.provider.get(), bound_target);
        }
        if (placement.reason_code == BackendPlacementReason::NativeProviderSelected) {
            placement.reason_code = BackendPlacementReason::ArrayFireTensorOpCapable;
            placement.status = BackendPlacementStatus::Gpu;
        }
        if (provider.provider) {
            placement.requested_backend = context.requested_backend.empty()
                ? backend
                : context.requested_backend;
            placement.expected_backend = provider.provider->ProviderId();
            placement.status = ExecutionPlacementStatus::Provider;
            placement.reason_code = BackendPlacementReason::NativeProviderSelected;
            placement.fallback_backend.clear();
            placement.explanation += " Executable placement on the bound device (" +
                std::string(NeuralDevicePlatformName(bound_target.platform)) + "):" + provider.note;
            AppendExecutionPlacement(plan, std::move(placement));
            continue;
        }
        if (!provider.note.empty()) {
            placement.explanation += " On the bound device:" + provider.note;
        }
        // Layers that ArrayFire runs, and the graph-runtime tensor ops of a
        // branched graph (Add, Concat, Split, ...; they too run on the active
        // ArrayFire backend, CPU included), execute on the bound device. Left
        // as the compiler's "gpu", a graph-runtime op blocked every branched
        // graph under the Strict policy, on every device.
        if ((placement.reason_code ==
                 BackendPlacementReason::ArrayFireTensorOpCapable ||
             placement.reason_code ==
                 BackendPlacementReason::GraphRuntimeArrayFire) &&
            (placement.status == BackendPlacementStatus::Cpu ||
             placement.status == BackendPlacementStatus::Gpu)) {
            placement.requested_backend = context.requested_backend.empty()
                ? backend
                : context.requested_backend;
            placement.expected_backend = backend;
            placement.status = ExecutionPlacementStatus::ArrayFire;
            placement.fallback_backend.clear();
            placement.explanation +=
                " Executable placement resolved from the bound execution "
                "context.";
        }
        // Compiler capability entries may advertise a possible compatibility
        // route. The executable plan records intended placement; only an
        // observed runtime event may claim that fallback actually occurred.
        placement.fallback_backend.clear();
        AppendExecutionPlacement(plan, std::move(placement));
    }

    AppendExecutionPlacement(plan, MakeExecutionPlacementEntry(
        config.data_source_node_id >= 0 ? config.data_source_node_id : -1001,
        "dataset_ingress",
        "DatasetIngress",
        context,
        ExecutionPlacementStatus::DeclaredHostBoundary,
        "dataset_tensor_ingress",
        backend,
        "Dataset batches originate on host and are converted to tensors for "
        "the selected ArrayFire backend."));

    for (size_t i = 0; i < config.layers.size(); ++i) {
        const auto& layer = config.layers[i];
        if (HasCompiledPlacementForLayer(config, layer)) {
            continue;
        }
        const int node_id = layer.node_id >= 0
            ? layer.node_id
            : static_cast<int>(-2000 - static_cast<int>(i));
        const std::string name = layer.name.empty()
            ? "layer_" + std::to_string(i)
            : layer.name;
        AppendExecutionPlacement(plan, MakeExecutionPlacementEntry(
            node_id,
            name,
            std::string("ModelForward.") +
                backend_placement::LayerTypeName(layer.type),
            context,
            ExecutionPlacementStatus::ArrayFire,
            "model_forward_arrayfire",
            backend,
            "Model forward is assigned to the selected ArrayFire backend."));
        if (const auto family = backend_placement::OperationFamilyOfLayer(layer.type, false)) {
            StampComputePath(plan.entries.back(), *family, requested_platform, "arrayfire");
        }
    }

    const int loss_node_id = config.loss_node_id >= 0 ? config.loss_node_id : -3001;
    if (IsExtensionTrainingLoss(config)) {
        AppendExecutionPlacement(plan, MakeExecutionPlacementEntry(
            loss_node_id,
            "loss",
            "Loss." + config.loss_extension_type_id,
            context,
            BackendPlacementStatus::Unknown,
            BackendPlacementReason::ExtensionModuleCode,
            BackendPlacementStatus::Unknown,
            "Extension loss " + config.loss_extension_type_id +
                " runs its extension's own code. Where it computes depends "
                "on the tensor operations that code uses."));
    } else {
        const bool supported_loss = IsSupportedTrainingLoss(config.loss_type);
        AppendExecutionPlacement(plan, MakeExecutionPlacementEntry(
            loss_node_id,
            "loss",
            "Loss." + TrainingLossPlacementName(config),
            context,
            supported_loss ? ExecutionPlacementStatus::ArrayFire : BackendPlacementStatus::Unsupported,
            supported_loss ? "loss_arrayfire" : "loss_unsupported",
            supported_loss ? backend : "unavailable",
            supported_loss
                ? "Loss computation is assigned to the selected ArrayFire backend."
                : "TrainingExecutor has no configured loss implementation for "
                  "this node type."));
        if (supported_loss) {
            StampComputePath(plan.entries.back(), GpuOperationFamily::Loss, requested_platform, "arrayfire");
        }
    }

    const bool supported_metrics =
        IsSupportedTrainingMetricContract(config);
    const bool sequence_metrics =
        supported_metrics && config.sequence_batch.enabled;
    AppendExecutionPlacement(plan, MakeExecutionPlacementEntry(
        -3002,
        "metrics",
        !supported_metrics
            ? "Metrics.UnsupportedContract"
            : (sequence_metrics
                   ? "Metrics.SequenceTokenAccuracy"
                   : (UsesContinuousTargetMetrics(config)
                          ? "Metrics.Regression"
                          : "Metrics.Classification")),
        context,
        supported_metrics ? ExecutionPlacementStatus::ArrayFire
                          : BackendPlacementStatus::Unsupported,
        supported_metrics ? "metrics_arrayfire_scalar_reduction"
                          : "metrics_loss_target_contract_unsupported",
        supported_metrics ? backend : "unavailable",
        !supported_metrics
            ? "The configured loss and target value kind do not select a "
              "supported training metric contract."
            : (sequence_metrics
                   ? "Sequence metrics take the argmax and token counts on "
                     "the ArrayFire device; sequence tagging downloads only "
                     "the predicted id matrix for span matching."
                   : "Metrics use ArrayFire reductions with bounded scalar "
                     "reporting.")));
    AppendExecutionPlacement(plan, MakeExecutionPlacementEntry(
        -3003,
        "backward",
        "Backward",
        context,
        ExecutionPlacementStatus::ArrayFire,
        "backward_arrayfire",
        backend,
        "Backward and gradient tensor operations are assigned to the selected "
        "ArrayFire backend."));
    AppendExecutionPlacement(plan, MakeExecutionPlacementEntry(
        -3004,
        "gradient_accumulation",
        "GradientTransform.Accumulate",
        context,
        ExecutionPlacementStatus::ArrayFire,
        "gradient_accumulation_arrayfire",
        backend,
        "Per-parameter gradients are cloned or added as device-current "
        "ArrayFire tensors."));
    AppendExecutionPlacement(plan, MakeExecutionPlacementEntry(
        -3005,
        "gradient_averaging",
        "GradientTransform.Average",
        context,
        ExecutionPlacementStatus::ArrayFire,
        "gradient_averaging_arrayfire",
        backend,
        "Accumulated gradients are scaled on the selected ArrayFire backend "
        "before the optimizer step."));

    const bool supported_optimizer =
        IsSupportedTrainingOptimizer(config.optimizer_type);
    const std::string optimizer_name =
        TrainingOptimizerPlacementName(config);
    AppendExecutionPlacement(plan, MakeExecutionPlacementEntry(
        config.optimizer_node_id >= 0 ? config.optimizer_node_id : -3006,
        "optimizer_state",
        "OptimizerState." + optimizer_name,
        context,
        supported_optimizer
            ? ExecutionPlacementStatus::ArrayFire
            : BackendPlacementStatus::Unsupported,
        supported_optimizer
            ? "optimizer_state_arrayfire"
            : "optimizer_unsupported",
        supported_optimizer ? backend : "unavailable",
        supported_optimizer
            ? "Optimizer state tensors are created and updated on the "
              "selected ArrayFire backend."
            : "TrainingExecutor has no optimizer implementation for this "
              "node type."));
    AppendExecutionPlacement(plan, MakeExecutionPlacementEntry(
        config.optimizer_node_id >= 0 ? config.optimizer_node_id : -3007,
        "optimizer_update",
        "OptimizerUpdate." + optimizer_name,
        context,
        supported_optimizer
            ? ExecutionPlacementStatus::ArrayFire
            : BackendPlacementStatus::Unsupported,
        supported_optimizer
            ? "optimizer_update_arrayfire"
            : "optimizer_unsupported",
        supported_optimizer ? backend : "unavailable",
        supported_optimizer
            ? "Parameter updates run on the selected ArrayFire backend."
            : "TrainingExecutor has no optimizer implementation for this "
              "node type."));
    if (supported_optimizer) {
        StampComputePath(plan.entries.back(), GpuOperationFamily::Optimizer, requested_platform, "arrayfire");
    }
    AppendExecutionPlacement(plan, MakeExecutionPlacementEntry(
        -3008,
        "loss_scalar_readback",
        "OutputBoundary.LossScalar",
        context,
        ExecutionPlacementStatus::DeclaredHostBoundary,
        "loss_scalar_readback",
        "host_scalar",
        "One scalar loss value is read back for reporting."));

    FinishExecutionPlacementPlan(plan, context);
    return plan;
}

} // namespace cyxwiz
