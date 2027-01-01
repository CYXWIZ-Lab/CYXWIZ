#pragma once

#include "audio_features.h"
#include "backend_placement_capabilities.h"
#include "dense_chain_plan.h"
#include "execution_device_context.h"
#include "graph_compiler.h"
#include "loss_node_types.h"
#include "provider_placement.h"
#include "rl_device_presentation.h"

#include <algorithm>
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
    // What keeps a Strict run from starting, in the words the run's failure
    // shows. A Strict + path blocker is plain words (StrictPathBlockerText);
    // its ids and reason code are in strict_blocker_codes, for the log.
    std::vector<std::string> strict_blockers;
    std::vector<std::string> strict_blocker_codes;
    // A Strict + path blocker's sentence in two halves, the part ("The
    // networks") and the rest ("should run on ... : <why>. <what to do>"), so
    // the summary says the parts that share one cause in one sentence.
    // `blocker` is its index in strict_blockers.
    struct StrictPathPart {
        size_t blocker = 0;
        std::string subject;
        std::string cause;
    };
    std::vector<StrictPathPart> strict_path_parts;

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
    std::string StrictBlockerCodeSummary() const {
        std::ostringstream out;
        for (size_t i = 0; i < strict_blocker_codes.size(); ++i) out << (i > 0 ? "; " : "") << strict_blocker_codes[i];
        return out.str();
    }
    // The blockers in the words a refusal shows. Strict + path parts that share
    // one cause are one sentence: "The networks, the Adam step and PPO's loss
    // should run on the NVIDIA provider on CUDA, but would run on ArrayFire:
    // <why>. <what to do>"; strict_blockers keeps one entry per part.
    std::string StrictBlockerSummary() const {
        std::ostringstream out;
        std::vector<bool> said(strict_blockers.size(), false);
        bool first = true;
        for (size_t i = 0; i < strict_blockers.size(); ++i) {
            if (said[i]) continue;
            std::string text = strict_blockers[i];
            const auto part = std::find_if(strict_path_parts.begin(), strict_path_parts.end(),
                                           [i](const StrictPathPart& p) { return p.blocker == i; });
            if (part != strict_path_parts.end()) {
                std::vector<std::string> subjects;
                for (const auto& other : strict_path_parts) {
                    if (other.cause != part->cause || other.blocker >= said.size() || said[other.blocker]) continue;
                    said[other.blocker] = true;
                    subjects.push_back(other.subject);
                }
                text = JoinStrictPathSubjects(subjects) + " " + part->cause;
            }
            out << (first ? "" : "; ") << text;
            first = false;
        }
        return out.str();
    }

    // "The networks", "The Adam step", "PPO's loss" -> "The networks, the Adam
    // step and PPO's loss"
    static std::string JoinStrictPathSubjects(const std::vector<std::string>& subjects) {
        std::string text;
        for (size_t i = 0; i < subjects.size(); ++i) {
            std::string subject = subjects[i];
            if (i > 0 && subject.rfind("The ", 0) == 0) subject[0] = 't';
            text += (i == 0 ? "" : (i + 1 == subjects.size() ? " and " : ", ")) + subject;
        }
        return text;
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

// A part of a run as the subject of a sentence: an RL part by what it is, a
// graph's layer by its name and kind.
inline std::string ComputePartSubject(const std::string& family, const std::string& name) {
    if (family == GpuOperationFamilyName(GpuOperationFamily::FusedMlp)) return "The networks";
    if (family == GpuOperationFamilyName(GpuOperationFamily::JointAdam)) return "The Adam step";
    if (family == GpuOperationFamilyName(GpuOperationFamily::PpoSample)) return "PPO's sampling";
    if (family == GpuOperationFamilyName(GpuOperationFamily::PpoLoss)) return "PPO's loss";
    if (family == GpuOperationFamilyName(GpuOperationFamily::PpoGae)) return "PPO's advantages (GAE)";
    if (family == GpuOperationFamilyName(GpuOperationFamily::Recurrent)) return "The recurrent layer " + name;
    if (family == GpuOperationFamilyName(GpuOperationFamily::Convolution2d)) return "The Conv2D layer " + name;
    if (family == GpuOperationFamilyName(GpuOperationFamily::FusedAttention)) return "The attention layer " + name;
    return name;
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
// run decides (no planned path yet) is judged by the run's record. A size the
// Engine's planners leave to ArrayFire (IsSizeLimitPathReason) is the
// expected path's own design, not something else.
inline bool IsStrictPathBlocker(const BackendPlacementEntry& placement) {
    return IsProviderComputePath(placement.expected_path) &&
           placement.expected_path_status == ComputePathStatusName(ComputePathStatus::Shipped) &&
           !placement.planned_path.empty() && placement.planned_path != placement.expected_path &&
           !IsSizeLimitPathReason(placement.path_reason);
}

// The refusal of one part in plain words: what it is, the path it should
// take, where it would run instead, why and what to do.
// "The networks should run on the NVIDIA provider on CUDA, but would run on
//  ArrayFire: Neural providers turned off. Unset CYXWIZ_DISABLE_NEURAL_PROVIDERS
//  and start again to use them."
// Another provider than the expected one is no expected path (the registry of
// record names one provider per family and device family): the refusal says
// which provider was found.
// Its second half, the cause: "should run on ..., but would run on ArrayFire:
// <why>. <what to do>". Parts with the same cause are said together
// (ExecutionPlacementPlan::StrictBlockerSummary).
inline std::string StrictPathBlockerCause(const BackendPlacementEntry& placement, DeviceType requested) {
    std::string text = "should run on " + ComputeProviderDisplayName(placement.expected_path) + " on " +
                       rl_device::BackendPhrase(NeuralDevicePlatformName(requested)) + ", but would run on ";
    if (IsProviderComputePath(placement.planned_path)) {
        return text + "another provider (" + placement.planned_path +
               "): only the provider this Engine ships for the device is its expected path.";
    }
    text += "ArrayFire";
    return placement.path_detail.empty() ? text + "." : text + ": " + placement.path_detail;
}

inline std::string StrictPathBlockerText(const BackendPlacementEntry& placement, DeviceType requested) {
    return ComputePartSubject(placement.compute_family, placement.node_name) + " " +
           StrictPathBlockerCause(placement, requested);
}

// The same blocker with its ids and its reason code, for the log:
// "networks family=fused_mlp expected=cyxwiz.nvidia-cublas-cell planned=arrayfire reason=provider_disabled"
inline std::string StrictPathBlockerCode(const BackendPlacementEntry& placement) {
    return placement.node_name + " family=" + placement.compute_family + " expected=" + placement.expected_path +
           " planned=" + placement.planned_path +
           (placement.path_reason.empty() ? std::string() : " reason=" + placement.path_reason);
}

// Strict + path (one more Strict placement blocker): every part whose
// expected path is a shipped provider must be placed on it.
inline void AddStrictPathBlockers(ExecutionPlacementPlan& plan, const ExecutionDeviceContext& context) {
    if (!RequiresExpectedComputePath(context.execution_policy)) return;
    const DeviceType requested = RequestedNeuralTargetOfExecutionContext(context).platform;
    for (const auto& placement : plan.entries) {
        if (!IsStrictPathBlocker(placement)) continue;
        plan.strict_path_parts.push_back({plan.strict_blockers.size(),
                                          ComputePartSubject(placement.compute_family, placement.node_name),
                                          StrictPathBlockerCause(placement, requested)});
        plan.strict_blockers.push_back(StrictPathBlockerText(placement, requested));
        plan.strict_blocker_codes.push_back(StrictPathBlockerCode(placement));
    }
}

namespace placement_detail {

inline std::string PickedDevice(const ExecutionDeviceContext& context) {
    return context.requested_backend.empty() ? std::string("the picked device")
                                             : rl_device::BackendPhrase(context.requested_backend);
}

// " (reason)" or nothing; a reason's own closing full stop and spaces are
// dropped (ArrayFire's error words end with either)
inline std::string Bracketed(std::string reason) {
    while (!reason.empty() && (reason.back() == '.' || reason.back() == ' ' || reason.back() == '\n' || reason.back() == '\r'))
        reason.pop_back();
    return reason.empty() ? std::string() : " (" + reason + ")";
}

}  // namespace placement_detail

// Why a run is not on the device that was picked, in a person's words and
// with what to do. The cause is the one recorded where the fallback was
// decided (the device is not on this PC, the model cannot run on it, it has
// no verification, its verification does not hold, it did not start). Empty
// when the run is on the picked device.
//   "The run was set for CUDA and ran on the CPU: CUDA is not verified on this
//    PC. Verify it in Preferences > Devices to train on it."
inline std::string SelectionFallbackWords(const ExecutionDeviceContext& context) {
    if (!context.selection_fallback_applied) return {};
    using placement_detail::Bracketed;
    const std::string picked = placement_detail::PickedDevice(context);
    const std::string& reason = context.selection_fallback_reason;
    // The same backend both times (another device of it) would read as no move at all
    const std::string ran_on = rl_device::BackendPhrase(context.effective_backend);
    const std::string head = picked == ran_on ? std::string("The run is not on the device that was picked: ")
                                              : "The run was set for " + picked + " and ran on " + ran_on + ": ";
    switch (context.selection_fallback_cause) {
        case SelectionFallbackCause::NotVerified:
            return head + picked + " is not verified on this PC. Verify it in Preferences > Devices to train on it.";
        case SelectionFallbackCause::VerificationNotValid:
            return head + picked +
                   " has no valid verification on this PC. Preferences > Devices shows why; verify it again there.";
        case SelectionFallbackCause::ModelUnsupported:
            // The reason is a sentence of its own and carries its remedy
            if (!reason.empty()) return head + reason + (reason.back() == '.' ? "" : ".");
            return head + "this model cannot run on " + picked + " here.";
        case SelectionFallbackCause::DeviceNotFound:
            // Not found, or not told apart from another: the selection's own
            // message names both and is two sentences, so it is not quoted
            return head + "the device chosen in Preferences > Devices could not be identified on this PC now "
                          "(unplugged, a changed driver, or two devices alike). Open Preferences > Devices and choose "
                          "the device again.";
        case SelectionFallbackCause::DidNotStart:
            return head + picked + " did not start" + Bracketed(reason) +
                   ". Verify it again in Preferences > Devices to see what is wrong.";
        case SelectionFallbackCause::None:
            break;
    }
    // A context that names no cause has only the selection's own words
    return head + picked + " could not be used" + Bracketed(context.error) + ".";
}

// The same fact for one part of the run, without the cause (the record's line
// carries it once): "The run moved from CUDA to the CPU."
inline std::string SelectionFallbackPartWords(const ExecutionDeviceContext& context) {
    if (!context.selection_fallback_applied) return {};
    const std::string picked = placement_detail::PickedDevice(context);
    const std::string ran_on = rl_device::BackendPhrase(context.effective_backend);
    if (picked == ran_on) return "The run is not on the device that was picked.";
    return "The run moved from " + picked + " to " + ran_on + ".";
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
            placement.path_detail = SelectionFallbackPartWords(context);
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
        case gui::NodeType::PreferencePairLoss:
        case gui::NodeType::CoxLoss:
        case gui::NodeType::SISDRLoss:
        case gui::NodeType::MultiResolutionStftLoss:
        case gui::NodeType::TripletLoss:
        case gui::NodeType::ContrastiveLoss:
        case gui::NodeType::CosineEmbeddingLoss:
        case gui::NodeType::AngularMarginLoss:
        case gui::NodeType::MatchingPairsLoss:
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
        case gui::NodeType::Adadelta:
        case gui::NodeType::LAMB:
        case gui::NodeType::Lion:
        case gui::NodeType::Adamax:
        case gui::NodeType::RAdam:
        case gui::NodeType::Adafactor:
        case gui::NodeType::Muon:
        case gui::NodeType::ASGD:
        case gui::NodeType::Rprop:
        case gui::NodeType::LARS:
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
        // A BCE on rows of shares between 0 and 1.
        return IsRegressionTrainingLoss(config.loss_type) || config.loss_type == gui::NodeType::BCELoss ||
               config.loss_type == gui::NodeType::BCEWithLogits;
    }
    if (config.target.value_kind == TargetValueKind::Categorical ||
        config.target.value_kind == TargetValueKind::TokenIds) {
        return !IsRegressionTrainingLoss(config.loss_type);
    }
    // A time and an event column: the time-to-event losses (Cox).
    if (config.target.value_kind == TargetValueKind::TimeToEvent) {
        return config.loss_type == gui::NodeType::CoxLoss;
    }
    // The clean clips: the sound losses, and the regression ones sample by
    // sample.
    if (config.target.value_kind == TargetValueKind::Sound) {
        return IsSoundLossType(config.loss_type) || IsRegressionTrainingLoss(config.loss_type);
    }
    // Which rows are the same thing: the loss that compares them.
    if (config.target.value_kind == TargetValueKind::Pairs) {
        return LossComparesPairs(config.loss_type);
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
    // The model's chains of Dense layers on the bound device, as the run
    // fuses them (dense_chain_runner.h plans from the same function)
    const DenseChainPlan dense_chains = PlanDenseChains(config, bound_target);
    const auto length_readers = RunHasSequenceLengths(config) ? LayersReadingSequenceLengths(config)
                                                              : std::vector<bool>{};
    // A layer of a fused chain: on the chain's provider
    const auto place_on_chain = [&](BackendPlacementEntry& placement, const DenseChain& chain) {
        placement.requested_backend = context.requested_backend.empty() ? backend : context.requested_backend;
        placement.expected_backend = chain.provider_id;
        placement.status = ExecutionPlacementStatus::Provider;
        placement.reason_code = BackendPlacementReason::NativeProviderSelected;
        placement.fallback_backend.clear();
        if (chain.provider) placement.runtime_device = NeuralProviderRuntimeDevice(chain.provider.get(), bound_target);
    };
    // First, as it is in the run: the plan's summary keeps its beginning.
    const auto place_features = [&](const AudioPreprocessingConfig& sound) {
        AppendExecutionPlacement(plan, MakeExecutionPlacementEntry(
            sound.feature_node_id,
            "audio_features",
            std::string("DataPreparation.") + AudioFeatureName(sound.feature_type),
            context,
            ExecutionPlacementStatus::ArrayFire,
            "audio_features_arrayfire",
            backend,
            "ArrayFire computes audio features on the selected backend when needed. Batches can reuse prepared "
            "features or recordings from device memory or the mapped file."));
    };
    for (const auto& [pin, sounds] : config.loader_pins.sounds) place_features(sounds.features);
    if (config.preprocessing_domain == PreprocessingDomain::Audio && config.audio_preprocessing.has_feature_node) {
        place_features(config.audio_preprocessing);
    } else if (config.preprocessing_domain == PreprocessingDomain::Audio) {
        // No feature node: the model reads the raw waveform.
        AppendExecutionPlacement(plan, MakeExecutionPlacementEntry(
            config.data_source_node_id,
            "audio_waveform",
            "DataPreparation.Waveform",
            context,
            ExecutionPlacementStatus::ArrayFire,
            "audio_waveform_arrayfire",
            backend,
            "The model reads waveform samples on the selected ArrayFire backend. Batches can reuse prepared "
            "recordings from device memory or the mapped file."));
    }
    for (const auto& compiler_placement : config.backend_placements) {
        auto placement = compiler_placement;
        const auto layer_index = CompiledLayerIndexOfPlacement(config, placement);
        if (layer_index && placement.node_type.rfind("ModelForward.", 0) != 0) {
            placement.node_type = "ModelForward." + placement.node_type;
        }
        // The Compile report asked the providers about the device active at
        // compile time; the bound device decides here.
        const bool reads_lengths = layer_index && !length_readers.empty() && length_readers[*layer_index];
        const std::vector<NeuralOpRequest> provider_requests =
            layer_index ? ProviderRequestsForLayer(config, *layer_index, bound_target, reads_lengths)
                        : std::vector<NeuralOpRequest>{};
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
                                  provider, LayerProviderShapesKnown(config, *layer_index), reads_lengths);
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
        if (const DenseChain* chain = layer_index ? StampDenseChainPath(placement, config, dense_chains, *layer_index,
                                                                        requested_platform)
                                                  : nullptr) {
            place_on_chain(placement, *chain);
            AppendExecutionPlacement(plan, std::move(placement));
            continue;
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
        // The same rule as a layer the compiler placed (StampLayerComputePath):
        // what the registry answers for its requests, and nothing planned
        // for a layer whose shapes are not known before the run
        {
            const bool reads_lengths = !length_readers.empty() && length_readers[i];
            const auto layer_requests = ProviderRequestsForLayer(config, i, bound_target, reads_lengths);
            const LayerProviderSelection layer_provider = SelectLayerProvider(layer_requests);
            StampLayerComputePath(plan.entries.back(), layer.type, requested_platform, layer_requests, layer_provider,
                                  LayerProviderShapesKnown(config, i), reads_lengths);
            if (layer_provider.provider) {
                plan.entries.back().runtime_device =
                    NeuralProviderRuntimeDevice(layer_provider.provider.get(), bound_target);
            }
            if (const DenseChain* chain =
                    StampDenseChainPath(plan.entries.back(), config, dense_chains, i, requested_platform)) {
                place_on_chain(plan.entries.back(), *chain);
            }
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
        // Every loss of the graph (TOFIX251 251.15); an extension loss trains alone.
        const std::vector<CompiledLoss> losses = RunLosses(config);
        for (size_t i = 0; i < losses.size(); ++i) {
            const gui::NodeType type = losses[i].type;
            const bool supported_loss = IsSupportedTrainingLoss(type);
            AppendExecutionPlacement(plan, MakeExecutionPlacementEntry(
                i == 0 ? loss_node_id : losses[i].node_id,
                "loss",
                "Loss." + (i == 0 ? TrainingLossPlacementName(config)
                                  : supported_loss ? TrainingConfiguration::LossNameOf(type)
                                                   : "Unsupported(" + std::to_string(static_cast<int>(type)) + ")"),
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
                          : (UsesTimeToEventTargets(config) ? "Metrics.ConcordanceIndex"
                             : UsesSoundTargets(config)     ? "Metrics.SiSdrGain"
                             : UsesPairTargets(config)      ? "Metrics.MatchingPairs"
                                                            : "Metrics.Classification"))),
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
    // A plain Adam steps every parameter tensor, with the clip, in one
    // launch on the device's provider when one takes it (the joint Adam
    // step, optimizer_step.h). Asked here for one tensor: the model's own
    // count is known once it is built. A model with more tensors than one
    // launch takes steps per tensor on ArrayFire, and its run's record says
    // so (GraphAdamPart). Every other optimizer steps per tensor.
    const bool joint_adam = config.optimizer_type == gui::NodeType::Adam;
    LayerProviderSelection adam_provider;
    if (joint_adam) adam_provider = SelectLayerProvider({JointAdamRequest(config, bound_target, 1)});
    const std::string adam_provider_id =
        adam_provider.provider ? std::string(adam_provider.provider->ProviderId()) : std::string();
    const bool adam_on_provider = !adam_provider_id.empty();
    AppendExecutionPlacement(plan, MakeExecutionPlacementEntry(
        config.optimizer_node_id >= 0 ? config.optimizer_node_id : -3007,
        "optimizer_update",
        "OptimizerUpdate." + optimizer_name,
        context,
        !supported_optimizer ? BackendPlacementStatus::Unsupported
        : adam_on_provider   ? ExecutionPlacementStatus::Provider
                             : ExecutionPlacementStatus::ArrayFire,
        !supported_optimizer ? "optimizer_unsupported"
        : adam_on_provider   ? BackendPlacementReason::NativeProviderSelected
                             : "optimizer_update_arrayfire",
        !supported_optimizer ? "unavailable" : adam_on_provider ? adam_provider_id : backend,
        !supported_optimizer
            ? "TrainingExecutor has no optimizer implementation for this "
              "node type."
        : adam_on_provider
            ? "Adam steps every parameter tensor in one launch on the native provider " + adam_provider_id +
                  " (up to " + std::to_string(NeuralOpRequest::kMaxAdamTensors) +
                  " tensors; a larger model steps tensor by tensor on the selected ArrayFire backend)."
            : "Parameter updates run on the selected ArrayFire backend." + adam_provider.note));
    if (supported_optimizer) {
        BackendPlacementEntry& update = plan.entries.back();
        if (joint_adam) {
            update.missing_provider = adam_provider.missing_provider;
            StampComputePath(update, GpuOperationFamily::JointAdam, requested_platform,
                             adam_on_provider ? adam_provider_id : std::string("arrayfire"), adam_provider.reason,
                             adam_provider.detail);
            if (adam_on_provider)
                update.runtime_device = NeuralProviderRuntimeDevice(adam_provider.provider.get(), bound_target);
        } else {
            StampComputePath(update, GpuOperationFamily::Optimizer, requested_platform, "arrayfire");
        }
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
