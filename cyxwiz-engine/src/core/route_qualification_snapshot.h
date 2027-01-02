#pragma once

#include <cyxwiz/device.h>

#include <filesystem>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace cyxwiz {

inline constexpr const char* kCyxWizComputeContractId =
    "cyxwiz-arrayfire-training-v1";
inline constexpr const char* kRouteQualificationOperationManifestId =
    "arrayfire-route-ops-v3";
inline constexpr const char* kRouteQualificationMatrixId =
    "cyxwiz-route-qualification-v1";
inline constexpr const char* kRoutePerformanceBenchmarkId =
    "cyxwiz-dense-compute-v1";
inline constexpr int kRouteQualificationOperationCount =
    0
#define CYXWIZ_ROUTE_OPERATION(name) + 1
#include "arrayfire_route_operations.def"
#undef CYXWIZ_ROUTE_OPERATION
    ;

// Whether the Engine suggests this backend for training. Longer runs on
// ArrayFire's oneAPI can give wrong results or stop (docs/known-issues.md),
// which Verify's short checks do not see, so no suggestion names it.
inline constexpr bool SuggestedForTraining(DeviceType type) {
    return type != DeviceType::ONEAPI;
}
inline constexpr const char* kOneApiLeftOut =
    "oneAPI is left out: longer training runs on it can give wrong results.";

inline const char* RouteQualificationEvidenceLabel(
    std::string_view matrix_id) {
    if (matrix_id.empty()) return "Not available";
    if (matrix_id == kRouteQualificationMatrixId) {
        return "CyxWiz route qualification v1";
    }
    return "Legacy route qualification evidence";
}

enum class RouteFailureStage {
    None,
    Package,
    BackendLoad,
    Enumeration,
    Identity,
    Activation,
    Operation,
    Numerical,
    StrictTraining,
    Policy,
    Evidence
};

enum class RouteFailureCategory {
    None,
    PackageAbsent,
    PackageInvalid,
    AbiMismatch,
    DependencyMissing,
    ProviderMissing,
    BackendLoadFailed,
    DeviceNotEnumerated,
    IdentityMismatch,
    ActivationFailed,
    BackendSubstitution,
    UnsupportedOperation,
    OperationFailed,
    OutOfMemory,
    NumericalMismatch,
    NonFiniteResult,
    Timeout,
    ChildProcessCrash,
    NativeFallback,
    ResidencyViolation,
    PolicyBlocked,
    Cancelled,
    EvidenceStale,
    MalformedEvidence
};

struct RouteFailureDiagnostic {
    RouteFailureStage stage = RouteFailureStage::None;
    RouteFailureCategory category = RouteFailureCategory::None;
    std::string operation;
    std::string probe_stage;
    int error_code = 0;
    int timeout_ms = 0;
    std::string observed_fact;
    std::string bounded_interpretation;
    std::string recommended_action;
    std::string evidence_id;
};

// What Verify found for one provider entry of the registry of record on a
// GPU route (a Shipped or Experimental entry that names a provider), checked
// in the same probe process after every route operation passed. Never part
// of the route's own verdict: a provider that fails, hangs or crashes there
// leaves the route certified.
enum class ComputePathEvidenceResult {
    Verified,    // took its reference requests and matched ArrayFire's CPU backend
    Failed,      // served the device and did not meet the entry
    TimedOut,    // its check did not finish in time
    Crashed,     // its check ended the probe process
    Absent,      // no provider serves the device for the family (reason says why)
    NotChecked,  // the check could not be made, or the probe ended before it
};

// One size of Verify's speed measure of the fused small-network kernels
struct FusedSpeedEvidencePoint {
    std::uint64_t work = 0;     // rows x weights of the network in one call
    double fused_ms = 0.0;      // a training step's calls on the provider; 0: it did not take the size
    double arrayfire_ms = 0.0;  // the same as the layers on ArrayFire; 0: not timed
};

// Where the fused small-network kernels stop being faster than ArrayFire on
// the route's device, measured by Verify after the fused MLP check passed
// (cyxwiz::FusedSpeedMeasure in the backend). Only on that entry; an
// optional key of the evidence file ("fused_speed"): older files have none.
struct FusedSpeedEvidence {
    // FusedSpeedBoundName: "crossed" (between two sizes, interpolated),
    // "faster_at_every_size" (the largest timed: a lower bound),
    // "slower_at_every_size" (the smallest: an upper bound); empty or "none"
    // when not measured
    std::string bound;
    std::uint64_t faster_up_to = 0;  // rows x weights; 0 when not measured
    double measure_ms = 0.0;
    std::vector<FusedSpeedEvidencePoint> points;
    std::string note;  // why not measured, or what limited it

    bool Measured() const { return faster_up_to > 0 && !bound.empty() && bound != "none"; }
    bool Empty() const { return bound.empty() && faster_up_to == 0 && points.empty() && note.empty(); }
};

struct ComputePathEvidence {
    std::string family;       // GpuOperationFamilyName ("recurrent")
    std::string provider_id;  // the entry's provider
    std::string status;       // ComputePathStatusName ("shipped", "experimental")
    ComputePathEvidenceResult result = ComputePathEvidenceResult::NotChecked;
    std::string reason;       // BackendFallbackReasonName; empty when Verified
    std::string stage;        // the check step that decided; empty when Verified
    std::string detail;
    double largest_difference = 0.0;  // relative to the reference's largest value
    double check_ms = 0.0;
    // The provider module checked: its file name, Version(), ABI and SHA-256
    std::string module_file;
    std::string module_version;
    int module_abi = 0;
    std::string module_sha256;
    // The fused MLP entry, Verified: its kernels' speed beside ArrayFire here
    FusedSpeedEvidence fused_speed;
};

const char* ComputePathEvidenceResultName(ComputePathEvidenceResult result);
// The result a name stands for; NotChecked for a name this build does not
// know (a newer Engine's), so such evidence is never read as a pass or a veto.
ComputePathEvidenceResult ParseComputePathEvidenceResult(std::string_view name);
// One entry as a JSON object on one line: its form in the evidence file's
// compute_paths and on the probe's provider_result_json lines.
std::string ComputePathEvidenceJson(const ComputePathEvidence& evidence);
// Parses one entry; false with why when `text` is not one.
bool ParseComputePathEvidenceJson(std::string_view text, ComputePathEvidence& evidence, std::string& error);

struct RouteQualificationRecord {
    DeviceType type = DeviceType::CPU;
    int device_id = 0;
    std::string physical_fingerprint;
    std::string provider;
    std::string driver_version;
    std::string runtime_version;
    // Signed pack that supplied this route. CPU routes use base_pack_id.
    std::string pack_id;
    int operation_count = 0;
    int pass_count = 0;
    int unavailable_count = 0;
    int failure_count = 0;
    int timeout_count = 0;
    int crash_count = 0;
    // Operations skipped after the route's first failure decided its verdict.
    int not_run_count = 0;
    bool certified = false;
    std::string display_name;
    DeviceKind device_kind = DeviceKind::Unknown;
    bool device_kind_known = false;
    std::string identity_source;
    RouteFailureDiagnostic failure;
    std::string benchmark_id;
    int benchmark_sample_count = 0;
    int benchmark_iterations_per_sample = 0;
    double benchmark_median_iteration_ms = 0.0;
    std::string benchmark_message;
    // One per provider entry checked on this route (GPU routes only). An
    // optional key of the evidence file: older files have none.
    std::vector<ComputePathEvidence> compute_paths;
};

// The better of two verified paths for training: the faster one in Verify's
// measure, a measured one before one that is not, else CUDA, OpenCL, CPU.
inline int TrainingPreferenceRank(DeviceType type) {
    switch (type) {
        case DeviceType::CUDA: return 0;
        case DeviceType::OPENCL: return 1;
        case DeviceType::CPU: return 2;
        case DeviceType::ONEAPI: return 3;
        default: return 4;
    }
}
inline bool BetterForTraining(DeviceType type, double median_ms, DeviceType than, double than_median_ms) {
    if (median_ms > 0.0 && than_median_ms > 0.0) return median_ms < than_median_ms;
    if ((median_ms > 0.0) != (than_median_ms > 0.0)) return median_ms > 0.0;
    return TrainingPreferenceRank(type) < TrainingPreferenceRank(than);
}

struct BackendPackQualificationIdentity {
    DeviceType type = DeviceType::CPU;
    std::string pack_id;
};

struct RuntimeQualificationIdentity {
    std::string runtime_set_id;
    std::uint64_t generation = 0;
    std::string base_pack_id;
    std::vector<BackendPackQualificationIdentity> backend_packs;
};

struct RouteQualificationSnapshot {
    int schema = 1;
    std::string matrix_id;
    std::string pack_id;
    std::string runtime_set_id;
    std::uint64_t runtime_generation = 0;
    std::string base_pack_id;
    std::string compute_contract_id;
    std::string operation_manifest_id;
    std::string captured_at;
    std::string report_sha256;
    std::vector<RouteQualificationRecord> routes;
};

struct RouteQualificationLoadResult {
    bool loaded = false;
    std::string matrix_id;
    size_t route_count = 0;
    std::string message;
};

struct RouteQualificationDecision {
    bool qualified = false;
    bool evidence_available = false;
    std::string matrix_id;
    std::string message;
    std::string display_name;
    DeviceKind device_kind = DeviceKind::Unknown;
    bool display_name_available = false;
    bool device_kind_known = false;
    std::string identity_source;
    RouteFailureDiagnostic failure;
};

enum class RouteTrainingAuthorizationStatus {
    Ready,
    NoEvidence,
    MatrixRejected,
    DiagnosticOnly
};

struct RouteTrainingAuthorizationDecision {
    RouteTrainingAuthorizationStatus status =
        RouteTrainingAuthorizationStatus::NoEvidence;
    bool authorized = false;
    std::string message;
    RouteFailureDiagnostic failure;
};

RouteQualificationLoadResult LoadAndInstallRouteQualificationSnapshot(
    const std::filesystem::path& path);
bool SaveRouteQualificationSnapshotAtomic(
    const std::filesystem::path& path,
    const RouteQualificationSnapshot& snapshot,
    std::string& error);
// The same text without a file, for a process that trains for this one.
// Empty, with `error`, for a snapshot that no file could hold either.
std::string RouteQualificationSnapshotJson(
    const RouteQualificationSnapshot& snapshot,
    std::string& error);
bool ParseRouteQualificationSnapshotJson(
    std::string_view text,
    RouteQualificationSnapshot& snapshot,
    std::string& error);
void InstallRouteQualificationSnapshot(RouteQualificationSnapshot snapshot);
void ClearRouteQualificationSnapshot();
std::optional<RouteQualificationSnapshot> GetRouteQualificationSnapshot();
std::optional<RuntimeQualificationIdentity>
ReadActiveRuntimeQualificationIdentity(std::string& error);
std::string RuntimePackIdForRoute(
    const RuntimeQualificationIdentity& identity,
    DeviceType type);
std::string ValidateRuntimeQualificationIdentity(
    const RuntimeQualificationIdentity& identity);
RouteQualificationDecision EvaluateRouteQualification(
    const DeviceInfo& route);
RouteQualificationDecision EvaluateRouteQualification(
    const DeviceInfo& route,
    const std::optional<RouteQualificationSnapshot>& snapshot);
RouteTrainingAuthorizationDecision EvaluateRouteTrainingAuthorization(
    const DeviceInfo& route,
    const RouteQualificationDecision& qualification);
const char* RouteTrainingAuthorizationStatusName(
    RouteTrainingAuthorizationStatus status);
const char* RouteFailureStageName(RouteFailureStage stage);
const char* RouteFailureCategoryName(RouteFailureCategory category);

}  // namespace cyxwiz
