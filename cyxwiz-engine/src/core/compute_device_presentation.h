#pragma once

// One presentation of compute routes for every verification screen (Engine
// Preferences > Compute devices, Installer > Verification). It groups exact
// routes under the physical device they run on, maps evidence to one shared
// status vocabulary, and keeps every fact the older views showed in Details.
// Pure data in, data out: no ImGui, no global state, no backend DLL calls.

#include "compute_path_evidence.h"
#include "route_qualification_snapshot.h"

#include <cstddef>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cyxwiz {

enum class ComputeRouteStatus {
    Verified,
    NotVerifiedYet,
    Failed,
    NotSupported,
    NeedsDriverUpdate,
    Verifying
};

const char* ComputeRouteStatusName(ComputeRouteStatus status);

// Engine-only context for a route; the installer leaves it unset.
struct ComputeRouteSelectionState {
    bool active_run = false;
    bool last_run = false;
    bool active = false;
    bool next_run = false;
    bool saved = false;
    bool selected = false;
    bool training_authorized = false;
    std::string training_authorization;   // status name
    std::string qualification_message;
    std::string authorization_message;
};

// Where a Verify run is (RouteQualificationProgress as plain data): the
// route's operations, then, on a GPU, the checks of its provider.
struct ComputeVerifyProgress {
    std::string backend;   // "cuda"
    int device_id = -1;
    size_t route_index = 0;
    size_t route_count = 0;
    size_t operation_index = 0;
    size_t operation_count = 0;
    std::string operation;
    // While the provider is checked (every operation passed): the check that
    // runs, 1-based, of how many; count 0 before
    std::string provider_id;
    std::string provider_family;
    size_t provider_check_index = 0;
    size_t provider_check_count = 0;
};

// The line under Verify all while it runs:
// "Verifying cuda device 0: checking the NVIDIA provider: attention (3 of 9);
//  the 23 operations passed (route 1 of 2)"
std::string ComputeVerifyProgressText(const ComputeVerifyProgress& progress);

struct ComputeRouteInput {
    DeviceType type = DeviceType::CPU;
    int device_id = 0;
    // Present when this process enumerated the route (Engine).
    std::optional<DeviceInfo> device;
    // Present when saved verification results cover the route.
    std::optional<RouteQualificationRecord> evidence;
    // When the evidence was saved (the snapshot's captured_at).
    std::string checked_at;
    // Engine only: what the Engine did with the route's provider checks
    // (ApplyComputePathEvidence). Empty in the installer, which never applies
    // them, and before the Engine applied new evidence.
    std::vector<ComputePathEvidenceApplied> provider_use;
    // Engine only, for the route being verified.
    std::optional<ComputeVerifyProgress> verify_progress;
    // CUDA only: the compute capability (major * 10 + minor, 61 = 6.1) the
    // Engine's device enumeration read (CudaComputeCapability), before any
    // Verify; 0 when not known (the installer, which does not enumerate).
    int cuda_compute_capability = 0;
    // Installed pack that supplies the route, e.g. "CUDA pack · 1.6 GiB".
    std::string pack_label;
    std::optional<ComputeRouteSelectionState> selection;
    bool verifying = false;
    bool verification_allowed = true;
    // False when the evidence names a pack that is not the active one.
    bool pack_active = true;
};

using ComputeDetail = std::pair<std::string, std::string>;

// What a GPU route's provider line says
enum class ComputeProviderState {
    Verified,       // every check that judged passed
    Failed,         // a check failed: left out on the device
    TimedOut,       // a check did not finish: left out on the device
    Crashed,        // a check ended the check process: left out on the device
    Verifying,      // Verify runs on the route now
    NotCheckedYet,  // no check judged it (none made yet, or none could be)
    NotInstalled,   // no provider serves the device: ArrayFire runs every layer
    OtherModule     // checked with another module than the one loaded now
};

// One check of the provider, under Details
struct ComputeProviderCheckRow {
    std::string what;                // "Attention"
    std::string result;              // "Verified", "Failed: wrong result"
    ComputeRouteStatus status = ComputeRouteStatus::NotVerifiedYet;  // colour
    std::string largest_difference;  // "1.2e-06"; empty when not compared
    std::string check_time;          // "4.26 s"; empty when it did not run
    std::string detail;              // why, when it did not verify
};

// A GPU route's provider: one line on the surface (what it runs, or what
// failed and the fix), the module and every check under Details. Never on a
// processor route.
struct ComputeProviderView {
    ComputeProviderState state = ComputeProviderState::NotCheckedYet;
    ComputeRouteStatus status = ComputeRouteStatus::NotVerifiedYet;  // colour and icon
    std::string name;        // "NVIDIA provider 0.8.0", "OpenCL provider 0.9.0 (experimental)"
    std::string state_text;  // "verified", "failed its check"
    std::string text;        // second line; may be empty
    std::string badge;       // "Provider failed" beside the route's badges, or empty
    std::vector<ComputeDetail> details;  // Provider, Result, Module file, Version...
    std::vector<ComputeProviderCheckRow> checks;
    std::string checks_note;
};

struct ComputeRouteView {
    DeviceType type = DeviceType::CPU;
    int device_id = 0;
    std::string route_label;   // "CUDA", "OpenCL", "oneAPI", "CPU"
    std::string pack_label;
    ComputeRouteStatus status = ComputeRouteStatus::NotVerifiedYet;
    std::string summary;
    std::vector<std::string> badges;
    std::vector<ComputeDetail> details;
    // GPU routes whose device family has a provider; empty otherwise
    std::optional<ComputeProviderView> provider;
    bool can_verify = false;
    std::string verify_label;
    std::string verify_hover;
    bool selectable = false;
    bool recommended = false;
};

struct ComputeDeviceCard {
    std::string key;
    std::string title;
    std::string subtitle;
    std::string recommended_route;   // empty when none is verified
    std::string recommendation_reason;
    std::vector<ComputeRouteView> routes;
};

struct ComputeFastestRoute {
    DeviceType type = DeviceType::CPU;
    int device_id = 0;
    double median_iteration_ms = 0.0;
};

std::vector<ComputeDeviceCard> BuildComputeDeviceCards(
    const std::vector<ComputeRouteInput>& routes,
    const std::optional<ComputeFastestRoute>& fastest = std::nullopt);

// Routes as the installer sees them: only saved evidence, no enumeration.
std::vector<ComputeRouteInput> ComputeRouteInputsFromEvidence(
    const RouteQualificationSnapshot& snapshot);

}  // namespace cyxwiz
