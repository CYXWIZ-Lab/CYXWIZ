#pragma once

// What the Engine does with Verify's provider checks (the compute path
// evidence of route_qualification_snapshot.h): a provider whose check failed,
// timed out or crashed on a device, for the module loaded now, is left out on
// that device (NeuralProviderRegistry::MarkFailedVerification); a check that
// passed for the module loaded now lifts that again. Evidence for another
// module, for a route whose evidence is not current, or that judged nothing
// (absent, not checked) changes nothing. A provider with no evidence is used.
// A Verified fused MLP entry's speed measure, by the same rules, becomes the
// device's measured figure for the fused kernels' size limits
// (fused_work_limit.h, SetMeasuredFusedSpeeds); every other device keeps the
// reference figures.
// Training core only: the installer never compiles or calls it.

#include "core/route_qualification_snapshot.h"

#include <cyxwiz/device.h>

#include <cstddef>
#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace cyxwiz {

// The provider module a device family has in this process: what a check's
// evidence must name to be judged against it.
struct LoadedProviderModule {
    std::string provider_id;
    std::string file;
    std::string version;
    int abi = 0;
    std::string sha256;
};

// The loaded module of a device family; no value when there is none.
using LoadedProviderModuleLookup = std::function<std::optional<LoadedProviderModule>(DeviceType)>;

// The process's own: the backend's provider module identity.
std::optional<LoadedProviderModule> LoadedProviderModuleNow(DeviceType platform);

// What one entry of the evidence did
enum class ComputePathEvidenceUse {
    Vetoed,       // failed, timed out or crashed for this module and device: the provider is left out there
    Verified,     // passed for this module and device: lifts a veto unless another entry vetoed
    OtherModule,  // checked against another module (version, ABI or file): not verified for the loaded one
    StaleRoute,   // the route's evidence is not current for this machine
    NotJudged,    // absent or not checked: no verdict on the provider
};

const char* ComputePathEvidenceUseName(ComputePathEvidenceUse use);

struct ComputePathEvidenceApplied {
    DeviceType type = DeviceType::CPU;
    int device_id = 0;
    std::string family;
    std::string provider_id;
    ComputePathEvidenceResult result = ComputePathEvidenceResult::NotChecked;
    ComputePathEvidenceUse use = ComputePathEvidenceUse::NotJudged;
    std::string why;  // for OtherModule and StaleRoute: what differs
};

struct ComputePathEvidenceSummary {
    std::vector<ComputePathEvidenceApplied> entries;
    // "<provider id> on <device family> device <n>", per provider and device
    std::vector<std::string> left_out;  // marked failed by this evidence
    std::vector<std::string> lifted;    // a mark taken off by this evidence

    size_t Count(ComputePathEvidenceUse use) const;
    // One line for the log, at Info: what was applied and what was not.
    std::string OutcomeLine() const;
};

// Applies the provider evidence of every GPU route of `snapshot` that is
// current for this machine (EvaluateRouteQualification against the route in
// `devices`, the discovered routes) to the provider registry, and its fused
// kernels' speed measures to the size-limit lookup (replacing the last
// apply's). Call it between runs: a mark takes effect at once for every
// reader of the registry.
ComputePathEvidenceSummary ApplyComputePathEvidence(const RouteQualificationSnapshot& snapshot,
                                                    const std::vector<DeviceInfo>& devices,
                                                    const LoadedProviderModuleLookup& loaded = LoadedProviderModuleNow);

// What the process's last ApplyComputePathEvidence did, entry by entry (the
// provider lines of Preferences > Devices); empty before the first.
std::vector<ComputePathEvidenceApplied> LastAppliedComputePathEvidence();

}  // namespace cyxwiz
