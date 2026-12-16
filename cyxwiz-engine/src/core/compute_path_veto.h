#pragma once

// How far one device's failed provider checks reach: the families a veto is
// narrowed to (ApplyComputePathEvidence marks the registry with them; the
// Devices page says the same). Header-only: the installer builds the
// presentation without the training core.

#include "core/route_qualification_snapshot.h"

#include <cyxwiz/gpu_execution_modes.h>

#include <string>
#include <vector>

namespace cyxwiz {

// The families the vetoing checks in `entries` narrow the provider's veto
// to: each check that gave wrong numbers (Failed) in an operation family.
// Empty when the veto covers every op on the device: a check that timed out
// or crashed (the driver itself is in doubt), a failed device probe, or no
// vetoing check at all.
inline std::vector<std::string> NarrowedVetoFamilies(const std::vector<ComputePathEvidence>& entries) {
    std::vector<std::string> families;
    for (const auto& entry : entries) {
        if (entry.result == ComputePathEvidenceResult::TimedOut || entry.result == ComputePathEvidenceResult::Crashed)
            return {};
        if (entry.result != ComputePathEvidenceResult::Failed) continue;
        if (entry.family.empty() || entry.family == GpuOperationFamilyName(GpuOperationFamily::DeviceProbe))
            return {};
        families.push_back(entry.family);
    }
    return families;
}

}  // namespace cyxwiz
