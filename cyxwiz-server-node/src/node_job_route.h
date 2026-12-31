#pragma once

// The compute route a node trains jobs on, for admission and for the job's
// own thread.
//
// ArrayFire's active backend is per thread. The daemon activates its route at
// startup on the main thread; a gRPC handler or job thread that never
// activated one reports ArrayFire's default (oneAPI on an Intel-only machine,
// found 2026-11-11 on the Dell: admission saw arrayfire_oneapi:0 while the
// node had activated and verified arrayfire_opencl:0). So the route comes
// from what the process chose, never from Device::GetCurrentDevice().

#include "core/execution_device_preferences.h"
#include "core/lent_devices.h"
#include "core/route_qualification_snapshot.h"

#include <cyxwiz/device.h>

#include <algorithm>
#include <optional>

namespace cyxwiz::servernode {

// The machine's saved compute preference, else the device the daemon
// activated at startup, when the owner lends that device; else the best path
// on a device the owner lends. Empty when none is known.
inline std::optional<ProcessDeviceSelection> NodeJobRoute() {
    std::optional<ProcessDeviceSelection> own = Device::GetProcessDevice();
    if (const auto saved = GetSavedExecutionDeviceSelection()) {
        own = ProcessDeviceSelection{saved->type, saved->device_id};
    }
    const auto lent = core::GetLentPaths();
    if (!lent) return own;
    if (own && std::any_of(lent->begin(), lent->end(), [&](const core::LentPath& path) {
            return path.type == own->type && path.device_id == own->device_id;
        })) {
        return own;
    }
    return ProcessDeviceSelection{lent->front().type, lent->front().device_id};
}

// Whether this machine's check knows that jobs train right on this path
inline bool JobRouteVerified(const ProcessDeviceSelection& route) {
    const auto snapshot = GetRouteQualificationSnapshot();
    return snapshot && std::any_of(snapshot->routes.begin(), snapshot->routes.end(), [&](const auto& known) {
        return known.certified && known.type == route.type && known.device_id == route.device_id;
    });
}

}  // namespace cyxwiz::servernode
