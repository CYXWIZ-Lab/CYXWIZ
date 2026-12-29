#pragma once

// The Studio Debugger's layer capture control (TOFIX178 6.2d, approved
// Capture mockup): what a capture setting means for a run, the toolbar's
// one-word summary, the epochs a training run snapshots and the tensor plan. Pure: no ImGui, no device.

#include "engine_config.h"
#include "layer_capture_plan.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cyxwiz::layer_capture {

// Whether a run captures anything: the When choice covers it (Training also
// covers Local Debug runs) and at least one of activations, parameters and
// gradients is ticked.
bool CapturesAnything(const core::StudioDebuggerConfig& settings, bool for_training);

// Samples a capture runs: 1, or a batch of core::kLayerCaptureBatchSamples.
size_t CaptureSamples(const core::StudioDebuggerConfig& settings);

// "off", "Local Debug runs", "every 5 epochs" (for the toolbar button).
std::string Summary(const core::StudioDebuggerConfig& settings);

// The epochs a run of `epochs` epochs snapshots: every `every`, and the last.
std::vector<int> SnapshotEpochs(int every, int epochs);

}  // namespace cyxwiz::layer_capture
