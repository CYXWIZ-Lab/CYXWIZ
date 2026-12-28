#include "layer_capture_settings.h"

#include <algorithm>

namespace cyxwiz::layer_capture {

using core::LayerCaptureWhen;

bool CapturesAnything(const core::StudioDebuggerConfig& settings, bool for_training) {
    if (settings.capture_when == LayerCaptureWhen::Off) return false;
    if (for_training && settings.capture_when != LayerCaptureWhen::Training) return false;
    return settings.capture_activations || settings.capture_parameters || settings.capture_gradients;
}

size_t CaptureSamples(const core::StudioDebuggerConfig& settings) {
    return settings.capture_batch ? static_cast<size_t>(core::kLayerCaptureBatchSamples) : 1;
}

std::string Summary(const core::StudioDebuggerConfig& settings) {
    if (!CapturesAnything(settings, false)) return "off";
    if (settings.capture_when == LayerCaptureWhen::LocalDebug) return "Local Debug runs";
    const int every = std::max(1, settings.capture_every_epochs);
    return every == 1 ? std::string("every epoch") : "every " + std::to_string(every) + " epochs";
}

std::vector<int> SnapshotEpochs(int every, int epochs) {
    std::vector<int> out;
    if (epochs < 1) return out;
    every = std::max(1, every);
    for (int64_t e = every; e <= epochs; e += every) out.push_back(static_cast<int>(e));
    if (out.empty() || out.back() != epochs) out.push_back(epochs);
    return out;
}

}  // namespace cyxwiz::layer_capture
