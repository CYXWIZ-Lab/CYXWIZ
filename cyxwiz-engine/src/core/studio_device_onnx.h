#pragma once
#include "studio_device_presentation.h"

namespace cyxwiz::device_compare {
// Host buffers owned only by the comparison worker. Saved parameters never leave this task.
struct Input {
    std::vector<float> x, weights, bias;
};
void ExportAndRun(Result&, const std::vector<Input>&, Route, const std::atomic_bool&);
bool HasOnnx();
} // namespace cyxwiz::device_compare
