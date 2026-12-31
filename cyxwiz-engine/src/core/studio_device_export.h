#pragma once
#include "studio_controlled_replay.h"
#include "studio_device_presentation.h"

namespace cyxwiz::device_compare {
struct Settings {
    Target a, b{Route::CUDA};
    int single_node = -1;
};
struct Progress {
    std::atomic_bool cancel{false};
    std::atomic_int step{0};
};
Result Evaluate(const StudioRecording&, controlled::Source, Settings, Progress&);
Result Read(const controlled::Request&, Settings, Progress&);
} // namespace cyxwiz::device_compare
