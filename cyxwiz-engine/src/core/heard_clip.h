#pragma once

// One recording as a run's model gets its sound: at the Data Input's rate,
// without its silence when the graph has a Voice Activity node, and cut by the
// Clips setting, with the functions that make the prepared audio set
// (prepared_audio_set.h). A Random window is shown at its centre, as
// Validation hears it; the Audio Augmentation's steps, drawn anew every epoch,
// are left out. Read on a worker; no ImGui here.

#include "clip_preview.h"
#include "data_registry.h"
#include "graph_compiler.h"

#include <cstddef>
#include <optional>
#include <string>

namespace cyxwiz {

struct HeardClip {
    clip::Sound sound;  // `error` says why there is none; the first minute of it (`cut`)
    std::string what;   // what was done: "Read at 16 kHz. Cut to its first 1.00 s."
};

// Manifest row `row` of `entry`, on the calling thread's device. Never throws.
HeardClip HearClip(const DataRegistry::AudioDatasetEntry& entry, const std::optional<AudioVoiceActivity>& activity, size_t row);

}  // namespace cyxwiz
