#pragma once

// One recording as a run's model gets its sound: at the Data Input's rate,
// after the steps the graph has on whole recordings (recording_steps.h), and cut
// by the Clips setting, with the functions that make the prepared audio set
// (prepared_audio_set.h). A Random window is shown at its centre, as
// Validation hears it; the Audio Augmentation's steps, drawn anew every epoch,
// are left out. Read on a worker; no ImGui here.

#include "clip_preview.h"
#include "data_registry.h"
#include "graph_compiler.h"

#include <cstddef>
#include <string>

namespace cyxwiz {

struct HeardClip {
    clip::Sound sound;  // `error` says why there is none; the first minute of it (`cut`)
    std::string what;   // what was done: "Read at 16 kHz. Cut to its first 1.00 s."
    double rms = 0.0;   // of `sound`, 1 at full scale; 0: silence
};

// Manifest row `row` of `entry`, on the calling thread's device. Of `config` the
// steps on whole recordings are read. Never throws.
HeardClip HearClip(const DataRegistry::AudioDatasetEntry& entry, const AudioPreprocessingConfig& config, size_t row);

// What of `config` a heard clip follows from: another key, another sound.
std::string HeardClipKey(const AudioPreprocessingConfig& config);

}  // namespace cyxwiz
