#pragma once

// The sound a batch's features were made from (PreparedAudioReader::
// ClipFeatures), for a graph that reads it beside them (TOFIX251 251.21d).

#include <arrayfire.h>

#include <cstdint>
#include <vector>

namespace cyxwiz {

struct AudioClipWaves {
    af::array sound;           // (samples, clips): after the Audio Augmentation's steps on waveforms
    af::array clean;           // the same clips with their gain alone: no noise, no room
    std::vector<int32_t> own;  // each clip's own samples; 0 after them
};

}  // namespace cyxwiz
