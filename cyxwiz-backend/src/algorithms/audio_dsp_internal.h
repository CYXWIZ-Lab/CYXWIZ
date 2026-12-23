#pragma once

// What the audio DSP core's sources share (audio_dsp.cpp, audio_synthesis.cpp).

#include "cyxwiz/audio_dsp.h"

#include <arrayfire.h>

#include <functional>
#include <string>

namespace cyxwiz::audio::detail {

// Throws std::invalid_argument: "audio DSP: " and the reason.
void Refuse(const std::string& why);

void RequireValid(const AudioFeatureSpec& spec);

// A table (window, filterbank, DCT matrix, inverse filterbank) made once per
// `parameters` and device, then shared.
af::array Cached(const std::string& parameters, const std::function<af::array()>& make);

// The settings the mel filterbank of a spec depends on, as a Cached key.
std::string MelParameters(const AudioFeatureSpec& spec);

}  // namespace cyxwiz::audio::detail
