#pragma once

// What the audio DSP core's sources share (audio_dsp.cpp, audio_synthesis.cpp,
// audio_pitch.cpp).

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

// Refuses what is no batch of real waveforms. float32 (samples, clips); a
// vector is one clip.
af::array AsClips(const af::array& waveforms);

// (samples, clips) -> (n_fft, frames, clips), a frame every `hop` samples.
// Where the hop divides n_fft, a frame is n_fft / hop whole blocks of the
// signal, put one under another: plain copies, which ArrayFire's CPU backend
// makes about 15 times faster than its unwrap (a GPU takes the same time).
af::array FrameClips(const af::array& signals, dim_t frames, dim_t n_fft, dim_t hop);

}  // namespace cyxwiz::audio::detail
