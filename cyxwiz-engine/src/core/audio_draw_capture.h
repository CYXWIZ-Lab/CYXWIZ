#pragma once
#include "audio_augmentation.h"

namespace cyxwiz {
// Optional producer-thread tap. Take ownership of the existing CPU decisions
// only after the device inputs have been assembled. Never generate new draws.
struct AudioDrawCapture {
    inline static thread_local AudioDrawCapture* active = nullptr;
    AudioDrawCapture* prior = active;
    std::vector<AudioWaveformDraws> waveform;
    std::vector<AudioMaskDraws> masks;
    AudioDrawCapture() { active = this; }
    ~AudioDrawCapture() { active = prior; }
    AudioDrawCapture(const AudioDrawCapture&) = delete;
    AudioDrawCapture& operator=(const AudioDrawCapture&) = delete;
};
} // namespace cyxwiz
