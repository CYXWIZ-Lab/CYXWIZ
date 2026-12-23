#pragma once

// A sound on screen: Play / Stop with where it is, its waveform with the
// playhead, and its Mel as a picture. The Speak window and the Asset Browser's
// clip preview draw with it. The pictures are made once per sound, width and
// theme, not per frame.

#include "../core/audio_player.h"
#include "../core/sound_presentation.h"
#include "ui_tokens.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace cyxwiz {

class SoundView {
public:
    SoundView() = default;
    ~SoundView();
    SoundView(const SoundView&) = delete;
    SoundView& operator=(const SoundView&) = delete;

    // Another sound or another Mel is shown from now on.
    void SoundChanged() { fitted_.low.clear(); }
    void MelChanged() { mel_stale_ = true; }

    // The Play / Stop button, "0.50 / 0.80 s" after it, and under them why the
    // sound could not be played. `id` names the sound to the player.
    static void PlayRow(AudioPlayer& player, const std::string& id,
                        const std::shared_ptr<const std::vector<float>>& samples, int sample_rate);
    // Scaled to its peak. `position`: the playhead, in seconds; below 0: none.
    void Waveform(const WaveformPeaks& peaks, double length, double position, float height);
    void MelImage(const MelPicture& mel, float height);

private:
    void ReleaseMel();

    WaveformPeaks fitted_;
    float fitted_width_ = 0.0f;
    uint32_t mel_texture_ = 0;
    bool mel_stale_ = true;
    ImVec4 mel_scale_[4] = {};  // the theme's, when the texture was made
};

}  // namespace cyxwiz
