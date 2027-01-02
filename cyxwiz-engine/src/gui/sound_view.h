#pragma once

// A sound on screen: Play / Stop with where it is, its waveform with the
// playhead, and its Mel as a picture. The windows that run a sound model and
// the Asset Browser's clip preview draw with it. The pictures are made once per
// sound, width and theme, not per frame.

#include "../core/audio_player.h"
#include "../core/sound_presentation.h"
#include "ui_tokens.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace cyxwiz {

struct SoundFacts;

// A recording's small wave (sound_index.h) at its true level, for a tile or a
// row of many, or a warning sign when it cannot be read. `playing_at`: where it
// plays, in seconds; below 0: it does not.
void DrawSmallWave(const SoundFacts& facts, const ImVec2& at, const ImVec2& size, double playing_at = -1.0);

class SoundView {
public:
    SoundView() = default;
    ~SoundView();
    SoundView(const SoundView&) = delete;
    SoundView& operator=(const SoundView&) = delete;

    // Another sound or another Mel is shown from now on.
    void SoundChanged() { fitted_.low.clear(); }
    void MelChanged() { mel_stale_ = true; }

    using Samples = std::shared_ptr<const std::vector<float>>;
    // Play, or Stop while it plays. `id` names the sound to the player.
    // `icon_only`: its icon alone, for a row of a list of recordings.
    static void PlayButton(AudioPlayer& player, const std::string& id, const Samples& samples, int sample_rate,
                           bool icon_only = false);
    // "0.50 / 0.80 s", where the sound is, and under it why it could not be played.
    static void PlayTime(const AudioPlayer& player, const std::string& id, const Samples& samples, int sample_rate);
    // The two on one line.
    static void PlayRow(AudioPlayer& player, const std::string& id, const Samples& samples, int sample_rate);
    // Scaled to its peak. `position`: the playhead, in seconds; below 0: none.
    // `times`: a line of them under it; a row of a list has its length instead.
    void Waveform(const WaveformPeaks& peaks, double length, double position, float height, bool times = true);
    // `from`, `to`: the part of its width shown, 0 to 1.
    void MelImage(const MelPicture& mel, float height, float from = 0.0f, float to = 1.0f);

private:
    void ReleaseMel();

    WaveformPeaks fitted_;
    float fitted_width_ = 0.0f;
    uint32_t mel_texture_ = 0;
    bool mel_stale_ = true;
    ImVec4 mel_scale_[4] = {};  // the theme's, when the texture was made
};

}  // namespace cyxwiz
