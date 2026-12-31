#pragma once

// What each step of a recording graph's recipe makes of one recording, to see
// and to hear: the functions that prepare a set and augment a batch
// (recording_steps.h, audio_augmentation.h, audio_features.h) on that recording
// alone. Read on a worker; no ImGui here.

#include "clip_preview.h"
#include "data_registry.h"
#include "graph_compiler.h"
#include "heard_clip.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cyxwiz {

// The draws of an Audio Augmentation that are shown.
inline constexpr int kShownSoundDraws = 3;

struct SoundRecipeRequest {
    DataRegistry::AudioDatasetEntry entry;  // the loaded set, with the recordings the graph leaves out
    AudioPreprocessingConfig config;
    // `config` with the steps on whole recordings up to each one of them
    // (sound_recipe::ThroughStep), in their order.
    std::vector<AudioPreprocessingConfig> through;
    size_t row = 0;
};

struct SoundRecipePreview {
    HeardClip original;            // whole, at the set's rate, before any step
    std::vector<HeardClip> after;  // whole, after each of `through`
    HeardClip heard;               // after all of them, cut by the Clips setting: what the features are made from
    // The features of `original` and of `heard` side by side, in one scale:
    // the first `original_share` of the width is the original's. Empty without
    // a feature node.
    MelPicture features;
    float original_share = 0.0f;
    std::string features_error;

    // `heard` as three training batches get it: the Audio Augmentation's steps
    // on the waveform, then the features with its masks on them.
    struct Draw {
        clip::Sound sound;
        MelPicture features;
    };
    std::vector<Draw> draws;
    std::string draws_error;

    size_t Bytes() const;  // of its samples and pictures, about
};

// Never throws. On the calling thread's device.
SoundRecipePreview PreviewSoundRecipe(const SoundRecipeRequest& request);

// What the preview follows from: another key, another preview. Reads every row of
// the set: ask once a compile, not every frame.
std::string SoundRecipeKey(const SoundRecipeRequest& request);

}  // namespace cyxwiz
