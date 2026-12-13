#pragma once

// How an audio run made its model's input (TOFIX251 251.6, D17): decoding, the
// clip, the feature node's spec and the DSP version. Every audio run's
// checkpoint records it (preparation.json, "audio"); Run Test, a warm start and
// a resume compare it with their own and refuse a difference by name, since the
// model would read other values than the ones it learnt from.

#include "audio_features.h"
#include "graph_compiler.h"

#include <nlohmann/json_fwd.hpp>

#include <cstdint>
#include <optional>
#include <string>

namespace cyxwiz {

struct AudioPreparation {
    AudioFeatureType feature = AudioFeatureType::None;
    audio::AudioFeatureSpec spec;  // with the clips' sample rate and the DSP version
    int64_t clip_samples = 0;      // 0: the recordings are not loaded, so their rate and length are not known
    // What this Engine does with every recording, by name: a build that does
    // otherwise writes other names, and the two do not pass for each other.
    std::string channels = "average";      // several channels become their average
    std::string clip = "start_zero_pad";   // the first clip_samples, zeros after a shorter recording
    std::string normalization = "clip";    // each clip's features to mean 0 and standard deviation 1
};

// The run's; unset when it reads no audio features.
std::optional<AudioPreparation> RunAudioPreparation(const TrainingConfiguration& config);

// The first setting that differs, as "the Mel Spectrogram's scale is now log;
// the model trained with db"; empty when they are the same. The sample rate
// and the length are compared only when both are known.
std::string AudioPreparationChange(const AudioPreparation& trained, const AudioPreparation& now);

// Why a model whose checkpoint records `recorded` cannot read what a run of
// `now` makes; empty when it can. A checkpoint of an audio run without the
// record (an older Engine's) is refused: its features were not these.
std::string CheckpointAudioRefusal(const std::optional<AudioPreparation>& recorded, const TrainingConfiguration& now);

nlohmann::json AudioPreparationToJson(const AudioPreparation& preparation);
// Throws when a field is missing or names something this Engine does not know.
AudioPreparation AudioPreparationFromJson(const nlohmann::json& j);

}  // namespace cyxwiz
