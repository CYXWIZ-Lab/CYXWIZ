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
    // None: no feature node, the model reads the raw waveform (TOFIX251
    // 251.10d); recorded as the feature type "waveform", with no spec.
    AudioFeatureType feature = AudioFeatureType::None;
    audio::AudioFeatureSpec spec;  // with the clips' sample rate and the DSP version
    // The deltas appended to the feature (TOFIX251 251.10c); a record written
    // before them has none.
    AudioDeltas deltas = AudioDeltas::None;
    int delta_win_length = 5;
    // Pre-emphasis, PCEN, the extra values, and what a Kaldi Filterbank and
    // Chroma are made with (TOFIX251 251.21c); a record written before them
    // has none.
    AudioFeatureOptions options;
    // 0: the recordings are not loaded, so their rate and length are not
    // known. Whole clip mode: the set's longest recording, not compared (each
    // batch has its own length).
    int64_t clip_samples = 0;
    // What this Engine does with every recording, by name: a build that does
    // otherwise writes other names, and the two do not pass for each other.
    std::string channels = "average";      // several channels become their average
    // The clip mode (AudioClipModeWord: head, centre, random or whole). Each
    // clip's frames are computed as if it were alone and the frames after
    // them are 0 (TOFIX251 251.7). An older Engine wrote "start_zero_pad":
    // the first clip_samples, the zeros after a shorter recording read as
    // part of it.
    std::string clip = "head";
    // The graph's Normalize after the features, by its statistics: none, same,
    // per_bin or per_clip (TOFIX251 251.7: nothing is scaled unless a node
    // says so). An older Engine wrote "clip": each clip to mean 0 and
    // standard deviation 1 over its frames and padding, whatever the graph.
    std::string normalization = "none";
    // The pitch the model reads beside the feature (TOFIX251 251.20b); unset
    // when it reads none, as in every record written before it.
    std::optional<AudioPitchConfig> pitch;
    // The silence taken out of every recording first (TOFIX251 251.21b); unset
    // when none is, as in every record written before it.
    std::optional<AudioVoiceActivity> voice_activity;
    // The level every recording was brought to; unset when none was, as in
    // every record written before it.
    std::optional<AudioLevel> level;
};

// The run's; unset when it reads no audio (a graph whose data is not audio). Of
// a table, that of the sound the run's own settings are (BindSounds).
std::optional<AudioPreparation> RunAudioPreparation(const TrainingConfiguration& config);
// That of a table's pin of sounds; unset when nothing reads its sounds.
std::optional<AudioPreparation> PinAudioPreparation(const TrainingConfiguration& config, const std::string& pin);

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
