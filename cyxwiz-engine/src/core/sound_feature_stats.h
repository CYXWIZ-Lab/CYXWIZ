#pragma once

// What Profile says about the features of an audio dataset: their mean and
// spread on the training recordings, as Normalize's Per bin measures them,
// and the prepared sets of the project's cache/audio, by what their files say
// of themselves (prepared_audio_set.h writes it).

#include "audio_features.h"
#include "data_registry.h"
#include "graph_compiler.h"
#include "sample_split.h"
#include "sound_profile_presentation.h"

#include <functional>
#include <string>
#include <vector>

namespace cyxwiz {

struct SoundFeatureStats {
    std::string error;                  // why there are none
    std::vector<double> mean, std_dev;  // per value of a frame
    int64_t frames = 0;
    size_t measured_on = 0;             // training recordings
    size_t usable = 0;                  // of all
};

// On the calling thread's device: makes the set the graph trains from, or
// opens it, and reads the Train part of `split`. `measuring` is called once
// the set is there. Never throws; stopped: no error and no numbers.
SoundFeatureStats MeasureSoundFeatures(const DataRegistry::AudioDatasetEntry& entry, const AudioPreprocessingConfig& features,
                                       const SampleSplitSettings& split, const std::function<void()>& measuring,
                                       const std::function<bool()>& stopped);
// The same on the recordings that `train` gives, by their place in the manifest.
// What it throws is the error.
SoundFeatureStats MeasureFeaturesOn(const DataRegistry::AudioDatasetEntry& entry, const AudioPreprocessingConfig& features,
                                    const std::function<std::vector<size_t>()>& train, const std::function<void()>& measuring,
                                    const std::function<bool()>& stopped);

// The key of the set a run with these features trains from, on the calling
// thread's device.
std::string PreparedAudioKeyInUse(const DataRegistry::AudioDatasetEntry& entry, AudioPreprocessingConfig features);

// The sets of cache/audio with as many recordings as `entry` has usable ones:
// the one of the key `in_use` ("": none) first, then the newest.
std::vector<sound_profile::PreparedSet> ListPreparedAudioSets(const DataRegistry::AudioDatasetEntry& entry,
                                                              const std::string& in_use);

// "Mel Spectrogram": the feature node's name as the canvas shows it.
std::string AudioFeatureTitle(const std::string& name);

// "feature=MelSpectrogram n_fft=256 hop=64 n_mels=40 ..." as a line to read:
// "Mel Spectrogram, n_fft 256, hop 64, 40 bands". "waveform": "the sound itself".
std::string PreparedSettingsLine(const std::string& settings);

}  // namespace cyxwiz
