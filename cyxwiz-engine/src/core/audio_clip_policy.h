#pragma once

// The clip policy of an audio Data Input (TOFIX251 251.7, D13): which samples of
// each recording a batch reads and how long a clip is. Head, Centre and Random
// cut every recording to the length cap, or pad a shorter one with zeros after
// its end; Random draws the window's place for Train rows from the epoch's seed
// and the row id alone (so a resumed run, and SkipBatches, draw the same
// windows), and gives Validation and Test the centre. Whole reads every
// recording whole; a batch is padded to its longest clip. Each clip's own
// length goes with the batch, so padding reaches neither the statistics nor the
// layers that read lengths.

#include "audio_clip_mode.h"
#include "audio_manifest.h"
#include "data_registry.h"

#include <cyxwiz/audio_dsp.h>

#include <cstdint>

namespace cyxwiz {

// A recording's samples to read, at the Data Input's rate: from `first`,
// `samples` of them (at most the recording's).
struct AudioClipWindow {
    int64_t first = 0;
    int64_t samples = 0;
};

// The layers that read each clip's own length in Whole clip mode
// (sequence_length_readers.h), in words: the Data Input's clip-length hover
// and Compile's Whole clip warning say the same.
inline constexpr char kWholeClipLengthReaders[] =
    "LSTM, GRU, RNN, the attention layers, Conv1D, Max / Avg Pool 1D, a Batch Norm between them and Global Avg / Max "
    "Pool";

// The window of a recording of `total` samples at the Data Input's rate.
// `cap`: the length cap in samples (Head, Centre, Random). `train`: a Train
// row of a training pass (Random draws only for it). `seed`: the epoch's;
// `row`: the manifest row.
AudioClipWindow AudioClipWindowOf(AudioClipMode mode, int64_t total, int64_t cap, bool train, uint64_t seed,
                                  int64_t row);

// The samples a recording gives at `rate` (its decoded frames, resampled).
int64_t RecordingSamples(const AudioManifestRow& row, int rate);

// The clip length of a set: the length cap, or in Whole mode its longest usable
// recording. The compiler's shapes take it; a Whole batch is as long as its own
// longest clip.
int64_t AudioSetClipSamples(const DataRegistry::AudioDatasetEntry& entry);

// The shortest usable recording of a set, in samples at its rate (0 when none
// is known). In Whole mode it is the shortest clip a batch can hold: the
// compiler checks that the model leaves it a step.
int64_t AudioSetShortestSamples(const DataRegistry::AudioDatasetEntry& entry);

// Usable recordings longer than the length cap (Head, Centre and Random cut
// them).
size_t AudioClipsLongerThanCap(const DataRegistry::AudioDatasetEntry& entry);

// The fewest samples a clip has for `spec` to give it one frame: n_fft / 2 + 1
// with centred frames padded by reflection, 1 otherwise centred, n_fft without
// centring. A shorter clip is padded with zeros to it.
int64_t MinimumClipSamples(const audio::AudioFeatureSpec& spec);

}  // namespace cyxwiz
