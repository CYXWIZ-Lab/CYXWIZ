#pragma once

// The decoded clips of one batch as one tensor: what audio features (and any
// batch transform before them) compute on. Clips are decoded on the host,
// uploaded once, and resampled on the device.

#include <cyxwiz/audio_processing.h>
#include <cyxwiz/tensor.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <vector>

namespace cyxwiz {

struct WaveformBatch {
    Tensor waveform;              // Float32 [B, T] at sample_rate, zeros after each clip's end
    Tensor lengths;               // Int32 [B]: each clip's own samples, at most T
    int32_t sample_rate = 0;      // Hz, every clip
    std::vector<int64_t> row_ids; // the dataset row of each clip
};

// `clips` (AudioProcessing::ReadAudio: one channel at the file's own rate), each
// at least one sample and at a rate ValidateResample takes to `sample_rate`,
// as one batch of `samples` samples: a longer clip is cut, a shorter one padded
// with zeros. The clips go up in one upload, recorded under `batcher`; those at
// another rate are resampled there, one product per distinct rate, on the
// calling thread's ArrayFire device. `skips` (empty: none): each clip's first
// skips[i] samples after resampling are left out, as ReadClipWindow says.
WaveformBatch MakeWaveformBatch(const char* batcher, const std::vector<AudioData>& clips,
                                std::vector<int64_t> row_ids, int sample_rate, int64_t samples,
                                const std::vector<int64_t>& skips = {});

// A recording's window at `sample_rate`: its samples from `first` (at that
// rate), `samples` of them (0: to its end), as the whole recording resampled
// holds them there. A file at another rate is decoded from the block before
// the window that the resampling filter reaches (audio::ResampleWindowOf), and
// `skip` gets the resampled samples before the window, for MakeWaveformBatch
// to leave out; a long recording still costs only its window. Invalid, with
// the reason, as AudioProcessing::ReadAudio.
AudioData ReadClipWindow(const std::filesystem::path& file, int file_rate, int64_t first, int64_t samples,
                         int sample_rate, int64_t& skip);

// A whole recording as its windows are read: one channel at `sample_rate`.
// Decoded, resampled on the calling thread's device and brought back a minute
// at a time, so nothing but the sound itself grows with its length. `facts`:
// AudioProcessing::CheckAudio's of the file. `go_on` is asked before each
// minute with those read and all there are; false ends it, with an empty
// result. Throws with the file's name and what is wrong.
std::vector<float> ReadWholeRecording(const char* reader, const std::filesystem::path& file, const AudioFileFacts& facts,
                                      int sample_rate, const std::function<bool(int done, int count)>& go_on = {});

}  // namespace cyxwiz
