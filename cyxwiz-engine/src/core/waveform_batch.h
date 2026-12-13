#pragma once

// The decoded clips of one batch as one tensor: what audio features (and any
// batch transform before them) compute on. Clips are decoded on the host,
// uploaded once, and resampled on the device.

#include <cyxwiz/audio_processing.h>
#include <cyxwiz/tensor.h>

#include <cstddef>
#include <cstdint>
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
// calling thread's ArrayFire device.
WaveformBatch MakeWaveformBatch(const char* batcher, const std::vector<AudioData>& clips,
                                std::vector<int64_t> row_ids, int sample_rate, int64_t samples);

}  // namespace cyxwiz
