#pragma once

// The Audio Augmentation node (TOFIX251 251.9, D15): what a training pass
// changes in each Train clip, drawn per (run seed, epoch, row id) so a resumed
// run, SkipBatches and a replayed epoch draw the same; Validation and Test
// clips are never changed. Each step has its own probability per clip:
//
// - gain: the waveform times 10^(g / 20), g drawn in [gain_min_db,
//   gain_max_db] (torchaudio.functional.gain);
// - noise: Gaussian noise at an SNR drawn in [snr_min_db, snr_max_db] over the
//   clip's own samples (torchaudio.functional.add_noise); a silent clip is
//   left as it is;
// - frequency masks: freq_masks bands of up to freq_mask_bins bins set to 0;
// - time masks: time_masks spans of up to time_mask_frames frames set to 0,
//   inside the clip's own frames (torchaudio's mask_along_axis).
//
// Gain then noise run on the waveforms before the feature node; the masks on
// the features after Normalize, so a masked value is the scaled features' 0
// (the mean with Normalize, 0 without). Everything runs on the run's
// ArrayFire device (cyxwiz/audio_dsp.h); the draws are scalars made on the
// host and uploaded with the batch (a few numbers a clip), the noise is made
// on the device from its key.

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace af {
class array;
}

namespace cyxwiz {

struct AudioAugmentationSpec {
    float gain_probability = 0.5f;
    float gain_min_db = -6.0f;
    float gain_max_db = 6.0f;
    float noise_probability = 0.5f;
    float snr_min_db = 10.0f;
    float snr_max_db = 30.0f;
    float freq_mask_probability = 0.5f;
    int freq_masks = 1;
    int freq_mask_bins = 10;
    float time_mask_probability = 0.5f;
    int time_masks = 1;
    int time_mask_frames = 20;

    // Gain or noise: the batches need the recordings' waveforms (the prepared
    // set keeps waveforms and the features are computed per batch).
    bool OnWaveforms() const { return gain_probability > 0.0f || noise_probability > 0.0f; }
    // Frequency or time masks: they run on the features, which the prepared
    // set can keep.
    bool OnFeatures() const {
        return (freq_mask_probability > 0.0f && freq_masks > 0) || (time_mask_probability > 0.0f && time_masks > 0);
    }
};

// Why masks cannot run when no feature node is on the path (the model reads
// the raw waveform): the Compile error's and the batcher's words.
inline constexpr const char* kAudioMasksNeedFeaturesMessage =
    "frequency and time masks are measured in bins and frames, and with no Spectrogram, Mel Spectrogram or MFCC "
    "node the model reads the raw waveform: add one after the Data Loader, or set both mask probabilities to 0";

// The most masks of each kind a clip takes. The node's parameters are read by
// ReadAudioAugmentationNode (audio_features.h).
inline constexpr int kMaxAudioMasks = 10;

// One clip's waveform draws.
struct AudioWaveformDraws {
    float gain_db = 0.0f;  // 0: no gain
    float snr_db = 0.0f;   // +infinity: no noise
    uint64_t noise_key = 0;
};

// One clip's masks: [first, end) bins and frames; none is empty.
struct AudioMaskDraws {
    std::vector<std::pair<int64_t, int64_t>> bins;
    std::vector<std::pair<int64_t, int64_t>> frames;
};

// The key of manifest row `row`'s draws in the epoch `round`: SplitMix64(
// SplitMix64(round ^ "AUG1") ^ row). Its uniforms (audio::CounterUniform):
// 0 gain applies, 1 gain, 2 noise applies, 3 SNR, 4 frequency masks apply,
// 5 time masks apply, 16 + 2m and 17 + 2m frequency mask m (width, start),
// 1024 + 2m and 1025 + 2m time mask m. The noise has its own key from it.
uint64_t AudioAugmentationKey(uint64_t round, int64_t row);

// The draws of manifest row `row` in the epoch `round` (the batcher's
// (seed << 32) | epoch). `bins`: the features' bins; `own_frames`: the clip's
// own frames (time masks stay inside them).
AudioWaveformDraws DrawAudioWaveform(const AudioAugmentationSpec& spec, uint64_t round, int64_t row);
AudioMaskDraws DrawAudioMasks(const AudioAugmentationSpec& spec, uint64_t round, int64_t row, int64_t bins,
                              int64_t own_frames);

// Gain then noise on waveforms (samples, clips) on the device: clip c is row
// rows[c] with own_samples[c] samples (the rest is padding and stays 0).
// `uploader` names the batcher in the run's copy budget.
af::array AugmentAudioWaveforms(const af::array& waveforms, const std::vector<int32_t>& own_samples,
                                const std::vector<int64_t>& rows, uint64_t round, const AudioAugmentationSpec& spec,
                                const char* uploader);

// The masks on features (bins, frames, clips) on the device. The bins are
// `blocks` blocks of the same width (the feature, then its deltas and
// delta-deltas: AudioFeatureBlocks), then `extra` values that are no bins (a
// loudness, a frequency: AudioFrameValues), which no frequency mask touches: frequency masks are drawn over one block's
// bins, as without deltas, and each band is masked at the same bins of every
// block, so a band is gone from the feature and from its deltas alike (what a
// mask before the deltas would give). torchaudio has no such composition; the
// rule is the Engine's. Time masks cover every bin of their frames.
af::array MaskAudioFeatures(const af::array& features, const std::vector<int32_t>& own_frames,
                            const std::vector<int64_t>& rows, uint64_t round, const AudioAugmentationSpec& spec,
                            size_t blocks, size_t extra, const char* uploader);

// What the node does, for the Console, the trace and Properties: "gain -6 to 6
// dB (p 0.5), noise at 10 to 30 dB SNR (p 0.5), ...", or "nothing".
std::string AudioAugmentationSummary(const AudioAugmentationSpec& spec);

}  // namespace cyxwiz
