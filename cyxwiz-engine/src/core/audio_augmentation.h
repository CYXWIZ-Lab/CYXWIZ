#pragma once

// The Audio Augmentation node (TOFIX251 251.9, D15): what a training pass
// changes in each Train clip, drawn per (run seed, epoch, row id) so a resumed
// run, SkipBatches and a replayed epoch draw the same. Validation and Test
// clips stay as recorded, or, when it applies to them too (251.21d), are drawn
// once per row: the same in every epoch and every run. Each step has its own
// probability per clip:
//
// - gain: the waveform times 10^(g / 20), g drawn in [gain_min_db,
//   gain_max_db] (torchaudio.functional.gain);
// - room (TOFIX251 251.21a): the echo of a room recording of the Rooms pin, or
//   of a room the Engine makes (its RT60 and direct-to-echo ratio drawn);
// - recorded noise (251.21a): a piece of one of the Noise pin's recordings at
//   an SNR drawn in [recorded_snr_min_db, recorded_snr_max_db]; it hears no
//   room, a noise recording has its own;
// - noise: Gaussian noise at an SNR drawn in [snr_min_db, snr_max_db] over the
//   clip's own samples (torchaudio.functional.add_noise); a silent clip is
//   left as it is;
// - frequency masks: freq_masks bands of up to freq_mask_bins bins set to 0;
// - time masks: time_masks spans of up to time_mask_frames frames set to 0,
//   inside the clip's own frames (torchaudio's mask_along_axis).
//
// The first four run in this order on the waveforms before the feature node; the masks on
// the features after Normalize, so a masked value is the scaled features' 0
// (the mean with Normalize, 0 without). Everything runs on the run's
// ArrayFire device (cyxwiz/audio_dsp.h); the draws are scalars made on the
// host and uploaded with the batch (a few numbers a clip), the noise is made
// on the device from its key.

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <memory>
#include <utility>
#include <vector>

namespace af {
class array;
}

namespace cyxwiz {

// Where the Room step's echoes come from.
enum class AudioRooms {
    Recorded,  // the Rooms pin's recordings
    Made       // by the Engine (audio::MakeRoomResponses)
};

// Which clips the node changes.
enum class AudioAppliesTo {
    Train,    // Validation and Test clips stay as recorded
    AllParts  // Validation and Test clips too, drawn from kHeldOutAugmentationRound
};
// The round Validation and Test clips are drawn from: no training epoch's
// (AudioEpochOrder::AugmentationRound is a 32-bit seed and an epoch).
inline constexpr uint64_t kHeldOutAugmentationRound = ~uint64_t{0};

struct AudioAugmentationSpec {
    AudioAppliesTo applies_to = AudioAppliesTo::Train;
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

    float recorded_noise_probability = 0.5f;
    float recorded_snr_min_db = 5.0f;
    float recorded_snr_max_db = 25.0f;
    AudioRooms rooms = AudioRooms::Recorded;
    float room_probability = 0.5f;
    // Rooms the Engine makes: the time an echo takes to fall by 60 dB, and how
    // far the direct sound stands above all of the echo.
    float echo_min_s = 0.2f;
    float echo_max_s = 0.8f;
    float direct_min_db = 0.0f;
    float direct_max_db = 12.0f;
    // The datasets of the Data Inputs wired to the Noise and the Rooms pin
    // (Compile writes them: the node does not know its wires); empty: nothing
    // is, and the step is off. The Rooms pin's stays empty when it is not read.
    std::string noise_dataset;
    std::string rooms_dataset;

    bool RecordedNoise() const { return recorded_noise_probability > 0.0f && !noise_dataset.empty(); }
    bool Room() const {
        return room_probability > 0.0f && (rooms == AudioRooms::Made || !rooms_dataset.empty());
    }
    // A step on the waveforms: the batches need them (the prepared set keeps
    // waveforms and the features are computed per batch).
    bool OnWaveforms() const {
        return gain_probability > 0.0f || AddsSound();
    }
    // A step that puts something else into the clip: a noise or a room.
    bool AddsSound() const { return noise_probability > 0.0f || RecordedNoise() || Room(); }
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
// The longest echo a made room can have, in seconds.
inline constexpr float kMaxMadeEchoSeconds = 10.0f;
// The samples of a room's response, recorded or made (audio::AddRoomEcho's limit).
inline constexpr int64_t kMaxRoomSamples = int64_t{1} << 20;

struct AudioManifest;
// Why the Rooms pin's recordings cannot be rooms at `sample_rate`: one longer
// than kMaxRoomSamples, named; empty when all can.
std::string RoomRecordingsRefusal(const AudioManifest& rooms, int sample_rate);
// Why rooms cannot be made for clips at `sample_rate` (echo_max_s); or empty.
std::string MadeRoomsRefusal(const AudioAugmentationSpec& spec, int sample_rate);

// One clip's waveform draws.
struct AudioWaveformDraws {
    float gain_db = 0.0f;  // 0: no gain
    float snr_db = std::numeric_limits<float>::infinity();   // +infinity: no noise
    uint64_t noise_key = 0;

    float recorded_snr_db = std::numeric_limits<float>::infinity();  // +infinity: no recorded noise
    float recording = 0.0f;  // which noise recording and where in it, both in [0, 1)
    float start = 0.0f;
    bool echo = false;
    float room = 0.0f;  // which room recording, in [0, 1)
    float echo_s = 0.0f;     // a made room's
    float direct_db = 0.0f;
    uint64_t room_key = 0;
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
// 1024 + 2m and 1025 + 2m time mask m; 6 recorded noise applies, 7 its SNR, 8
// which recording, 9 where it starts, 10 echo applies, 11 which room recording
// or the made room's RT60, 12 its direct-to-echo ratio. The noise and a made
// room's echo have their own keys from it.
uint64_t AudioAugmentationKey(uint64_t round, int64_t row);

// The draws of manifest row `row` in the epoch `round` (the batcher's
// (seed << 32) | epoch). `bins`: the features' bins; `own_frames`: the clip's
// own frames (time masks stay inside them).
AudioWaveformDraws DrawAudioWaveform(const AudioAugmentationSpec& spec, uint64_t round, int64_t row);
AudioMaskDraws DrawAudioMasks(const AudioAugmentationSpec& spec, uint64_t round, int64_t row, int64_t bins,
                              int64_t own_frames);

// The recordings a Noise or a Rooms pin reads, at the run's sample rate, as a
// batch takes them on the device (AugmentationRecordings, prepared_audio_reader.h).
// `which`: one recording per clip, 0 .. Count() - 1, or -1 for a column of 0.
class AudioAugmentationSource {
public:
    virtual ~AudioAugmentationSource() = default;
    virtual size_t Count() const = 0;
    virtual int64_t Samples(size_t recording) const = 0;
    // (samples, clips): `samples` samples of each recording from starts[c] on,
    // going on at its beginning when it ends (audio::RecordingPieces).
    virtual af::array Pieces(const std::vector<int64_t>& which, const std::vector<int64_t>& starts, int64_t samples) = 0;
    // (the longest taken, clips): each recording whole, 0 after its end.
    virtual af::array Whole(const std::vector<int64_t>& which) = 0;
};
struct AudioAugmentationRecordings {
    std::shared_ptr<AudioAugmentationSource> noise, rooms;
};

// Gain, room echo, recorded noise and noise on waveforms (samples, clips) at
// `sample_rate` on the device: clip c is row rows[c] with own_samples[c]
// samples (the rest is padding and stays 0). `uploader` names the batcher in
// the run's copy budget. `clean`: gets the clips with their gain alone, no
// room and no noise (what a noise removal run compares with). Throws when the
// spec reads recordings and `recordings` has none.
af::array AugmentAudioWaveforms(const af::array& waveforms, const std::vector<int32_t>& own_samples,
                                const std::vector<int64_t>& rows, uint64_t round, const AudioAugmentationSpec& spec,
                                int sample_rate, const AudioAugmentationRecordings& recordings, const char* uploader,
                                af::array* clean = nullptr);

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
// dB (p 0.5), Gaussian noise at 10 to 30 dB SNR (p 0.5), ...", or "nothing".
std::string AudioAugmentationSummary(const AudioAugmentationSpec& spec);

}  // namespace cyxwiz
