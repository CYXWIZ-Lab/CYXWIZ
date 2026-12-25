#pragma once

#include "dataset_batcher.h"
#include "sample_split.h"
#include "data_registry.h"
#include "graph_compiler.h"
#include "audio_augmentation.h"
#include "audio_features.h"
#include "audio_manifest.h"
#include "prepared_audio_set.h"
#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <utility>
#include <vector>
#include <functional>

namespace cyxwiz {

// Rows of a prepared set kept one after another on the device (`values`), as
// one (bins, frames, clips) batch: clip c reads its own[c] frames of `bins`
// values from first[c] (value (b, f) at first[c] + f * bins + b), and the
// frames after them are 0. The indices are made on the device from `first`.
af::array GatherPreparedRows(const af::array& values, const std::vector<int64_t>& first,
                             const std::vector<int32_t>& own, int64_t frames, int64_t bins);

// Fixed rows of a prepared set kept as one column per row (`values`: stored
// values x rows, each row's padding already 0), as one (bins, frames, clips)
// batch of the rows at `positions`. A position outside the set is an error.
af::array GatherFixedRows(const af::array& values, const std::vector<size_t>& positions, int64_t frames, int64_t bins);

// With a Voice Activity node (TOFIX251 251.21b) a recording's length is known
// only once its silence is out: Compile's refusal of a shortest recording that
// the Conv1D section leaves no step (RefuseShortestClip), asked of `entry`'s
// prepared set. For SetPreparedCheck; none when the graph has no such node or
// the clips are cut to a length.
std::function<std::string(const PreparedAudioSet&)> ShortestTrimmedClipCheck(const TrainingConfiguration& config,
                                                                             const DataRegistry::AudioDatasetEntry& entry);

class AugmentationRecordings;
struct AudioClipWaves;  // audio_clip_waves.h

// Which clips' windows and changes a batch draws, and from which round
// (audio_clip_policy.h, audio_augmentation.h).
struct AudioClipDraw {
    bool random_window = false;  // Random draws the window (a training pass's Train clips), else its centre
    bool augment = false;        // the Audio Augmentation's steps
    uint64_t round = 0;
};

// The prepared audio set of an entry's manifest as the graph's feature node
// reads it: made or opened before the first batch, kept on the device for the
// run when it fits the budget, each batch's rows gathered from it (clipped,
// with a Train pass's Random window and the Audio Augmentation's steps on the
// waveforms drawn from the round given) and scaled by the Normalize node. It reads
// the rows it is given; which rows, in what order, is the batcher's
// (AudioEpochOrder).
class PreparedAudioReader {
public:
    // Throws, naming what is wrong: masks without a feature node, files that
    // are no longer those the manifest was made from (the first change named),
    // and a feature node's settings that give no features on clips of the
    // set's length.
    // `name`: the batcher it reads for, in the log and the copy budget's
    // uploads (batch_uploads.h); a literal, kept as a pointer.
    PreparedAudioReader(const DataRegistry::AudioDatasetEntry& entry,
                        const AudioPreprocessingConfig& preprocess_config,
                        int batch_size, const char* name);
    ~PreparedAudioReader();

    // The prepared audio set, made (each recording decoded once, progress in
    // the log every tenth) or opened from cache/audio; a stop ends it with an
    // exception and leaves no file. The first batch, the per-bin fit and
    // GetSourceSamples make it when nothing did before.
    void PrepareData(const std::function<bool()>& stopped = {});
    // Asked of the set once it is prepared, before a batch is read from it:
    // why the run cannot read it (PrepareData throws that), or empty.
    void SetPreparedCheck(std::function<std::string(const PreparedAudioSet&)> check) { prepared_check_ = std::move(check); }
    // The set it reads (null until prepared), and the recordings it decoded
    // (0 when the set came from the cache).
    const PreparedAudioSet* PreparedSet() const { return set_.get(); }
    size_t DecodedRecordings() const { return decoded_; }
    // Whether the set is on the device for the run (decided at the first batch).
    bool SetOnDevice() const { return resident_ != nullptr; }
    // One clip's [frames, bins].
    const AudioFeatureShape& FeatureShape() const { return feature_shape_; }
    // The clips' features (bins, frames, clips) and each clip's own frames,
    // from the prepared set, windowed and augmented (the steps on waveforms)
    // as `draw` says. `waves`: gets the sound itself too, of a set of waveforms
    // (AudioPreprocessingConfig::reads_waves).
    af::array ClipFeatures(const size_t* indices, size_t n, const AudioClipDraw& draw,
                           std::vector<int32_t>& own_frames, AudioClipWaves* waves = nullptr);
    // The Normalize node on them; the frames after each clip's own stay 0.
    af::array Scale(const af::array& features, const std::vector<int32_t>& own_frames);
    // Per bin: the statistics given (a checkpoint's, or the Train batcher's),
    // else fitted on the Train part's clips (`train`) when `may_fit`: their real frames,
    // each recording as Validation reads it (Random's centre, no
    // augmentation), accumulated in float64 where the device has it.
    std::vector<FittedStep> PrepareFittedSteps(const std::vector<FittedStep>& given, bool may_fit,
                                               const std::vector<size_t>& train,
                                               const std::function<bool()>& stopped = {});
    // The per-bin statistics it scales by (unset: none, or not prepared).
    const std::optional<AudioBinStatistics>& BinStatistics() const { return bin_statistics_; }
    // The Normalize node's part of the role transform: its mean and std
    // (same), each clip's own real frames (per_clip), or the per-bin
    // statistics (per_bin, from PrepareFittedSteps).
    void SetNormalize(const RoleTransform& transform);
    const std::string& Statistics() const { return statistics_; }
    const AudioPreprocessingConfig& Preprocessing() const { return preprocessing_; }
    AudioClipMode ClipMode() const { return clip_mode_; }
    PreparedAudioKind SetKind() const { return set_kind_; }
    int SampleRate() const { return sample_rate_; }
    void RecordAugmentationDevice();

    // The recordings the Audio Augmentation's own pins read; prepared with the
    // set. A pass that draws from a pin and has none is refused.
    void SetAugmentationRecordings(std::shared_ptr<AugmentationRecordings> noise,
                                   std::shared_ptr<AugmentationRecordings> rooms);
    // Those of another set of the same run (a wired Validation or Test set's).
    void ShareAugmentationRecordings(const PreparedAudioReader& other) {
        SetAugmentationRecordings(other.noise_, other.rooms_);
    }

private:
    friend class AugmentationRecordings;

    const char* name_;
    // Rows `positions` of the set, each from its value `skip` on (a waveform
    // window's first sample), `own[c]` x Bins() values of it, as (Bins(),
    // frames, clips) with zeros after each row's own: gathered from the
    // device copy, or read from the file and uploaded once as `part`.
    af::array GatherRows(const std::vector<size_t>& positions, const std::vector<int64_t>& skip,
                         const std::vector<int32_t>& own, int64_t frames, const char* part);
    // Column c: `samples` samples of the waveform set's row which[c] from
    // starts[c] on, round its end; 0 for -1.
    af::array GatherPieces(const std::vector<int64_t>& which, const std::vector<int64_t>& starts, int64_t samples);
    void KeepSetOnDevice();
    AudioBinStatistics FitBinStatistics(const std::vector<size_t>& train, const std::function<bool()>& stopped);
    void UploadBinStatistics();
    void RecordFeatureDevice(bool from_cache);

    DataRegistry::AudioDatasetEntry entry_;
    std::shared_ptr<const AudioManifest> manifest_;

    int batch_size_;

    int sample_rate_ = 0;                     // Hz
    AudioClipMode clip_mode_ = AudioClipMode::Head;
    int64_t clip_samples_ = 0;                // the length cap, or in Whole mode the longest recording
    int64_t minimum_samples_ = 1;             // AudioFeatureLeastSamples of the feature node
    AudioPreprocessingConfig preprocessing_;  // the graph's feature and augmentation nodes

    AudioFeatureShape feature_shape_;

    PreparedAudioKind set_kind_ = PreparedAudioKind::Features;
    std::shared_ptr<const PreparedAudioSet> set_;
    std::function<std::string(const PreparedAudioSet&)> prepared_check_;
    size_t longest_row_ = 0;  // the set's longest row (Length)
    size_t decoded_ = 0;
    struct Resident;                       // the set's values on the device
    std::unique_ptr<Resident> resident_;
    bool resident_tried_ = false;

    float norm_mean_ = 0.0f;
    float norm_std_ = 1.0f;
    std::string statistics_ = "none";  // none, same, per_clip or per_bin (the Normalize node's)
    std::optional<AudioBinStatistics> bin_statistics_;
    // bin_statistics_ as float on the device that assembles the batches
    // (bin_device_; -1: not uploaded yet).
    std::shared_ptr<const af::array> bin_mean_, bin_std_;
    int bin_device_ = -1;
    bool augmentation_recorded_ = false;  // RecordAugmentationDevice said where it ran

    // Set for the recordings of an Audio Augmentation's pin ("noise", "room"):
    // they share the device with the run's own set.
    const char* recordings_of_ = nullptr;
    std::shared_ptr<AugmentationRecordings> noise_, rooms_;
};

// The recordings one pin of an Audio Augmentation reads (TOFIX251 251.21a), as
// a waveform set of their own at the run's sample rate, whatever their Data
// Input's rate, clip length and labels say.
class AugmentationRecordings : public AudioAugmentationSource {
public:
    // `what`: "noise" or "room". Throws as PreparedAudioReader does (files
    // that changed since they were loaded), and for a recording that cannot be
    // a room (RoomRecordingsRefusal).
    AugmentationRecordings(const DataRegistry::AudioDatasetEntry& entry, int sample_rate, const char* what,
                           const char* name);
    void PrepareData(const std::function<bool()>& stopped = {}) { reader_.PrepareData(stopped); }
    const PreparedAudioSet* PreparedSet() const { return reader_.PreparedSet(); }

    size_t Count() const override;
    int64_t Samples(size_t recording) const override;
    af::array Pieces(const std::vector<int64_t>& which, const std::vector<int64_t>& starts, int64_t samples) override;
    af::array Whole(const std::vector<int64_t>& which) override;

private:
    PreparedAudioReader reader_;
};

// The three parts of an audio set (SplitSamples, the rule every training
// path uses) and the order a pass reads one in: Train shuffled from the
// epoch's seed, Validation and Test in set order; a cursor through it and
// drop-last on Train.
class AudioEpochOrder {
public:
    AudioEpochOrder(const AudioManifest& manifest, const SampleSplitSettings& split, int batch_size, bool shuffle,
                    uint32_t shuffle_seed);

    // The current phase's part, shuffled when it is Train; the cursor at 0.
    void Reset();
    // The next Train Reset orders the epoch from `seed` alone (the epoch's
    // seed from the executor), so a resumed run replays its order (TOFIX228
    // 1.6, ORA-28: the order followed how many Resets had run).
    void BeginEpoch(uint64_t seed) {
        pending_epoch_seed_ = seed;
        Reset();
    }
    void SetPhase(BatcherPhase phase);
    BatcherPhase Phase() const { return current_phase_; }
    bool IsEpochComplete() const;
    size_t GetNumBatches() const;
    void SetDropLast(bool drop_last) { drop_last_ = drop_last; }
    int BatchSize() const { return batch_size_; }
    // The rows from the cursor on, how many are left, and moving past n.
    const size_t* Cursor() const { return epoch_order_.data() + current_idx_; }
    size_t Left() const { return epoch_order_.size() - current_idx_; }
    void Advance(size_t n) { current_idx_ += n; }
    // Past the next `batches` batches, up to the pass's end, without reading
    // them: for a pass whose batches draw nothing.
    void Skip(size_t batches) {
        current_idx_ = std::min(epoch_order_.size(), current_idx_ + batches * static_cast<size_t>(std::max(0, batch_size_)));
    }
    const std::vector<size_t>& Part(BatcherPhase phase) const;
    // The epoch's draw round: the run's augmentation seed and the epoch
    // (Random windows and the Audio Augmentation's draws).
    uint64_t AugmentationRound() const {
        return (static_cast<uint64_t>(augmentation_seed_) << 32) | augmentation_round_;
    }

private:
    int batch_size_;
    bool shuffle_;
    bool drop_last_ = false;
    uint32_t augmentation_seed_ = 0;

    // The three parts; SetPhase picks one, Reset() copies it into
    // epoch_order_ for iteration.
    std::vector<size_t> train_indices_;
    std::vector<size_t> val_indices_;
    std::vector<size_t> test_indices_;
    BatcherPhase current_phase_ = BatcherPhase::Train;

    std::vector<size_t> epoch_order_;
    size_t current_idx_ = 0;

    std::mt19937 rng_;
    std::optional<uint64_t> pending_epoch_seed_;  // BeginEpoch's seed, for its Reset
    uint32_t augmentation_round_ = 0;  // training epochs begun (augmentation and Random window draws)
};

}  // namespace cyxwiz
