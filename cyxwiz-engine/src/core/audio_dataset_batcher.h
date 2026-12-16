#pragma once

#include "dataset_batcher.h"
#include "sample_split.h"
#include "data_registry.h"
#include "graph_compiler.h"
#include "audio_features.h"
#include "audio_manifest.h"
#include "prepared_audio_set.h"
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <vector>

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

/**
 * AudioDatasetBatcher — IBatcher implementation for audio datasets.
 *
 * Reads the usable rows of the entry's manifest (audio_manifest.h): a row id
 * is the manifest's row number. Before its first batch it makes or opens the
 * prepared audio set (prepared_audio_set.h) on the calling thread's ArrayFire
 * device: every recording decoded once and the graph's feature node computed
 * on the part its clip mode takes (audio_clip_policy.h), each clip as if it
 * were alone (audio_features.h); with a Random window or an Audio
 * Augmentation's gain or noise, every recording whole, the features computed
 * per batch by the same core from its window. The Audio Augmentation changes a
 * training pass's Train clips only, on the device (audio_augmentation.h):
 * gain and noise on the waveforms, masks on the features after Normalize. On a GPU the set stays on the device for the run
 * when it fits the device budget (device_data_budget.h); otherwise, and on
 * ArrayFire's CPU backend, each batch is read from the mapped file. No batch decodes a file. Then the graph's Normalize, if it
 * has one: nothing else scales the features. The batch is one Float32 tensor,
 *
 *   [batch_size, frames, bins]
 *
 * where bins are n_fft / 2 + 1 (Spectrogram), n_mels (MelSpectrogram) or
 * n_mfcc (MFCC), and frames follow from the clip length and the hop: the
 * length cap's, or in Whole clip mode the batch's longest clip's. The batch's
 * lengths are each clip's own frames; the frames after them are 0, after
 * Normalize too. With no feature node the model reads the raw waveform: the
 * batch is [batch_size, samples, 1], the prepared set keeps waveforms, and
 * the lengths are each clip's own samples (the masks, measured in bins and
 * frames, are refused).
 *
 * The clips split once into train, validation and test (SplitSamples, the
 * rule every training path uses; TOFIX178 1.5); the phase picks the part a
 * pass reads, and only train batches are shuffled.
 */
class AudioDatasetBatcher : public IBatcher {
public:
    // The entry gives the loading settings; preprocess_config (filled by the
    // Spectrogram/MelSpectrogram/MFCC/AudioAugmentation extractors in
    // GraphCompiler) gives the features, or none (the raw waveform). Throws,
    // naming what is wrong: masks without a feature node, for an entry without a manifest, when the files
    // are no longer those the manifest was made from (the first change named),
    // and when the node's settings give no features on clips of the set's length.
    AudioDatasetBatcher(const DataRegistry::AudioDatasetEntry& entry,
                        const AudioPreprocessingConfig& preprocess_config,
                        int batch_size,
                        const SampleSplitSettings& split = {},
                        bool shuffle = true,
                        uint32_t shuffle_seed = 42);
    ~AudioDatasetBatcher() override;

    // IBatcher interface
    Batch GetNextBatch() override;
    void Reset() override;
    // The next Train Reset orders the epoch from `seed` alone (the epoch's
    // seed from the executor), so a resumed run replays its order (TOFIX228
    // 1.6, ORA-28: the order followed how many Resets had run).
    bool BeginEpoch(uint64_t seed) override {
        pending_epoch_seed_ = seed;
        Reset();
        return true;
    }
    bool IsEpochComplete() const override;
    size_t GetNumBatches() const override;
    size_t GetNumSamples() const override;
    // Clips by number, as validation sees them: no augmentation (TOFIX178
    // 6.0b, Local Debug's picked sample).
    std::optional<Batch> GetSourceSamples(const std::vector<size_t>& indices) override;
    size_t SourceSampleCount() const override;
    // The part (of the three this batcher holds) the clip falls in.
    std::optional<BatcherPhase> SourceSamplePart(size_t index) const override;
    std::string SourceSampleName(size_t index) const override;
    std::vector<std::string> ClassNames() const override;

    // The role transform: the target form (the clips' classes as int class
    // indices, one-hot rows, or their numbers for a continuous loss) and the
    // Normalize node: its mean and std (same), each clip's own real frames
    // (per_clip), or the per-bin statistics of the Train clips (per_bin, from
    // PrepareFittedSteps).
    void SetRoleTransform(const RoleTransform& transform) override;
    const RoleTransform* GetRoleTransform() const override { return targets_ ? &*targets_ : nullptr; }
    // Per bin: the statistics given (a checkpoint's, or the Train batcher's),
    // else fitted on the Train part's clips when `may_fit`: their real frames,
    // each recording as Validation reads it (Random's centre, no
    // augmentation), accumulated in float64 where the device has it.
    std::vector<FittedStep> PrepareFittedSteps(const std::vector<FittedStep>& given, bool may_fit,
                                               const std::function<bool()>& stopped = {}) override;
    // The per-bin statistics it scales by (unset: none, or not prepared).
    const std::optional<AudioBinStatistics>& BinStatistics() const { return bin_statistics_; }
    void SetFlatten(bool /*flatten*/) override {}  // always [batch, frames, bins]; the graph's Flatten makes rows
    void SetDropLast(bool drop_last) override { drop_last_ = drop_last; }
    void SetPhase(BatcherPhase phase) override;
    // The prepared audio set, made (each recording decoded once, progress in
    // the log every tenth) or opened from cache/audio; a stop ends it with an
    // exception and leaves no file. The first batch, the per-bin fit and
    // GetSourceSamples make it when nothing did before.
    void PrepareData(const std::function<bool()>& stopped = {}) override;
    // The set it reads (null until prepared), and the recordings it decoded
    // (0 when the set came from the cache).
    const PreparedAudioSet* PreparedSet() const { return set_.get(); }
    size_t DecodedRecordings() const { return decoded_; }
    // Whether the set is on the device for the run (decided at the first batch).
    bool SetOnDevice() const { return resident_ != nullptr; }

    // The recordings it reads (AudioManifest::fingerprint).
    const std::string& FilesFingerprint() const { return manifest_->fingerprint; }
    // One clip's [frames, bins].
    const AudioFeatureShape& FeatureShape() const { return feature_shape_; }
    // The clips in a part (Train, Val or Test), whatever the current phase.
    size_t SamplesIn(BatcherPhase phase) const { return Part(phase).size(); }
    const std::vector<size_t>& Part(BatcherPhase phase) const;
    // The class of each clip of a part, in set order (the run's label policy
    // counts the Train part's: ItemLabelPolicy).
    std::vector<int> ClassesOf(BatcherPhase phase) const;

private:
    // These clips as one batch: the features, Normalize and the label form;
    // augmented when `augment` (a training pass's Train clips).
    Batch AssembleBatch(const size_t* indices, size_t n, bool augment);
    // The clips' features (bins, frames, clips) and each clip's own frames,
    // from the prepared set; `train`: a training pass's Train clips (a
    // Random window is drawn, the Audio Augmentation's gain and noise applied).
    af::array ClipFeatures(const size_t* indices, size_t n, bool train, std::vector<int32_t>& own_frames);
    // Rows `positions` of the set, each from its value `skip` on (a waveform
    // window's first sample), `own[c]` x Bins() values of it, as (Bins(),
    // frames, clips) with zeros after each row's own: gathered from the
    // device copy, or read from the file and uploaded once as `part`.
    af::array GatherRows(const std::vector<size_t>& positions, const std::vector<int64_t>& skip,
                         const std::vector<int32_t>& own, int64_t frames, const char* part);
    void KeepSetOnDevice();
    // The Normalize node on them; the frames after each clip's own stay 0.
    af::array Scale(const af::array& features, const std::vector<int32_t>& own_frames);
    AudioBinStatistics FitBinStatistics(const std::function<bool()>& stopped);
    void UploadBinStatistics();
    void RecordFeatureDevice(bool from_cache);
    void RecordAugmentationDevice();
    // The epoch's draw round: the run's augmentation seed and the epoch
    // (Random windows and the Audio Augmentation's draws).
    uint64_t AugmentationRound() const {
        return (static_cast<uint64_t>(augmentation_seed_) << 32) | augmentation_round_;
    }

    DataRegistry::AudioDatasetEntry entry_;
    std::shared_ptr<const AudioManifest> manifest_;

    int batch_size_;
    bool shuffle_;
    bool drop_last_ = false;

    int sample_rate_ = 0;                     // Hz
    AudioClipMode clip_mode_ = AudioClipMode::Head;
    int64_t clip_samples_ = 0;                // the length cap, or in Whole mode the longest recording
    int64_t minimum_samples_ = 1;             // MinimumClipSamples of the feature node
    AudioPreprocessingConfig preprocessing_;  // the graph's feature and augmentation nodes
    uint32_t augmentation_seed_ = 0;

    AudioFeatureShape feature_shape_;

    PreparedAudioKind set_kind_ = PreparedAudioKind::Features;
    std::shared_ptr<const PreparedAudioSet> set_;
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

    // The role transform's targets (unset: no transform yet).
    std::optional<RoleTransform> targets_;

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
    bool augmentation_recorded_ = false;  // RecordAugmentationDevice said where it ran
};

// The Data Split's settings for the training dataset's audio batcher.
SampleSplitSettings AudioTrainingSplit(const TrainingConfiguration& config);
// The group column whose rows the entry's split keeps together (its
// manifest's); empty: none, or not loaded.
std::string AudioGroupColumn(const DataRegistry::AudioDatasetEntry& entry);
// Why a model trained with the groups of `kept` cannot be tested on a split
// made with those of `now` (its test part would hold clips it trained on, or
// lack some); empty when they are the same.
std::string AudioSplitGroupChange(const std::string& kept, const std::string& now);
// Why a paired speech entry (recordings with their text, TOFIX251 251.11)
// cannot be read as labelled clips: every place that takes an audio entry
// refuses it with this until its batcher exists (251.12). Empty for any other
// entry.
std::string AudioPairedSpeechRefusal(const std::string& dataset_name, const DataRegistry::AudioDatasetEntry& entry);
// The audio batcher training reads for `entry` (TrainingManager, Local
// Debug, Run Test): the graph's feature node, `split`'s parts, drop-last and
// the run's role transform (ItemRoleTransform: the target form, Normalize).
// `run_labels`: null: no label policy (Run Test, until it reads the trained
// run's); pointing at null: the run's policy is made from this batcher's
// Train part (ItemLabelPolicy) and stored there; pointing at a policy: that
// policy (a wired Validation / Test set reads the Train part's). Throws when
// the run's loss cannot read the clips' labels (a continuous loss on class
// names, owner Q18) or the policy cannot be made, and for a paired speech
// entry (AudioPairedSpeechRefusal).
std::shared_ptr<AudioDatasetBatcher> MakeAudioTrainingBatcher(
    const DataRegistry::AudioDatasetEntry& entry, const TrainingConfiguration& config, int batch_size,
    const SampleSplitSettings& split, std::shared_ptr<const LabelPolicy>* run_labels = nullptr);

} // namespace cyxwiz
