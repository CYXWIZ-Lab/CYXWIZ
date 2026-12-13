#pragma once

#include "dataset_batcher.h"
#include "sample_split.h"
#include "data_registry.h"
#include "graph_compiler.h"
#include "audio_clip_list.h"
#include "worker_pool.h"
#include <cyxwiz/audio_processing.h>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace cyxwiz {

inline constexpr const char* kAudioFeaturesMissingMessage =
    "audio needs a Mel Spectrogram, Spectrogram or MFCC node after the Data Loader";

/**
 * AudioDatasetBatcher — IBatcher implementation for audio datasets.
 *
 * Lists the entry's clips (ListAudioClips) and, per batch, decodes the part
 * of each clip the set's length needs on a pool of threads kept for the run,
 * makes one WaveformBatch of them (one upload, resampled on the device) and
 * computes the graph's feature node on it. The output tensor shape is:
 *
 *   default:  [batch_size, feature_rows, feature_cols]    (3D)
 *   flatten:  [batch_size, feature_rows * feature_cols]   (2D, for Dense head)
 *
 * Where feature_rows / feature_cols come from the feature type:
 *   Spectrogram:    n_fft/2 + 1   ×   n_frames
 *   MelSpectrogram: n_mels        ×   n_frames
 *   MFCC:           n_mfcc        ×   n_frames
 *
 * The clips split once into train, validation and test (SplitSamples, the
 * rule every training path uses; TOFIX178 1.5); the phase picks the part a
 * pass reads, and only train batches are shuffled.
 */
class AudioDatasetBatcher : public IBatcher {
public:
    // The entry gives the loading settings; preprocess_config (filled by the
    // Spectrogram/MelSpectrogram/MFCC/AudioAugmentation extractors in
    // GraphCompiler) gives the features. Without a feature node the batcher
    // refuses: it holds no clips and GetNumSamples() is 0.
    AudioDatasetBatcher(const DataRegistry::AudioDatasetEntry& entry,
                        const AudioPreprocessingConfig& preprocess_config,
                        int batch_size,
                        const SampleSplitSettings& split = {},
                        bool shuffle = true,
                        int num_workers = 0,
                        uint32_t shuffle_seed = 42);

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
    // Normalize node's mean and std (after each clip's own z-score).
    void SetRoleTransform(const RoleTransform& transform) override;
    const RoleTransform* GetRoleTransform() const override { return targets_ ? &*targets_ : nullptr; }
    void SetFlatten(bool flatten) override;
    void SetDropLast(bool drop_last) override { drop_last_ = drop_last; }
    void SetPhase(BatcherPhase phase) override;

    // Audio-specific accessors
    int GetFeatureRows() const { return feature_rows_; }
    // Why the clips could not be loaded (empty when they were), e.g. no
    // audio decoder in this build; the refusal shows it (TOFIX223 0.12).
    const std::string& LoadError() const { return load_error_; }
    int GetFeatureCols() const { return feature_cols_; }
    // The clips in a part (Train, Val or Test), whatever the current phase.
    size_t SamplesIn(BatcherPhase phase) const { return Part(phase).size(); }
    const std::vector<size_t>& Part(BatcherPhase phase) const;
    // The class of each clip of a part, in set order (the run's label policy
    // counts the Train part's: ItemLabelPolicy).
    std::vector<int> ClassesOf(BatcherPhase phase) const;

private:
    // These clips as one batch: the features, per-clip z-score, Normalize and
    // the label form; augmented when `augment`.
    Batch AssembleBatch(const size_t* indices, size_t n, bool augment);
    // The part of the file the set's clip length reads; invalid with the
    // reason when training cannot use it.
    AudioData ReadClip(const std::filesystem::path& file) const;
    AudioData Augment(AudioData clip, int64_t row) const;

    AudioClipList clips_;
    std::string load_error_;

    int batch_size_;
    bool shuffle_;
    bool drop_last_ = false;
    bool flatten_ = true;   // default flatten — most audio classifiers use Dense head

    WorkerPool decoders_;                     // the Data Loader's num_workers threads
    int sample_rate_ = 0;                     // Hz
    int64_t clip_samples_ = 0;                // every clip cut or padded to this many samples
    AudioPreprocessingConfig preprocessing_;  // the graph's feature and augmentation nodes
    uint32_t augmentation_seed_ = 0;
    std::set<size_t> left_out_;               // clips a batch left out, each logged once

    int feature_rows_ = 0;  // n_fft/2+1, n_mels, or n_mfcc
    int feature_cols_ = 0;  // time frames

    float norm_mean_ = 0.0f;
    float norm_std_ = 1.0f;
    bool do_normalize_ = false;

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
    uint32_t augmentation_round_ = 0;  // training epochs begun (augmentation draws)
};

// The Data Split's settings for the training dataset's audio batcher.
SampleSplitSettings AudioTrainingSplit(const TrainingConfiguration& config);
// The audio batcher training reads for `entry` (TrainingManager, Local
// Debug, Run Test): the graph's feature node, `split`'s parts, drop-last and
// the run's role transform (ItemRoleTransform: the target form, Normalize).
// `run_labels`: null: no label policy (Run Test, until it reads the trained
// run's); pointing at null: the run's policy is made from this batcher's
// Train part (ItemLabelPolicy) and stored there; pointing at a policy: that
// policy (a wired Validation / Test set reads the Train part's). Throws when
// the run's loss cannot read the clips' labels (a continuous loss on class
// names, owner Q18) or the policy cannot be made.
std::shared_ptr<AudioDatasetBatcher> MakeAudioTrainingBatcher(
    const DataRegistry::AudioDatasetEntry& entry, const TrainingConfiguration& config, int batch_size,
    const SampleSplitSettings& split, std::shared_ptr<const LabelPolicy>* run_labels = nullptr);
// The model input the batcher's features give: rows x cols flattened, the
// [bins, frames] shape and, for a Conv1D, [frames, bins].
void ApplyAudioInputShape(const AudioDatasetBatcher& batcher, TrainingConfiguration& config);

} // namespace cyxwiz
