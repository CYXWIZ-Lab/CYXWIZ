#pragma once

#include "dataset_batcher.h"
#include "sample_split.h"
#include "data_registry.h"
#include "graph_compiler.h"
#include "audio_features.h"
#include "audio_manifest.h"
#include "prepared_audio_set.h"
#include "prepared_audio_reader.h"
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace cyxwiz {

/**
 * AudioDatasetBatcher — IBatcher implementation for audio datasets.
 *
 * Reads the usable rows of the entry's manifest (audio_manifest.h): a row id
 * is the manifest's row number. Before its first batch it makes or opens the
 * prepared audio set (prepared_audio_set.h) on the calling thread's ArrayFire
 * device: every recording decoded once and the graph's feature node computed
 * on the part its clip mode takes (audio_clip_policy.h), each clip as if it
 * were alone (audio_features.h); with a Random window or an Audio
 * Augmentation's step on the waveforms, every recording whole, the features computed
 * per batch by the same core from its window. The Audio Augmentation changes a
 * training pass's Train clips, on the device (audio_augmentation.h):
 * gain, room echo, recorded and Gaussian noise on the waveforms, masks on the features after Normalize.
 * When it applies to Validation and Test too, their clips are drawn once each, the same in every pass and run. On a GPU the set stays on the device for the run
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
 * A noise removal graph (TOFIX251 251.21d, noise_removal.h) reads the sound
 * itself too: the batch is then its named parts, "audio" (the features or the
 * waveform above), "sound" and "clean" (SetParts), and data, labels and
 * lengths stay empty.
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
        order_.BeginEpoch(seed);
        return true;
    }
    // A run resumed inside an epoch: the cursor moves past the batches and no
    // clip is read. What a batch draws (a Random window, the Audio
    // Augmentation's numbers) is keyed by the epoch's round and the row, or
    // its place where a row can come twice (RowOrder::DrawKey), never by the
    // batches read before it, so the rest of the epoch draws as the straight
    // run did.
    void SkipBatches(size_t batches) override { order_.Rows().Skip(batches); }
    bool IsEpochComplete() const override;
    size_t GetNumBatches() const override;
    size_t GetNumSamples() const override;
    // Clips by number, as validation sees them: augmented only when the Audio
    // Augmentation applies to Validation too (TOFIX178 6.0b, Local Debug's
    // picked sample).
    std::optional<Batch> GetSourceSamples(const std::vector<size_t>& indices) override;
    std::optional<std::vector<size_t>> PhaseItems() const override { return Part(order_.Rows().Phase()); }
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
    const std::optional<AudioBinStatistics>& BinStatistics() const { return reader_.BinStatistics(); }
    void SetFlatten(bool /*flatten*/) override {}  // always [batch, frames, bins]; the graph's Flatten makes rows
    void SetDropLast(bool drop_last) override { order_.Rows().SetDropLast(drop_last); }
    // The run's Data Loader (AudioEpochOrder::SetLoader).
    void SetLoader(const RowOrderSettings& settings) { order_.SetLoader(settings); }
    void SetWorkers(int workers) { reader_.SetWorkers(workers); }
    void SetPhase(BatcherPhase phase) override;
    // The prepared audio set, made (each recording decoded once, progress in
    // the log every tenth) or opened from cache/audio; a stop ends it with an
    // exception and leaves no file. The first batch, the per-bin fit and
    // GetSourceSamples make it when nothing did before.
    void PrepareData(const std::function<bool()>& stopped = {}) override;
    void SetPreparedCheck(std::function<std::string(const PreparedAudioSet&)> check) {
        reader_.SetPreparedCheck(std::move(check));
    }
    // PreparedAudioReader::SetAugmentationRecordings (ReadAugmentationRecordings
    // makes them for a run).
    void SetAugmentationRecordings(std::shared_ptr<AugmentationRecordings> noise,
                                   std::shared_ptr<AugmentationRecordings> rooms) {
        reader_.SetAugmentationRecordings(std::move(noise), std::move(rooms));
    }
    // A wired Validation or Test set's reads those of the run's own set.
    void ShareAugmentationRecordings(const AudioDatasetBatcher& train) {
        reader_.ShareAugmentationRecordings(train.reader_);
    }
    // The batch gives named parts: the features as "audio", and of the sound
    // itself those asked for (kSoundPart, kCleanPart; noise_removal.h). Needs
    // AudioPreprocessingConfig::reads_waves.
    void SetParts(bool sound, bool clean);
    // The set it reads (null until prepared), and the recordings it decoded
    // (0 when the set came from the cache).
    const PreparedAudioSet* PreparedSet() const { return reader_.PreparedSet(); }
    size_t DecodedRecordings() const { return reader_.DecodedRecordings(); }
    // Whether the set is on the device for the run (decided at the first batch).
    bool SetOnDevice() const { return reader_.SetOnDevice(); }

    // The recordings it reads (AudioManifest::fingerprint).
    const std::string& FilesFingerprint() const { return manifest_->fingerprint; }
    // Hz, as every clip is read.
    int SampleRate() const { return reader_.SampleRate(); }
    // One clip's [frames, bins].
    const AudioFeatureShape& FeatureShape() const { return reader_.FeatureShape(); }
    // The clips in a part (Train, Val or Test), whatever the current phase.
    size_t SamplesIn(BatcherPhase phase) const { return Part(phase).size(); }
    const std::vector<size_t>& Part(BatcherPhase phase) const;
    // The class of each clip of a part, in set order (the run's label policy
    // counts the Train part's: ItemLabelPolicy).
    std::vector<int> ClassesOf(BatcherPhase phase) const;

private:
    // These clips as one batch: the features, Normalize and the label form, or
    // the named parts. `train`: a training pass's Train clips, drawn from the
    // epoch; else as Validation and Test read them.
    Batch AssembleBatch(std::span<const uint32_t> indices, bool train);

    std::shared_ptr<const AudioManifest> manifest_;
    // The set and its features; the parts and the order a pass reads (made
    // after the reader, which refuses an entry whose files changed).
    PreparedAudioReader reader_;
    AudioEpochOrder order_;

    // The role transform's targets (unset: no transform yet).
    std::optional<RoleTransform> targets_;
    bool parts_ = false, sound_part_ = false, clean_part_ = false;  // SetParts
};

// The group column whose rows the entry's split keeps together (its
// manifest's); empty: none, or not loaded.
std::string AudioGroupColumn(const DataRegistry::AudioDatasetEntry& entry);
// Why a model trained with the groups of `kept` cannot be tested on a split
// made with those of `now` (its test part would hold clips it trained on, or
// lack some); empty when they are the same.
std::string AudioSplitGroupChange(const std::string& kept, const std::string& now);
// Why a paired speech entry (recordings with their text, TOFIX251 251.11)
// cannot be read as labelled clips: every place that reads an audio entry as
// clips refuses it with this (its parts leave by its Data Loader's pins,
// 251.13, 251.13b). Empty for any other entry.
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

// Gives a training run's batcher the recordings the Audio Augmentation's Noise
// and Rooms pins read (TOFIX251 251.21a): the datasets of their Data Inputs, at
// the batcher's sample rate. The batcher whose Train part trains needs them;
// Validation, Test, Run Test and Local Debug only when the node applies to them
// too (AudioPreprocessingConfig::AugmentsHeldOut). Gives the
// datasets read with their files' fingerprints. Throws, naming the pin and the
// dataset, when one is not loaded, holds paired speech, or cannot be read.
std::map<std::string, std::string> ReadAugmentationRecordings(AudioDatasetBatcher& batcher,
                                                              const TrainingConfiguration& config);

} // namespace cyxwiz
