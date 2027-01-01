#pragma once

#include "dataset_batcher.h"
#include "data_registry.h"
#include "graph_compiler.h"
#include "paired_speech_text.h"
#include "pitch_statistics.h"
#include "prepared_audio_reader.h"
#include "sample_split.h"
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace cyxwiz {

/**
 * SpeechBatcher: the batcher of a paired speech Data Input (TOFIX251 251.12):
 * recordings with their transcripts, each row's parts as named fields of one
 * batch (Batch::fields; data, labels and lengths stay empty), each padded at
 * the end to the batch's longest row:
 *
 *   text       Int64 [B, characters]  the transcript's ids in the character
 *                                     vocabulary fitted on the Train rows
 *                                     (no BOS / EOS), padded with [PAD] = 0;
 *                                     lengths: each row's characters
 *   speaker    Int64 [B]              the speaker's id in the map fitted on
 *                                     the Train rows, -1 for a speaker they
 *                                     do not have; only when the file has a
 *                                     speaker column
 *   durations  Int32 [B, characters]  Mel frames per character, fitted to the
 *                                     row's own frames (within 2, the rest
 *                                     to the last character), padded with 0;
 *                                     lengths: the text's; only when they are
 *                                     read from a column
 *   audio      Float32 [B, frames, bins]  the graph's feature node on the
 *                                     whole recording (PreparedAudioReader),
 *                                     then its Normalize (per bin or same),
 *                                     0 after each row's own frames;
 *                                     lengths: each row's own frames
 *   pitch      Float32 [B, frames, 1]  the recording's pitch at the audio's
 *                                     frames, scaled by the speaker's or the
 *                                     whole set's mean and std of ln Hz
 *                                     (pitch_statistics.h), 0 where unvoiced
 *   voiced     Float32 [B, frames, 1]  1 where there is a pitch, 0 elsewhere;
 *                                     both with the audio's frames and
 *                                     lengths, only when the configuration
 *                                     asks for pitch
 *
 * The rows split as every audio set does (AudioEpochOrder: SplitSamples, a
 * group column keeps its groups whole), Train shuffled from the epoch's seed.
 * Nothing is drawn: no window, no augmentation, so a resumed epoch is skipped
 * by place. The ids, speakers and durations are kept on the host and each
 * batch's are copied and uploaded once, as SequenceBatcher does with its
 * token ids; the audio is the prepared set's, on the device when it fits.
 *
 * Refused by name at construction: an entry that is not paired speech, a
 * clip mode other than Whole, no feature node (the raw waveform), the Audio
 * Augmentation; by SetRoleTransform: Normalize per clip (a generated clip has
 * no statistics of its own to undo it with). PrepareData refuses durations
 * more than 2 frames from their rows' frames (SpeechDurationsRefusal), and
 * for a graph with a Monotonic Alignment (SetAligned) a row with fewer frames
 * than characters (SpeechAlignRefusal).
 */
class SpeechBatcher : public IBatcher {
public:
    SpeechBatcher(const DataRegistry::AudioDatasetEntry& entry, const AudioPreprocessingConfig& preprocess_config,
                  int batch_size, const SampleSplitSettings& split = {}, bool shuffle = true,
                  uint32_t shuffle_seed = 42);
    ~SpeechBatcher() override;

    Batch GetNextBatch() override;
    void Reset() override { order_.Reset(); }
    // The next Train Reset orders the epoch from `seed` alone.
    bool BeginEpoch(uint64_t seed) override {
        order_.BeginEpoch(seed);
        return true;
    }
    // Nothing is drawn: past the batches by place, no row read.
    void SkipBatches(size_t batches) override { order_.Rows().Skip(batches); }
    bool IsEpochComplete() const override { return order_.Rows().Complete(); }
    size_t GetNumBatches() const override { return order_.Rows().Batches(); }
    size_t GetNumSamples() const override { return order_.Rows().RowsRead(order_.Rows().Phase()); }
    void SetPhase(BatcherPhase phase) override { order_.Rows().SetPhase(phase); }
    void SetDropLast(bool drop_last) override { order_.Rows().SetDropLast(drop_last); }
    // The run's Data Loader (AudioEpochOrder::SetLoader): a row's class is its
    // speaker, its length the recording's seconds, the longest of its parts.
    void SetLoader(const RowOrderSettings& settings) { order_.SetLoader(settings); }
    void SetWorkers(int workers) {
        reader_.SetWorkers(workers);
        if (pitch_) pitch_->SetWorkers(workers);
    }
    void SetFlatten(bool /*flatten*/) override {}  // fields keep their shapes

    // The Normalize node's part (per bin or same; none). Throws for per clip.
    void SetRoleTransform(const RoleTransform& transform) override;
    const RoleTransform* GetRoleTransform() const override { return transform_ ? &*transform_ : nullptr; }
    // The character vocabulary, the speaker map (with a speaker column) and
    // the per-bin statistics (with Normalize per bin) and the pitch statistics
    // (with pitch), in that order: the ones given (a checkpoint's), else
    // fitted on the Train rows when `may_fit`.
    // Then every row's ids and speaker are worked out once.
    std::vector<FittedStep> PrepareFittedSteps(const std::vector<FittedStep>& given, bool may_fit,
                                               const std::function<bool()>& stopped = {}) override;
    // The speaker pin wired, into the model or to the targets (TOFIX251
    // 251.13, Q2): PrepareFittedSteps then refuses Validation or Test rows
    // whose speaker the map has not (UnseenSpeakersRefusal). Compile refuses
    // them first, in the same words; this holds when the file changed since.
    void SetSpeakerBound(bool bound) { speaker_bound_ = bound; }
    // The graph has a Monotonic Alignment (TOFIX251 251.16a, A7): its
    // durations are found in the model, one frame or more per character, so
    // PrepareData refuses a row with fewer frames than characters, before the
    // first step (no host read in a step).
    void SetAligned(bool aligned) { aligned_ = aligned; }
    // The prepared audio set (PreparedAudioReader::PrepareData), then with
    // durations from a column every usable row's fitted to its own frames in
    // the set; throws naming the rows that are further off. Aligned, the
    // first usable row with fewer frames in the set than characters is
    // refused by line (SpeechAlignRefusal).
    void PrepareData(const std::function<bool()>& stopped = {}) override;
    // Of the audio set (PreparedAudioReader::SetPreparedCheck).
    void SetPreparedCheck(std::function<std::string(const PreparedAudioSet&)> check) {
        reader_.SetPreparedCheck(std::move(check));
    }

    // Rows by number, as a Validation pass reads them.
    std::optional<Batch> GetSourceSamples(const std::vector<size_t>& indices) override;
    size_t SourceSampleCount() const override;
    std::optional<BatcherPhase> SourceSamplePart(size_t index) const override;
    std::string SourceSampleName(size_t index) const override;
    // The text part: rows with the same characters are one item. The set's
    // different texts are numbered once, when first asked.
    bool ItemNumbersAtRows(const std::string& part, const std::vector<int64_t>& rows, std::vector<int32_t>& items,
                           std::string& error) const override;

    const std::vector<size_t>& Part(BatcherPhase phase) const { return order_.Rows().Part(phase); }
    size_t SamplesIn(BatcherPhase phase) const { return Part(phase).size(); }
    const PreparedAudioSet* PreparedSet() const { return reader_.PreparedSet(); }
    const AudioFeatureShape& FeatureShape() const { return reader_.FeatureShape(); }
    // Null until PrepareFittedSteps.
    const CharacterVocabulary* Vocabulary() const { return vocabulary_ ? &*vocabulary_ : nullptr; }
    // Empty without a speaker column, or until PrepareFittedSteps.
    const std::vector<std::string>& Speakers() const { return speakers_; }
    bool HasSpeakers() const { return has_speakers_; }
    bool HasDurations() const { return durations_from_column_; }
    // The prepared pitch set; null without pitch, or until PrepareData.
    const PreparedAudioSet* PreparedPitch() const { return pitch_ ? pitch_->PreparedSet() : nullptr; }
    // Unset without pitch, or until PrepareFittedSteps.
    const std::optional<PitchStatistics>& PitchScale() const { return pitch_scale_; }

private:
    Batch AssembleBatch(std::span<const uint32_t> rows);
    void EncodeRows();
    // Each of `rows`' frames in the prepared set: the frames its audio field carries.
    std::vector<int64_t> PreparedFrames(const std::vector<size_t>& rows) const;

    std::shared_ptr<const AudioManifest> manifest_;
    PreparedAudioReader reader_;
    std::optional<PreparedAudioReader> pitch_;  // the same recordings' pitch, in Hz
    std::optional<PitchStatistics> pitch_scale_;
    AudioEpochOrder order_;
    bool lowercase_ = true;
    bool has_speakers_ = false;
    bool speaker_bound_ = false;
    bool aligned_ = false;
    bool align_checked_ = false;
    bool durations_from_column_ = false;
    AudioDurationsCount durations_count_;  // what the column's numbers count
    std::optional<RoleTransform> transform_;

    std::optional<CharacterVocabulary> vocabulary_;
    std::vector<std::string> speakers_;
    // Every row's ids, one after another, and where each row's start (-1: not
    // usable) and how many; its speaker id (-1: unseen or none).
    std::vector<int32_t> text_ids_;
    std::vector<int64_t> text_start_;
    std::vector<int32_t> text_length_;
    size_t longest_text_ = 0;  // of every usable row
    mutable std::vector<int32_t> text_item_;  // each row's text, numbered (ItemNumbersAtRows); empty: not asked yet
    std::vector<int32_t> speaker_id_;
    // With durations from a column: every usable row's, fitted to its own
    // frames in the set (one per character), one after another, and where
    // each row's start (-1: not usable).
    std::vector<int32_t> durations_;
    std::vector<int64_t> durations_start_;
    bool durations_fitted_ = false;
};

// Refuses a batch row with no real step (TOFIX251 251.14, ruling Q3): a
// loss masked by the lengths divides by the batch's real steps on the device
// and reads nothing back, so every row brings at least one. `lengths` are the
// rows' steps (`rows`, numbered in `manifest`), `what` the part's steps
// ("text characters", "audio frames"). Throws "recording 7 ('a.wav') has 0
// audio frames: every row of a batch needs at least one real step".
void RefuseSpeechRowsWithoutSteps(const AudioManifest& manifest, std::span<const uint32_t> rows,
                                  const std::vector<int32_t>& lengths, const char* what);

// The speech batcher training and Run Test read for a paired speech entry:
// the graph's feature node, `split`'s parts (with the entry's group column),
// drop-last, the dataloader's shuffle and seed, the run's Normalize, and
// whether the run's speaker pin is wired (SetSpeakerBound), and whether
// its graph has a Monotonic Alignment (SetAligned). Throws as the batcher does.
std::shared_ptr<SpeechBatcher> MakeSpeechTrainingBatcher(const DataRegistry::AudioDatasetEntry& entry,
                                                         const TrainingConfiguration& config, int batch_size,
                                                         const SampleSplitSettings& split);

}  // namespace cyxwiz
