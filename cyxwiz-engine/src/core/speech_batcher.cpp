#include "speech_batcher.h"
#include "audio_clip_policy.h"
#include "audio_features.h"
#include "audio_manifest.h"
#include "batch_uploads.h"
#include "fitted_step.h"
#include "path_text.h"
#include "pitch_statistics_fit.h"
#include "role_transform.h"
#include <arrayfire.h>
#include <spdlog/spdlog.h>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>

namespace cyxwiz {

namespace {

// The copy budget's name for this batcher's uploads (batch_uploads.h) and
// its log lines.
constexpr const char* kUploader = "SpeechBatcher";

// Why `entry` cannot be read as paired speech with `config`; empty when it can.
std::string SpeechEntryRefusal(const DataRegistry::AudioDatasetEntry& entry, const AudioPreprocessingConfig& config) {
    if (!entry.paired) return "the entry is not paired speech (recordings with their text)";
    if (!entry.manifest) return "the recordings have not been loaded: open the Data Input and select Apply";
    if (entry.clip_mode != AudioClipMode::Whole)
        return std::string("paired speech is read as whole recordings, and this entry's clip mode is ") +
               AudioClipModeWord(entry.clip_mode) + ": open the Data Input and select Apply to load it again";
    if (config.voice_activity && entry.durations_mode == AudioDurationsMode::Column) return kSpeechSilenceDurationsRefusal;
    return PairedSpeechFeaturesRefusal(config.has_feature_node, config.has_augmentation);
}

// Texts longer than this many characters are padded to a multiple of kTextStep.
constexpr size_t kTextStep = 16, kTextStepAbove = 64;

// A batch tensor as wide as the batch's text: one upload, its
// bytes counted without its shape, so the run's upload groups stay one per part.
Tensor PaddedUpload(const char* part, size_t rows, size_t width, const void* data, DataType dtype) {
    RecordVariableBatchUpload(kUploader, part, BatchUploadReason::Batch, rows * width, dtype);
    return Tensor({rows, width}, data, dtype);
}

const DataRegistry::AudioDatasetEntry& Checked(const DataRegistry::AudioDatasetEntry& entry,
                                               const AudioPreprocessingConfig& config) {
    if (const std::string refusal = SpeechEntryRefusal(entry, config); !refusal.empty())
        throw std::invalid_argument(refusal);
    return entry;
}

}  // namespace

SpeechBatcher::SpeechBatcher(const DataRegistry::AudioDatasetEntry& entry,
                             const AudioPreprocessingConfig& preprocess_config, int batch_size,
                             const SampleSplitSettings& split, bool shuffle, uint32_t shuffle_seed)
    : manifest_(Checked(entry, preprocess_config).manifest),
      reader_(entry, preprocess_config, batch_size, kUploader),
      order_(entry, split, batch_size, shuffle, shuffle_seed, kUploader),
      lowercase_(entry.lowercase),
      durations_from_column_(entry.durations_mode == AudioDurationsMode::Column),
      durations_count_(entry.durations_count) {
    if (preprocess_config.pitch) pitch_.emplace(entry, PitchFeatureOf(preprocess_config), batch_size, kUploader);
    for (const size_t row : manifest_->UsableRows())
        has_speakers_ = has_speakers_ || !manifest_->rows[row].speaker.empty();
    Reset();
    spdlog::info("SpeechBatcher: {} train / {} validation / {} test recordings, features [up to {} frames x {} bins], "
                 "batch_size={}, fields text{}{}, audio{}",
                 SamplesIn(BatcherPhase::Train), SamplesIn(BatcherPhase::Val), SamplesIn(BatcherPhase::Test),
                 reader_.FeatureShape().frames, reader_.FeatureShape().bins, batch_size,
                 has_speakers_ ? ", speaker" : "", durations_from_column_ ? ", durations" : "", pitch_ ? ", pitch, voiced" : "");
}

SpeechBatcher::~SpeechBatcher() = default;

void SpeechBatcher::SetRoleTransform(const RoleTransform& transform) {
    if (transform.normalize && transform.statistics == "per_clip")
        throw std::invalid_argument(kSpeechPerClipRefusal);
    transform_ = transform;
    reader_.SetNormalize(transform);
}

std::vector<FittedStep> SpeechBatcher::PrepareFittedSteps(const std::vector<FittedStep>& given, bool may_fit,
                                                          const std::function<bool()>& stopped) {
    const std::vector<size_t>& train = Part(BatcherPhase::Train);
    std::vector<FittedStep> steps;
    // A step the model was kept with, else one fitted on the Train rows.
    const auto take = [&](const char* kind, const char* what, const std::function<FittedStep()>& fit) {
        if (const FittedStep* step = FindFittedStep(given, kind)) return *step;
        if (!may_fit)
            throw std::runtime_error(std::string("the model's ") + what + " was not kept with it: train again");
        if (train.empty())
            throw std::runtime_error(std::string("the ") + what + " is fitted on the Train rows, and the Train part has none");
        if (stopped && stopped()) throw std::runtime_error(std::string("stopped before the ") + what + " was fitted");
        return fit();
    };
    steps.push_back(take(kTextCharacters, "character vocabulary",
                         [&] { return FitCharacterVocabulary(*manifest_, train, lowercase_, {}); }));
    CharacterVocabulary vocabulary = CharacterVocabularyOf(steps.back());
    if (const std::string change = SpeechLowercaseChange(vocabulary, lowercase_); !change.empty())
        throw std::runtime_error(change);
    std::vector<std::string> speakers;
    if (has_speakers_) {
        steps.push_back(take(kSpeakerMap, "speaker map", [&] { return FitSpeakerMap(*manifest_, train, {}); }));
        speakers = SpeakerMapOf(steps.back());
        // A wired speaker pin reads no -1 (Compile's check, again on the rows as they are now).
        if (speaker_bound_) {
            const std::string refusal =
                UnseenSpeakersRefusal(UnseenSpeakerRows(*manifest_, Part(BatcherPhase::Val), speakers).size(),
                                      UnseenSpeakerRows(*manifest_, Part(BatcherPhase::Test), speakers).size());
            if (!refusal.empty()) throw std::runtime_error(refusal);
        }
    }
    for (FittedStep& step : reader_.PrepareFittedSteps(given, may_fit, train, stopped)) steps.push_back(std::move(step));
    if (pitch_) {
        const bool per_speaker = pitch_->Preprocessing().pitch->per_speaker;
        const std::vector<int32_t> ids = SpeakerIds(*manifest_, train, speakers);
        steps.push_back(take(kAudioPitchStatistics, "pitch scale", [&] {
            return PitchStatisticsStep(
                FitPitchStatistics(*pitch_, train, ids, per_speaker ? speakers.size() : 0, stopped), {}, train.size());
        }));
        PitchStatistics scale = PitchStatisticsOf(steps.back());
        if (scale.speakers.size() != (per_speaker ? speakers.size() : 0))
            throw std::runtime_error("the model's pitch scale is for " + std::to_string(scale.speakers.size()) +
                                     " speakers, and this run scales " +
                                     (per_speaker ? std::to_string(speakers.size()) + " speakers" : "the whole set") +
                                     ": train again");
        if (per_speaker && !speakers.empty()) {
            constexpr size_t kNamed = 12;
            std::string each;
            for (size_t s = 0; s < std::min(kNamed, speakers.size()); ++s) {
                const PitchStatistics::Part& part = scale.speakers[s];
                each += (s ? ", " : "") + speakers[s] +
                        (part.frames ? " " + std::to_string(std::lround(std::exp(part.mean))) + " Hz" : " none (scaled as the whole set)");
            }
            if (speakers.size() > kNamed) each += " and " + std::to_string(speakers.size() - kNamed) + " more";
            spdlog::info("SpeechBatcher: the speakers' usual pitch: {}", each);
        }
        pitch_scale_ = std::move(scale);
    }
    vocabulary_ = std::move(vocabulary);
    speakers_ = std::move(speakers);
    EncodeRows();
    return steps;
}

// Each part's texts through the vocabulary (the characters it lacks counted
// per part, said once; every usable row is in a part), and every row's
// speaker id.
void SpeechBatcher::EncodeRows() {
    const size_t count = manifest_->rows.size();
    text_ids_.clear();
    text_start_.assign(count, -1);
    text_length_.assign(count, 0);
    text_item_.clear();
    for (const auto& [phase, name] : {std::pair{BatcherPhase::Train, "Train"}, std::pair{BatcherPhase::Val, "Validation"},
                                      std::pair{BatcherPhase::Test, "Test"}}) {
        const std::vector<size_t>& rows = Part(phase);
        SpeechUnknownCharacters unknown;
        const SpeechTokenIds ids = EncodeSpeechText(*manifest_, rows, *vocabulary_, &unknown);
        for (size_t i = 0; i < rows.size(); ++i) {
            text_start_[rows[i]] = static_cast<int64_t>(text_ids_.size());
            text_length_[rows[i]] = ids.offsets[i + 1] - ids.offsets[i];
            text_ids_.insert(text_ids_.end(), ids.ids.begin() + ids.offsets[i], ids.ids.begin() + ids.offsets[i + 1]);
        }
        if (const std::string said = SpeechUnknownCharactersText(name, unknown); !said.empty())
            spdlog::warn("SpeechBatcher: {}", said);
    }
    longest_text_ = count ? static_cast<size_t>(*std::max_element(text_length_.begin(), text_length_.end())) : 0;
    speaker_id_.assign(count, -1);
    if (has_speakers_) {
        const std::vector<size_t> usable = manifest_->UsableRows();
        const std::vector<int32_t> ids = SpeakerIds(*manifest_, usable, speakers_);
        for (size_t i = 0; i < usable.size(); ++i) speaker_id_[usable[i]] = ids[i];
    }
}

bool SpeechBatcher::ItemNumbersAtRows(const std::string& part, const std::vector<int64_t>& rows,
                                      std::vector<int32_t>& items, std::string& error) const {
    if (part != kSpeechTextField) {
        error = "only the text says which recordings are the same item, not the " + (part.empty() ? "labels" : part);
        return false;
    }
    if (text_item_.empty()) {
        // By the ids the model and the loss read: a character the vocabulary
        // lacks is the same to both as any other it lacks.
        text_item_.assign(text_start_.size(), -1);
        std::unordered_map<std::string_view, int32_t> numbers;
        for (size_t row = 0; row < text_start_.size(); ++row) {
            if (text_start_[row] < 0) continue;
            const std::string_view text(reinterpret_cast<const char*>(text_ids_.data() + text_start_[row]),
                                        static_cast<size_t>(text_length_[row]) * sizeof(int32_t));
            text_item_[row] = numbers.emplace(text, static_cast<int32_t>(numbers.size())).first->second;
        }
    }
    items.clear();
    items.reserve(rows.size());
    for (const int64_t row : rows) {
        if (row < 0 || static_cast<size_t>(row) >= text_item_.size() || text_item_[static_cast<size_t>(row)] < 0) {
            error = "recording " + std::to_string(row) + " has no text in the batcher";
            return false;
        }
        items.push_back(text_item_[static_cast<size_t>(row)]);
    }
    return true;
}

std::vector<int64_t> SpeechBatcher::PreparedFrames(const std::vector<size_t>& rows) const {
    const PreparedAudioSet& set = *reader_.PreparedSet();
    std::vector<int64_t> frames(rows.size());
    for (size_t i = 0; i < rows.size(); ++i) frames[i] = set.Length(static_cast<size_t>(set.RowOf(rows[i])));
    return frames;
}

void SpeechBatcher::PrepareData(const std::function<bool()>& stopped) {
    reader_.PrepareData(stopped);
    if (pitch_) pitch_->PrepareData(stopped);
    order_.ReadPreparedLengths(*reader_.PreparedSet(), reader_.StepSeconds());
    // A7 (TOFIX251 251.16a): a Monotonic Alignment gives every character at
    // least one frame, so every usable row, in every part, needs a frame per
    // character in the set. Checked once, before the first step.
    if (aligned_ && !durations_from_column_ && !align_checked_) {
        const std::vector<size_t> usable = manifest_->UsableRows();
        if (const std::string too_few = SpeechAlignRefusal(*manifest_, usable, PreparedFrames(usable), lowercase_);
            !too_few.empty())
            throw std::runtime_error(too_few);
        align_checked_ = true;
    }
    if (!durations_from_column_ || durations_fitted_) return;
    // Every usable row's durations, made Mel frames, against its own frames in
    // the set: the frames its audio field carries.
    const std::vector<size_t> usable = manifest_->UsableRows();
    const std::vector<int64_t> frames = PreparedFrames(usable);
    const int hop = AudioFeatureHop(reader_.Preprocessing(), reader_.SampleRate());
    if (const std::string refusal = SpeechDurationsRefusal(*manifest_, usable, frames, durations_count_, hop, reader_.SampleRate());
        !refusal.empty())
        throw std::runtime_error(refusal);
    durations_.clear();
    durations_start_.assign(manifest_->rows.size(), -1);
    for (size_t i = 0; i < usable.size(); ++i) {
        const auto fitted = FitSpeechDurations(
            SpeechDurationsToMelFrames(manifest_->rows[usable[i]].durations, durations_count_, hop,
                                       reader_.SampleRate()),
            frames[i]);
        if (!fitted)  // a row without durations: the Data Input left none usable without them
            throw std::runtime_error("line " + std::to_string(manifest_->rows[usable[i]].line) + " ('" +
                                     manifest_->rows[usable[i]].path + "') has no durations");
        durations_start_[usable[i]] = static_cast<int64_t>(durations_.size());
        durations_.insert(durations_.end(), fitted->begin(), fitted->end());
    }
    durations_fitted_ = true;
}

Batch SpeechBatcher::GetNextBatch() {
    const std::span<const uint32_t> rows = order_.Rows().BatchRows();
    if (rows.empty()) return {};
    Batch batch = AssembleBatch(rows);
    order_.Rows().Advance();
    batch.last = IsEpochComplete();
    return batch;
}

std::optional<Batch> SpeechBatcher::GetSourceSamples(const std::vector<size_t>& indices) {
    if (indices.empty()) return std::nullopt;
    for (const size_t index : indices) {
        if (index >= manifest_->rows.size())
            throw std::out_of_range("recording " + std::to_string(index) + " is outside the " +
                                    std::to_string(manifest_->rows.size()) + " recordings");
        const auto& row = manifest_->rows[index];
        if (!row.Usable())
            throw std::runtime_error("recording " + std::to_string(index) + " ('" + row.path +
                                     "') is left out of the data: " + row.unusable);
    }
    return AssembleBatch(std::vector<uint32_t>(indices.begin(), indices.end()));
}

size_t SpeechBatcher::SourceSampleCount() const { return manifest_->rows.size(); }

std::optional<BatcherPhase> SpeechBatcher::SourceSamplePart(size_t index) const {
    for (const BatcherPhase phase : {BatcherPhase::Train, BatcherPhase::Val, BatcherPhase::Test}) {
        const auto& part = Part(phase);
        if (std::find(part.begin(), part.end(), index) != part.end()) return phase;
    }
    return std::nullopt;
}

std::string SpeechBatcher::SourceSampleName(size_t index) const {
    if (index >= manifest_->rows.size()) return {};
    const std::string& path = manifest_->rows[index].path;
    return path.substr(path.find_last_of('/') + 1);
}

void RefuseSpeechRowsWithoutSteps(const AudioManifest& manifest, std::span<const uint32_t> rows,
                                  const std::vector<int32_t>& lengths, const char* what) {
    for (size_t i = 0; i < lengths.size(); ++i) {
        if (lengths[i] > 0) continue;
        const size_t row = rows[i];
        const std::string path = row < manifest.rows.size() ? manifest.rows[row].path : std::string();
        throw std::runtime_error("recording " + std::to_string(row) + " ('" + path.substr(path.find_last_of('/') + 1) +
                                 "') has 0 " + what + ": every row of a batch needs at least one real step");
    }
}

Batch SpeechBatcher::AssembleBatch(std::span<const uint32_t> rows) {
    const size_t n = rows.size();
    if (!vocabulary_)
        throw std::runtime_error("SpeechBatcher: the character vocabulary was not prepared before the first batch");
    if (reader_.Statistics() == "per_bin" && !reader_.BinStatistics())
        throw std::runtime_error("SpeechBatcher: Normalize scales by the per-bin statistics of the Train recordings, "
                                 "and they were not prepared before the first batch");
    if (pitch_ && !pitch_scale_)
        throw std::runtime_error("SpeechBatcher: the pitch scale was not prepared before the first batch");
    if (durations_from_column_ && !durations_fitted_) PrepareData();

    // The text: each row's ids, padded with [PAD] (0) to the longest (of long
    // texts, rounded up: PaddedBatchSteps).
    std::vector<int32_t> text_lengths(n);
    size_t width = 0;
    for (size_t i = 0; i < n; ++i) {
        if (text_start_[rows[i]] < 0)
            throw std::runtime_error("recording " + std::to_string(rows[i]) + " has no text in the batcher");
        text_lengths[i] = text_length_[rows[i]];
        width = std::max(width, static_cast<size_t>(text_lengths[i]));
    }
    RefuseSpeechRowsWithoutSteps(*manifest_, rows, text_lengths, "text characters");
    width = PaddedBatchSteps(width, longest_text_, kTextStep, kTextStepAbove);
    std::vector<int64_t> text(n * width, kSpeechTextPadId);
    for (size_t i = 0; i < n; ++i)
        std::copy_n(text_ids_.begin() + text_start_[rows[i]], text_lengths[i], text.begin() + i * width);

    Batch batch;
    const Tensor text_lengths_tensor = HostBatchTensor(kUploader, "text lengths", {n}, text_lengths.data(), DataType::Int32);
    batch.fields.push_back(
        {kSpeechTextField, PaddedUpload("text ids", n, width, text.data(), DataType::Int64), text_lengths_tensor});
    if (has_speakers_) {
        std::vector<int64_t> speakers(n);
        for (size_t i = 0; i < n; ++i) speakers[i] = speaker_id_[rows[i]];
        batch.fields.push_back({kSpeechSpeakerField, HostBatchTensor(kUploader, "speaker ids", {n}, speakers.data(),
                                                                     DataType::Int64), Tensor()});
    }
    if (durations_from_column_) {
        std::vector<int32_t> durations(n * width, 0);
        for (size_t i = 0; i < n; ++i) {
            if (durations_start_[rows[i]] < 0)
                throw std::runtime_error("recording " + std::to_string(rows[i]) + " has no durations in the batcher");
            std::copy_n(durations_.begin() + durations_start_[rows[i]], text_lengths[i], durations.begin() + i * width);
        }
        batch.fields.push_back({kSpeechDurationsField,
                                PaddedUpload("durations", n, width, durations.data(), DataType::Int32),
                                text_lengths_tensor});
    }

    // The audio: the whole recordings' features (nothing drawn), Normalize.
    std::vector<int32_t> own_frames;
    af::array features = reader_.Scale(reader_.ClipFeatures(rows, {}, own_frames), own_frames);
    features.eval();
    RefuseSpeechRowsWithoutSteps(*manifest_, rows, own_frames, "audio frames");
    const auto frames = static_cast<size_t>(features.dims(1));
    batch.fields.push_back({kSpeechAudioField,
                            Tensor::FromRowMajorFlatArray(af::flat(features), {n, frames, reader_.FeatureShape().bins}),
                            Tensor({n}, own_frames.data(), DataType::Int32)});
    if (pitch_) {
        std::vector<int32_t> pitch_frames;
        const af::array hz = pitch_->ClipFeatures(rows, {}, pitch_frames);
        // The same recordings on the same frames, padded by the same rule.
        if (pitch_frames != own_frames || static_cast<size_t>(hz.dims(1)) != frames)
            throw std::runtime_error("SpeechBatcher: the prepared pitch has other frames than the prepared audio");
        std::vector<PitchStatistics::Part> scale(n);
        for (size_t i = 0; i < n; ++i) scale[i] = pitch_scale_->Of(speaker_id_[rows[i]]);
        af::array voiced;
        const af::array pitch = NormalizePitch(hz, scale, voiced);
        const Tensor lengths = batch.fields.back().lengths;
        batch.fields.push_back({kSpeechPitchField, Tensor::FromRowMajorFlatArray(af::flat(pitch), {n, frames, 1}), lengths});
        batch.fields.push_back({kSpeechVoicedField, Tensor::FromRowMajorFlatArray(af::flat(voiced), {n, frames, 1}), lengths});
    }
    // Recording numbers in the set: results and the oracle join back by them.
    batch.row_ids.assign(rows.begin(), rows.end());
    batch.size = n;
    return batch;
}

std::shared_ptr<SpeechBatcher> MakeSpeechTrainingBatcher(const DataRegistry::AudioDatasetEntry& entry,
                                                         const TrainingConfiguration& config, int batch_size,
                                                         const SampleSplitSettings& split) {
    auto batcher = std::make_shared<SpeechBatcher>(entry, config.audio_preprocessing, batch_size, split, config.shuffle,
                                                   static_cast<uint32_t>(config.dataloader_seed));
    batcher->SetLoader(LoaderRowOrder(config, batch_size));
    batcher->SetWorkers(config.num_workers);
    // Only the Normalize node's part is read: the fields are the targets.
    batcher->SetRoleTransform(BuildRoleTransform(config, nullptr));
    for (const CompiledFieldPin& field : config.fields)
        if (field.name == kSpeechSpeakerField && field.role != FieldRole::Unwired) batcher->SetSpeakerBound(true);
    batcher->SetAligned(std::any_of(config.layers.begin(), config.layers.end(), [](const CompiledLayer& layer) {
        return layer.type == gui::NodeType::MonotonicAlignment;
    }));
    batcher->SetPreparedCheck(ShortestTrimmedClipCheck(config, entry));
    return batcher;
}

}  // namespace cyxwiz
