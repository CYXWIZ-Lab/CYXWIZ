#include "recordings_batcher.h"

#include "audio_clip_policy.h"
#include "audio_features.h"
#include "audio_manifest.h"
#include "data_types.h"
#include "fitted_step.h"
#include "paired_speech_text.h"
#include "pitch_statistics_fit.h"
#include "role_transform.h"
#include "run_pins.h"
#include "split_partitioning.h"

#include <arrayfire.h>
#include <arrow/api.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cmath>
#include <mutex>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <utility>

namespace cyxwiz {

namespace {

// The copy budget's name for the sounds' uploads (batch_uploads.h) and the log's.
constexpr const char* kName = "Recordings";

// Why `entry` cannot be read as recordings with their texts; empty when it can.
std::string EntryRefusal(const DataRegistry::AudioDatasetEntry& entry, const AudioPreprocessingConfig& config) {
    if (!entry.paired) return "the entry is not paired speech (recordings with their text)";
    if (!entry.manifest) return "the recordings have not been loaded: open the Data Input and select Apply";
    if (entry.clip_mode != AudioClipMode::Whole)
        return std::string("paired speech is read as whole recordings, and this entry's clip mode is ") +
               AudioClipModeWord(entry.clip_mode) + ": open the Data Input and select Apply to load it again";
    if (config.voice_activity && entry.durations_mode == AudioDurationsMode::Column) return kSpeechSilenceDurationsRefusal;
    return PairedSpeechFeaturesRefusal(config.has_feature_node, config.has_augmentation);
}

void Require(const arrow::Status& status) {
    if (!status.ok()) throw std::runtime_error("the table of the recordings cannot be made: " + status.ToString());
}

template <typename Builder>
std::shared_ptr<arrow::Array> Finished(Builder& builder) {
    std::shared_ptr<arrow::Array> made;
    Require(builder.Finish(&made));
    return made;
}

template <typename Text>
std::shared_ptr<arrow::Array> Texts(const AudioManifest& manifest, Text&& text) {
    arrow::LargeStringBuilder builder;
    int64_t bytes = 0;
    for (const AudioManifestRow& row : manifest.rows) bytes += static_cast<int64_t>(text(row).size());
    Require(builder.Reserve(static_cast<int64_t>(manifest.rows.size())));
    Require(builder.ReserveData(bytes));
    for (const AudioManifestRow& row : manifest.rows) builder.UnsafeAppend(text(row));
    return Finished(builder);
}

std::shared_ptr<arrow::Array> DurationLists(const AudioManifest& manifest) {
    auto values = std::make_shared<arrow::DoubleBuilder>();
    arrow::ListBuilder lists(arrow::default_memory_pool(), values);
    Require(lists.Reserve(static_cast<int64_t>(manifest.rows.size())));
    for (const AudioManifestRow& row : manifest.rows) {
        Require(lists.Append());
        Require(values->AppendValues(row.durations));
    }
    return Finished(lists);
}

std::shared_ptr<arrow::Array> Parts(const AudioManifest& manifest, const SampleSplitSettings& split) {
    std::vector<int8_t> of(manifest.rows.size(), int8_t{-1});
    const SampleSplitParts parts = SplitSamples(manifest.UsableRows(), manifest.Labels(), split, manifest.Groups());
    int8_t part = 0;
    for (const std::vector<size_t>* rows : {&parts.train, &parts.val, &parts.test}) {
        for (const size_t row : *rows) of[row] = part;
        ++part;
    }
    arrow::Int8Builder builder;
    Require(builder.AppendValues(of));
    return Finished(builder);
}

// A loaded set of recordings with their texts as a table: a row a recording, in
// the manifest's order, the file's columns of Sound, Text, Category and Number
// list, and each row's part of the split; none for a row that cannot be used.
std::shared_ptr<arrow::Table> RecordingsTable(const AudioManifest& manifest, const SampleSplitSettings& split) {
    const RecordingColumns& columns = manifest.columns;
    arrow::FieldVector fields;
    arrow::ArrayVector arrays;
    const auto add = [&](const std::string& name, std::shared_ptr<arrow::Array> values) {
        fields.push_back(arrow::field(name, values->type()));
        arrays.push_back(std::move(values));
    };
    add(columns.audio, Texts(manifest, [](const AudioManifestRow& row) -> const std::string& { return row.path; }));
    add(columns.text, Texts(manifest, [](const AudioManifestRow& row) -> const std::string& { return row.text; }));
    if (!columns.speaker.empty()) add(columns.speaker, Texts(manifest, [](const AudioManifestRow& row) -> const std::string& { return row.speaker; }));
    if (!columns.durations.empty()) add(columns.durations, DurationLists(manifest));
    add(kSplitPartitionColumn, Parts(manifest, split));
    return arrow::Table::Make(arrow::schema(std::move(fields)), std::move(arrays));
}

std::vector<size_t> TrainRows(const PartPreparation& preparation, size_t rows) {
    std::vector<size_t> train;
    for (size_t row = 0; row < rows; ++row)
        if (preparation.PartOf(row) == 0) train.push_back(row);
    return train;
}

// The step of `kind` that pin `pin` has; null: none.
const FittedStep* StepOf(const PartPreparation& preparation, const char* kind, const std::string& pin) {
    return preparation.fitted ? FindFittedStep(*preparation.fitted, kind, pin) : nullptr;
}

}  // namespace

// What the readers of one set share: its recordings and their pitch, prepared
// once.
class RecordingsSound {
public:
    RecordingsSound(const DataRegistry::AudioDatasetEntry& entry, const TrainingConfiguration& config, int batch_size)
        : manifest_(entry.manifest),
          reader_(entry, config.audio_preprocessing, batch_size, kName),
          durations_count_(entry.durations_count),
          lowercase_(entry.lowercase),
          aligned_(entry.durations_mode != AudioDurationsMode::Column &&
                   std::any_of(config.layers.begin(), config.layers.end(), [](const CompiledLayer& layer) {
                       return layer.type == gui::NodeType::MonotonicAlignment;
                   })) {
        if (config.audio_preprocessing.pitch) pitch_.emplace(entry, PitchFeatureOf(config.audio_preprocessing), batch_size, kName);
        reader_.SetWorkers(config.num_workers);
        if (pitch_) pitch_->SetWorkers(config.num_workers);
        reader_.SetPreparedCheck(ShortestTrimmedClipCheck(config, entry));
    }

    const AudioManifest& Manifest() const { return *manifest_; }
    const PreparedAudioReader& Reader() const { return reader_; }
    const PreparedAudioReader* PitchReader() const { return pitch_ ? &*pitch_ : nullptr; }
    void SetNormalize(const RoleTransform& transform) { reader_.SetNormalize(transform); }

    void Prepare(const std::function<bool()>& stopped) {
        std::lock_guard<std::mutex> lock(mutex_);
        reader_.PrepareData(stopped);
        if (pitch_) pitch_->PrepareData(stopped);
        if (prepared_) return;
        // A Monotonic Alignment gives every character at least one frame
        // (TOFIX251 251.16a), so every usable row needs a frame per character.
        if (aligned_) {
            const std::vector<size_t> usable = manifest_->UsableRows();
            if (const std::string too_few = SpeechAlignRefusal(*manifest_, usable, Frames(usable), lowercase_); !too_few.empty())
                throw std::runtime_error(too_few);
        }
        if (pitch_)
            for (const size_t row : manifest_->UsableRows())
                if (Steps(row) != Steps(row, *pitch_->PreparedSet()))
                    throw std::runtime_error("the prepared pitch has other frames than the prepared audio");
        prepared_ = true;
    }

    // Row `row`'s frames in the prepared set; 0: it is not in it.
    int32_t Steps(size_t row) const { return Steps(row, *reader_.PreparedSet()); }
    size_t LongestSteps() const {
        const PreparedAudioSet& set = *reader_.PreparedSet();
        int32_t longest = 1;
        for (size_t i = 0; i < set.Count(); ++i) longest = std::max(longest, set.Length(i));
        return static_cast<size_t>(longest);
    }

    // The per-bin statistics of Normalize, when it scales by them.
    std::vector<FittedStep> FitNormalize(const std::vector<FittedStep>& given, bool may_fit, const std::vector<size_t>& train,
                                         const std::function<bool()>& stopped) {
        std::lock_guard<std::mutex> lock(mutex_);
        return reader_.PrepareFittedSteps(given, may_fit, train, stopped);
    }
    // The scale of the pitch, from the fitted steps of part `part` or fitted now.
    void PreparePitchScale(const PartPreparation& preparation, const std::string& part) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (pitch_scale_) return;
        const std::vector<size_t> train = TrainRows(preparation, manifest_->rows.size());
        const auto step_of = [&](const char* kind, const char* what, const auto& fit) {
            if (const FittedStep* step = StepOf(preparation, kind, part)) return *step;
            if (!preparation.may_fit) throw std::runtime_error(std::string("the model's ") + what + " was not kept with it: train again");
            if (train.empty()) throw std::runtime_error(std::string("the ") + what + " is fitted on the Train rows, and the Train part has none");
            FittedStep step = fit();
            if (preparation.fitted) preparation.fitted->push_back(step);
            return step;
        };
        const bool per_speaker = pitch_->Preprocessing().pitch->per_speaker;
        std::vector<std::string> speakers;
        if (per_speaker) {
            const FittedStep names = step_of(kCategoryValues, "list of speakers", [&] {
                FittedStep step;
                step.kind = kCategoryValues;
                step.node = part;
                step.fitted_on = train.size();
                step.text["values"] = SpeakerNames(*manifest_, train);
                return step;
            });
            if (const auto values = names.text.find("values"); values != names.text.end()) speakers = values->second;
        }
        const FittedStep fitted = step_of(kAudioPitchStatistics, "pitch scale", [&] {
            return PitchStatisticsStep(FitPitchStatistics(*pitch_, train, SpeakerIds(*manifest_, train, speakers), speakers.size(), preparation.stopped),
                                       part, train.size());
        });
        PitchStatistics scale = PitchStatisticsOf(fitted);
        if (scale.speakers.size() != speakers.size())
            throw std::runtime_error("the model's pitch scale is for " + std::to_string(scale.speakers.size()) + " speakers, and this run scales " +
                                     (per_speaker ? std::to_string(speakers.size()) + " speakers" : "the whole set") + ": train again");
        if (!speakers.empty()) {
            constexpr size_t kNamed = 12;
            std::string each;
            for (size_t s = 0; s < std::min(kNamed, speakers.size()); ++s) {
                const PitchStatistics::Part& of = scale.speakers[s];
                each += (s ? ", " : "") + speakers[s] +
                        (of.frames ? " " + std::to_string(std::lround(std::exp(of.mean))) + " Hz" : " none (scaled as the whole set)");
            }
            if (speakers.size() > kNamed) each += " and " + std::to_string(speakers.size() - kNamed) + " more";
            spdlog::info("{}: the speakers' usual pitch: {}", kName, each);
        }
        std::vector<size_t> rows(manifest_->rows.size());
        for (size_t row = 0; row < rows.size(); ++row) rows[row] = row;
        speaker_of_ = SpeakerIds(*manifest_, rows, speakers);
        pitch_scale_ = std::move(scale);
    }

    // The rows' features, scaled (bins, frames, rows).
    af::array Features(std::span<const uint32_t> rows) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (reader_.Statistics() == "per_bin" && !reader_.BinStatistics())
            throw std::runtime_error("Normalize scales by the per-bin statistics of the Train recordings, and they were not prepared "
                                     "before the first batch");
        std::vector<int32_t> own;
        af::array features = reader_.ClipFeatures(rows, {}, own);
        return reader_.Scale(features, own);
    }
    // The rows' pitch, or where there is one: both are made at once, and a batch
    // that has both asks for them one after the other.
    af::array Pitch(std::span<const uint32_t> rows, bool voiced) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!std::equal(rows.begin(), rows.end(), pitch_rows_.begin(), pitch_rows_.end())) {
            pitch_rows_.clear();
            std::vector<int32_t> own;
            const af::array hz = pitch_->ClipFeatures(rows, {}, own);
            std::vector<PitchStatistics::Part> scale(rows.size());
            for (size_t i = 0; i < rows.size(); ++i) scale[i] = pitch_scale_->Of(speaker_of_[rows[i]]);
            pitch_values_ = NormalizePitch(hz, scale, voiced_);
            pitch_rows_.assign(rows.begin(), rows.end());
        }
        return voiced ? voiced_ : pitch_values_;
    }

    // Every usable row's durations as Mel frames that add up to its own frames
    // in the set, a list a row (none for a row that is not usable).
    std::shared_ptr<arrow::Table> DurationsInFrames(const std::string& column) const {
        const std::vector<size_t> usable = manifest_->UsableRows();
        const std::vector<int64_t> frames = Frames(usable);
        const int hop = AudioFeatureHop(reader_.Preprocessing(), reader_.SampleRate());
        if (const std::string refusal = SpeechDurationsRefusal(*manifest_, usable, frames, durations_count_, hop, reader_.SampleRate());
            !refusal.empty())
            throw std::runtime_error(refusal);
        auto values = std::make_shared<arrow::Int32Builder>();
        arrow::ListBuilder lists(arrow::default_memory_pool(), values);
        Require(lists.Reserve(static_cast<int64_t>(manifest_->rows.size())));
        for (size_t row = 0, i = 0; row < manifest_->rows.size(); ++row) {
            if (i == usable.size() || usable[i] != row) {
                Require(lists.AppendNull());
                continue;
            }
            const AudioManifestRow& of = manifest_->rows[row];
            const auto fitted = FitSpeechDurations(SpeechDurationsToMelFrames(of.durations, durations_count_, hop, reader_.SampleRate()), frames[i++]);
            if (!fitted) throw std::runtime_error("line " + std::to_string(of.line) + " ('" + of.path + "') has no durations");
            Require(lists.Append());
            Require(values->AppendValues(*fitted));
        }
        const auto made = Finished(lists);
        return arrow::Table::Make(arrow::schema({arrow::field(column, made->type())}), {made});
    }

    std::vector<float> Seconds() const { return SecondsOfRows(*manifest_, reader_.PreparedSet(), reader_.StepSeconds()); }
    // The speakers numbered as they come, by row; -1: none.
    std::vector<int> SpeakerNumbers() const {
        std::vector<int> of;
        of.reserve(manifest_->rows.size());
        std::unordered_map<std::string_view, int> speakers;
        for (const AudioManifestRow& row : manifest_->rows)
            of.push_back(row.speaker.empty() ? -1 : speakers.emplace(row.speaker, static_cast<int>(speakers.size())).first->second);
        return of;
    }

private:
    static int32_t Steps(size_t row, const PreparedAudioSet& set) {
        const int64_t at = set.RowOf(row);
        return at < 0 ? 0 : set.Length(static_cast<size_t>(at));
    }
    std::vector<int64_t> Frames(const std::vector<size_t>& rows) const {
        std::vector<int64_t> frames(rows.size());
        for (size_t i = 0; i < rows.size(); ++i) frames[i] = Steps(rows[i]);
        return frames;
    }

    std::mutex mutex_;  // the audio readers keep state between calls
    std::shared_ptr<const AudioManifest> manifest_;
    PreparedAudioReader reader_;
    std::optional<PreparedAudioReader> pitch_;  // the same recordings' pitch, in Hz
    AudioDurationsCount durations_count_;       // what the column's numbers count
    const bool lowercase_, aligned_;
    bool prepared_ = false;
    std::optional<PitchStatistics> pitch_scale_;
    std::vector<int32_t> speaker_of_;  // by row, for the scale
    std::vector<uint32_t> pitch_rows_;  // what the next two are of
    af::array pitch_values_, voiced_;
};

namespace {

// The recordings' values, made on the device.
class DeviceReader : public PartReader {
public:
    DeviceReader(const PartSource& source, std::shared_ptr<RecordingsSound> sound, size_t values)
        : PartReader(source), sound_(std::move(sound)) {
        format_.steps = true;
        format_.row = {values};
        format_.multiple = 32;  // PreparedAudioReader::ClipFeatures rounds its frames so
        format_.above = 256;
    }
    void Lengths(const BatchRows& batch, int32_t* lengths) const override {
        for (size_t i = 0; i < batch.rows.size(); ++i) lengths[i] = sound_->Steps(batch.rows[i]);
    }
    void Write(const BatchRows&, std::span<const int32_t>, size_t, std::byte*, PartScratch&) const override {
        throw std::logic_error("Pin '" + pin_.name + "': a recording's values are made on the device");
    }

protected:
    Tensor Rows(const af::array& values, const BatchRows& batch, size_t steps) const {
        if (static_cast<size_t>(values.dims(1)) != steps)
            throw std::logic_error("Pin '" + pin_.name + "': " + std::to_string(values.dims(1)) + " frames for a batch of " + std::to_string(steps));
        return Tensor::FromRowMajorFlatArray(af::flat(values), {batch.rows.size(), steps, format_.row.front()});
    }

    const std::shared_ptr<RecordingsSound> sound_;
};

class SoundReader final : public DeviceReader {
public:
    SoundReader(const PartSource& source, std::shared_ptr<RecordingsSound> sound)
        : DeviceReader(source, sound, sound->Reader().FeatureShape().bins) {}

    bool Prepare(const PartPreparation& preparation) override {
        sound_->Prepare(preparation.stopped);
        format_.longest = sound_->LongestSteps();
        // The Normalize node's step, whichever pin it scales: the run gives a
        // new one the node's name, as it does for clips.
        const auto in = [](const std::vector<FittedStep>* steps) { return steps ? FindFittedStep(*steps, kAudioBinStatistics) : nullptr; };
        const FittedStep* const added = in(preparation.fitted);  // by another pin of the same sound
        const FittedStep* const kept = added ? added : in(preparation.given);
        for (FittedStep& step : sound_->FitNormalize(kept ? std::vector<FittedStep>{*kept} : std::vector<FittedStep>{}, preparation.may_fit,
                                                     TrainRows(preparation, sound_->Manifest().rows.size()), preparation.stopped)) {
            if (added || !preparation.fitted) break;
            preparation.fitted->push_back(std::move(step));
        }
        return true;
    }
    bool WriteOnDevice(const BatchRows& batch, std::span<const int32_t>, size_t steps, Tensor& values) const override {
        const af::array features = sound_->Features(batch.rows);
        features.eval();
        values = Rows(features, batch, steps);
        return true;
    }
};

// A Pitch node's two parts, which no pin of the Data Loader gives.
class PitchPartReader final : public DeviceReader {
public:
    PitchPartReader(const PartSource& source, std::shared_ptr<RecordingsSound> sound, bool voiced)
        : DeviceReader(source, std::move(sound), 1), voiced_(voiced) {}

    bool Prepare(const PartPreparation& preparation) override {
        sound_->Prepare(preparation.stopped);
        format_.longest = sound_->LongestSteps();
        sound_->PreparePitchScale(preparation, kSpeechPitchField);
        return true;
    }
    bool WriteOnDevice(const BatchRows& batch, std::span<const int32_t>, size_t steps, Tensor& values) const override {
        values = Rows(sound_->Pitch(batch.rows, voiced_), batch, steps);
        return true;
    }

private:
    const bool voiced_;
};

// A Number list of the set: the durations, which are read as numbers are once
// they are frames.
class DurationsReader final : public PartReader {
public:
    DurationsReader(const PartSource& source, std::shared_ptr<RecordingsSound> sound)
        : PartReader(source), sound_(std::move(sound)), column_(source.table->schema()->field(source.columns.front())->name()) {
        format_.steps = true;
    }

    bool Prepare(const PartPreparation& preparation) override {
        sound_->Prepare(preparation.stopped);
        PartSource frames;
        frames.pin = pin_;
        frames.table = sound_->DurationsInFrames(column_);
        frames.columns = {0};
        frames_ = MakeNumberListReader(frames);
        const bool whole = frames_->Prepare(preparation);
        format_ = frames_->Format();
        return whole;
    }
    void Lengths(const BatchRows& batch, int32_t* lengths) const override { frames_->Lengths(batch, lengths); }
    void Write(const BatchRows& batch, std::span<const int32_t> lengths, size_t steps, std::byte* out, PartScratch& scratch) const override {
        frames_->Write(batch, lengths, steps, out, scratch);
    }

private:
    const std::shared_ptr<RecordingsSound> sound_;
    const std::string column_;
    std::unique_ptr<PartReader> frames_;
};

}  // namespace

RecordingsBatcher::RecordingsBatcher(PinsSource source, std::shared_ptr<const AudioManifest> manifest, std::shared_ptr<RecordingsSound> sound)
    : PinsBatcher(std::move(source)), manifest_(std::move(manifest)), sound_(std::move(sound)) {}

RecordingsBatcher::~RecordingsBatcher() = default;

std::optional<Batch> RecordingsBatcher::GetSourceSamples(const std::vector<size_t>& indices) {
    for (const size_t index : indices) {
        if (index >= manifest_->rows.size()) break;  // refused below
        const AudioManifestRow& row = manifest_->rows[index];
        if (!row.Usable())
            throw std::runtime_error("recording " + std::to_string(index) + " ('" + row.path + "') is left out of the data: " + row.unusable);
    }
    return PinsBatcher::GetSourceSamples(indices);
}

std::string RecordingsBatcher::SourceSampleName(size_t index) const {
    if (index >= manifest_->rows.size()) return {};
    const std::string& path = manifest_->rows[index].path;
    return path.substr(path.find_last_of('/') + 1);
}

const PreparedAudioSet* RecordingsBatcher::PreparedSet() const { return sound_->Reader().PreparedSet(); }
const PreparedAudioSet* RecordingsBatcher::PreparedPitch() const {
    return sound_->PitchReader() ? sound_->PitchReader()->PreparedSet() : nullptr;
}
const AudioFeatureShape& RecordingsBatcher::FeatureShape() const { return sound_->Reader().FeatureShape(); }

std::shared_ptr<RecordingsBatcher> MakeRecordingsBatcher(const DataRegistry::AudioDatasetEntry& entry,
                                                         const TrainingConfiguration& config, int batch_size,
                                                         const SampleSplitSettings& split) {
    if (const std::string refusal = EntryRefusal(entry, config.audio_preprocessing); !refusal.empty())
        throw std::invalid_argument(refusal);
    // Only the Normalize node's part is read: the pins are the targets.
    const RoleTransform transform = BuildRoleTransform(config, nullptr);
    if (transform.normalize && transform.statistics == "per_clip") throw std::invalid_argument(kSpeechPerClipRefusal);
    const auto sound = std::make_shared<RecordingsSound>(entry, config, batch_size);
    sound->SetNormalize(transform);

    TrainingConfiguration run = config;
    run.loader_pins.column_types = RecordingColumnTypes(entry.manifest->columns);
    const auto table = RecordingsTable(*entry.manifest, split);
    std::shared_ptr<const LabelPolicy> labels;
    PinsSource source = MakePinsSource(
        run, table, {}, PartitionValues(table), batch_size, labels, nullptr,
        [&](const PartSource& of) -> std::unique_ptr<PartReader> {
            PartSource part = of;
            part.lowercase = entry.lowercase;
            if (part.pin.type == kSoundType) return std::make_unique<SoundReader>(part, sound);
            if (part.pin.type == kNumberListType) return std::make_unique<DurationsReader>(part, sound);
            return MakePartReader(part);
        });
    for (const CompiledFieldPin& field : config.fields) {
        const bool voiced = field.name == kSpeechVoicedField;
        if (!config.audio_preprocessing.pitch || !field.type.empty() || field.role == FieldRole::Unwired || (!voiced && field.name != kSpeechPitchField))
            continue;
        PartSource part;
        part.pin.name = field.name;
        part.pin.type = kSoundType;
        source.readers.push_back(std::make_unique<PitchPartReader>(part, sound, voiced));
    }
    source.prepare = [sound](const std::function<bool()>& stopped) { sound->Prepare(stopped); };
    source.classes.reset();  // the order numbers the speakers itself, also those the Train rows lack
    source.row_classes = [sound] { return sound->SpeakerNumbers(); };
    source.row_lengths = [sound] { return sound->Seconds(); };
    auto batcher = std::make_shared<RecordingsBatcher>(std::move(source), entry.manifest, sound);
    batcher->SetRoleTransform(transform);
    return batcher;
}

}  // namespace cyxwiz
