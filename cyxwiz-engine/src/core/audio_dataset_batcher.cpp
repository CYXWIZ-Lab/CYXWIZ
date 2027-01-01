#include "audio_dataset_batcher.h"
#include "sample_transform_history.h"
#include "audio_augmentation.h"
#include "audio_draw_capture.h"
#include <cmath>
#include <sstream>
#include "audio_clip_policy.h"
#include "audio_clip_waves.h"
#include "batch_uploads.h"
#include "graph_topology_utils.h"
#include "noise_removal.h"
#include "paired_speech_text.h"
#include "path_text.h"
#include "training_batcher_setup.h"
#include <arrayfire.h>
#include <spdlog/spdlog.h>
#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>

namespace cyxwiz {

namespace {

// The copy budget's name for this batcher's uploads (batch_uploads.h).
constexpr const char* kUploader = "AudioDatasetBatcher";

}  // namespace

AudioDatasetBatcher::~AudioDatasetBatcher() = default;

AudioDatasetBatcher::AudioDatasetBatcher(
    const DataRegistry::AudioDatasetEntry& entry,
    const AudioPreprocessingConfig& preprocess_config,
    int batch_size,
    const SampleSplitSettings& split,
    bool shuffle,
    uint32_t shuffle_seed)
    : manifest_(entry.manifest), reader_(entry, preprocess_config, batch_size, kUploader),
      order_(entry, split, batch_size, shuffle, shuffle_seed, kUploader)
{
    Reset();
    const std::string input =
        reader_.Preprocessing().has_feature_node
            ? "features [" + std::string(reader_.ClipMode() == AudioClipMode::Whole ? "up to " : "") +
                  std::to_string(reader_.FeatureShape().frames) + " frames x " +
                  std::to_string(reader_.FeatureShape().bins) + " bins] (n_fft " +
                  std::to_string(reader_.Preprocessing().spec.n_fft) + ", hop " +
                  std::to_string(reader_.Preprocessing().spec.HopLength()) + ")"
            : "the raw waveform [" + std::string(reader_.ClipMode() == AudioClipMode::Whole ? "up to " : "") +
                  std::to_string(reader_.FeatureShape().frames) + " samples x 1]";
    spdlog::info("AudioDatasetBatcher: {} train / {} validation / {} test clips, {} classes, {}, clip mode {}, "
                 "batch_size={}, prepared as {}{}",
                 SamplesIn(BatcherPhase::Train), SamplesIn(BatcherPhase::Val), SamplesIn(BatcherPhase::Test),
                 manifest_->class_names.size(), input, AudioClipModeWord(reader_.ClipMode()), batch_size,
                 PreparedAudioKindWord(reader_.SetKind()),
                 reader_.Preprocessing().has_augmentation
                     ? std::string(", Audio Augmentation on ") +
                           (reader_.Preprocessing().AugmentsHeldOut() ? "every clip" : "Train clips only") + ": " +
                           AudioAugmentationSummary(reader_.Preprocessing().augmentation)
                     : std::string());
}

void AudioDatasetBatcher::SetParts(bool sound, bool clean) {
    if ((sound || clean) && !reader_.Preprocessing().reads_waves)
        throw std::logic_error("AudioDatasetBatcher: the batch's sound parts need a prepared set of waveforms");
    parts_ = true;
    sound_part_ = sound;
    clean_part_ = clean;
}

void AudioDatasetBatcher::PrepareData(const std::function<bool()>& stopped) {
    reader_.PrepareData(stopped);
    order_.ReadPreparedLengths(*reader_.PreparedSet(), reader_.StepSeconds());
}

Batch AudioDatasetBatcher::GetNextBatch() {
    SplitRowOrder& order = order_.Rows();
    const std::span<const uint32_t> rows = order.BatchRows();
    if (rows.empty()) return {};
    Batch batch = AssembleBatch(rows, order.Phase() == BatcherPhase::Train);
    order.Advance();
    batch.last = IsEpochComplete();
    return batch;
}

size_t AudioDatasetBatcher::SourceSampleCount() const {
    return manifest_->rows.size();
}

std::optional<Batch> AudioDatasetBatcher::GetSourceSamples(const std::vector<size_t>& indices) {
    if (indices.empty()) return std::nullopt;
    for (const size_t index : indices) {
        if (index >= manifest_->rows.size())
            throw std::out_of_range("clip " + std::to_string(index) + " is outside the " +
                                    std::to_string(manifest_->rows.size()) + " clips");
        const auto& row = manifest_->rows[index];
        if (!row.Usable())
            throw std::runtime_error("clip " + std::to_string(index) + " ('" + row.path + "') is left out of the data: " +
                                     row.unusable);
    }
    return AssembleBatch(std::vector<uint32_t>(indices.begin(), indices.end()), false);
}

std::optional<BatcherPhase> AudioDatasetBatcher::SourceSamplePart(size_t index) const {
    for (const BatcherPhase phase : {BatcherPhase::Train, BatcherPhase::Val, BatcherPhase::Test}) {
        const auto& part = Part(phase);
        if (std::find(part.begin(), part.end(), index) != part.end()) return phase;
    }
    return std::nullopt;
}

std::string AudioDatasetBatcher::SourceSampleName(size_t index) const {
    if (index >= manifest_->rows.size()) return {};
    const std::string& path = manifest_->rows[index].path;
    return path.substr(path.find_last_of('/') + 1);
}

std::vector<int> AudioDatasetBatcher::ClassesOf(BatcherPhase phase) const {
    std::vector<int> classes;
    const auto& indices = Part(phase);
    classes.reserve(indices.size());
    for (const size_t index : indices) classes.push_back(manifest_->rows[index].label);
    return classes;
}

std::vector<std::string> AudioDatasetBatcher::ClassNames() const {
    return RunClassNames(targets_ ? targets_->labels.get() : nullptr, manifest_->class_names);
}

Batch AudioDatasetBatcher::AssembleBatch(std::span<const uint32_t> indices, bool train) {
    if (!targets_)
        throw std::runtime_error("AudioDatasetBatcher: the clips' labels have no target form: the run's role "
                                 "transform was not set before the first batch");
    if (reader_.Statistics() == "per_bin" && !reader_.BinStatistics())
        throw std::runtime_error("AudioDatasetBatcher: Normalize scales by the per-bin statistics of the Train clips, "
                                 "and they were not prepared before the first batch");
    const size_t actual_size = indices.size();
    std::vector<int32_t> own_frames;
    const AudioPreprocessingConfig& preprocessing = reader_.Preprocessing();
    // The Audio Augmentation changes a training pass's Train clips, drawn from
    // the epoch; Validation and Test clips are read as they are, or, when it
    // applies to them too, drawn from one round of their own.
    AudioClipDraw draw;
    draw.random_window = train;
    draw.augment = train || preprocessing.AugmentsHeldOut();
    draw.round = train ? order_.AugmentationRound() : kHeldOutAugmentationRound;
    std::vector<int64_t> keys(indices.begin(), indices.end());
    if (train)
        for (size_t i = 0; i < actual_size; ++i) keys[i] = order_.Rows().DrawKey(i);
    draw.keys = keys;
    AudioClipWaves waves;
    std::optional<AudioDrawCapture> capture;
    if (TakeTrace(actual_size)) capture.emplace();
    af::array features = reader_.Scale(
        reader_.ClipFeatures(indices, draw, own_frames, sound_part_ || clean_part_ ? &waves : nullptr),
        own_frames);
    if (draw.augment && preprocessing.has_augmentation && preprocessing.augmentation.OnFeatures()) {
        // The masks after Normalize: a masked value is the scaled features' 0.
        features = MaskAudioFeatures(features, own_frames, keys, draw.round, preprocessing.augmentation,
                                     AudioFeatureBlocks(preprocessing),
                                     static_cast<size_t>(preprocessing.options.frame_values.Count()), kUploader);
        reader_.RecordAugmentationDevice();
    }
    features.eval();

    Batch batch;
    const auto frames = static_cast<size_t>(features.dims(1));
    Tensor data = Tensor::FromRowMajorFlatArray(af::flat(features), {actual_size, frames, reader_.FeatureShape().bins});
    Tensor lengths({actual_size}, own_frames.data(), DataType::Int32);
    if (parts_) {
        // Each part [clips, steps, values] with its own steps; no label is read.
        const auto part = [&](const char* name, const af::array& wave) {
            batch.fields.push_back({name,
                                    Tensor::FromRowMajorFlatArray(af::flat(wave), {actual_size, static_cast<size_t>(wave.dims(0)), 1}),
                                    Tensor({actual_size}, waves.own.data(), DataType::Int32)});
        };
        batch.fields.push_back({kSpeechAudioField, std::move(data), std::move(lengths)});
        if (sound_part_) part(kSoundPart, waves.sound);
        if (clean_part_) part(kCleanPart, waves.clean);
    } else {
        std::vector<int> classes;
        classes.reserve(actual_size);
        for (size_t i = 0; i < actual_size; ++i) classes.push_back(manifest_->rows[indices[i]].label);
        batch.data = std::move(data);
        batch.lengths = std::move(lengths);
        batch.labels = ItemTargets(*targets_, classes, "AudioDatasetBatcher");
    }
    // Clip numbers in the dataset: test results name the clips with them.
    batch.row_ids.assign(indices.begin(), indices.end());
    batch.size = actual_size;
    if (capture) try {
        auto trace=std::make_shared<backward_history::BatchReceipt>();
        trace->rows=batch.row_ids;
        trace->origin={backward_history::ReaderKind::Audio,order_.Rows().Place()};
        const bool reuse=reader_.SetKind()==PreparedAudioKind::Features;
        const auto shape=std::to_string(frames)+" frames x "+std::to_string(reader_.FeatureShape().bins)+" bins";
        if (!reuse && preprocessing.has_augmentation && preprocessing.augmentation.OnWaveforms())
            trace->Add("Waveform augmentation","Waveform","Augmented waveform",[&](size_t i) {
                if (!draw.augment) return std::string("Skipped for held-out samples");
                if (i>=capture->waveform.size()) return std::string("Draw unavailable");
                const auto& d=capture->waveform[i];
                std::ostringstream text;
                if (d.gain_db==0) text<<"No gain";
                else text<<"Gain "<<d.gain_db<<" dB";
                if (std::isfinite(d.snr_db)) text<<"   Noise SNR "<<d.snr_db<<" dB";
                if (std::isfinite(d.recorded_snr_db)) text<<"   Recorded noise SNR "<<d.recorded_snr_db<<" dB";
                if (d.echo) text<<"   Room echo";
                return text.str();
            });
        trace->Add("Audio features",reuse?"Prepared features":"Waveforms",shape,[&](size_t i) {
            return std::string(reuse?"Reused":"Computed")+"   Clip "+std::to_string(indices[i])+
                "   "+std::to_string(own_frames.at(i))+" valid frames   "+
                std::to_string(frames-own_frames.at(i))+" padded";
        });
        if (reader_.Statistics()!="none") trace->Add("Normalize",shape,shape,[&](size_t) {
            return "Statistics   "+reader_.Statistics();
        });
        if (preprocessing.has_augmentation && preprocessing.augmentation.OnFeatures())
            trace->Add("Feature masking",shape,shape,[&](size_t i) {
                if (!draw.augment) return std::string("Skipped for held-out samples");
                if (i>=capture->masks.size()) return std::string("Draw unavailable");
                const auto& masks=capture->masks[i];
                std::ostringstream text;
                for (const auto& [a,b]:masks.frames) if (b>a) text<<"Frames "<<a<<"-"<<b-1<<"   ";
                for (const auto& [a,b]:masks.bins) if (b>a) text<<"Bins "<<a<<"-"<<b-1<<"   ";
                return text.str().empty()?std::string("No frames or bins masked"):text.str();
            });
        batch.trace=std::move(trace);
    } catch (...) {}
    return batch;
}

std::vector<FittedStep> AudioDatasetBatcher::PrepareFittedSteps(const std::vector<FittedStep>& given, bool may_fit,
                                                                const std::function<bool()>& stopped) {
    return reader_.PrepareFittedSteps(given, may_fit, Part(BatcherPhase::Train), stopped);
}

void AudioDatasetBatcher::Reset() { order_.Reset(); }

void AudioDatasetBatcher::SetPhase(BatcherPhase phase) { order_.Rows().SetPhase(phase); }

bool AudioDatasetBatcher::IsEpochComplete() const { return order_.Rows().Complete(); }

size_t AudioDatasetBatcher::GetNumBatches() const { return order_.Rows().Batches(); }

size_t AudioDatasetBatcher::GetNumSamples() const { return order_.Rows().RowsRead(order_.Rows().Phase()); }

const std::vector<size_t>& AudioDatasetBatcher::Part(BatcherPhase phase) const { return order_.Rows().Part(phase); }

void AudioDatasetBatcher::SetRoleTransform(const RoleTransform& transform) {
    targets_ = transform;
    reader_.SetNormalize(transform);
}

std::string AudioGroupColumn(const DataRegistry::AudioDatasetEntry& entry) {
    return entry.manifest ? entry.manifest->group_column : std::string();
}

std::string AudioPairedSpeechRefusal(const std::string& dataset_name, const DataRegistry::AudioDatasetEntry& entry) {
    if (!entry.paired) return {};
    return "'" + dataset_name +
           "' is paired speech (recordings with their text): it is read through its Data Loader's named pins, not as "
           "labelled clips";
}

std::string AudioSplitGroupChange(const std::string& kept, const std::string& now) {
    if (kept == now) return {};
    const std::string was = kept.empty() ? "kept no column's rows together" : "kept each '" + kept + "' in one part";
    const std::string is = now.empty() ? "has no group column" : "keeps each '" + now + "' in one part";
    return "the model's Data Split " + was + ", and the Data Input now " + is +
           ": its test part would not be the one the model was kept from. Set the group column back and Apply, or "
           "train again";
}

std::shared_ptr<AudioDatasetBatcher> MakeAudioTrainingBatcher(const DataRegistry::AudioDatasetEntry& entry,
                                                              const TrainingConfiguration& config, int batch_size,
                                                              const SampleSplitSettings& split,
                                                              std::shared_ptr<const LabelPolicy>* run_labels) {
    // Its rows have no labels: read as clips they would train as one class.
    if (const std::string refusal = AudioPairedSpeechRefusal(PathText(entry.csv_path.filename()), entry); !refusal.empty())
        throw std::runtime_error(refusal);
    auto batcher = std::make_shared<AudioDatasetBatcher>(entry, config.audio_preprocessing, batch_size, split,
                                                         config.shuffle, static_cast<uint32_t>(config.dataloader_seed));
    batcher->SetLoader(LoaderRowOrder(config, batch_size));
    batcher->SetWorkers(config.num_workers);
    std::shared_ptr<const LabelPolicy> labels;
    if (run_labels) {
        if (!*run_labels) *run_labels = ItemLabelPolicy(config, batcher->ClassesOf(BatcherPhase::Train),
                                                        batcher->ClassNames());
        labels = *run_labels;
    }
    batcher->SetRoleTransform(ItemRoleTransform(config, labels, batcher->ClassNames(), "audio"));
    if (config.HasFields())
        batcher->SetParts(config.FieldNamed(kSoundPart) != nullptr, config.FieldNamed(kCleanPart) != nullptr);
    batcher->SetPreparedCheck(ShortestTrimmedClipCheck(config, entry));
    return batcher;
}

std::map<std::string, std::string> ReadAugmentationRecordings(AudioDatasetBatcher& batcher,
                                                              const TrainingConfiguration& config) {
    std::map<std::string, std::string> files;
    const AudioPreprocessingConfig& sound = config.audio_preprocessing;
    if (!sound.has_augmentation) return files;
    const auto read = [&](const std::string& dataset, const char* pin,
                          const char* what) -> std::shared_ptr<AugmentationRecordings> {
        const std::string named = "'" + dataset + "', wired to the Audio Augmentation's " + pin + " pin, ";
        const auto entry = DataRegistry::Instance().CopyAudioDatasetEntry(dataset);
        if (!entry || !entry->manifest)
            throw std::runtime_error(named + "is not a loaded audio dataset: open its Data Input and select Apply");
        if (const std::string refusal = AudioPairedSpeechRefusal(dataset, *entry); !refusal.empty())
            throw std::runtime_error(refusal + " (wired to the Audio Augmentation's " + pin + " pin)");
        try {
            auto recordings = std::make_shared<AugmentationRecordings>(*entry, batcher.SampleRate(), what, kUploader);
            files[dataset] = entry->manifest->fingerprint;
            return recordings;
        } catch (const std::exception& e) {
            throw std::runtime_error(named + "cannot be read: " + e.what());
        }
    };
    const AudioAugmentationSpec& spec = sound.augmentation;
    std::shared_ptr<AugmentationRecordings> noise, rooms;
    if (spec.RecordedNoise()) noise = read(spec.noise_dataset, kNoisePin, "noise");
    if (spec.Room() && spec.rooms == AudioRooms::Recorded) rooms = read(spec.rooms_dataset, kRoomsPin, "room");
    batcher.SetAugmentationRecordings(std::move(noise), std::move(rooms));
    return files;
}

} // namespace cyxwiz
