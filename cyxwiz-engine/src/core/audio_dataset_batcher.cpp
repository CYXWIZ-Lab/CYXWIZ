#include "audio_dataset_batcher.h"
#include "sample_transform_history.h"
#include "audio_augmentation.h"
#include "audio_clip_policy.h"
#include "batch_uploads.h"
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
      order_(*entry.manifest, split, batch_size, shuffle, shuffle_seed)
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
                 manifest_->class_names.size(), input, AudioClipModeWord(reader_.ClipMode()), order_.BatchSize(),
                 PreparedAudioKindWord(reader_.SetKind()),
                 reader_.Preprocessing().has_augmentation
                     ? ", Audio Augmentation on Train clips only: " +
                           AudioAugmentationSummary(reader_.Preprocessing().augmentation)
                     : std::string());
}

void AudioDatasetBatcher::PrepareData(const std::function<bool()>& stopped) { reader_.PrepareData(stopped); }

Batch AudioDatasetBatcher::GetNextBatch() {
    if (IsEpochComplete()) return {};
    const size_t actual_size = std::min(static_cast<size_t>(order_.BatchSize()), order_.Left());
    if (actual_size == 0) return {};
    // The Audio Augmentation node changes Train clips of a training pass
    // only: Validation and Test read each clip as it is.
    Batch batch = AssembleBatch(order_.Cursor(), actual_size, order_.Phase() == BatcherPhase::Train);
    order_.Advance(actual_size);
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
    return AssembleBatch(indices.data(), indices.size(), false);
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

std::vector<std::string> AudioDatasetBatcher::ClassNames() const { return manifest_->class_names; }

Batch AudioDatasetBatcher::AssembleBatch(const size_t* indices, size_t actual_size, bool augment) {
    if (!targets_)
        throw std::runtime_error("AudioDatasetBatcher: the clips' labels have no target form: the run's role "
                                 "transform was not set before the first batch");
    if (reader_.Statistics() == "per_bin" && !reader_.BinStatistics())
        throw std::runtime_error("AudioDatasetBatcher: Normalize scales by the per-bin statistics of the Train clips, "
                                 "and they were not prepared before the first batch");
    std::vector<int32_t> own_frames;
    const AudioPreprocessingConfig& preprocessing = reader_.Preprocessing();
    af::array features = reader_.Scale(
        reader_.ClipFeatures(indices, actual_size, augment, order_.AugmentationRound(), own_frames), own_frames);
    if (augment && preprocessing.has_augmentation && preprocessing.augmentation.OnFeatures()) {
        // The masks after Normalize: a masked value is the scaled features' 0.
        features = MaskAudioFeatures(features, own_frames, std::vector<int64_t>(indices, indices + actual_size),
                                     order_.AugmentationRound(), preprocessing.augmentation,
                                     AudioFeatureBlocks(preprocessing), kUploader);
        reader_.RecordAugmentationDevice();
    }
    features.eval();
    std::vector<int> classes;
    classes.reserve(actual_size);
    for (size_t i = 0; i < actual_size; ++i) classes.push_back(manifest_->rows[indices[i]].label);

    Batch batch;
    const auto frames = static_cast<size_t>(features.dims(1));
    batch.data = Tensor::FromRowMajorFlatArray(af::flat(features), {actual_size, frames, reader_.FeatureShape().bins});
    batch.lengths = Tensor({actual_size}, own_frames.data(), DataType::Int32);
    batch.labels = ItemTargets(*targets_, classes, "AudioDatasetBatcher");
    // Clip numbers in the dataset: test results name the clips with them.
    batch.row_ids.assign(indices, indices + actual_size);
    batch.size = actual_size;
    if (TakeTrace(actual_size)) try {
        auto trace=std::make_shared<backward_history::BatchReceipt>();
        trace->rows=batch.row_ids;
        const bool reuse=reader_.SetKind()==PreparedAudioKind::Features;
        const auto shape=std::to_string(frames)+" frames x "+std::to_string(reader_.FeatureShape().bins)+" bins";
        if (!reuse && augment && preprocessing.has_augmentation && preprocessing.augmentation.OnWaveforms())
            trace->Add("Waveform augmentation","Waveform","Augmentation stage",[](size_t) {
                return std::string("Training stage ran. Individual draws unavailable.");
            });
        trace->Add("Audio features",reuse?"Prepared features":"Waveforms",shape,[&](size_t i) {
            return std::string(reuse?"Reused":"Computed")+"   Clip "+std::to_string(indices[i])+
                "   "+std::to_string(own_frames.at(i))+" valid frames   "+
                std::to_string(frames-own_frames.at(i))+" padded";
        });
        if (reader_.Statistics()!="none") trace->Add("Normalize",shape,shape,[&](size_t) {
            return "Statistics   "+reader_.Statistics();
        });
        if (augment && preprocessing.has_augmentation && preprocessing.augmentation.OnFeatures())
            trace->Add("Feature masking",shape,shape,[](size_t) {
                return std::string("Training stage ran. Individual masks unavailable.");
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

void AudioDatasetBatcher::SetPhase(BatcherPhase phase) { order_.SetPhase(phase); }

bool AudioDatasetBatcher::IsEpochComplete() const { return order_.IsEpochComplete(); }

size_t AudioDatasetBatcher::GetNumBatches() const { return order_.GetNumBatches(); }

size_t AudioDatasetBatcher::GetNumSamples() const {
    return Part(order_.Phase()).size();
}

const std::vector<size_t>& AudioDatasetBatcher::Part(BatcherPhase phase) const { return order_.Part(phase); }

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
    batcher->SetDropLast(config.drop_last);
    std::shared_ptr<const LabelPolicy> labels;
    if (run_labels) {
        if (!*run_labels) *run_labels = ItemLabelPolicy(config, batcher->ClassesOf(BatcherPhase::Train),
                                                        batcher->ClassNames());
        labels = *run_labels;
    }
    batcher->SetRoleTransform(ItemRoleTransform(config, labels, batcher->ClassNames(), "audio"));
    return batcher;
}

} // namespace cyxwiz
