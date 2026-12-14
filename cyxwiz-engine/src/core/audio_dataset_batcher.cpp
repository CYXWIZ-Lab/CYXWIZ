#include "audio_dataset_batcher.h"
#include "algorithms/arrayfire_host_materialization.h"
#include "audio_clip_policy.h"
#include "path_text.h"
#include "training_batcher_setup.h"
#include "training_trace_collector.h"
#include "waveform_batch.h"
#include "cyxwiz/neural_provider.h"
#include "cyxwiz/portable_random.h"
#include <cyxwiz/error_codes.h>
#include <arrayfire.h>
#include <spdlog/spdlog.h>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

namespace cyxwiz {

AudioDatasetBatcher::AudioDatasetBatcher(
    const DataRegistry::AudioDatasetEntry& entry,
    const AudioPreprocessingConfig& preprocess_config,
    int batch_size,
    const SampleSplitSettings& split,
    bool shuffle,
    int num_workers,
    uint32_t shuffle_seed)
    : folder_(entry.folder_path), manifest_(entry.manifest), batch_size_(batch_size), shuffle_(shuffle),
      decoders_(num_workers), sample_rate_(entry.target_sr), clip_mode_(entry.clip_mode),
      clip_samples_(AudioSetClipSamples(entry)),
      preprocessing_(preprocess_config), augmentation_seed_(shuffle_seed ^ 0x9E3779B9u),  // as image augmentation
      rng_(shuffle_seed)
{
    // Loading settings come from the Data Input entry; the features come only
    // from the graph's Spectrogram / Mel Spectrogram / MFCC node (TOFIX129 B-9).
    if (!preprocess_config.has_feature_node ||
        preprocess_config.feature_type == AudioFeatureType::None)
        throw std::invalid_argument(std::string("[") + errors::Compiler::AudioFeaturesMissing + "] " +
                                    kAudioFeaturesMissingMessage);
    // Labels, rows and the split are the manifest's: with other files in the
    // folder they would name other recordings.
    if (const std::string change = AudioManifestChange(entry); !change.empty())
        throw std::runtime_error("the recordings in '" + PathText(entry.folder_path) + "' are not those that were loaded: " +
                                 change + ". Open the Data Input and select Apply to load them again");

    preprocessing_.clip_mode = clip_mode_;
    feature_shape_ = AudioFeatureShapeOf(preprocessing_, sample_rate_, clip_samples_);
    if (!feature_shape_.error.empty())
        throw std::invalid_argument("the recordings give no features: " + feature_shape_.error);
    minimum_samples_ = MinimumClipSamples(AudioFeatureSpecOf(preprocessing_, sample_rate_));

    // Train / validation / test by the shared rule (by class when
    // stratified); the split has its own seed, apart from the batch order.
    auto parts = SplitSamples(manifest_->UsableRows(), manifest_->Labels(), split);
    train_indices_ = std::move(parts.train);
    val_indices_ = std::move(parts.val);
    test_indices_ = std::move(parts.test);

    Reset();
    spdlog::info("AudioDatasetBatcher: {} train / {} validation / {} test clips, {} classes, features [{}{} frames x {} bins] "
                 "(n_fft {}, hop {}), clip mode {}, batch_size={}, num_workers={}{}",
                 train_indices_.size(), val_indices_.size(), test_indices_.size(), manifest_->class_names.size(),
                 clip_mode_ == AudioClipMode::Whole ? "up to " : "", feature_shape_.frames, feature_shape_.bins,
                 preprocessing_.spec.n_fft, preprocessing_.spec.HopLength(), AudioClipModeWord(clip_mode_), batch_size_,
                 num_workers, preprocessing_.has_augmentation ? ", training clips augmented" : "");
}

AudioData AudioDatasetBatcher::ReadClip(size_t row, bool train) const {
    const AudioManifestRow& recording = manifest_->rows[row];
    const std::string& name = recording.path;
    // The window at the set's rate, read from the file sample at its start:
    // at another rate the window is resampled on its own, so its first and
    // last few samples (the resampling filter's reach) can differ from those
    // of the whole recording resampled.
    const uint64_t round = (static_cast<uint64_t>(augmentation_seed_) << 32) | augmentation_round_;
    const AudioClipWindow window = AudioClipWindowOf(clip_mode_, RecordingSamples(recording, sample_rate_),
                                                     clip_samples_, train, round, static_cast<int64_t>(row));
    const int64_t first_frame =
        recording.sample_rate == sample_rate_
            ? window.first
            : static_cast<int64_t>(static_cast<double>(window.first) * recording.sample_rate / sample_rate_);
    AudioData clip = AudioProcessing::ReadAudio(folder_ / PathFromText(name), first_frame,
                                                clip_mode_ == AudioClipMode::Whole ? 0 : window.samples, sample_rate_);
    // The manifest decoded it whole, so the file changed or went since.
    if (!clip.valid) throw std::runtime_error("the recording '" + name + "' can no longer be read: " + clip.error_message);
    return clip;
}

Batch AudioDatasetBatcher::GetNextBatch() {
    if (IsEpochComplete()) return {};
    const size_t actual_size = std::min(static_cast<size_t>(batch_size_), epoch_order_.size() - current_idx_);
    if (actual_size == 0) return {};
    // The AudioAugmentation node's random noise, stretch and pitch shift are
    // for training clips only: validation and test read each clip as it is.
    Batch batch = AssembleBatch(epoch_order_.data() + current_idx_, actual_size,
                                current_phase_ == BatcherPhase::Train);
    current_idx_ += actual_size;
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
    for (const size_t index : Part(phase)) classes.push_back(manifest_->rows[index].label);
    return classes;
}

std::vector<std::string> AudioDatasetBatcher::ClassNames() const { return manifest_->class_names; }

Batch AudioDatasetBatcher::AssembleBatch(const size_t* indices, size_t actual_size, bool augment) {
    if (!targets_)
        throw std::runtime_error("AudioDatasetBatcher: the clips' labels have no target form: the run's role "
                                 "transform was not set before the first batch");
    if (statistics_ == "per_bin" && !bin_statistics_)
        throw std::runtime_error("AudioDatasetBatcher: Normalize scales by the per-bin statistics of the Train clips, "
                                 "and they were not prepared before the first batch");
    std::vector<int32_t> own_frames;
    af::array features = Scale(ClipFeatures(indices, actual_size, augment, own_frames), own_frames);
    features.eval();
    std::vector<int> classes;
    for (size_t i = 0; i < actual_size; ++i) classes.push_back(manifest_->rows[indices[i]].label);

    Batch batch;
    const auto frames = static_cast<size_t>(features.dims(1));
    batch.data = Tensor::FromRowMajorFlatArray(af::flat(features), {actual_size, frames, feature_shape_.bins});
    batch.lengths = Tensor({actual_size}, own_frames.data(), DataType::Int32);
    batch.labels = ItemTargets(*targets_, classes, "AudioDatasetBatcher");
    // Clip numbers in the dataset: test results name the clips with them.
    batch.row_ids.assign(indices, indices + actual_size);
    batch.size = actual_size;
    return batch;
}

af::array AudioDatasetBatcher::ClipFeatures(const size_t* indices, size_t actual_size, bool augment,
                                            std::vector<int32_t>& own_frames) {
    std::vector<AudioData> clips(actual_size);
    decoders_.Run(actual_size, [&](size_t i) { clips[i] = ReadClip(indices[i], augment); });
    if (augment && preprocessing_.has_augmentation)
        for (size_t i = 0; i < actual_size; ++i) clips[i] = Augment(std::move(clips[i]), static_cast<int64_t>(indices[i]));

    // Each clip's own samples at the set's rate; a batch is the length cap
    // long, or in Whole mode its longest clip's (at least the feature node's
    // fewest).
    std::vector<int32_t> own(actual_size);
    int64_t samples = clip_samples_;
    if (clip_mode_ == AudioClipMode::Whole) samples = minimum_samples_;
    for (size_t i = 0; i < actual_size; ++i) {
        const int64_t length =
            audio::ResampledLength(static_cast<int64_t>(clips[i].samples.size()), clips[i].sample_rate, sample_rate_);
        if (clip_mode_ == AudioClipMode::Whole) samples = std::max(samples, length);
        own[i] = static_cast<int32_t>(length);
    }
    for (auto& length : own) length = static_cast<int32_t>(std::min<int64_t>(length, samples));

    // Up once as waveforms; from there everything is on this thread's
    // ArrayFire device, the run's.
    WaveformBatch waves = MakeWaveformBatch("AudioDatasetBatcher", clips,
                                            std::vector<int64_t>(indices, indices + actual_size), sample_rate_, samples);
    af::array features = ComputeAudioFeatures(waves.waveform, own, sample_rate_, preprocessing_, own_frames);
    RecordFeatureDevice(actual_size);
    return features;
}

af::array AudioDatasetBatcher::Scale(const af::array& features, const std::vector<int32_t>& own_frames) {
    if (statistics_ == "none") return features;  // 0 after each clip's own frames already
    const dim_t bins = features.dims(0), frames = features.dims(1), clips = features.dims(2);
    const auto across = [&](const af::array& per_clip) {  // (1, 1, clips) -> (bins, frames, clips)
        return af::tile(per_clip, static_cast<unsigned>(bins), static_cast<unsigned>(frames));
    };
    const af::array mask = AudioFrameMask(own_frames, bins, frames);
    af::array scaled;
    if (statistics_ == "per_clip") {
        // The population mean and std of each clip's own frames; a clip whose
        // values are all the same is only centred.
        const af::array count = af::sum(af::sum(mask, 0), 1);  // (1, 1, clips): the clip's real values
        const af::array mean = af::sum(af::sum(features * mask, 0), 1) / count;
        const af::array centred = (features - across(mean)) * mask;
        const af::array variance = af::sum(af::sum(centred * centred, 0), 1) / count;
        scaled = centred / across(af::select(variance > 1e-8f, af::sqrt(variance), 1.0));
    } else if (statistics_ == "per_bin") {
        const auto per_bin = [&](const af::array& v) {
            return af::tile(v, 1, static_cast<unsigned>(frames), static_cast<unsigned>(clips));
        };
        if (bin_device_ != af::getDevice()) UploadBinStatistics();
        scaled = (features - per_bin(*bin_mean_)) / per_bin(*bin_std_);
    } else {
        scaled = (features - norm_mean_) / norm_std_;  // same
    }
    return scaled * mask;
}

std::vector<FittedStep> AudioDatasetBatcher::PrepareFittedSteps(const std::vector<FittedStep>& given, bool may_fit,
                                                                const std::function<bool()>& stopped) {
    if (statistics_ != "per_bin") {
        bin_statistics_.reset();
        return {};
    }
    if (const FittedStep* step = FindFittedStep(given, kAudioBinStatistics)) {
        AudioBinStatistics statistics = AudioBinStatisticsOf(*step);
        if (statistics.mean.size() != feature_shape_.bins)
            throw std::runtime_error("the per-bin statistics the model was trained with are for " +
                                     std::to_string(statistics.mean.size()) + " bins, and the features have " +
                                     std::to_string(feature_shape_.bins) + " here: train again");
        bin_statistics_ = std::move(statistics);
        bin_device_ = -1;
        return {*step};
    }
    if (!may_fit)
        throw std::runtime_error("Normalize scales by the per-bin statistics of the Train clips, and the model's were "
                                 "not kept with it: train again");
    bin_statistics_ = FitBinStatistics(stopped);
    bin_device_ = -1;
    return {AudioBinStatisticsStep(*bin_statistics_, {}, train_indices_.size())};
}

// Up once per device, as float: every batch scales by them there (a prefetch
// worker assembles the batches on the run's device, maybe not the one they
// were fitted or read on).
void AudioDatasetBatcher::UploadBinStatistics() {
    std::vector<float> mean, deviation;
    for (const double m : bin_statistics_->mean) mean.push_back(static_cast<float>(m));
    for (const double s : bin_statistics_->std) deviation.push_back(static_cast<float>(s));
    const auto bins = static_cast<dim_t>(mean.size());
    bin_mean_ = std::make_shared<const af::array>(bins, mean.data());
    bin_std_ = std::make_shared<const af::array>(bins, deviation.data());
    bin_device_ = af::getDevice();
}

AudioBinStatistics AudioDatasetBatcher::FitBinStatistics(const std::function<bool()>& stopped) {
    if (train_indices_.empty())
        throw std::runtime_error("Normalize's per-bin statistics are fitted on the Train clips, and the Train part has none");
    const size_t bins = feature_shape_.bins;
    const af::dtype type = af::isDoubleAvailable(af::getDevice()) ? f64 : f32;
    // Every Train clip is read and its features computed before the first
    // batch: a large set waits here, so say so.
    spdlog::info("AudioDatasetBatcher: fitting Normalize's per-bin statistics on {} Train clips before the first batch",
                 train_indices_.size());
    // Chan's pairwise combination of each chunk's count, mean and sum of
    // squared deviations, in double on the host.
    double count = 0.0;
    std::vector<double> mean(bins, 0.0), squares(bins, 0.0);
    const size_t chunk = std::max<size_t>(64, static_cast<size_t>(batch_size_));
    for (size_t first = 0; first < train_indices_.size(); first += chunk) {
        if (stopped && stopped())
            throw std::runtime_error("stopped while fitting Normalize's per-bin statistics");
        const size_t n = std::min(chunk, train_indices_.size() - first);
        std::vector<int32_t> own_frames;
        const af::array x = ClipFeatures(train_indices_.data() + first, n, false, own_frames).as(type);
        const af::array mask = AudioFrameMask(own_frames, x.dims(0), x.dims(1)).as(type);
        double part = 0.0;
        for (const int32_t f : own_frames) part += f;
        const af::array part_mean = af::sum(af::sum(x * mask, 2), 1) / part;  // (bins)
        const af::array centred =
            (x - af::tile(part_mean, 1, static_cast<unsigned>(x.dims(1)), static_cast<unsigned>(x.dims(2)))) * mask;
        const af::array part_squares = af::sum(af::sum(centred * centred, 2), 1);
        std::vector<double> m(bins), s(bins);
        MaterializeArrayFireToHost(part_mean.as(f64), m.data(), ArrayFireHostSyncCategory::MetricScalarReadback,
                                   "AudioDatasetBatcher::FitBinStatistics", "arrayfire_aggregate_vector",
                                   "bounded_metric_readback", "per-bin mean of a chunk of Train clips");
        MaterializeArrayFireToHost(part_squares.as(f64), s.data(), ArrayFireHostSyncCategory::MetricScalarReadback,
                                   "AudioDatasetBatcher::FitBinStatistics", "arrayfire_aggregate_vector",
                                   "bounded_metric_readback", "per-bin sum of squared deviations of a chunk");
        const double total = count + part;
        for (size_t b = 0; b < bins; ++b) {
            const double delta = m[b] - mean[b];
            mean[b] += delta * part / total;
            squares[b] += s[b] + delta * delta * count * part / total;
        }
        count = total;
    }
    AudioBinStatistics statistics;
    statistics.frames = static_cast<size_t>(count);
    statistics.mean = mean;
    for (size_t b = 0; b < bins; ++b) {
        const double deviation = std::sqrt(squares[b] / count);
        statistics.std.push_back(deviation > 1e-12 ? deviation : 1.0);
    }
    spdlog::info("AudioDatasetBatcher: Normalize's per-bin statistics fitted on {} Train clips ({} real frames, {} bins, "
                 "{})", train_indices_.size(), statistics.frames, bins, type == f64 ? "float64" : "float32");
    return statistics;
}

// One line in the run's trace and in the log, from its first batch: what
// computed the features and where.
void AudioDatasetBatcher::RecordFeatureDevice(size_t clips) {
    if (feature_device_recorded_) return;
    feature_device_recorded_ = true;
    const NeuralDeviceTarget device = CaptureCurrentNeuralDeviceTarget();
    const std::string line =
        std::string(AudioFeatureName(preprocessing_.feature_type)) + " of " + std::to_string(clips) + " clips x " +
        (clip_mode_ == AudioClipMode::Whole ? "up to " : "") + std::to_string(clip_samples_) + " samples (FFT size " +
        std::to_string(preprocessing_.spec.n_fft) + ", " + (clip_mode_ == AudioClipMode::Whole ? "up to " : "") +
        std::to_string(feature_shape_.frames) + " frames a clip) on " + NeuralDevicePlatformName(device.platform) + ":" +
        std::to_string(device.device_id);
    spdlog::info("AudioDatasetBatcher: {}", line);
    TrainingTraceCollector::Instance().RecordRuntimeEvent("AudioFeatures.Device", line);
}

// The AudioAugmentation node's random noise, stretch (up to 10 %) and pitch
// shift (up to 2 semitones) of a training clip, drawn from the run's seed, the
// epoch's round and the clip's row.
AudioData AudioDatasetBatcher::Augment(AudioData clip, int64_t row) const {
    std::mt19937 rng(augmentation_seed_ ^ (augmentation_round_ * 0x85EBCA6Bu) ^
                     (static_cast<uint32_t>(row) * 0x9E3779B1u));
    if (preprocessing_.noise_level > 0.0f)
        clip = AudioProcessing::AddNoise(clip, preprocessing_.noise_level, static_cast<uint32_t>(rng()));
    if (preprocessing_.time_stretch)
        clip = AudioProcessing::TimeStretch(clip, cyxwiz::portable::UniformFloat(rng, 0.9f, 1.1f));
    if (preprocessing_.pitch_shift)
        clip = AudioProcessing::PitchShift(clip, cyxwiz::portable::UniformFloat(rng, -2.0f, 2.0f));
    return clip;
}

void AudioDatasetBatcher::Reset() {
    // The current phase's part; only train batches are shuffled, so
    // validation and test metrics are reproducible across epochs.
    epoch_order_ = Part(current_phase_);
    if (current_phase_ == BatcherPhase::Train && pending_epoch_seed_) {
        rng_.seed(static_cast<std::mt19937::result_type>(*pending_epoch_seed_));
        // The clips' augmentation draws from the epoch's seed too, so a
        // resumed run replays them (a running round count could not)
        augmentation_round_ = static_cast<uint32_t>(*pending_epoch_seed_ ^ (*pending_epoch_seed_ >> 32));
        pending_epoch_seed_.reset();
    } else if (current_phase_ == BatcherPhase::Train) {
        ++augmentation_round_;
    }
    if (current_phase_ == BatcherPhase::Train && shuffle_) cyxwiz::portable::Shuffle(epoch_order_.begin(), epoch_order_.end(), rng_);
    current_idx_ = 0;
}

void AudioDatasetBatcher::SetPhase(BatcherPhase phase) {
    current_phase_ = phase;
    // Caller is expected to call Reset() afterwards so the new epoch
    // order picks up. The training executor's Evaluate does exactly that.
}

bool AudioDatasetBatcher::IsEpochComplete() const {
    if (current_idx_ >= epoch_order_.size()) return true;
    return drop_last_ && batch_size_ > 0 &&
           current_phase_ == BatcherPhase::Train &&
           epoch_order_.size() - current_idx_ < static_cast<size_t>(batch_size_);
}

size_t AudioDatasetBatcher::GetNumBatches() const {
    if (batch_size_ <= 0) return 0;
    if (drop_last_ && current_phase_ == BatcherPhase::Train) {
        return epoch_order_.size() / static_cast<size_t>(batch_size_);
    }
    return (epoch_order_.size() + batch_size_ - 1) / batch_size_;
}

size_t AudioDatasetBatcher::GetNumSamples() const {
    return Part(current_phase_).size();
}

const std::vector<size_t>& AudioDatasetBatcher::Part(BatcherPhase phase) const {
    return phase == BatcherPhase::Val ? val_indices_ : phase == BatcherPhase::Test ? test_indices_ : train_indices_;
}

void AudioDatasetBatcher::SetRoleTransform(const RoleTransform& transform) {
    targets_ = transform;
    statistics_ = transform.normalize ? transform.statistics : "none";
    if (statistics_ != "per_bin") bin_statistics_.reset();
    norm_mean_ = transform.norm_mean;
    norm_std_ = (transform.norm_std > 0.0f) ? transform.norm_std : 1.0f;
}

SampleSplitSettings AudioTrainingSplit(const TrainingConfiguration& config) {
    return {config.train_ratio, config.val_ratio, config.test_ratio, config.stratified,
            static_cast<uint32_t>(config.split_seed), config.dataset_roles.policy.shuffle};
}

std::shared_ptr<AudioDatasetBatcher> MakeAudioTrainingBatcher(const DataRegistry::AudioDatasetEntry& entry,
                                                              const TrainingConfiguration& config, int batch_size,
                                                              const SampleSplitSettings& split,
                                                              std::shared_ptr<const LabelPolicy>* run_labels) {
    auto batcher = std::make_shared<AudioDatasetBatcher>(entry, config.audio_preprocessing, batch_size, split,
                                                         config.shuffle, config.num_workers,
                                                         static_cast<uint32_t>(config.dataloader_seed));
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
