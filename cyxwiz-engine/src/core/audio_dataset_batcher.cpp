#include "audio_dataset_batcher.h"
#include "batch_uploads.h"
#include "path_text.h"
#include "training_batcher_setup.h"
#include "waveform_batch.h"
#include "cyxwiz/audio_dsp.h"
#include "cyxwiz/portable_random.h"
#include <cyxwiz/error_codes.h>
#include <arrayfire.h>
#include <spdlog/spdlog.h>
#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>

namespace cyxwiz {

namespace {

// The features of one clip as the graph's feature node sets them.
AudioFeatures ComputeClipFeatures(const AudioData& clip, const AudioPreprocessingConfig& config) {
    MFCCConfig spec;  // the widest of the three configs; each function takes its own part
    spec.n_fft = config.n_fft;
    spec.hop_length = config.hop_length;
    spec.n_mels = config.n_mels;
    spec.fmin = config.fmin;
    spec.fmax = config.fmax;
    spec.n_mfcc = config.n_mfcc;
    switch (config.feature_type) {
        case AudioFeatureType::Spectrogram: return AudioProcessing::ComputeSpectrogram(clip, spec);
        case AudioFeatureType::MFCC: return AudioProcessing::ComputeMFCC(clip, spec);
        default: return AudioProcessing::ComputeMelSpectrogram(clip, spec);
    }
}

// A clip cut from a waveform batch, for the per-clip features.
AudioData ClipOf(const float* samples, size_t count, int sample_rate) {
    AudioData clip;
    clip.samples.assign(samples, samples + count);
    clip.num_samples = count;
    clip.sample_rate = sample_rate;
    clip.original_sample_rate = sample_rate;
    clip.duration_seconds = static_cast<float>(count) / static_cast<float>(sample_rate);
    clip.valid = true;
    return clip;
}

}  // namespace

AudioDatasetBatcher::AudioDatasetBatcher(
    const DataRegistry::AudioDatasetEntry& entry,
    const AudioPreprocessingConfig& preprocess_config,
    int batch_size,
    const SampleSplitSettings& split,
    bool shuffle,
    int num_workers,
    uint32_t shuffle_seed)
    : batch_size_(batch_size), shuffle_(shuffle),
      decoders_(num_workers), sample_rate_(entry.target_sr),
      clip_samples_(static_cast<int64_t>(static_cast<float>(entry.target_sr) * entry.max_duration)),
      preprocessing_(preprocess_config), augmentation_seed_(shuffle_seed ^ 0x9E3779B9u),  // as image augmentation
      rng_(shuffle_seed)
{
    // Loading settings come from the Data Input entry; the features come only
    // from the graph's Spectrogram / Mel Spectrogram / MFCC node (TOFIX129 B-9).
    if (!preprocess_config.has_feature_node ||
        preprocess_config.feature_type == AudioFeatureType::None) {
        spdlog::error("AudioDatasetBatcher: [{}] {}", errors::Compiler::AudioFeaturesMissing,
                      kAudioFeaturesMissingMessage);
        return;
    }

    // The clips, and the features' size from a clip of the set's length.
    AudioClipList clips;
    AudioFeatures shape;
    try {
        clips = ListAudioClips(entry);
        const std::vector<float> silence(static_cast<size_t>(std::max<int64_t>(1, clip_samples_)));
        shape = ComputeClipFeatures(ClipOf(silence.data(), silence.size(), sample_rate_), preprocessing_);
        if (!shape.valid) throw std::runtime_error("the clips give no features: " + shape.error_message);
        // Not one of the first clips can be read: a build without an audio
        // decoder, or a folder of broken files. Refused here, not at the
        // first batch (TOFIX223 0.12).
        const size_t tried = std::min<size_t>(clips.files.size(), 32);
        for (size_t i = 0; i < tried; ++i) {
            const AudioData clip = ReadClip(clips.files[i]);
            if (clip.valid) break;
            if (i + 1 == tried)
                throw std::runtime_error("none of the first " + std::to_string(tried) + " clips could be read (" +
                                         clip.error_message + ")");
        }
    } catch (const std::exception& e) {
        spdlog::error("AudioDatasetBatcher: the clips of '{}' cannot be used: {}", PathText(entry.folder_path), e.what());
        load_error_ = e.what();
        return;
    }
    clips_ = std::move(clips);
    feature_rows_ = shape.rows;
    feature_cols_ = shape.cols;

    // Train / validation / test by the shared rule (by class when
    // stratified); the split has its own seed, apart from the batch order.
    std::vector<size_t> all_indices(clips_.files.size());
    std::iota(all_indices.begin(), all_indices.end(), 0);
    auto parts = SplitSamples(all_indices, clips_.labels, split);
    train_indices_ = std::move(parts.train);
    val_indices_ = std::move(parts.val);
    test_indices_ = std::move(parts.test);

    Reset();
    spdlog::info("AudioDatasetBatcher: {} train / {} validation / {} test clips, {} classes, features [{} x {}] "
                 "(n_fft {}, hop {}), batch_size={}, num_workers={}{}",
                 train_indices_.size(), val_indices_.size(), test_indices_.size(), clips_.class_names.size(),
                 feature_rows_, feature_cols_, preprocessing_.n_fft, preprocessing_.hop_length, batch_size_, num_workers,
                 preprocessing_.has_augmentation ? ", training clips augmented" : "");
}

AudioData AudioDatasetBatcher::ReadClip(const std::filesystem::path& file) const {
    AudioData clip = AudioProcessing::ReadAudio(file, 0, clip_samples_, sample_rate_);
    if (!clip.valid) return clip;
    clip.error_message = audio::ValidateResample(clip.sample_rate, sample_rate_);
    if (clip.error_message.empty() &&
        std::all_of(clip.samples.begin(), clip.samples.end(), [](float v) { return v == 0.0f; }))
        clip.error_message = "only silence (all samples are zero)";
    clip.valid = clip.error_message.empty();
    return clip;
}

Batch AudioDatasetBatcher::GetNextBatch() {
    if (clips_.files.empty() || IsEpochComplete()) return {};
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
    return clips_.files.size();
}

std::optional<Batch> AudioDatasetBatcher::GetSourceSamples(const std::vector<size_t>& indices) {
    if (clips_.files.empty() || indices.empty()) return std::nullopt;
    for (size_t index : indices)
        if (index >= clips_.files.size())
            throw std::out_of_range("clip " + std::to_string(index) + " is outside the " +
                                    std::to_string(clips_.files.size()) + " clips");
    // Items by number come back all, in order, or not at all: a batch that
    // left out an unreadable clip would pair the next clips' rows with the
    // names and numbers the caller asked for.
    Batch batch = AssembleBatch(indices.data(), indices.size(), false);
    if (batch.size != indices.size()) {
        for (const size_t index : indices)
            if (std::find(batch.row_ids.begin(), batch.row_ids.end(), static_cast<int64_t>(index)) ==
                batch.row_ids.end())
                throw std::runtime_error("clip " + std::to_string(index) + " ('" + SourceSampleName(index) +
                                         "') could not be read (see the log)");
    }
    return batch;
}

std::optional<BatcherPhase> AudioDatasetBatcher::SourceSamplePart(size_t index) const {
    for (const BatcherPhase phase : {BatcherPhase::Train, BatcherPhase::Val, BatcherPhase::Test}) {
        const auto& part = Part(phase);
        if (std::find(part.begin(), part.end(), index) != part.end()) return phase;
    }
    return std::nullopt;
}

std::string AudioDatasetBatcher::SourceSampleName(size_t index) const {
    return index < clips_.files.size() ? PathText(clips_.files[index].filename()) : std::string();
}

std::vector<int> AudioDatasetBatcher::ClassesOf(BatcherPhase phase) const {
    std::vector<int> classes;
    for (const size_t index : Part(phase)) classes.push_back(clips_.labels[index]);
    return classes;
}

std::vector<std::string> AudioDatasetBatcher::ClassNames() const { return clips_.class_names; }

Batch AudioDatasetBatcher::AssembleBatch(const size_t* indices, size_t actual_size, bool augment) {
    if (!targets_)
        throw std::runtime_error("AudioDatasetBatcher: the clips' labels have no target form: the run's role "
                                 "transform was not set before the first batch");
    std::vector<AudioData> read(actual_size);
    decoders_.Run(actual_size, [&](size_t i) { read[i] = ReadClip(clips_.files[indices[i]]); });

    // A clip that cannot be read is left out of the batch: zeros with its
    // label would be trained on (TOFIX223 0.12).
    std::vector<AudioData> clips;
    std::vector<int64_t> rows;
    std::vector<int> classes;
    for (size_t i = 0; i < actual_size; ++i) {
        if (!read[i].valid) {
            if (left_out_.insert(indices[i]).second)  // once per clip, not once per epoch
                spdlog::warn("AudioDatasetBatcher: leaving out '{}' ({})", read[i].filepath, read[i].error_message);
            continue;
        }
        clips.push_back(std::move(read[i]));
        rows.push_back(static_cast<int64_t>(indices[i]));
        classes.push_back(clips_.labels[indices[i]]);
    }
    if (clips.empty()) {
        throw std::runtime_error("AudioDatasetBatcher: none of the " + std::to_string(actual_size) +
                                 " clips of this batch could be read (see the log for each file)");
    }
    const WaveformBatch waves = MakeWaveformBatch("AudioDatasetBatcher", clips, std::move(rows), sample_rate_, clip_samples_);

    // The features, a clip at a time on the host's spectrogram.
    const size_t used = classes.size();
    const size_t sample_dim = static_cast<size_t>(feature_rows_) * static_cast<size_t>(feature_cols_);
    std::vector<float> batch_data(used * sample_dim);
    const float* samples = waves.waveform.ReadData<float>();
    const int32_t* lengths = waves.lengths.ReadData<int32_t>();
    const auto clip_samples = static_cast<size_t>(clip_samples_);
    // ArrayFire's backend and device are per thread, and the mel filterbank and
    // DCT compute on the device: a worker takes this thread's.
    const af::Backend backend = af::getActiveBackend();
    const int device = af::getDevice();
    decoders_.Run(used, [&](size_t i) {
        af::setBackend(backend);
        af::setDevice(device);
        const float* row = samples + i * clip_samples;
        AudioData clip = augment ? Augment(ClipOf(row, static_cast<size_t>(lengths[i]), sample_rate_), waves.row_ids[i])
                                 : ClipOf(row, clip_samples, sample_rate_);
        clip.samples.resize(clip_samples, 0.0f);
        clip.num_samples = clip_samples;
        AudioFeatures made = ComputeClipFeatures(clip, preprocessing_);
        if (!made.valid || made.data.size() != sample_dim)
            throw std::runtime_error("AudioDatasetBatcher: the features of '" +
                                     PathText(clips_.files[static_cast<size_t>(waves.row_ids[i])]) + "' failed: " +
                                     (made.valid ? "unexpected size" : made.error_message));
        std::vector<float>& features = made.data;

        // Always apply per-sample z-score normalization for audio.
        // Mel spectrogram values live in the dB range (-80 to ~0) and
        // would saturate any Dense head if fed raw — softmax pins to one
        // class on the first batch. Z-score makes each sample mean=0 std=1,
        // which Xavier-init linear layers expect. This is universal best
        // practice in audio ML and removes a major footgun: the user's
        // Normalize node with default mean=0/std=1 is otherwise a no-op
        // and they wonder why training collapses.
        {
            double sum = 0.0;
            double sumsq = 0.0;
            for (float v : features) { sum += v; sumsq += v * v; }
            double mean = sum / static_cast<double>(features.size());
            double var = sumsq / static_cast<double>(features.size()) - mean * mean;
            float stdev = (var > 1e-8) ? static_cast<float>(std::sqrt(var)) : 1.0f;
            float fmean = static_cast<float>(mean);
            for (float& v : features) v = (v - fmean) / stdev;
        }

        // Optional explicit user normalization (rarely useful for audio
        // since z-score above already centered/scaled, but kept for
        // backward compatibility with the IBatcher interface).
        if (do_normalize_) {
            for (float& v : features) {
                v = (v - norm_mean_) / norm_std_;
            }
        }
        std::copy(features.begin(), features.end(), batch_data.begin() + static_cast<std::ptrdiff_t>(i * sample_dim));
    });

    Batch batch;
    if (flatten_) {
        batch.data = HostBatchTensor("AudioDatasetBatcher", "features", {used, sample_dim}, batch_data.data());
    } else {
        batch.data = HostBatchTensor("AudioDatasetBatcher", "features",
                                     {used, static_cast<size_t>(feature_rows_), static_cast<size_t>(feature_cols_)},
                                     batch_data.data());
    }
    batch.labels = ItemTargets(*targets_, classes, "AudioDatasetBatcher");
    // Clip numbers in the dataset: test results name the clips with them.
    batch.row_ids = waves.row_ids;
    batch.size = used;
    return batch;
}

// The AudioAugmentation node's random noise, stretch (up to 10 %) and pitch
// shift (up to 2 semitones) of a training clip, drawn from the run's seed, the
// epoch's round and the clip's row.
AudioData AudioDatasetBatcher::Augment(AudioData clip, int64_t row) const {
    if (!preprocessing_.has_augmentation) return clip;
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
    if (!transform.normalize) return;
    norm_mean_ = transform.norm_mean;
    norm_std_ = (transform.norm_std > 0.0f) ? transform.norm_std : 1.0f;
    do_normalize_ = true;
}

void AudioDatasetBatcher::SetFlatten(bool flatten) {
    flatten_ = flatten;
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

void ApplyAudioInputShape(const AudioDatasetBatcher& batcher, TrainingConfiguration& config) {
    const auto rows = static_cast<size_t>(batcher.GetFeatureRows());
    const auto cols = static_cast<size_t>(batcher.GetFeatureCols());
    config.input_size = rows * cols;
    config.input_shape = {rows, cols};
    // [rows, cols] = [bins, frames] per sample, torch [N, C, L]: a Conv1D
    // convolves over the frames with one channel per bin.
    config.sequence_input_shape = {cols, rows};
}

} // namespace cyxwiz
