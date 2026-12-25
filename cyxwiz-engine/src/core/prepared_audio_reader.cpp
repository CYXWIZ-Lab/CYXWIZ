#include "prepared_audio_reader.h"
#include "algorithms/arrayfire_host_materialization.h"
#include "audio_augmentation.h"
#include "audio_clip_policy.h"
#include "audio_clip_waves.h"
#include "audio_normalize.h"
#include "audio_shortest_clip.h"
#include "batch_uploads.h"
#include "device_data_budget.h"
#include "normalize_divisor.h"
#include "path_text.h"
#include "training_trace_collector.h"
#include "cyxwiz/audio_dsp.h"
#include "cyxwiz/neural_provider.h"
#include <arrayfire.h>
#include <spdlog/spdlog.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace cyxwiz {

// The prepared set on the device: fixed rows as one column per row
// (stored values x rows), other rows one after another with where each starts.
struct PreparedAudioReader::Resident {
    af::array values;
    bool fixed = false;
    std::vector<int64_t> starts;  // by set row (not fixed)
    int device = -1;              // the ArrayFire device it is on
};

PreparedAudioReader::~PreparedAudioReader() = default;

PreparedAudioReader::PreparedAudioReader(
    const DataRegistry::AudioDatasetEntry& entry,
    const AudioPreprocessingConfig& preprocess_config,
    int batch_size,
    const char* name)
    : name_(name), entry_(entry), manifest_(entry.manifest), batch_size_(batch_size),
      sample_rate_(entry.target_sr), clip_mode_(entry.clip_mode),
      clip_samples_(AudioSetClipSamples(entry)),
      preprocessing_(preprocess_config)
{
    // Loading settings come from the Data Input entry; the features come only
    // from the graph's feature node (TOFIX129 B-9),
    // and without one the model reads the raw waveform (TOFIX251 251.10d).
    if (!preprocess_config.has_feature_node && preprocess_config.has_augmentation &&
        preprocess_config.augmentation.OnFeatures())
        throw std::invalid_argument(std::string("the Audio Augmentation's masks cannot run: ") +
                                    kAudioMasksNeedFeaturesMessage);
    // Labels, rows and the split are the manifest's: with other files in the
    // folder they would name other recordings.
    if (const std::string change = AudioManifestChange(entry); !change.empty())
        throw std::runtime_error("the recordings in '" + PathText(entry.folder_path) + "' are not those that were loaded: " +
                                 change + ". Open the Data Input and select Apply to load them again");

    preprocessing_.clip_mode = clip_mode_;
    feature_shape_ = AudioFeatureShapeOf(preprocessing_, sample_rate_, clip_samples_);
    if (!feature_shape_.error.empty())
        throw std::invalid_argument("the recordings give no features: " + feature_shape_.error);
    minimum_samples_ = preprocessing_.has_feature_node ? AudioFeatureLeastSamples(preprocessing_, sample_rate_)
                                                       : 1;
    set_kind_ = PreparedAudioKindFor(clip_mode_, preprocessing_);
}

void PreparedAudioReader::SetAugmentationRecordings(std::shared_ptr<AugmentationRecordings> noise,
                                                    std::shared_ptr<AugmentationRecordings> rooms) {
    noise_ = std::move(noise);
    rooms_ = std::move(rooms);
}

void PreparedAudioReader::PrepareData(const std::function<bool()>& stopped) {
    for (const auto& recordings : {noise_, rooms_})
        if (recordings) recordings->PrepareData(stopped);
    if (set_) return;
    PreparedAudioSpec spec;
    spec.kind = set_kind_;
    spec.sample_rate = sample_rate_;
    spec.clip_mode = clip_mode_;
    spec.clip_samples = clip_samples_;
    spec.features = preprocessing_;
    const char* what = recordings_of_ ? recordings_of_
                       : preprocessing_.feature_type == AudioFeatureType::Pitch ? "pitch"
                                                                                : "audio";
    size_t reported = 0;
    PreparedAudioResult prepared = PrepareAudioSet(entry_, spec, 0, [&](size_t done, size_t total) {
        if (done * 10 / total != reported * 10 / total || done == total) {
            reported = done;
            spdlog::info("Preparing {}: {} of {} recordings", what, done, total);
        }
        return !(stopped && stopped());
    });
    decoded_ += prepared.decoded;
    if (!prepared.set) {
        if (prepared.error == "stopped") throw std::runtime_error("stopped while the recordings were being prepared");
        throw std::runtime_error("the recordings in '" + PathText(entry_.folder_path) + "' could not be prepared: " +
                                 prepared.error);
    }
    for (const size_t row : manifest_->UsableRows())
        if (prepared.set->RowOf(row) < 0)
            throw std::runtime_error("the prepared audio set " + PathText(prepared.set->Path()) + " has no row for '" +
                                     manifest_->rows[row].path + "'");
    if (prepared_check_)
        if (const std::string refusal = prepared_check_(*prepared.set); !refusal.empty()) throw std::runtime_error(refusal);
    // The pitch set is trimmed as the audio set is, which says so.
    if (const auto& activity = prepared.set->Activity(); activity && preprocessing_.feature_type != AudioFeatureType::Pitch) {
        spdlog::info("{}: Voice Activity: {}", name_, VoiceActivityKeptText(*activity));
        if (const std::string whole = VoiceActivityKeptWholeText(*activity); !whole.empty())
            spdlog::warn("{}: Voice Activity: {}", name_, whole);
    }
    if (prepared.from_cache)
        spdlog::info("Reading the {} prepared recordings from {}", prepared.set->Count(), PathText(prepared.set->Path()));
    set_ = std::move(prepared.set);
    longest_row_ = 0;
    for (size_t i = 0; i < set_->Count(); ++i) longest_row_ = std::max(longest_row_, static_cast<size_t>(set_->Length(i)));
    RecordFeatureDevice(prepared.from_cache);
}

std::function<std::string(const PreparedAudioSet&)> ShortestTrimmedClipCheck(const TrainingConfiguration& config,
                                                                             const DataRegistry::AudioDatasetEntry& entry) {
    if (!config.audio_preprocessing.voice_activity || entry.clip_mode != AudioClipMode::Whole) return {};
    const std::filesystem::path& from = entry.csv_path.empty() ? entry.folder_path : entry.csv_path;
    return [run = std::make_shared<const TrainingConfiguration>(config),
            name = "'" + PathText(from.filename()) + "' without its silence"](const PreparedAudioSet& set) {
        const auto& activity = set.Activity();
        if (!activity) return std::string();
        const auto refusal = RefuseShortestClip(*run, {activity->sample_rate, activity->shortest, activity->longest}, name);
        return refusal ? refusal->message : std::string();
    };
}

af::array PreparedAudioReader::ClipFeatures(const size_t* indices, size_t actual_size, const AudioClipDraw& draw,
                                            std::vector<int32_t>& own_frames, AudioClipWaves* wanted) {
    if (!set_) PrepareData();
    if (!resident_tried_) KeepSetOnDevice();
    std::vector<size_t> positions(actual_size);
    for (size_t i = 0; i < actual_size; ++i) {
        const int64_t position = set_->RowOf(indices[i]);
        if (position < 0)
            throw std::runtime_error("clip " + std::to_string(indices[i]) + " is not in the prepared audio set");
        positions[i] = static_cast<size_t>(position);
    }

    if (set_->Kind() == PreparedAudioKind::Features) {
        if (wanted) throw std::logic_error("the prepared audio set holds features, and the batch reads the sound itself");
        // Computed once: each clip's own frames, the batch as long as the
        // length cap's frames, or its longest clip (of long recordings, rounded
        // up: PaddedBatchSteps).
        constexpr size_t kFrameStep = 32, kFrameStepAbove = 256;
        own_frames.resize(actual_size);
        size_t longest = 0;
        for (size_t i = 0; i < actual_size; ++i) {
            own_frames[i] = set_->Length(positions[i]);
            longest = std::max(longest, static_cast<size_t>(own_frames[i]));
        }
        const int64_t frames = static_cast<int64_t>(
            set_->FixedFrames() > 0 ? std::max(longest, static_cast<size_t>(set_->FixedFrames()))
                                    : PaddedBatchSteps(longest, longest_row_, kFrameStep, kFrameStepAbove));
        return GatherRows(positions, std::vector<int64_t>(actual_size, 0), own_frames, frames, "features");
    }

    // A window of each recording kept whole: Random draws it for a training
    // pass's Train clips from the epoch's seed and the row alone (Validation
    // and Test take the centre), Head and Centre cut it, Whole takes it all.
    // A batch is the length cap long, or in Whole mode its longest clip's (at
    // least the feature node's fewest).
    std::vector<int64_t> first(actual_size);
    std::vector<int32_t> own(actual_size);
    int64_t samples = clip_mode_ == AudioClipMode::Whole ? minimum_samples_ : clip_samples_;
    for (size_t i = 0; i < actual_size; ++i) {
        const AudioClipWindow window = AudioClipWindowOf(clip_mode_, set_->Length(positions[i]), clip_samples_,
                                                         draw.random_window, draw.round, static_cast<int64_t>(indices[i]));
        first[i] = window.first;
        own[i] = static_cast<int32_t>(window.samples);
        if (clip_mode_ == AudioClipMode::Whole) samples = std::max(samples, window.samples);
    }
    for (auto& length : own) length = static_cast<int32_t>(std::min<int64_t>(length, samples));

    af::array waves = af::moddims(GatherRows(positions, first, own, samples, "waveforms"),
                                  static_cast<dim_t>(samples), static_cast<dim_t>(actual_size));
    if (wanted) {
        wanted->clean = waves;
        wanted->own = own;
    }
    if (draw.augment && preprocessing_.has_augmentation && preprocessing_.augmentation.OnWaveforms()) {
        // On the device, inside each clip's own samples.
        waves = AugmentAudioWaveforms(waves, own, std::vector<int64_t>(indices, indices + actual_size), draw.round,
                                      preprocessing_.augmentation, sample_rate_, {noise_, rooms_}, name_,
                                      wanted ? &wanted->clean : nullptr);
        RecordAugmentationDevice();
    }
    if (wanted) {
        waves.eval();
        wanted->sound = waves;
    }
    if (!preprocessing_.has_feature_node) {
        // The raw waveform: one value a step, each clip's own samples its length.
        own_frames = own;
        return af::moddims(waves, 1, static_cast<dim_t>(samples), static_cast<dim_t>(actual_size));
    }
    const Tensor waveforms = Tensor::FromRowMajorFlatArray(af::flat(waves), {actual_size, static_cast<size_t>(samples)});
    return ComputeAudioFeatures(waveforms, own, sample_rate_, preprocessing_, own_frames);
}

af::array GatherPreparedRows(const af::array& values, const std::vector<int64_t>& first,
                             const std::vector<int32_t>& own, int64_t frames, int64_t bins) {
    const auto clips = static_cast<dim_t>(first.size());
    std::vector<int32_t> at32(first.size());
    for (size_t c = 0; c < first.size(); ++c) {
        if (first[c] < 0 || first[c] + static_cast<int64_t>(own[c]) * bins > static_cast<int64_t>(values.elements()))
            throw std::out_of_range("a prepared row is outside the set on the device");
        at32[c] = static_cast<int32_t>(first[c]);  // the set is under 2^31 values when it is on the device
    }
    const af::dim4 shape(bins, frames, clips);
    const af::array mask = AudioFrameMask(own, bins, frames);
    const af::array at = af::tile(af::moddims(af::array(clips, at32.data()), 1, 1, clips), static_cast<unsigned>(bins),
                                  static_cast<unsigned>(frames)) +
                         af::range(shape, 1, s32) * static_cast<int>(bins) + af::range(shape, 0, s32);
    const af::array taken = af::lookup(values, af::flat(af::select(mask > 0.0f, at, 0.0)));
    return af::moddims(taken, shape) * mask;
}

af::array GatherFixedRows(const af::array& values, const std::vector<size_t>& positions, int64_t frames, int64_t bins) {
    std::vector<int32_t> columns(positions.size());
    for (size_t c = 0; c < positions.size(); ++c) {
        if (positions[c] >= static_cast<size_t>(values.dims(1)))
            throw std::out_of_range("a prepared row is outside the set on the device");
        columns[c] = static_cast<int32_t>(positions[c]);  // under 2^31 rows: the set is on the device
    }
    const af::array taken = af::lookup(values, af::array(static_cast<dim_t>(columns.size()), columns.data()), 1);
    return af::moddims(taken, bins, frames, static_cast<dim_t>(positions.size()));
}

// On a GPU the whole set goes up once for the run when it fits the budget (a
// quarter of the device's memory): a batch then uploads only its rows'
// places. Otherwise, and on ArrayFire's CPU backend, every batch is copied
// from the mapped file, as the image set does: on the CPU that copy was 3 to
// 9 times faster than the gather from a resident copy, with half the peak
// memory (a set of about 12,000 clips). Uploaded in parts straight from the
// mapped file, so the host never holds a second copy.
void PreparedAudioReader::KeepSetOnDevice() {
    resident_tried_ = true;
    if (af::getActiveBackend() == AF_BACKEND_CPU) return;
    const uint64_t bytes = set_->TotalValues() * sizeof(float);
    // An Audio Augmentation's recordings lie beside the run's own set: a
    // quarter of its share each. audio::RecordingPieces reads up to 2^30 samples.
    const uint64_t budget = recordings_of_ ? std::min<uint64_t>(ResidentDataBudgetBytes() / 4, sizeof(float) << 30)
                                           : ResidentDataBudgetBytes();
    const double megabytes = static_cast<double>(bytes) / 1048576.0;
    if (bytes > budget || set_->TotalValues() > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        spdlog::info("{}: the prepared audio set ({:.1f} MB) is over the device budget ({:.1f} MB); each "
                     "batch is read from {}", name_, megabytes, static_cast<double>(budget) / 1048576.0, PathText(set_->Path()));
        return;
    }
    try {
        auto resident = std::make_unique<Resident>();
        resident->fixed = set_->FixedFrames() > 0;
        const size_t count = set_->Count();
        const auto stored = static_cast<dim_t>(resident->fixed ? set_->Stored(0) : 0);
        resident->values = resident->fixed ? af::array(stored, static_cast<dim_t>(count), f32)
                                           : af::array(static_cast<dim_t>(set_->TotalValues()), f32);
        // Runs of rows that lie one after another in the file (a record
        // batch), at most about 64 MB each.
        constexpr size_t kPartValues = size_t{16} << 20;
        int64_t at = 0;
        for (size_t first = 0; first < count;) {
            size_t last = first, values = set_->Stored(first);
            while (last + 1 < count && set_->Values(last) + set_->Stored(last) == set_->Values(last + 1) &&
                   values + set_->Stored(last + 1) <= kPartValues) {
                ++last;
                values += set_->Stored(last);
            }
            if (resident->fixed) {
                resident->values(af::span, af::seq(static_cast<double>(first), static_cast<double>(last))) =
                    af::array(stored, static_cast<dim_t>(last - first + 1), set_->Values(first));
            } else {
                for (size_t i = first; i <= last; ++i) resident->starts.push_back(at + static_cast<int64_t>(set_->Values(i) - set_->Values(first)));
                resident->values(af::seq(static_cast<double>(at), static_cast<double>(at + static_cast<int64_t>(values) - 1))) =
                    af::array(static_cast<dim_t>(values), set_->Values(first));
                at += static_cast<int64_t>(values);
            }
            resident->values.eval();
            first = last + 1;
        }
        af::sync();
        resident->device = af::getDevice();
        RecordBatchUpload(name_, "prepared audio", BatchUploadReason::Resident,
                          {static_cast<size_t>(set_->TotalValues())}, DataType::Float32);
        resident_ = std::move(resident);
        spdlog::info("{}: the prepared audio set ({} recordings, {:.1f} MB) is on the device for the run",
                     name_, count, megabytes);
    } catch (const std::exception& e) {
        resident_.reset();
        spdlog::warn("{}: the prepared audio set could not stay on the device ({}); each batch is read "
                     "from {}", name_, e.what(), PathText(set_->Path()));
    }
}

af::array PreparedAudioReader::GatherRows(const std::vector<size_t>& positions, const std::vector<int64_t>& skip,
                                          const std::vector<int32_t>& own, int64_t frames, const char* part) {
    const auto clips = static_cast<dim_t>(positions.size());
    const auto bins = static_cast<dim_t>(set_->Bins());
    if (!resident_ || resident_->device != af::getDevice()) {
        // One batch from the mapped file, zeros after each row's own values.
        std::vector<float> host(static_cast<size_t>(bins * frames * clips), 0.0f);
        for (size_t c = 0; c < positions.size(); ++c)
            std::memcpy(host.data() + c * static_cast<size_t>(bins * frames), set_->Values(positions[c]) + skip[c],
                        static_cast<size_t>(own[c]) * static_cast<size_t>(bins) * sizeof(float));
        RecordBatchUpload(name_, part, BatchUploadReason::Batch,
                          {positions.size(), static_cast<size_t>(frames), static_cast<size_t>(bins)}, DataType::Float32);
        return af::array(bins, frames, clips, host.data());
    }
    RecordBatchUpload(name_, "row positions", BatchUploadReason::Index, {positions.size()}, DataType::Int32);
    if (resident_->fixed) {
        // A column per row, its padding already 0: the rows' columns.
        return GatherFixedRows(resident_->values, positions, static_cast<int64_t>(set_->FixedFrames()), bins);
    }
    std::vector<int64_t> first(positions.size());
    for (size_t c = 0; c < positions.size(); ++c) first[c] = resident_->starts[positions[c]] + skip[c];
    return GatherPreparedRows(resident_->values, first, own, frames, bins);
}

af::array PreparedAudioReader::GatherPieces(const std::vector<int64_t>& which, const std::vector<int64_t>& starts,
                                            int64_t samples) {
    if (!resident_tried_) KeepSetOnDevice();
    const size_t clips = which.size();
    std::vector<audio::RecordingPiece> pieces(clips, audio::RecordingPiece{0, 1, 0});
    if (resident_ && resident_->device == af::getDevice()) {
        for (size_t c = 0; c < clips; ++c)
            if (which[c] >= 0)
                pieces[c] = {resident_->starts[static_cast<size_t>(which[c])], set_->Length(static_cast<size_t>(which[c])),
                             starts[c]};
        RecordBatchUpload(name_, "recording places", BatchUploadReason::Index, {clips, 3}, DataType::Int32);
        af::array taken = audio::RecordingPieces(resident_->values, pieces, samples);
        if (std::find(which.begin(), which.end(), int64_t{-1}) == which.end()) return taken;
        std::vector<float> used(clips);
        for (size_t c = 0; c < clips; ++c) used[c] = which[c] >= 0 ? 1.0f : 0.0f;
        return taken * af::tile(af::array(1, static_cast<dim_t>(clips), used.data()), static_cast<unsigned>(samples));
    }
    // From the mapped file: of each recording what its piece reads, after one 0
    // for the clips that read none. A piece that ends inside its recording, or
    // goes round its end once, goes up as it is; a recording shorter than the
    // piece goes up whole and is repeated on the device.
    std::vector<float> host(1, 0.0f);
    for (size_t c = 0; c < clips; ++c) {
        if (which[c] < 0) continue;
        const float* values = set_->Values(static_cast<size_t>(which[c]));
        const int64_t length = set_->Length(static_cast<size_t>(which[c]));
        const auto first = static_cast<int64_t>(host.size());
        if (length <= samples) {
            host.insert(host.end(), values, values + length);
            pieces[c] = {first, length, starts[c]};
            continue;
        }
        const int64_t until_end = std::min(samples, length - starts[c]);
        host.insert(host.end(), values + starts[c], values + starts[c] + until_end);
        host.insert(host.end(), values, values + (samples - until_end));
        pieces[c] = {first, samples, 0};
    }
    RecordBatchUpload(name_, "noise recordings", BatchUploadReason::Batch, {host.size()}, DataType::Float32);
    return audio::RecordingPieces(af::array(static_cast<dim_t>(host.size()), host.data()), pieces, samples);
}

AugmentationRecordings::AugmentationRecordings(const DataRegistry::AudioDatasetEntry& entry, int sample_rate,
                                               const char* what, const char* name)
    : reader_(
          [&] {
              DataRegistry::AudioDatasetEntry recordings = entry;
              recordings.target_sr = sample_rate;
              recordings.clip_mode = AudioClipMode::Whole;
              return recordings;
          }(),
          AudioPreprocessingConfig{}, 1, name) {
    reader_.recordings_of_ = what;
    if (std::string(what) != "room") return;
    if (const std::string refusal = RoomRecordingsRefusal(*entry.manifest, sample_rate); !refusal.empty())
        throw std::runtime_error(refusal);
}

size_t AugmentationRecordings::Count() const { return reader_.set_ ? reader_.set_->Count() : 0; }

int64_t AugmentationRecordings::Samples(size_t recording) const { return reader_.set_->Length(recording); }

af::array AugmentationRecordings::Pieces(const std::vector<int64_t>& which, const std::vector<int64_t>& starts,
                                         int64_t samples) {
    return reader_.GatherPieces(which, starts, samples);
}

af::array AugmentationRecordings::Whole(const std::vector<int64_t>& which) {
    if (!reader_.resident_tried_) reader_.KeepSetOnDevice();
    std::vector<size_t> positions(which.size(), 0);
    std::vector<int32_t> own(which.size(), 0);
    int64_t longest = 1;
    for (size_t c = 0; c < which.size(); ++c) {
        if (which[c] < 0) continue;
        positions[c] = static_cast<size_t>(which[c]);
        own[c] = reader_.set_->Length(positions[c]);
        longest = std::max<int64_t>(longest, own[c]);
    }
    return af::moddims(reader_.GatherRows(positions, std::vector<int64_t>(which.size(), 0), own, longest, "room recordings"),
                       static_cast<dim_t>(longest), static_cast<dim_t>(which.size()));
}

af::array PreparedAudioReader::Scale(const af::array& features, const std::vector<int32_t>& own_frames) {
    if (statistics_ == "none") return features;  // 0 after each clip's own frames already
    const dim_t bins = features.dims(0), frames = features.dims(1);
    const af::array mask = AudioFrameMask(own_frames, bins, frames);
    af::array scaled;
    if (statistics_ == "per_clip") {
        // The population mean and std of each clip's own frames; a clip whose
        // values are all the same is only centred. With deltas, each block
        // (the feature, its deltas, its delta-deltas) by its own, and each
        // extra value (a loudness, a frequency in Hz) by its own: their
        // values lie on other scales.
        const auto per_clip = [&](const af::array& block, const af::array& block_mask) {
            const auto over = [&](const af::array& per) {
                return af::tile(per, static_cast<unsigned>(block.dims(0)), static_cast<unsigned>(frames));
            };
            const af::array count = af::sum(af::sum(block_mask, 0), 1);  // (1, 1, clips): the clip's real values
            const af::array mean = af::sum(af::sum(block * block_mask, 0), 1) / count;
            const af::array centred = (block - over(mean)) * block_mask;
            const af::array variance = af::sum(af::sum(centred * centred, 0), 1) / count;
            return centred / over(af::select(variance > 1e-8f, af::sqrt(variance), 1.0));
        };
        const auto width = static_cast<dim_t>(AudioFeatureBaseBins(preprocessing_));
        const dim_t in_blocks = preprocessing_.has_feature_node
                                    ? width * static_cast<dim_t>(AudioFeatureBlocks(preprocessing_))
                                    : bins;
        if (bins == width || !preprocessing_.has_feature_node) {
            scaled = per_clip(features, mask);
        } else {
            for (dim_t first = 0; first < bins;) {
                const dim_t next = first + (first < in_blocks ? width : 1);
                const af::seq rows(static_cast<double>(first), static_cast<double>(next - 1));
                af::array part = per_clip(features(rows, af::span, af::span), mask(rows, af::span, af::span));
                part.eval();
                scaled = first == 0 ? part : af::join(0, scaled, part);
                first = next;
            }
        }
    } else if (statistics_ == "per_bin") {
        if (bin_device_ != af::getDevice()) UploadBinStatistics();
        scaled = NormalizeAudio(features, *bin_mean_, *bin_std_);
    } else {
        scaled = NormalizeAudio(features, norm_mean_, norm_std_);  // same
    }
    return scaled * mask;
}

std::vector<FittedStep> PreparedAudioReader::PrepareFittedSteps(const std::vector<FittedStep>& given, bool may_fit,
                                                                const std::vector<size_t>& train,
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
    PrepareData(stopped);  // the fit reads the prepared set
    bin_statistics_ = FitBinStatistics(train, stopped);
    bin_device_ = -1;
    return {AudioBinStatisticsStep(*bin_statistics_, {}, train.size())};
}

// Up once per device, as float: every batch scales by them there (a prefetch
// worker assembles the batches on the run's device, maybe not the one they
// were fitted or read on).
void PreparedAudioReader::UploadBinStatistics() {
    af::array mean, std_dev;
    AudioBinValues(*bin_statistics_, mean, std_dev);
    bin_mean_ = std::make_shared<const af::array>(mean);
    bin_std_ = std::make_shared<const af::array>(std_dev);
    bin_device_ = af::getDevice();
}

AudioBinStatistics PreparedAudioReader::FitBinStatistics(const std::vector<size_t>& train,
                                                         const std::function<bool()>& stopped) {
    if (train.empty())
        throw std::runtime_error("Normalize's per-bin statistics are fitted on the Train clips, and the Train part has none");
    const size_t bins = feature_shape_.bins;
    const af::dtype type = af::isDoubleAvailable(af::getDevice()) ? f64 : f32;
    // Every Train clip's features are read from the prepared set (computed
    // from its window there when it holds waveforms) before the first batch:
    // a large set waits here, so say so.
    spdlog::info("{}: fitting Normalize's per-bin statistics on {} Train clips before the first batch", name_,
                 train.size());
    // Chan's pairwise combination of each chunk's count, mean and sum of
    // squared deviations, in double on the host.
    double count = 0.0;
    std::vector<double> mean(bins, 0.0), squares(bins, 0.0);
    const size_t chunk = std::max<size_t>(64, static_cast<size_t>(batch_size_));
    for (size_t first = 0; first < train.size(); first += chunk) {
        if (stopped && stopped())
            throw std::runtime_error("stopped while fitting Normalize's per-bin statistics");
        const size_t n = std::min(chunk, train.size() - first);
        std::vector<int32_t> own_frames;
        const af::array x = ClipFeatures(train.data() + first, n, {}, own_frames).as(type);
        const af::array mask = AudioFrameMask(own_frames, x.dims(0), x.dims(1)).as(type);
        double part = 0.0;
        for (const int32_t f : own_frames) part += f;
        const af::array part_mean = af::sum(af::sum(x * mask, 2), 1) / part;  // (bins)
        const af::array centred =
            (x - af::tile(part_mean, 1, static_cast<unsigned>(x.dims(1)), static_cast<unsigned>(x.dims(2)))) * mask;
        const af::array part_squares = af::sum(af::sum(centred * centred, 2), 1);
        std::vector<double> m(bins), s(bins);
        MaterializeArrayFireToHost(part_mean.as(f64), m.data(), ArrayFireHostSyncCategory::MetricScalarReadback,
                                   "PreparedAudioReader::FitBinStatistics", "arrayfire_aggregate_vector",
                                   "bounded_metric_readback", "per-bin mean of a chunk of Train clips");
        MaterializeArrayFireToHost(part_squares.as(f64), s.data(), ArrayFireHostSyncCategory::MetricScalarReadback,
                                   "PreparedAudioReader::FitBinStatistics", "arrayfire_aggregate_vector",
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
    spdlog::info("{}: Normalize's per-bin statistics fitted on {} Train clips ({} real frames, {} bins, "
                 "{})", name_, train.size(), statistics.frames, bins, type == f64 ? "float64" : "float32");
    return statistics;
}

// One line in the run's trace and in the log, once the set is prepared: what
// computes the features, where, and whether once into the set or per batch.
void PreparedAudioReader::RecordFeatureDevice(bool from_cache) {
    const NeuralDeviceTarget device = CaptureCurrentNeuralDeviceTarget();
    if (recordings_of_) {
        spdlog::info("{}: the Audio Augmentation reads {} {} recordings at {} Hz", name_, set_->Count(), recordings_of_,
                     sample_rate_);
        return;
    }
    if (!preprocessing_.has_feature_node) {
        const std::string line = "the raw waveform of " + std::to_string(set_->Count()) + " clips x " +
                                 (clip_mode_ == AudioClipMode::Whole ? "up to " : "") + std::to_string(clip_samples_) +
                                 " samples, no feature node, on " + NeuralDevicePlatformName(device.platform) + ":" +
                                 std::to_string(device.device_id) +
                                 (from_cache ? ", read from the prepared audio set" : ", into the prepared audio set");
        spdlog::info("{}: {}", name_, line);
        TrainingTraceCollector::Instance().RecordRuntimeEvent("AudioWaveform.Device", line);
        return;
    }
    const bool once = set_->Kind() == PreparedAudioKind::Features;
    const std::string line =
        std::string(AudioFeatureName(preprocessing_.feature_type)) + " of " + std::to_string(set_->Count()) +
        " clips x " + (clip_mode_ == AudioClipMode::Whole ? "up to " : "") + std::to_string(clip_samples_) +
        " samples (" + (preprocessing_.feature_type == AudioFeatureType::KaldiFilterbank
                            ? "a frame every " + std::to_string(AudioFeatureHop(preprocessing_, sample_rate_)) + " samples"
                            : "FFT size " + std::to_string(preprocessing_.spec.n_fft)) + ", " +
        (clip_mode_ == AudioClipMode::Whole ? "up to " : "") + std::to_string(feature_shape_.frames) + " frames a clip) on " +
        NeuralDevicePlatformName(device.platform) + ":" + std::to_string(device.device_id) +
        (once ? from_cache ? ", computed once before (prepared audio set)" : ", computed once into the prepared audio set"
              : ", each batch from the prepared waveforms");
    spdlog::info("{}: {}", name_, line);
    TrainingTraceCollector::Instance().RecordRuntimeEvent("AudioFeatures.Device", line);
}

// Where the Audio Augmentation ran, said once per run (Console and trace).
void PreparedAudioReader::RecordAugmentationDevice() {
    if (augmentation_recorded_) return;
    augmentation_recorded_ = true;
    const NeuralDeviceTarget device = CaptureCurrentNeuralDeviceTarget();
    const AudioAugmentationSpec& spec = preprocessing_.augmentation;
    const std::string line =
        std::string(preprocessing_.AugmentsHeldOut() ? "Clips" : "Train clips") + " augmented on " +
        NeuralDevicePlatformName(device.platform) + ":" +
        std::to_string(device.device_id) + ": " + AudioAugmentationSummary(spec) +
        (spec.OnWaveforms() ? "; the steps before the masks on each batch's waveforms, before the features" : "") +
        (spec.OnFeatures() ? "; masks on each batch's features after Normalize" : "") +
        (preprocessing_.AugmentsHeldOut() ? "; Validation and Test clips drawn once each, the same in every epoch and run"
                                          : "; Validation and Test clips unchanged");
    spdlog::info("{}: {}", name_, line);
    TrainingTraceCollector::Instance().RecordRuntimeEvent("AudioAugmentation.Device", line);
}

void PreparedAudioReader::SetNormalize(const RoleTransform& transform) {
    statistics_ = transform.normalize ? transform.statistics : "none";
    if (statistics_ != "per_bin") bin_statistics_.reset();
    norm_mean_ = transform.norm_mean;
    norm_std_ = NormalizeDivisor(transform.norm_std);
}

AudioEpochOrder::AudioEpochOrder(const AudioManifest& manifest, const SampleSplitSettings& split, int batch_size,
                                 bool shuffle, uint32_t shuffle_seed)
    : batch_size_(batch_size), shuffle_(shuffle), augmentation_seed_(shuffle_seed ^ 0x9E3779B9u),  // as image augmentation
      rng_(shuffle_seed)
{
    // Train / validation / test by the shared rule (by class when
    // stratified; with a group column, each group whole and not by class);
    // the split has its own seed, apart from the batch order.
    auto parts = SplitSamples(manifest.UsableRows(), manifest.Labels(), split, manifest.Groups());
    train_indices_ = std::move(parts.train);
    val_indices_ = std::move(parts.val);
    test_indices_ = std::move(parts.test);
}

void AudioEpochOrder::Reset() {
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

void AudioEpochOrder::SetPhase(BatcherPhase phase) {
    current_phase_ = phase;
    // Caller is expected to call Reset() afterwards so the new epoch
    // order picks up. The training executor's Evaluate does exactly that.
}

bool AudioEpochOrder::IsEpochComplete() const {
    if (current_idx_ >= epoch_order_.size()) return true;
    return drop_last_ && batch_size_ > 0 &&
           current_phase_ == BatcherPhase::Train &&
           epoch_order_.size() - current_idx_ < static_cast<size_t>(batch_size_);
}

size_t AudioEpochOrder::GetNumBatches() const {
    if (batch_size_ <= 0) return 0;
    if (drop_last_ && current_phase_ == BatcherPhase::Train) {
        return epoch_order_.size() / static_cast<size_t>(batch_size_);
    }
    return (epoch_order_.size() + batch_size_ - 1) / batch_size_;
}

const std::vector<size_t>& AudioEpochOrder::Part(BatcherPhase phase) const {
    return phase == BatcherPhase::Val ? val_indices_ : phase == BatcherPhase::Test ? test_indices_ : train_indices_;
}

}  // namespace cyxwiz
