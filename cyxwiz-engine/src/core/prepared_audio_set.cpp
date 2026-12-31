#include "prepared_audio_set.h"

#include "algorithms/arrayfire_host_materialization.h"
#include "algorithms/sequential_mono_reader.h"
#include "audio_clip_policy.h"
#include "audio_features.h"
#include "audio_manifest.h"
#include "cache_prune.h"
#include "device_data_budget.h"
#include "path_text.h"
#include "prepared_audio_reader.h"
#include "project_cache_dir.h"
#include "sha256_digest.h"
#include "task_list_presentation.h"
#include "waveform_batch.h"
#include "worker_pool.h"

#include "cyxwiz/neural_provider.h"
#include <cyxwiz/audio_dsp.h>
#include <cyxwiz/audio_processing.h>
#include <cyxwiz/device_memory.h>

#include <arrayfire.h>
#include <arrow/api.h>
#include <arrow/io/api.h>
#include <arrow/ipc/api.h>
#include <arrow/util/key_value_metadata.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <mutex>
#include <new>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <utility>

#ifdef _WIN32
#include <arrow/util/io_util.h>
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace cyxwiz {

namespace {

namespace fs = std::filesystem;

constexpr const char* kFormat = "cyxwiz_prepared_audio_v1";
constexpr const char* kExtension = ".arrow";
constexpr const char* kUploader = "PreparedAudioSet";
constexpr size_t kChunkClips = 256;  // recordings a chunk holds at most
// A chunk's working memory when the device does not say how much it has.
constexpr uint64_t kUnknownDeviceChunkBytes = uint64_t{256} << 20;

// `value` as an int32 (a clip's samples or frames, a list offset), or an
// error naming `what`: Arrow's lists and the batches count in int32.
int32_t Int32Of(int64_t value, const std::string& what) {
    if (value < 0 || value > std::numeric_limits<int32_t>::max())
        throw std::runtime_error(what + " is " + std::to_string(value) + " values, more than a prepared audio set holds (" +
                                 std::to_string(std::numeric_limits<int32_t>::max()) + ")");
    return static_cast<int32_t>(value);
}

// FNV-like mixing of 8-byte words: the checksum of a record batch's rows. Not
// cryptographic; it finds a file whose bytes changed or were cut.
class Checksum {
public:
    void Add(const void* data, size_t bytes) {
        const auto* p = static_cast<const unsigned char*>(data);
        size_t i = 0;
        for (; i + 8 <= bytes; i += 8) {
            uint64_t word;
            std::memcpy(&word, p + i, 8);
            Mix(word);
        }
        uint64_t tail = 0;
        if (i < bytes) {
            std::memcpy(&tail, p + i, bytes - i);
            Mix(tail);
        }
        Mix(static_cast<uint64_t>(bytes));
    }
    std::string Hex() const {
        char text[17];
        std::snprintf(text, sizeof(text), "%016llx", static_cast<unsigned long long>(hash_));
        return text;
    }

private:
    void Mix(uint64_t word) {
        hash_ ^= word;
        hash_ *= 0x100000001B3ull;
        hash_ ^= hash_ >> 29;
    }
    uint64_t hash_ = 0xCBF29CE484222325ull;
};

std::string Number(double value) {
    char text[32];
    std::snprintf(text, sizeof(text), "%.9g", value);
    return text;
}

const char* OnOff(bool on) { return on ? "1" : "0"; }

// The options that are on, each named only then: the sets made before them
// keep their keys.
std::string OptionsText(const AudioFeatureOptions& options) {
    std::string text;
    if (options.preemphasis != 0.0f) text += " preemphasis=" + Number(options.preemphasis);
    if (options.pcen) {
        const audio::PcenSpec& p = *options.pcen;
        text += " pcen_gain=" + Number(p.gain) + " pcen_bias=" + Number(p.bias) + " pcen_power=" + Number(p.power) +
                " pcen_time_constant=" + Number(p.time_constant) + " pcen_epsilon=" + Number(p.epsilon);
    }
    const auto values = AudioFrameValueFlags(options.frame_values);
    for (size_t i = 0; i < values.size(); ++i)
        if (values[i]) text += std::string(" add=") + kAudioFrameValueWords[i];
    if (options.frame_values.rolloff) text += " rolloff_share=" + Number(options.frame_values.rolloff_share);
    return text;
}

// Every setting of the feature node, in words: another value is another set.
// The deltas and the options are named only when there are some, so the sets
// made before them keep their keys.
std::string FeatureText(const AudioPreprocessingConfig& features) {
    const audio::AudioFeatureSpec& s = features.spec;
    if (features.feature_type == AudioFeatureType::Pitch) {
        // Of the Mel only what places the frames: another Mel on the same
        // frames has the same pitch.
        const audio::PitchSpec& p = features.pitch.value().spec;
        return std::string("feature=") + AudioFeatureName(features.feature_type) + " n_fft=" + std::to_string(s.n_fft) +
               " hop=" + std::to_string(s.HopLength()) + " center=" + (s.center ? "1" : "0") +
               " pad=" + kAudioPadWords.at(static_cast<size_t>(s.pad_mode)) + " f_min=" + Number(p.f_min) +
               " f_max=" + Number(p.f_max) + " threshold=" + Number(p.threshold) +
               " pitch_version=" + std::to_string(p.pitch_version);
    }
    if (features.feature_type == AudioFeatureType::KaldiFilterbank) {
        const audio::KaldiFbankSpec& k = features.options.kaldi;
        return std::string("feature=") + AudioFeatureName(features.feature_type) +
               " frame_length_ms=" + Number(k.frame_length_ms) + " frame_shift_ms=" + Number(k.frame_shift_ms) +
               " window=" + kAudioKaldiWindowWords.at(static_cast<size_t>(k.window)) +
               " preemphasis=" + Number(k.preemphasis) + " remove_dc_offset=" + OnOff(k.remove_dc_offset) +
               " round_to_power_of_two=" + OnOff(k.round_to_power_of_two) + " snip_edges=" + OnOff(k.snip_edges) +
               " n_mels=" + std::to_string(k.n_mels) + " f_min=" + Number(k.f_min) + " f_max=" + Number(k.f_max) +
               " power=" + OnOff(k.use_power) + " log=" + OnOff(k.use_log) +
               " sixteen_bit=" + OnOff(features.options.kaldi_sixteen_bit);
    }
    if (features.feature_type == AudioFeatureType::Chroma)
        return std::string("feature=") + AudioFeatureName(features.feature_type) + " n_fft=" + std::to_string(s.n_fft) +
               " win_length=" + std::to_string(s.WinLength()) + " hop=" + std::to_string(s.HopLength()) +
               " window=" + kAudioWindowWords.at(static_cast<size_t>(s.window)) + " center=" + OnOff(s.center) +
               " pad=" + kAudioPadWords.at(static_cast<size_t>(s.pad_mode)) +
               " classes=" + std::to_string(features.options.chroma_classes) +
               " tuning=" + Number(features.options.chroma_tuning);
    const std::string deltas = features.deltas == AudioDeltas::None
                                   ? std::string()
                                   : std::string(" deltas=") + kAudioDeltaWords.at(static_cast<size_t>(features.deltas)) +
                                         " delta_win_length=" + std::to_string(features.delta_win_length);
    return std::string("feature=") + AudioFeatureName(features.feature_type) + " n_fft=" + std::to_string(s.n_fft) +
           " win_length=" + std::to_string(s.WinLength()) + " hop=" + std::to_string(s.HopLength()) +
           " window=" + kAudioWindowWords.at(static_cast<size_t>(s.window)) + " center=" + (s.center ? "1" : "0") +
           " pad=" + kAudioPadWords.at(static_cast<size_t>(s.pad_mode)) + " power=" + Number(s.power) +
           " n_mels=" + std::to_string(s.n_mels) + " f_min=" + Number(s.f_min) + " f_max=" + Number(s.f_max) +
           " mel_scale=" + kAudioMelScaleWords.at(static_cast<size_t>(s.mel_scale)) +
           " mel_norm=" + kAudioMelNormWords.at(static_cast<size_t>(s.mel_norm)) +
           " scale=" + kAudioScaleWords.at(static_cast<size_t>(s.scale)) + " floor=" + Number(s.floor) +
           " top_db=" + Number(s.top_db) + " n_mfcc=" + std::to_string(s.n_mfcc) + deltas + OptionsText(features.options);
}

// The Voice Activity node's settings and the frames they are judged on.
std::string VoiceActivityText(const AudioVoiceActivity& activity, int sample_rate) {
    const audio::AudioFeatureSpec frames = AudioActivityFrames(sample_rate);
    return std::string("voice_activity=") + kAudioTrimWords.at(static_cast<size_t>(activity.trim)) +
           " threshold=" + Number(activity.spec.threshold) + " range_db=" + Number(activity.spec.range_db) +
           " shortest_ms=" + Number(activity.spec.shortest_ms) + " hold_ms=" + Number(activity.spec.hold_ms) +
           " n_fft=" + std::to_string(frames.n_fft) + " win_length=" + std::to_string(frames.WinLength()) +
           " hop=" + std::to_string(frames.HopLength());
}

// KnownVoiceActivity's answers, by recordings, rate and settings.
struct ActivityAnswers {
    std::mutex mutex;
    std::map<std::string, PreparedAudioActivity> by_settings;
    uint64_t serial = 0;
};
ActivityAnswers& Answers() {
    static ActivityAnswers answers;
    return answers;
}
std::string AnswerKey(const std::string& fingerprint, int sample_rate, const AudioVoiceActivity& settings) {
    return fingerprint + "\n" + std::to_string(sample_rate) + "\n" + VoiceActivityText(settings, sample_rate);
}

void KeepAnswer(const std::string& fingerprint, const PreparedAudioSpec& spec, const PreparedAudioSet& set) {
    if (!spec.features.voice_activity || !set.Activity()) return;
    const std::string key = AnswerKey(fingerprint, spec.sample_rate, *spec.features.voice_activity);
    std::lock_guard<std::mutex> lock(Answers().mutex);
    if (Answers().by_settings.insert_or_assign(key, *set.Activity()).second) ++Answers().serial;
}

std::shared_ptr<const arrow::KeyValueMetadata> Metadata(std::vector<std::string> keys, std::vector<std::string> values) {
    return std::make_shared<arrow::KeyValueMetadata>(std::move(keys), std::move(values));
}

std::string MetadataValue(const std::shared_ptr<const arrow::KeyValueMetadata>& metadata, const std::string& key) {
    if (!metadata) return {};
    const int i = metadata->FindKey(key);
    return i < 0 ? std::string() : metadata->value(i);
}

// The checksum of rows [0, n) of a batch's columns.
std::string RowsChecksum(const int64_t* ids, const int32_t* lengths, const float* values, size_t n, size_t floats) {
    Checksum sum;
    sum.Add(ids, n * sizeof(int64_t));
    sum.Add(lengths, n * sizeof(int32_t));
    sum.Add(values, floats * sizeof(float));
    return sum.Hex();
}

}  // namespace

PreparedAudioKind PreparedAudioKindFor(AudioClipMode mode, const AudioPreprocessingConfig& features) {
    // Masks run on the features: only the steps before them need the waveforms. With
    // no feature node the model reads the waveforms themselves.
    return mode == AudioClipMode::Random || !features.has_feature_node || features.reads_waves ||
                   (features.has_augmentation && features.augmentation.OnWaveforms())
               ? PreparedAudioKind::Waveform
               : PreparedAudioKind::Features;
}

std::string PreparedAudioDeviceId() {
    const NeuralDeviceTarget device = CaptureCurrentNeuralDeviceTarget();
    char name[256] = {}, platform[256] = {}, toolkit[256] = {}, compute[256] = {};
    try {
        af::deviceInfo(name, platform, toolkit, compute);
    } catch (const af::exception&) {
        name[0] = '\0';
    }
    return std::string("arrayfire_") + NeuralDevicePlatformName(device.platform) + ":" + name;
}

std::string PreparedAudioSetKey(const DataRegistry::AudioDatasetEntry& entry, const PreparedAudioSpec& spec,
                                const std::string& device) {
    if (!entry.manifest) throw std::invalid_argument("the recordings were not loaded");
    std::string text = std::string(kFormat) + "\nkind=" + PreparedAudioKindWord(spec.kind) +
                       "\nrecordings=" + entry.manifest->fingerprint + "\nrate=" + std::to_string(spec.sample_rate) +
                       "\ndsp=" + std::to_string(audio::kDspVersion) + "\ndevice=" + device;
    // A file that did not open is not in the set, and may open next time.
    for (const AudioManifestRow& row : entry.manifest->rows)
        if (row.unusable.starts_with(audio::kNotOpened)) text += "\nnot_opened=" + row.path;
    // Named only when there is one: the sets made before it keep their keys.
    if (spec.features.voice_activity)
        text += "\n" + VoiceActivityText(*spec.features.voice_activity, spec.sample_rate);
    // A waveform set holds every recording whole at the rate: the clip
    // policy and the features are the batches' business.
    if (spec.kind == PreparedAudioKind::Features) {
        text += std::string("\nclip=") + AudioClipModeWord(spec.clip_mode);
        if (spec.clip_mode != AudioClipMode::Whole) text += "\ncap=" + std::to_string(spec.clip_samples);
        text += "\n" + FeatureText(spec.features);
        // Centre windows of recordings at another rate are read from a block
        // before them since TOFIX251 251.10d (audit 2), so they equal the
        // whole recording resampled: the sets made before hold other values.
        if (spec.clip_mode == AudioClipMode::Centre &&
            std::any_of(entry.manifest->rows.begin(), entry.manifest->rows.end(), [&](const AudioManifestRow& row) {
                return row.Usable() && row.sample_rate != spec.sample_rate &&
                       RecordingSamples(row, spec.sample_rate) > spec.clip_samples;
            }))
            text += "\ncentre_read=from_resampled_block";
    }
    Sha256Hasher hasher;
    std::string digest, error;
    if (!hasher.Update(text, error) || !hasher.Finish(digest, error))
        throw std::runtime_error("the prepared audio set's key cannot be computed: " + error);
    return digest;
}

fs::path PreparedAudioSetPath(const std::string& key) { return ProjectCacheDir("audio") / (key + kExtension); }

std::optional<PreparedAudioActivity> KnownVoiceActivity(const std::string& fingerprint, int sample_rate,
                                                        const AudioVoiceActivity& settings) {
    std::lock_guard<std::mutex> lock(Answers().mutex);
    const auto found = Answers().by_settings.find(AnswerKey(fingerprint, sample_rate, settings));
    if (found == Answers().by_settings.end()) return std::nullopt;
    return found->second;
}

uint64_t KnownVoiceActivitySerial() {
    std::lock_guard<std::mutex> lock(Answers().mutex);
    return Answers().serial;
}

std::string VoiceActivityKeptText(const PreparedAudioActivity& activity) {
    const auto length = [&](int64_t samples) {
        return task_list::Duration(samples * 1000 / std::max(1, activity.sample_rate));
    };
    const double share = activity.recorded > 0 ? 100.0 * static_cast<double>(activity.kept) / static_cast<double>(activity.recorded)
                                               : 100.0;
    return "Kept " + length(activity.kept) + " of " + length(activity.recorded) + " (" +
           std::to_string(std::lround(share)) + " %).";
}

std::string VoiceActivityKeptWholeText(const PreparedAudioActivity& activity) {
    if (activity.kept_whole == 0) return {};
    return activity.kept_whole == 1
               ? std::string("1 clip had nothing above its background. It was kept whole.")
               : std::to_string(activity.kept_whole) + " clips had nothing above their background. They were kept whole.";
}

uint64_t PreparedAudioClipWorkingBytes(int64_t samples, const PreparedAudioSpec& spec) {
    const auto n = static_cast<uint64_t>(std::max<int64_t>(1, samples));
    uint64_t bytes = n * sizeof(float) * 3;  // decoded, uploaded, resampled
    // The marks spread to samples, the order they leave, the trimmed clip and
    // the bands' power: its spectra are computed in blocks bounded there.
    if (spec.features.voice_activity) bytes += n * sizeof(float) * 6;
    if (spec.kind != PreparedAudioKind::Features) return bytes;
    // A Kaldi Filterbank frames in blocks it bounds itself: counted as if it
    // held every frame at once.
    const bool kaldi = spec.features.feature_type == AudioFeatureType::KaldiFilterbank;
    const auto fft = static_cast<uint64_t>(std::max(
        1, kaldi ? AudioKaldiSpecOf(spec.features.options, spec.sample_rate).FftSize() : spec.features.spec.n_fft));
    const auto hop = static_cast<uint64_t>(std::max(1, AudioFeatureHop(spec.features, spec.sample_rate)));
    const uint64_t frames = n / hop + 1;
    if (spec.features.feature_type == AudioFeatureType::Pitch) {
        // MeasurePitch frames the clips in blocks it bounds itself: beside
        // them its own copies of the clip, and what it keeps for the path.
        constexpr uint64_t kPathValues = 64;
        return bytes + n * sizeof(float) * 3 + frames * kPathValues * sizeof(float);
    }
    const uint64_t spectrum = fft / 2 + 1;
    bytes += frames * fft * sizeof(float) * 2;            // the framed and windowed signal
    bytes += frames * spectrum * 2 * sizeof(float) * 2;   // its complex spectrum and a working copy
    bytes += frames * spectrum * sizeof(float) * 3;       // power, mel or dB steps, the features read back
    // Deltas: the joined features (every block) and a working pair per block.
    const uint64_t blocks = AudioFeatureBlocks(spec.features);
    if (blocks > 1) bytes += frames * spectrum * sizeof(float) * blocks * 3;
    // The values measured on the spectrum: it is kept beside the feature, with
    // its magnitude and a working copy.
    if (spec.features.options.frame_values.Spectral()) bytes += frames * spectrum * sizeof(float) * 3;
    return bytes;
}

size_t PreparedAudioChunkClips(int64_t samples, const PreparedAudioSpec& spec, uint64_t budget) {
    const uint64_t clip = PreparedAudioClipWorkingBytes(samples, spec);
    return static_cast<size_t>(std::clamp<uint64_t>(budget / clip, 1, kChunkClips));
}

void PruneAudioCache(const fs::path& folder) {
    NamedCacheFolder cache;
    cache.folder.path = folder;
    cache.rules = AudioCacheRules(cache.folder.path);  // open sets are held
    const auto pruned = PruneNamedCacheFolder(cache);
    if (pruned.removed > 0)
        spdlog::info("Prepared audio: the cache rule removed {} older file{} ({} bytes)", pruned.removed,
                     pruned.removed == 1 ? "" : "s", pruned.freed_bytes);
}

PreparedAudioSet::~PreparedAudioSet() {
    batches_.clear();
    if (file_) {
        (void)file_->Close();
        ReleaseCacheFile(path_);
    }
}

namespace {

// A part's PreparedAudioActivity in its batch's metadata: "recorded kept
// kept_whole shortest longest".
std::string ActivityText(const PreparedAudioActivity& a) {
    return std::to_string(a.recorded) + " " + std::to_string(a.kept) + " " + std::to_string(a.kept_whole) + " " +
           std::to_string(a.shortest) + " " + std::to_string(a.longest);
}

bool ReadActivity(const std::string& text, PreparedAudioActivity& a) {
    std::istringstream in(text);
    return static_cast<bool>(in >> a.recorded >> a.kept >> a.kept_whole >> a.shortest >> a.longest);
}

void AddActivity(PreparedAudioActivity& total, const PreparedAudioActivity& part) {
    total.recorded += part.recorded;
    total.kept += part.kept;
    total.kept_whole += part.kept_whole;
    total.shortest = total.shortest == 0 ? part.shortest : std::min(total.shortest, part.shortest);
    total.longest = std::max(total.longest, part.longest);
}

}  // namespace

std::shared_ptr<const PreparedAudioSet> PreparedAudioSet::Open(const fs::path& path, const std::string& key,
                                                               size_t manifest_rows, std::string* error) {
    const auto fail = [&](const std::string& why) -> std::shared_ptr<const PreparedAudioSet> {
        if (error) *error = why;
        return nullptr;
    };
    std::error_code ec;
    if (!fs::is_regular_file(path, ec)) return fail("no prepared audio set at " + PathText(path));
    auto file = arrow::io::MemoryMappedFile::Open(PathText(path), arrow::io::FileMode::READ);
#ifdef _WIN32
    // Another process repairing a damaged set can hold a transient rename
    // handle. Only retry a sharing conflict, for at most 63 ms of backoff.
    for (int delay = 1; !file.ok() && delay <= 32 &&
                        arrow::internal::WinErrorFromStatus(file.status()) == ERROR_SHARING_VIOLATION;
         delay *= 2) {
        std::this_thread::sleep_for(std::chrono::milliseconds(delay));
        file = arrow::io::MemoryMappedFile::Open(PathText(path), arrow::io::FileMode::READ);
    }
#endif
    if (!file.ok()) return fail("cannot map " + PathText(path) + ": " + file.status().ToString());
    std::shared_ptr<PreparedAudioSet> set(new PreparedAudioSet());
    set->path_ = path;
    set->file_ = *file;
    HoldCacheFile(path);  // released by the destructor, even when the checks below refuse it

    // A file cut short has no footer, so Arrow refuses it here.
    auto reader = arrow::ipc::RecordBatchFileReader::Open(set->file_);
    if (!reader.ok()) return fail("not a whole prepared audio set: " + PathText(path) + " (" + reader.status().ToString() + ")");
    const auto schema = (*reader)->schema();
    const auto metadata = schema->metadata();
    if (MetadataValue(metadata, "format") != kFormat) return fail("not a prepared audio set of this Engine: " + PathText(path));
    set->key_ = MetadataValue(metadata, "key");
    if (set->key_ != key) return fail("the prepared audio set's key differs: " + PathText(path));
    set->kind_ = MetadataValue(metadata, "kind") == PreparedAudioKindWord(PreparedAudioKind::Waveform)
                     ? PreparedAudioKind::Waveform
                     : PreparedAudioKind::Features;
    set->device_ = MetadataValue(metadata, "device");
    if (!MetadataValue(metadata, "voice_activity").empty()) set->activity_.emplace();
    size_t rows = 0;
    try {
        set->bins_ = std::stoull(MetadataValue(metadata, "bins"));
        set->fixed_frames_ = std::stoull(MetadataValue(metadata, "fixed_frames"));
        rows = std::stoull(MetadataValue(metadata, "rows"));
    } catch (const std::exception&) {
        return fail("the prepared audio set's header is not whole: " + PathText(path));
    }
    if (set->bins_ == 0 || schema->num_fields() != 3) return fail("the prepared audio set's layout is not this Engine's: " + PathText(path));

    const size_t fixed = set->fixed_frames_ * set->bins_;
    set->row_ids_.reserve(rows);
    set->lengths_.reserve(rows);
    set->values_.reserve(rows);
    for (int b = 0; b < (*reader)->num_record_batches(); ++b) {
        auto read = (*reader)->ReadRecordBatchWithCustomMetadata(b);
        if (!read.ok()) return fail("a part of " + PathText(path) + " cannot be read: " + read.status().ToString());
        const std::shared_ptr<arrow::RecordBatch> batch = read->batch;
        if (!batch || !batch->ValidateFull().ok() || batch->num_columns() != 3 ||
            batch->column(0)->type_id() != arrow::Type::INT64 || batch->column(1)->type_id() != arrow::Type::INT32 ||
            batch->column(2)->null_count() != 0)
            return fail("a part of " + PathText(path) + " is not whole");
        const auto& ids = static_cast<const arrow::Int64Array&>(*batch->column(0));
        const auto& lengths = static_cast<const arrow::Int32Array&>(*batch->column(1));
        const auto n = static_cast<size_t>(batch->num_rows());
        const float* values = nullptr;
        size_t floats = 0;
        std::vector<size_t> starts(n);
        if (fixed > 0) {
            if (batch->column(2)->type_id() != arrow::Type::FIXED_SIZE_LIST) return fail("a part of " + PathText(path) + " is not whole");
            const auto& list = static_cast<const arrow::FixedSizeListArray&>(*batch->column(2));
            if (static_cast<size_t>(list.value_length()) != fixed || list.values()->type_id() != arrow::Type::FLOAT)
                return fail("a part of " + PathText(path) + " is not whole");
            const auto& child = static_cast<const arrow::FloatArray&>(*list.values());
            values = child.raw_values() + list.value_offset(0);
            floats = n * fixed;
            for (size_t i = 0; i < n; ++i) starts[i] = i * fixed;
        } else {
            if (batch->column(2)->type_id() != arrow::Type::LIST) return fail("a part of " + PathText(path) + " is not whole");
            const auto& list = static_cast<const arrow::ListArray&>(*batch->column(2));
            if (list.values()->type_id() != arrow::Type::FLOAT) return fail("a part of " + PathText(path) + " is not whole");
            const auto& child = static_cast<const arrow::FloatArray&>(*list.values());
            values = child.raw_values() + list.value_offset(0);
            floats = static_cast<size_t>(list.value_offset(static_cast<int64_t>(n)) - list.value_offset(0));
            for (size_t i = 0; i < n; ++i) {
                starts[i] = static_cast<size_t>(list.value_offset(static_cast<int64_t>(i)) - list.value_offset(0));
                if (static_cast<size_t>(list.value_length(static_cast<int64_t>(i))) !=
                    static_cast<size_t>(std::max(0, lengths.Value(static_cast<int64_t>(i)))) * set->bins_)
                    return fail("a row of " + PathText(path) + " does not hold its length's values");
            }
        }
        if (RowsChecksum(ids.raw_values(), lengths.raw_values(), values, n, floats) != MetadataValue(read->custom_metadata, "checksum"))
            return fail("a part of " + PathText(path) + " does not match its checksum: the file was changed or damaged");
        for (size_t i = 0; i < n; ++i) {
            const int64_t id = ids.Value(static_cast<int64_t>(i));
            const int32_t length = lengths.Value(static_cast<int64_t>(i));
            if (id < 0 || static_cast<size_t>(id) >= manifest_rows || (!set->row_ids_.empty() && id <= set->row_ids_.back()) ||
                length < 1 || (set->fixed_frames_ > 0 && static_cast<size_t>(length) > set->fixed_frames_))
                return fail("the rows of " + PathText(path) + " are not the recordings'");
            set->row_ids_.push_back(id);
            set->lengths_.push_back(length);
            set->values_.push_back(values + starts[i]);
        }
        set->total_values_ += floats;
        set->batches_.push_back(batch);
        if (set->activity_) {
            PreparedAudioActivity part;
            if (!ReadActivity(MetadataValue(read->custom_metadata, "activity"), part))
                return fail("a part of " + PathText(path) + " does not say what its Voice Activity kept");
            AddActivity(*set->activity_, part);
        }
    }
    if (set->activity_) set->activity_->sample_rate = std::atoi(MetadataValue(metadata, "sample_rate").c_str());
    if (set->row_ids_.size() != rows) return fail("the prepared audio set " + PathText(path) + " is not whole");
    set->row_of_.assign(manifest_rows, -1);
    for (size_t i = 0; i < set->row_ids_.size(); ++i) set->row_of_[static_cast<size_t>(set->row_ids_[i])] = static_cast<int64_t>(i);
    return set;
}

namespace {

// The set's file, written chunk by chunk to a temporary file beside it.
class SetWriter {
public:
    SetWriter(const fs::path& path, const std::shared_ptr<arrow::Schema>& schema) {
        // Keep the staging name shorter than the 64-digit cache key plus
        // extension. Appending a suffix could cross the Windows path limit
        // even when the final file fits. Keep the native parent path intact.
        const auto thread = std::hash<std::thread::id>{}(std::this_thread::get_id());
        const auto tick = std::chrono::steady_clock::now().time_since_epoch().count();
        temp_ = path.parent_path() / ("audio.tmp." + std::to_string(thread) + "." + std::to_string(tick));
        std::error_code ec;
        fs::create_directories(path.parent_path(), ec);
        if (ec) throw std::runtime_error("cannot create " + PathText(path.parent_path()) + ": " + ec.message());
        auto stream = arrow::io::FileOutputStream::Open(PathText(temp_));
        if (!stream.ok()) throw std::runtime_error("cannot write " + PathText(temp_) + ": " + stream.status().ToString());
        stream_ = *stream;
        auto writer = arrow::ipc::MakeFileWriter(stream_, schema);
        if (!writer.ok()) {
            // Construction has not finished, so the destructor cannot clean up.
            (void)stream_->Close();
            fs::remove(temp_, ec);
            throw std::runtime_error("cannot write " + PathText(temp_) + ": " + writer.status().ToString());
        }
        writer_ = *writer;
    }
    ~SetWriter() {
        if (!finished_) {
            if (writer_) (void)writer_->Close();
            if (stream_) (void)stream_->Close();
            std::error_code ec;
            fs::remove(temp_, ec);
        }
    }
    // `activity`: ActivityText of the batch's recordings; empty without a
    // Voice Activity.
    void Write(const std::shared_ptr<arrow::RecordBatch>& batch, const std::string& checksum, const std::string& activity) {
        const auto status = writer_->WriteRecordBatch(
            *batch, activity.empty() ? Metadata({"checksum"}, {checksum})
                                     : Metadata({"checksum", "activity"}, {checksum, activity}));
        if (!status.ok()) throw std::runtime_error("cannot write " + PathText(temp_) + " (disk full?): " + status.ToString());
    }
    // Close before publishing. A competing writer may have finished first.
    // Its file must pass the same key and integrity checks as ours.
    bool Finish(const fs::path& path, bool repair) {
        auto status = writer_->Close();
        if (status.ok()) status = stream_->Close();
        if (!status.ok()) throw std::runtime_error("cannot write " + PathText(temp_) + " (disk full?): " + status.ToString());
        writer_.reset();
        stream_.reset();
        std::error_code ec;
#ifdef _WIN32
        // Two cold writers must not replace one another's just-published
        // file while the first reader is mapping it. Only a known bad set
        // needs replacement.
        if (!MoveFileExW(temp_.c_str(), path.c_str(), repair ? MOVEFILE_REPLACE_EXISTING : 0))
            ec = std::error_code(static_cast<int>(GetLastError()), std::system_category());
#else
        (void)repair;
        fs::rename(temp_, path, ec);
#endif
        if (!ec) {
            finished_ = true;
            return true;
        }
        std::error_code inspect;
        if (!fs::is_regular_file(path, inspect))
            throw std::runtime_error("cannot publish " + PathText(path) + ": " + ec.message());
        return false;  // destructor removes this writer's staging file
    }

private:
    fs::path temp_;
    std::shared_ptr<arrow::io::FileOutputStream> stream_;
    std::shared_ptr<arrow::ipc::RecordBatchWriter> writer_;
    bool finished_ = false;
};

std::shared_ptr<arrow::RecordBatch> MakeBatch(const std::shared_ptr<arrow::Schema>& schema, std::vector<int64_t> ids,
                                              std::vector<int32_t> lengths, std::vector<float> values,
                                              const std::vector<int32_t>& offsets, size_t fixed) {
    const auto n = static_cast<int64_t>(ids.size());
    auto id_array = std::make_shared<arrow::Int64Array>(n, arrow::Buffer::FromVector(std::move(ids)));
    auto length_array = std::make_shared<arrow::Int32Array>(n, arrow::Buffer::FromVector(std::move(lengths)));
    const auto count = static_cast<int64_t>(values.size());
    auto child = std::make_shared<arrow::FloatArray>(count, arrow::Buffer::FromVector(std::move(values)));
    std::shared_ptr<arrow::Array> list;
    if (fixed > 0) {
        list = std::make_shared<arrow::FixedSizeListArray>(schema->field(2)->type(), n, child);
    } else {
        auto offset_buffer = arrow::Buffer::FromVector(std::vector<int32_t>(offsets));
        list = std::make_shared<arrow::ListArray>(schema->field(2)->type(), n, offset_buffer, child);
    }
    return arrow::RecordBatch::Make(schema, n, {id_array, length_array, list});
}

// The clips without their silence: `waves` (samples, clips) at the rate, each
// clip's `own` samples in and what is left of them out, `counted` told of both.
// A clip with nothing above its background stays as it is: taking its row out
// would change the split.
af::array WithoutSilence(const af::array& waves, std::vector<int32_t>& own, int sample_rate,
                         const AudioVoiceActivity& activity, PreparedAudioActivity& counted) {
    const auto clips = static_cast<dim_t>(own.size());
    const audio::AudioFeatureSpec frames = AudioActivityFrames(sample_rate);
    const af::array lengths(clips, own.data());
    af::array kept;
    const af::array trimmed = audio::TrimSilence(waves, lengths, audio::VoiceActivity(waves, lengths, frames, activity.spec),
                                                 frames, activity.trim, kept);
    const af::array nothing = af::tile(af::moddims(kept, 1, clips) < 1, static_cast<unsigned>(waves.dims(0)));
    af::array out = af::select(nothing, waves, trimmed);
    out.eval();
    std::vector<int32_t> left(own.size());
    MaterializeArrayFireToHost(kept.as(s32), left.data(), ArrayFireHostSyncCategory::OutputMaterialization,
                               "PrepareAudioSet", "arrayfire_one_value_per_clip", "prepared_audio_set_write",
                               "the samples a Voice Activity leaves of each recording of a chunk");
    for (size_t c = 0; c < own.size(); ++c) {
        counted.recorded += own[c];
        if (left[c] < 1) ++counted.kept_whole;
        else own[c] = left[c];
        counted.kept += own[c];
        counted.shortest = counted.shortest == 0 ? own[c] : std::min<int64_t>(counted.shortest, own[c]);
        counted.longest = std::max<int64_t>(counted.longest, own[c]);
    }
    return out;
}

// The usable rows of the manifest in chunks of at most `clips_for(longest)`
// recordings, the longest being the chunk's longest recording.
std::vector<std::vector<size_t>> Chunks(const std::vector<size_t>& rows, const std::function<int64_t(size_t)>& samples_of,
                                        const std::function<size_t(int64_t)>& clips_for) {
    std::vector<std::vector<size_t>> chunks;
    std::vector<size_t> chunk;
    int64_t longest = 0;
    for (const size_t row : rows) {
        const int64_t samples = std::max<int64_t>(1, samples_of(row));
        const int64_t wider = std::max(longest, samples);
        if (!chunk.empty() && chunk.size() + 1 > clips_for(wider)) {
            chunks.push_back(std::move(chunk));
            chunk.clear();
            longest = 0;
        }
        chunk.push_back(row);
        longest = std::max(longest, samples);
    }
    if (!chunk.empty()) chunks.push_back(std::move(chunk));
    return chunks;
}

}  // namespace

PreparedAudioResult PrepareAudioSet(const DataRegistry::AudioDatasetEntry& entry, const PreparedAudioSpec& spec,
                                    int threads, const PreparedAudioProgress& progress) {
    PreparedAudioResult result;
    if (!entry.manifest) {
        result.error = "the recordings were not loaded";
        return result;
    }
    const AudioManifest& manifest = *entry.manifest;
    const bool features = spec.kind == PreparedAudioKind::Features;
    const std::string device = PreparedAudioDeviceId();
    const std::string key = PreparedAudioSetKey(entry, spec, device);
    const fs::path path = PreparedAudioSetPath(key);
    std::error_code ec;
    const bool repair = fs::exists(path, ec);
    if (repair) {
        std::string why;
        if (auto set = PreparedAudioSet::Open(path, key, manifest.rows.size(), &why)) {
            fs::last_write_time(path, fs::file_time_type::clock::now(), ec);  // recently used
            KeepAnswer(manifest.fingerprint, spec, *set);
            result.set = std::move(set);
            result.from_cache = true;
            return result;
        }
        spdlog::warn("Prepared audio: {}; preparing again", why);
    }

    const auto started = std::chrono::steady_clock::now();
    const std::vector<size_t> rows = manifest.UsableRows();
    const int rate = spec.sample_rate;
    AudioPreprocessingConfig node = spec.features;
    node.clip_mode = spec.clip_mode;
    size_t bins = 1, fixed_frames = 0;
    int64_t minimum = 1;
    if (features) {
        const AudioFeatureShape shape = AudioFeatureShapeOf(node, rate, spec.clip_mode == AudioClipMode::Whole
                                                                            ? AudioSetClipSamples(entry)
                                                                            : spec.clip_samples);
        if (!shape.error.empty()) {
            result.error = "the recordings give no features: " + shape.error;
            return result;
        }
        bins = shape.bins;
        if (spec.clip_mode != AudioClipMode::Whole) fixed_frames = shape.frames;
        minimum = AudioFeatureLeastSamples(node, rate);
    }
    const std::optional<AudioVoiceActivity>& activity = spec.features.voice_activity;
    if (activity) {
        const audio::AudioFeatureSpec frames = AudioActivityFrames(rate);
        if (const std::string wrong = audio::ValidateVoiceActivity(activity->spec, frames); !wrong.empty()) {
            result.error = "the silence cannot be found: " + wrong;
            return result;
        }
    }
    const size_t fixed = fixed_frames * bins;
    // Whether a recording is read from its start to its end: silence is judged
    // against all of it, and the clip is then cut from what is left.
    const bool read_whole = !features || spec.clip_mode == AudioClipMode::Whole || activity;
    const auto item = arrow::field("item", arrow::float32(), false);
    const auto schema = arrow::schema(
        {arrow::field("row_id", arrow::int64(), false), arrow::field("length", arrow::int32(), false),
         arrow::field(features ? "features" : "waveform",
                      fixed > 0 ? arrow::fixed_size_list(item, static_cast<int32_t>(fixed)) : arrow::list(item), false)},
        Metadata({"format", "key", "kind", "bins", "fixed_frames", "rows", "device", "sample_rate", "clip", "settings",
                  "voice_activity"},
                 {kFormat, key, PreparedAudioKindWord(spec.kind), std::to_string(bins), std::to_string(fixed_frames),
                  std::to_string(rows.size()), device, std::to_string(rate), AudioClipModeWord(spec.clip_mode),
                  features ? FeatureText(node) : std::string("waveform"),
                  activity ? VoiceActivityText(*activity, rate) : std::string()}));

    // The samples each recording gives a chunk: its window (Head, Centre) or
    // all of it at the rate.
    const auto window_of = [&](size_t row) {
        const int64_t total = RecordingSamples(manifest.rows[row], rate);
        if (read_whole) return AudioClipWindow{0, total};
        return AudioClipWindowOf(spec.clip_mode, total, spec.clip_samples, false, 0, static_cast<int64_t>(row));
    };
    // Each chunk's working memory within the device's data budget (on the
    // CPU, a quarter of the data budget).
    uint64_t budget = ResidentDataBudgetBytes();
    if (budget == 0) budget = kUnknownDeviceChunkBytes;
    const auto chunks = Chunks(rows, [&](size_t row) { return window_of(row).samples; },
                               [&](int64_t longest) { return PreparedAudioChunkClips(longest, spec, budget); });
    WorkerPool decoders(threads > 0 ? threads : static_cast<int>(std::max(1u, std::thread::hardware_concurrency())));
    size_t part_clips = 0;  // the chunk being prepared, for an out-of-memory message
    try {
        SetWriter writer(path, schema);
        size_t done = 0;
        for (const auto& chunk : chunks) {
            const size_t n = chunk.size();
            part_clips = n;
            std::vector<AudioData> clips(n);
            std::vector<int64_t> skips(n, 0);
            decoders.Run(n, [&](size_t i) {
                const AudioManifestRow& recording = manifest.rows[chunk[i]];
                const AudioClipWindow window = window_of(chunk[i]);
                // The window's samples as the whole recording resampled holds
                // them (a waveform set's), decoding only what decides them.
                clips[i] = ReadClipWindow(entry.folder_path / PathFromText(recording.path), recording.sample_rate,
                                          window.first, read_whole ? 0 : window.samples, rate, skips[i]);
                // The manifest decoded it whole, so the file changed or went since.
                if (!clips[i].valid)
                    throw std::runtime_error("the recording '" + recording.path + "' can no longer be read: " +
                                             clips[i].error_message);
            });
            result.decoded += n;

            // Each clip's own samples at the rate; the chunk is the length cap
            // long, or as long as its longest clip.
            std::vector<int32_t> own(n);
            int64_t samples = !read_whole ? spec.clip_samples
                              : activity  ? std::max(minimum, MinimumClipSamples(AudioActivityFrames(rate)))
                                          : minimum;
            for (size_t i = 0; i < n; ++i) {
                const int64_t length =
                    audio::ResampledLength(static_cast<int64_t>(clips[i].samples.size()), clips[i].sample_rate, rate) -
                    skips[i];
                if (read_whole) samples = std::max(samples, length);
                own[i] = Int32Of(length, "the recording '" + manifest.rows[chunk[i]].path + "'");
            }
            for (auto& length : own) length = static_cast<int32_t>(std::min<int64_t>(length, samples));

            std::vector<int64_t> ids(chunk.begin(), chunk.end());
            std::vector<int32_t> lengths, offsets{0};
            std::vector<float> values;
            PreparedAudioActivity counted;
            const bool at_rate = std::all_of(clips.begin(), clips.end(), [&](const AudioData& c) { return c.sample_rate == rate; });
            if (!features && at_rate && !activity) {
                // Nothing to compute: the decoded samples as they are.
                for (size_t i = 0; i < n; ++i) {
                    values.insert(values.end(), clips[i].samples.begin(), clips[i].samples.begin() + own[i]);
                    offsets.push_back(Int32Of(static_cast<int64_t>(values.size()), "a part of the prepared audio set"));
                }
                lengths = own;
            } else {
                WaveformBatch waves = MakeWaveformBatch(kUploader, clips, ids, rate, samples, skips);
                if (activity) {
                    af::array left = WithoutSilence(af::moddims(waves.waveform.GetRowMajorFlatArray(),
                                                                static_cast<dim_t>(samples), static_cast<dim_t>(n)),
                                                    own, rate, *activity, counted);
                    if (features) {
                        // The clips, cut from what is left as from recordings
                        // made without the silence.
                        const bool whole = spec.clip_mode == AudioClipMode::Whole;
                        std::vector<int64_t> first(n);
                        int64_t longest = whole ? minimum : spec.clip_samples;
                        for (size_t i = 0; i < n; ++i) {
                            const AudioClipWindow window = AudioClipWindowOf(spec.clip_mode, own[i], spec.clip_samples, false, 0,
                                                                             static_cast<int64_t>(chunk[i]));
                            first[i] = static_cast<int64_t>(i) * samples + window.first;
                            own[i] = static_cast<int32_t>(window.samples);
                            if (whole) longest = std::max(longest, window.samples);
                        }
                        left = GatherPreparedRows(af::flat(left), first, own, longest, 1);
                        samples = longest;
                    }
                    waves.waveform = Tensor::FromRowMajorFlatArray(af::flat(left), {n, static_cast<size_t>(samples)});
                }
                af::array computed;
                std::vector<int32_t> frames;
                if (features) {
                    computed = ComputeAudioFeatures(waves.waveform, own, rate, node, frames);
                } else {
                    // (1, samples, clips): one value a frame, as features are (bins, frames, clips).
                    computed = af::moddims(waves.waveform.GetRowMajorFlatArray(), 1, static_cast<dim_t>(samples),
                                           static_cast<dim_t>(n));
                    frames = own;
                }
                const auto per_clip = static_cast<size_t>(computed.dims(0) * computed.dims(1));
                std::vector<float> host(per_clip * n);
                MaterializeArrayFireToHost(computed.as(f32), host.data(), ArrayFireHostSyncCategory::OutputMaterialization,
                                           "PrepareAudioSet", "arrayfire_column_major_clips",
                                           "prepared_audio_set_write", "a chunk of the prepared audio set, written to its file");
                if (fixed > 0) {
                    if (per_clip != fixed)
                        throw std::runtime_error("the features of a chunk are " + std::to_string(per_clip) +
                                                 " values a clip, not the " + std::to_string(fixed) + " of its shape");
                    values = std::move(host);
                } else {
                    for (size_t i = 0; i < n; ++i) {
                        const auto own_values = static_cast<size_t>(frames[i]) * bins;
                        values.insert(values.end(), host.begin() + static_cast<std::ptrdiff_t>(i * per_clip),
                                      host.begin() + static_cast<std::ptrdiff_t>(i * per_clip + own_values));
                        offsets.push_back(Int32Of(static_cast<int64_t>(values.size()), "a part of the prepared audio set"));
                    }
                }
                lengths = frames;
            }
            const std::string checksum = RowsChecksum(ids.data(), lengths.data(), values.data(), n, values.size());
            writer.Write(MakeBatch(schema, std::move(ids), std::move(lengths), std::move(values), offsets, fixed), checksum,
                         activity ? ActivityText(counted) : std::string());
            BoundKeptDeviceMemory();  // a chunk is as long as its longest recording: a new size nearly every time
            done += n;
            if (progress && !progress(done, rows.size())) {
                result.error = "stopped";
                return result;  // the writer removes its temporary file
            }
        }
        if (!writer.Finish(path, repair))
            spdlog::info("Prepared audio: checking the file already published at {}", PathText(path));
    } catch (af::exception& e) {  // err() is not const
        result.error = e.err() == AF_ERR_NO_MEM
                           ? "the device (" + device + ") ran out of memory preparing " + std::to_string(part_clips) +
                                 " recordings at a time; free memory on it (close other programs that use it) or train on "
                                 "another device"
                           : std::string(e.what());
        return result;
    } catch (const std::bad_alloc&) {
        result.error = "this computer ran out of memory preparing " + std::to_string(part_clips) +
                       " recordings at a time; close other programs or lower the data budget in Preferences";
        return result;
    } catch (const std::exception& e) {
        result.error = e.what();
        return result;
    }
    std::string why;
    result.set = PreparedAudioSet::Open(path, key, manifest.rows.size(), &why);
    if (!result.set) {
        result.error = "the prepared audio set just written cannot be read: " + why;
        return result;
    }
    KeepAnswer(manifest.fingerprint, spec, *result.set);
    result.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    PruneAudioCache(path.parent_path());
    spdlog::info("Prepared audio: {} recordings ({}) in {:.1f} s on {}, {:.1f} MB -> {}", rows.size(),
                 features ? std::string(AudioFeatureName(node.feature_type)) + " features" : std::string("whole waveforms"),
                 result.seconds, device, static_cast<double>(fs::file_size(path, ec)) / 1048576.0, PathText(path));
    return result;
}

}  // namespace cyxwiz
