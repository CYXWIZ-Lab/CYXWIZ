#include "sound_feature_stats.h"

#include "audio_clip_policy.h"
#include "audio_manifest.h"
#include "path_text.h"
#include "prepared_audio_reader.h"
#include "prepared_audio_set.h"
#include "project_cache_dir.h"
#include "role_transform.h"

#include <arrow/api.h>
#include <arrow/io/api.h>
#include <arrow/ipc/api.h>
#include <arrow/util/key_value_metadata.h>

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <utility>

namespace cyxwiz {

namespace fs = std::filesystem;

namespace {

constexpr int kBatch = 64;

// The schema metadata of a prepared set's file; null when it is none.
std::shared_ptr<const arrow::KeyValueMetadata> MetadataOf(const fs::path& path) {
    const auto file = arrow::io::ReadableFile::Open(PathText(path));
    if (!file.ok()) return nullptr;
    const auto reader = arrow::ipc::RecordBatchFileReader::Open(*file);
    if (!reader.ok()) return nullptr;
    auto metadata = (*reader)->schema()->metadata();
    if (!metadata || metadata->Get("key").ValueOr("") != PathText(path.stem())) return nullptr;
    return metadata;
}

// "n_mels=40" in a list of settings; "" when it has none.
std::string Setting(const std::string& settings, const std::string& name) {
    const std::string text = " " + settings + " ";
    const size_t at = text.find(" " + name + "=");
    if (at == std::string::npos) return {};
    const size_t from = at + name.size() + 2;
    return text.substr(from, text.find(' ', from) - from);
}

}  // namespace

SoundFeatureStats MeasureSoundFeatures(const DataRegistry::AudioDatasetEntry& entry, const AudioPreprocessingConfig& features,
                                       const SampleSplitSettings& split, const std::function<void()>& measuring,
                                       const std::function<bool()>& stopped) {
    return MeasureFeaturesOn(
        entry, features, [&] { return SplitSamples(entry.manifest->UsableRows(), entry.manifest->Labels(), split, entry.manifest->Groups()).train; },
        measuring, stopped);
}

SoundFeatureStats MeasureFeaturesOn(const DataRegistry::AudioDatasetEntry& entry, const AudioPreprocessingConfig& features,
                                    const std::function<std::vector<size_t>()>& train, const std::function<void()>& measuring,
                                    const std::function<bool()>& stopped) {
    SoundFeatureStats stats;
    if (!entry.manifest) {
        stats.error = "The recordings are not loaded: select Apply on the Data Input.";
        return stats;
    }
    try {
        const std::vector<size_t> rows = train();
        stats.usable = entry.manifest->UsableRows().size();
        stats.measured_on = rows.size();
        PreparedAudioReader reader(entry, features, kBatch, "Profile");
        RoleTransform transform;
        transform.normalize = true;
        transform.statistics = "per_bin";
        reader.SetNormalize(transform);
        reader.PrepareData(stopped);
        if (measuring) measuring();
        reader.PrepareFittedSteps({}, true, rows, stopped);
        const AudioBinStatistics& bins = reader.BinStatistics().value();
        stats.mean = bins.mean;
        stats.std_dev = bins.std;
        stats.frames = static_cast<int64_t>(bins.frames);
    } catch (const std::exception& e) {
        if (!stopped || !stopped()) stats.error = std::string("The features could not be measured: ") + e.what() + ".";
    }
    return stats;
}

std::string PreparedAudioKeyInUse(const DataRegistry::AudioDatasetEntry& entry, AudioPreprocessingConfig features) {
    if (!entry.manifest) return {};
    PreparedAudioSpec spec;
    spec.sample_rate = entry.target_sr;
    spec.clip_mode = entry.clip_mode;
    spec.clip_samples = AudioSetClipSamples(entry);
    features.clip_mode = entry.clip_mode;
    spec.kind = PreparedAudioKindFor(entry.clip_mode, features);
    spec.features = std::move(features);
    return PreparedAudioSetKey(entry, spec, PreparedAudioDeviceId());
}

std::vector<sound_profile::PreparedSet> ListPreparedAudioSets(const DataRegistry::AudioDatasetEntry& entry,
                                                              const std::string& in_use) {
    std::vector<std::pair<fs::file_time_type, sound_profile::PreparedSet>> found;
    if (!entry.manifest) return {};
    const std::string recordings = std::to_string(entry.manifest->UsableRows().size());
    std::error_code ec;
    for (fs::directory_iterator it(ProjectCacheDir("audio"), ec), end; !ec && it != end; it.increment(ec)) {
        std::error_code file_error;
        if (it->path().extension() != ".arrow" || !it->is_regular_file(file_error)) continue;
        const auto metadata = MetadataOf(it->path());
        if (!metadata || metadata->Get("rows").ValueOr("") != recordings) continue;
        sound_profile::PreparedSet set;
        set.settings = PreparedSettingsLine(metadata->Get("settings").ValueOr(""));
        set.clip = metadata->Get("clip").ValueOr("");
        if (!metadata->Get("voice_activity").ValueOr("").empty()) set.settings += ", without its silence";
        if (!metadata->Get("level").ValueOr("").empty()) set.settings += ", brought to one level";
        set.sample_rate = std::atoi(metadata->Get("sample_rate").ValueOr("0").c_str());
        set.device = metadata->Get("device").ValueOr("");
        if (const size_t colon = set.device.find(':'); colon != std::string::npos) set.device.erase(0, colon + 1);
        set.in_use = !in_use.empty() && PathText(it->path().stem()) == in_use;
        const auto bytes = it->file_size(file_error);
        set.bytes = file_error ? 0 : static_cast<uint64_t>(bytes);
        found.emplace_back(it->last_write_time(file_error), std::move(set));
    }
    std::stable_sort(found.begin(), found.end(), [](const auto& a, const auto& b) {
        return std::pair(a.second.in_use, a.first) > std::pair(b.second.in_use, b.first);
    });
    std::vector<sound_profile::PreparedSet> sets;
    sets.reserve(found.size());
    for (auto& [time, set] : found) sets.push_back(std::move(set));
    return sets;
}

std::string AudioFeatureTitle(const std::string& name) {
    std::string title;
    for (size_t i = 0; i < name.size(); ++i) {
        const auto lower = [](char c) { return c >= 'a' && c <= 'z'; };
        if (i > 0 && !lower(name[i]) && lower(name[i - 1])) title += ' ';
        title += name[i];
    }
    return title;
}

std::string PreparedSettingsLine(const std::string& settings) {
    if (settings == "waveform") return "the sound itself";
    const std::string feature = Setting(settings, "feature");
    if (feature.empty()) return settings;
    std::string line = AudioFeatureTitle(feature);
    if (const std::string n = Setting(settings, "n_fft"); !n.empty()) line += ", n_fft " + n;
    if (const std::string n = Setting(settings, "hop"); !n.empty()) line += ", hop " + n;
    if (feature == "MFCC") line += ", " + Setting(settings, "n_mfcc") + " coefficients";
    else if (const std::string n = Setting(settings, "n_mels"); !n.empty() && feature != "Spectrogram") line += ", " + n + " bands";
    if (const std::string deltas = Setting(settings, "deltas"); !deltas.empty()) line += ", with deltas";
    return line;
}

}  // namespace cyxwiz
