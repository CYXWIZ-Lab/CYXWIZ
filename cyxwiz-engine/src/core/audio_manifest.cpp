#include "audio_manifest.h"

#include "audio_clip_list.h"
#include "datasets/class_order.h"
#include "paired_speech_text.h"
#include "path_text.h"
#include "prepared_audio_set.h"
#include "project_cache_dir.h"
#include "sha256_digest.h"
#include "worker_pool.h"

#include <cyxwiz/audio_dsp.h>
#include <cyxwiz/audio_processing.h>

#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <fstream>
#include <map>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <thread>
#include <utility>

namespace cyxwiz {

namespace {

namespace fs = std::filesystem;
using json = nlohmann::json;

constexpr const char* kFormat = "audio_manifest_v1";
constexpr const char* kExtension = ".cyxaudio";

AudioManifestRow RowOf(const AudioClip& clip) {
    AudioManifestRow row;
    row.path = clip.name;
    row.label = clip.label;
    row.bytes = clip.bytes;
    row.modified = clip.modified;
    row.unusable = clip.unusable;
    row.text = clip.text;
    row.speaker = clip.speaker;
    row.durations = clip.durations;
    row.line = clip.line;
    return row;
}

std::string Fingerprint(const AudioClipList& list) {
    std::string text = std::string(kFormat) + '\n';
    for (const auto& name : list.class_names) text += "class|" + name + '\n';
    for (const auto& clip : list.clips)
        text += clip.name + '|' + std::to_string(clip.label) + '|' + std::to_string(clip.bytes) + '|' +
                std::to_string(clip.modified) + '|' + clip.unusable + '\n';
    // A group column adds its name and each row's cell; a set without one
    // keeps the text, so the fingerprint, kept checks and prepared sets it had.
    if (!list.group_column.empty()) {
        text += "group_column|" + list.group_column + '\n';
        for (const auto& clip : list.clips) text += "group|" + clip.name + '|' + clip.group + '\n';
    }
    // Paired speech: each row's cells, each with its length (a transcript can
    // hold the separator). Other sets never have these lines.
    if (list.paired) {
        text += "paired\n";
        const auto cell = [](const std::string& value) { return std::to_string(value.size()) + ':' + value; };
        for (const auto& clip : list.clips)
            text += "pair|" + cell(clip.name) + '|' + cell(clip.text) + '|' + cell(clip.speaker) + '|' +
                    SpeechDurationsText(clip.durations) + '\n';
    }
    Sha256Hasher hasher;
    std::string digest, error;
    if (!hasher.Update(text, error) || !hasher.Finish(digest, error))
        throw std::runtime_error("the audio manifest's fingerprint cannot be computed: " + error);
    return digest;
}

fs::path ManifestPath(const std::string& fingerprint) {
    return ProjectCacheDir("audio") / (fingerprint + kExtension);
}

// The decode facts an earlier Apply kept for these rows; false when there are
// none (or not a whole file of them).
bool ReadKept(const std::string& fingerprint, std::vector<AudioManifestRow>& rows) {
    std::ifstream in(ManifestPath(fingerprint), std::ios::binary);
    if (!in) return false;
    try {
        const json kept = json::parse(in);
        if (kept.at("format") != kFormat || kept.at("fingerprint") != fingerprint || kept.at("rows").size() != rows.size())
            return false;
        std::vector<AudioManifestRow> read = rows;
        for (size_t i = 0; i < rows.size(); ++i) {
            const json& row = kept.at("rows").at(i);
            row.at(0).get_to(read[i].sample_rate);
            row.at(1).get_to(read[i].channels);
            row.at(2).get_to(read[i].frames);
            row.at(3).get_to(read[i].rms);
            row.at(4).get_to(read[i].unusable);
        }
        rows = std::move(read);
        return true;
    } catch (const std::exception& e) {
        spdlog::warn("Audio manifest {} cannot be read ({}); the recordings are checked again",
                     PathText(ManifestPath(fingerprint)), e.what());
        return false;
    }
}

void Keep(const std::string& fingerprint, const std::vector<AudioManifestRow>& rows) {
    json kept = {{"format", kFormat}, {"fingerprint", fingerprint}, {"rows", json::array()}};
    for (const auto& row : rows)
        kept["rows"].push_back({row.sample_rate, row.channels, row.frames, row.rms, row.unusable});
    const fs::path path = ManifestPath(fingerprint);
    try {
        fs::create_directories(path.parent_path());
        fs::path temporary = path;
        temporary += ".tmp." + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
        {
            std::ofstream out(temporary, std::ios::binary);
            out << kept.dump();
            if (!out.flush()) throw std::runtime_error("the file cannot be written");
        }
        fs::rename(temporary, path);
    } catch (const std::exception& e) {
        // The manifest in memory is whole; only the next Apply decodes again.
        spdlog::warn("Audio manifest {} was not kept: {}", PathText(path), e.what());
        return;
    }
    PruneAudioCache();
}

// Decodes every listed file once (a file several rows name, once) and fills
// what each holds.
void CheckFiles(const AudioClipList& list, std::vector<AudioManifestRow>& rows, const AudioManifestProgress& progress) {
    std::map<std::string, std::vector<size_t>> rows_of;  // file -> its rows
    for (size_t i = 0; i < rows.size(); ++i)
        if (rows[i].Usable()) rows_of[rows[i].path].push_back(i);
    std::vector<const std::vector<size_t>*> files;
    files.reserve(rows_of.size());
    for (const auto& [name, indices] : rows_of) files.push_back(&indices);

    std::atomic<bool> stopped{false};
    std::mutex progress_mutex;
    size_t done = 0;
    WorkerPool pool(static_cast<int>(std::max(1u, std::thread::hardware_concurrency())));
    pool.Run(files.size(), [&](size_t i) {
        if (stopped) return;
        const AudioFileFacts facts = AudioProcessing::CheckAudio(list.clips[files[i]->front()].path);
        for (const size_t r : *files[i]) {
            rows[r].sample_rate = facts.sample_rate;
            rows[r].channels = facts.channels;
            rows[r].frames = facts.frames;
            rows[r].rms = facts.rms;
            rows[r].unusable = facts.error_message;
        }
        const std::lock_guard<std::mutex> lock(progress_mutex);
        ++done;
        if (progress && (done % 32 == 0 || done == files.size()) && !progress(done, files.size())) stopped = true;
    });
    if (stopped) throw std::runtime_error("stopped");
}

}  // namespace

std::vector<size_t> AudioManifest::UsableRows() const {
    std::vector<size_t> usable;
    for (size_t i = 0; i < rows.size(); ++i)
        if (rows[i].Usable()) usable.push_back(i);
    return usable;
}

std::vector<int64_t> AudioManifest::Groups() const {
    if (group_column.empty()) return {};
    std::vector<int64_t> groups;
    groups.reserve(rows.size());
    for (const auto& row : rows) groups.push_back(row.group);
    return groups;
}

std::vector<int> AudioManifest::Labels() const {
    std::vector<int> labels;
    labels.reserve(rows.size());
    for (const auto& row : rows) labels.push_back(row.label);
    return labels;
}

void LoadAudioManifest(DataRegistry::AudioDatasetEntry& entry, const AudioManifestProgress& progress) {
    const auto started = std::chrono::steady_clock::now();
    AudioClipList list = ListAudioClips(entry);
    auto manifest = std::make_shared<AudioManifest>();
    manifest->fingerprint = Fingerprint(list);
    manifest->rows.reserve(list.clips.size());
    for (const auto& clip : list.clips) manifest->rows.push_back(RowOf(clip));
    const bool kept = ReadKept(manifest->fingerprint, manifest->rows);
    if (!kept) {
        CheckFiles(list, manifest->rows, progress);
        Keep(manifest->fingerprint, manifest->rows);
    }
    manifest->class_names = std::move(list.class_names);
    manifest->paired = list.paired;
    if (!list.group_column.empty()) {
        // Numbered by name, not by row: the same CSV in another row order
        // splits alike (AssignGroupedSplitPartitions).
        manifest->group_column = list.group_column;
        for (const auto& clip : list.clips)
            if (!clip.group.empty()) manifest->group_names.push_back(clip.group);
        auto& names = manifest->group_names;
        std::sort(names.begin(), names.end());
        names.erase(std::unique(names.begin(), names.end()), names.end());
        SortClassNames(names);
        std::map<std::string, int> index_of;
        for (size_t g = 0; g < names.size(); ++g) index_of[names[g]] = static_cast<int>(g);
        for (size_t i = 0; i < list.clips.size(); ++i)
            if (!list.clips[i].group.empty()) manifest->rows[i].group = index_of.at(list.clips[i].group);
    }

    // Not a fact of the file but of the sample rate asked for.
    for (auto& row : manifest->rows)
        if (row.Usable()) row.unusable = audio::ValidateResample(row.sample_rate, entry.target_sr);

    const size_t usable = manifest->UsableRows().size();
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    spdlog::info("Audio '{}': {} of {} recordings usable, {} classes, {} in {:.1f} s", PathText(entry.folder_path), usable,
                 manifest->rows.size(), manifest->class_names.size(),
                 kept ? "checked before (cache/audio)" : "each decoded once", seconds);
    for (const auto& row : manifest->rows)
        if (!row.Usable()) spdlog::debug("Audio: '{}' is left out: {}", row.path, row.unusable);
    if (usable == 0)
        throw std::runtime_error("none of the " + std::to_string(manifest->rows.size()) +
                                 " recordings can be used, the first because: " + manifest->rows.front().unusable);
    entry.num_samples = usable;
    entry.num_classes = manifest->class_names.size();
    entry.class_names = manifest->class_names;
    entry.manifest = std::move(manifest);
}

std::string AudioManifestChange(const DataRegistry::AudioDatasetEntry& entry) {
    if (!entry.manifest) return "the recordings were not loaded";
    AudioClipList now;
    try {
        now = ListAudioClips(entry);
    } catch (const std::exception& e) {
        return e.what();
    }
    const AudioManifest& was = *entry.manifest;
    if (Fingerprint(now) == was.fingerprint) return {};

    for (const auto& name : now.class_names)
        if (std::find(was.class_names.begin(), was.class_names.end(), name) == was.class_names.end())
            return "the class '" + name + "' was added";
    for (const auto& name : was.class_names)
        if (std::find(now.class_names.begin(), now.class_names.end(), name) == now.class_names.end())
            return "the class '" + name + "' was removed";
    // Each file's first row: a later one is "listed again" and holds no facts.
    std::map<std::string, const AudioManifestRow*> before;
    for (const auto& row : was.rows) before.emplace(row.path, &row);
    std::map<std::string, const AudioClip*> after;
    for (const auto& clip : now.clips) {
        if (!after.emplace(clip.name, &clip).second) continue;
        const auto it = before.find(clip.name);
        if (it == before.end()) return "'" + clip.name + "' was added";
        if (it->second->bytes != clip.bytes || it->second->modified != clip.modified)
            return "'" + clip.name + "' was changed (its size or write time is another)";
        if (it->second->label != clip.label) return "'" + clip.name + "' has another label";
        const int group = it->second->group;
        const std::string was_group =
            group >= 0 && static_cast<size_t>(group) < was.group_names.size() ? was.group_names[group] : std::string();
        if (was_group != clip.group)
            return "'" + clip.name + "' has another " + (now.group_column.empty() ? "group" : now.group_column);
        if (it->second->text != clip.text) return "'" + clip.name + "' has another text";
        if (it->second->speaker != clip.speaker) return "'" + clip.name + "' has another speaker";
        if (it->second->durations != clip.durations) return "'" + clip.name + "' has other durations";
    }
    for (const auto& row : was.rows)
        if (!after.count(row.path)) return "'" + row.path + "' was removed";
    return was.paired ? "the rows of the paired speech file changed" : "the rows of the labels CSV changed";
}

}  // namespace cyxwiz
