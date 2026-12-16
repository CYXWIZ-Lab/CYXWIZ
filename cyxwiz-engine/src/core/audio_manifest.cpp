#include "audio_manifest.h"

#include "audio_clip_list.h"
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
#include <functional>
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
    return row;
}

std::string Fingerprint(const AudioClipList& list) {
    Sha256Hasher hasher;
    std::string digest, error;
    std::string text = std::string(kFormat) + '\n';
    auto flush = [&] {
        if (!hasher.Update(text, error))
            throw std::runtime_error("the audio manifest's fingerprint cannot be computed: " + error);
        text.clear();
    };
    for (const auto& name : list.class_names) {
        text += "class|" + name + '\n';
        if (text.size() >= 65536) flush();
    }
    for (const auto& clip : list.clips) {
        text += clip.name;
        text += '|' + std::to_string(clip.label) + '|' + std::to_string(clip.bytes) + '|' +
                std::to_string(clip.modified) + '|' + clip.unusable + '\n';
        if (text.size() >= 65536) flush();
    }
    if (!text.empty()) flush();
    if (!hasher.Finish(digest, error))
        throw std::runtime_error("the audio manifest's fingerprint cannot be computed: " + error);
    return digest;
}

// The decode facts an earlier Apply kept for these rows; false when there are
// none (or not a whole file of them).
bool ReadKept(const fs::path& path, const AudioClipList& list, AudioManifest& manifest) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    try {
        const json kept = json::parse(in);
        if (kept.at("format") != kFormat || kept.at("fingerprint") != manifest.fingerprint || kept.at("rows").size() != list.clips.size())
            return false;
        for (size_t i = 0; i < list.clips.size(); ++i) {
            auto& facts = manifest.rows.emplace_back(RowOf(list.clips[i]));
            const json& row = kept.at("rows").at(i);
            row.at(0).get_to(facts.sample_rate);
            row.at(1).get_to(facts.channels);
            row.at(2).get_to(facts.frames);
            row.at(3).get_to(facts.rms);
            row.at(4).get_to(facts.unusable);
        }
        return true;
    } catch (const std::exception& e) {
        manifest.rows.clear();  // discard partial facts before decoding from the listing
        spdlog::warn("Audio manifest {} cannot be read ({}); the recordings are checked again",
                     PathText(path), e.what());
        return false;
    }
}

void Keep(const fs::path& path, const AudioManifest& manifest) {
    json kept = {{"format", kFormat}, {"fingerprint", manifest.fingerprint}, {"rows", json::array()}};
    for (const auto& row : manifest.rows)
        kept["rows"].push_back({row.sample_rate, row.channels, row.frames, row.rms, row.unusable});
    const auto thread = std::hash<std::thread::id>{}(std::this_thread::get_id());
    const auto tick = std::chrono::steady_clock::now().time_since_epoch().count();
    const fs::path temporary = path.parent_path() / ("manifest.tmp." + std::to_string(thread) + "." + std::to_string(tick));
    try {
        fs::create_directories(path.parent_path());
        {
            std::ofstream out(temporary, std::ios::binary);
            out << kept;
            if (!out.flush()) throw std::runtime_error("the file cannot be written");
        }
        fs::rename(temporary, path);
    } catch (const std::exception& e) {
        std::error_code ignored;
        fs::remove(temporary, ignored);
        // The manifest in memory is whole; only the next Apply decodes again.
        spdlog::warn("Audio manifest {} was not kept: {}", PathText(path), e.what());
        return;
    }
    PruneAudioCache(path.parent_path());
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

std::vector<int> AudioManifest::Labels() const {
    std::vector<int> labels;
    labels.reserve(rows.size());
    for (const auto& row : rows) labels.push_back(row.label);
    return labels;
}

void LoadAudioManifest(DataRegistry::AudioDatasetEntry& entry, const AudioManifestProgress& progress) {
    const auto started = std::chrono::steady_clock::now();
    const fs::path folder = ProjectCacheDir("audio");
    AudioClipList list = ListAudioClips(entry);
    auto manifest = std::make_shared<AudioManifest>();
    manifest->fingerprint = Fingerprint(list);
    manifest->rows.reserve(list.clips.size());
    const fs::path path = folder / (manifest->fingerprint + kExtension);
    const bool kept = ReadKept(path, list, *manifest);
    if (!kept) {
        for (const auto& clip : list.clips) manifest->rows.push_back(RowOf(clip));
        CheckFiles(list, manifest->rows, progress);
        Keep(path, *manifest);
    }
    manifest->class_names = std::move(list.class_names);

    // Not a fact of the file but of the sample rate asked for.
    size_t usable = 0;
    for (auto& row : manifest->rows) {
        if (row.Usable()) row.unusable = audio::ValidateResample(row.sample_rate, entry.target_sr);
        if (row.Usable()) ++usable;
    }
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
    std::map<std::string, const AudioManifestRow*> before;
    for (const auto& row : was.rows) before[row.path] = &row;
    std::map<std::string, const AudioClip*> after;
    for (const auto& clip : now.clips) {
        after[clip.name] = &clip;
        const auto it = before.find(clip.name);
        if (it == before.end()) return "'" + clip.name + "' was added";
        if (it->second->bytes != clip.bytes || it->second->modified != clip.modified)
            return "'" + clip.name + "' was changed (its size or write time is another)";
        if (it->second->label != clip.label) return "'" + clip.name + "' has another label";
    }
    for (const auto& row : was.rows)
        if (!after.count(row.path)) return "'" + row.path + "' was removed";
    return "the rows of the labels CSV changed";
}

}  // namespace cyxwiz
