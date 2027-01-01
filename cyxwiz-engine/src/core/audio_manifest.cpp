#include "audio_manifest.h"

#include "algorithms/sequential_mono_reader.h"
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
    row.text = clip.text;
    row.speaker = clip.speaker;
    row.durations = clip.durations;
    row.line = clip.line;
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
    // A group column adds its name and each row's cell; a set without one
    // keeps the text, so the fingerprint, kept checks and prepared sets it had.
    if (!list.group_column.empty()) {
        text += "group_column|" + list.group_column + '\n';
        for (const auto& clip : list.clips) {
            text += "group|" + clip.name + '|' + clip.group + '\n';
            if (text.size() >= 65536) flush();
        }
    }
    // Paired speech: each row's cells, each with its length (a transcript can
    // hold the separator). Other sets never have these lines.
    if (list.paired) {
        text += "paired\n";
        const auto cell = [](const std::string& value) { return std::to_string(value.size()) + ':' + value; };
        for (const auto& clip : list.clips) {
            text += "pair|" + cell(clip.name) + '|' + cell(clip.text) + '|' + cell(clip.speaker) + '|' +
                    SpeechDurationsText(clip.durations) + '\n';
            if (text.size() >= 65536) flush();
        }
    }
    if (!text.empty()) flush();
    if (!hasher.Finish(digest, error))
        throw std::runtime_error("the audio manifest's fingerprint cannot be computed: " + error);
    return digest;
}

// The decode facts an earlier Apply kept for these rows; false when there are
// none (or not a whole file of them). A file that did not open then is left to
// be checked again: another program may have had it.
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
            if (facts.unusable.starts_with(audio::kNotOpened) && list.clips[i].unusable.empty()) facts.unusable.clear();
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

// Decodes every listed file that is not known yet once (a file several rows
// name, once) and fills what each holds. Whether one of them can be used.
bool CheckFiles(const AudioClipList& list, std::vector<AudioManifestRow>& rows, const AudioManifestProgress& progress,
                const AudioFileCheck& check) {
    std::map<std::string, std::vector<size_t>> rows_of;  // file -> its rows
    for (size_t i = 0; i < rows.size(); ++i)
        if (rows[i].Usable() && rows[i].frames == 0) rows_of[rows[i].path].push_back(i);
    if (rows_of.empty()) return false;
    std::vector<const std::vector<size_t>*> files;
    files.reserve(rows_of.size());
    for (const auto& [name, indices] : rows_of) files.push_back(&indices);

    std::atomic<bool> stopped{false};
    std::mutex progress_mutex;
    size_t done = 0;
    WorkerPool pool(static_cast<int>(std::max(1u, std::thread::hardware_concurrency())));
    pool.Run(files.size(), [&](size_t i) {
        if (stopped) return;
        const AudioClip& clip = list.clips[files[i]->front()];
        const AudioFileFacts facts = check ? check(clip.name, clip.path) : AudioProcessing::CheckAudio(clip.path);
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
    return std::any_of(files.begin(), files.end(), [&](const auto* of_file) { return rows[of_file->front()].Usable(); });
}

}  // namespace

int UsualRate(const AudioManifest& manifest) {
    std::map<int, size_t> files;
    for (const auto& row : manifest.rows)
        if (row.Usable()) ++files[row.sample_rate];
    int usual = 0;
    size_t most = 0;
    for (const auto& [rate, count] : files)
        if (count >= most) usual = rate, most = count;
    return usual;
}

void LoadAudioManifest(DataRegistry::AudioDatasetEntry& entry, const AudioManifestProgress& progress, const AudioFileCheck& check) {
    const auto started = std::chrono::steady_clock::now();
    const fs::path folder = ProjectCacheDir("audio");
    AudioClipList list = ListAudioClips(entry);
    auto manifest = std::make_shared<AudioManifest>();
    manifest->fingerprint = Fingerprint(list);
    manifest->rows.reserve(list.clips.size());
    const fs::path path = folder / (manifest->fingerprint + kExtension);
    const bool kept = ReadKept(path, list, *manifest);
    if (!kept)
        for (const auto& clip : list.clips) manifest->rows.push_back(RowOf(clip));
    bool learned = false;
    try {
        learned = CheckFiles(list, manifest->rows, progress, check);
    } catch (...) {
        Keep(path, *manifest);  // what was decoded until it was stopped
        throw;
    }
    if (learned || !kept) Keep(path, *manifest);
    manifest->class_names = std::move(list.class_names);
    manifest->paired = list.paired;
    manifest->columns = std::move(list.columns);
    manifest->file_of = std::move(list.file_of);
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

    if (entry.target_sr <= 0) entry.target_sr = UsualRate(*manifest);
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
        if (!row.Usable()) spdlog::debug("Audio: '{}' is left out: {}", row.path, row.WhyLeftOut());
    // Of files given one by one, the caller asks each row.
    if (usable == 0 && entry.files.empty())
        throw std::runtime_error("none of the " + std::to_string(manifest->rows.size()) +
                                 " recordings can be used, the first because: " + manifest->rows.front().WhyLeftOut());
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
