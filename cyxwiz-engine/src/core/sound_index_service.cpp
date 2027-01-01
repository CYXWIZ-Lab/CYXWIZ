#include "sound_index_service.h"

#include "arrow_dataset.h"
#include "async_task_manager.h"

#include <arrow/api.h>
#include <spdlog/spdlog.h>

#include <atomic>
#include <chrono>
#include <functional>
#include <map>
#include <mutex>

namespace cyxwiz {

namespace {

struct Build {
    uint64_t generation = 0;
    std::shared_ptr<std::atomic<bool>> stop;
    ImageIndexStatus status;
    std::shared_ptr<const SoundIndex> index;
    std::function<bool()> loaded;  // whether its recordings still are
    std::weak_ptr<arrow::Table> table;  // as it was registered
};

// The index's table goes with its dataset (an audio set takes its own along).
void DropTable(const std::string& dataset, const Build& build) {
    const std::string name = DataRegistry::ImageIndexName(dataset);
    auto& registry = DataRegistry::Instance();
    const auto table = build.table.lock();
    const auto now = table ? registry.GetArrowDataset(name) : nullptr;
    if (now && now->GetArrowTable() == table) registry.UnregisterTabularDataset(name);
}

std::mutex g_mutex;
std::map<std::string, Build> g_builds;
uint64_t g_generation = 0;

// Changes the build when it is still the current one of its dataset.
template <typename F>
bool Update(const std::string& dataset, uint64_t generation, F&& f) {
    const std::lock_guard<std::mutex> lock(g_mutex);
    const auto it = g_builds.find(dataset);
    if (it == g_builds.end() || it->second.generation != generation) return false;
    f(it->second);
    return true;
}

// `same`: whether the index there is, if any, is of the same recordings.
void Start(const std::string& dataset, size_t recordings, const std::function<bool(const SoundIndex&)>& same, std::function<bool()> loaded,
           std::function<std::shared_ptr<const SoundIndex>(const SoundIndexProgress&)> make) {
    ReleaseSoundIndexesOfUnloadedSets();  // Data Studio, which also does, may be closed
    auto stop = std::make_shared<std::atomic<bool>>(false);
    uint64_t generation = 0;
    {
        const std::lock_guard<std::mutex> lock(g_mutex);
        Build& build = g_builds[dataset];
        if (build.stop) build.stop->store(true);
        if (!build.index || !same(*build.index))
            DataRegistry::Instance().UnregisterTabularDataset(DataRegistry::ImageIndexName(dataset));
        generation = ++g_generation;
        build = {generation, stop, {ImageIndexStatus::State::Building, 0, recordings, {}}, nullptr, loaded};
    }
    AsyncTaskManager::Instance().RunAsync(
        "Indexing recordings " + dataset,
        [dataset, stop, generation, loaded, make = std::move(make)](LambdaTask& task) {
            const auto started = std::chrono::steady_clock::now();
            auto& registry = DataRegistry::Instance();
            const auto index = make(
                [&](size_t done, size_t total) {
                    if (task.IsCancelRequested() || !loaded()) stop->store(true);
                    Update(dataset, generation, [&](Build& build) {
                        build.status.done = done;
                        build.status.total = total;
                    });
                    if (total > 0)
                        task.ReportProgress(static_cast<float>(done) / static_cast<float>(total),
                                            std::to_string(done) + " of " + std::to_string(total));
                    return !stop->load();
                });
            const auto table = index ? SoundIndexTable(*index) : nullptr;
            // Only while this build is current and the recordings are still
            // the ones loaded; no newer build starts in between.
            const bool current = Update(dataset, generation, [&](Build& build) {
                build.status.state = ImageIndexStatus::State::None;
                if (!table || stop->load() || !loaded()) return;
                registry.RegisterArrowTable(table, DataRegistry::ImageIndexName(dataset));
                build.table = table;
                build.index = index;
                build.status.state = ImageIndexStatus::State::Ready;
            });
            // Unloaded just now: its table went before this one came.
            if (current && !loaded()) registry.UnregisterTabularDataset(DataRegistry::ImageIndexName(dataset));
            if (!index) return;
            spdlog::info("Sound index '{}': {} recordings, {} files read, in {:.1f} s", DataRegistry::ImageIndexName(dataset),
                         index->Count(), index->files_read,
                         std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count());
        },
        nullptr,
        [dataset, generation](bool success, const std::string& error) {
            if (success) return;
            // Cancelled in Background Tasks, perhaps before it ran.
            if (error.starts_with("Cancelled")) {
                Update(dataset, generation, [](Build& build) { build.status.state = ImageIndexStatus::State::None; });
                return;
            }
            spdlog::error("Sound index for '{}' failed: {}", dataset, error);
            Update(dataset, generation, [&](Build& build) {
                build.status.state = ImageIndexStatus::State::Failed;
                build.status.error = error;
            });
        });
}

}  // namespace

void BuildSoundIndexInBackground(const std::string& dataset, const DataRegistry::AudioDatasetEntry& entry, bool again,
                                 std::shared_ptr<HeardSounds> heard) {
    const std::string fingerprint = entry.manifest ? entry.manifest->fingerprint : std::string();
    Start(
        dataset, entry.manifest ? entry.manifest->rows.size() : 0,
        [&](const SoundIndex& index) { return !fingerprint.empty() && index.manifest->fingerprint == fingerprint; },
        [dataset] { return DataRegistry::Instance().IsAudioDataset(dataset); },
        [entry, again, heard = std::move(heard)](const SoundIndexProgress& progress) { return BuildSoundIndex(entry, progress, again, 0, heard.get()); });
}

void BuildSoundIndexInBackground(const std::string& dataset, const TableSounds& sounds, bool again) {
    // The table is held while it is indexed, and only known by its address after.
    const auto loaded = [dataset, table = std::weak_ptr<arrow::Table>(sounds.table)] {
        const auto held = table.lock();
        const auto now = held ? DataRegistry::Instance().GetArrowDataset(dataset) : nullptr;
        return now && now->GetArrowTable() == held;
    };
    Start(dataset, 0, [](const SoundIndex&) { return false; }, loaded,
          [sounds, again](const SoundIndexProgress& progress) { return BuildSoundIndex(sounds, progress, again); });
}

void StopSoundIndex(const std::string& dataset) {
    const std::lock_guard<std::mutex> lock(g_mutex);
    if (const auto it = g_builds.find(dataset); it != g_builds.end() && it->second.stop) it->second.stop->store(true);
}

ImageIndexStatus GetSoundIndexStatus(const std::string& dataset) {
    const std::lock_guard<std::mutex> lock(g_mutex);
    const auto it = g_builds.find(dataset);
    return it == g_builds.end() ? ImageIndexStatus{} : it->second.status;
}

std::shared_ptr<const SoundIndex> GetSoundIndex(const std::string& dataset) {
    const std::lock_guard<std::mutex> lock(g_mutex);
    const auto it = g_builds.find(dataset);
    return it == g_builds.end() ? nullptr : it->second.index;
}

void ReleaseSoundIndexesOfUnloadedSets() {
    const std::lock_guard<std::mutex> lock(g_mutex);
    std::erase_if(g_builds, [&](const auto& entry) {
        if (entry.second.loaded && entry.second.loaded()) return false;
        if (entry.second.stop) entry.second.stop->store(true);
        DropTable(entry.first, entry.second);
        return true;
    });
}

}  // namespace cyxwiz
