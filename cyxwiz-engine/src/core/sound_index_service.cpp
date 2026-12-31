#include "sound_index_service.h"

#include "async_task_manager.h"

#include <arrow/api.h>
#include <spdlog/spdlog.h>

#include <atomic>
#include <chrono>
#include <map>
#include <mutex>

namespace cyxwiz {

namespace {

struct Build {
    uint64_t generation = 0;
    std::shared_ptr<std::atomic<bool>> stop;
    ImageIndexStatus status;
    std::shared_ptr<const SoundIndex> index;
};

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

}  // namespace

void BuildSoundIndexInBackground(const std::string& dataset, const DataRegistry::AudioDatasetEntry& entry, bool again,
                                 std::shared_ptr<HeardSounds> heard) {
    ReleaseSoundIndexesOfUnloadedSets();  // Data Studio, which also does, may be closed
    auto stop = std::make_shared<std::atomic<bool>>(false);
    uint64_t generation = 0;
    {
        const std::lock_guard<std::mutex> lock(g_mutex);
        Build& build = g_builds[dataset];
        if (build.stop) build.stop->store(true);
        if (!build.index || !entry.manifest || build.index->manifest->fingerprint != entry.manifest->fingerprint)
            DataRegistry::Instance().UnregisterTabularDataset(DataRegistry::ImageIndexName(dataset));
        generation = ++g_generation;
        build = {generation, stop, {ImageIndexStatus::State::Building, 0, entry.manifest ? entry.manifest->rows.size() : 0, {}}, nullptr};
    }
    AsyncTaskManager::Instance().RunAsync(
        "Indexing recordings " + dataset,
        [dataset, entry, again, stop, generation, heard = std::move(heard)](LambdaTask& task) {
            const auto started = std::chrono::steady_clock::now();
            auto& registry = DataRegistry::Instance();
            const auto index = BuildSoundIndex(
                entry,
                [&](size_t done, size_t total) {
                    if (task.IsCancelRequested() || !registry.IsAudioDataset(dataset)) stop->store(true);
                    Update(dataset, generation, [&](Build& build) {
                        build.status.done = done;
                        build.status.total = total;
                    });
                    if (total > 0)
                        task.ReportProgress(static_cast<float>(done) / static_cast<float>(total),
                                            std::to_string(done) + " of " + std::to_string(total));
                    return !stop->load();
                },
                again, 0, heard.get());
            const auto table = index ? SoundIndexTable(*index) : nullptr;
            // Only while this build is current and the recordings are still
            // the ones loaded; no newer build starts in between.
            const bool current = Update(dataset, generation, [&](Build& build) {
                build.status.state = ImageIndexStatus::State::None;
                if (!table || stop->load() || !registry.IsAudioDataset(dataset)) return;
                registry.RegisterArrowTable(table, DataRegistry::ImageIndexName(dataset));
                build.index = index;
                build.status.state = ImageIndexStatus::State::Ready;
            });
            // Unloaded just now: its table went before this one came.
            if (current && !registry.IsAudioDataset(dataset)) registry.UnregisterTabularDataset(DataRegistry::ImageIndexName(dataset));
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
    const auto& registry = DataRegistry::Instance();
    const std::lock_guard<std::mutex> lock(g_mutex);
    std::erase_if(g_builds, [&](const auto& entry) {
        if (registry.IsAudioDataset(entry.first)) return false;
        if (entry.second.stop) entry.second.stop->store(true);
        return true;
    });
}

}  // namespace cyxwiz
