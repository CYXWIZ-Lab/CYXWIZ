#include "sound_index_service.h"

#include "arrow_dataset.h"
#include "async_task_manager.h"
#include "column_role_exclusions.h"
#include "data_parts.h"
#include "graph_compiler_dataset_hooks.h"  // GraphTableFolder
#include "graph_label_column.h"
#include "split_partitioning.h"  // kSplitPartitionColumn
#include "table_part_reader.h"

#include <arrow/api.h>
#include <spdlog/spdlog.h>

#include <algorithm>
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
    // Of a table's recordings: the table that names them (not `sounds.table`,
    // which would hold it), and where they are named.
    std::weak_ptr<arrow::Table> named_by;
    TableSounds sounds;

    bool IsOf(const TableSounds& other) const {
        return !sounds.column.empty() && named_by.lock() == other.table && sounds.column == other.column && sounds.folder == other.folder &&
               sounds.sample_rate == other.sample_rate;
    }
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
std::map<std::string, uint64_t> g_asked;  // the last search for a table's column of sounds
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

// g_mutex held: the build stops, and nothing is left of its index.
void LetGo(std::map<std::string, Build>::iterator build) {
    if (build->second.stop) build->second.stop->store(true);
    DropTable(build->first, build->second);
    g_builds.erase(build);
}

// `same`: whether the index there is, if any, is of the same recordings;
// `sounds`: whose they are, when a table names them.
void Start(const std::string& dataset, size_t recordings, const std::function<bool(const SoundIndex&)>& same, std::function<bool()> loaded,
           std::function<std::shared_ptr<const SoundIndex>(const SoundIndexProgress&)> make, const TableSounds& sounds = {}) {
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
        build = {generation, stop, {ImageIndexStatus::State::Building, 0, recordings, {}}, nullptr, loaded, {}, sounds.table, sounds};
        build.sounds.table.reset();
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

bool MayNameFiles(const arrow::DataType& type) { return arrow::is_base_binary_like(type.id()) || type.id() == arrow::Type::DICTIONARY; }

// The first column of sounds in use of `table`, as Compile reads the Data
// Input's settings; no column: none is, or the settings cannot be read, which
// Compile says.
TableSounds SoundsInUse(const std::string& dataset, const std::shared_ptr<arrow::Table>& table, const gui::MLNode& data_input) {
    const auto saved = [&](const char* key) {
        const auto found = data_input.parameters.find(key);
        return found == data_input.parameters.end() ? std::string() : found->second;
    };
    ColumnSettings settings;
    ColumnReadings readings;
    std::string error;
    if (!ReadColumnTypes(saved(kColumnTypesParameter), settings.types, error) || !ReadColumnReading(saved(kColumnReadingParameter), readings, error))
        return {};
    settings.label = DataInputLabelColumn(data_input);
    for (const auto& [column, role] : RoleKeptOutColumns(data_input, settings.label, nullptr)) settings.kept_out.push_back(column);
    settings.kept_out.push_back(kSplitPartitionColumn);

    TableSounds sounds;
    sounds.folder = GraphTableFolder(dataset, saved("file_path"));
    ColumnSampleOptions options;
    options.label = settings.label;
    options.folder = sounds.folder;
    options.rows_in_all = static_cast<size_t>(table->num_rows());
    const std::vector<int64_t> looked_at = SampleRowsOf(options.rows_in_all);
    for (const SetColumn& column : TableColumns(*table->schema(), settings, [&](size_t i) {
             const auto& cells = table->column(static_cast<int>(i));
             const auto types = MayNameFiles(*cells->type())
                                    ? TypesOfColumn(SampleColumn(table->field(static_cast<int>(i))->name(), cells, looked_at, options))
                                    : std::vector<TypeChoice>();
             return types.empty() ? std::string() : types.front().type->id;
         })) {
        if (!column.in_use || column.label || column.type != kSoundType) continue;
        sounds.table = table;
        sounds.column = column.name;
        sounds.sample_rate = WholeNumberReading(readings[column.name], kSampleRateReading).value_or(0);
        break;
    }
    return sounds;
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
          [sounds, again](const SoundIndexProgress& progress) { return BuildSoundIndex(sounds, progress, again); }, sounds);
}

void IndexSoundsOfTable(const std::string& dataset, const gui::MLNode& data_input) {
    const auto loaded = DataRegistry::Instance().GetArrowDataset(dataset);
    const auto table = loaded ? loaded->GetArrowTable() : nullptr;
    if (!table) return;
    const auto& fields = table->schema()->fields();
    if (std::none_of(fields.begin(), fields.end(), [](const auto& field) { return MayNameFiles(*field->type()); })) return;
    uint64_t asked = 0;
    {
        const std::lock_guard<std::mutex> lock(g_mutex);
        asked = g_asked[dataset] = ++g_generation;
    }
    AsyncTaskManager::Instance().RunAsync("Looking for sounds in " + dataset, [dataset, table, data_input, asked](LambdaTask&) {
        const TableSounds sounds = SoundsInUse(dataset, table, data_input);
        {
            const std::lock_guard<std::mutex> lock(g_mutex);
            if (const auto last = g_asked.find(dataset); last == g_asked.end() || last->second != asked) return;  // asked again since
            g_asked.erase(dataset);
            const auto build = g_builds.find(dataset);
            if (build != g_builds.end() && !build->second.sounds.column.empty()) {
                const Build& now = build->second;
                if (sounds.column.empty()) return LetGo(build);
                // A file that was not there, or damaged, may be there now.
                const auto missing = [](uint32_t checks) { return (checks & (kSoundUnreadable | kSoundEmpty)) != 0; };
                const bool running = now.status.state == ImageIndexStatus::State::Building && !now.stop->load();
                if (now.IsOf(sounds) && (running ||
                                         (now.index && std::none_of(now.index->checks.begin(), now.index->checks.end(), missing))))
                    return;
            }
        }
        if (!sounds.column.empty()) BuildSoundIndexInBackground(dataset, sounds);
    });
}

void BuildSoundIndexAgain(const std::string& dataset) {
    if (const auto entry = DataRegistry::Instance().CopyAudioDatasetEntry(dataset)) return BuildSoundIndexInBackground(dataset, *entry);
    TableSounds sounds;
    {
        const std::lock_guard<std::mutex> lock(g_mutex);
        const auto build = g_builds.find(dataset);
        if (build == g_builds.end()) return;
        sounds = build->second.sounds;
        sounds.table = build->second.named_by.lock();
    }
    if (sounds.table) BuildSoundIndexInBackground(dataset, sounds);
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

bool HasRecordings(const std::string& dataset) { return DataRegistry::Instance().IsAudioDataset(dataset) || !SoundColumnOf(dataset).empty(); }

std::string SoundColumnOf(const std::string& dataset) {
    const std::lock_guard<std::mutex> lock(g_mutex);
    const auto it = g_builds.find(dataset);
    return it == g_builds.end() || !it->second.loaded() ? std::string() : it->second.sounds.column;
}

std::optional<DataRegistry::AudioDatasetEntry> RecordingsOf(const std::string& dataset) {
    if (auto entry = DataRegistry::Instance().CopyAudioDatasetEntry(dataset)) return entry;
    const auto index = GetSoundIndex(dataset);
    return index && index->recordings ? std::optional(*index->recordings) : std::nullopt;
}

void ReleaseSoundIndexesOfUnloadedSets() {
    const std::lock_guard<std::mutex> lock(g_mutex);
    for (auto it = g_builds.begin(); it != g_builds.end();)
        if (const auto build = it++; !build->second.loaded()) LetGo(build);
}

}  // namespace cyxwiz
