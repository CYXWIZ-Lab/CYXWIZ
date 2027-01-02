#include "data_input_table_check.h"

#include "../core/arrow_dataset.h"
#include "../core/async_task_manager.h"
#include "../core/data_loader_facts.h"  // kRowsReadFromDisk
#include "../core/data_registry.h"
#include "../core/graph_compiler_dataset_hooks.h"  // GraphTableFolder
#include "../core/parquet_backed_dataset.h"

#include <arrow/api.h>

#include <functional>
#include <stdexcept>
#include <utility>

namespace gui {

namespace view = cyxwiz::data_columns_view;

namespace {

// A table in memory or on disk, told from another one of its name by what it
// holds.
struct Held {
    std::shared_ptr<arrow::Table> memory;
    std::shared_ptr<cyxwiz::ParquetBackedDataset> disk;

    explicit Held(const std::string& dataset) {
        auto& registry = cyxwiz::DataRegistry::Instance();
        if (const auto loaded = registry.GetArrowDataset(dataset)) memory = loaded->GetArrowTable();
        else disk = registry.GetParquetBackedDataset(dataset);
    }
    std::shared_ptr<const void> Id() const { return memory ? std::shared_ptr<const void>(memory) : std::shared_ptr<const void>(disk); }
};

// Of a table on disk the columns the check opens or parses. Its numbers stay
// there: they are checked when they are trained on.
std::shared_ptr<arrow::Table> ReadCells(const cyxwiz::ParquetBackedDataset& disk, cyxwiz::SetColumns& set) {
    std::erase_if(set, [](const cyxwiz::SetColumn& column) { return !column.in_use || column.type == cyxwiz::kNumbersType; });
    arrow::FieldVector fields;
    arrow::ChunkedArrayVector columns;
    for (const cyxwiz::SetColumn& column : set) {
        auto cells = disk.ReadColumn(column.name);
        if (!cells) throw std::runtime_error("the column '" + column.name + "' of the table on disk cannot be read");
        fields.push_back(arrow::field(column.name, cells->type()));
        columns.push_back(std::move(cells));
    }
    return arrow::Table::Make(arrow::schema(std::move(fields)), std::move(columns), disk.GetNumRows());
}

// Null: no column of the table needs the check.
std::shared_ptr<const view::CheckedTable> Read(const std::string& dataset, const Held& held, const TableCheckPlan& plan, const std::function<bool()>& stopped) {
    auto checked = std::make_shared<view::CheckedTable>();
    checked->read_with = view::ReadWith(plan.facts);
    try {
        cyxwiz::ColumnSampleOptions options;
        options.folder = cyxwiz::GraphTableFolder(dataset, plan.file);
        options.rows_in_all = static_cast<size_t>(held.memory ? held.memory->num_rows() : held.disk->GetNumRows());
        const auto sample = held.memory ? held.memory : held.disk->ReadSpreadRowGroups(cyxwiz::kRowsReadFromDisk);
        if (!sample) throw std::runtime_error("the table on disk cannot be read again");
        view::ColumnsFacts facts = plan.facts;
        facts.looks = view::LookAtColumns(*sample, options);
        cyxwiz::ColumnCheckRequest request;
        request.columns = view::SetOf(facts);
        if (!view::NeedsCheck(request.columns, facts.saved.readings)) return nullptr;
        request.table = held.memory ? held.memory : ReadCells(*held.disk, request.columns);
        request.readings = facts.saved.readings;
        request.folder = options.folder;
        request.feature = plan.feature ? &*plan.feature : nullptr;
        request.stopped = stopped;
        checked->found = cyxwiz::CheckColumns(request);
        checked->found.stopped = checked->found.stopped || stopped();
    } catch (const std::exception& e) {
        checked->problem = std::string("The rows could not be read: ") + e.what() + ". Apply reads them again.";
    }
    return checked;
}

}  // namespace

TableChecks& TableChecks::Instance() {
    static TableChecks checks;
    return checks;
}

TableChecks::State TableChecks::Of(const std::string& dataset) {
    if (dataset.empty()) return {};
    const auto now = Held(dataset).Id();
    std::lock_guard lock(mutex_);
    const auto entry = entries_.find(dataset);
    if (entry == entries_.end()) return {};
    if (!now || entry->second.table.lock() != now) return {};
    return {entry->second.check, entry->second.running->load()};
}

void TableChecks::Start(const std::string& dataset, std::shared_ptr<const TableCheckPlan> plan) {
    if (!plan) return;
    const auto held = std::make_shared<const Held>(dataset);
    if (!held->Id()) return;
    const auto running = std::make_shared<std::atomic<bool>>(true), stop = std::make_shared<std::atomic<bool>>(false);
    uint64_t start = 0, before = 0;
    {
        std::lock_guard lock(mutex_);
        std::erase_if(entries_, [](const auto& entry) { return entry.second.table.expired(); });
        Entry& entry = entries_[dataset];
        before = entry.task;
        if (entry.stop) *entry.stop = true;
        start = ++starts_;
        entry = {held->Id(), nullptr, running, stop, 0, start};
    }
    // Without the lock: the manager may run or drop the task at once.
    auto& tasks = cyxwiz::AsyncTaskManager::Instance();
    if (before) tasks.Cancel(before);
    // Also when the task is stopped before it began.
    const std::shared_ptr<void> ends(nullptr, [running](void*) { *running = false; });
    const uint64_t id = tasks.RunAsync("Reading the rows of " + dataset, [this, dataset, start, held, ends, stop, plan = std::move(plan)](cyxwiz::LambdaTask& task) {
        // A table that was taken away is not read to its end.
        const auto stopped = [&] { return *stop || task.ShouldStop() || Held(dataset).Id() != held->Id(); };
        if (auto checked = Read(dataset, *held, *plan, stopped)) Keep(dataset, start, std::move(checked));
    });
    std::lock_guard lock(mutex_);
    if (const auto entry = entries_.find(dataset); entry != entries_.end() && entry->second.start == start) entry->second.task = id;
}

void TableChecks::Stop(const std::string& dataset) {
    uint64_t task = 0;
    {
        std::lock_guard lock(mutex_);
        if (const auto entry = entries_.find(dataset); entry != entries_.end()) {
            task = entry->second.task;
            if (entry->second.stop) *entry->second.stop = true;
        }
    }
    if (task) cyxwiz::AsyncTaskManager::Instance().Cancel(task);
}

void TableChecks::Keep(const std::string& dataset, uint64_t start, std::shared_ptr<const view::CheckedTable> check) {
    std::lock_guard lock(mutex_);
    if (const auto entry = entries_.find(dataset); entry != entries_.end() && entry->second.start == start) entry->second.check = std::move(check);
}

}  // namespace gui
