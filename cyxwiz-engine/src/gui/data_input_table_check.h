#pragma once

// What Apply finds in the cells of a loaded table (core/column_check.h,
// TOFIX222): read on a worker of its own after the load, so the window can be
// used and closed meanwhile, and kept with the table until another check or
// another table takes its place.

#include "../core/data_columns_presentation.h"
#include "../core/graph_compiler.h"  // AudioPreprocessingConfig

#include <atomic>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>

namespace gui {

struct TableCheckPlan {
    // As the Columns page has them. Its looks are not used: they can be of the
    // start of the file, and the check is of the whole table.
    cyxwiz::data_columns_view::ColumnsFacts facts;
    std::string file;  // the table's
    std::optional<cyxwiz::AudioPreprocessingConfig> feature;
};

class TableChecks {
public:
    static TableChecks& Instance();

    struct State {
        std::shared_ptr<const cyxwiz::data_columns_view::CheckedTable> check;  // null: none was made
        bool running = false;
    };
    // Of the table that is loaded as `dataset` now.
    State Of(const std::string& dataset);
    // Reads the table again; a check of it that is running is stopped. From any
    // thread. A table no column of which needs it is only looked at.
    void Start(const std::string& dataset, std::shared_ptr<const TableCheckPlan> plan);
    void Stop(const std::string& dataset);

private:
    struct Entry {
        std::weak_ptr<const void> table;  // what it is of
        std::shared_ptr<const cyxwiz::data_columns_view::CheckedTable> check;
        std::shared_ptr<const std::atomic<bool>> running;
        std::shared_ptr<std::atomic<bool>> stop;  // the task's id is known only once it may be running
        uint64_t task = 0;
        uint64_t start = 0;  // the last one that began: an older one keeps nothing
    };
    void Keep(const std::string& dataset, uint64_t start, std::shared_ptr<const cyxwiz::data_columns_view::CheckedTable> check);

    std::mutex mutex_;
    std::map<std::string, Entry> entries_;
    uint64_t starts_ = 0;
};

}  // namespace gui
