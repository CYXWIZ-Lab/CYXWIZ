#pragma once

// Tables loaded from their files as a Data Input's Apply loads them, and the run
// of a graph on one as the Engine finds it, for the tests and programs without
// the window.

#include "../src/core/arrow_dataset.h"
#include "../src/core/data_parts.h"
#include "../src/core/data_registry.h"
#include "../src/core/graph_model.h"
#include "../src/core/path_text.h"
#include "../src/core/pins_batcher.h"
#include "../src/core/run_pins.h"
#include "../src/core/run_resolver.h"
#include "../src/core/training_recipe.h"

#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace cyxwiz::test {

// The table in `file`, registered as `name`. Throws when it does not load.
inline std::shared_ptr<arrow::Table> LoadTable(const std::filesystem::path& file, const std::string& name, char delimiter = ',', bool header = true,
                                               char quote = '"', const std::vector<std::string>& as_written = {}) {
    auto& registry = DataRegistry::Instance();
    if (registry.LoadTabularCSV(PathText(file), name, header, delimiter, 0, 0, false, DefaultTabularMissingValueTokens(), {}, '.', true, {}, nullptr, {},
                                quote, as_written) != DataRegistry::TabularLoadBackend::InMemory)
        throw std::runtime_error("the table " + PathText(file) + " does not load");
    return registry.GetArrowDataset(name)->GetArrowTable();
}

// The same for as long as this lives.
class LoadedTable {
public:
    LoadedTable(std::string name, const std::filesystem::path& file, char delimiter = '|') : name_(std::move(name)), table_(LoadTable(file, name_, delimiter)) {}
    ~LoadedTable() { DataRegistry::Instance().UnregisterTabularDataset(name_); }
    LoadedTable(const LoadedTable&) = delete;
    LoadedTable& operator=(const LoadedTable&) = delete;
    const std::shared_ptr<arrow::Table>& Table() const { return table_; }

private:
    const std::string name_;
    const std::shared_ptr<arrow::Table> table_;
};

// The table registered as `name` is not loaded while this lives: what an Engine
// that has not opened the data sees.
class UnloadedTable {
public:
    explicit UnloadedTable(std::string name)
        : name_(std::move(name)), table_(DataRegistry::Instance().GetArrowDataset(name_)), file_(DataRegistry::Instance().GetTabularSourcePath(name_).value_or("")) {
        if (!table_) throw std::runtime_error("no table is loaded as '" + name_ + "'");
        DataRegistry::Instance().UnregisterTabularDataset(name_);
    }
    ~UnloadedTable() { DataRegistry::Instance().RestoreTabularDataset(name_, table_, nullptr, file_); }
    UnloadedTable(const UnloadedTable&) = delete;
    UnloadedTable& operator=(const UnloadedTable&) = delete;

private:
    const std::string name_;
    const std::shared_ptr<ArrowDataset> table_;
    const std::string file_;
};

// The table `node`, a Data Input, names; the node is marked loaded. A relative
// file path starts at `base`, or at the working folder without one.
inline std::shared_ptr<arrow::Table> LoadTableOf(::gui::MLNode& node, const std::filesystem::path& base = {}) {
    auto& p = node.parameters;
    const auto text = [&p](const char* key, const char* without) {
        const auto it = p.find(key);
        return it == p.end() ? std::string(without) : it->second;
    };
    if (text("file_category", "tabular") != "tabular") throw std::runtime_error("its Data Input names no table: " + text("file_category", ""));
    const std::string delimiter = text("delimiter", ","), quote = text("quote_char", "\"");
    const auto table = LoadTable(base / PathFromText(text("file_path", "")), text("dataset_name", ""), delimiter.empty() ? ',' : delimiter.front(),
                                 text("has_header", "true") != "false", quote.empty() ? '\0' : quote.front(), ColumnsAsWritten(p));
    p["data_loaded"] = p["configured"] = "true";
    return table;
}

// How a run of `config` reads the loaded table it names.
inline TrainingRecipe RecipeOf(const TrainingConfiguration& config) {
    RunDatasets data;
    data.arrow = [](const std::string& name) { return DataRegistry::Instance().GetArrowDataset(name); };
    return ResolveRun(config, data);
}

// The batches of that run, when its Data Loader gives the rows by pins with
// names. Their readers are not prepared.
inline std::shared_ptr<PinsBatcher> BatcherOf(const TrainingConfiguration& config, int batch_size) {
    std::shared_ptr<const LabelPolicy> labels;
    return MakePinsBatcher(config, DataRegistry::Instance().GetArrowDataset(config.dataset_name)->GetArrowTable(),
                           config.dataset_roles.train.label_column, batch_size, labels);
}

}  // namespace cyxwiz::test
