// Cross-validation of a graph with data steps before its Data Split (TOFIX272
// 272.1). Each fold must learn its steps from its own training rows and train
// on all of them:
//  - the Missing Value fill and the Standard Scaler's mean and scale in each
//    fold equal the ones worked out here (as numpy does) on that fold's
//    training rows alone, and differ from a fit on every row used; no held-out
//    row is in a fit (checked by the rows' ids);
//  - each fold's Train batcher serves exactly the fold's training rows, and
//    its scoring reads exactly its held-out rows (none dropped);
//  - every row used is held out once, the graph's test rows never;
//  - a Cox Model before the Split is fitted again in each fold, and a fold's
//    run writes neither the step's model file nor the prepared-data cache;
//  - a time-to-event graph (Standard Scaler -> Data Split -> Dense -> Cox
//    Loss) with its validation part: the folds and the validation part keep
//    the event share through the pipeline run (TOFIX272 272.2), the
//    validation marks survive it, the scaler learns from the rows marked
//    Train only (no validation or held-out row), and the folds' rows and
//    events are the ones the table in memory gives for the same seed.
// The graph is compiled and its steps run once, as Train's launch does, then
// the runner trains the folds.
#include "oracle/training_oracle_test.h"
#include "../src/core/arrow_dataset.h"
#include "../src/core/cross_validation_runner.h"
#include "../src/core/data_registry.h"
#include "../src/core/graph_compiler.h"
#include "../src/core/graph_document.h"
#include "../src/core/graph_topology_utils.h"
#include "../src/core/graph_training_prep.h"
#include "../src/core/materialization_cache.h"
#include "../src/core/split_partitioning.h"
#include "../src/core/training_input_preparation.h"

#include <arrow/api.h>
#include <arrow/io/file.h>
#include <nlohmann/json.hpp>
#include <parquet/arrow/writer.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

int g_failures = 0;

void Check(bool condition, const std::string& what) {
    std::cout << (condition ? "  ok   " : "  FAIL ") << what << "\n";
    if (!condition) ++g_failures;
}

constexpr int kRows = 240;
constexpr int kTimeRows = 300;

// A fixed pseudo-random stream (the same rows on every platform).
struct Stream {
    uint64_t state;
    double Next() {
        state = state * 6364136223846793005ull + 1442695040888963407ull;
        return static_cast<double>((state >> 11) & ((1ull << 53) - 1)) / static_cast<double>(1ull << 53);
    }
};

struct Source {
    std::vector<int64_t> id, y, event;
    std::vector<double> x1, x2, time;  // x2: NaN where missing
};

Source MakeSource(int rows, bool with_time) {
    Source s;
    Stream r{42};
    for (int i = 0; i < rows; ++i) {
        const int64_t y = i % 3;
        s.id.push_back(i);
        s.y.push_back(y);
        s.x1.push_back(2.0 * static_cast<double>(y) + 3.0 * r.Next() + (i % 5 == 0 ? 7.0 : 0.0));
        // Missing x2 only in the first table (training refuses missing values a step leaves).
        s.x2.push_back(!with_time && i % 7 == 3 ? NAN : static_cast<double>(y) - 1.0 + 2.0 * r.Next());
        if (with_time) {
            s.time.push_back(1.0 + 10.0 * r.Next() / (1.0 + 0.3 * static_cast<double>(y)));
            s.event.push_back(r.Next() < 0.7 ? 1 : 0);
        }
    }
    return s;
}

std::shared_ptr<arrow::Table> TableOf(const Source& s) {
    arrow::Int64Builder id, y, event;
    arrow::DoubleBuilder x1, x2, time;
    for (size_t i = 0; i < s.id.size(); ++i) {
        (void)id.Append(s.id[i]);
        (void)y.Append(s.y[i]);
        (void)x1.Append(s.x1[i]);
        if (std::isnan(s.x2[i])) (void)x2.AppendNull();
        else (void)x2.Append(s.x2[i]);
        if (!s.time.empty()) {
            (void)time.Append(s.time[i]);
            (void)event.Append(s.event[i]);
        }
    }
    std::vector<std::shared_ptr<arrow::Field>> fields = {arrow::field("id", arrow::int64()), arrow::field("x1", arrow::float64()),
                                                         arrow::field("x2", arrow::float64())};
    std::vector<std::shared_ptr<arrow::Array>> arrays(3);
    (void)id.Finish(&arrays[0]);
    (void)x1.Finish(&arrays[1]);
    (void)x2.Finish(&arrays[2]);
    if (!s.time.empty()) {
        std::shared_ptr<arrow::Array> t, e;
        (void)time.Finish(&t);
        (void)event.Finish(&e);
        fields.push_back(arrow::field("time", arrow::float64()));
        fields.push_back(arrow::field("event", arrow::int64()));
        arrays.push_back(t);
        arrays.push_back(e);
    }
    std::shared_ptr<arrow::Array> ya;
    (void)y.Finish(&ya);
    fields.push_back(arrow::field("y", arrow::int64()));
    arrays.push_back(ya);
    return arrow::Table::Make(arrow::schema(fields), arrays);
}

bool WriteParquet(const std::shared_ptr<arrow::Table>& table, const fs::path& path) {
    auto out = arrow::io::FileOutputStream::Open(path.string());
    return out.ok() && parquet::arrow::WriteTable(*table, arrow::default_memory_pool(), *out, 1000).ok() && (*out)->Close().ok();
}

// Data Input -> <steps> -> Data Split -> Loader -> Dense 8 -> ReLU -> Dense 3
// -> cross entropy -> Adam -> Output. `steps` are (type, name, parameters).
struct Step {
    gui::NodeType type;
    std::string name;
    nlohmann::json parameters;
};

nlohmann::json Graph(const std::string& dataset, const fs::path& file, const std::vector<Step>& steps) {
    using gui::NodeType;
    nlohmann::json nodes = nlohmann::json::array();
    const auto add = [&nodes](int id, NodeType type, const std::string& name, nlohmann::json parameters) {
        nodes.push_back({{"id", id}, {"type", static_cast<int>(type)}, {"name", name}, {"parameters", parameters}});
    };
    nlohmann::json links = nlohmann::json::array();
    int link_id = 1;
    const auto link = [&](int from, int from_index, int to, int to_index) {
        links.push_back({{"id", link_id}, {"from_node", from}, {"from_pin", 100 + link_id}, {"from_pin_index", from_index},
                         {"to_node", to}, {"to_pin", 200 + link_id}, {"to_pin_index", to_index}, {"link_type", 0}});
        ++link_id;
    };
    add(1, NodeType::DataInput, "Rows",
        {{"dataset_name", dataset}, {"file_category", "tabular"}, {"file_type", "parquet"}, {"file_path", file.string()},
         {"label_column", "y"}});
    int id = 2;
    for (const auto& step : steps) {
        add(id, step.type, step.name, step.parameters);
        link(id - 1, 0, id, 0);
        ++id;
    }
    const int split = id;
    add(split, NodeType::DataSplit, "Split",
        {{"seed", "5"}, {"stratified", "true"}, {"train_ratio", "0.7"}, {"val_ratio", "0.15"}, {"test_ratio", "0.15"},
         {"label_column", "y"}});
    link(split - 1, 0, split, 0);
    add(split + 1, NodeType::DataLoader, "Loader",
        {{"batch_size", "16"}, {"epochs", "2"}, {"shuffle", "true"}, {"seed", "11"}, {"model_seed", "7"}});
    add(split + 2, NodeType::Dense, "Dense 8", {{"units", "8"}});
    add(split + 3, NodeType::ReLU, "ReLU", nlohmann::json::object());
    add(split + 4, NodeType::Dense, "Classes", {{"units", "3"}});
    add(split + 5, NodeType::CrossEntropyLoss, "Cross entropy", nlohmann::json::object());
    add(split + 6, NodeType::Adam, "Adam", {{"learning_rate", "0.01"}});
    add(split + 7, NodeType::Output, "Output", {{"num_classes", "3"}});
    link(split, 0, split + 1, 0);
    link(split + 1, 0, split + 2, 0);
    link(split + 2, 0, split + 3, 0);
    link(split + 3, 0, split + 4, 0);
    link(split + 4, 0, split + 5, 0);
    link(split + 1, 1, split + 5, 1);
    link(split + 5, 0, split + 6, 0);
    link(split + 6, 0, split + 7, 0);
    return {{"version", "1.0"}, {"data_boundary_version", 2}, {"nodes", nodes}, {"links", links}};
}

// Data Input (time, event; id an Id, y left out) -> <steps> -> Data Split
// (stratified: by the event) -> Loader -> Dense 1 -> Cox Loss -> SGD.
// `normalize`: a Normalize after the Data Loader that measures each column
// on the Train rows (statistics training, per column), so each fold measures
// its own.
nlohmann::json CoxGraph(const std::string& dataset, const fs::path& file, const std::vector<Step>& steps,
                        bool normalize = false) {
    using gui::NodeType;
    nlohmann::json nodes = nlohmann::json::array();
    const auto add = [&nodes](int id, NodeType type, const std::string& name, nlohmann::json parameters) {
        nodes.push_back({{"id", id}, {"type", static_cast<int>(type)}, {"name", name}, {"parameters", parameters}});
    };
    nlohmann::json links = nlohmann::json::array();
    int link_id = 1;
    const auto link = [&](int from, int from_index, int to, int to_index) {
        links.push_back({{"id", link_id}, {"from_node", from}, {"from_pin", 100 + link_id}, {"from_pin_index", from_index},
                         {"to_node", to}, {"to_pin", 200 + link_id}, {"to_pin_index", to_index}, {"link_type", 0}});
        ++link_id;
    };
    add(1, NodeType::DataInput, "Rows",
        {{"dataset_name", dataset}, {"file_category", "tabular"}, {"file_type", "parquet"}, {"file_path", file.string()},
         {"label_column", "time"}, {"event_column", "event"}, {"column_roles", R"({"id":"id","y":"ignore"})"}});
    int id = 2;
    for (const auto& step : steps) {
        add(id, step.type, step.name, step.parameters);
        link(id - 1, 0, id, 0);
        ++id;
    }
    const int split = id;
    add(split, NodeType::DataSplit, "Split",
        {{"seed", "5"}, {"stratified", "true"}, {"train_ratio", "0.7"}, {"val_ratio", "0.15"}, {"test_ratio", "0.15"}});
    link(split - 1, 0, split, 0);
    add(split + 1, NodeType::DataLoader, "Loader",
        {{"batch_size", "64"}, {"epochs", "3"}, {"shuffle", "false"}, {"seed", "11"}, {"model_seed", "7"}});
    add(split + 2, NodeType::Dense, "Log risk", {{"units", "1"}});
    add(split + 3, NodeType::CoxLoss, "Cox Loss", {{"ties", "breslow"}});
    add(split + 4, NodeType::SGD, "SGD", {{"learning_rate", "0.05"}});
    link(split, 0, split + 1, 0);
    if (normalize) {
        add(split + 5, NodeType::Normalize, "Normalize", {{"statistics", "training"}, {"per", "column"}});
        link(split + 1, 0, split + 5, 0);
        link(split + 5, 0, split + 2, 0);
    } else {
        link(split + 1, 0, split + 2, 0);
    }
    link(split + 2, 0, split + 3, 0);
    link(split + 1, 1, split + 3, 1);
    link(split + 3, 0, split + 4, 0);
    return {{"version", "1.0"}, {"data_boundary_version", 2}, {"nodes", nodes}, {"links", links}};
}

// The graph compiled and its steps run once, as Train's launch does; the
// configuration then names the prepared table.
struct Launched {
    cyxwiz::GraphDocument graph;
    cyxwiz::TrainingConfiguration config;
    std::shared_ptr<cyxwiz::ArrowDataset> prepared;
    std::string label;
    std::string error;
};

Launched Launch(const nlohmann::json& graph_json, const std::string& dataset, const std::shared_ptr<arrow::Table>& source,
                const cyxwiz::StepRunRoots& roots, const cyxwiz::MaterializationCacheConfig& cache,
                const std::string& label_column = "y") {
    Launched l;
    auto& registry = cyxwiz::DataRegistry::Instance();
    registry.RegisterArrowTable(source, dataset);
    if (!cyxwiz::ParseGraphDocument(graph_json.dump(), l.graph, l.error)) return l;
    cyxwiz::GraphCompiler compiler;
    l.config = compiler.Compile(l.graph.nodes, l.graph.links, true);
    if (!l.config.is_valid) {
        l.error = "the graph does not compile: " + l.config.error_message;
        return l;
    }
    const int feeder = cyxwiz::TrainingInputFeeder(l.graph.nodes, l.graph.links);
    const auto prepared = cyxwiz::PrepareStepResult(l.graph.nodes, l.graph.links, feeder, registry, roots, cache);
    if (!prepared.ok || !prepared.ran) {
        l.error = "the steps did not run: " + prepared.error;
        return l;
    }
    const auto label = cyxwiz::ResolveRuntimeLabelColumn(prepared.dataset, label_column, l.config, &l.graph.nodes);
    if (!label.error.empty()) {
        l.error = label.error;
        return l;
    }
    l.label = label.column;
    cyxwiz::ReconcileRuntimeDatasetTarget(l.config, l.label, prepared.dataset);
    cyxwiz::ReconcileRuntimeTabularFeatureWidth(prepared.dataset, l.label, l.config);
    l.config.dataset_name = prepared.dataset;
    l.config.dataset_roles.train.dataset_name = prepared.dataset;
    l.config.dataset_roles.train.label_column = l.label;
    l.prepared = registry.GetArrowDataset(prepared.dataset);
    if (!l.prepared) l.error = "the prepared table is not in memory";
    return l;
}

std::vector<double> Doubles(const std::shared_ptr<arrow::Table>& table, const std::string& name) {
    std::vector<double> out;
    const auto column = table ? table->GetColumnByName(name) : nullptr;
    if (!column) return out;
    auto cast = arrow::compute::Cast(column, arrow::float64());
    if (!cast.ok()) return out;
    for (const auto& chunk : cast->chunked_array()->chunks()) {
        const auto values = std::static_pointer_cast<arrow::DoubleArray>(chunk);
        for (int64_t i = 0; i < values->length(); ++i) out.push_back(values->IsNull(i) ? NAN : values->Value(i));
    }
    return out;
}

std::vector<int64_t> Ids(const std::shared_ptr<arrow::Table>& table) {
    std::vector<int64_t> ids;
    for (const double v : Doubles(table, "id")) ids.push_back(static_cast<int64_t>(v));
    return ids;
}

// The graph's test rows, by the shared split rule on the source rows (as the
// pipeline run marks them).
std::set<int64_t> GraphTestIds(const std::shared_ptr<arrow::Table>& source) {
    std::set<int64_t> out;
    auto marked = cyxwiz::AddSplitPartitionColumn(
        source, cyxwiz::SplitPartitionOptions{"y", 0.7f, 0.15f, 0.15f, true, 5, true, "test", false});
    if (!marked.ok()) return out;
    const auto parts = cyxwiz::PartitionValues(*marked);
    const auto ids = Ids(source);
    for (size_t i = 0; i < parts.size() && i < ids.size(); ++i)
        if (parts[i] == 2) out.insert(ids[i]);
    return out;
}

bool Near(double got, double want) { return std::abs(got - want) <= 1e-4 * std::max(1.0, std::abs(want)); }

struct Fit {
    double fill = 0.0, mean1 = 0.0, scale1 = 1.0, mean2 = 0.0, scale2 = 1.0;
};

// The Missing Value mean of x2 and the Standard Scaler's mean and population
// scale of x1 and the filled x2, on `rows` alone (numpy's mean and std).
Fit FitOn(const Source& s, const std::vector<int64_t>& rows) {
    Fit f;
    double sum = 0.0;
    int present = 0;
    for (const int64_t r : rows)
        if (!std::isnan(s.x2[static_cast<size_t>(r)])) {
            sum += s.x2[static_cast<size_t>(r)];
            ++present;
        }
    f.fill = present ? sum / present : 0.0;
    const auto moments = [&](auto value, double& mean, double& scale) {
        double m = 0.0;
        for (const int64_t r : rows) m += value(r);
        m /= static_cast<double>(rows.size());
        double v = 0.0;
        for (const int64_t r : rows) v += (value(r) - m) * (value(r) - m);
        mean = m;
        scale = std::sqrt(v / static_cast<double>(rows.size()));
    };
    moments([&](int64_t r) { return s.x1[static_cast<size_t>(r)]; }, f.mean1, f.scale1);
    moments([&](int64_t r) { return std::isnan(s.x2[static_cast<size_t>(r)]) ? f.fill : s.x2[static_cast<size_t>(r)]; }, f.mean2,
            f.scale2);
    return f;
}

std::map<std::string, std::uintmax_t> Listing(const fs::path& folder) {
    std::map<std::string, std::uintmax_t> files;
    std::error_code ec;
    if (!fs::exists(folder, ec)) return files;
    for (auto it = fs::recursive_directory_iterator(folder, ec); !ec && it != fs::recursive_directory_iterator(); it.increment(ec))
        if (it->is_regular_file(ec))
            files[it->path().lexically_relative(folder).generic_string()] =
                static_cast<std::uintmax_t>(it->file_size(ec)) ^
                static_cast<std::uintmax_t>(fs::last_write_time(it->path(), ec).time_since_epoch().count());
    return files;
}

std::string Fold(int k) { return "fold " + std::to_string(k); }

}  // namespace

int main() {
    if (!cyxwiz::test::BeginTrainingOracleTest("test_cross_validation_refit")) return 1;
    const fs::path work = fs::temp_directory_path() / "cyxwiz_cross_validation_refit";
    std::error_code ec;
    fs::remove_all(work, ec);
    fs::create_directories(work / "project");
    cyxwiz::StepRunRoots roots{(work / "project").string(), (work / "project" / "artifacts").string(),
                               (work / "project" / "exports").string(), (work / "project" / "cache" / "ingestion").string()};
    cyxwiz::MaterializationCacheConfig cache;
    cache.mode = cyxwiz::MaterializationCacheMode::Auto;
    cache.cache_root = work / "project";
    cache.artifact_format = "parquet";

    std::cout << "Missing Value -> Standard Scaler -> Data Split, four folds\n";
    {
        const Source source = MakeSource(kRows, false);
        const auto table = TableOf(source);
        const fs::path file = work / "refit_rows.parquet";
        Check(WriteParquet(table, file), "rows written");
        const auto graph = Graph("refit_rows", file,
                                 {{gui::NodeType::FillMissingValues, "Missing Value", {{"strategy", "mean"}, {"columns", "x2"}, {"label_col", "y"}}},
                                  {gui::NodeType::StandardScaler, "Standard Scaler", {{"columns", "x1,x2"}, {"label_col", "y"}}}});
        const Launched launched = Launch(graph, "refit_rows", table, roots, cache);
        Check(launched.error.empty(), "graph compiled and its steps run" + (launched.error.empty() ? "" : ": " + launched.error));
        const auto cache_before = Listing(work / "project");
        if (launched.prepared) {
            cyxwiz::CrossValidationSettings settings;
            settings.folds = 4;
            settings.seed = 3;
            std::vector<cyxwiz::CrossValidationFoldData> folds;
            cyxwiz::CrossValidationCallbacks callbacks;
            callbacks.on_fold_data = [&folds](const cyxwiz::CrossValidationFoldData& data) { folds.push_back(data); };
            const cyxwiz::CrossValidationGraph cv_graph{launched.graph.nodes, launched.graph.links, roots};
            const auto canvas_table = launched.prepared->GetArrowTable();
            const auto r = cyxwiz::RunCrossValidation(launched.config, launched.prepared, launched.label, 2, 16, settings,
                                                      callbacks, &cv_graph);
            Check(r.ok && folds.size() == 4, "four folds trained" + (r.error.empty() ? "" : ": " + r.error));
            const auto still = cyxwiz::DataRegistry::Instance().GetArrowDataset(launched.config.dataset_name);
            Check(still && still->GetArrowTable() == canvas_table,
                  "the launch's prepared table is still the one registered under its name (the folds use names of their own)");

            // A Data Split with a separate Validation input is refused in words.
            cyxwiz::TrainingConfiguration with_validation = launched.config;
            with_validation.dataset_roles.dev.dataset_name = launched.config.dataset_name;
            const auto refused = cyxwiz::RunCrossValidation(with_validation, launched.prepared, launched.label, 2, 16,
                                                            settings, {}, &cv_graph);
            Check(!refused.ok && refused.error.find("separate Validation input") != std::string::npos,
                  "a separate Validation input is refused: " + refused.error);

            const std::set<int64_t> test_ids = GraphTestIds(table);
            std::set<int64_t> pool;
            for (const int64_t id : source.id)
                if (!test_ids.count(id)) pool.insert(id);
            Check(!test_ids.empty() && r.rows == static_cast<int64_t>(pool.size()),
                  std::to_string(r.rows) + " rows used, the graph's " + std::to_string(test_ids.size()) + " test rows left out");
            const Fit whole = FitOn(source, std::vector<int64_t>(pool.begin(), pool.end()));
            std::map<int64_t, int> held_out_count;
            for (const auto& data : folds) {
                const auto train_ids = Ids(data.train), held_ids = Ids(data.held_out);
                std::set<int64_t> train_set(train_ids.begin(), train_ids.end()), held_set(held_ids.begin(), held_ids.end());
                for (const int64_t id : held_ids) ++held_out_count[id];
                bool disjoint = true, in_pool = true;
                for (const int64_t id : held_set) disjoint = disjoint && !train_set.count(id);
                for (const int64_t id : train_ids) in_pool = in_pool && pool.count(id);
                for (const int64_t id : held_ids) in_pool = in_pool && pool.count(id);
                Check(disjoint && in_pool && train_set.size() + held_set.size() == pool.size(),
                      Fold(data.fold) + ": " + std::to_string(train_set.size()) + " training and " + std::to_string(held_set.size()) +
                          " held-out rows, the rows used, no row in both");
                // Bug 2: a fold's table kept the steps' old marks, so its Train
                // batcher read only the rows once marked Train.
                Check(data.trained_rows == static_cast<int64_t>(train_ids.size()),
                      Fold(data.fold) + ": the Train batcher serves every training row (" + std::to_string(data.trained_rows) + " of " +
                          std::to_string(train_ids.size()) + ")");
                Check(data.scored_rows == static_cast<int64_t>(held_ids.size()),
                      Fold(data.fold) + ": the scoring reads every held-out row (" + std::to_string(data.scored_rows) + " of " +
                          std::to_string(held_ids.size()) + ")");
                // Bug 1: the steps were fitted once, on rows this fold holds out.
                const Fit fit = FitOn(source, train_ids);
                Check(std::abs(fit.mean1 - whole.mean1) > 1e-6 && std::abs(fit.fill - whole.fill) > 1e-6,
                      Fold(data.fold) + ": a fit on its training rows differs from one on every row used");
                const auto check_values = [&](const std::shared_ptr<arrow::Table>& t, const std::vector<int64_t>& ids, const char* part) {
                    const auto x1 = Doubles(t, "x1"), x2 = Doubles(t, "x2");
                    bool same = x1.size() == ids.size() && x2.size() == ids.size();
                    size_t first_off = ids.size();
                    for (size_t i = 0; same && i < ids.size(); ++i) {
                        const size_t row = static_cast<size_t>(ids[i]);
                        const double filled = std::isnan(source.x2[row]) ? fit.fill : source.x2[row];
                        const bool ok = Near(x1[i], (source.x1[row] - fit.mean1) / fit.scale1) &&
                                        Near(x2[i], (filled - fit.mean2) / fit.scale2);
                        if (!ok && first_off == ids.size()) first_off = i;
                    }
                    const bool all = same && first_off == ids.size();
                    std::string detail;
                    if (same && !all) {
                        const size_t row = static_cast<size_t>(ids[first_off]);
                        char text[160];
                        std::snprintf(text, sizeof(text), " (row id %lld: x1 %.6f, want %.6f)", static_cast<long long>(ids[first_off]),
                                      x1[first_off], (source.x1[row] - fit.mean1) / fit.scale1);
                        detail = text;
                    }
                    Check(all, Fold(data.fold) + ": the " + part +
                                   " rows are filled and scaled with values fitted on the fold's training rows only" + detail);
                };
                check_values(data.train, train_ids, "training");
                check_values(data.held_out, held_ids, "held-out");
            }
            bool once = held_out_count.size() == pool.size();
            for (const auto& [id, count] : held_out_count) once = once && count == 1 && !test_ids.count(id);
            Check(once, "every row used is held out exactly once, no test row ever");

            // A learning curve runs the steps per fold too, and trains each
            // share on that many of the fold's training rows.
            cyxwiz::CrossValidationSettings curve = settings;
            curve.train_shares = {0.5, 1.0};
            std::vector<cyxwiz::CrossValidationFoldData> curve_runs;
            cyxwiz::CrossValidationCallbacks curve_callbacks;
            curve_callbacks.on_fold_data = [&curve_runs](const cyxwiz::CrossValidationFoldData& data) { curve_runs.push_back(data); };
            const auto c = cyxwiz::RunCrossValidation(launched.config, launched.prepared, launched.label, 2, 16, curve,
                                                      curve_callbacks, &cv_graph);
            bool shares = c.ok && curve_runs.size() == 8;
            for (const auto& data : curve_runs) {
                const int64_t want = data.share < 1.0 ? std::llround(0.5 * 153.0) : 153;
                shares = shares && data.trained_rows == want && data.train && data.train->num_rows() == want &&
                         data.scored_rows == 51;
            }
            Check(shares, "a learning curve trains each share on that many of the fold's training rows and scores the whole fold" +
                              (c.error.empty() ? "" : ": " + c.error));
        }
        Check(Listing(work / "project") == cache_before, "the folds wrote nothing in the project (prepared-data cache, artifacts)");
    }

    // A Cox Model step saves its fitted model under the project's artifacts
    // (a configured model path would make it a pretrained import, which a
    // training graph refuses); the folds' own fits must not land there.
    std::cout << "Cox Model -> Data Split, three folds\n";
    {
        const Source source = MakeSource(kTimeRows, true);
        const auto table = TableOf(source);
        const fs::path file = work / "refit_time.parquet";
        Check(WriteParquet(table, file), "rows written");
        const auto graph = Graph("refit_time", file,
                                 {{gui::NodeType::CoxModel, "Cox Model",
                                   {{"target_col", "time"}, {"event_column", "event"}, {"feature_cols", "x1"},
                                    {"penalizer", "0.1"}}}});
        const Launched launched = Launch(graph, "refit_time", table, roots, cache);
        Check(launched.error.empty(), "graph compiled and its steps run" + (launched.error.empty() ? "" : ": " + launched.error));
        const auto project_before = Listing(work / "project");
        if (launched.prepared) {
            cyxwiz::CrossValidationSettings settings;
            settings.folds = 3;
            settings.seed = 4;
            std::vector<cyxwiz::CrossValidationFoldData> folds;
            cyxwiz::CrossValidationCallbacks callbacks;
            callbacks.on_fold_data = [&folds](const cyxwiz::CrossValidationFoldData& data) { folds.push_back(data); };
            const cyxwiz::CrossValidationGraph cv_graph{launched.graph.nodes, launched.graph.links, roots};
            const auto r = cyxwiz::RunCrossValidation(launched.config, launched.prepared, launched.label, 2, 16, settings,
                                                      callbacks, &cv_graph);
            Check(r.ok && folds.size() == 3, "three folds trained" + (r.error.empty() ? "" : ": " + r.error));
            // The risk of the same row, in the launch's table and in each fold.
            const auto launch_ids = Ids(launched.prepared->GetArrowTable());
            const auto launch_risk = Doubles(launched.prepared->GetArrowTable(), "risk");
            std::map<int64_t, double> launch_by_id;
            for (size_t i = 0; i < launch_ids.size() && i < launch_risk.size(); ++i) launch_by_id[launch_ids[i]] = launch_risk[i];
            for (const auto& data : folds) {
                const auto ids = Ids(data.held_out);
                const auto risk = Doubles(data.held_out, "risk");
                bool refit = !ids.empty() && risk.size() == ids.size();
                for (size_t i = 0; refit && i < ids.size(); ++i) refit = std::abs(risk[i] - launch_by_id[ids[i]]) > 1e-9;
                Check(refit, Fold(data.fold) + ": the held-out rows' risk comes from a Cox Model fitted on the fold's training rows");
            }
        }
        Check(Listing(work / "project") == project_before, "the folds wrote nothing in the project (no model, no prepared data)");
    }

    std::cout << "Standard Scaler -> Data Split -> Cox Loss, a validation part, three folds\n";
    {
        const Source source = MakeSource(kTimeRows, true);
        const auto table = TableOf(source);
        const fs::path file = work / "refit_events.parquet";
        Check(WriteParquet(table, file), "rows written");
        const auto graph = CoxGraph("refit_events", file,
                                    {{gui::NodeType::StandardScaler, "Standard Scaler", {{"columns", "x1,x2"}, {"label_col", "time"}}}});
        const Launched launched = Launch(graph, "refit_events", table, roots, cache, "time");
        Check(launched.error.empty(), "graph compiled and its steps run" + (launched.error.empty() ? "" : ": " + launched.error));
        if (launched.prepared) {
            cyxwiz::CrossValidationSettings settings;
            settings.folds = 3;
            settings.seed = 9;
            std::vector<cyxwiz::CrossValidationFoldData> steps_folds, memory_folds;
            cyxwiz::CrossValidationCallbacks steps_callbacks, memory_callbacks;
            steps_callbacks.on_fold_data = [&](const cyxwiz::CrossValidationFoldData& data) { steps_folds.push_back(data); };
            memory_callbacks.on_fold_data = [&](const cyxwiz::CrossValidationFoldData& data) { memory_folds.push_back(data); };
            const cyxwiz::CrossValidationGraph cv_graph{launched.graph.nodes, launched.graph.links, roots};
            const auto r = cyxwiz::RunCrossValidation(launched.config, launched.prepared, launched.label, 3, 64, settings,
                                                      steps_callbacks, &cv_graph);
            Check(r.ok && steps_folds.size() == 3 && r.kind == cyxwiz::CrossValidationTarget::TimeToEvent && r.validation_part,
                  "three folds, each with a validation part, through the data steps" + (r.error.empty() ? "" : ": " + r.error));
            // The table in memory, folded without the steps, for the same seed.
            const auto m = cyxwiz::RunCrossValidation(launched.config, launched.prepared, launched.label, 3, 64, settings,
                                                      memory_callbacks, nullptr);
            Check(m.ok && memory_folds.size() == 3, "the same folds of the table in memory" + (m.error.empty() ? "" : ": " + m.error));
            const double table_events = static_cast<double>(std::count(source.event.begin(), source.event.end(), int64_t{1}));
            const double table_rows = static_cast<double>(source.event.size());
            for (size_t k = 0; k < steps_folds.size(); ++k) {
                const auto& data = steps_folds[k];
                const auto ids = Ids(data.train), held = Ids(data.held_out);
                const auto marks = Doubles(data.train, cyxwiz::kSplitPartitionColumn);
                std::vector<int64_t> train_ids, validation_ids;
                for (size_t i = 0; i < ids.size() && i < marks.size(); ++i)
                    (marks[i] == 1.0 ? validation_ids : train_ids).push_back(ids[i]);
                const auto events_in = [&](const std::vector<int64_t>& rows) {
                    double events = 0.0;
                    for (const int64_t id : rows) events += static_cast<double>(source.event[static_cast<size_t>(id)]);
                    return events;
                };
                // The folds keep the event share (stratified by the event).
                const double held_events = events_in(held);
                Check(std::abs(held_events - table_events * static_cast<double>(held.size()) / table_rows) <= 1.0 + 1e-9,
                      Fold(data.fold) + ": " + std::to_string(static_cast<int>(held_events)) + " events in " +
                          std::to_string(held.size()) + " held-out rows, the table's share");
                // The validation marks survive the pipeline run, with the event share.
                const double training_events = events_in(train_ids) + events_in(validation_ids);
                const double training_rows = static_cast<double>(ids.size());
                Check(!validation_ids.empty() && static_cast<int64_t>(validation_ids.size()) == r.runs[k].fit_val_rows &&
                          std::abs(events_in(validation_ids) - training_events * static_cast<double>(validation_ids.size()) /
                                                                   training_rows) <= 1.0 + 1e-9,
                      Fold(data.fold) + ": " + std::to_string(validation_ids.size()) + " rows marked validation (" +
                          std::to_string(static_cast<int>(events_in(validation_ids))) + " events), the training rows' share");
                // The scaler learnt from the rows marked Train alone.
                const Fit fit = FitOn(source, train_ids);
                std::vector<int64_t> with_validation = train_ids;
                with_validation.insert(with_validation.end(), validation_ids.begin(), validation_ids.end());
                const Fit wider = FitOn(source, with_validation);
                const auto x1 = Doubles(data.held_out, "x1");
                bool scaled = !held.empty() && x1.size() == held.size() && std::abs(fit.mean1 - wider.mean1) > 1e-6;
                for (size_t i = 0; scaled && i < held.size(); ++i)
                    scaled = Near(x1[i], (source.x1[static_cast<size_t>(held[i])] - fit.mean1) / fit.scale1);
                Check(scaled, Fold(data.fold) + ": the held-out rows are scaled with the mean and scale of the rows marked "
                                                "Train only (no validation or held-out row in the fit)");
                // The same rows and events as the table in memory.
                if (k < memory_folds.size()) {
                    const auto& mem = memory_folds[k];
                    const auto mem_ids = Ids(mem.train), mem_held = Ids(mem.held_out);
                    const auto mem_marks = Doubles(mem.train, cyxwiz::kSplitPartitionColumn);
                    std::set<int64_t> mem_validation;
                    for (size_t i = 0; i < mem_ids.size() && i < mem_marks.size(); ++i)
                        if (mem_marks[i] == 1.0) mem_validation.insert(mem_ids[i]);
                    Check(std::set<int64_t>(held.begin(), held.end()) == std::set<int64_t>(mem_held.begin(), mem_held.end()) &&
                              std::set<int64_t>(validation_ids.begin(), validation_ids.end()) == mem_validation &&
                              std::set<int64_t>(ids.begin(), ids.end()) == std::set<int64_t>(mem_ids.begin(), mem_ids.end()) &&
                              k < m.runs.size() && r.runs[k].val.events == m.runs[k].val.events,
                          Fold(data.fold) + ": the same training, validation and held-out rows and " +
                              std::to_string(r.runs[k].val.events) + " held-out events as the table in memory");
                }
            }
        }
    }

    // Normalize measured on the Train rows (statistics training) after the
    // Data Loader: each fold measures its own Train rows and is scored with
    // those values, never refused as "the graph changed since training".
    std::cout << "Missing Value -> Data Split -> Data Loader -> Normalize (measured on each fold's training rows) -> Cox Loss\n";
    {
        const Source source = MakeSource(kTimeRows, true);
        const auto table = TableOf(source);
        const fs::path file = work / "refit_normalize.parquet";
        Check(WriteParquet(table, file), "rows written");
        // As the graph seen on screen: Missing Value (mean, fitted) before the
        // split, Normalize after the Data Loader.
        const auto graph = CoxGraph("refit_normalize", file,
                                    {{gui::NodeType::FillMissingValues, "Missing Value",
                                      {{"columns", "x1,x2"}, {"strategy", "mean"}, {"operation_mode", "fit_transform"}}}},
                                    true);
        const Launched launched = Launch(graph, "refit_normalize", table, roots, cache, "time");
        Check(launched.error.empty() && launched.config.preprocessing.has_normalization &&
                  launched.config.preprocessing.norm_statistics == "training",
              "graph compiled with Normalize from the training rows" + (launched.error.empty() ? "" : ": " + launched.error));
        if (launched.prepared) {
            cyxwiz::CrossValidationSettings settings;
            settings.folds = 3;
            settings.repeats = 2;
            settings.seed = 4;
            const cyxwiz::CrossValidationGraph cv_graph{launched.graph.nodes, launched.graph.links, roots};
            for (const bool steps : {true, false}) {
                const auto r = cyxwiz::RunCrossValidation(launched.config, launched.prepared, launched.label, 3, 64, settings, {},
                                                          steps ? &cv_graph : nullptr);
                const std::string path = steps ? "with the graph" : "from the table in memory";
                Check(r.ok && r.runs.size() == 6 && r.validation_part,
                      "three folds x two repeats scored " + path + (r.error.empty() ? "" : ": " + r.error));
                bool scored = r.ok;
                for (const auto& run : r.runs) scored = scored && run.val.c_index.has_value();
                Check(scored, "every fold has a held-out C-index " + path);
            }
            // A failure inside the run (here a callback that throws, as a
            // fold's scoring did) comes back in the outcome, so the view that
            // started the run hears it failed instead of staying "running".
            cyxwiz::CrossValidationCallbacks throwing;
            throwing.on_run = [](const cyxwiz::CrossValidationRun&) { throw std::runtime_error("the disk went away"); };
            bool escaped = false;
            cyxwiz::CrossValidationOutcome broken;
            try {
                broken = cyxwiz::RunCrossValidation(launched.config, launched.prepared, launched.label, 3, 64, settings, throwing,
                                                    &cv_graph);
            } catch (const std::exception&) {
                escaped = true;
            }
            Check(!escaped && !broken.ok && !broken.cancelled && broken.error.find("the disk went away") != std::string::npos,
                  "a failure inside the run ends it with its words: " + (escaped ? std::string("it escaped") : broken.error));
            Check(broken.error.rfind("fold 1 (repeat 1): ", 0) == 0, "and names the fold it was in: " + broken.error);
            // Not a std::exception: still an outcome, with the fold and words.
            throwing.on_run = [](const cyxwiz::CrossValidationRun&) { throw 42; };
            escaped = false;
            try {
                broken = cyxwiz::RunCrossValidation(launched.config, launched.prepared, launched.label, 3, 64, settings, throwing,
                                                    &cv_graph);
            } catch (...) {
                escaped = true;
            }
            Check(!escaped && !broken.ok && broken.error == "fold 1 (repeat 1): an unexpected error stopped the run",
                  "any failure inside the run ends it: " + (escaped ? std::string("it escaped") : broken.error));
        }
    }

    fs::remove_all(work, ec);
    const std::string device_problem = cyxwiz::test::TrainingDeviceProblem();
    Check(device_problem.empty(), "every fold on the requested device: " + device_problem);
    std::cout << (g_failures == 0 ? "cross-validation refit: OK\n" : "cross-validation refit: FAILED\n");
    return g_failures == 0 ? 0 : 1;
}
