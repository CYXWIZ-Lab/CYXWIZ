// Train on all rows after a cross-validation (TOFIX272 272.4): the graph
// trains once on the rows its folds used (the graph's training and
// validation rows together, no validation part), and its test rows stay for
// Test. A graph that trains nothing fits its Cox Model once on them.
//  - Standard Scaler -> Data Split -> Cox Loss, folds with a validation
//    part: the epochs start at the folds' median best epoch; the data steps
//    run again with the pool marked Train (the scaler learns from every row
//    the folds used, never a test row); the run's Train batcher serves the
//    pool, its Test batcher the graph's test rows, and it trains every epoch
//    with no validation pass.
//    Each launch registers its table under its own name.
//  - Standard Scaler -> Data Split with a separate Test input: the steps for
//    all rows mark every Data Input row Train and the Test input's rows Test.
//  - A classifier with no data steps, folds without a validation part: the
//    graph's epochs; the table's test rows are those the Engine's Test
//    batcher reads; the steps' run is refused in words, and so is a time
//    series (before any step runs).
//  - rows -> Cox Model -> Data Split (a separate Test input) against
//    lifelines (reference/generate_cross_validation_cox_model_fixtures.py,
//    key all_rows): the Cox Model fitted once on the pool, its coefficients
//    within 1e-6 + 1e-6 |reference|, the test rows' C-index (plain and per
//    variant) within 1e-6, the counts exact; nothing written in the project.
//  - The same graph's folds leave its Test input out, and the card says the
//    fit scores it; with the Data Split's own test share instead, the fit's
//    test rows are exactly the rows the folds left out (their C-index from
//    the fit's risks is the fit's).
//  - A Data Split with a separate Validation input is refused in words; the
//    policy's all_rows mark travels in the pipeline JSON only when set.
#include "oracle/training_oracle_test.h"
#include "../src/core/arrow_dataset.h"
#include "../src/core/concordance_index.h"
#include "../src/core/cross_validation_folds.h"
#include "../src/core/cross_validation_presentation.h"
#include "../src/core/cross_validation_runner.h"
#include "../src/core/data_registry.h"
#include "../src/core/graph_compiler.h"
#include "../src/core/graph_document.h"
#include "../src/core/graph_fingerprint.h"
#include "../src/core/graph_topology_utils.h"
#include "../src/core/graph_training_prep.h"
#include "../src/core/materialization_cache.h"
#include "../src/core/node_executors/training_evaluation_operator.h"
#include "../src/core/run_resolver.h"
#include "../src/core/split_partitioning.h"
#include "../src/core/training_executor.h"
#include "../src/core/training_input_preparation.h"
#include "../src/core/training_batcher_setup.h"
#include "../src/core/training_split_policy.h"

#include <arrow/api.h>
#include <arrow/compute/api.h>
#include <arrow/io/file.h>
#include <nlohmann/json.hpp>
#include <parquet/arrow/writer.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

#ifndef CYXWIZ_CROSS_VALIDATION_COX_FIXTURE
#error "CYXWIZ_CROSS_VALIDATION_COX_FIXTURE must name cross_validation_cox_model.json"
#endif
#ifndef CYXWIZ_CROSS_VALIDATION_TTE_FIXTURE
#error "CYXWIZ_CROSS_VALIDATION_TTE_FIXTURE must name cross_validation_time_to_event.json"
#endif

namespace fs = std::filesystem;

namespace {

int g_failures = 0;

void Check(bool condition, const std::string& what) {
    std::cout << (condition ? "  ok   " : "  FAIL ") << what << "\n";
    if (!condition) ++g_failures;
}

std::string Num(double v, int decimals = 6) {
    char text[48];
    std::snprintf(text, sizeof(text), "%.*f", decimals, v);
    return text;
}

bool Has(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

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
    std::vector<double> x1, x2, time;
};

Source MakeSource(int rows, bool with_time) {
    Source s;
    Stream r{42};
    for (int i = 0; i < rows; ++i) {
        const int64_t y = i % 3;
        s.id.push_back(i);
        s.y.push_back(y);
        s.x1.push_back(2.0 * static_cast<double>(y) + 3.0 * r.Next() + (i % 5 == 0 ? 7.0 : 0.0));
        s.x2.push_back(static_cast<double>(y) - 1.0 + 2.0 * r.Next());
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
        (void)x2.Append(s.x2[i]);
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

struct Step {
    gui::NodeType type;
    std::string name;
    nlohmann::json parameters;
};

struct Linker {
    nlohmann::json nodes = nlohmann::json::array();
    nlohmann::json links = nlohmann::json::array();
    int link_id = 1;
    void Add(int id, gui::NodeType type, const std::string& name, nlohmann::json parameters) {
        nodes.push_back({{"id", id}, {"type", static_cast<int>(type)}, {"name", name}, {"parameters", parameters}});
    }
    void Link(int from, int from_index, int to, int to_index) {
        links.push_back({{"id", link_id}, {"from_node", from}, {"from_pin", 100 + link_id}, {"from_pin_index", from_index},
                         {"to_node", to}, {"to_pin", 200 + link_id}, {"to_pin_index", to_index}, {"link_type", 0}});
        ++link_id;
    }
    nlohmann::json Graph() const {
        return {{"version", "1.0"}, {"data_boundary_version", 2}, {"nodes", nodes}, {"links", links}};
    }
};

// Data Input -> Data Split (70 / 15 / 15, stratified) -> Loader -> Dense 8 ->
// ReLU -> Dense 3 -> cross entropy -> Adam -> Output: no data steps.
nlohmann::json ClassesGraph(const std::string& dataset, const fs::path& file) {
    using gui::NodeType;
    Linker g;
    g.Add(1, NodeType::DataInput, "Rows",
          {{"dataset_name", dataset}, {"file_category", "tabular"}, {"file_type", "parquet"}, {"file_path", file.string()},
           {"label_column", "y"}, {"column_roles", R"({"id":"id"})"}});
    g.Add(2, NodeType::DataSplit, "Split",
          {{"seed", "5"}, {"stratified", "true"}, {"train_ratio", "0.7"}, {"val_ratio", "0.15"}, {"test_ratio", "0.15"},
           {"label_column", "y"}});
    g.Add(3, NodeType::DataLoader, "Loader",
          {{"batch_size", "16"}, {"epochs", "3"}, {"shuffle", "true"}, {"seed", "11"}, {"model_seed", "7"}});
    g.Add(4, NodeType::Dense, "Dense 8", {{"units", "8"}});
    g.Add(5, NodeType::ReLU, "ReLU", nlohmann::json::object());
    g.Add(6, NodeType::Dense, "Classes", {{"units", "3"}});
    g.Add(7, NodeType::CrossEntropyLoss, "Cross entropy", nlohmann::json::object());
    g.Add(8, NodeType::Adam, "Adam", {{"learning_rate", "0.01"}});
    g.Add(9, NodeType::Output, "Output", {{"num_classes", "3"}});
    g.Link(1, 0, 2, 0);
    g.Link(2, 0, 3, 0);
    g.Link(3, 0, 4, 0);
    g.Link(4, 0, 5, 0);
    g.Link(5, 0, 6, 0);
    g.Link(6, 0, 7, 0);
    g.Link(3, 1, 7, 1);
    g.Link(7, 0, 8, 0);
    g.Link(8, 0, 9, 0);
    return g.Graph();
}

// Data Input (time, event; id an Id, y left out) -> <steps> -> Data Split
// (stratified: by the event) -> Loader -> Dense 1 -> Cox Loss -> SGD. With
// `test_dataset`: a second Data Input on the Data Split's Test input, and the
// Split's own test share 0.
nlohmann::json CoxGraph(const std::string& dataset, const fs::path& file, const std::vector<Step>& steps,
                        const std::string& test_dataset = {}, const fs::path& test_file = {}) {
    using gui::NodeType;
    Linker g;
    const auto rows_input = [&g](int id, const std::string& name, const std::string& rows, const fs::path& path) {
        g.Add(id, NodeType::DataInput, name,
              {{"dataset_name", rows}, {"file_category", "tabular"}, {"file_type", "parquet"}, {"file_path", path.string()},
               {"label_column", "time"}, {"event_column", "event"}, {"column_roles", R"({"id":"id","y":"ignore"})"}});
    };
    rows_input(1, "Rows", dataset, file);
    int id = 2;
    for (const auto& step : steps) {
        g.Add(id, step.type, step.name, step.parameters);
        g.Link(id - 1, 0, id, 0);
        ++id;
    }
    const int split = id;
    const bool test_input = !test_dataset.empty();
    g.Add(split, NodeType::DataSplit, "Split",
          {{"seed", "5"}, {"stratified", "true"}, {"train_ratio", test_input ? "0.85" : "0.7"}, {"val_ratio", "0.15"},
           {"test_ratio", test_input ? "0" : "0.15"}});
    g.Link(split - 1, 0, split, 0);
    if (test_input) {
        rows_input(100, "Test rows", test_dataset, test_file);
        g.Link(100, 0, split, 2);
    }
    g.Add(split + 1, NodeType::DataLoader, "Loader",
          {{"batch_size", "64"}, {"epochs", "8"}, {"shuffle", "false"}, {"seed", "11"}, {"model_seed", "7"}});
    g.Add(split + 2, NodeType::Dense, "Log risk", {{"units", "1"}});
    g.Add(split + 3, NodeType::CoxLoss, "Cox Loss", {{"ties", "breslow"}});
    g.Add(split + 4, NodeType::SGD, "SGD", {{"learning_rate", "0.05"}});
    g.Link(split, 0, split + 1, 0);
    g.Link(split + 1, 0, split + 2, 0);
    g.Link(split + 2, 0, split + 3, 0);
    g.Link(split + 1, 1, split + 3, 1);
    g.Link(split + 3, 0, split + 4, 0);
    return g.Graph();
}

// The graph compiled, and (with data steps) its steps run once, as Train's
// launch does; the configuration then names the table training reads.
struct Launched {
    cyxwiz::GraphDocument graph;
    cyxwiz::TrainingConfiguration config;
    std::shared_ptr<cyxwiz::ArrowDataset> prepared;
    std::string label;
    std::string error;
};

Launched Launch(const nlohmann::json& graph_json, const std::string& dataset, const std::shared_ptr<arrow::Table>& source,
                const cyxwiz::StepRunRoots& roots, const cyxwiz::MaterializationCacheConfig& cache,
                const std::string& label_column, bool steps) {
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
    std::string table = dataset;
    if (steps) {
        const int feeder = cyxwiz::TrainingInputFeeder(l.graph.nodes, l.graph.links);
        const auto prepared = cyxwiz::PrepareStepResult(l.graph.nodes, l.graph.links, feeder, registry, roots, cache);
        if (!prepared.ok || !prepared.ran) {
            l.error = "the steps did not run: " + prepared.error;
            return l;
        }
        table = prepared.dataset;
    }
    const auto label = cyxwiz::ResolveRuntimeLabelColumn(table, label_column, l.config, &l.graph.nodes);
    if (!label.error.empty()) {
        l.error = label.error;
        return l;
    }
    l.label = label.column;
    cyxwiz::ReconcileRuntimeDatasetTarget(l.config, l.label, table);
    cyxwiz::ReconcileRuntimeTabularFeatureWidth(table, l.label, l.config);
    l.config.dataset_name = table;
    l.config.dataset_roles.train.dataset_name = table;
    l.config.dataset_roles.train.label_column = l.label;
    l.prepared = registry.GetArrowDataset(table);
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

// The text ids of the reference rows ("r0001"), in table order.
std::vector<std::string> TextIds(const std::shared_ptr<arrow::Table>& table) {
    std::vector<std::string> out;
    const auto column = table ? table->GetColumnByName("id") : nullptr;
    if (!column) return out;
    auto cast = arrow::compute::Cast(column, arrow::utf8());
    if (!cast.ok()) return out;
    for (const auto& chunk : cast->chunked_array()->chunks()) {
        const auto values = std::static_pointer_cast<arrow::StringArray>(chunk);
        for (int64_t i = 0; i < values->length(); ++i) out.push_back(values->IsNull(i) ? std::string() : values->GetString(i));
    }
    return out;
}

// The ids of a marked table's rows with mark `part`.
std::set<int64_t> IdsMarked(const std::shared_ptr<arrow::Table>& table, int8_t part) {
    std::set<int64_t> out;
    const auto marks = cyxwiz::PartitionValues(table);
    const auto ids = Ids(table);
    for (size_t i = 0; i < marks.size() && i < ids.size(); ++i)
        if (marks[i] == part) out.insert(ids[i]);
    return out;
}

// The ids of the rows the Engine's own Test batcher reads from `dataset`
// under `config`'s split: an independent source for the graph's test rows.
std::set<int64_t> TestBatcherIds(cyxwiz::TrainingConfiguration config, const std::shared_ptr<cyxwiz::ArrowDataset>& dataset,
                                 const std::string& label) {
    std::set<int64_t> out;
    config.prefetch_factor = 0;
    cyxwiz::TrainingBatcherSet batchers;
    try {
        batchers = cyxwiz::BuildArrowTrainingBatchers(config, dataset, label, 16);
    } catch (const std::exception&) {
        return out;
    }
    if (!batchers.test) return out;
    const auto ids = Ids(dataset->GetArrowTable());
    batchers.test->Reset();
    while (!batchers.test->IsEpochComplete()) {
        const cyxwiz::Batch batch = batchers.test->GetNextBatch();
        if (!batch.IsValid()) break;
        for (const int64_t row : batch.row_ids)
            if (row >= 0 && static_cast<size_t>(row) < ids.size()) out.insert(ids[static_cast<size_t>(row)]);
    }
    return out;
}

bool Near(double got, double want) { return std::abs(got - want) <= 1e-4 * std::max(1.0, std::abs(want)); }

// numpy's mean and population standard deviation of x1 over `ids`.
std::pair<double, double> MeanAndScale(const Source& s, const std::set<int64_t>& ids) {
    double sum = 0.0;
    for (const int64_t id : ids) sum += s.x1[static_cast<size_t>(id)];
    const double mean = sum / static_cast<double>(std::max<size_t>(1, ids.size()));
    double squares = 0.0;
    for (const int64_t id : ids) squares += (s.x1[static_cast<size_t>(id)] - mean) * (s.x1[static_cast<size_t>(id)] - mean);
    return {mean, std::sqrt(squares / static_cast<double>(std::max<size_t>(1, ids.size())))};
}

// `config` trained on the registered table `name` for `epochs`, as the
// all-rows launch's last step hands it to Train (run_resolver.h).
struct Trained {
    cyxwiz::TrainingMetrics metrics;
    int epochs_seen = 0;
    std::string error;
};
Trained TrainOn(cyxwiz::TrainingConfiguration config, const std::string& name, int epochs, int batch_size,
                const fs::path& checkpoints) {
    Trained out;
    config.dataset_name = name;
    config.dataset_roles.train.dataset_name = name;
    config.checkpoint_dir = checkpoints.string();
    config.keep_resume_checkpoints = 0;
    cyxwiz::RunDatasets tables;
    tables.arrow = [](const std::string& table) { return cyxwiz::DataRegistry::Instance().GetArrowDataset(table); };
    const cyxwiz::TrainingRecipe recipe = cyxwiz::ResolveRun(config, tables);
    std::string error = recipe.error;
    const std::unique_ptr<cyxwiz::TrainingExecutor> executor = recipe ? recipe.make(config, batch_size, error) : nullptr;
    if (!executor) {
        out.error = error.empty() ? std::string("no executor") : error;
        return out;
    }
    try {
        executor->Train(epochs, batch_size, nullptr,
                        [&out](int, float, float, float, float, float) { ++out.epochs_seen; });
    } catch (const std::exception& e) {
        out.error = e.what();
        return out;
    }
    out.metrics = executor->GetMetrics();
    if (out.metrics.terminal_status == "failed") out.error = out.metrics.terminal_reason;
    return out;
}

// ---- The Cox Model graph against lifelines ----

nlohmann::json ReadJson(const fs::path& path) {
    std::ifstream in(path);
    return nlohmann::json::parse(in);
}

// The oracle's rows (id, x1 x2 x3, duration, event, group, variant).
std::shared_ptr<arrow::Table> OracleTable(const nlohmann::json& rows) {
    const auto& columns = rows.at("columns");
    std::vector<std::shared_ptr<arrow::Field>> fields;
    std::vector<std::shared_ptr<arrow::Array>> arrays;
    const auto text = [&](const char* name) {
        arrow::StringBuilder b;
        for (const auto& v : columns.at(name)) (void)b.Append(v.get<std::string>());
        std::shared_ptr<arrow::Array> a;
        (void)b.Finish(&a);
        fields.push_back(arrow::field(name, arrow::utf8()));
        arrays.push_back(a);
    };
    const auto number = [&](const char* name) {
        arrow::DoubleBuilder b;
        for (const auto& v : columns.at(name)) (void)b.Append(v.get<double>());
        std::shared_ptr<arrow::Array> a;
        (void)b.Finish(&a);
        fields.push_back(arrow::field(name, arrow::float64()));
        arrays.push_back(a);
    };
    const auto whole = [&](const char* name) {
        arrow::Int64Builder b;
        for (const auto& v : columns.at(name)) (void)b.Append(v.get<int64_t>());
        std::shared_ptr<arrow::Array> a;
        (void)b.Finish(&a);
        fields.push_back(arrow::field(name, arrow::int64()));
        arrays.push_back(a);
    };
    text("id");
    for (const char* name : {"x1", "x2", "x3"}) number(name);
    number("duration");
    whole("event");
    text("group");
    text("variant");
    return arrow::Table::Make(arrow::schema(fields), arrays);
}

std::shared_ptr<arrow::Table> RowsWhere(const std::shared_ptr<arrow::Table>& table, const std::vector<bool>& keep) {
    arrow::BooleanBuilder mask;
    for (const bool k : keep) (void)mask.Append(k);
    std::shared_ptr<arrow::Array> array;
    if (!mask.Finish(&array).ok()) return nullptr;
    auto filtered = arrow::compute::Filter(table, array);
    return filtered.ok() ? filtered->table() : nullptr;
}

// The coefficients behind the risk column: risk = (x - mean) . coef on the
// features read as float32, so least squares of the risk on [x, 1] over
// every row gives them back (to rounding).
std::vector<double> CoefficientsOfRisk(const std::shared_ptr<arrow::Table>& table, const std::vector<std::string>& features) {
    const size_t d = features.size() + 1;
    std::vector<double> a(d * d, 0.0), rhs(d, 0.0);
    const auto risk = Doubles(table, "risk");
    std::vector<std::vector<double>> x;
    for (const auto& f : features) x.push_back(Doubles(table, f));
    for (size_t i = 0; i < risk.size(); ++i) {
        std::vector<double> row(d, 1.0);
        for (size_t k = 0; k < features.size(); ++k) row[k] = static_cast<double>(static_cast<float>(x[k][i]));
        for (size_t r = 0; r < d; ++r) {
            rhs[r] += row[r] * risk[i];
            for (size_t c = 0; c < d; ++c) a[r * d + c] += row[r] * row[c];
        }
    }
    for (size_t col = 0; col < d; ++col) {
        size_t pivot = col;
        for (size_t r = col + 1; r < d; ++r)
            if (std::abs(a[r * d + col]) > std::abs(a[pivot * d + col])) pivot = r;
        for (size_t c = 0; c < d; ++c) std::swap(a[col * d + c], a[pivot * d + c]);
        std::swap(rhs[col], rhs[pivot]);
        const double p = a[col * d + col];
        if (p == 0.0) return {};
        for (size_t r = 0; r < d; ++r) {
            if (r == col) continue;
            const double f = a[r * d + col] / p;
            for (size_t c = 0; c < d; ++c) a[r * d + c] -= f * a[col * d + c];
            rhs[r] -= f * rhs[col];
        }
    }
    std::vector<double> coef(features.size());
    for (size_t k = 0; k < features.size(); ++k) coef[k] = rhs[k] / a[k * d + k];
    return coef;
}

bool CloseC(double got, double want) { return std::abs(got - want) <= 1e-6; }
bool CloseCoef(double got, double want) { return std::abs(got - want) <= 1e-6 + 1e-6 * std::abs(want); }

nlohmann::json RowsInput(int id, const std::string& name, const std::string& dataset, const fs::path& file) {
    return {{"id", id},
            {"type", static_cast<int>(gui::NodeType::DataInput)},
            {"name", name},
            {"parameters", {{"dataset_name", dataset}, {"file_category", "tabular"}, {"label_column", "duration"},
                            {"event_column", "event"}, {"source_type", "file"}, {"file_path", file.string()},
                            {"file_type", "parquet"}}}};
}

// Rows -> Cox Model (`penalizer`, x1 x2 x3) -> Data Split (`split`), with a
// Data Input straight on the Split's Test (pin 2) or Validation (pin 1)
// input; `other_pin` 0: none.
nlohmann::json CoxModelGraph(const std::string& pool, const fs::path& pool_file, const std::string& other,
                             const fs::path& other_file, int other_pin, double penalizer, const nlohmann::json& split) {
    nlohmann::json nodes = nlohmann::json::array();
    nodes.push_back(RowsInput(1, "Rows", pool, pool_file));
    nodes.push_back({{"id", 2},
                     {"type", static_cast<int>(gui::NodeType::CoxModel)},
                     {"name", "Cox Model"},
                     {"parameters", {{"target_col", "duration"}, {"event_column", "event"}, {"feature_cols", "x1,x2,x3"},
                                     {"penalizer", Num(penalizer, 3)}, {"ties", "efron"}}}});
    nodes.push_back({{"id", 3}, {"type", static_cast<int>(gui::NodeType::DataSplit)}, {"name", "Split"}, {"parameters", split}});
    if (other_pin > 0) nodes.push_back(RowsInput(4, other_pin == 2 ? "Test rows" : "Validation rows", other, other_file));
    nlohmann::json links = nlohmann::json::array();
    links.push_back({{"id", 1}, {"from_node", 1}, {"from_pin", 0}, {"from_pin_index", 0}, {"to_node", 2}, {"to_pin", 0},
                     {"to_pin_index", 0}, {"link_type", 0}});
    links.push_back({{"id", 2}, {"from_node", 2}, {"from_pin", 0}, {"from_pin_index", 0}, {"to_node", 3}, {"to_pin", 0},
                     {"to_pin_index", 0}, {"link_type", 0}});
    if (other_pin > 0)
        links.push_back({{"id", 3}, {"from_node", 4}, {"from_pin", 0}, {"from_pin_index", 0}, {"to_node", 3}, {"to_pin", 0},
                         {"to_pin_index", other_pin}, {"link_type", 0}});
    return {{"version", "1.0"}, {"data_boundary_version", 2}, {"nodes", nodes}, {"links", links}};
}

// The project's files, less the source files' read cache.
std::map<std::string, std::uintmax_t> Listing(const fs::path& folder) {
    std::map<std::string, std::uintmax_t> files;
    std::error_code ec;
    if (!fs::exists(folder, ec)) return files;
    for (auto it = fs::recursive_directory_iterator(folder, ec); !ec && it != fs::recursive_directory_iterator(); it.increment(ec)) {
        const std::string name = it->path().lexically_relative(folder).generic_string();
        if (it->is_regular_file(ec) && name.rfind("cache/ingestion/", 0) != 0) files[name] = it->file_size(ec);
    }
    return files;
}

void CheckPolicyAndMarks() {
    std::cout << "The all-rows mark in the pipeline JSON, and the validation rows joining Train\n";
    cyxwiz::TrainingSplitPolicy policy;
    Check(!cyxwiz::TrainingSplitPolicyJson(policy).contains("all_rows"),
          "a policy without it writes no all_rows key (other runs' cache keys stay as they were)");
    policy.all_rows = true;
    const nlohmann::json pipeline = {{"training_split", cyxwiz::TrainingSplitPolicyJson(policy)}};
    const auto read = cyxwiz::TrainingSplitPolicyFromJson(pipeline);
    Check(read && read->all_rows, "all_rows travels in the pipeline JSON");

    arrow::Int64Builder values;
    for (int64_t v = 0; v < 4; ++v) (void)values.Append(v);
    std::shared_ptr<arrow::Array> array;
    (void)values.Finish(&array);
    const auto plain = arrow::Table::Make(arrow::schema({arrow::field("v", arrow::int64())}), {array});
    const auto same = cyxwiz::JoinValidationToTrain(plain);
    Check(same.ok() && *same == plain, "an unmarked table comes back as it is");
    auto marked = cyxwiz::split_partition_detail::AppendPartitionColumn(plain, {0, 1, 2, 1});
    const auto joined = marked.ok() ? cyxwiz::JoinValidationToTrain(*marked) : marked;
    Check(joined.ok() && cyxwiz::PartitionValues(*joined) == std::vector<int8_t>({0, 0, 2, 0}),
          "the validation rows are marked Train, the test row stays Test");
}

}  // namespace

int main() {
    if (!cyxwiz::test::BeginTrainingOracleTest("test_cross_validation_all_rows")) return 1;
    const fs::path work = fs::temp_directory_path() / "cyxwiz_cross_validation_all_rows";
    std::error_code ec;
    fs::remove_all(work, ec);
    fs::create_directories(work / "project");
    const cyxwiz::StepRunRoots roots{(work / "project").string(), (work / "project" / "artifacts").string(),
                                     (work / "project" / "exports").string(),
                                     (work / "project" / "cache" / "ingestion").string()};
    cyxwiz::MaterializationCacheConfig cache;
    cache.mode = cyxwiz::MaterializationCacheMode::Auto;
    cache.cache_root = work / "project";
    cache.artifact_format = "parquet";
    auto& registry = cyxwiz::DataRegistry::Instance();

    CheckPolicyAndMarks();

    std::cout << "Standard Scaler -> Data Split -> Cox Loss: 3 folds with a validation part, then train on all rows\n";
    {
        const Source source = MakeSource(kTimeRows, true);
        const auto table = TableOf(source);
        const fs::path file = work / "all_rows_time.parquet";
        Check(WriteParquet(table, file), "rows written");
        const auto graph = CoxGraph("all_rows_time", file,
                                    {{gui::NodeType::StandardScaler, "Standard Scaler", {{"columns", "x1,x2"}, {"label_col", "time"}}}});
        const Launched launched = Launch(graph, "all_rows_time", table, roots, cache, "time", true);
        Check(launched.error.empty(), "graph compiled and its steps run" + (launched.error.empty() ? "" : ": " + launched.error));
        if (launched.prepared) {
            constexpr int kEpochs = 8;
            cyxwiz::CrossValidationSettings settings;
            settings.folds = 3;
            settings.seed = 9;
            settings.validation_part = cyxwiz::ValidationPart::On;
            const cyxwiz::CrossValidationGraph cv_graph{launched.graph.nodes, launched.graph.links, roots};
            const auto o = cyxwiz::RunCrossValidation(launched.config, launched.prepared, launched.label, kEpochs, 64, settings,
                                                      {}, &cv_graph);
            Check(o.ok && o.validation_part && o.runs.size() == 3,
                  "three folds with a validation part" + (o.error.empty() ? "" : ": " + o.error));
            // The graph's test rows: the ones its own launch marked Test.
            const auto launch_table = launched.prepared->GetArrowTable();
            const std::set<int64_t> test_ids = IdsMarked(launch_table, 2);
            Check(static_cast<int64_t>(test_ids.size()) == o.test_rows_left_out &&
                      launch_table->num_rows() - o.test_rows_left_out == o.rows,
                  std::to_string(o.rows) + " rows used, the graph's " + std::to_string(test_ids.size()) + " test rows left out");
            // The epochs: the folds' median best epoch (the upper middle).
            std::vector<int> best;
            for (const auto& run : o.runs)
                if (run.best_epoch > 0) best.push_back(run.best_epoch);
            std::sort(best.begin(), best.end());
            const auto epochs = cyxwiz::folds_view::AllRowsEpochsOf(o);
            Check(best.size() == 3 && epochs.measured && epochs.epochs == best[1] && epochs.low == best.front() &&
                      epochs.high == best.back() && epochs.runs == 3,
                  "Epochs starts at the median best epoch " + std::to_string(epochs.epochs));
            Check(o.graph_epochs == kEpochs && o.batch_size == 64 && o.optimizer == "SGD 0.05",
                  "the run says what each training was given: " + std::to_string(o.graph_epochs) + " epochs, batch " +
                      std::to_string(o.batch_size) + ", " + o.optimizer);

            // The steps again, with every row the folds used marked Train,
            // under the launch's own table name.
            const std::string table_name = cyxwiz::AllRowsTableName(1);
            Check(table_name == "train_on_all_rows_1", "each launch names its own table: " + table_name);
            const auto steps = cyxwiz::PrepareAllRowsSteps(launched.config, cv_graph, launched.label, table_name);
            Check(steps.error.empty() && steps.rows == launch_table->num_rows(),
                  "the data steps ran again for all rows" + (steps.error.empty() ? "" : ": " + steps.error));
            const auto pooled = registry.GetArrowDataset(table_name);
            if (pooled && pooled->GetArrowTable()) {
                const auto t = pooled->GetArrowTable();
                const std::set<int64_t> pool_ids = IdsMarked(t, 0);
                Check(IdsMarked(t, 1).empty() && static_cast<int64_t>(pool_ids.size()) == o.rows && IdsMarked(t, 2) == test_ids,
                      "the table: " + std::to_string(pool_ids.size()) + " rows marked Train, none validation, the graph's " +
                          "test rows marked Test");
                // The scaler learned from the pool: every row scaled with the
                // pool's mean and scale, not the launch's Train rows' alone.
                const auto [mean, scale] = MeanAndScale(source, pool_ids);
                const auto [train_mean, train_scale] = MeanAndScale(source, IdsMarked(launch_table, 0));
                const auto ids = Ids(t);
                const auto x1 = Doubles(t, "x1");
                bool scaled = !ids.empty() && x1.size() == ids.size() && std::abs(mean - train_mean) > 1e-6;
                for (size_t i = 0; scaled && i < ids.size(); ++i)
                    scaled = Near(x1[i], (source.x1[static_cast<size_t>(ids[i])] - mean) / scale);
                Check(scaled, "the Standard Scaler learned from every row the folds used (mean " + Num(mean, 4) + ", scale " +
                                  Num(scale, 4) + "; the graph's Train rows alone: " + Num(train_mean, 4) + ", " +
                                  Num(train_scale, 4) + "), never from a test row");
            }
            // Marked for training, as the launch's last step does.
            const auto pool = cyxwiz::MarkAllRows(launched.config, pooled, launched.label);
            Check(pool.table && pool.train_rows == o.rows && pool.test_rows == o.test_rows_left_out,
                  "marked for training: " + std::to_string(pool.train_rows) + " training rows, " +
                      std::to_string(pool.test_rows) + " test rows" + (pool.error.empty() ? "" : ": " + pool.error));
            if (pool.table) {
                registry.RegisterArrowTable(pool.table, table_name);
                // From a configuration that would stop early and restore its
                // best epoch, with other epochs: UseAllRows must change all three.
                cyxwiz::TrainingConfiguration run = launched.config;
                run.epochs = epochs.epochs + 5;
                run.early_stopping_patience = 3;
                run.save_best_checkpoint = true;
                cyxwiz::UseAllRows(run, epochs.epochs);
                Check(run.epochs == epochs.epochs && run.early_stopping_patience == 0 && !run.save_best_checkpoint,
                      "the median epochs, no early stopping, no best-epoch restore");
                cyxwiz::UseAllRows(run, 0);
                Check(run.epochs == 1, "never fewer than one epoch");
                cyxwiz::UseAllRows(run, epochs.epochs);
                const Trained trained = TrainOn(run, table_name, epochs.epochs, 64, work / "checkpoints_time");
                const auto& m = trained.metrics;
                Check(trained.error.empty() && m.train_sample_count == static_cast<size_t>(o.rows) && m.val_sample_count == 0 &&
                          m.test_sample_count == static_cast<size_t>(o.test_rows_left_out),
                      "the run's Train rows " + std::to_string(m.train_sample_count) + " (the pool), validation rows " +
                          std::to_string(m.val_sample_count) + ", Test rows " + std::to_string(m.test_sample_count) +
                          (trained.error.empty() ? "" : ": " + trained.error));
                Check(trained.epochs_seen == epochs.epochs && m.val_loss_history.empty() && m.val_measure_history.empty(),
                      "it trained " + std::to_string(trained.epochs_seen) + " epochs with no validation pass");
            }
        }
    }

    std::cout << "Standard Scaler -> Data Split with a separate Test input: the steps for all rows\n";
    {
        // Every fifth row is the Test input's, the rest the Data Input's.
        const auto all = TableOf(MakeSource(kTimeRows, true));
        std::vector<bool> is_test, is_pool;
        for (int i = 0; i < kTimeRows; ++i) {
            is_test.push_back(i % 5 == 4);
            is_pool.push_back(i % 5 != 4);
        }
        const auto rows = RowsWhere(all, is_pool), test_rows = RowsWhere(all, is_test);
        const fs::path file = work / "all_rows_input.parquet", test_file = work / "all_rows_input_test.parquet";
        Check(rows && test_rows && WriteParquet(rows, file) && WriteParquet(test_rows, test_file), "rows written");
        if (rows && test_rows) {
            registry.RegisterArrowTable(test_rows, "all_rows_input_test");
            const auto graph = CoxGraph("all_rows_input", file,
                                        {{gui::NodeType::StandardScaler, "Standard Scaler", {{"columns", "x1,x2"}, {"label_col", "time"}}}},
                                        "all_rows_input_test", test_file);
            const Launched launched = Launch(graph, "all_rows_input", rows, roots, cache, "time", true);
            Check(launched.error.empty(), "graph compiled and its steps run" + (launched.error.empty() ? "" : ": " + launched.error));
            if (launched.prepared) {
                const cyxwiz::CrossValidationGraph cv_graph{launched.graph.nodes, launched.graph.links, roots};
                Check(!cyxwiz::FoldsGraphWithoutTestInput(cv_graph.nodes, cv_graph.links),
                      "a graph that trains, with a Test input: its fingerprint is of the whole graph");
                const std::string table_name = cyxwiz::AllRowsTableName(3);
                const auto steps = cyxwiz::PrepareAllRowsSteps(launched.config, cv_graph, launched.label, table_name);
                const auto pooled = registry.GetArrowDataset(table_name);
                Check(steps.error.empty() && pooled && pooled->GetArrowTable() && steps.rows == kTimeRows,
                      "the steps ran for all rows with the Test input joined: " + std::to_string(steps.rows) + " rows" +
                          (steps.error.empty() ? "" : ": " + steps.error));
                if (pooled && pooled->GetArrowTable()) {
                    // The Data Input's rows are the pool; the Test input's rows
                    // stay the test rows, never trained on.
                    const auto t = pooled->GetArrowTable();
                    const auto pool_ids = Ids(rows), input_ids = Ids(test_rows);
                    Check(IdsMarked(t, 0) == std::set<int64_t>(pool_ids.begin(), pool_ids.end()) &&
                              IdsMarked(t, 2) == std::set<int64_t>(input_ids.begin(), input_ids.end()) &&
                              IdsMarked(t, 1).empty(),
                          "every Data Input row marked Train, the Test input's " + std::to_string(input_ids.size()) +
                              " rows marked Test, none validation");
                    const auto pool = cyxwiz::MarkAllRows(launched.config, pooled, launched.label);
                    Check(pool.table && pool.train_rows == static_cast<int64_t>(pool_ids.size()) &&
                              pool.test_rows == static_cast<int64_t>(input_ids.size()),
                          "marked for training: " + std::to_string(pool.train_rows) + " training rows, the Test input's " +
                              std::to_string(pool.test_rows) + " rows for Test" + (pool.error.empty() ? "" : ": " + pool.error));
                    registry.UnregisterTabularDataset(table_name);
                }
            }
        }
    }

    std::cout << "A classifier with no data steps, 4 folds without a validation part\n";
    {
        const Source source = MakeSource(kRows, false);
        const auto table = TableOf(source);
        const fs::path file = work / "all_rows_classes.parquet";
        Check(WriteParquet(table, file), "rows written");
        const Launched launched = Launch(ClassesGraph("all_rows_classes", file), "all_rows_classes", table, roots, cache, "y", false);
        Check(launched.error.empty(), "graph compiled" + (launched.error.empty() ? "" : ": " + launched.error));
        if (launched.prepared) {
            constexpr int kEpochs = 3;
            cyxwiz::CrossValidationSettings settings;
            settings.folds = 4;
            settings.validation_part = cyxwiz::ValidationPart::Off;
            const cyxwiz::CrossValidationGraph cv_graph{launched.graph.nodes, launched.graph.links, roots};
            const auto o = cyxwiz::RunCrossValidation(launched.config, launched.prepared, launched.label, kEpochs, 16, settings,
                                                      {}, &cv_graph);
            Check(o.ok && !o.validation_part && o.runs.size() == 4, "four folds" + (o.error.empty() ? "" : ": " + o.error));
            const auto epochs = cyxwiz::folds_view::AllRowsEpochsOf(o);
            Check(!epochs.measured && epochs.epochs == kEpochs, "without a validation part, Epochs starts at the graph's");
            const std::string table_name = cyxwiz::AllRowsTableName(2);
            const auto steps = cyxwiz::PrepareAllRowsSteps(launched.config, cv_graph, launched.label, table_name);
            Check(Has(steps.error, "do not make a table") && !registry.GetArrowDataset(table_name),
                  "no data steps to run again, said in words, nothing registered: " + steps.error);
            const auto pool = cyxwiz::MarkAllRows(launched.config, launched.prepared, launched.label);
            // The test rows training would read: those the Engine's own Test
            // batcher serves from the unmarked table under the graph's split.
            const std::set<int64_t> batcher_test = TestBatcherIds(launched.config, launched.prepared, launched.label);
            Check(pool.table && pool.train_rows == o.rows && pool.test_rows == o.test_rows_left_out && !batcher_test.empty() &&
                      IdsMarked(pool.table, 2) == batcher_test && IdsMarked(pool.table, 1).empty(),
                  "the table's " + std::to_string(pool.test_rows) + " test rows are those the Test batcher reads (" +
                      std::to_string(batcher_test.size()) + "), its " + std::to_string(pool.train_rows) +
                      " other rows train");
            if (pool.table) {
                registry.RegisterArrowTable(pool.table, table_name);
                cyxwiz::TrainingConfiguration run = launched.config;
                cyxwiz::UseAllRows(run, epochs.epochs);
                const Trained trained = TrainOn(run, table_name, epochs.epochs, 16, work / "checkpoints_classes");
                const auto& m = trained.metrics;
                Check(trained.error.empty() && m.train_sample_count == static_cast<size_t>(o.rows) && m.val_sample_count == 0 &&
                          m.test_sample_count == static_cast<size_t>(o.test_rows_left_out) &&
                          trained.epochs_seen == kEpochs && m.val_loss_history.empty(),
                      "trained " + std::to_string(trained.epochs_seen) + " epochs on " + std::to_string(m.train_sample_count) +
                          " rows, no validation pass, " + std::to_string(m.test_sample_count) + " rows for Test" +
                          (trained.error.empty() ? "" : ": " + trained.error));
            }
            // A time series: refused in words, by the steps before any of them
            // runs, and when the table is marked; the run says it, so the
            // button is disabled.
            cyxwiz::TrainingConfiguration series = launched.config;
            series.is_time_series = true;
            const auto refused = cyxwiz::MarkAllRows(series, launched.prepared, launched.label);
            Check(!refused.table && Has(refused.error, "time series"), "a time series is refused in words: " + refused.error);
            const auto refused_steps = cyxwiz::PrepareAllRowsSteps(series, cv_graph, launched.label, table_name);
            Check(Has(refused_steps.error, "time series"), "and before any data step runs: " + refused_steps.error);
            Check(!o.time_series && !o.test_input, "the run is no time series and has no separate Test input");
        }
    }

    std::cout << "rows -> Cox Model -> Data Split with a Test input: one fit on all rows against lifelines\n";
    {
        const auto cox = ReadJson(CYXWIZ_CROSS_VALIDATION_COX_FIXTURE);
        const auto rows = ReadJson(CYXWIZ_CROSS_VALIDATION_TTE_FIXTURE);
        const auto& want = cox.at("all_rows");
        std::cout << "oracle: " << cox.at("oracle").at("name").get<std::string>() << " "
                  << cox.at("oracle").at("lifelines").get<std::string>() << "\n";
        const auto full = OracleTable(rows);
        const auto folds = cox.at("fold_sets").at("1").get<std::vector<int>>();
        const int test_fold = want.at("test_fold_of_repeat_1").get<int>();
        std::vector<bool> in_pool, in_test;
        for (const int fold : folds) {
            in_pool.push_back(fold != test_fold);
            in_test.push_back(fold == test_fold);
        }
        const auto pool_table = RowsWhere(full, in_pool);
        const auto test_table = RowsWhere(full, in_test);
        const fs::path pool_file = work / "all_rows_pool.parquet", test_file = work / "all_rows_test.parquet";
        Check(pool_table && test_table && WriteParquet(pool_table, pool_file) && WriteParquet(test_table, test_file),
              "the pool and the test rows written");
        if (pool_table && test_table) {
            registry.RegisterArrowTable(pool_table, "all_rows_pool");
            registry.RegisterArrowTable(test_table, "all_rows_test");
            const auto& shares = cox.at("graph");
            const nlohmann::json split = {{"seed", "42"},
                                          {"train_ratio", Num(shares.at("train_ratio").get<double>(), 2)},
                                          {"val_ratio", Num(shares.at("val_ratio").get<double>(), 2)},
                                          {"test_ratio", Num(shares.at("test_ratio").get<double>(), 2)}};
            const double penalizer = want.at("penalizer").get<double>();
            cyxwiz::GraphDocument document;
            std::string error;
            Check(cyxwiz::ParseGraphDocument(
                      CoxModelGraph("all_rows_pool", pool_file, "all_rows_test", test_file, 2, penalizer, split).dump(),
                      document, error),
                  "the graph parses" + (error.empty() ? "" : ": " + error));
            const cyxwiz::CrossValidationGraph graph{document.nodes, document.links, roots};
            const auto project_before = Listing(work / "project");
            std::vector<std::string> features;
            for (const auto& f : want.at("features")) features.push_back(f.get<std::string>());
            for (const std::string& strata : {std::string(), cox.at("strata_column").get<std::string>()}) {
                const auto fit = cyxwiz::FitFittedModelOnAllRows(graph, strata);
                const std::string mode = strata.empty() ? "plain" : "inside the strata of " + strata;
                Check(fit.ok && fit.rows == want.at("pool_rows").get<int64_t>() &&
                          fit.events == want.at("pool_events").get<int64_t>() &&
                          fit.test_rows == want.at("test_rows").get<int64_t>() &&
                          fit.test_events == want.at("test_events").get<int64_t>(),
                      mode + ": fitted on " + std::to_string(fit.rows) + " rows (" + std::to_string(fit.events) + " events), " +
                          std::to_string(fit.test_rows) + " test rows (" + std::to_string(fit.test_events) +
                          " events) as lifelines'" + (fit.error.empty() ? "" : ": " + fit.error));
                if (!fit.ok) continue;
                const double want_c = (strata.empty() ? want.at("c_index") : want.at("c_index_strata")).get<double>();
                Check(fit.test_c_index && CloseC(*fit.test_c_index, want_c),
                      mode + ": the test rows' C-index " + (fit.test_c_index ? Num(*fit.test_c_index) : std::string("none")) +
                          ", lifelines " + Num(want_c));
                if (!strata.empty()) {
                    bool strata_ok = fit.strata.size() == want.at("strata").size();
                    for (const auto& s : fit.strata)
                        strata_ok = strata_ok && want.at("strata").contains(s.stratum) && s.index &&
                                    CloseC(*s.index, want.at("strata").at(s.stratum).get<double>());
                    Check(strata_ok, mode + ": each stratum's C-index as lifelines'");
                    continue;
                }
                const auto coef = CoefficientsOfRisk(fit.table, features);
                bool coef_ok = coef.size() == features.size();
                std::string text;
                for (size_t f = 0; coef_ok && f < features.size(); ++f) {
                    const double ref = want.at("coef").at(features[f]).get<double>();
                    coef_ok = CloseCoef(coef[f], ref) && coef_ok;
                    text += " " + features[f] + " " + Num(coef[f]) + " (" + Num(ref) + ")";
                }
                Check(coef_ok, "the Cox Model's coefficients on the pool as lifelines':" + text);
                const auto line = cyxwiz::folds_view::AllRowsFittedLine(fit);
                Check(!line.failed && Has(line.text, "Fitted on all rows: 1,201 rows (736 events). C-index on the 299 test rows "
                                                     "(183 events): "),
                      "the view's line: " + line.text);
            }
            Check(Listing(work / "project") == project_before, "the fit on all rows wrote nothing in the project");

            // The cross-validation of this graph leaves its Test input out of
            // the folds; the card says the fit scores it (not "no test rows").
            {
                cyxwiz::CrossValidationSettings settings;
                settings.folds = 5;
                const auto o = cyxwiz::RunFittedModelCrossValidation(graph, settings);
                Check(o.ok && o.test_input && o.test_input_rows == want.at("test_rows").get<int64_t>() &&
                          o.test_rows_left_out == 0 && o.rows == want.at("pool_rows").get<int64_t>(),
                      "the folds: " + std::to_string(o.rows) + " rows, the separate Test input's " +
                          std::to_string(o.test_input_rows) + " rows left out" + (o.error.empty() ? "" : ": " + o.error));
                const auto card = cyxwiz::folds_view::BuildAllRowsCard(o);
                Check(Has(card.paragraph, "its separate Test input (299 rows), stay out of the fit and are scored by its "
                                          "C-index.") &&
                          !Has(card.paragraph, "no test rows") &&
                          Has(card.rows, "test rows from the Test input (299) kept out"),
                      "the card names the Test input the fit scores: " + card.paragraph + " | " + card.rows);
            }

            // "The graph changed since this run" reads the graph without the
            // Test input no fold reads: the fit's own load of it (a load can
            // give its dataset another name) and a change to it leave the
            // run standing; a change the folds read does not.
            {
                const auto read = cyxwiz::FoldsGraphWithoutTestInput(graph.nodes, graph.links);
                auto loaded = graph.nodes;
                auto edited = graph.nodes;
                for (auto& node : loaded)
                    if (node.name == "Test rows") node.parameters["dataset_name"] = "named_anew_by_its_load";
                for (auto& node : edited)
                    if (node.name == "Cox Model") node.parameters["penalizer"] = "0.5";
                const auto read_loaded = cyxwiz::FoldsGraphWithoutTestInput(loaded, graph.links);
                const auto read_edited = cyxwiz::FoldsGraphWithoutTestInput(edited, graph.links);
                Check(read && read->nodes.size() + 1 == graph.nodes.size() && read->links.size() + 1 == graph.links.size(),
                      "the graph the folds read leaves the Test input and its link out");
                Check(read && read_loaded &&
                          cyxwiz::ModelGraphHash(graph.nodes, graph.links) != cyxwiz::ModelGraphHash(loaded, graph.links) &&
                          cyxwiz::ModelGraphHash(read->nodes, read->links) ==
                              cyxwiz::ModelGraphHash(read_loaded->nodes, read_loaded->links),
                      "a Test input its load named anew is no change to the graph the folds read");
                Check(read && read_edited &&
                          cyxwiz::ModelGraphHash(read->nodes, read->links) !=
                              cyxwiz::ModelGraphHash(read_edited->nodes, read_edited->links),
                      "a changed Cox Model is a change to the graph the folds read");
            }

            // The Data Split's own test share: the fit's test rows are exactly
            // the rows the folds left out.
            {
                const fs::path full_file = work / "all_rows_full.parquet";
                Check(WriteParquet(full, full_file), "the reference rows written");
                registry.RegisterArrowTable(full, "all_rows_full");
                const nlohmann::json own_split = {{"seed", "42"}, {"train_ratio", "0.7"}, {"val_ratio", "0.15"},
                                                  {"test_ratio", "0.15"}};
                cyxwiz::GraphDocument own;
                Check(cyxwiz::ParseGraphDocument(
                          CoxModelGraph("all_rows_full", full_file, "", {}, 0, penalizer, own_split).dump(), own, error),
                      "the graph with a test share parses" + (error.empty() ? "" : ": " + error));
                const cyxwiz::CrossValidationGraph own_graph{own.nodes, own.links, roots};
                Check(!cyxwiz::FoldsGraphWithoutTestInput(own_graph.nodes, own_graph.links),
                      "a graph with no separate Test input: the folds read the whole graph");
                std::set<std::string> folded;
                cyxwiz::CrossValidationCallbacks callbacks;
                callbacks.on_fold_data = [&folded](const cyxwiz::CrossValidationFoldData& data) {
                    if (data.repeat != 1) return;
                    for (const auto& id : TextIds(data.held_out)) folded.insert(id);
                };
                cyxwiz::CrossValidationSettings settings;
                settings.folds = 5;
                const auto o = cyxwiz::RunFittedModelCrossValidation(own_graph, settings, callbacks);
                const auto full_ids = TextIds(full);
                Check(o.ok && !o.test_input && o.test_rows_left_out > 0 &&
                          static_cast<int64_t>(folded.size()) == o.rows &&
                          o.rows + o.test_rows_left_out == static_cast<int64_t>(full_ids.size()),
                      "the folds held out each of their " + std::to_string(folded.size()) + " rows once and left " +
                          std::to_string(o.test_rows_left_out) + " test rows out" + (o.error.empty() ? "" : ": " + o.error));
                const auto fit = cyxwiz::FitFittedModelOnAllRows(own_graph, "");
                Check(fit.ok && fit.rows == o.rows && fit.test_rows == o.test_rows_left_out,
                      "the fit: " + std::to_string(fit.rows) + " rows, " + std::to_string(fit.test_rows) + " test rows" +
                          (fit.error.empty() ? "" : ": " + fit.error));
                if (fit.ok && o.ok && fit.table) {
                    // The C-index of the rows the folds left out, worked out
                    // here from the fit's risks, must be the fit's own.
                    const auto ids = TextIds(fit.table);
                    const auto times = Doubles(fit.table, "duration"), events = Doubles(fit.table, "event"),
                               risks = Doubles(fit.table, "risk");
                    std::vector<double> t, e, r;
                    for (size_t i = 0; i < ids.size() && i < risks.size(); ++i) {
                        if (folded.count(ids[i])) continue;
                        t.push_back(times[i]);
                        e.push_back(events[i]);
                        r.push_back(risks[i]);
                    }
                    const auto left_out = cyxwiz::ConcordanceIndex(t, e, r, {});
                    Check(static_cast<int64_t>(t.size()) == fit.test_rows && left_out.index && fit.test_c_index &&
                              CloseC(*left_out.index, *fit.test_c_index),
                          "the fit scored the " + std::to_string(t.size()) + " rows the folds left out: C-index " +
                              (fit.test_c_index ? Num(*fit.test_c_index) : std::string("none")) + ", the left-out rows' " +
                              (left_out.index ? Num(*left_out.index) : std::string("none")));
                }
                // With the node Add to the graph puts after the Data Input
                // (Rows -> Cross-Validation -> Cox Model -> Split): the node
                // hands the rows on as they are, so it is the same fit, and
                // the run needs no repeating before it.
                {
                    nlohmann::json with_node = CoxModelGraph("all_rows_full", full_file, "", {}, 0, penalizer, own_split);
                    with_node["nodes"].push_back(
                        {{"id", 9},
                         {"type", static_cast<int>(gui::NodeType::CrossValidationNode)},
                         {"name", "Cross-Validation"},
                         {"parameters", cyxwiz::TrainingEvaluationOperator::ParametersFromSettings(
                                            false, settings, cyxwiz::TrainingEvaluationOperator::DefaultResultsTable(false))}});
                    with_node["links"][0]["to_node"] = 9;
                    with_node["links"].push_back({{"id", 9}, {"from_node", 9}, {"from_pin", 0}, {"from_pin_index", 0},
                                                  {"to_node", 2}, {"to_pin", 0}, {"to_pin_index", 0}, {"link_type", 0}});
                    cyxwiz::GraphDocument added;
                    Check(cyxwiz::ParseGraphDocument(with_node.dump(), added, error),
                          "the graph with the Cross-Validation node parses" + (error.empty() ? "" : ": " + error));
                    const auto same = cyxwiz::FitFittedModelOnAllRows({added.nodes, added.links, roots}, "");
                    Check(same.ok && fit.ok && same.rows == fit.rows && same.events == fit.events &&
                              same.test_rows == fit.test_rows && same.test_c_index && fit.test_c_index &&
                              CloseC(*same.test_c_index, *fit.test_c_index),
                          "the graph with the node Add to the graph puts in gives the same fit: " +
                              std::to_string(same.rows) + " rows, " + std::to_string(same.test_rows) + " test rows, C-index " +
                              (same.test_c_index ? Num(*same.test_c_index) : std::string("none")) +
                              (same.error.empty() ? "" : ": " + same.error));
                }
            }

            // A separate Validation input has nowhere to go.
            cyxwiz::GraphDocument with_validation;
            Check(cyxwiz::ParseGraphDocument(
                      CoxModelGraph("all_rows_pool", pool_file, "all_rows_test", test_file, 1, penalizer, split).dump(),
                      with_validation, error),
                  "the graph with a Validation input parses" + (error.empty() ? "" : ": " + error));
            const auto refused = cyxwiz::FitFittedModelOnAllRows({with_validation.nodes, with_validation.links, roots}, "");
            Check(!refused.ok && Has(refused.error, "separate Validation input"),
                  "a Data Split with a separate Validation input is refused in words: " + refused.error);
        }
    }

    fs::remove_all(work, ec);
    const std::string device_problem = cyxwiz::test::TrainingDeviceProblem();
    Check(device_problem.empty(), "every run on the requested device: " + device_problem);
    std::cout << (g_failures == 0 ? "cross-validation train on all rows: OK\n" : "cross-validation train on all rows: FAILED\n");
    return g_failures == 0 ? 0 : 1;
}
