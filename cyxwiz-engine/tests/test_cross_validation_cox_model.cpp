// Cross-validation of a Cox Model graph (TOFIX272 272.3): a graph with no
// loss whose Data Split's training rows come through a Cox Model node (rows
// -> Cox Model -> Data Split) trains nothing. Each fold runs the steps before
// the Data Split again with its marks (the Cox Model fits the fold's training
// rows only) and scores the risk of the rows it holds out by the C-index.
//  - Against lifelines (reference/generate_cross_validation_cox_model_fixtures.py):
//    the same rows and given folds (repeats 1 and 3 of the oracle's draw),
//    penalizer 0 and 0.1, each fold's held-out C-index, plain and inside the
//    strata of `variant`, within 1e-6, and the coefficients (read back from
//    the fold's risk column) within 1e-6 + 1e-6 |reference|; the row and
//    event counts exact.
//  - A column with one value in a fold's training rows is left out of that
//    fold's fit (coefficient 0): the fold matches lifelines without it, and
//    the result's note names the fold and the column.
//  - Missing events dropped (Row Filter) or filled (Missing Value) before
//    the Cox Model, the Data Split stratified: the rows are still marked (a
//    missing event is a stratum of its own), the Cox Model fits the Train
//    rows only and the folds plan and run.
//  - A Data Split that names its own Label Column (a classifier after it)
//    is stratified by that label, not the Cox Model's event; its own Event
//    column, when set, by that column. A Label Column that is the Cox
//    Model's time column is not a class label: by the event.
//  - The same rule for the other model steps (TOFIX274 274.2c): a time to
//    event and a blend of risks by the event, classes and numbers by the
//    model's target when nothing names a label.
//  - A Rename step makes the Cox Model's event from the source's 'status'
//    (the Data Input's Event column): the graph's split and the folds keep
//    the shares of 'status'.
//  - The committed example graph: the graph's test rows stay out, no
//    validation part, no epochs, the published table and CSV hold no
//    best-epoch, validation-part, epoch or accuracy columns, repeats draw new
//    folds, a Cross-Validation node in the graph changes nothing, the Cox
//    Model's file is not written, and the refusals are in words.
#include "oracle/oracle_test.h"
#include "../src/core/arrow_dataset.h"
#include "../src/core/concordance_index.h"
#include "../src/core/cox_model.h"
#include "../src/core/cross_validation_folds.h"
#include "../src/core/cross_validation_presentation.h"
#include "../src/core/cross_validation_runner.h"
#include "../src/core/data_registry.h"
#include "../src/core/graph_document.h"
#include "../src/core/node_executors/training_evaluation_operator.h"
#include "../src/core/speaker_layers.h"
#include "../src/core/split_partitioning.h"
#include "../src/core/training_input_preparation.h"

#include <arrow/api.h>
#include <arrow/compute/api.h>
#include <arrow/csv/api.h>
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
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <utility>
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
double g_worst_c = 0.0, g_worst_coef = 0.0;

void Check(bool condition, const std::string& what) {
    std::cout << (condition ? "  ok   " : "  FAIL ") << what << "\n";
    if (!condition) ++g_failures;
}

std::string Num(double v, int decimals = 6) {
    char text[48];
    std::snprintf(text, sizeof(text), "%.*f", decimals, v);
    return text;
}

nlohmann::json ReadJson(const fs::path& path) {
    std::ifstream in(path);
    return nlohmann::json::parse(in);
}

// The oracle's rows plus its flag column, as a table.
std::shared_ptr<arrow::Table> OracleTable(const nlohmann::json& rows, const nlohmann::json& cox) {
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
    const auto number = [&](const char* name, const nlohmann::json& values) {
        arrow::DoubleBuilder b;
        for (const auto& v : values) (void)b.Append(v.get<double>());
        std::shared_ptr<arrow::Array> a;
        (void)b.Finish(&a);
        fields.push_back(arrow::field(name, arrow::float64()));
        arrays.push_back(a);
    };
    const auto whole = [&](const char* name, const nlohmann::json& values) {
        arrow::Int64Builder b;
        for (const auto& v : values) (void)b.Append(v.get<int64_t>());
        std::shared_ptr<arrow::Array> a;
        (void)b.Finish(&a);
        fields.push_back(arrow::field(name, arrow::int64()));
        arrays.push_back(a);
    };
    text("id");
    for (const char* name : {"x1", "x2", "x3"}) number(name, columns.at(name));
    whole("flag", cox.at("flag"));
    number("duration", columns.at("duration"));
    whole("event", columns.at("event"));
    text("group");
    text("variant");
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

// The files the graphs' Data Inputs read (a pipeline run loads its Data
// Input from its file, as a fold's run does), by dataset name.
std::map<std::string, fs::path> g_files;

// Data Input `dataset` -> <steps> -> Data Split (`split` shares) and nothing
// after it: a graph that trains nothing.
nlohmann::json StepsGraph(const std::string& dataset, const std::vector<Step>& steps, const nlohmann::json& split) {
    nlohmann::json nodes = nlohmann::json::array();
    nlohmann::json links = nlohmann::json::array();
    nodes.push_back({{"id", 1},
                     {"type", static_cast<int>(gui::NodeType::DataInput)},
                     {"name", "Rows"},
                     {"parameters", {{"dataset_name", dataset}, {"file_category", "tabular"}, {"label_column", "duration"},
                                     {"event_column", "event"}, {"source_type", "file"}, {"file_path", g_files[dataset].string()},
                                     {"file_type", g_files[dataset].extension() == ".csv" ? "csv" : "parquet"}}}});
    int id = 2;
    for (const auto& step : steps) {
        nodes.push_back({{"id", id}, {"type", static_cast<int>(step.type)}, {"name", step.name}, {"parameters", step.parameters}});
        links.push_back({{"id", id - 1}, {"from_node", id - 1}, {"from_pin", 100 + id}, {"from_pin_index", 0}, {"to_node", id},
                         {"to_pin", 200 + id}, {"to_pin_index", 0}, {"link_type", 0}});
        ++id;
    }
    nodes.push_back({{"id", id}, {"type", static_cast<int>(gui::NodeType::DataSplit)}, {"name", "Split"}, {"parameters", split}});
    links.push_back({{"id", id - 1}, {"from_node", id - 1}, {"from_pin", 100 + id}, {"from_pin_index", 0}, {"to_node", id},
                     {"to_pin", 200 + id}, {"to_pin_index", 0}, {"link_type", 0}});
    return {{"version", "1.0"}, {"data_boundary_version", 2}, {"classical_tree_table_contract_version", 2},
            {"nodes", nodes}, {"links", links}};
}

Step CoxStep(const std::string& features, double penalizer, const std::string& model_path = "") {
    nlohmann::json p = {{"target_col", "duration"}, {"event_column", "event"}, {"feature_cols", features},
                        {"penalizer", Num(penalizer, 3)}, {"ties", "efron"}};
    if (!model_path.empty()) p["model_path"] = model_path;
    return {gui::NodeType::CoxModel, "Cox Model", p};
}

cyxwiz::GraphDocument Parse(const nlohmann::json& graph) {
    cyxwiz::GraphDocument document;
    std::string error;
    Check(cyxwiz::ParseGraphDocument(graph.dump(), document, error), "the graph parses" + (error.empty() ? "" : ": " + error));
    return document;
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

std::vector<std::string> Texts(const std::shared_ptr<arrow::Table>& table, const std::string& name) {
    std::vector<std::string> out;
    const auto column = table ? table->GetColumnByName(name) : nullptr;
    if (!column) return out;
    for (const auto& chunk : column->chunks()) {
        const auto values = std::static_pointer_cast<arrow::StringArray>(chunk);
        for (int64_t i = 0; i < values->length(); ++i) out.push_back(values->GetString(i));
    }
    return out;
}

// The coefficients behind a fold's risk column: risk = (x - mean) . coef on
// the features read as float32, so least squares of the risk on [x, 1] over
// the fold's rows gives them back exactly (to rounding).
std::vector<double> CoefficientsOfRisk(const std::vector<std::shared_ptr<arrow::Table>>& tables,
                                       const std::vector<std::string>& features) {
    const size_t d = features.size() + 1;
    std::vector<double> a(d * d, 0.0), rhs(d, 0.0);
    for (const auto& table : tables) {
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
    }
    // Gauss-Jordan with partial pivoting.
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

bool CloseC(double got, double want) {
    g_worst_c = std::max(g_worst_c, std::abs(got - want));
    return std::abs(got - want) <= 1e-6;
}

bool CloseCoef(double got, double want) {
    const double diff = std::abs(got - want);
    g_worst_coef = std::max(g_worst_coef, diff / (1e-6 + 1e-6 * std::abs(want)));
    return diff <= 1e-6 + 1e-6 * std::abs(want);
}

std::set<std::string> ColumnNames(const cyxwiz::CrossValidationOutcome& o) {
    std::set<std::string> names;
    for (const auto& column : cyxwiz::OutcomeColumns(o)) names.insert(column.name);
    return names;
}

// The project's files, less the source files' read cache (cache/ingestion:
// a Data Input's file read once, which the editor's own load writes too).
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

struct FoldTables {
    std::vector<cyxwiz::CrossValidationFoldData> folds;
    cyxwiz::CrossValidationCallbacks callbacks;
    FoldTables() {
        callbacks.on_fold_data = [this](const cyxwiz::CrossValidationFoldData& data) { folds.push_back(data); };
    }
};

// One oracle run (a fold set, a penalizer, the features) against lifelines.
void CheckOracleRun(const nlohmann::json& expected, const nlohmann::json& cox, const cyxwiz::StepRunRoots& roots,
                    const std::string& dataset) {
    const int repeat = expected.at("repeat").get<int>();
    const double penalizer = expected.at("penalizer").get<double>();
    std::vector<std::string> features;
    std::string feature_list;
    for (const auto& f : expected.at("features")) {
        features.push_back(f.get<std::string>());
        feature_list += (feature_list.empty() ? "" : ",") + features.back();
    }
    const std::string what = "repeat " + std::to_string(repeat) + "'s folds, penalizer " + Num(penalizer, 1) + ", features " + feature_list;
    std::cout << what << "\n";
    const auto& graph_json = cox.at("graph");
    const auto document = Parse(StepsGraph(dataset, {CoxStep(feature_list, penalizer)},
                                           {{"seed", "42"},
                                            {"train_ratio", Num(graph_json.at("train_ratio").get<double>(), 2)},
                                            {"val_ratio", Num(graph_json.at("val_ratio").get<double>(), 2)},
                                            {"test_ratio", Num(graph_json.at("test_ratio").get<double>(), 2)}}));
    const cyxwiz::CrossValidationGraph graph{document.nodes, document.links, roots};
    cyxwiz::CrossValidationSettings settings;
    settings.folds = 5;
    settings.fold_of_row = cox.at("fold_sets").at(std::to_string(repeat)).get<std::vector<int>>();
    for (const std::string& strata : {std::string(), cox.at("strata_column").get<std::string>()}) {
        settings.strata_column = strata;
        FoldTables seen;
        const auto o = cyxwiz::RunFittedModelCrossValidation(graph, settings, seen.callbacks);
        const std::string mode = strata.empty() ? "plain" : "inside the strata of " + strata;
        Check(o.ok && o.runs.size() == 5 && o.kind == cyxwiz::CrossValidationTarget::TimeToEvent && !o.validation_part,
              what + ", " + mode + ": five folds scored by the C-index, no validation part" + (o.error.empty() ? "" : ": " + o.error));
        if (!o.ok || o.runs.size() != 5) continue;
        for (size_t k = 0; k < 5; ++k) {
            const auto& want = expected.at("folds").at(k);
            const auto& run = o.runs[k];
            const std::string fold = what + ", fold " + std::to_string(k + 1) + " " + mode;
            Check(run.fold == static_cast<int>(k) + 1 && run.train_rows == want.at("train_rows").get<int64_t>() &&
                      run.fit_val_rows == 0 && run.val_rows == want.at("val_rows").get<int64_t>() &&
                      run.val.events == want.at("val_events").get<int64_t>() && run.epochs == 0 && run.best_epoch == 0,
                  fold + ": rows " + std::to_string(run.train_rows) + " / " + std::to_string(run.val_rows) + " (" +
                      std::to_string(run.val.events) + " events) as lifelines', no epochs");
            const double want_c = (strata.empty() ? want.at("c_index") : want.at("c_index_strata")).get<double>();
            Check(run.val.c_index && CloseC(*run.val.c_index, want_c),
                  fold + ": C-index " + (run.val.c_index ? Num(*run.val.c_index) : std::string("none")) + ", lifelines " + Num(want_c));
            if (!strata.empty()) {
                bool strata_ok = run.val.strata.size() == want.at("strata").size();
                for (const auto& s : run.val.strata)
                    strata_ok = strata_ok && want.at("strata").contains(s.stratum) && s.index &&
                                CloseC(*s.index, want.at("strata").at(s.stratum).get<double>());
                Check(strata_ok, fold + ": each stratum's C-index as lifelines'");
                continue;
            }
            // The coefficients, from the fold's risk on all its rows.
            if (k < seen.folds.size()) {
                const auto coef = CoefficientsOfRisk({seen.folds[k].train, seen.folds[k].held_out}, features);
                bool coef_ok = coef.size() == features.size();
                std::string text;
                for (size_t f = 0; coef_ok && f < features.size(); ++f) {
                    const double ref = want.at("coef").at(features[f]).get<double>();
                    coef_ok = CloseCoef(coef[f], ref) && coef_ok;
                    text += " " + features[f] + " " + Num(coef[f]) + " (" + Num(ref) + ")";
                }
                Check(coef_ok, fold + ": coefficients as lifelines':" + text);
                const bool left = !want.at("left_out").empty();
                const std::string note = cyxwiz::folds_view::BuildCrossValidationView(o).note;
                if (left)
                    Check(note.find("Fold " + std::to_string(k + 1)) != std::string::npos &&
                              note.find("'" + want.at("left_out").at(0).get<std::string>() + "'") != std::string::npos,
                          fold + ": the result's note names the fold and the column left out: " + note);
            }
        }
    }
}

std::shared_ptr<arrow::Table> ReadCsv(const fs::path& path) {
    auto file = arrow::io::ReadableFile::Open(path.string());
    if (!file.ok()) return nullptr;
    auto reader = arrow::csv::TableReader::Make(arrow::io::default_io_context(), *file, arrow::csv::ReadOptions::Defaults(),
                                                arrow::csv::ParseOptions::Defaults(), arrow::csv::ConvertOptions::Defaults());
    if (!reader.ok()) return nullptr;
    auto table = (*reader)->Read();
    return table.ok() ? *table : nullptr;
}

}  // namespace

int main() {
    if (!cyxwiz::test::BeginOracleTest("test_cross_validation_cox_model")) return 1;
    const fs::path work = fs::temp_directory_path() / "cyxwiz_cross_validation_cox_model";
    std::error_code ec;
    fs::remove_all(work, ec);
    fs::create_directories(work / "project");
    const cyxwiz::StepRunRoots roots{(work / "project").string(), (work / "project" / "artifacts").string(),
                                     (work / "project" / "exports").string(),
                                     (work / "project" / "cache" / "ingestion").string()};
    auto& registry = cyxwiz::DataRegistry::Instance();

    // ---- Against lifelines ----
    const auto cox = ReadJson(CYXWIZ_CROSS_VALIDATION_COX_FIXTURE);
    const auto rows = ReadJson(CYXWIZ_CROSS_VALIDATION_TTE_FIXTURE);
    std::cout << "oracle: " << cox.at("oracle").at("name").get<std::string>() << " "
              << cox.at("oracle").at("lifelines").get<std::string>() << "\n";
    {
        const auto table = OracleTable(rows, cox);
        g_files["cox_rows"] = work / "cox_rows.parquet";
        Check(WriteParquet(table, g_files["cox_rows"]), "the oracle's rows written");
        registry.RegisterArrowTable(table, "cox_rows");
    }
    for (const auto& run : cox.at("runs")) CheckOracleRun(run, cox, roots, "cox_rows");
    std::cout << "A column with one value in a fold's training rows\n";
    CheckOracleRun(cox.at("left_out"), cox, roots, "cox_rows");
    {
        // lifelines' own cross-validation on folds it draws itself: a figure
        // to read beside the folds above, not compared.
        const auto& sanity = cox.at("lifelines_k_fold");
        std::cout << "  (lifelines' own k_fold_cross_validation on its own folds, not compared: " << Num(sanity.at("mean"), 4)
                  << " +- " << Num(sanity.at("sd"), 4) << ")\n";
    }

    // ---- The committed example graph ----
    std::cout << "The example graph (rows -> Cox Model -> Data Split 70 / 15 / 15)\n";
    const fs::path folder = fs::path(CYXWIZ_EXAMPLES_DIR) / "cyxgraph" / "time_to_event";
    cyxwiz::GraphDocument example;
    {
        std::ifstream in(folder / "time_to_event_cox_model.cyxgraph");
        std::stringstream text;
        text << in.rdbuf();
        std::string error;
        Check(cyxwiz::ParseGraphDocument(text.str(), example, error), "the example parses" + (error.empty() ? "" : ": " + error));
    }
    const auto csv = ReadCsv(folder / "time_to_event.csv");
    Check(csv && csv->num_rows() == 1500, "the example's rows read");
    std::string example_dataset;
    for (auto& node : example.nodes) {
        if (node.type == gui::NodeType::DataInput) {
            example_dataset = node.parameters["dataset_name"];
            node.parameters["file_path"] = (folder / "time_to_event.csv").string();
        }
        // A model file the user named: the folds must not write it.
        if (node.type == gui::NodeType::CoxModel) node.parameters["model_path"] = (work / "project" / "cox.cyxclassic.json").string();
    }
    if (csv) registry.RegisterArrowTable(csv, example_dataset);
    g_files[example_dataset] = folder / "time_to_event.csv";
    const auto step = cyxwiz::FittedModelStepOf(example.nodes, example.links);
    Check(step && step->risk_column == "risk" && step->time_column == "duration" && step->event_column == "event",
          "the example is a fitted-model graph: its Cox Model's risk, time and event");
    const cyxwiz::CrossValidationGraph example_graph{example.nodes, example.links, roots};
    const auto project_before = Listing(work / "project");
    cyxwiz::CrossValidationSettings five;
    five.strata_column = "variant";
    FoldTables seen;
    const auto o = cyxwiz::RunFittedModelCrossValidation(example_graph, five, seen.callbacks);
    Check(o.ok && o.runs.size() == 5 && o.kind == cyxwiz::CrossValidationTarget::TimeToEvent && !o.validation_part &&
              o.strata_column == "variant",
          "5 folds by the C-index inside the strata, no validation part" + (o.error.empty() ? "" : ": " + o.error));
    if (csv) {
        // The graph's test rows by the shared split rule, as the pipeline run marks them.
        auto marked = cyxwiz::AddSplitPartitionColumn(
            csv, cyxwiz::SplitPartitionOptions{"duration", 0.7f, 0.15f, 0.15f, true, 7, false, "test", false});
        const auto parts = marked.ok() ? cyxwiz::PartitionValues(*marked) : std::vector<int8_t>{};
        const int64_t test = std::count(parts.begin(), parts.end(), int8_t{2});
        const auto events = Doubles(csv, "event");
        int64_t pool_events = 0;
        for (size_t i = 0; i < parts.size(); ++i)
            if (parts[i] != 2 && events[i] == 1.0) ++pool_events;
        Check(test > 200 && o.test_rows_left_out == test && o.rows == 1500 - test && o.events == pool_events,
              "the graph's " + std::to_string(test) + " test rows stay out: " + std::to_string(o.rows) + " rows used (" +
                  std::to_string(o.events) + " events)");
        const auto ids = Texts(csv, "id");
        std::set<std::string> test_ids, held_ids;
        for (size_t i = 0; i < parts.size(); ++i)
            if (parts[i] == 2) test_ids.insert(ids[i]);
        bool clean = seen.folds.size() == 5;
        for (const auto& data : seen.folds) {
            for (const auto& id : Texts(data.held_out, "id")) clean = clean && !test_ids.count(id) && held_ids.insert(id).second;
            for (const auto& id : Texts(data.train, "id")) clean = clean && !test_ids.count(id);
        }
        Check(clean && static_cast<int64_t>(held_ids.size()) == o.rows, "every row used is held out once, no test row ever");
    }
    for (size_t k = 0; k < o.runs.size() && k < seen.folds.size(); ++k) {
        // The fold's score is the C-index of its held-out rows' risk.
        const auto& held = seen.folds[k].held_out;
        const auto c = cyxwiz::ConcordanceIndex(Doubles(held, "duration"), Doubles(held, "event"), Doubles(held, "risk"),
                                                Texts(held, "variant"));
        const auto& run = o.runs[k];
        Check(c.index && run.val.c_index && std::abs(*c.index - *run.val.c_index) < 1e-12 && run.val.strata.size() == 2 &&
                  run.train_rows + run.val_rows == o.rows && run.fit_val_rows == 0,
              "fold " + std::to_string(k + 1) + ": C-index " + (run.val.c_index ? Num(*run.val.c_index, 4) : std::string("none")) +
                  " of its " + std::to_string(run.val_rows) + " held-out rows' risk, inside each variant");
        // Fitted on the fold's training rows: the training rows' risk is
        // centred on their own means, so it sums to 0.
        double sum = 0.0;
        for (const double r : Doubles(seen.folds[k].train, "risk")) sum += r;
        Check(std::abs(sum) < 1e-8 * static_cast<double>(run.train_rows),
              "fold " + std::to_string(k + 1) + ": the Cox Model fitted the fold's training rows (their risk sums to 0)");
    }
    const auto names = ColumnNames(o);
    Check(names.count("val_c_index") && names.count("val_events") && names.count("val_c_index_A") && names.count("repeat") &&
              !names.count("best_epoch") && !names.count("fit_val_rows") && !names.count("best_val_c_index") &&
              !names.count("epochs") && !names.count("val_accuracy"),
          "the published table: C-index, events and strata, no best-epoch, validation-part, epoch or accuracy column");
    const std::string csv_text = cyxwiz::folds_view::OutcomeCsv(o);
    Check(csv_text.find("val_c_index") != std::string::npos && csv_text.find("best_epoch") == std::string::npos &&
              csv_text.find("accuracy") == std::string::npos && csv_text.find("epochs") == std::string::npos,
          "Export CSV likewise");
    const auto view = cyxwiz::folds_view::BuildCrossValidationView(o);
    Check(view.headline.rfind("C-index ", 0) == 0 &&
              std::find(view.headers.begin(), view.headers.end(), "best epoch") == view.headers.end() &&
              std::find(view.headers.begin(), view.headers.end(), "C-index") != view.headers.end(),
          "the view: " + view.headline);
    Check(!fs::exists(work / "project" / "cox.cyxclassic.json") && Listing(work / "project") == project_before,
          "the folds wrote nothing in the project (not the Cox Model's file)");

    // Repeats draw new folds.
    cyxwiz::CrossValidationSettings repeated;
    repeated.repeats = 3;
    FoldTables repeated_seen;
    const auto r3 = cyxwiz::RunFittedModelCrossValidation(example_graph, repeated, repeated_seen.callbacks);
    bool distinct = r3.ok && r3.runs.size() == 15 && repeated_seen.folds.size() == 15;
    for (size_t i = 0; distinct && i < 5; ++i) distinct = Texts(repeated_seen.folds[i].held_out, "id") != Texts(repeated_seen.folds[i + 5].held_out, "id");
    Check(distinct && r3.runs.back().repeat == 3 && r3.strata_column.empty(),
          "5 folds x 3 repeats: 15 folds, each repeat its own, no strata unless asked" + (r3.error.empty() ? "" : ": " + r3.error));

    // A Cross-Validation node in the graph holds the settings; data passes
    // through it: Rows -> Cross-Validation -> Cox Model -> Data Split.
    {
        const auto params = cyxwiz::TrainingEvaluationOperator::ParametersFromSettings(false, five, "cross_validation_results");
        nlohmann::json cox_params = nlohmann::json::object(), split_params = nlohmann::json::object();
        for (const auto& node : example.nodes) {
            if (node.type == gui::NodeType::CoxModel)
                for (const auto& [key, value] : node.parameters) cox_params[key] = value;
            if (node.type == gui::NodeType::DataSplit)
                for (const auto& [key, value] : node.parameters) split_params[key] = value;
        }
        auto with_node = Parse(StepsGraph(example_dataset,
                                          {{gui::NodeType::CrossValidationNode, "Cross-Validation", nlohmann::json(params)},
                                           {gui::NodeType::CoxModel, "Cox Model", cox_params}},
                                          split_params));
        // The example's Data Input as it is (its file's header and types).
        for (auto& node : with_node.nodes)
            if (node.type == gui::NodeType::DataInput)
                for (const auto& source : example.nodes)
                    if (source.type == gui::NodeType::DataInput) node.parameters = source.parameters;
        cyxwiz::CrossValidationSettings from_node;
        std::string table, error;
        Check(cyxwiz::TrainingEvaluationOperator::SettingsFromParameters(false, params, from_node, table, error),
              "the node's settings read: " + error);
        const cyxwiz::CrossValidationGraph node_graph{with_node.nodes, with_node.links, roots};
        const auto n = cyxwiz::RunFittedModelCrossValidation(node_graph, from_node);
        bool same = n.ok && o.ok && n.runs.size() == o.runs.size();
        for (size_t k = 0; same && k < n.runs.size(); ++k)
            same = n.runs[k].val.c_index && o.runs[k].val.c_index && std::abs(*n.runs[k].val.c_index - *o.runs[k].val.c_index) < 1e-12;
        Check(same && cyxwiz::FittedModelStepOf(with_node.nodes, with_node.links).has_value(),
              "with a Cross-Validation node in the graph: the same folds and scores" + (n.error.empty() ? "" : ": " + n.error));
    }

    // ---- Data steps before the Cox Model ----
    // The source table again, with one of its columns replaced or renamed.
    const auto source_with = [&](const std::string& name, const std::shared_ptr<arrow::Table>& table) {
        g_files[name] = work / (name + ".parquet");
        Check(WriteParquet(table, g_files[name]), "'" + name + "' written");
        registry.RegisterArrowTable(table, name);
    };
    const nlohmann::json all_train = {{"seed", "42"}, {"train_ratio", "1"}, {"val_ratio", "0"}, {"test_ratio", "0"}};
    std::cout << "Missing Value (mean of x2) -> Cox Model -> Data Split\n";
    {
        // x2 is missing on every 7th row: each fold's fill is the mean of its
        // own training rows (the fold's marks reach the step), not the table's.
        const auto base = OracleTable(rows, cox);
        const auto x2 = Doubles(base, "x2");
        const auto ids = Texts(base, "id");
        arrow::DoubleBuilder gaps;
        std::map<std::string, double> original;  // id -> x2, NaN when missing
        for (size_t i = 0; i < x2.size(); ++i) {
            const bool missing = i % 7 == 3;
            (void)(missing ? gaps.AppendNull() : gaps.Append(x2[i]));
            original[ids[i]] = missing ? NAN : x2[i];
        }
        std::shared_ptr<arrow::Array> gap_array;
        (void)gaps.Finish(&gap_array);
        source_with("cox_gaps", *base->SetColumn(base->schema()->GetFieldIndex("x2"), arrow::field("x2", arrow::float64()),
                                                 std::make_shared<arrow::ChunkedArray>(gap_array)));
        const auto document = Parse(StepsGraph(
            "cox_gaps", {{gui::NodeType::FillMissingValues, "Missing Value", {{"strategy", "mean"}, {"columns", "x2"}}},
                         CoxStep("x1,x2,x3", 0.1)},
            all_train));
        std::vector<cyxwiz::CrossValidationFoldData> folds;
        cyxwiz::CrossValidationCallbacks callbacks;
        callbacks.on_fold_data = [&folds](const cyxwiz::CrossValidationFoldData& data) { folds.push_back(data); };
        cyxwiz::CrossValidationSettings settings;
        settings.seed = 9;
        const auto r = cyxwiz::RunFittedModelCrossValidation(cyxwiz::CrossValidationGraph{document.nodes, document.links, roots},
                                                             settings, callbacks);
        Check(r.ok && folds.size() == 5, "five folds with a Missing Value step before the Cox Model" +
                                             (r.error.empty() ? "" : ": " + r.error));
        double pool_sum = 0.0;
        int pool_count = 0;
        for (const auto& [id, value] : original)
            if (!std::isnan(value)) pool_sum += value, ++pool_count;
        const double pool_mean = pool_count ? pool_sum / pool_count : NAN;
        bool every_fill_its_own = !folds.empty(), any_differs = false;
        std::string fills;
        for (const auto& data : folds) {
            double sum = 0.0;
            int count = 0;
            for (const auto& id : Texts(data.train, "id"))
                if (!std::isnan(original[id])) sum += original[id], ++count;
            const double fold_mean = count ? sum / count : NAN;
            const auto held_ids = Texts(data.held_out, "id");
            const auto held_x2 = Doubles(data.held_out, "x2");
            int filled = 0;
            for (size_t i = 0; i < held_ids.size() && i < held_x2.size(); ++i) {
                if (!std::isnan(original[held_ids[i]])) continue;
                ++filled;
                every_fill_its_own = every_fill_its_own && std::abs(held_x2[i] - fold_mean) < 1e-9;
            }
            every_fill_its_own = every_fill_its_own && filled > 0;
            any_differs = any_differs || std::abs(fold_mean - pool_mean) > 1e-6;
            fills += " " + Num(fold_mean, 5);
        }
        Check(every_fill_its_own && any_differs,
              "each fold's held-out gaps are filled with the mean of that fold's training rows:" + fills + " (all rows " +
                  Num(pool_mean, 5) + ")");
    }
    std::cout << "Columns the steps make (Rename Columns before the Cox Model)\n";
    {
        // The source names the time 'days', the event 'status' and the
        // strata 'kind'; a Rename Columns step gives the Cox Model and the
        // C-index their names. Only the fold's table has them: the folds are
        // drawn without the event's shares (said in the log), and the time,
        // event and strata are read from each fold's table.
        const auto base = OracleTable(rows, cox);
        std::vector<std::string> source_names = base->schema()->field_names();
        for (auto& name : source_names)
            name = name == "duration" ? "days" : name == "event" ? "status" : name == "variant" ? "kind" : name;
        source_with("cox_renamed", *base->RenameColumns(source_names));
        auto graph = StepsGraph("cox_renamed",
                                {{gui::NodeType::RenameColumns, "Rename", {{"mapping", "days:duration,status:event,kind:variant"}}},
                                 CoxStep("x1,x2,x3", 0.1)},
                                all_train);
        graph["nodes"][0]["parameters"]["label_column"] = "days";
        graph["nodes"][0]["parameters"]["event_column"] = "status";
        const auto document = Parse(graph);
        cyxwiz::CrossValidationSettings settings;
        settings.strata_column = "variant";
        const auto r = cyxwiz::RunFittedModelCrossValidation(cyxwiz::CrossValidationGraph{document.nodes, document.links, roots},
                                                             settings);
        int64_t events = 0;
        bool strata = r.ok && r.runs.size() == 5;
        for (const auto& run : r.runs) {
            events += run.val.events;
            strata = strata && run.val.c_index && run.val.strata.size() == 2;
        }
        Check(strata && r.events == events && r.strata_column == "variant",
              "the time, event and strata columns a step makes are read from each fold's table (" + std::to_string(events) +
                  " events held out)" + (r.error.empty() ? "" : ": " + r.error));
    }
    std::cout << "A Cox Model graph's stratified Data Split\n";
    {
        // Stratified: by the Cox Model's event column (owner D7), as a Cox
        // Loss graph is by its event column; the Data Input names none here.
        auto graph = StepsGraph("cox_rows", {CoxStep("x1,x2,x3", 0.1)}, {{"stratified", "true"}, {"seed", "42"}});
        graph["nodes"][0]["parameters"].erase("event_column");
        const auto document = Parse(graph);
        const auto policy = cyxwiz::TrainingSplitPolicyOf(document.nodes, document.links);
        Check(policy && policy->stratified && policy->stratify_column == "event" && !policy->continuous_target,
              "a Cox Model graph's stratified Data Split keeps each part's share of events (the Cox Model's event column)" +
                  (policy ? " (stratified by '" + policy->stratify_column + "')" : std::string()));
    }
    std::cout << "A Cox Model graph whose Data Split names its own label\n";
    {
        // rows -> Cox Model -> Data Split (Label Column 'group') -> Random
        // Forest: the Split's own label decides its strata, not the Cox
        // Model's event; the Split's own Event column, when it names one,
        // still keeps the event shares.
        auto graph = StepsGraph("cox_rows", {CoxStep("x1,x2,x3", 0.1)},
                                {{"stratified", "true"}, {"seed", "42"}, {"label_column", "group"}});
        graph["nodes"].push_back({{"id", 10}, {"type", static_cast<int>(gui::NodeType::RandomForestClassifier)},
                                  {"name", "Forest"}, {"parameters", {{"label_column", "group"}}}});
        graph["links"].push_back({{"id", 20}, {"from_node", 3}, {"from_pin", 103}, {"from_pin_index", 0}, {"to_node", 10},
                                  {"to_pin", 210}, {"to_pin_index", 0}, {"link_type", 0}});
        const auto by_label = Parse(graph);
        const auto policy = cyxwiz::TrainingSplitPolicyOf(by_label.nodes, by_label.links);
        Check(policy && policy->stratified && policy->stratify_column.empty() && policy->label_column == "group",
              "the Data Split's own Label Column keeps the class shares" +
                  (policy ? " (stratified by '" + (policy->stratify_column.empty() ? policy->label_column : policy->stratify_column) + "')"
                          : std::string()));
        graph["nodes"][2]["parameters"]["event_column"] = "event";
        const auto by_event = Parse(graph);
        const auto event_policy = cyxwiz::TrainingSplitPolicyOf(by_event.nodes, by_event.links);
        Check(event_policy && event_policy->stratify_column == "event",
              "the Data Split's own Event column keeps the event shares, over its label");
        // The Cox Model's time column as the Split's label: one group per
        // distinct time is no stratum, so by the Cox Model's event.
        graph["nodes"][2]["parameters"].erase("event_column");
        graph["nodes"][2]["parameters"]["label_column"] = "duration";
        const auto by_time = Parse(graph);
        const auto time_policy = cyxwiz::TrainingSplitPolicyOf(by_time.nodes, by_time.links);
        Check(time_policy && time_policy->stratify_column == "event",
              "a Data Split whose label is the Cox Model's time column keeps the event shares" +
                  (time_policy ? " (stratified by '" + time_policy->stratify_column + "')" : std::string()));
    }
    std::cout << "The stratified Data Split of the other model steps, and of a blend\n";
    {
        // The same rule for every fitted model step (TOFIX274 274.2c). The
        // Data Input names no label and no event unless a case says so.
        const auto graph_of = [](const std::vector<Step>& steps, const nlohmann::json& input) {
            auto graph = StepsGraph("cox_rows", steps, {{"stratified", "true"}, {"seed", "42"}});
            auto& source = graph["nodes"][0]["parameters"];
            source.erase("label_column");
            source.erase("event_column");
            source.update(input);
            return graph;
        };
        const auto policy_of = [](const nlohmann::json& graph) {
            const auto document = Parse(graph);
            return cyxwiz::TrainingSplitPolicyOf(document.nodes, document.links);
        };
        const auto said = [](const std::optional<cyxwiz::TrainingSplitPolicy>& policy) {
            return policy ? " (label '" + policy->label_column + "', event '" + policy->stratify_column + "'" +
                                (policy->continuous_target ? ", by quantile bins)" : ")")
                          : std::string(" (no policy)");
        };
        const auto trees = [](const std::string& objective, const std::string& target) {
            nlohmann::json p = {{"objective", objective}, {"target_col", target}, {"feature_cols", "x1,x2"},
                                {"prediction_col", "answer"}};
            if (objective == "time_to_event") p["event_column"] = "event";
            return Step{gui::NodeType::GradientBoostingClassifier, "Trees", p};
        };
        const Step tree{gui::NodeType::DecisionTreeClassifier, "Tree",
                        {{"target_col", "group"}, {"feature_cols", "x1,x2"}, {"prediction_col", "answer"}}};
        const Step neighbours{gui::NodeType::KNNClassifier, "Neighbours",
                              {{"target_col", "group"}, {"feature_cols", "x1,x2"}, {"prediction_col", "answer"}}};
        const Step blend{gui::NodeType::CombinePredictions, "Blend", {{"columns", "risk, answer"}, {"output_col", "mix"}}};
        const nlohmann::json none = nlohmann::json::object();

        const auto by_event = [&](const std::vector<Step>& steps, const std::string& what) {
            const auto policy = policy_of(graph_of(steps, none));
            Check(policy && policy->stratified && policy->stratify_column == "event" && !policy->continuous_target,
                  what + " keeps each part's share of events" + said(policy));
        };
        by_event({trees("time_to_event", "duration")}, "Gradient Boosting with a time to event");
        by_event({CoxStep("x1,x2,x3", 0.1), trees("time_to_event", "duration"), blend}, "a blend of two risks");
        const auto by_label = [&](const std::vector<Step>& steps, const nlohmann::json& input, const std::string& label,
                                  bool bins, const std::string& what) {
            const auto policy = policy_of(graph_of(steps, input));
            Check(policy && policy->stratified && policy->stratify_column.empty() && policy->label_column == label &&
                      policy->continuous_target == bins,
                  what + said(policy));
        };
        by_label({trees("classes", "group")}, none, "group", false, "Gradient Boosting with classes keeps its target's shares");
        by_label({tree}, none, "group", false, "a Decision Tree keeps its target's shares");
        by_label({trees("numbers", "x3")}, none, "x3", true, "Gradient Boosting with numbers keeps its target's quantile bins");
        by_label({tree}, {{"label_column", "variant"}}, "variant", false, "a label the Data Input names wins");
        by_label({trees("numbers", "x3")}, {{"label_column", "variant"}}, "variant", false,
                 "and wins over the target of a model of numbers");
        by_label({neighbours}, none, "", false, "a step that learns from every row gives the split no label");

        // The model's target is no choice of the Data Split's: a source column
        // the rule cannot read (a step after it makes it a number) leaves the
        // rows unstratified and does not stop the run.
        const auto text_rows = [] {
            arrow::StringBuilder text;
            arrow::DoubleBuilder number;
            for (int i = 0; i < 40; ++i) {
                Check(text.Append(std::to_string(i) + " kg").ok() && number.Append(i).ok(), "a row is added");
            }
            return arrow::Table::Make(arrow::schema({arrow::field("weight", arrow::utf8()), arrow::field("x3", arrow::float64())}),
                                      {*text.Finish(), *number.Finish()});
        }();
        const auto marks = [&](const cyxwiz::TrainingSplitPolicy& policy) {
            const auto split = cyxwiz::SplitOptionsOf(policy, *text_rows, "Test");
            return std::pair{split.stratified, cyxwiz::AddSplitPartitionColumn(text_rows, split).ok()};
        };
        const auto by_model = policy_of(graph_of({trees("numbers", "weight")}, none));
        Check(by_model && by_model->shares_by_model && marks(*by_model) == std::pair{false, true},
              "a numbers target that is text at the source leaves the split unstratified" + said(by_model));
        const auto read = policy_of(graph_of({trees("numbers", "x3")}, none));
        Check(read && marks(*read) == std::pair{true, true}, "one that is a number there is kept by its quantile bins" + said(read));
        const auto kept = cyxwiz::TrainingSplitPolicyFromJson({{"training_split", cyxwiz::TrainingSplitPolicyJson(*by_model)}});
        Check(kept && kept->shares_by_model && kept->continuous_target, "the pipeline's own copy of the policy says so too");
        auto asked = *by_model;
        asked.shares_by_model = false;
        Check(marks(asked) == std::pair{true, false}, "a label somebody named is refused as before when it cannot be read");
        // The same for an event only the model step names; one the Data Input
        // names too is asked for by the user.
        const auto event = policy_of(graph_of({trees("time_to_event", "duration")}, none));
        const auto named_event = policy_of(graph_of({trees("time_to_event", "duration")}, {{"event_column", "event"}}));
        const auto other_event = policy_of(graph_of({trees("time_to_event", "duration")}, {{"event_column", "died"}}));
        Check(event && event->shares_by_model && named_event && !named_event->shares_by_model &&
                  named_event->stratify_column == "event" && other_event && !other_event->shares_by_model &&
                  other_event->stratify_fallback_column == "died",
              "an event the Data Input names is not the model's alone" + said(named_event));
        // Parts of whole classes ask for a label of their own.
        auto whole = graph_of({trees("numbers", "x3")}, none);
        whole["nodes"][2]["parameters"][cyxwiz::kSplitPartsOfParameter] = cyxwiz::kSplitPartsOfClasses;
        const auto parts = policy_of(whole);
        Check(parts && parts->whole_classes && parts->label_column.empty(),
              "parts of whole classes do not take the model's target as their classes" + said(parts));

        auto named = graph_of({tree}, none);
        named["nodes"][2]["parameters"]["label_column"] = "variant";
        const auto own = policy_of(named);
        Check(own && own->stratify_column.empty() && own->label_column == "variant" && !own->continuous_target,
              "a label the Data Split names wins" + said(own));
        auto trains = graph_of({tree}, none);
        trains["nodes"].push_back({{"id", 10}, {"type", static_cast<int>(gui::NodeType::CrossEntropyLoss)}, {"name", "Loss"},
                                   {"parameters", none}});
        const auto trained = policy_of(trains);
        Check(trained && trained->stratify_column.empty() && trained->label_column.empty() && !trained->continuous_target,
              "a graph that trains is split as before: the tree before its Data Split names no label" + said(trained));
    }
    std::cout << "Columns the steps rename: the Data Input's Event column keeps the shares\n";
    {
        // The Cox Model reads 'event', which a Rename step makes from the
        // source's 'status' (the Data Input's Event column): the graph's split
        // and the folds keep the shares of 'status' rather than none.
        auto graph = StepsGraph("cox_renamed",
                                {{gui::NodeType::RenameColumns, "Rename", {{"mapping", "days:duration,status:event,kind:variant"}}},
                                 CoxStep("x1,x2,x3", 0.1)},
                                {{"stratified", "true"}, {"seed", "42"}});
        graph["nodes"][0]["parameters"]["label_column"] = "days";
        graph["nodes"][0]["parameters"]["event_column"] = "status";
        const auto document = Parse(graph);
        constexpr int kCoxNode = 3;
        const auto prepared = cyxwiz::PrepareStepResult(document.nodes, document.links, kCoxNode, registry, roots,
                                                        cyxwiz::MaterializationCacheConfig{});
        const auto made = prepared.ok ? registry.GetArrowDataset(prepared.dataset) : nullptr;
        const auto parts = Doubles(made ? made->GetArrowTable() : nullptr, cyxwiz::kSplitPartitionColumn);
        const auto events = Doubles(made ? made->GetArrowTable() : nullptr, "event");
        const double share[3] = {0.8, 0.1, 0.1};
        double in_part[2][3] = {{0, 0, 0}, {0, 0, 0}}, of_kind[2] = {0, 0};
        for (size_t i = 0; i < parts.size() && i < events.size(); ++i) {
            const int kind = events[i] == 1.0 ? 1 : 0;
            in_part[kind][static_cast<size_t>(parts[i])] += 1;
            of_kind[kind] += 1;
        }
        bool kept = !parts.empty();
        for (int kind = 0; kind < 2; ++kind)
            for (int p = 0; p < 3; ++p) kept = kept && std::abs(in_part[kind][p] - of_kind[kind] * share[p]) <= 1.0;
        Check(kept, "the graph's split keeps each part's share of events by the Data Input's 'status' (events " +
                        Num(in_part[1][0], 0) + " / " + Num(in_part[1][1], 0) + " / " + Num(in_part[1][2], 0) + " of " +
                        Num(of_kind[1], 0) + ")" + (prepared.error.empty() ? "" : ": " + prepared.error));
        const auto r = cyxwiz::RunFittedModelCrossValidation(cyxwiz::CrossValidationGraph{document.nodes, document.links, roots},
                                                             cyxwiz::CrossValidationSettings{});
        bool even = r.ok && r.runs.size() == 5;
        std::string held;
        for (const auto& run : r.runs) {
            even = even && std::abs(static_cast<double>(run.val.events) - static_cast<double>(r.events) / 5.0) <= 1.0;
            held += " " + std::to_string(run.val.events);
        }
        Check(even, "and each fold holds out its share of the " + std::to_string(r.events) + " events:" + held +
                        (r.error.empty() ? "" : ": " + r.error));
    }
    std::cout << "Missing events dropped or filled before the Cox Model, Data Split stratified\n";
    {
        // A few rows have no event. The stratified split marks the source rows
        // before the step that drops or fills them: a missing event is a
        // stratum of its own (as in the folds' strata), so the rows are
        // marked, the Cox Model fits the Train rows only (its risk is the fit
        // on those rows) and the folds plan and run.
        const auto base = OracleTable(rows, cox);
        const auto event = Doubles(base, "event");
        arrow::Int64Builder holed;
        for (size_t i = 0; i < event.size(); ++i)
            (void)(i % 11 == 5 ? holed.AppendNull() : holed.Append(static_cast<int64_t>(event[i])));
        std::shared_ptr<arrow::Array> holed_array;
        (void)holed.Finish(&holed_array);
        source_with("cox_missing_events",
                    *base->SetColumn(base->schema()->GetFieldIndex("event"), arrow::field("event", arrow::int64()),
                                     std::make_shared<arrow::ChunkedArray>(holed_array)));
        const nlohmann::json stratified = {{"stratified", "true"}, {"seed", "42"}};
        const std::vector<std::pair<std::string, Step>> cleanings = {
            {"a Row Filter (event IS NOT EMPTY)", {gui::NodeType::FilterRows, "Drop Missing", {{"condition", "event IS NOT EMPTY"}}}},
            {"a Missing Value fill (mode of event)",
             {gui::NodeType::FillMissingValues, "Missing Value", {{"strategy", "mode"}, {"columns", "event"}}}}};
        for (const auto& [what, cleaning] : cleanings) {
            const auto document = Parse(StepsGraph("cox_missing_events", {cleaning, CoxStep("x1,x2,x3", 0.1)}, stratified));
            constexpr int kCoxNode = 3;
            const auto prepared = cyxwiz::PrepareStepResult(document.nodes, document.links, kCoxNode, registry, roots,
                                                            cyxwiz::MaterializationCacheConfig{});
            const auto made = prepared.ok ? registry.GetArrowDataset(prepared.dataset) : nullptr;
            const auto table = made ? made->GetArrowTable() : nullptr;
            const auto parts = Doubles(table, cyxwiz::kSplitPartitionColumn);
            // The fit on the result's Train rows, the features read as float32
            // as the Cox Model reads them: kept in float storage, as the step
            // keeps them. A cast inside the braced list below is not enough:
            // GCC 11.4 at -O3 drops that rounding (11.5, 12.4 and 13.2 keep
            // it), and the fit then differs from the step's by about 1e-8.
            const auto as_read = [](const std::vector<double>& values) {
                std::vector<float> rounded(values.size());
                for (size_t i = 0; i < values.size(); ++i) rounded[i] = static_cast<float>(values[i]);
                return rounded;
            };
            const auto x1 = as_read(Doubles(table, "x1")), x2 = as_read(Doubles(table, "x2")),
                       x3 = as_read(Doubles(table, "x3"));
            const auto times = Doubles(table, "duration"), events = Doubles(table, "event"), risk = Doubles(table, "risk");
            std::vector<std::vector<double>> all_x, train_x;
            std::vector<double> train_t, train_e;
            for (size_t i = 0; i < parts.size() && i < risk.size(); ++i) {
                all_x.push_back({x1[i], x2[i], x3[i]});
                if (parts[i] != 0.0) continue;
                train_x.push_back(all_x.back());
                train_t.push_back(times[i]);
                train_e.push_back(events[i]);
            }
            cyxwiz::CoxFitOptions options;
            options.penalizer = 0.1;
            const cyxwiz::CoxFit fit = cyxwiz::FitCoxModel(train_x, train_t, train_e, options);
            const auto want = fit.success ? cyxwiz::CoxLogPartialHazard(all_x, fit.coef, fit.mean)
                                          : std::vector<double>{};
            // The step's risk is that fit's: the same code on the same
            // numbers, so far inside the oracle's limit. And it is not the
            // fit on every row's (the two are far apart).
            const cyxwiz::CoxFit every = cyxwiz::FitCoxModel(all_x, times, events, options);
            const auto not_want = every.success ? cyxwiz::CoxLogPartialHazard(all_x, every.coef, every.mean)
                                                : std::vector<double>{};
            double worst = 0.0, apart = 0.0;
            for (size_t i = 0; i < want.size() && i < risk.size() && i < not_want.size(); ++i) {
                worst = (std::max)(worst, std::abs(want[i] - risk[i]));
                apart = (std::max)(apart, std::abs(not_want[i] - risk[i]));
            }
            char figures[96];
            std::snprintf(figures, sizeof(figures), "%.2e from that fit, %.2e from the fit on every row", worst, apart);
            const auto outcome = prepared.outcomes.find(kCoxNode);
            Check(prepared.ok && !parts.empty() && !want.empty() && want.size() == risk.size() &&
                      not_want.size() == risk.size() && worst <= 1e-9 && apart > 1e-4 && train_x.size() < parts.size() &&
                      outcome != prepared.outcomes.end() && outcome->second.find("Train C-index") != std::string::npos,
                  "with " + what + ": the rows are marked and the Cox Model fits the " + std::to_string(train_x.size()) +
                      " Train rows of " + std::to_string(parts.size()) + " (its risks are at most " + figures + "; " +
                      std::to_string(fit.iterations) + " iterations here; the step says: " +
                      (outcome != prepared.outcomes.end() ? outcome->second : std::string("nothing")) + ")" +
                      (prepared.error.empty() ? "" : ": " + prepared.error));
            const auto r = cyxwiz::RunFittedModelCrossValidation(
                cyxwiz::CrossValidationGraph{document.nodes, document.links, roots}, cyxwiz::CrossValidationSettings{});
            Check(r.ok && r.runs.size() == 5, "with " + what + ": the folds plan and run" + (r.error.empty() ? "" : ": " + r.error));
        }
    }

    // ---- Refusals, in words ----
    std::cout << "Refusals\n";
    {
        cyxwiz::CrossValidationSettings curve;
        curve.train_shares = {0.5, 1.0};
        const auto r = cyxwiz::RunFittedModelCrossValidation(example_graph, curve);
        Check(!r.ok && r.error.find("learning curve") != std::string::npos, "a learning curve: " + r.error);
        cyxwiz::CrossValidationSettings part;
        part.validation_part = cyxwiz::ValidationPart::On;
        const auto p = cyxwiz::RunFittedModelCrossValidation(example_graph, part);
        Check(!p.ok && p.error.find("validation part") != std::string::npos, "a validation part asked for: " + p.error);
        cyxwiz::CrossValidationSettings missing;
        missing.strata_column = "no_such_column";
        const auto m = cyxwiz::RunFittedModelCrossValidation(example_graph, missing);
        Check(!m.ok && m.error.find("'no_such_column'") != std::string::npos, "a strata column the table lacks: " + m.error);
    }
    {
        // Too few events for the folds (M7): 4 events in 40 rows, 5 folds.
        arrow::DoubleBuilder x, t;
        arrow::Int64Builder e;
        for (int i = 0; i < 40; ++i) {
            (void)x.Append(std::sin(i * 1.3));
            (void)t.Append(1.0 + i);
            (void)e.Append(i % 13 == 0 ? 1 : 0);
        }
        std::shared_ptr<arrow::Array> xa, ta, ea;
        (void)x.Finish(&xa);
        (void)t.Finish(&ta);
        (void)e.Finish(&ea);
        const auto few = arrow::Table::Make(arrow::schema({arrow::field("x1", arrow::float64()),
                                                           arrow::field("duration", arrow::float64()),
                                                           arrow::field("event", arrow::int64())}),
                                            {xa, ta, ea});
        g_files["few_events"] = work / "few_events.parquet";
        Check(WriteParquet(few, g_files["few_events"]), "the few-events rows written");
        registry.RegisterArrowTable(few, "few_events");
        const auto document = Parse(StepsGraph("few_events", {CoxStep("x1", 0.1)},
                                               {{"seed", "1"}, {"train_ratio", "1"}, {"val_ratio", "0"}, {"test_ratio", "0"}}));
        const auto r = cyxwiz::RunFittedModelCrossValidation(cyxwiz::CrossValidationGraph{document.nodes, document.links, roots}, {});
        Check(!r.ok && r.error.find("Too few events for 5 folds") != std::string::npos, "too few events: " + r.error);
    }
    {
        // An unset Time or Event column, said as what to do.
        for (const auto& [key, words] : {std::pair<std::string, std::string>{"event_column", "choose the Event column in the Cox Model"},
                                         std::pair<std::string, std::string>{"target_col", "choose the Time column in the Cox Model"}}) {
            auto graph = StepsGraph("cox_rows", {CoxStep("x1,x2,x3", 0.1)}, {{"seed", "42"}});
            graph["nodes"][1]["parameters"][key] = "";
            const auto document = Parse(graph);
            const auto r =
                cyxwiz::RunFittedModelCrossValidation(cyxwiz::CrossValidationGraph{document.nodes, document.links, roots}, {});
            Check(!r.ok && r.error.find(words) != std::string::npos, "no " + key + ": " + r.error);
        }
    }
    {
        // A Data Split whose parts are made of whole classes: the folds are
        // drawn from the rows, so it is refused, as a graph that trains is.
        const auto document = Parse(StepsGraph("cox_rows", {CoxStep("x1,x2,x3", 0.1)},
                                               {{"seed", "42"}, {"label_column", "variant"}, {"parts_of", "classes"}}));
        const auto r =
            cyxwiz::RunFittedModelCrossValidation(cyxwiz::CrossValidationGraph{document.nodes, document.links, roots}, {});
        Check(!r.ok && r.error.find("keeps whole classes apart") != std::string::npos &&
                  r.error.find("Parts are made of to Rows") != std::string::npos &&
                  r.error.find("train the graph") == std::string::npos,
              "a Data Split of whole classes: " + r.error);
    }
    {
        // A graph that trains (a loss after the Split) is not a fitted-model graph.
        auto hybrid = StepsGraph("cox_rows", {CoxStep("x1,x2,x3", 0.1)}, {{"seed", "42"}});
        hybrid["nodes"].push_back({{"id", 10}, {"type", static_cast<int>(gui::NodeType::CoxLoss)}, {"name", "Cox Loss"},
                                   {"parameters", nlohmann::json::object()}});
        const auto document = Parse(hybrid);
        Check(!cyxwiz::FittedModelStepOf(document.nodes, document.links).has_value(), "a graph with a loss trains: not fitted-model");
        const auto r = cyxwiz::RunFittedModelCrossValidation(cyxwiz::CrossValidationGraph{document.nodes, document.links, roots}, {});
        Check(!r.ok && r.error.find("loss") != std::string::npos, "and is refused here in words: " + r.error);
    }

    std::printf("worst C-index difference %.2e (limit 1e-6); worst coefficient difference %.2e of its limit\n", g_worst_c,
                g_worst_coef);
    fs::remove_all(work, ec);
    std::cout << (g_failures == 0 ? "cross-validation of a Cox Model graph: OK\n" : "cross-validation of a Cox Model graph: FAILED\n");
    return g_failures == 0 ? 0 : 1;
}
