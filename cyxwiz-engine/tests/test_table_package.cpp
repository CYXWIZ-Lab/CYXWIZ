// A table graph exported as a package that scores new rows without the Engine
// (ExportTablePackage, TOFIX188 188.1a).
//  - What cannot be exported is refused with its reason, every reason at once,
//    and nothing is written then. Every type of step the pipeline runs has a
//    rule, or a refusal that says what to do instead.
//  - The package holds the files it should, the same bytes each time, and no
//    path of this computer.
//  - For the Python half (tests/table_package/check_table_package.py) it writes
//    a folder per case under CYXWIZ_TABLE_PACKAGE_CASES: the package, files of
//    new rows, and the Engine's own answers for them. The answers come from the
//    graph's run, not from the export: the same rows, new rows as the Data
//    Split's Test input, new files given to what the steps learned, and Fit on
//    all rows.
//  - Every kind of step a package holds has its case: the queries, the scalers,
//    Rename Columns, the Cox Model, the trees and the blends of them.
//  - A file another graph wrote is followed back to that graph: the package
//    then reads the raw files, and a chain it cannot follow is refused.
#include "../src/core/cox_model.h"
#include "../src/core/cross_validation_runner.h"
#include "../src/core/dataset_lineage.h"
#include "../src/core/fitted_state_link.h"
#include "../src/core/graph_document.h"
#include "../src/core/graph_topology_utils.h"
#include "../src/core/node_executors/classic_model_artifact.h"
#include "../src/core/pipeline_executor.h"
#include "../src/core/pipeline_runtime_capabilities.h"
#include "../src/core/pipeline_type_names.h"
#include "../src/core/project_data_path.h"
#include "../src/core/scratch_folder.h"
#include "../src/core/split_partitioning.h"
#include "../src/core/table_match.h"
#include "../src/core/table_package.h"
#include "../src/core/training_input_preparation.h"
#include "../src/gui/graph_file.h"
#include "oracle/oracle_test.h"
#include "table_step_graphs.h"

#include <arrow/api.h>
#include <arrow/compute/api.h>
#include <arrow/io/file.h>
#include <arrow/util/decimal.h>
#include <nlohmann/json.hpp>
#include <parquet/arrow/writer.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace fs = std::filesystem;

namespace {

using cyxwiz::PackageFit;
using cyxwiz::TablePackageRequest;
using cyxwiz::TablePackageResult;
using namespace cyxwiz::test;
using Table = std::shared_ptr<arrow::Table>;

int g_failures = 0;
fs::path g_work;   // the data and the graphs
fs::path g_cases;  // what the Python half reads

// In every full path of this test's files, and in nothing a package may hold.
constexpr const char* kWorkFolder = "cyxwiz_table_package_test";

void Check(bool condition, const std::string& what) {
    std::cout << (condition ? "  ok   " : "  FAIL ") << what << "\n";
    if (!condition) ++g_failures;
}

bool Holds(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

std::string AllOf(const TablePackageResult& result) {
    std::string text = result.error;
    for (const auto& refusal : result.refusals) text += (text.empty() ? "" : "\n         ") + refusal;
    return text;
}

// ---- Tables ----

fs::path DataFile(const std::string& name) { return g_work / "data" / name; }

void WriteTable(const fs::path& file, const Table& table) {
    auto out = arrow::io::FileOutputStream::Open(file.string());
    Check(table && out.ok() && parquet::arrow::WriteTable(*table, arrow::default_memory_pool(), *out, 1000).ok() &&
              (*out)->Close().ok(),
          "'" + file.filename().string() + "' written");
}

void WriteText(const fs::path& file, const std::string& text) {
    std::ofstream out(file, std::ios::binary);
    out << text;
    out.close();
    Check(out.good(), "'" + file.filename().string() + "' written");
}

Table WithColumn(const Table& table, const std::string& name, const std::shared_ptr<arrow::Array>& values) {
    const int at = table->schema()->GetFieldIndex(name);
    const auto field = arrow::field(name, values->type());
    const auto column = std::make_shared<arrow::ChunkedArray>(values);
    const auto made = at < 0 ? table->AddColumn(table->num_columns(), field, column) : table->SetColumn(at, field, column);
    return made.ok() ? *made : nullptr;
}

Table Without(const Table& table, const std::set<std::string>& names) {
    if (!table) return nullptr;
    std::vector<int> kept;
    for (int i = 0; i < table->num_columns(); ++i)
        if (!names.count(table->field(i)->name())) kept.push_back(i);
    const auto left = table->SelectColumns(kept);
    return left.ok() ? *left : nullptr;
}

const std::set<std::string> kMarks = {cyxwiz::kSplitPartitionColumn};

Table RowsWhere(const Table& table, const std::function<bool(size_t)>& keep) {
    if (!table) return nullptr;
    std::vector<std::optional<int64_t>> rows;
    for (int64_t i = 0; i < table->num_rows(); ++i)
        if (keep(static_cast<size_t>(i))) rows.push_back(i);
    const auto taken = arrow::compute::Take(table, Column<arrow::Int64Builder>(rows));
    return taken.ok() ? taken->table() : nullptr;
}

// The rows of a marked table that are its test rows.
Table TestRows(const Table& table) {
    const auto marks = cyxwiz::PartitionValues(table);
    return RowsWhere(table, [&](size_t row) { return row < marks.size() && marks[row] == 2; });
}

// `table` with these cells of a column of numbers replaced, by row.
Table WithCells(const Table& table, const std::string& name, const std::map<size_t, std::optional<double>>& cells) {
    std::vector<std::optional<double>> values;
    for (const double value : Doubles(table, name)) values.push_back(value);
    for (const auto& [row, value] : cells) values.at(row) = value;
    return WithColumn(table, name, Column<arrow::DoubleBuilder>(values));
}

// 20 rows no step has seen, two of them without the feature x.
Table NewRows() { return WithCells(RowsTable(20), "x", {{3, std::nullopt}, {8, NAN}}); }

// ---- Graphs and their runs ----

fs::path WriteGraph(const std::string& name, const std::vector<Step>& steps, const std::vector<Wire>& wires) {
    const fs::path file = g_work / "graphs" / (name + ".cyxgraph");
    WriteText(file, GraphText(steps, wires));
    return file;
}

fs::path WriteGraph(const std::string& name, const std::vector<Step>& steps) {
    return WriteGraph(name, steps, InARow(steps));
}

Step Input(const std::string& name, const std::string& file, const std::map<std::string, std::string>& more = {}) {
    return TableInput(name, DataFile(file).string(), more);
}

// The graph of `steps` between a Data Input of `rows` and the Data Split. The
// new rows are the Split's Test input: the steps learn from the others.
fs::path WriteGraphWithNewRows(const std::string& name, const Table& rows, const Table& new_rows,
                               const std::vector<Step>& steps) {
    const std::map<std::string, std::string> label = {{"label_column", "event"}};
    WriteTable(DataFile(name + ".parquet"), rows);
    WriteTable(DataFile(name + "_new.parquet"), new_rows);
    std::vector<Step> all = {Input("Rows", name + ".parquet", label)};
    all.insert(all.end(), steps.begin(), steps.end());
    all.push_back(Split());
    std::vector<Wire> wires = InARow(all);
    const int split = static_cast<int>(all.size());
    all.push_back(Input("New rows", name + "_new.parquet", label));
    wires.push_back({split + 1, split, 2});
    return WriteGraph(name, all, wires);
}

cyxwiz::GraphDocument ReadGraph(const fs::path& file) {
    cyxwiz::GraphDocument graph;
    std::string error;
    Check(gui::ReadGraphFile(file, graph, error), "'" + file.filename().string() + "' is read " + error);
    return graph;
}

cyxwiz::StepRunRoots Roots(const fs::path& scratch) {
    cyxwiz::StepRunRoots roots;
    roots.project = g_work.string();
    roots.ingestion_cache = (scratch / "ingestion").string();
    return roots;
}

// The table the graph's step `node` gives; the rows are marked when there is a
// `policy`.
Table TableOfStep(const cyxwiz::GraphDocument& graph, int node, const std::optional<cyxwiz::TrainingSplitPolicy>& policy) {
    const cyxwiz::RemoveAfter scratch{cyxwiz::NewFoldsScratch("table_package_test_")};
    cyxwiz::StepRunCapture run;
    std::string error;
    if (!cyxwiz::CaptureStepRun(graph.nodes, graph.links, node, policy, Roots(scratch.path), scratch.path, {}, run, error) ||
        !run.table)
        throw std::runtime_error("the Engine cannot run step " + std::to_string(node) + ": " + error);
    return run.table;
}

// The table the Data Split of `file`'s graph is given, with the rows' marks.
Table EngineTable(const fs::path& file) {
    const auto graph = ReadGraph(file);
    const auto policy = cyxwiz::TrainingSplitPolicyOf(graph.nodes, graph.links, /*in_order_too=*/true);
    if (!policy) throw std::runtime_error("'" + file.filename().string() + "' has no split the Engine can make");
    return TableOfStep(graph, cyxwiz::TrainingInputFeeder(graph.nodes, graph.links), policy);
}

// The table the graph gives for other files, by the names of its Data Inputs:
// its steps apply what they learned from its own files, a Missing Value in
// Transform Only mode and a Cox Model through a Classic Model Predictor. For a
// graph of several Data Inputs, which takes no new rows as its Split's Test
// input.
Table EngineTableFor(cyxwiz::GraphDocument graph, const std::map<std::string, fs::path>& files) {
    const auto policy = cyxwiz::TrainingSplitPolicyOf(graph.nodes, graph.links, /*in_order_too=*/true);
    const int last = cyxwiz::TrainingInputFeeder(graph.nodes, graph.links);
    const cyxwiz::RemoveAfter scratch{cyxwiz::NewFoldsScratch("table_package_test_")};
    cyxwiz::StepRunCapture learned;
    std::string error;
    if (!policy ||
        !cyxwiz::CaptureStepRun(graph.nodes, graph.links, last, policy, Roots(scratch.path), scratch.path, {}, learned, error))
        throw std::runtime_error("the Engine cannot run the graph: " + error);
    for (const auto& ran : learned.steps) {
        for (auto& step : graph.nodes) {
            if (step.id != ran.node) continue;
            if (const auto file = files.find(step.name); file != files.end()) {
                step.parameters["file_path"] = file->second.string();
            } else if (!ran.fitted_state.empty()) {
                step.parameters["operation_mode"] = "transform_only";
                step.parameters["state_path"] = ran.fitted_state;
            } else if (!ran.model_file.empty()) {
                step.type = gui::NodeType::ClassicModelPredictor;
                step.parameters = {{"model_path", ran.model_file}, {"prediction_col", step.parameters.at("prediction_col")}};
            }
        }
    }
    return TableOfStep(graph, last, std::nullopt);
}

// ---- The cases ----

fs::path CaseFolder(const std::string& name) {
    const fs::path folder = g_cases / name;
    fs::create_directories(folder);
    return folder;
}

TablePackageResult ExportCase(const std::string& name, const fs::path& graph, PackageFit fit = PackageFit::TrainRows,
                              const std::vector<std::string>& answer_columns = {}) {
    TablePackageRequest request;
    request.graph = graph;
    request.out = CaseFolder(name) / "package";
    request.fit = fit;
    request.answer_columns = answer_columns;
    const auto made = cyxwiz::ExportTablePackage(request);
    Check(made.ok && made.error.empty() && made.refusals.empty(), name + ": the package is written " + AllOf(made));
    return made;
}

// The package of another case, for other rows or another question.
void SamePackage(const std::string& from, const std::string& name) {
    std::error_code ec;
    fs::copy(g_cases / from / "package", CaseFolder(name) / "package", fs::copy_options::recursive, ec);
    Check(!ec, name + ": it has the package of " + from);
}

struct Asked {
    std::vector<std::string> inputs;  // each "Name=file"
    std::string output = "predictions.parquet";
    std::string columns;            // --columns
    std::vector<std::string> says;  // parts of what the program prints
};

nlohmann::json CaseOf(const Asked& asked) {
    return {{"inputs", asked.inputs}, {"output", asked.output}, {"columns", asked.columns}, {"says", asked.says}};
}

// The program must give `expected`.
void WriteCase(const std::string& name, const Asked& asked, const Table& expected) {
    nlohmann::json question = CaseOf(asked);
    question["expected"] = "expected.parquet";
    WriteTable(CaseFolder(name) / "expected.parquet", expected);
    WriteText(CaseFolder(name) / "case.json", question.dump(2) + "\n");
}

// The program must stop with a sentence that holds `reason`.
void WriteRefusedCase(const std::string& name, const Asked& asked, const std::string& reason) {
    nlohmann::json question = CaseOf(asked);
    question["refused"] = reason;
    WriteText(CaseFolder(name) / "case.json", question.dump(2) + "\n");
}

// ---- What a package holds ----

std::map<std::string, std::string> FilesOf(const fs::path& folder) {
    std::map<std::string, std::string> files;
    std::error_code ec;
    for (const auto& entry : fs::recursive_directory_iterator(folder, ec)) {
        if (!entry.is_regular_file()) continue;
        std::ifstream in(entry.path(), std::ios::binary);
        files[fs::relative(entry.path(), folder).generic_string()] =
            std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    }
    return files;
}

nlohmann::json PlanOf(const std::string& name) {
    const auto files = FilesOf(g_cases / name / "package");
    const auto plan = files.find("plan.json");
    auto read = plan == files.end() ? nlohmann::json() : nlohmann::json::parse(plan->second, nullptr, false);
    Check(read.is_object(), name + ": plan.json is read");
    return read.is_object() ? read : nlohmann::json::object();
}

// `models`: the files of what the steps fitted.
void CheckFiles(const std::string& name, const std::set<std::string>& models) {
    const auto files = FilesOf(g_cases / name / "package");
    std::set<std::string> names;
    for (const auto& [file, text] : files) {
        names.insert(file);
        Check(!text.empty() && !Holds(text, kWorkFolder), name + ": " + file + " holds no path of this computer");
        Check(!Holds(text, "\r"), name + ": " + file + " ends its lines with a line feed alone");
        Check(!Holds(text, "{{"), name + ": " + file + " has no place left to fill");
    }
    std::set<std::string> wanted = {"LICENSE", "README.md", "plan.json", "predict.py", "prepare.py", "requirements.txt"};
    wanted.insert(models.begin(), models.end());
    Check(names == wanted, name + ": the package has its files and no other");
}

// ---- The same rows, new rows, all rows ----

const std::vector<Step>& CoxGraph() {
    static const std::vector<Step> steps = {Input("Rows", "rows.parquet"), Fill("mean"), Cox("risk"), Split()};
    return steps;
}

void CheckSameRows() {
    const fs::path graph = WriteGraph("cox", CoxGraph());
    const Table table = EngineTable(graph);
    const auto made = ExportCase("same_rows", graph);
    const auto marks = cyxwiz::PartitionValues(table);
    const auto learned = std::count(marks.begin(), marks.end(), int8_t{0});
    Check(made.fit == "the Train rows, " + std::to_string(learned) + " of 60", "same_rows: it says what it was fitted on");
    Check(made.steps.size() == 4 && Holds(made.steps[0], "'Rows'") && Holds(made.steps[3], "left out"),
          "same_rows: the chain, the Data Split left out of it");
    Check(made.outcomes.size() == 1 && Holds(made.outcomes[0], "'Cox Model': ") && Holds(made.outcomes[0], "C-index"),
          "same_rows: the Cox Model's outcome line");
    CheckFiles("same_rows", {"model/n3_cox.json"});

    const auto plan = PlanOf("same_rows");
    Check(plan.value("format", "") == "cyxwiz_table_package" && plan.value("version", 0) == 1, "same_rows: the plan's format");
    const auto& source = plan.at("sources").at(0);
    Check(plan.at("sources").size() == 1 && source.at("name") == "Rows" && source.at("file") == "rows.parquet" &&
              source.at("marks") == true && source.at("sha256").get<std::string>().size() == 64,
          "same_rows: the Data Input, its file's name and digest");
    using nlohmann::json;
    Check(source.at("answer") == json::array({"time", "event"}), "same_rows: new rows may come without the answer");
    Check(source.at("columns").at(0) == json::array({"id", "int64"}) && source.at("columns").size() == 10,
          "same_rows: the Data Input's columns and types, without the marks");
    const auto& steps = plan.at("steps");
    Check(steps.size() == 2 && steps.at(0).at("kind") == "sql" && steps.at(1).at("kind") == "cox",
          "same_rows: Fill Missing and the Cox Model");
    Check(steps.at(0).at("inputs") == json::object({{"temp_2", "n1"}}) &&
              Holds(steps.at(0).at("sql").get<std::string>(), "temp_2"),
          "same_rows: the query names its table by the graph's node");
    Check(plan.at("fit") == json::object({{"on", "train rows"}, {"rows", learned}}) &&
              plan.at("output") ==
                  json::object({{"step", "n3"}, {"prediction", "risk"}, {"answer", json::array({"time", "event"})}}),
          "same_rows: the fit, the prediction's column and the answer columns the last table still has");

    // Into a folder that is there and empty.
    TablePackageRequest again;
    again.graph = graph;
    again.out = g_work / "again";
    fs::create_directories(again.out);
    Check(cyxwiz::ExportTablePackage(again).ok && FilesOf(again.out) == FilesOf(g_cases / "same_rows" / "package"),
          "same_rows: exported again, the same bytes");

    WriteTable(CaseFolder("same_rows") / "rows.parquet", RowsTable(60));
    WriteCase("same_rows", {{"Rows=rows.parquet"}, "predictions.parquet", "", {"60 rows read"}}, Without(table, kMarks));

    // Two columns, the last one first, as text.
    SamePackage("same_rows", "chosen_columns");
    WriteTable(CaseFolder("chosen_columns") / "rows.parquet", RowsTable(60));
    const auto risk_and_id = table->SelectColumns(
        {table->schema()->GetFieldIndex("risk"), table->schema()->GetFieldIndex("id")});
    WriteCase("chosen_columns", {{"rows.parquet"}, "predictions.csv", "risk, id", {"60 rows read"}},
              risk_and_id.ok() ? *risk_and_id : nullptr);
}

void CheckNewRows() {
    const Table rows = NewRows();
    const fs::path graph = WriteGraphWithNewRows("new_rows", RowsTable(60), rows, {Fill("mean"), Cox("risk")});
    const Table answers = TestRows(EngineTable(graph));
    ExportCase("new_rows", graph);
    Check(answers && answers->num_rows() == 20, "new_rows: the Engine's answers for the 20 new rows");
    Check(PlanOf("new_rows").at("sources").size() == 1, "new_rows: the Test input is no input of the package");

    // Without the answer columns, and with one the graph does not know.
    const std::vector<std::optional<std::string>> more(20, "more");
    const Table given = WithColumn(Without(rows, {"time", "event"}), "extra", Column<arrow::StringBuilder>(more));
    WriteTable(CaseFolder("new_rows") / "new_rows.parquet", given);
    WriteCase("new_rows", {{"Rows=new_rows.parquet"}, "predictions.parquet", "", {"20 rows read"}},
              Without(answers, {"time", "event", cyxwiz::kSplitPartitionColumn}));

    SamePackage("new_rows", "refused_missing_column");
    WriteTable(CaseFolder("refused_missing_column") / "new_rows.parquet", Without(given, {"x", "kind"}));
    WriteRefusedCase("refused_missing_column", {{"Rows=new_rows.parquet"}, "predictions.csv", "", {}},
                     "has no column 'kind', 'x'");

    SamePackage("new_rows", "refused_text");
    WriteText(CaseFolder("refused_text") / "new_rows.csv",
              "id,a,b,narrow,whole,kind,x,y\n0,1,2,0.5,1,k0,0.25,0.5\n1,many,2,0.5,1,k0,0.25,0.5\n");
    WriteRefusedCase("refused_text", {{"Rows=new_rows.csv"}, "predictions.csv", "", {}},
                     "column 'a' holds 'many', and the training data held numbers there");

    SamePackage("new_rows", "refused_column_choice");
    WriteTable(CaseFolder("refused_column_choice") / "new_rows.parquet", given);
    WriteRefusedCase("refused_column_choice", {{"Rows=new_rows.parquet"}, "predictions.csv", "id,score", {}},
                     "--columns names 'score'");
}

void CheckAllRows() {
    const fs::path file = WriteGraph("cox_all_rows", CoxGraph());
    const auto graph = ReadGraph(file);
    const cyxwiz::RemoveAfter scratch{cyxwiz::NewFoldsScratch("table_package_test_")};
    const auto fit = cyxwiz::FitFittedModelOnAllRows({graph.nodes, graph.links, Roots(scratch.path)}, "");
    Check(fit.ok && fit.table, "all_rows: the Engine fits on all rows " + fit.error);
    const auto made = ExportCase("all_rows", file, PackageFit::AllRows);
    Check(made.fit == "every row but the Data Split's test rows, " + std::to_string(fit.rows) + " of 60",
          "all_rows: it says what it was fitted on");
    WriteTable(CaseFolder("all_rows") / "rows.parquet", RowsTable(60));
    WriteCase("all_rows", {{"Rows=rows.parquet"}, "predictions.parquet", "", {"60 rows read"}}, Without(fit.table, kMarks));
}

// ---- Several Data Inputs ----

// 100 rows for the ids 0 to 49, two for each.
Table VisitsTable() {
    std::vector<std::optional<int64_t>> row_id;
    std::vector<std::optional<double>> amount;
    std::vector<std::optional<std::string>> label;
    for (int i = 0; i < 100; ++i) {
        row_id.push_back((i * 7) % 50);
        amount.push_back(i % 9 == 0 ? std::nullopt : std::optional<double>(i * 0.25));
        label.push_back("v" + std::to_string(i % 6));
    }
    const auto ids = Column<arrow::Int64Builder>(row_id);
    const auto amounts = Column<arrow::DoubleBuilder>(amount);
    const auto labels = Column<arrow::StringBuilder>(label);
    return arrow::Table::Make(
        arrow::schema({arrow::field("row_id", ids->type()), arrow::field("amount", amounts->type()),
                       arrow::field("label", labels->type())}),
        {ids, amounts, labels});
}

void CheckSeveralInputs() {
    const Table visits = VisitsTable();
    WriteTable(DataFile("visits.parquet"), visits);

    // 'now()' as text is no call: the graph is not refused for it.
    Step join = Sql("Join them",
                    "SELECT r.*, s.visits, s.total, s.last_label, 'now()' AS note FROM rows_in r "
                    "LEFT JOIN sums s ON r.id = s.row_id ORDER BY r.id");
    join.parameters[cyxwiz::kSqlInputAliasesParameter] = "rows_in, sums";
    const fs::path graph = WriteGraph(
        "several_inputs",
        {Input("Rows", "rows.parquet"),
         Input("Visits", "visits.parquet"),
         {gui::NodeType::GroupByAggregate, "Sums",
          {{"group_columns", "row_id"}, {"aggregations", "COUNT(*) AS visits, SUM(amount) AS total, MAX(label) AS last_label"}}},
         join,
         {gui::NodeType::FilterRows, "Keep", {{"condition", "x > 0.1"}}},
         {gui::NodeType::MathFormula, "Formula", {{"output_column", "made"}, {"formula", "a * 2 + x"}}},
         Fill("median"),
         {gui::NodeType::SelectColumns, "Columns",
          {{"columns", "id,x,y,a,b,kind,visits,total,last_label,note,made,time,event"}}},
         {gui::NodeType::SortRows, "Sort", {{"columns", "id"}, {"order", "DESC"}}},
         Cox("risk"),
         Split()},
        {{1, 4, 0}, {2, 3}, {3, 4, 1}, {4, 5}, {5, 6}, {6, 7}, {7, 8}, {8, 9}, {9, 10}, {10, 11}});
    const Table table = EngineTable(graph);
    ExportCase("several_inputs", graph);
    CheckFiles("several_inputs", {"model/n10_cox.json"});
    const auto plan = PlanOf("several_inputs");
    Check(plan.at("sources").size() == 2 && plan.at("steps").size() == 8, "several_inputs: two inputs, eight steps");
    WriteTable(CaseFolder("several_inputs") / "rows.parquet", RowsTable(60));
    WriteTable(CaseFolder("several_inputs") / "visits.parquet", visits);
    WriteCase("several_inputs",
              {{"Visits=visits.parquet", "Rows=rows.parquet"},
               "predictions.parquet",
               "",
               {"60 rows of 'Rows', 100 rows of 'Visits' read", "'Keep' left out",
                "Worked out over several rows at a time, the new rows alone: 'Sums'. Score all rows that belong together in "
                "one file."}},
              Without(table, kMarks));

    SamePackage("several_inputs", "refused_input_name");
    WriteTable(CaseFolder("refused_input_name") / "rows.parquet", RowsTable(60));
    WriteRefusedCase("refused_input_name", {{"Row=rows.parquet"}, "predictions.csv", "", {}},
                     "names none of the package's inputs: 'Rows', 'Visits'");
    SamePackage("several_inputs", "refused_input_missing");
    WriteTable(CaseFolder("refused_input_missing") / "rows.parquet", RowsTable(60));
    WriteRefusedCase("refused_input_missing", {{"Rows=rows.parquet"}, "predictions.csv", "", {}}, "--input \"Visits=<file>\"");

    // A Join node's table has the marks of both inputs: a SQL step takes one.
    WriteTable(DataFile("groups.parquet"), GroupsTable());
    const fs::path joined = WriteGraph(
        "join",
        {Input("Rows", "rows.parquet"),
         Input("Groups", "groups.parquet"),
         {gui::NodeType::JoinTables, "Join", {{"join_type", "left"}, {"left_on", "kind"}, {"right_on", "key"}}},
         Sql("One mark", "SELECT id, x, y, kind, weight, \"time\", event, __partition__ FROM input ORDER BY id"),
         {gui::NodeType::RemoveDuplicateRows, "Once", {}},
         Sql("In order", "SELECT * FROM input ORDER BY id"),
         Cox("risk"),
         Split()},
        {{1, 3, 0}, {2, 3, 1}, {3, 4}, {4, 5}, {5, 6}, {6, 7}, {7, 8}});
    const Table joined_table = EngineTable(joined);
    ExportCase("join", joined);
    WriteTable(CaseFolder("join") / "rows.parquet", RowsTable(60));
    WriteTable(CaseFolder("join") / "groups.parquet", GroupsTable());
    WriteCase("join", {{"Rows=rows.parquet", "Groups=groups.parquet"}, "predictions.parquet", "", {"60 rows of 'Rows'"}},
              Without(joined_table, kMarks));
}

// The rows' marks are handed on when they are grouped by and named again, left
// out and put back, and when a text or a comment holds their name.
void CheckMarksHandedOn() {
    const Step rows = Input("Rows", "rows.parquet");
    const fs::path graph = WriteGraph(
        "marks_handed_on",
        {rows,
         Sql("One of each", "SELECT id, ANY_VALUE(x) AS x, ANY_VALUE(y) AS y, ANY_VALUE(\"time\") AS \"time\", "
                            "ANY_VALUE(event) AS event, ANY_VALUE(__partition__) AS __partition__ "
                            "FROM input GROUP BY id, __partition__ ORDER BY id"),
         Sql("Hand on", "SELECT * EXCLUDE (__partition__), 'WHERE __partition__ = 0' AS note, t.\"__partition__\" "
                        "/* WHERE __partition__ = 0 */ FROM input t ORDER BY id"),
         Cox("risk"), Split()});
    const Table table = EngineTable(graph);
    ExportCase("marks_handed_on", graph);
    const auto plan = PlanOf("marks_handed_on");
    Check(plan.at("steps").at(0).value("several_rows", false) && !plan.at("steps").at(1).contains("several_rows") &&
              !plan.at("steps").at(2).contains("several_rows"),
          "marks_handed_on: the plan names the step that works over several rows, and no other");
    Check(Holds(FilesOf(g_cases / "marks_handed_on" / "package").at("README.md"),
                "Steps that work over several rows at a time (a sum, a group, a window): 'One of each'."),
          "marks_handed_on: the README says so too");
    WriteTable(CaseFolder("marks_handed_on") / "rows.parquet", RowsTable(60));
    WriteCase("marks_handed_on",
              {{"Rows=rows.parquet"}, "predictions.parquet", "", {"60 rows read", "the new rows alone: 'One of each'. Score all rows"}},
              Without(table, kMarks));
}

// A sum without a group and a window are told too; a function of one row, and
// a column with a sum's name, are not.
void CheckSeveralRows() {
    const fs::path graph = WriteGraph(
        "several_rows",
        {Input("Rows", "rows.parquet"), Sql("A mean", "SELECT *, (SELECT AVG(x) FROM input) AS mean_x FROM input ORDER BY id"),
         Sql("The row before", "SELECT *, LAG(x) OVER (ORDER BY id) AS x_before FROM input ORDER BY id"),
         Sql("Row by row", "SELECT *, ROUND(x, 1) AS \"sum\", 'MAX(x)' AS note FROM input ORDER BY id"), Cox("risk"), Split()});
    const Table table = EngineTable(graph);
    ExportCase("several_rows", graph);
    WriteTable(CaseFolder("several_rows") / "rows.parquet", RowsTable(60));
    WriteCase("several_rows",
              {{"Rows=rows.parquet"},
               "predictions.parquet",
               "",
               {"60 rows read", "the new rows alone: 'A mean', 'The row before'. Score all rows that belong together in one file."}},
              Without(table, kMarks));
}

// A bracket after a name is no list of a table's columns in a WITH, a call, a
// type or a condition, in whichever row of VALUES it stands, and the list of
// VALUES or of a function's rows can give the marks no other name.
void CheckHarmlessLists() {
    const fs::path graph = WriteGraph(
        "harmless_lists",
        {Input("Rows", "rows.parquet"),
         Sql("Look up",
             "WITH t AS (SELECT id, x, y, kind, \"time\", event, __partition__ FROM input), "
             "w(kind, weight) AS (VALUES ('k0', 1), ('k1', 2)) "
             "SELECT t.id, t.x, t.y, CAST(CAST(t.x AS DECIMAL(10, 2)) AS DOUBLE) AS rounded, w.weight, v.code, "
             "CAST(v.rate AS DOUBLE) AS rate, s.n, r.i, t.\"time\", t.event, t.__partition__ "
             "FROM t LEFT JOIN w ON (t.kind = w.kind) "
             "LEFT JOIN (VALUES ('k0', 10, 1.5::DECIMAL(10, 2)), ('k' || lower('2'), 2 * abs(6), 2.5::DECIMAL(10, 2))) "
             "AS v(kind, code, rate) ON t.kind = v.kind "
             "LEFT JOIN (SELECT kind, COUNT(x) AS n FROM input GROUP BY kind) s ON t.kind = s.kind, range(1) AS r(i) "
             "WHERE (t.id >= 0) AND t.event IN (0, 1) ORDER BY t.id"),
         Cox("risk"), Split()});
    const Table table = EngineTable(graph);
    ExportCase("harmless_lists", graph);
    WriteTable(CaseFolder("harmless_lists") / "rows.parquet", RowsTable(60));
    WriteCase("harmless_lists", {{"Rows=rows.parquet"}, "predictions.parquet", "", {"60 rows read"}}, Without(table, kMarks));
}

// Two inputs one after the other, each with its marks, every column but one of
// them, and the number of rows: none of it goes by the marks.
void CheckWholeTables() {
    WriteTable(DataFile("more_rows.parquet"), RowsTable(40));
    Step both = Sql("Both",
                    "SELECT * EXCLUDE (a), (SELECT count(*) FROM l) AS n "
                    "FROM (SELECT * FROM l UNION ALL SELECT * REPLACE (id + 100 AS id) FROM r) ORDER BY id");
    both.parameters[cyxwiz::kSqlInputAliasesParameter] = "l, r";
    const fs::path graph = WriteGraph(
        "whole_tables", {Input("Rows", "rows.parquet"), Input("More rows", "more_rows.parquet"), both, Cox("risk"), Split()},
        {{1, 3, 0}, {2, 3, 1}, {3, 4}, {4, 5}});
    const Table table = EngineTable(graph);
    ExportCase("whole_tables", graph);
    WriteTable(CaseFolder("whole_tables") / "rows.parquet", RowsTable(60));
    WriteTable(CaseFolder("whole_tables") / "more_rows.parquet", RowsTable(40));
    WriteCase("whole_tables",
              {{"Rows=rows.parquet", "More rows=more_rows.parquet"},
               "predictions.parquet",
               "",
               {"60 rows of 'Rows', 40 rows of 'More rows' read"}},
              Without(table, kMarks));
}

// The Engine reads a time with a zone as UTC. The package's DuckDB takes the
// zone of the computer when it is not told, so this case shows a difference
// only on a computer that is not set to UTC; check_times_as_utc of the Python
// half sets another zone itself.
void CheckTimesWithAZone() {
    const fs::path graph = WriteGraph(
        "times_with_a_zone",
        {Input("Rows", "rows.parquet"),
         Sql("Seen", "SELECT * EXCLUDE (seen), hour(seen) AS seen_hour, CAST(CAST(seen AS DATE) AS VARCHAR) AS seen_day, "
                     "CAST(to_timestamp(id * 5000) AS VARCHAR) AS seen_text "
                     "FROM (SELECT *, CAST(to_timestamp(id * 5000) AS TIMESTAMP) AS seen FROM input) ORDER BY id"),
         Cox("risk"), Split()});
    const Table table = EngineTable(graph);
    ExportCase("times_with_a_zone", graph);
    WriteTable(CaseFolder("times_with_a_zone") / "rows.parquet", RowsTable(60));
    WriteCase("times_with_a_zone", {{"Rows=rows.parquet"}, "predictions.parquet", "", {"60 rows read"}}, Without(table, kMarks));
}

// ---- How new rows are read ----

// 60 rows with a decimal comma, and a code that is a number in most of them.
std::string CodeRow(int i, const std::string& order) {
    const auto comma = [](double value) {
        std::string text = std::to_string(value);
        std::replace(text.begin(), text.end(), '.', ',');
        return text;
    };
    const double x = std::fmod(i * 0.618033988749895, 1.0), y = std::fmod(i * 0.754877666246693, 1.0);
    const std::vector<std::string> notes = {"\"a; b\"", "", "NA", "plain", "\"say \"\"so\"\"\""};
    const std::map<char, std::string> cells = {
        {'i', std::to_string(i)},
        {'c', i % 4 == 0 ? "A7" : "007"},
        {'x', comma(x)},
        {'y', comma(y)},
        {'n', notes[static_cast<size_t>(i % 5)]},
        {'t', comma(1.0 + 8.0 * std::exp(y - x) + 3.0 * std::fmod(i * 0.414213562373095, 1.0))},
        {'e', i % 3 == 0 ? "0" : "1"}};
    std::string row;
    for (const char cell : order) row += (row.empty() ? "" : ";") + cells.at(cell);
    return row + "\n";
}

void CheckCsv() {
    std::string training = "id;code;x;y;note;time;event\n", coded = "x;id;note;code;y;time;event\n";
    int numbers = 0;
    for (int i = 0; i < 60; ++i) {
        training += CodeRow(i, "icxynte");
        if (i % 4 == 0) continue;
        coded += CodeRow(i, "xincyte");
        ++numbers;
    }
    WriteText(DataFile("coded.csv"), training);
    const fs::path graph = WriteGraph(
        "csv", {Input("Rows", "coded.csv", {{"file_type", "csv"}, {"delimiter", ";"}, {"decimal_point", ","}, {"has_header", "true"}}),
                Cox("risk"), Split()});
    const Table table = EngineTable(graph);
    ExportCase("csv_codes", graph);
    // In the new file every code is a number, and the columns stand in
    // another order: the code stays text, "007".
    WriteText(CaseFolder("csv_codes") / "new_rows.csv", coded);
    WriteCase("csv_codes",
              {{"Rows=new_rows.csv"}, "predictions.csv", "", {std::to_string(numbers) + " rows read"}},
              Without(RowsWhere(table, [](size_t row) { return row % 4 != 0; }), kMarks));
}

void CheckWiderNumbers() {
    const Table rows = RowsTable(60);
    std::vector<std::optional<int8_t>> small;
    std::vector<std::optional<int16_t>> count;
    std::vector<std::optional<int64_t>> flat(60, 1);
    for (int i = 0; i < 60; ++i) {
        small.push_back(static_cast<int8_t>((i * 7) % 5));
        count.push_back(static_cast<int16_t>((i * 3) % 11));
    }
    Table training = Without(rows, {"a", "b", "narrow", "whole", "kind"});
    training = WithColumn(training, "small", Column<arrow::Int8Builder>(small));
    training = WithColumn(training, "count", Column<arrow::Int16Builder>(count));
    training = WithColumn(training, "flat", Column<arrow::Int64Builder>(flat));
    WriteTable(DataFile("numbers.parquet"), training);
    Step cox = Cox("risk");
    cox.parameters["feature_cols"] = "x,y,small,count,flat";
    const fs::path graph = WriteGraph("numbers", {Input("Rows", "numbers.parquet"), cox, Split()});
    ExportCase("wider_numbers", graph);

    // The one value of 'flat' gives it the coefficient 0: a missing one costs
    // nothing. A missing x costs the row its answer.
    cyxwiz::ClassicModelArtifact model;
    std::string error;
    const bool loaded = cyxwiz::LoadClassicModelArtifact(
        (g_cases / "wider_numbers" / "package" / "model" / "n2_cox.json").string(), model, &error);
    Check(loaded && model.cox_coef.size() == 5 && model.cox_coef[4] == 0.0 && model.cox_coef[2] != 0.0,
          "wider_numbers: the model, 'flat' left out of it " + error);
    if (!loaded || model.cox_coef.size() != 5) return;
    WriteText(CaseFolder("wider_numbers") / "new_rows.csv",
              "id,x,y,small,count,flat\n0,0.25,0.5,300,7,1\n1,0.75,0.125,-4,2.5,\n2,,0.25,1,1,1\n3,0.1,0.9,70000,0,5\n");
    const std::vector<std::optional<int64_t>> id = {0, 1, 2, 3}, wide = {300, -4, 1, 70000}, ones = {1, std::nullopt, 1, 5};
    const std::vector<std::optional<double>> x = {0.25, 0.75, std::nullopt, 0.1}, y = {0.5, 0.125, 0.25, 0.9},
                                             parts = {7.0, 2.5, 1.0, 0.0};
    std::vector<std::vector<double>> features;
    for (size_t i = 0; i < 4; ++i) {
        std::vector<double> row;
        for (const std::optional<double> value :
             {x[i], y[i], std::optional<double>(static_cast<double>(*wide[i])), parts[i],
              ones[i] ? std::optional<double>(static_cast<double>(*ones[i])) : std::nullopt})
            row.push_back(value ? static_cast<double>(static_cast<float>(*value)) : NAN);  // as the model steps read it
        features.push_back(row);
    }
    std::vector<std::optional<double>> risk;
    for (const double value : cyxwiz::CoxLogPartialHazard(features, model.cox_coef, model.cox_mean)) risk.push_back(value);
    Check(std::isnan(*risk[2]) && std::isfinite(*risk[1]), "wider_numbers: one row has no answer, the one without 'flat' has");
    const std::vector<std::shared_ptr<arrow::Array>> columns = {
        Column<arrow::Int64Builder>(id),    Column<arrow::DoubleBuilder>(x),    Column<arrow::DoubleBuilder>(y),
        Column<arrow::Int64Builder>(wide),  Column<arrow::DoubleBuilder>(parts), Column<arrow::Int64Builder>(ones),
        Column<arrow::DoubleBuilder>(risk)};
    const Table expected = arrow::Table::Make(
        arrow::schema({arrow::field("id", arrow::int64()), arrow::field("x", arrow::float64()),
                       arrow::field("y", arrow::float64()), arrow::field("small", arrow::int64()),
                       arrow::field("count", arrow::float64()), arrow::field("flat", arrow::int64()),
                       arrow::field("risk", arrow::float64())}),
        columns);
    WriteCase("wider_numbers",
              {{"Rows=new_rows.csv"},
               "predictions.parquet",
               "",
               {"4 rows read", "'count' of 'Rows' holds numbers that are not whole, or too large to keep exactly. It is read as decimals"}},
              expected);
}

// Whole numbers another program wrote as decimals, NaN where there is none: a
// step that makes text of them must see 1, not 1.0.
void CheckWholeNumbersAsDecimals() {
    const fs::path graph = WriteGraph(
        "whole_as_decimals", {Input("Rows", "rows.parquet"), Sql("Code", "SELECT *, 'c' || whole AS code FROM input ORDER BY id"),
                              Cox("risk"), Split()});
    const Table table = EngineTable(graph);
    ExportCase("whole_as_decimals", graph);
    WriteTable(CaseFolder("whole_as_decimals") / "rows.parquet", WithCells(WithCells(RowsTable(60), "whole", {}), "event", {}));
    WriteCase("whole_as_decimals", {{"Rows=rows.parquet"}, "predictions.parquet", "", {"60 rows read"}}, Without(table, kMarks));
}

// ---- Rows a step leaves out, and answers under another name ----

void CheckDroppedRows() {
    const Table rows = RowsTable(20);
    std::vector<std::optional<double>> until;
    for (const double value : Doubles(rows, "time"))
        until.push_back(until.size() % 5 == 0 ? std::nullopt : std::optional<double>(value));
    const Table some = WithColumn(rows, "time", Column<arrow::DoubleBuilder>(until));
    const fs::path graph = WriteGraphWithNewRows(
        "dropped_rows", RowsTable(60), some,
        {Sql("With an answer", "SELECT * FROM input WHERE \"time\" IS NOT NULL ORDER BY id"), Cox("risk")});
    // The new rows come after the others with the same ids: in the package
    // they are alone.
    const Table answers = TestRows(EngineTable(graph));
    ExportCase("dropped_rows", graph);
    Check(answers && answers->num_rows() == 16, "dropped_rows: the Engine leaves out the 4 rows without an answer");
    WriteTable(CaseFolder("dropped_rows") / "new_rows.parquet", some);
    WriteCase("dropped_rows",
              {{"Rows=new_rows.parquet"}, "predictions.parquet", "", {"20 rows read", "'With an answer' left out 4 of 20 rows"}},
              Without(answers, kMarks));

    SamePackage("dropped_rows", "no_answers");
    WriteTable(CaseFolder("no_answers") / "new_rows.parquet", Without(some, {"time", "event"}));
    WriteCase("no_answers",
              {{"Rows=new_rows.parquet"},
               "predictions.parquet",
               "",
               {"'With an answer' left out 20 of 20 rows", "The new rows hold no 'time', 'event'"}},
              Without(RowsWhere(answers, [](size_t) { return false; }), {"time", "event", cyxwiz::kSplitPartitionColumn}));
}

void CheckAnswerColumns() {
    std::vector<std::string> names = RowsTable(1)->ColumnNames();
    std::replace(names.begin(), names.end(), std::string("time"), std::string("days"));
    const auto renamed = RowsTable(60)->RenameColumns(names);
    if (!renamed.ok()) return Check(false, "answer_columns: the rows");
    WriteTable(DataFile("days.parquet"), *renamed);
    const fs::path graph = WriteGraph(
        "answer_columns", {Input("Rows", "days.parquet"), Sql("Name it", "SELECT * EXCLUDE (days), days AS \"time\" FROM input ORDER BY id"),
                           Cox("risk"), Split()});
    const Table table = EngineTable(graph);
    const auto made = ExportCase("answer_columns", graph, PackageFit::TrainRows, {"days"});
    Check(made.outcomes.size() == 2 && Holds(made.outcomes[1], "'time' is learned, and a step before the model makes it"),
          "answer_columns: it says that a step makes the time");
    Check(PlanOf("answer_columns").at("sources").at(0).at("answer") == nlohmann::json::array({"days", "event"}),
          "answer_columns: new rows may come without the named column too");
    WriteTable(CaseFolder("answer_columns") / "new_rows.parquet", Without(*renamed, {"days", "event"}));
    const std::vector<std::optional<double>> none(60, std::nullopt);
    WriteCase("answer_columns", {{"Rows=new_rows.parquet"}, "predictions.parquet", "", {"60 rows read"}},
              Without(WithColumn(table, "time", Column<arrow::DoubleBuilder>(none)), {"event", cyxwiz::kSplitPartitionColumn}));
}

// A column with an answer's name is the answer only where the model learned it
// from: not in another input, and not when a step makes it.
void CheckAnswersByInput() {
    using nlohmann::json;
    const json answer = json::array({"time", "event"});
    const std::vector<std::optional<int64_t>> events = {3, 5, 1, 7};
    const Table groups = WithColumn(GroupsTable(), "event", Column<arrow::Int64Builder>(events));
    WriteTable(DataFile("counted_groups.parquet"), groups);
    const Table asked = Without(RowsTable(60), {"time", "event"});
    Step join = Sql("Beside its group",
                    "SELECT r.*, COALESCE(g.event, 0) AS group_events FROM r LEFT JOIN g ON r.kind = g.key ORDER BY r.id");
    join.parameters[cyxwiz::kSqlInputAliasesParameter] = "r, g";
    Step cox = Cox("risk");
    cox.parameters["feature_cols"] = "x,y,group_events";
    const fs::path graph = WriteGraph("answer_of_one_input",
                                      {Input("Rows", "rows.parquet"), Input("Groups", "counted_groups.parquet"), join, cox, Split()},
                                      {{1, 3, 0}, {2, 3, 1}, {3, 4}, {4, 5}});
    const Table table = EngineTable(graph);
    ExportCase("answer_of_one_input", graph);
    const auto plan = PlanOf("answer_of_one_input");
    Check(plan.at("sources").at(0).at("answer") == answer && plan.at("sources").at(1).at("answer").empty(),
          "answer_of_one_input: only the rows may come without the event");
    WriteTable(CaseFolder("answer_of_one_input") / "rows.parquet", asked);
    WriteTable(CaseFolder("answer_of_one_input") / "groups.parquet", groups);
    const Asked question = {{"Rows=rows.parquet", "Groups=groups.parquet"}, "predictions.parquet", "", {"60 rows of 'Rows'"}};
    WriteCase("answer_of_one_input", question, Without(table, {"time", "event", cyxwiz::kSplitPartitionColumn}));
    SamePackage("answer_of_one_input", "refused_other_input");
    WriteTable(CaseFolder("refused_other_input") / "rows.parquet", asked);
    WriteTable(CaseFolder("refused_other_input") / "groups.parquet", Without(groups, {"event"}));
    WriteRefusedCase("refused_other_input", question, "has no column 'event', and 'Groups' was trained with it");

    // A result under the answer's name is written, whatever the new rows lack.
    const auto alone = [&](const std::string& name, const std::vector<Step>& steps, const json& in_the_result,
                           const std::set<std::string>& left_out) {
        const fs::path file = WriteGraph(name, steps);
        const Table made = EngineTable(file);
        ExportCase(name, file);
        const auto its_plan = PlanOf(name);
        Check(its_plan.at("sources").at(0).at("answer") == answer, name + ": new rows may come without the answer");
        Check(its_plan.at("output").at("answer") == in_the_result, name + ": the answer columns its result still has");
        WriteTable(CaseFolder(name) / "rows.parquet", asked);
        WriteCase(name, {{"Rows=rows.parquet"}, "predictions.parquet", "", {"60 rows read"}}, Without(Without(made, kMarks), left_out));
    };
    alone("made_under_its_name",
          {Input("Rows", "rows.parquet"), Cox("risk"),
           Sql("Flag them", "SELECT * EXCLUDE (event), CASE WHEN risk > 0 THEN 1 ELSE 0 END AS event FROM input ORDER BY id"), Split()},
          json::array({"time"}), {"time"});
    alone("worked_out_from_it",
          {Input("Rows", "rows.parquet"), Sql("Tidy", "SELECT * REPLACE (COALESCE(event, 0) AS event) FROM input ORDER BY id"),
           Cox("risk"), Split()},
          answer, {"time", "event"});
}

// ---- The scalers, the trees and the blends ----

// `step` with these settings too.
Step With(Step step, const std::map<std::string, std::string>& more) {
    for (const auto& [key, value] : more) step.parameters[key] = value;
    return step;
}

// What the program says of a blend that ranks these rows.
std::string RankSentence(const Step& blend, int64_t rows) {
    const std::string these = "these " + std::to_string(rows) + " rows";
    const auto group = blend.parameters.find("group_col");
    return (group == blend.parameters.end()
                ? "'combined' ranks each row among " + these
                : "'combined' ranks each of " + these + " among the rows of its '" + group->second + "'") +
           ". Score all rows you want to compare in one file.";
}

// The Engine's blend of these rows and no others.
Table BlendedAlone(const std::string& name, const Table& rows, const Step& blend) {
    WriteTable(DataFile(name + "_alone.parquet"), Without(rows, {"combined", cyxwiz::kSplitPartitionColumn}));
    return TableOfStep(ReadGraph(WriteGraph(name + "_alone", {Input("Risks", name + "_alone.parquet"), blend})), 2, std::nullopt);
}

// Exports `steps` and asks the package twice: for the new rows alone, without
// the `answer` columns, and for every row in one file. Gives the Engine's
// table of them all. `ranking`: the step whose answer for a row depends on the
// rows beside it, which the Engine then runs on the new rows alone too.
Table CheckSteps(const std::string& name, const std::vector<Step>& steps, const Table& rows, const Table& new_rows,
                 const std::set<std::string>& answer, const Step* ranking = nullptr) {
    const fs::path graph = WriteGraphWithNewRows(name, rows, new_rows, steps);
    const Table table = EngineTable(graph);
    ExportCase(name, graph);
    const auto ask = [&](const std::string& question, const Table& given, const Table& expected) {
        const int64_t count = given ? given->num_rows() : 0;
        Asked asked;
        asked.inputs = {"Rows=given.parquet"};
        asked.says = {std::to_string(count) + " rows read"};
        if (ranking) asked.says.push_back(RankSentence(*ranking, count));
        WriteTable(CaseFolder(question) / "given.parquet", given);
        WriteCase(question, asked, expected);
    };
    std::set<std::string> left_out = answer;
    left_out.insert(cyxwiz::kSplitPartitionColumn);
    const Table answers = TestRows(table);
    ask(name, Without(new_rows, answer), Without(ranking ? BlendedAlone(name, answers, *ranking) : answers, left_out));
    const std::string both = name + "_every_row";
    SamePackage(name, both);
    const auto every = arrow::ConcatenateTables({rows, new_rows});
    ask(both, every.ok() ? *every : nullptr, Without(table, kMarks));
    return table;
}

void CheckScalers() {
    // One value in the rows the steps learn from, and another in the new ones.
    const auto with_flat = [](const Table& table, double value) {
        const std::vector<std::optional<double>> flat(static_cast<size_t>(table->num_rows()), value);
        return WithColumn(table, "flat", Column<arrow::DoubleBuilder>(flat));
    };
    const Table rows = with_flat(RowsTable(60), 3.0);
    // Among the new cells: too large for a 32-bit float, an infinity, and
    // whole numbers a 32-bit float rounds.
    std::vector<std::optional<int64_t>> whole;
    for (int i = 0; i < 20; ++i) whole.push_back(i % 7 == 0 ? std::nullopt : std::optional<int64_t>(16777217 + i));
    Table others = WithColumn(with_flat(NewRows(), 4.5), "whole", Column<arrow::Int64Builder>(whole));
    others = WithCells(others, "a", {{2, 1e300}});
    others = WithCells(others, "b", {{5, std::numeric_limits<double>::infinity()}});

    const std::map<std::string, std::string> columns = {{"columns", "a,b,narrow,whole,flat,x"}};
    const Step standard = {gui::NodeType::StandardScaler, "Scale", columns};
    const Step min_max = {gui::NodeType::MinMaxScaler, "Scale", columns};
    const Step robust = {gui::NodeType::RobustScaler, "Scale", columns};
    const Step max_abs = {gui::NodeType::MaxAbsScaler, "Scale", columns};
    const std::vector<std::pair<std::string, Step>> scalers = {
        {"standard_scaler", standard},
        {"min_max_scaler", With(min_max, {{"min", "-1"}, {"max", "2"}})},
        {"robust_scaler", With(robust, {{"quantile_min", "10"}, {"quantile_max", "90"}})},
        {"max_abs_scaler", max_abs}};
    for (const auto& [name, scaler] : scalers) {
        const Table table = CheckSteps(name, {scaler, Cox("risk")}, rows, others, {"time", "event"});
        Check(table->GetColumnByName("whole")->type()->id() == arrow::Type::FLOAT, name + ": the Engine scales the column");
        CheckFiles(name, {"model/n2_scale.json", "model/n3_cox.json"});
        const nlohmann::json step = {
            {"id", "n2"}, {"node", "Scale"}, {"kind", "scale"}, {"input", "n1"}, {"state", "model/n2_scale.json"}};
        Check(PlanOf(name).at("steps").at(0) == step, name + ": the step in the plan");
    }

    // Values the scaler is given in a file: here the ones fitted above.
    const auto fitted = [](const std::string& name) { return g_cases / name / "package" / "model" / "n2_scale.json"; };
    const fs::path saved = DataFile("saved_scale.json");
    fs::copy_file(fitted("standard_scaler"), saved);
    const Step given = With(standard, {{"operation_mode", "transform_only"}, {"state_path", saved.string()}});
    CheckSteps("saved_scaler", {given, Cox("risk")}, rows, others, {"time", "event"});
    CheckFiles("saved_scaler", {"model/n2_scale.json", "model/n3_cox.json"});
    Check(FilesOf(g_cases / "saved_scaler" / "package").at("model/n2_scale.json") ==
              FilesOf(g_cases / "standard_scaler" / "package").at("model/n2_scale.json"),
          "saved_scaler: the package holds the file it was given");
}

void CheckRename() {
    // Two columns change names with each other: all are renamed at once.
    const Step rename = {gui::NodeType::RenameColumns, "Rename", {{"mapping", "x:y; y:x, kind:the kind"}}};
    CheckSteps("rename", {rename, With(Cox("risk"), {{"feature_cols", "x"}})}, RowsTable(60), NewRows(), {"time", "event"});
    CheckFiles("rename", {"model/n3_cox.json"});
    const nlohmann::json names = {{"x", "y"}, {"y", "x"}, {"kind", "the kind"}};
    const nlohmann::json step = {{"id", "n2"}, {"node", "Rename"}, {"kind", "rename"}, {"input", "n1"}, {"names", names}};
    Check(PlanOf("rename").at("steps").at(0) == step, "rename: the step in the plan");
}

// Rows the trees learn from: `level` is one of `levels` numbers `apart` from
// each other, and decides most of a text class, a number class and a number.
Table LevelRows(int count, int levels, double apart) {
    const Table rows = RowsTable(count);
    const auto x = Doubles(rows, "x"), y = Doubles(rows, "y");
    std::vector<std::optional<double>> level, amount;
    std::vector<std::optional<std::string>> size;
    std::vector<std::optional<int64_t>> grade;
    for (size_t i = 0; i < x.size(); ++i) {
        const double here = static_cast<double>(i % static_cast<size_t>(levels)) * apart, sum = here + 2.0 * x[i];
        level.push_back(here);
        amount.push_back(1.7 * sum - y[i]);
        size.push_back(sum < 2.0 ? "low" : sum < 3.5 ? "in between" : "high");
        grade.push_back(sum < 2.0 ? -1 : sum < 3.5 ? 4 : 10);
    }
    Table made = WithColumn(rows, "level", Column<arrow::DoubleBuilder>(level));
    made = WithColumn(made, "size", Column<arrow::StringBuilder>(size));
    made = WithColumn(made, "grade", Column<arrow::Int64Builder>(grade));
    return WithColumn(made, "amount", Column<arrow::DoubleBuilder>(amount));
}

// A split halfway between two whole numbers, in any tree of a model file.
bool SplitsAtAHalf(const nlohmann::json& part) {
    if (part.is_object() && part.contains("threshold") && !part.value("is_leaf", true) &&
        std::fmod(std::abs(part.at("threshold").get<double>()), 1.0) == 0.5)
        return true;
    return part.is_structured() && std::any_of(part.begin(), part.end(), SplitsAtAHalf);
}

void CheckTrees() {
    // The trees split `level` halfway between two whole numbers, and new rows
    // stand on those halves; some of them have no value there.
    const Table rows = LevelRows(60, 5, 1.0);
    const Table others = WithCells(
        WithCells(LevelRows(20, 9, 0.5), "level", {{3, std::nullopt}, {8, NAN}, {11, std::numeric_limits<double>::infinity()}}),
        "x", {{5, std::nullopt}, {8, NAN}});
    const std::map<std::string, std::string> told = {{"feature_cols", "level,x,y"}, {"prediction_col", "told"}};
    const Step boosted = With(Boosted("told"), told);
    const Step tree = {gui::NodeType::DecisionTreeClassifier, "Tree", told};
    const Step forest = {gui::NodeType::RandomForestClassifier, "Forest", told};
    struct Model {
        std::string name;
        Step step;
        std::string learned;
        arrow::Type::type gives;
    };
    // The boosted steps still hold the Event column of another objective: it
    // is no answer of theirs, and new rows must have it.
    const std::vector<Model> models = {
        {"boosted_classes", With(boosted, {{"objective", "classes"}, {"target_col", "size"}}), "size", arrow::Type::STRING},
        {"boosted_numbers", With(boosted, {{"objective", "numbers"}, {"target_col", "amount"}}), "amount", arrow::Type::DOUBLE},
        {"decision_tree", With(tree, {{"target_col", "grade"}, {"max_depth", "4"}}), "grade", arrow::Type::DOUBLE},
        {"random_forest", With(forest, {{"target_col", "size"}, {"n_estimators", "15"}, {"max_depth", "4"}}), "size",
         arrow::Type::STRING}};
    for (const Model& model : models) {
        const Table table = CheckSteps(model.name, {model.step}, rows, others, {model.learned});
        const auto column = table->GetColumnByName("told");
        std::set<std::string> answers;
        for (int64_t row = 0; row < column->length(); ++row)
            if (const auto cell = column->GetScalar(row); cell.ok()) answers.insert((*cell)->ToString());
        Check(column->type()->id() == model.gives && answers.size() > 1, model.name + ": the Engine's rows have different answers");

        CheckFiles(model.name, {"model/n2_trees.json"});
        const auto files = FilesOf(g_cases / model.name / "package");
        Check(SplitsAtAHalf(nlohmann::json::parse(files.at("model/n2_trees.json"), nullptr, false)),
              model.name + ": new rows stand on a split of the trees");
        const auto plan = PlanOf(model.name);
        const nlohmann::json step = {{"id", "n2"},      {"node", model.step.name},        {"kind", "trees"},
                                     {"input", "n1"},   {"model", "model/n2_trees.json"}, {"column", "told"}};
        Check(plan.at("steps").at(0) == step, model.name + ": the step in the plan");
        Check(plan.at("sources").at(0).at("answer") == nlohmann::json::array({model.learned}),
              model.name + ": new rows may come without what it learned, and nothing else");
    }

    // Boosted trees learn from rows with missing values too.
    CheckSteps("boosted_times", {With(Boosted("told"), {{"feature_cols", "a,b,whole,x"}})}, RowsTable(60), NewRows(),
               {"time", "event"});
    Check(PlanOf("boosted_times").at("sources").at(0).at("answer") == nlohmann::json::array({"time", "event"}),
          "boosted_times: new rows may come without the time and the event");
}

// `table` with two more columns, whose numbers are `extra` above whole ones.
template <typename Builder, typename Value>
Table WithCounts(const Table& table, double extra) {
    std::vector<std::optional<Value>> scaled, plain;
    for (int64_t i = 0; i < table->num_rows(); ++i) {
        scaled.push_back(static_cast<Value>(static_cast<double>((i * 3) % 11) + extra));
        plain.push_back(static_cast<Value>(static_cast<double>(i % 5) + extra));
    }
    return WithColumn(WithColumn(table, "scaled", Column<Builder>(scaled)), "plain", Column<Builder>(plain));
}

void CheckWiderNumbersInSteps() {
    // The training file's counts are 16-bit whole numbers, the new rows' are
    // halves. The Engine's answers are those of the same graph with the counts
    // as doubles, which learns the same.
    const std::vector<Step> steps = {
        {gui::NodeType::MinMaxScaler, "Scale", {{"columns", "scaled"}}},
        With(Boosted("told"), {{"objective", "numbers"}, {"target_col", "time"}, {"feature_cols", "scaled,plain"}})};
    const Table rows = RowsTable(60), others = RowsTable(20), halves = WithCounts<arrow::DoubleBuilder, double>(others, 0.5);
    ExportCase("wider_numbers_in_steps",
               WriteGraphWithNewRows("wider_numbers_in_steps", WithCounts<arrow::Int16Builder, int16_t>(rows, 0.0),
                                     WithCounts<arrow::Int16Builder, int16_t>(others, 0.0), steps));
    const Table answers = TestRows(EngineTable(
        WriteGraphWithNewRows("counts_as_doubles", WithCounts<arrow::DoubleBuilder, double>(rows, 0.0), halves, steps)));
    WriteTable(CaseFolder("wider_numbers_in_steps") / "new_rows.parquet", Without(halves, {"time"}));
    WriteCase("wider_numbers_in_steps", {{"Rows=new_rows.parquet"}, "predictions.parquet", "", {"20 rows read"}},
              Without(answers, {"time", cyxwiz::kSplitPartitionColumn}));
}

void CheckModelsInARow() {
    Step first = With(Boosted("y_told"), {{"objective", "numbers"}, {"target_col", "y"}, {"feature_cols", "x"}});
    first.name = "First trees";
    // The last one answers where the Cox Model has no answer to give it.
    CheckSteps("models_in_a_row",
               {first, With(Cox("risk"), {{"feature_cols", "x,y,y_told"}}), With(Boosted("told"), {{"feature_cols", "risk,y"}})},
               RowsTable(60), NewRows(), {"time", "event"});
    CheckFiles("models_in_a_row", {"model/n2_trees.json", "model/n3_cox.json", "model/n4_trees.json"});
    const auto plan = PlanOf("models_in_a_row");
    Check(plan.at("sources").at(0).at("answer") == nlohmann::json::array({"time", "event"}),
          "models_in_a_row: a column one model learns and the next one reads must be there");
    Check(plan.at("output") == nlohmann::json::object({{"step", "n4"},
                                                       {"prediction", "told"},
                                                       {"answer", nlohmann::json::array({"time", "event"})}}),
          "models_in_a_row: the last model's answer");
}

void CheckBlends() {
    // Two rows without the feature x have no risk, and few trees give many ties.
    const Step by_rank = With(Blend("risk,risk_trees", "rank_average"), {{"weights", "2,1"}});
    const std::vector<std::pair<std::string, Step>> blends = {
        {"blend_by_rank", by_rank},
        {"blend_in_groups", With(by_rank, {{"group_col", "kind"}})},
        {"blend_by_mean", With(Blend("risk,risk_trees", "mean"), {{"weights", "1,3"}})}};
    for (const auto& [name, blend] : blends) {
        const bool ranks = blend.parameters.at("method") == "rank_average";
        const bool grouped = blend.parameters.count("group_col") > 0;
        const Table table = CheckSteps(name, {Cox("risk"), Boosted("risk_trees"), blend}, RowsTable(60), NewRows(),
                                       {"time", "event"}, ranks ? &blend : nullptr);
        Check(table->GetColumnByName("combined")->null_count() >= 2, name + ": a row with a missing risk has no blend");
        CheckFiles(name, {"model/n2_cox.json", "model/n3_trees.json"});
        const auto plan = PlanOf(name);
        const auto& step = plan.at("steps").at(2);
        Check(step.at("kind") == "sql" && step.at("inputs") == nlohmann::json::object({{"temp_4", "n3"}}) &&
                  Holds(step.at("sql").get<std::string>(), "\"temp_4\""),
              name + ": the query names its table by the graph's node");
        Check(step.value("whole_table", false) == ranks && step.value("column", "") == (ranks ? "combined" : "") &&
                  step.value("group", "") == (grouped ? "kind" : ""),
              name + ": the plan says whether the answer depends on the other rows");
        Check(plan.at("output") == nlohmann::json::object({{"step", "n4"},
                                                           {"prediction", "combined"},
                                                           {"answer", nlohmann::json::array({"time", "event"})}}),
              name + ": the blend is the answer");
        Check(!step.contains("several_rows"), name + ": what it ranks is told by its own sentence alone");
        const std::string readme = FilesOf(g_cases / name / "package").at("README.md");
        Check(Holds(readme, "`combined` ranks each row among the rows you score together" +
                                std::string(grouped ? ", inside its `kind`." : ".")) == ranks,
              name + ": the README says so too");
    }
}

void CheckInfiniteValues() {
    // An infinite feature gives an infinite risk, which a rank can place.
    constexpr double infinity = std::numeric_limits<double>::infinity();
    const Table others = WithCells(RowsTable(20), "x", {{2, infinity}, {6, -infinity}, {9, 1e300}});
    const auto risk = Doubles(CheckSteps("infinite_risk", {Cox("risk")}, RowsTable(60), others, {"time", "event"}), "risk");
    Check(std::count_if(risk.begin(), risk.end(), [](double value) { return std::isinf(value); }) == 3,
          "infinite_risk: the Engine gives those three rows an infinite risk");
    const Step by_rank = With(Blend("risk,risk_trees", "rank_average"), {{"weights", "2,1"}});
    CheckSteps("infinite_risk_by_rank", {Cox("risk"), Boosted("risk_trees"), by_rank}, RowsTable(60), others, {"time", "event"},
               &by_rank);
}

fs::path ExampleFolder() { return fs::path(CYXWIZ_SOURCE_ROOT) / "examples" / "cyxgraph" / "time_to_event"; }

// The example graph with a blend, as it stands in the repository.
void CheckExampleBlend() {
    const fs::path folder = ExampleFolder();
    const fs::path graph = folder / "time_to_event_blend.cyxgraph";
    // It names its data file without a folder: the one of the open graph.
    cyxwiz::SetGraphDataSearchDirectoryFromGraphFile(graph.string());
    const Table table = EngineTable(graph);
    cyxwiz::SetGraphDataSearchDirectoryFromGraphFile("");
    ExportCase("example_blend", graph);
    fs::copy_file(folder / "time_to_event.csv", CaseFolder("example_blend") / "rows.csv");
    WriteCase("example_blend",
              {{"Rows=rows.csv"},
               "predictions.parquet",
               "",
               {"1500 rows read", "'combined' ranks each row among these 1500 rows. Score all rows you want to compare in one file."}},
              Without(table, kMarks));
}

// The example graph with two tables and its files of new rows, asked as its
// README asks. The package the Engine's own command writes is scored on this
// case too (tests/table_package/export_package_command.cmake).
void CheckExampleTwoTables() {
    const std::string name = "example_two_tables";
    const fs::path folder = ExampleFolder();
    const fs::path graph = folder / "time_to_event_two_tables.cyxgraph";
    cyxwiz::SetGraphDataSearchDirectoryFromGraphFile(graph.string());
    const Table answers =
        EngineTableFor(ReadGraph(graph), {{"Units", folder / "new_units.csv"}, {"Readings", folder / "new_readings.csv"}});
    cyxwiz::SetGraphDataSearchDirectoryFromGraphFile("");
    Check(answers->num_rows() == 40, name + ": the Engine's answers for the 40 new units");
    ExportCase(name, graph);
    CheckFiles(name, {"model/n6_cox.json"});
    for (const char* file : {"new_units.csv", "new_readings.csv"}) fs::copy_file(folder / file, CaseFolder(name) / file);
    WriteCase(name,
              {{"Units=new_units.csv", "Readings=new_readings.csv"},
               "predictions.parquet",
               "",
               {"Worked out over several rows at a time, the new rows alone: 'Readings per unit'. Score all rows that belong "
                "together in one file.",
                "40 rows of 'Units', 114 rows of 'Readings' read, 40 scored, 0 without a prediction"}},
              answers);
}

// ---- What is refused ----

// Nothing at `out` or beside it under its name.
bool NothingAt(const fs::path& out) {
    for (const auto& entry : fs::directory_iterator(out.parent_path()))
        if (entry.path().filename().string().rfind(out.filename().string(), 0) == 0) return false;
    return true;
}

TablePackageRequest RequestFor(const std::vector<Step>& steps, const std::vector<Wire>& wires) {
    TablePackageRequest request;
    request.graph = WriteGraph("refused", steps, wires);
    request.out = g_work / "refused_package";
    return request;
}

// Refused with as many reasons as `reasons`, each one holding its part.
void Refused(const std::string& what, const TablePackageRequest& request, const std::vector<std::string>& reasons) {
    const auto result = cyxwiz::ExportTablePackage(request);
    bool said = !result.ok && result.error.empty() && result.refusals.size() == reasons.size();
    for (const auto& reason : reasons)
        said = said && std::any_of(result.refusals.begin(), result.refusals.end(),
                                   [&](const std::string& refusal) { return Holds(refusal, reason); });
    Check(said, what + ": refused with its reason");
    if (!said) std::cout << "         " << AllOf(result) << "\n";
    Check(NothingAt(request.out), what + ": nothing is written");
}

void Refused(const std::string& what, const std::vector<Step>& steps, const std::vector<Wire>& wires,
             const std::vector<std::string>& reasons) {
    Refused(what, RequestFor(steps, wires), reasons);
}

void Refused(const std::string& what, const std::vector<Step>& steps, const std::vector<std::string>& reasons) {
    Refused(what, steps, InARow(steps), reasons);
}

// Stopped by an error that holds `part`, with nothing written.
void Fails(const std::string& what, const TablePackageRequest& request, const std::string& part,
           const std::function<bool()>& cancelled = {}) {
    const auto result = cyxwiz::ExportTablePackage(request, cancelled);
    Check(!result.ok && result.refusals.empty() && Holds(result.error, part), what + ": stopped, " + AllOf(result));
    Check(NothingAt(request.out), what + ": nothing is written");
}

constexpr const char* kNoSubgraphs =
    "the graph has a subgraph or a Preparation Recipe, and a package does not take graphs with those yet, collapsed or "
    "expanded: the steps must stand in the graph itself";

// Makes the graph file one with an expanded subgraph, which the editor saves
// as a record of its own.
void AddSubgraph(const fs::path& file) {
    std::ifstream in(file, std::ios::binary);
    auto graph = nlohmann::json::parse(in, nullptr, false);
    in.close();
    graph["subgraph_contract_version"] = 1;
    graph["subgraphs"] = nlohmann::json::array({nlohmann::json::object({{"node_id", 9}, {"expanded", true}})});
    WriteText(file, graph.dump());
}

// "Row Filter (node type 47)".
std::string StepType(gui::NodeType type) {
    return cyxwiz::FittingNodeKind(type) + " (node type " + std::to_string(static_cast<int>(type)) + ")";
}

void CheckRefusedBeforeTheRun() {
    const Step rows = Input("Rows", "rows.parquet");
    Refused("A graph with a loss", {rows, Cox("risk"), Split(), {gui::NodeType::CoxLoss, "Loss", {}}}, {{1, 2}, {2, 3}},
            {"trains a network ('Loss' ("});
    Refused("No Data Split", {rows, Cox("risk")}, {"the graph has no Data Split"});
    Refused("A time series", {rows, {gui::NodeType::TimeSeriesWindow, "Windows", {}}}, {"'Windows' ("});
    Refused("A Data Split alone", {rows, Split()}, std::vector<Wire>{}, {"nothing is wired to the Data Split's training rows"});
    Refused("No model step", {rows, Fill("mean"), Split()}, {"no model step comes before the Data Split"});
    Step second = Cox("risk_2");
    second.name = "Second model";
    Refused("Two answers", {rows, Cox("risk"), second, Split()}, {"no one answer a package can hold"});
    Refused("Steps with no translation, all named",
            {rows, {gui::NodeType::LogTransform, "Logarithm", {}}, Sql("Chance", "SELECT *, RANDOM () AS r FROM input"),
             {gui::NodeType::FilterRows, "Recent", {{"condition", "id < 5 OR current_date > DATE '2020-01-01'"}}}, Cox("risk"),
             Split()},
            {"'Logarithm' (", "'Chance' (", "'Recent' ("});
    Refused("Models fitted elsewhere",
            {rows, {gui::NodeType::TreeModelPredictor, "Old trees", {}}, {gui::NodeType::ClassicModelPredictor, "Old model", {}},
             Cox("risk"), Split()},
            {"'Old trees' (", "'Old model' ("});
    const Step scale = {gui::NodeType::StandardScaler, "Scale", {{"columns", "x,y"}}};
    Step linked = With(scale, {{"operation_mode", "transform_only"}});
    linked.name = "Same scale";
    Refused("Fitted values from another step", {rows, scale, linked, Cox("risk"), Split()},
            {{1, 2}, {2, 3}, {2, 3, 1, 1}, {3, 4}, {4, 5}}, {"'Same scale' (Standard Scaler) takes its fitted values from another step"});
    Refused("Chance by name", {rows, Sql("Chance", "SELECT *, random() AS r FROM input"), Cox("risk"), Split()},
            {"uses random(), which gives another answer at each run"});
    for (const std::string call : {"reservoir_quantile(a, 0.5)", "current_localtime()", "current_localtimestamp()"})
        Refused("Another answer each time, " + call,
                {rows, Sql("Chance", "SELECT *, " + call + " AS r FROM input"), Cox("risk"), Split()},
                {"uses " + call.substr(0, call.find('(')) + "(), which gives another answer at each run"});

    const auto source = [](const std::map<std::string, std::string>& more) {
        return std::vector<Step>{Input("Rows", "rows.parquet", more), Cox("risk"), Split()};
    };
    Refused("Pictures", source({{"file_category", "image"}}), {"it reads 'image' data"});
    Refused("A web address", source({{"source_type", "url"}}), {"it reads from 'url'"});
    Refused("No file", source({{"file_path", ""}}), {"it names no file"});
    Refused("A JSON file", source({{"file_type", "json"}}), {"its file is read as 'json'"});
    for (const std::string rows_to_skip : {"two", "-1", "3 rows"})
        Refused("Rows to skip: " + rows_to_skip, source({{"file_type", "csv"}, {"skip_rows", rows_to_skip}}),
                {"it skips '" + rows_to_skip + "' rows at the start of its file (skip_rows)"});
    Refused("A row limit that is no number", source({{"file_type", "csv"}, {"max_rows", "many"}}),
            {"it reads 'many' rows of its file at most (max_rows), and that must be a whole number"});
    const Step join = {gui::NodeType::JoinTables, "Join", {{"join_type", "left"}, {"left_on", "kind"}, {"right_on", "key"}}};
    Refused("Two Data Inputs with one name", {rows, Input("Rows", "groups.parquet"), join, Cox("risk"), Split()},
            {{1, 3, 0}, {2, 3, 1}, {3, 4}, {4, 5}}, {"two Data Inputs are named 'Rows'"});

    // Expanding it helps nothing: the file holds a subgraph then too.
    const TablePackageRequest expanded = RequestFor(CoxGraph(), InARow(CoxGraph()));
    AddSubgraph(expanded.graph);
    Refused("An expanded subgraph", expanded, {kNoSubgraphs});
    Refused("A subgraph", {rows, {gui::NodeType::Subgraph, "Prepare", {}}, Cox("risk"), Split()}, {kNoSubgraphs});
}

// A step the data pipeline runs without a rule here would be refused with no
// reason that helps. The pipeline itself says which steps it runs.
void CheckEveryStepHasARule() {
    const std::set<std::string> kinds = {"source", "sql", "scale", "rename", "cox", "trees"};
    std::set<gui::NodeType> with_rule;
    for (const auto& rule : cyxwiz::PackageStepRules()) {
        const std::string kind = rule.kind, reason = rule.reason;
        const std::string row = "the rule of " + StepType(rule.type);
        Check(with_rule.insert(rule.type).second, row + ": there is one");
        Check(kinds.count(kind) > 0 || ((kind == "skip" || kind.empty()) && !reason.empty()),
              row + ": a kind the package's programs know, or a reason");
        // "why: what to do instead".
        Check(!kind.empty() || Holds(reason, ": "), row + ": a refusal says what to do");
    }
    int run = 0;
    std::string without;
    for (int number = 0; number < static_cast<int>(gui::NodeType::Unknown); ++number) {
        const auto type = static_cast<gui::NodeType>(number);
        if (!cyxwiz::ResolvePipelineRuntimeSupport(cyxwiz::PipelineTypeName(type)).pipeline_executor_supported) continue;
        ++run;
        if (!with_rule.count(type)) without += "\n         " + StepType(type);
    }
    Check(run > 0, "the pipeline runs " + std::to_string(run) + " types of steps");
    Check(without.empty(), "each of them has a rule" +
                               (without.empty() ? without
                                                : "; these have none, add a row for each to PackageStepRules in "
                                                  "src/core/table_package.cpp (a kind, or why a package cannot hold the step "
                                                  "and what to do instead):" + without));
}

// New rows are all marked as test rows: a step that decides by the marks would
// give them another answer.
void CheckRefusedMarks() {
    const Step rows = Input("Rows", "rows.parquet");
    const auto refused = [&](const std::string& what, const Step& step) {
        Refused(what, {rows, step, Cox("risk"), Split()}, {") decides by __partition__, the rows' Train, Validation and Test marks"});
    };
    refused("The mean of the Train rows",
            Sql("Step", "SELECT * REPLACE (COALESCE(a, (SELECT AVG(a) FROM input WHERE __partition__ = 0)) AS a) FROM input"));
    refused("A column made of the marks",
            Sql("Step", "SELECT *, CASE WHEN \"__PARTITION__\" = 2 THEN 1 ELSE 0 END AS is_test FROM input"));
    refused("A sum of the Train rows", Sql("Step", "SELECT *, SUM(a) FILTER (WHERE t.__partition__ = 0) OVER () AS total FROM input t"));
    refused("The first row by the marks", Sql("Step", "SELECT *, FIRST_VALUE(a) OVER (ORDER BY __partition__) AS first_a FROM input"));
    refused("The marks under another name", Sql("Step", "SELECT *, __partition__ AS part FROM input"));
    refused("Two tables joined by the marks", Sql("Step", "SELECT l.* FROM input l JOIN input r USING (id, __partition__)"));
    const Step filter = {gui::NodeType::FilterRows, "Step", {{"condition", "__partition__ = 0"}}};
    refused("A Row Filter by the marks", filter);
    const Step formula = {gui::NodeType::MathFormula, "Step", {{"output_column", "made"}, {"formula", "a * __partition__"}}};
    refused("A formula of the marks", formula);
    const Step sums = {gui::NodeType::GroupByAggregate, "Step",
                       {{"group_columns", "id"}, {"aggregations", "SUM(a) FILTER (WHERE __partition__ = 0) AS total"}}};
    refused("A GroupBy that sums the Train rows", sums);
    const Step join = {gui::NodeType::JoinTables, "Step",
                       {{"join_type", "left"}, {"left_on", "__partition__"}, {"right_on", "__partition__"}}};
    Refused("A Joiner on the marks", {rows, Input("Groups", "groups.parquet"), join, Cox("risk"), Split()},
            {{1, 3, 0}, {2, 3, 1}, {3, 4}, {4, 5}}, {") decides by __partition__"});
}

// How a refusal of a query begins that can use the marks without naming them.
constexpr const char* kByList = "names a table's columns in a list after its alias, as in t(a, b)";
constexpr const char* kWholeRows = "uses EXCEPT or INTERSECT, which compare whole rows";
constexpr const char* kByPattern = "takes columns by a pattern or a list with COLUMNS(...)";
constexpr const char* kByNumber = "takes a column by its place, as in #1";
constexpr const char* kByText = "reads a query or a table that a text names, with query(...) or query_table(...)";

// The queries alone, more ways to write them than the graphs here run.
void CheckHiddenUsesOfMarks() {
    for (const std::string query :
         {"SELECT t.i FROM input, unnest([10, 20]) WITH ORDINALITY AS t(v, i)", "SELECT i FROM range(5) WITH ORDINALITY t(v, i)",
          "SELECT rate FROM (VALUES ('a', 1.5::DECIMAL(10, 2)), ('b', 2.5::DECIMAL(10, 2)), ('c' || upper('d'), 2 * round(1.2))) v(kind, rate)",
          "SELECT rate FROM VALUES ('a', 1.5), ('b', 2 * round(1.2)::DECIMAL(10, 2)) AS v(kind, rate), input",
          "WITH v(kind, rate) AS (VALUES ('a', 1.5), ('b', 2.5::DECIMAL(10, 2))) SELECT rate FROM v",
          "SELECT * EXCLUDE (x) FROM input", "SELECT * EXCEPT (x) FROM input", "SELECT count(*) FROM input",
          "SELECT * FROM l UNION ALL SELECT * FROM r", "SELECT * FROM l UNION ALL BY NAME (SELECT * FROM r)",
          "SELECT x AS \"#1\", 'NATURAL JOIN, COLUMNS(*), #1' AS note FROM input -- EXCEPT SELECT",
          "SELECT \"columns\", query FROM input WHERE query IN (1, 2)"}) {
        const auto uses = cyxwiz::HiddenUsesOfMarks(query);
        Check(uses.empty(), "No hidden use of the marks: " + query + (uses.empty() ? "" : ", but it " + uses.front()));
    }
    const std::pair<std::string, std::string> hidden[] = {
        {"SELECT p FROM unnest([10, 20]) WITH ORDINALITY AS o(v, i), input t(id, p)", kByList},
        {"SELECT p FROM VALUES (1), (2) AS v(a), input t(id, p)", kByList},
        {"SELECT p FROM (VALUES (1), (2)) v(a), (SELECT * FROM input) t(id, p)", kByList},
        {"SELECT * FROM l EXCEPT DISTINCT ((SELECT * FROM r))", kWholeRows},
        {"FROM l SELECT * INTERSECT FROM r", kWholeRows},
        {"TABLE l EXCEPT TABLE r", kWholeRows},
        {"SELECT id FROM l EXCEPT VALUES (1), (2)", kWholeRows},
        {"SELECT * FROM l INTERSECT (WITH t AS (SELECT * FROM r) SELECT * FROM t)", kWholeRows},
        {"SELECT list_sum([*COLUMNS(* EXCLUDE (id))]) AS total FROM input", kByPattern},
        {"SELECT l.columns ([ 'x' ]) FROM l", kByPattern},
        {"SELECT # 11 AS part FROM input", kByNumber},
        {"SELECT * FROM \"Query\"('SELECT * FROM input')", kByText},
        {"SELECT * FROM query_table(['l', 'r'])", kByText}};
    for (const auto& [query, reason] : hidden) {
        const auto uses = cyxwiz::HiddenUsesOfMarks(query);
        Check(uses.size() == 1 && uses.front().rfind(reason, 0) == 0 && Holds(uses.front(), "marks (__partition__)"),
              "A hidden use of the marks: " + query);
    }
}

void CheckRefusedAfterTheRun() {
    const Step rows = Input("Rows", "rows.parquet");
    Refused("A query that drops the marks",
            {rows, Sql("Short", "SELECT id, x, y, \"time\", event FROM input"), Cox("risk"), Split()},
            {"'Cox Model' needs one mark for each row. Add __partition__ to the columns its query selects"});
    Refused("A scaler without the marks",
            {rows, Sql("Short", "SELECT id, x, y, \"time\", event FROM input"),
             {gui::NodeType::StandardScaler, "Scale", {{"columns", "x,y"}}}, Cox("risk"), Split()},
            {"'Scale' needs one mark for each row"});
    const Step groups = Input("Groups", "groups.parquet");
    const Step join = {gui::NodeType::JoinTables, "Join", {{"join_type", "left"}, {"left_on", "kind"}, {"right_on", "key"}}};
    Refused("A Join's two marks", {rows, groups, join, Cox("risk"), Split()}, {{1, 3, 0}, {2, 3, 1}, {3, 4}, {4, 5}},
            {"'Join' ("});
    Refused("The coefficients as the rows", {rows, Cox("risk"), Sql("Read them", "SELECT * FROM input"), Split()},
            {{1, 2}, {2, 3, 0, 2}, {3, 4}}, {"output of 'Cox Model'"});

    // A query that can decide by the marks without a sign of it: a NATURAL join
    // can match them too, and a list gives them another name.
    const std::string natural = "has a NATURAL join, which joins on every column the two tables share, and they can share the rows' "
                                "Train, Validation and Test marks (__partition__): ";
    Refused("A NATURAL join",
            {rows, Sql("Step", "SELECT l.* FROM input l NATURAL JOIN (SELECT id, __partition__ FROM input) r ORDER BY l.id"),
             Cox("risk"), Split()},
            {"'Step' (SQL Query) " + natural});
    Step two_tables = Sql("Step", "SELECT l.* FROM l NATURAL LEFT JOIN r ORDER BY l.id");
    two_tables.parameters[cyxwiz::kSqlInputAliasesParameter] = "l, r";
    Refused("A NATURAL join of two Data Inputs", {rows, groups, two_tables, Cox("risk"), Split()},
            {{1, 3, 0}, {2, 3, 1}, {3, 4}, {4, 5}}, {natural});
    Refused("A NATURAL join with a table without marks",
            {rows, Sql("Step", "SELECT * FROM input NATURAL JOIN (SELECT id, x * 2 AS twice FROM input) ORDER BY id"), Cox("risk"),
             Split()},
            {natural});
    const std::string selected = "SELECT id, x, y, \"time\", event, __partition__ FROM input";
    const std::string by_name = "SELECT id, x - (SELECT AVG(x) FROM t WHERE p = 0) AS x, y, \"time\", event, p AS __partition__ FROM t";
    const std::string by_row = "SELECT id, x + p AS x, y, \"time\", event, p AS __partition__ FROM ";
    for (const std::string& query :
         {"WITH t(id, x, y, \"time\", event, p) AS (" + selected + ") " + by_name,
          "WITH t(id, x, y, \"time\", event, p) AS MATERIALIZED (" + selected + ") " + by_name,
          by_row + "(" + selected + ") AS t(id, x, y, \"time\", event, p)", by_row + "(" + selected + ") t(id, x, y, \"time\", event, p)",
          by_row + "input AS t(id, a, b, narrow, whole, kind, x, y, \"time\", event, p)",
          by_row + "range(1) AS r(i), input t(id, a, b, narrow, whole, kind, x, y, \"time\", event, p)"})
        Refused("Columns named by their place, " + query, {rows, Sql("Step", query + " ORDER BY id"), Cox("risk"), Split()},
                {std::string("'Step' (SQL Query) ") + kByList});
    const std::pair<std::string, std::string> unnamed[] = {
        {"SELECT * FROM input EXCEPT SELECT * FROM input WHERE id > 40", kWholeRows},
        {"SELECT * FROM input INTERSECT ALL (SELECT * FROM input WHERE id < 40)", kWholeRows},
        {"SELECT id, COLUMNS('^(x|y|time|event|__p.*)$') FROM input", kByPattern},
        {"SELECT *, greatest(*COLUMNS('^(x|__p.*)$')) AS most FROM input", kByPattern},
        {"SELECT *, #11 + 0 AS part FROM input", kByNumber},
        {"SELECT * FROM query('SELECT * REPLACE (x + __partition__ AS x) FROM input')", kByText},
        {"SELECT * FROM query_table('input')", kByText}};
    for (const auto& [query, reason] : unnamed)
        Refused("The marks without their name, " + query, {rows, Sql("Step", query + " ORDER BY id"), Cox("risk"), Split()},
                {"'Step' (SQL Query) " + reason});

    Refused("An answer left out", {rows, Cox("risk"), {gui::NodeType::SelectColumns, "Columns", {{"columns", "id,x"}}}, Split()},
            {"has no column 'risk'"});

    arrow::Decimal128Builder prices(arrow::decimal128(10, 2));
    for (int i = 0; i < 60; ++i) (void)prices.Append(arrow::Decimal128(100 + i));
    std::shared_ptr<arrow::Array> price;
    (void)prices.Finish(&price);
    WriteTable(DataFile("priced.parquet"), WithColumn(RowsTable(60), "price", price));
    Refused("A type a package cannot hold", {Input("Priced", "priced.parquet"), Cox("risk"), Split()},
            {"column 'price' of 'Priced' (", "column 'price' of 'Cox Model' ("});

    // Trees that split between -infinity and a number have that infinity as
    // the split, and their file has null for it.
    std::vector<std::optional<double>> low, amount;
    for (int i = 0; i < 60; ++i) {
        low.push_back(i % 2 == 0 ? -std::numeric_limits<double>::infinity() : 1.0);
        amount.push_back(i % 2 == 0 ? 1.0 : 10.0);
    }
    WriteTable(DataFile("infinite.parquet"),
               WithColumn(WithColumn(RowsTable(60), "low", Column<arrow::DoubleBuilder>(low)), "amount",
                          Column<arrow::DoubleBuilder>(amount)));
    Refused("Trees that split at an infinite value",
            {Input("Rows", "infinite.parquet"),
             With(Boosted("told"), {{"objective", "numbers"}, {"target_col", "amount"}, {"feature_cols", "low"}}), Split()},
            {"learned from an infinite value, and its model file has no number for a split of 'low'"});

    Step both = Sql("Both", "SELECT r.* FROM r LEFT JOIN g ON r.kind = g.key");
    both.parameters[cyxwiz::kSqlInputAliasesParameter] = "r, g";
    Refused("A Test input beside several Data Inputs", {rows, groups, both, Cox("risk"), Split(), Input("New rows", "rows.parquet")},
            {{1, 3, 0}, {2, 3, 1}, {3, 4}, {4, 5}, {6, 5, 2}}, {"the rows cannot be marked"});

    TablePackageRequest unknown = RequestFor(CoxGraph(), InARow(CoxGraph()));
    unknown.answer_columns = {"time", "nothing"};
    Refused("An answer column of no input", unknown, {"the answer column 'nothing' is a column of no Data Input"});
}

void CheckFailures() {
    const Step rows = Input("Rows", "rows.parquet");
    TablePackageRequest request = RequestFor(CoxGraph(), InARow(CoxGraph()));
    Fails("A cancelled export", request, "cancelled", [] { return true; });
    request.graph = g_work / "graphs" / "none.cyxgraph";
    Fails("No graph file", request, "cannot be opened");
    const std::vector<Step> on_disk = {Input("Rows", "rows.parquet", {{"force_disk_backed", "true"}}), Cox("risk"), Split()};
    Fails("A table on disk", RequestFor(on_disk, InARow(on_disk)), "on disk");
    const std::vector<Step> broken = {rows, Sql("Broken", "SELECT no_such_column FROM input"), Cox("risk"), Split()};
    Fails("A query that fails", RequestFor(broken, InARow(broken)), "no_such_column");
    TablePackageRequest all_rows = RequestFor({rows, Cox("risk"), Split(), Input("Checked", "rows.parquet")},
                                              {{1, 2}, {2, 3}, {4, 3, 1}});
    all_rows.fit = PackageFit::AllRows;
    Fails("All rows beside a Validation input", all_rows, "Validation input");

    // A folder with something in it is left as it is.
    TablePackageRequest taken = RequestFor(CoxGraph(), InARow(CoxGraph()));
    taken.out = g_work / "taken";
    fs::create_directories(taken.out);
    WriteText(taken.out / "mine.txt", "mine");
    const auto result = cyxwiz::ExportTablePackage(taken);
    Check(!result.ok && Holds(result.error, "is there already"), "A folder in use: " + result.error);
    Check(FilesOf(taken.out) == std::map<std::string, std::string>{{"mine.txt", "mine"}}, "A folder in use keeps its files");
}

// ---- A file another graph wrote -----------------------------------------------------

// Runs the graph as Execute Pipeline does: its export writes the file, and the
// lineage beside that names the graph, unless it is not `saved`.
void RunGraph(const fs::path& file, bool saved = true) {
    const auto graph = ReadGraph(file);
    const cyxwiz::RemoveAfter scratch{cyxwiz::NewFoldsScratch("table_package_test_")};
    nlohmann::json pipeline;
    std::string error;
    bool ran = cyxwiz::PipelineJsonFromGraph(graph.nodes, graph.links, pipeline, error);
    if (saved) pipeline["graph"] = file.string();
    cyxwiz::PipelineExecutor executor;
    executor.SetProjectRoot(file.parent_path().string());
    executor.SetArtifactRoot((scratch.path / "artifacts").string());
    executor.SetIngestionCacheRoot((scratch.path / "ingestion").string());
    ran = ran && executor.ExecutePipeline(pipeline.dump());
    Check(ran, "'" + file.filename().string() + "' runs " + error + executor.GetLastError());
    executor.ReleaseAll();
}

// The graph of `steps`, run with its last step's table written to the data
// file `out`.
fs::path WriteAndRun(const std::string& name, std::vector<Step> steps, std::vector<Wire> wires, const std::string& out) {
    const int last = static_cast<int>(steps.size());
    const bool csv = fs::path(out).extension() == ".csv";
    steps.push_back({csv ? gui::NodeType::ExportCSV : gui::NodeType::ExportParquet, "Write", {{"path", DataFile(out).string()}}});
    wires.push_back({last, last + 1});
    const fs::path file = WriteGraph(name, steps, wires);
    RunGraph(file);
    return file;
}

fs::path WriteAndRun(const std::string& name, const std::vector<Step>& steps, const std::string& out) {
    return WriteAndRun(name, steps, InARow(steps), out);
}

bool AnyHolds(const std::vector<std::string>& lines, const std::string& part) {
    return std::any_of(lines.begin(), lines.end(), [&](const std::string& line) { return Holds(line, part); });
}

// Two raw files one graph joins and sums, and another graph's model on the
// file it wrote: the package reads the raw files.
void CheckFromRawFiles() {
    // The first graph names its files from its own folder, not the model
    // graph's.
    const fs::path raw = g_work / "graphs" / "earlier" / "raw";
    fs::create_directories(raw);
    WriteTable(raw / "rows.parquet", RowsTable(60));
    WriteTable(raw / "new_rows.parquet", NewRows());
    WriteTable(raw / "visits.parquet", VisitsTable());
    const auto prepare = [](const std::string& name, const std::string& rows, const std::string& out) {
        Step join = Sql("Join them",
                        "SELECT r.*, s.visits, s.total FROM rows_in r LEFT JOIN sums s ON r.id = s.row_id ORDER BY r.id");
        join.parameters[cyxwiz::kSqlInputAliasesParameter] = "rows_in, sums";
        WriteAndRun(name,
                    {TableInput("Rows", rows), TableInput("Visits", "raw/visits.parquet"),
                     {gui::NodeType::GroupByAggregate, "Sums",
                      {{"group_columns", "row_id"}, {"aggregations", "COUNT(*) AS visits, SUM(amount) AS total"}}},
                     join},
                    {{1, 4, 0}, {2, 3}, {3, 4, 1}}, out);
    };
    prepare("earlier/prepare", "raw/rows.parquet", "joined.parquet");
    prepare("earlier/prepare_new", "raw/new_rows.parquet", "joined_new.parquet");

    const std::map<std::string, std::string> label = {{"label_column", "event"}};
    const fs::path graph = WriteGraph("from_raw_files",
                                      {Input("Joined", "joined.parquet", label), Fill("mean"), Cox("risk"), Split(),
                                       Input("New rows", "joined_new.parquet", label)},
                                      {{1, 2}, {2, 3}, {3, 4}, {5, 4, 2}});
    const Table table = EngineTable(graph);
    const auto made = ExportCase("from_raw_files", graph);
    CheckFiles("from_raw_files", {"model/n3_cox.json"});
    Check(AnyHolds(made.steps, "'Rows' (Data Input) of 'prepare.cyxgraph': 10 columns") &&
              AnyHolds(made.steps, "'Joined' (Data Input): reads 'joined.parquet', the table of 'Join them' of 'prepare.cyxgraph'"),
          "from_raw_files: the chain names the graph before and what it wrote");
    Check(!AnyHolds(made.outcomes, "learned from every row") && !AnyHolds(made.outcomes, "another order"),
          "from_raw_files: nothing learned before, and the file's own order");

    using nlohmann::json;
    const auto plan = PlanOf("from_raw_files");
    const auto& sources = plan.at("sources");
    Check(sources.size() == 2 && sources.at(0).at("id") == "g1.n1" && sources.at(0).at("name") == "Rows" &&
              sources.at(0).at("file") == "rows.parquet" && sources.at(0).at("marks") == false &&
              sources.at(1).at("name") == "Visits",
          "from_raw_files: the inputs are the raw files");
    Check(sources.at(0).at("answer") == json::array({"time", "event"}) && sources.at(1).at("answer").empty(),
          "from_raw_files: the raw rows may come without the answer");
    std::vector<std::string> ids;
    for (const auto& step : plan.at("steps")) ids.push_back(step.at("id").get<std::string>());
    Check(ids == std::vector<std::string>{"g1.n3", "g1.n4", "n1", "n2", "n3"}, "from_raw_files: the steps of both graphs, in order");
    const auto& read = plan.at("steps").at(2);
    Check(read.at("kind") == "read" && read.at("input") == "g1.n4" && read.at("marks") == true && !read.contains("csv") &&
              read.at("columns").size() == 12,
          "from_raw_files: the model graph's Data Input reads the table made before it");
    const auto& before = plan.at("earlier_graphs");
    Check(before.size() == 1 && before.at(0).at("file") == "prepare.cyxgraph" && before.at(0).at("wrote") == "joined.parquet" &&
              before.at(0).at("prefix") == "g1.",
          "from_raw_files: the plan names the earlier graph");

    const auto ask = [&](const std::string& name, const Table& rows, const Table& expected) {
        WriteTable(CaseFolder(name) / "rows.parquet", rows);
        WriteTable(CaseFolder(name) / "visits.parquet", VisitsTable());
        WriteCase(name,
                  {{"Rows=rows.parquet", "Visits=visits.parquet"},
                   "predictions.parquet",
                   "",
                   {std::to_string(rows->num_rows()) + " rows of 'Rows', 100 rows of 'Visits' read"}},
                  expected);
    };
    const auto marks = cyxwiz::PartitionValues(table);
    ask("from_raw_files", RowsTable(60),
        Without(RowsWhere(table, [&](size_t row) { return row < marks.size() && marks[row] != 2; }), kMarks));
    SamePackage("from_raw_files", "raw_new_rows");
    ask("raw_new_rows", Without(NewRows(), {"time", "event"}),
        Without(TestRows(table), {"time", "event", cyxwiz::kSplitPartitionColumn}));

    // The chain is told before a file is written, and the same bytes come out.
    TablePackageRequest again;
    again.graph = graph;
    again.out = g_work / "again_from_raw_files";
    std::vector<std::string> told;
    bool nothing_yet = false;
    again.before_writing = [&](const std::vector<std::string>& steps) {
        told = steps;
        nothing_yet = NothingAt(again.out);
    };
    Check(cyxwiz::ExportTablePackage(again).ok && FilesOf(again.out) == FilesOf(g_cases / "from_raw_files" / "package"),
          "from_raw_files: exported again, the same bytes");
    Check(nothing_yet && told == made.steps, "from_raw_files: the chain is told before anything is written");

    // Asked to stop at the table, the file is the input.
    again.out = CaseFolder("stopped_at_table") / "package";
    again.stop_at_table = true;
    const auto stopped = cyxwiz::ExportTablePackage(again);
    Check(stopped.ok, "stopped_at_table: the package is written " + AllOf(stopped));
    CheckFiles("stopped_at_table", {"model/n3_cox.json"});
    const auto short_plan = PlanOf("stopped_at_table");
    Check(short_plan.at("sources").size() == 1 && short_plan.at("sources").at(0).at("name") == "Joined" &&
              short_plan.at("steps").size() == 2 && !short_plan.contains("earlier_graphs"),
          "stopped_at_table: the model graph alone");
    fs::copy_file(DataFile("joined_new.parquet"), CaseFolder("stopped_at_table") / "rows.parquet");
    WriteCase("stopped_at_table", {{"Joined=rows.parquet"}, "predictions.parquet", "", {"20 rows read"}},
              Without(TestRows(table), kMarks));
}

// Three graphs, a CSV file and a Parquet file between them, a scaler in the
// second one, and one raw file that the first and the last graph read.
void CheckThreeGraphs() {
    WriteAndRun("first", {Input("Rows", "rows.parquet"), Sql("Fewer", "SELECT * FROM input WHERE id % 10 <> 9 ORDER BY id")},
                "first.csv");
    WriteAndRun("second",
                {Input("First", "first.csv", {{"file_type", "csv"}, {"has_header", "true"}}),
                 {gui::NodeType::StandardScaler, "Scale", {{"columns", "x,y"}}}},
                "second.parquet");
    Step join = Sql("Beside the raw rows",
                    "SELECT s.*, r.b AS raw_b, r.narrow AS raw_narrow FROM scaled s LEFT JOIN raw r ON s.id = r.id ORDER BY s.id");
    join.parameters[cyxwiz::kSqlInputAliasesParameter] = "scaled, raw";
    const fs::path graph = WriteGraph("third",
                                      {Input("Second", "second.parquet"), Input("Rows", "rows.parquet"), join, Cox("risk"), Split()},
                                      {{1, 3, 0}, {2, 3, 1}, {3, 4}, {4, 5}});
    const Table table = EngineTable(graph);
    const auto made = ExportCase("three_graphs", graph);
    CheckFiles("three_graphs", {"model/g2.n2_scale.json", "model/n4_cox.json"});
    const std::string learned =
        "'Scale' of 'second.cyxgraph' learned from every row it was given, the test rows of 'third.cyxgraph' too";
    Check(AnyHolds(made.outcomes, learned), "three_graphs: it says that a step before learned from the test rows");
    Check(Holds(FilesOf(g_cases / "three_graphs" / "package").at("README.md"), learned), "three_graphs: the README says so too");
    Check(AnyHolds(made.steps, "'Rows' (Data Input): the rows of 'Rows' of 'first.cyxgraph'"),
          "three_graphs: the raw file two graphs read is one input");

    const auto plan = PlanOf("three_graphs");
    Check(plan.at("sources").size() == 1 && plan.at("sources").at(0).at("id") == "g1.n1", "three_graphs: one raw file");
    std::map<std::string, nlohmann::json> steps;
    for (const auto& step : plan.at("steps")) steps[step.at("id").get<std::string>()] = step;
    Check(steps.size() == 7 && steps.count("g1.n2") && steps.count("g2.n2") && steps.count("n4"), "three_graphs: every graph's steps");
    Check(steps["g2.n1"].value("input", "") == "g1.n2" && steps["g2.n1"].contains("csv"),
          "three_graphs: what went through a CSV file goes through text again");
    Check(steps["n1"].value("input", "") == "g2.n2" && !steps["n1"].contains("csv") && steps["n2"].value("input", "") == "g1.n1" &&
              !steps["n2"].contains("csv"),
          "three_graphs: what each Data Input reads");
    WriteTable(CaseFolder("three_graphs") / "rows.parquet", RowsTable(60));
    WriteCase("three_graphs", {{"Rows=rows.parquet"}, "predictions.parquet", "", {"60 rows read"}}, Without(table, kMarks));
}

// An earlier graph that keeps only the rows with an answer gives new rows
// without one no row, and the program says which step.
void CheckNoRowFromBefore() {
    WriteAndRun("known", {Input("Rows", "rows.parquet"), Sql("Known", "SELECT * FROM input WHERE \"time\" IS NOT NULL ORDER BY id")},
                "known.parquet");
    const fs::path graph = WriteGraph("no_row_from_before", {Input("Table", "known.parquet"), Fill("mean"), Cox("risk"), Split()});
    ExportCase("no_row_from_before", graph);
    const Table answers = EngineTable(graph);
    WriteTable(CaseFolder("no_row_from_before") / "rows.parquet", Without(RowsTable(20), {"time", "event"}));
    WriteCase("no_row_from_before",
              {{"Rows=rows.parquet"}, "predictions.parquet", "", {"'Known' gave no row.", "The new rows hold no 'time', 'event'"}},
              Without(RowsWhere(answers, [](size_t) { return false; }), {"time", "event", cyxwiz::kSplitPartitionColumn}));
}

void CheckOtherOrder() {
    const auto steps = [](const std::string& order) {
        return std::vector<Step>{Input("Rows", "rows.parquet"), Sql("Order", "SELECT * FROM input ORDER BY id" + order)};
    };
    WriteAndRun("ordered", steps(""), "ordered.parquet");
    WriteGraph("ordered", steps(" DESC"));
    const auto made = ExportCase("other_order", WriteGraph("other_order", {Input("Table", "ordered.parquet"), Cox("risk"), Split()}));
    Check(AnyHolds(made.outcomes, "The rows of 'ordered.parquet' come in another order when 'ordered.cyxgraph' runs again"),
          "other_order: it says that the rows' order is another one");
}

// The rows of an earlier graph carry no marks, so its query may join by every
// column two tables share.
void CheckNaturalJoinBefore() {
    WriteAndRun("natural",
                {Input("Rows", "rows.parquet"),
                 Sql("Again", "SELECT * FROM input NATURAL JOIN (SELECT id, x * 2 AS twice FROM input) ORDER BY id")},
                "natural.parquet");
    const fs::path graph = WriteGraph("natural_join_before", {Input("Table", "natural.parquet"), Cox("risk"), Split()});
    const Table table = EngineTable(graph);
    ExportCase("natural_join_before", graph);
    WriteTable(CaseFolder("natural_join_before") / "rows.parquet", RowsTable(60));
    WriteCase("natural_join_before", {{"Rows=rows.parquet"}, "predictions.parquet", "", {"60 rows read"}}, Without(table, kMarks));
}

// A Data Input that reads only the first rows of its CSV file. The package
// scores every row of the one file it is given, and refuses a limit on a file
// that is one of several.
void CheckRowLimit() {
    std::string all = "id;x;y;time;event\n", first = all;
    for (int i = 0; i < 60; ++i) {
        const std::string row = CodeRow(i, "ixyte");
        all += row;
        if (i < 40) first += row;
    }
    WriteText(DataFile("all_rows.csv"), all);
    WriteText(DataFile("first_rows.csv"), first);
    const std::map<std::string, std::string> csv = {
        {"file_type", "csv"}, {"delimiter", ";"}, {"decimal_point", ","}, {"has_header", "true"}};
    const Step limited = With(Input("Rows", "all_rows.csv", csv), {{"max_rows", "40"}});

    // The Engine's answers for all the rows, by what it learns from the first.
    const fs::path cut = WriteGraph("first_rows", {Input("Rows", "first_rows.csv", csv), Cox("risk"), Split()});
    const Table answers = EngineTableFor(ReadGraph(cut), {{"Rows", DataFile("all_rows.csv")}});
    const auto made = ExportCase("row_limit", WriteGraph("row_limit", {limited, Cox("risk"), Split()}));
    Check(Holds(made.fit, " of 40"), "row_limit: it was fitted on the first rows, " + made.fit);
    WriteText(CaseFolder("row_limit") / "rows.csv", all);
    WriteCase("row_limit", {{"Rows=rows.csv"}, "predictions.parquet", "", {"60 rows read"}}, answers);

    WriteText(DataFile("groups.csv"), "key,weight\nk0,1.5\nk1,\nk2,2.5\nk3,4\n");
    const auto beside = [](const std::string& limit) {
        return RequestFor(
            {Input("Rows", "rows.parquet", {{"max_rows", "5"}}),
             Input("Groups", "groups.csv", {{"file_type", "csv"}, {"has_header", "true"}, {"max_rows", limit}}),
             {gui::NodeType::JoinTables, "Join", {{"join_type", "left"}, {"left_on", "kind"}, {"right_on", "key"}}},
             Sql("One mark", "SELECT id, x, y, kind, weight, \"time\", event, __partition__ FROM input ORDER BY id"), Cox("risk"), Split()},
            {{1, 3, 0}, {2, 3, 1}, {3, 4}, {4, 5}, {5, 6}});
    };
    Refused("The first rows of a file beside another", beside("3"),
            {"'Groups' (Data Input) reads only the first 3 rows of its file (Limit dataset rows, max_rows), and a package reads "
             "every row of the files it is given: turn that limit off (0 is every row), or take the wanted rows with a Row Filter or "
             "an SQL Query"});
    const TablePackageRequest no_limit = beside("0");
    const auto whole = cyxwiz::ExportTablePackage(no_limit);
    Check(whole.ok, "A limit of 0 is none, and the Engine reads a Parquet file whole whatever its limit: exported " + AllOf(whole));
    fs::remove_all(no_limit.out);

    // Behind a file that another graph wrote.
    WriteAndRun("limited", {limited, Sql("Order", "SELECT * FROM input ORDER BY id")}, "limited.csv");
    const std::vector<Step> model = {
        Input("Table", "limited.csv", {{"file_type", "csv"}, {"has_header", "true"}, {"max_rows", "30"}}), Cox("risk"), Split()};
    TablePackageRequest request = RequestFor(model, InARow(model));
    Refused("The first rows, in two graphs", request,
            {"'limited.cyxgraph', which wrote 'limited.csv': 'Rows' (Data Input) reads only the first 40 rows of its file",
             "'Table' (Data Input) reads only the first 30 rows of its file"});
    request.stop_at_table = true;
    const auto stopped = cyxwiz::ExportTablePackage(request);
    Check(stopped.ok, "The first rows, in two graphs: exported from the table when that is asked for " + AllOf(stopped));
    fs::remove_all(request.out);
}

void CheckRefusedEarlierGraphs() {
    WriteTable(DataFile("raw.parquet"), RowsTable(60));
    const Step rows = Input("Rows", "raw.parquet");
    const Step order = Sql("Order", "SELECT * FROM input ORDER BY id");
    const std::vector<Step> model = {Input("Table", "made.parquet"), Cox("risk"), Split()};
    TablePackageRequest request = RequestFor(model, InARow(model));
    const auto write = [&] { return WriteAndRun("source", {rows, order}, "made.parquet"); };

    write();
    WriteTable(DataFile("made.parquet"), RowsTable(59));
    Refused("A file changed since", request,
            {"'made.parquet' was changed after 'source.cyxgraph' wrote it: run that graph again; --stop-at-table"});
    request.stop_at_table = true;
    Check(cyxwiz::ExportTablePackage(request).ok, "A file changed since: it is exported from the file when that is asked for");
    fs::remove_all(request.out);
    request.stop_at_table = false;

    RunGraph(write(), /*saved=*/false);
    Refused("A graph that was never saved", request, {"'made.parquet' was written by a graph that had not been saved"});
    write();
    WriteText(cyxwiz::LineagePathFor(DataFile("made.parquet").string()), "{");
    Refused("A lineage file that is broken", request, {"what made 'made.parquet' cannot be told"});
    fs::remove(write());
    Refused("A graph that is gone", request, {"the graph that wrote 'made.parquet' is not at '"});
    WriteText(write(), "no graph");
    Refused("A graph that cannot be read", request, {"'source.cyxgraph', which wrote 'made.parquet', cannot be read"});
    write();
    WriteGraph("source", {rows});
    Refused("A step that is gone", request, {"'source.cyxgraph' no longer has the step 'Order' that 'made.parquet' is from"});

    // The graph was changed since, and its steps give other rows.
    write();
    WriteGraph("source", {rows, Sql("Order", "SELECT * FROM input WHERE id < 50 ORDER BY id")});
    Refused("Fewer rows now", request,
            {"'source.cyxgraph', which wrote 'made.parquet': its steps give another table now (the file holds 60 rows, and there are "
             "50 now): run that graph again"});
    WriteGraph("source", {rows, Sql("Order", "SELECT * REPLACE (x + 0.001 AS x) FROM input ORDER BY id")});
    Refused("Other values now", request, {"(column 'x' holds other values now)"});
    WriteGraph("source", {rows, Sql("Order", "SELECT * EXCLUDE (event) FROM input ORDER BY id")});
    Refused("A column less now", request, {"(column 10 is 'event' in the file and none now)"});
    WriteGraph("source", {rows, Sql("Order", "SELECT no_such_column FROM input")});
    Fails("An earlier graph that does not run", request, "'source.cyxgraph', which wrote 'made.parquet', did not run again");

    write();
    WriteTable(DataFile("raw.parquet"), RowsTable(61));
    Refused("A raw file changed since", request, {"'raw.parquet', which it reads, was changed since: run that graph again"});
    fs::remove(DataFile("raw.parquet"));
    Refused("A raw file that is gone", request, {"raw.parquet' is not there: put it back"});
    WriteTable(DataFile("raw.parquet"), RowsTable(60));

    // What a package cannot hold is refused in an earlier graph too, by the
    // names of the step and its graph.
    write();
    WriteGraph("source",
               {rows, order, {gui::NodeType::LogTransform, "Logarithm", {}}, Sql("Chance", "SELECT *, random() AS r FROM input")},
               {{1, 3}, {3, 4}, {4, 2}});
    Refused("Steps with no translation before", request,
            {"'source.cyxgraph', which wrote 'made.parquet': 'Logarithm' (", "'Chance' (SQL Query) uses random()"});
    const Step scale = {gui::NodeType::StandardScaler, "Scale", {{"columns", "x,y"}}};
    WriteAndRun("source", {rows, scale}, "made.parquet");
    WriteGraph("source", {rows, scale, Split()});
    Refused("A step before that learned from a split's Train rows", request,
            {"'Scale' (Standard Scaler) learned from the Train rows of that graph's own Data Split"});
    AddSubgraph(write());
    Refused("A subgraph before", request,
            {"'source.cyxgraph', which wrote 'made.parquet': " + std::string(kNoSubgraphs) + "; --stop-at-table"});

    // The file holds the model's coefficients, not the rows it hands on.
    RunGraph(WriteGraph("source",
                        {rows, Cox("risk"), {gui::NodeType::ExportParquet, "Write", {{"path", DataFile("made.parquet").string()}}}},
                        {{1, 2}, {2, 3, 0, 2}}));
    Refused("A step's second output before", request,
            {"'source.cyxgraph', which wrote 'made.parquet': that file holds the Coefficients output of 'Cox Model' (Cox Model), and "
             "a package follows each step's rows only. Copy the file to another name, without the .lineage.json beside it, and let "
             "the Data Input read the copy: it is a file of its own then, which you give with the new rows; --stop-at-table"});

    // The two files are made from each other.
    WriteTable(DataFile("other.parquet"), RowsTable(60));
    const auto from_other = [&] { WriteAndRun("source", {Input("Other", "other.parquet"), order}, "made.parquet"); };
    from_other();
    WriteAndRun("back", {Input("Made", "made.parquet"), order}, "other.parquet");
    from_other();
    Refused("A chain without a beginning", request, {"'made.parquet' is made from itself"});

    // One name for two files.
    write();
    const Step join = {gui::NodeType::JoinTables, "Join", {{"join_type", "left"}, {"left_on", "kind"}, {"right_on", "key"}}};
    Refused("Two Data Inputs with one name in two graphs",
            {Input("Table", "made.parquet"), Input("Rows", "groups.parquet"), join, Cox("risk"), Split()},
            {{1, 3, 0}, {2, 3, 1}, {3, 4}, {4, 5}},
            {"two Data Inputs are named 'Rows', one in 'source.cyxgraph' and one in 'refused.cyxgraph'"});
}

// How a file is compared with the table its graph gives now.
void CheckTableMatch() {
    const Table rows = WithCells(RowsTable(60), "x", {{3, 0.3}});
    const auto same = [](const Table& in_file, const Table& now, bool same_order) {
        const auto match = cyxwiz::MatchTables(in_file, now);
        return match.difference.empty() && match.same_order == same_order;
    };
    const auto differs = [](const Table& in_file, const Table& now, const std::string& how) {
        const auto match = cyxwiz::MatchTables(in_file, now);
        if (match.difference != how) std::cout << "         " << match.difference << "\n";
        return match.difference == how;
    };
    std::vector<std::optional<int64_t>> back;
    for (int64_t row = rows->num_rows(); row > 0; --row) back.push_back(row - 1);
    const auto turned = arrow::compute::Take(rows, Column<arrow::Int64Builder>(back));
    Check(same(rows, rows, true), "a table is the same as itself, missing values and NaN too");
    Check(turned.ok() && same(rows, turned->table(), false), "the same rows in another order");
    Check(same(rows, WithCells(rows, "x", {{3, 0.1 + 0.2}}), true), "a number that differs in its last digit is the same");
    const auto other = turned.ok() ? WithCells(turned->table(), "x", {{56, 0.1 + 0.2}}) : nullptr;
    Check(other && same(rows, other, false), "in another order too");
    Check(differs(rows, WithCells(rows, "x", {{3, 0.3000001}}), "column 'x' holds other values now"), "another number");
    Check(differs(WithCells(rows, "a", {}), WithCells(rows, "a", {{7, std::nullopt}}), "column 'a' holds other values now"),
          "a missing value is not NaN");
    const std::vector<std::optional<std::string>> words(60, "k1");
    Check(differs(rows, WithColumn(rows, "kind", Column<arrow::StringBuilder>(words)), "column 'kind' holds other values now"),
          "another text");
    const std::vector<std::optional<int64_t>> numbers(60, 1);
    Check(differs(rows, WithColumn(rows, "kind", Column<arrow::Int64Builder>(numbers)),
                  "column 'kind' holds string values in the file and int64 values now"),
          "numbers for text");
    Check(differs(rows, Without(rows, {"a"}), "column 2 is 'a' in the file and 'b' now"), "a column less");
    Check(differs(rows, rows->Slice(0, 59), "the file holds 60 rows, and there are 59 now"), "a row less");
    Check(same(rows->Slice(0, 0), rows->Slice(0, 0), true), "no rows are the same as no rows");
}

}  // namespace

int main() {
    PrintOracleHeader("test_table_package");
    // The export computes on the CPU device whatever else is there, and so do
    // the runs its packages are compared with.
    if (!ActivateTestDevice({cyxwiz::DeviceType::CPU, 0, "cpu"})) return 1;
    g_work = fs::temp_directory_path() / kWorkFolder;
    g_cases = fs::path(CYXWIZ_TABLE_PACKAGE_CASES);
    std::error_code ec;
    fs::remove_all(g_work, ec);
    const cyxwiz::RemoveAfter remove_work{g_work};
    fs::remove_all(g_cases, ec);  // no case of an earlier run is left for the Python half
    fs::create_directories(g_cases);
    fs::create_directories(g_work / "data");
    fs::create_directories(g_work / "graphs");
    WriteTable(DataFile("rows.parquet"), RowsTable(60));

    // One that cannot go on is a failure of its own: the others still run.
    for (void (*const check)() : {CheckSameRows, CheckNewRows, CheckAllRows, CheckSeveralInputs, CheckMarksHandedOn,
                                  CheckSeveralRows, CheckHarmlessLists, CheckWholeTables, CheckTimesWithAZone,
                                  CheckCsv, CheckWiderNumbers, CheckWholeNumbersAsDecimals, CheckDroppedRows,
                                  CheckAnswerColumns, CheckAnswersByInput, CheckScalers, CheckRename, CheckTrees, CheckWiderNumbersInSteps,
                                  CheckModelsInARow, CheckBlends, CheckInfiniteValues, CheckExampleBlend, CheckExampleTwoTables,
                                  CheckRefusedBeforeTheRun, CheckEveryStepHasARule, CheckRefusedMarks,
                                  CheckHiddenUsesOfMarks, CheckRefusedAfterTheRun,
                                  CheckFailures, CheckFromRawFiles, CheckThreeGraphs, CheckNoRowFromBefore, CheckOtherOrder,
                                  CheckNaturalJoinBefore, CheckRowLimit, CheckRefusedEarlierGraphs, CheckTableMatch}) {
        try {
            check();
        } catch (const std::exception& e) {
            Check(false, e.what());
        }
    }

    std::cout << (g_failures == 0 ? "table package: OK\n" : "table package: FAILED\n");
    return g_failures == 0 ? 0 : 1;
}
