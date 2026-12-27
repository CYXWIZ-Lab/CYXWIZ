// A run of a graph's data steps handed back: each step's query, files and table.
// CaptureStepRun (TOFIX188 188.1a) runs a node and the steps before it.
//  - The query of every step that runs one gives, run again on the captured
//    tables it read, the step's own table: the same columns, types and values,
//    missing values and NaN included. The rows in order, except where the step
//    gives none (Remove Duplicates, Join, Group By).
//  - The Row Filter's number test, which the run answers without its query,
//    keeps the rows the query keeps.
//  - A model step gives its model file, a step that fits values their file.
//  - With a split the tables carry the rows' marks and the steps learn from
//    the Train rows; without one no table has them.
//  - Several Data Inputs: a join, and a separate Test input.
//  - After every run, failed ones too, the data registry holds what it held
//    before, and nothing is written outside the run's folder.
#include "../src/core/arrow_dataset.h"
#include "../src/core/data_registry.h"
#include "../src/core/dataset_catalog.h"
#include "../src/core/graph_document.h"
#include "../src/core/scratch_folder.h"
#include "../src/core/split_partitioning.h"
#include "../src/core/sql_transform.h"
#include "../src/core/training_input_preparation.h"

#include <arrow/api.h>
#include <arrow/compute/api.h>
#include <arrow/io/file.h>
#include <nlohmann/json.hpp>
#include <parquet/arrow/writer.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

using cyxwiz::CapturedStep;
using cyxwiz::StepRunCapture;

int g_failures = 0;
fs::path g_work;
cyxwiz::StepRunRoots g_roots;

void Check(bool condition, const std::string& what) {
    std::cout << (condition ? "  ok   " : "  FAIL ") << what << "\n";
    if (!condition) ++g_failures;
}

bool Holds(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

// ---- The rows ----

// Missing where there is no value.
template <typename Builder, typename Value>
std::shared_ptr<arrow::Array> Column(const std::vector<std::optional<Value>>& values) {
    Builder builder;
    for (const auto& value : values) (void)(value ? builder.Append(*value) : builder.AppendNull());
    std::shared_ptr<arrow::Array> array;
    (void)builder.Finish(&array);
    return array;
}

// Numbers with missing values, NaN and a negative zero, a group with missing
// values, and a time and event two features decide.
std::shared_ptr<arrow::Table> RowsTable(int count) {
    std::vector<std::optional<int64_t>> id, whole, event;
    std::vector<std::optional<double>> a, b, x, y, until;
    std::vector<std::optional<float>> narrow;
    std::vector<std::optional<std::string>> kind;
    for (int i = 0; i < count; ++i) {
        const double x_value = std::fmod(i * 0.618033988749895, 1.0), y_value = std::fmod(i * 0.754877666246693, 1.0);
        id.push_back(i);
        whole.push_back(i % 7 == 0 ? std::nullopt : std::optional<int64_t>(i % 3));
        event.push_back(i % 4 == 0 ? 0 : 1);
        a.push_back(i % 10 == 3   ? std::nullopt
                    : i % 10 == 7 ? std::optional<double>(NAN)
                    : i == 5      ? std::optional<double>(-0.0)
                                  : std::optional<double>(i % 5));
        b.push_back(i % 6 == 1   ? std::nullopt
                    : i % 6 == 4 ? std::optional<double>(NAN)
                                 : std::optional<double>(i * 0.37));
        narrow.push_back(i % 9 == 0   ? std::nullopt
                         : i % 9 == 4 ? std::optional<float>(NAN)
                                      : std::optional<float>(static_cast<float>(i % 4) * 0.1f));
        kind.push_back(i % 11 == 0 ? std::nullopt : std::optional<std::string>("k" + std::to_string(i % 4)));
        x.push_back(x_value);
        y.push_back(y_value);
        until.push_back(1.0 + 8.0 * std::exp(y_value - x_value) + 3.0 * std::fmod(i * 0.414213562373095, 1.0));
    }
    const auto field = [](const char* name, const std::shared_ptr<arrow::Array>& values) {
        return arrow::field(name, values->type());
    };
    const std::vector<std::shared_ptr<arrow::Array>> arrays = {
        Column<arrow::Int64Builder>(id),    Column<arrow::DoubleBuilder>(a),    Column<arrow::DoubleBuilder>(b),
        Column<arrow::FloatBuilder>(narrow), Column<arrow::Int64Builder>(whole), Column<arrow::StringBuilder>(kind),
        Column<arrow::DoubleBuilder>(x),    Column<arrow::DoubleBuilder>(y),    Column<arrow::DoubleBuilder>(until),
        Column<arrow::Int64Builder>(event)};
    return arrow::Table::Make(
        arrow::schema({field("id", arrays[0]), field("a", arrays[1]), field("b", arrays[2]), field("narrow", arrays[3]),
                       field("whole", arrays[4]), field("kind", arrays[5]), field("x", arrays[6]), field("y", arrays[7]),
                       field("time", arrays[8]), field("event", arrays[9])}),
        arrays);
}

// One row per group, one of them in no row and one group of the rows left out.
std::shared_ptr<arrow::Table> GroupsTable() {
    const std::vector<std::optional<std::string>> key = {"k0", "k1", "k2", "k9"};
    const std::vector<std::optional<double>> weight = {1.5, std::nullopt, NAN, 4.0};
    const auto keys = Column<arrow::StringBuilder>(key);
    const auto weights = Column<arrow::DoubleBuilder>(weight);
    return arrow::Table::Make(
        arrow::schema({arrow::field("key", keys->type()), arrow::field("weight", weights->type())}), {keys, weights});
}

fs::path FileOf(const std::string& name) { return g_work / "data" / (name + ".parquet"); }

void WriteRows(const std::string& name, const std::shared_ptr<arrow::Table>& table) {
    auto out = arrow::io::FileOutputStream::Open(FileOf(name).string());
    Check(out.ok() && parquet::arrow::WriteTable(*table, arrow::default_memory_pool(), *out, 1000).ok() &&
              (*out)->Close().ok(),
          "'" + name + "' written");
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

// How many rows of `table` have this number in `column`.
int64_t RowsWith(const std::shared_ptr<arrow::Table>& table, const std::string& column, double number) {
    const auto values = Doubles(table, column);
    return std::count(values.begin(), values.end(), number);
}

// ---- Two tables compared ----

std::string CellText(const arrow::Scalar& cell) {
    if (!cell.is_valid) return "(missing)";
    double number = 0.0;
    if (cell.type->id() == arrow::Type::DOUBLE) number = static_cast<const arrow::DoubleScalar&>(cell).value;
    else if (cell.type->id() == arrow::Type::FLOAT) number = static_cast<const arrow::FloatScalar&>(cell).value;
    else return cell.ToString();
    if (std::isnan(number)) return "NaN";
    char text[40];
    std::snprintf(text, sizeof(text), "%.17g", number);  // the same text only for the same number
    return text;
}

// A line for the columns' names and types, then one per row.
std::vector<std::string> Lines(const arrow::Table& table, bool in_order) {
    std::vector<std::string> rows(static_cast<size_t>(table.num_rows()));
    std::string columns;
    for (int c = 0; c < table.num_columns(); ++c) {
        columns += table.field(c)->name() + " " + table.field(c)->type()->ToString() + "|";
        for (size_t r = 0; r < rows.size(); ++r) {
            const auto cell = table.column(c)->GetScalar(static_cast<int64_t>(r));
            rows[r] += (cell.ok() ? CellText(**cell) : cell.status().ToString()) + "|";
        }
    }
    if (!in_order) std::sort(rows.begin(), rows.end());
    rows.insert(rows.begin(), columns);
    return rows;
}

// ---- The graphs ----

struct Step {
    gui::NodeType type;
    std::string name;
    std::map<std::string, std::string> parameters;
};

// Between the output pin `from_pin` of node `from` and the input pin `to_pin`
// of node `to` (pins by position).
struct Wire {
    int from;
    int to;
    int to_pin = 0;
    int from_pin = 0;
};

// The steps under the node ids 1, 2, ...
cyxwiz::GraphDocument Graph(const std::vector<Step>& steps, const std::vector<Wire>& wires) {
    nlohmann::json nodes = nlohmann::json::array();
    nlohmann::json links = nlohmann::json::array();
    int id = 0;
    for (const auto& step : steps) {
        ++id;
        nodes.push_back({{"id", id}, {"type", static_cast<int>(step.type)}, {"name", step.name}, {"parameters", step.parameters}});
    }
    int link = 0;
    for (const auto& wire : wires) {
        ++link;
        links.push_back({{"id", link}, {"from_node", wire.from}, {"from_pin", 100 + link}, {"from_pin_index", wire.from_pin},
                         {"to_node", wire.to}, {"to_pin", 200 + link}, {"to_pin_index", wire.to_pin}, {"link_type", 0}});
    }
    const nlohmann::json graph = {{"version", "1.0"}, {"data_boundary_version", 2}, {"classical_tree_table_contract_version", 2},
                                  {"nodes", nodes}, {"links", links}};
    cyxwiz::GraphDocument document;
    std::string error;
    const bool parsed = cyxwiz::ParseGraphDocument(graph.dump(), document, error);
    if (!parsed || document.links.size() != wires.size()) Check(false, "the graph parses with every link: " + error);
    return document;
}

// The steps one after the other.
cyxwiz::GraphDocument Chain(const std::vector<Step>& steps) {
    std::vector<Wire> wires;
    for (int id = 2; id <= static_cast<int>(steps.size()); ++id) wires.push_back({id - 1, id});
    return Graph(steps, wires);
}

Step Input(const std::string& name, const std::map<std::string, std::string>& more = {}) {
    Step step{gui::NodeType::DataInput, name,
              {{"dataset_name", name}, {"file_category", "tabular"}, {"source_type", "file"},
               {"file_path", FileOf(name).string()}, {"file_type", "parquet"}}};
    for (const auto& [key, value] : more) step.parameters[key] = value;
    return step;
}

Step Sql(const std::string& name, const std::string& query) {
    return {gui::NodeType::SQLQuery, name,
            {{cyxwiz::kSqlContractParameter, cyxwiz::kSqlContractVersion}, {cyxwiz::kSqlQueryParameter, query}}};
}

Step Fill(const std::string& strategy) {
    return {gui::NodeType::FillMissingValues, "Fill", {{"strategy", strategy}, {"columns", "a,b"}, {"fill_value", "-1.25"}}};
}

Step Cox(const std::string& answer) {
    return {gui::NodeType::CoxModel, "Cox Model",
            {{"target_col", "time"}, {"event_column", "event"}, {"feature_cols", "x,y"}, {"prediction_col", answer}}};
}

Step Boosted(const std::string& answer) {
    return {gui::NodeType::GradientBoostingClassifier, "Boosted Trees",
            {{"objective", "time_to_event"}, {"target_col", "time"}, {"event_column", "event"}, {"feature_cols", "x,y"},
             {"prediction_col", answer}, {"n_estimators", "5"}, {"max_depth", "2"}}};
}

Step Blend(const std::string& columns, const std::string& method) {
    return {gui::NodeType::CombinePredictions, "Blend", {{"columns", columns}, {"method", method}, {"output_col", "combined"}}};
}

Step Split() {
    return {gui::NodeType::DataSplit, "Split",
            {{"seed", "42"}, {"train_ratio", "0.6"}, {"val_ratio", "0.2"}, {"test_ratio", "0.2"}}};
}

// ---- The runs ----

struct Ran {
    bool ok = false;
    StepRunCapture run;
    std::string error;
    fs::path scratch;

    const CapturedStep* Of(int node) const {
        for (const auto& step : run.steps)
            if (step.node == node) return &step;
        return nullptr;
    }
    std::shared_ptr<arrow::Table> TableOf(int node) const {
        const CapturedStep* step = Of(node);
        return step ? step->table : nullptr;
    }
    std::string Why() const { return error.empty() ? std::string() : ": " + error; }
};

std::set<std::string> Registered() {
    std::set<std::string> names;
    for (const auto& item : cyxwiz::DataRegistry::Instance().CatalogItems()) names.insert(item.name);
    return names;
}

// Every file and folder of the test, but those of the run's own folder.
std::set<std::string> FilesBeside(const fs::path& scratch) {
    std::set<std::string> files;
    for (fs::recursive_directory_iterator it(g_work), end; it != end; ++it) {
        if (it->path() == scratch) it.disable_recursion_pending();
        else files.insert(it->path().generic_string());
    }
    return files;
}

fs::path NewScratch() {
    static int count = 0;
    return g_work / ("run_" + std::to_string(++count));
}

Ran Capture(const std::string& what, const cyxwiz::GraphDocument& graph, int node,
            const std::optional<cyxwiz::TrainingSplitPolicy>& policy = std::nullopt,
            const std::function<bool()>& cancelled = {}, const fs::path& scratch = NewScratch()) {
    Ran ran;
    ran.scratch = scratch;
    const auto names = Registered();
    const auto files = FilesBeside(scratch);
    ran.ok = cyxwiz::CaptureStepRun(graph.nodes, graph.links, node, policy, g_roots, scratch, cancelled, ran.run, ran.error);
    Check(Registered() == names, what + ": nothing of the run stays in the data registry");
    Check(FilesBeside(scratch) == files, what + ": nothing is written outside the run's folder");
    Check(ran.ok == ran.error.empty() && ran.ok == (ran.run.table != nullptr) && ran.ok == !ran.run.steps.empty(),
          what + ": a result or a reason");
    return ran;
}

// A file that is there, inside `folder`.
bool FileInside(const fs::path& folder, const std::string& file) {
    std::error_code ec;
    if (file.empty() || !fs::is_regular_file(file, ec)) return false;
    const fs::path below = fs::relative(file, folder, ec);
    return !ec && !below.empty() && *below.begin() != "..";
}

// The query of step `node`, run again on the captured tables it read, gives
// the step's own table.
void CheckQueryAgain(const Ran& ran, int node, bool in_order, const std::string& what) {
    const CapturedStep* step = ran.Of(node);
    if (!step || !step->table || step->sql.empty() || step->sql_inputs.empty()) {
        Check(false, what + ": the step's query and table are captured" + ran.Why());
        return;
    }
    std::vector<cyxwiz::SqlTransformInput> inputs;
    for (const auto& read : step->sql_inputs) {
        cyxwiz::SqlTransformInput input;
        input.alias = read.name;
        input.table = read.pin == 0 ? ran.TableOf(read.node) : nullptr;
        inputs.push_back(input);
    }
    cyxwiz::SqlTransform transform;
    transform.AllowAnyTypes();
    const auto again = transform.Run(step->sql, inputs);
    if (!again.ok || !again.table) {
        Check(false, what + ": the query runs again: " + again.error);
        return;
    }
    const auto own = Lines(*step->table, in_order), rerun = Lines(*again.table, in_order);
    Check(own.size() > 1 && own == rerun, what + ": the query gives the step's own table again");
    if (own == rerun) return;
    for (size_t i = 0; i < std::max(own.size(), rerun.size()); ++i) {
        const std::string left = i < own.size() ? own[i] : "(no row)", right = i < rerun.size() ? rerun[i] : "(no row)";
        if (left == right) continue;
        std::cout << "         step:  " << left << "\n         query: " << right << "\n";
        return;
    }
}

// ---- The checks ----

// One step after a Data Input, its query run again.
Ran CheckStep(const std::string& what, const Step& step, bool in_order = true) {
    Ran ran = Capture(what, Chain({Input("rows"), step}), 2);
    Check(ran.ok && ran.run.steps.size() == 2 && ran.run.steps[0].node == 1 && ran.run.steps[1].node == 2,
          what + ": the Data Input, then the step" + ran.Why());
    const CapturedStep* source = ran.Of(1);
    Check(source && source->table && source->sql.empty() && ran.run.table == ran.TableOf(2),
          what + ": the last step's table is the run's");
    const CapturedStep* own = ran.Of(2);
    Check(own && own->sql_inputs.size() == 1 && own->sql_inputs[0].node == 1 && own->sql_inputs[0].pin == 0,
          what + ": the query reads the Data Input's table");
    CheckQueryAgain(ran, 2, in_order, what);
    return ran;
}

int64_t RowsOf(const Ran& ran) { return ran.run.table ? ran.run.table->num_rows() : -1; }

void CheckSqlSteps() {
    CheckStep("SQL step", Sql("Query", "SELECT id, a, x * 2 AS twice, kind FROM input WHERE x > 0.2 ORDER BY id"));
    CheckStep("Select Columns", {gui::NodeType::SelectColumns, "Columns", {{"columns", "kind,a,narrow"}}});
    // The id makes the order whole: the first column sorts up, the last down.
    CheckStep("Sort", {gui::NodeType::SortRows, "Sort", {{"columns", "a,id"}, {"order", "DESC"}}});
    CheckStep("Group By", {gui::NodeType::GroupByAggregate, "Groups",
                           {{"group_columns", "kind"}, {"aggregations", "COUNT(*) AS n, AVG(x) AS mean_x, MAX(a) AS most"}}},
              /*in_order=*/false);
    CheckStep("Math Formula",
              {gui::NodeType::MathFormula, "Formula", {{"output_column", "made"}, {"formula", "a * 2 + x"}}});
    CheckStep("Combine Predictions by rank", Blend("a,x", "rank_average"));
    CheckStep("Combine Predictions by mean", Blend("a,x", "mean"));

    for (const char* strategy : {"mean", "median", "constant"}) {
        const std::string what = std::string("Fill Missing by ") + strategy;
        const Ran ran = CheckStep(what, Fill(strategy));
        const CapturedStep* step = ran.Of(2);
        Check(step && FileInside(ran.scratch, step->fitted_state) && step->model_file.empty(),
              what + ": the fitted values' file is in the run's folder, and it is no model");
        const auto filled = Doubles(ran.run.table, "a");
        Check(!filled.empty() && std::none_of(filled.begin(), filled.end(), [](double v) { return std::isnan(v); }),
              what + ": no empty value is left");
    }

    // Two steps, the second one's order its own.
    const Ran ran = Capture("Remove Duplicates",
                            Chain({Input("rows"), {gui::NodeType::SelectColumns, "Columns", {{"columns", "whole,kind"}}},
                                   {gui::NodeType::RemoveDuplicateRows, "Once", {}}}),
                            3);
    CheckQueryAgain(ran, 2, true, "Select Columns before Remove Duplicates");
    CheckQueryAgain(ran, 3, false, "Remove Duplicates");
    if (const auto before = ran.TableOf(2)) {
        const auto lines = Lines(*before, false);
        const std::set<std::string> once(lines.begin() + 1, lines.end());
        Check(RowsOf(ran) == static_cast<int64_t>(once.size()) && RowsOf(ran) < before->num_rows(),
              "Remove Duplicates: each row once");
    }
}

void CheckFilters() {
    // One number test in memory: the run answers it without the query.
    const auto keeps = [](const std::string& condition, const std::string& column, double number) {
        const std::string what = "Row Filter '" + condition + "'";
        const Ran ran = CheckStep(what, {gui::NodeType::FilterRows, "Keep", {{"condition", condition}}});
        Check(RowsOf(ran) > 0 && RowsOf(ran) == RowsWith(ran.TableOf(1), column, number),
              what + ": the rows with that number, none that is missing or NaN");
    };
    keeps("a = 2", "a", 2.0);
    keeps("a = 0", "a", 0.0);  // -0.0 too
    keeps("narrow = 0.1", "narrow", static_cast<double>(0.1f));
    keeps("whole = 1", "whole", 1.0);
    CheckStep("Row Filter with two tests",
              {gui::NodeType::FilterRows, "Keep", {{"condition", "a >= 2 AND x > 0.3 OR kind = 'k1'"}}});
}

void CheckSeveralInputs() {
    const Ran ran = Capture("Join",
                            Graph({Input("rows"), Input("groups"),
                                   {gui::NodeType::JoinTables, "Join",
                                    {{"join_type", "left"}, {"left_on", "kind"}, {"right_on", "key"}}}},
                                  {{1, 3, 0}, {2, 3, 1}}),
                            3);
    const CapturedStep* join = ran.Of(3);
    Check(ran.run.steps.size() == 3 && ran.run.steps[2].node == 3, "Join: both Data Inputs come before it" + ran.Why());
    Check(join && join->sql_inputs.size() == 2 && join->sql_inputs[0].node == 1 && join->sql_inputs[1].node == 2,
          "Join: the query names each input's step");
    Check(ran.TableOf(1) && RowsOf(ran) == ran.TableOf(1)->num_rows(), "Join: every row of the left table");
    CheckQueryAgain(ran, 3, false, "Join");
}

void CheckModelSteps() {
    const auto graph = Chain({Input("rows"), Fill("mean"), Cox("risk"), Boosted("risk_trees"),
                              Blend("risk,risk_trees", "rank_average"), Split()});
    const auto policy = cyxwiz::TrainingSplitPolicyOf(graph.nodes, graph.links, /*in_order_too=*/true);
    Check(policy.has_value(), "the graph has a split");

    for (const bool marked : {true, false}) {
        const std::string what = marked ? "Models with a split" : "Models without a split";
        const Ran ran = Capture(what, graph, 5, marked ? policy : std::nullopt);
        Check(ran.run.steps.size() == 5, what + ": five steps" + ran.Why());
        for (size_t i = 0; i < ran.run.steps.size(); ++i) {
            const auto& step = ran.run.steps[i];
            const std::string node = what + ", node " + std::to_string(step.node);
            Check(step.node == static_cast<int>(i) + 1, node + ": in the order it ran");
            Check(step.table && (step.table->GetColumnByName(cyxwiz::kSplitPartitionColumn) != nullptr) == marked,
                  node + (marked ? ": the table has the rows' marks" : ": the table has no marks"));
        }
        const CapturedStep* fill = ran.Of(2);
        const CapturedStep* cox = ran.Of(3);
        const CapturedStep* trees = ran.Of(4);
        const CapturedStep* blend = ran.Of(5);
        if (!fill || !cox || !trees || !blend) continue;
        Check(FileInside(ran.scratch, fill->fitted_state) && fill->model_file.empty(),
              what + ": Fill Missing gives its fitted values' file");
        Check(FileInside(ran.scratch, cox->model_file) && cox->fitted_state.empty() && cox->sql.empty(),
              what + ": the Cox Model gives its model file");
        Check(!cox->outcome.empty(), what + ": the Cox Model gives its outcome line");
        Check(FileInside(ran.scratch, trees->model_file) && trees->model_file != cox->model_file,
              what + ": Gradient Boosting gives its own model file");
        Check(blend->model_file.empty() && blend->fitted_state.empty(), what + ": the blend fits nothing");
        CheckQueryAgain(ran, 2, true, what + ", Fill Missing");
        CheckQueryAgain(ran, 5, true, what + ", Combine Predictions");

        // The empty cells hold the mean of the rows the step learns from.
        const auto parts = cyxwiz::PartitionValues(ran.TableOf(1));
        if (marked)
            Check(std::set<int8_t>(parts.begin(), parts.end()) == std::set<int8_t>{0, 1, 2},
                  what + ": the rows are marked Train, Validation and Test");
        const auto raw = Doubles(ran.TableOf(1), "a"), filled = Doubles(fill->table, "a");
        double sum = 0.0, rows = 0.0;
        for (size_t i = 0; i < raw.size(); ++i) {
            if (std::isnan(raw[i]) || (marked && (i >= parts.size() || parts[i] != 0))) continue;
            sum += raw[i];
            rows += 1.0;
        }
        bool same = rows > 0.0 && filled.size() == raw.size();
        for (size_t i = 0; same && i < raw.size(); ++i)
            same = std::abs(filled[i] - (std::isnan(raw[i]) ? sum / rows : raw[i])) <= 1e-9;
        Check(same, what + (marked ? ": the fill value is the Train rows' mean" : ": the fill value is every row's mean"));
    }
}

// A table on another output pin: the capture names the step and the pin.
void CheckOtherPin() {
    const Ran ran = Capture("Coefficients",
                            Graph({Input("rows"), Cox("risk"), Sql("Read them", "SELECT * FROM input")},
                                  {{1, 2}, {2, 3, 0, 2}}),
                            3);
    const CapturedStep* query = ran.Of(3);
    Check(query && query->sql_inputs.size() == 1 && query->sql_inputs[0].name == "input" &&
              query->sql_inputs[0].node == 2 && query->sql_inputs[0].pin == 2,
          "Coefficients: the query's input is the Cox Model's third output" + ran.Why());
    Check(RowsOf(ran) == 2, "Coefficients: one row per feature");
}

// A Data Input on the Data Split's Test pin runs too; the steps get its rows.
void CheckSeparateTestInput() {
    const std::map<std::string, std::string> label = {{"label_column", "event"}};
    const auto graph = Graph({Input("rows", label), Fill("mean"), Split(), Input("new_rows", label)},
                             {{1, 2}, {2, 3}, {4, 3, 2}});
    const auto policy = cyxwiz::TrainingSplitPolicyOf(graph.nodes, graph.links, /*in_order_too=*/true);
    Check(policy && policy->test_input == 4 && policy->training_input == 1, "Test input: the split takes it");
    const Ran ran = Capture("Test input", graph, 2, policy);
    Check(ran.run.steps.size() == 3 && ran.Of(4) && ran.run.steps.back().node == 2,
          "Test input: it is one of the captured Data Inputs" + ran.Why());
    const auto own = ran.TableOf(4);
    const auto parts = cyxwiz::PartitionValues(ran.run.table);
    Check(own && own->num_rows() == 20 && RowsOf(ran) == 80 && std::count(parts.begin(), parts.end(), int8_t{2}) == 20,
          "Test input: its rows, and only they, are the Test rows of the step's table");
    CheckQueryAgain(ran, 2, true, "Test input");
}

void CheckFailures() {
    const Ran query = Capture("A query with an unknown column",
                              Chain({Input("rows"), Fill("mean"), Sql("Broken", "SELECT no_such_column FROM input")}), 3);
    Check(!query.ok && Holds(query.error, "Broken") && Holds(query.error, "no_such_column"),
          "the error names the step and the column" + query.Why());

    // The run's artifacts folder cannot be made: the step has registered its
    // table when it fails to save its values.
    const fs::path scratch = NewScratch();
    fs::create_directories(scratch);
    std::ofstream(scratch / "artifacts") << "a file";
    const Ran unsaved = Capture("Values that cannot be saved", Chain({Input("rows"), Fill("mean")}), 2, std::nullopt, {}, scratch);
    Check(!unsaved.ok, "a step that cannot save its fitted values fails" + unsaved.Why());

    const Ran on_disk = Capture("A table on disk", Chain({Input("rows", {{"force_disk_backed", "true"}})}), 1);
    Check(!on_disk.ok && Holds(on_disk.error, "'rows'") && Holds(on_disk.error, "on disk"),
          "a table kept on disk is refused" + on_disk.Why());

    const Ran cancelled = Capture("A cancelled run", Chain({Input("rows"), Fill("mean")}), 2, std::nullopt, [] { return true; });
    Check(!cancelled.ok && Holds(cancelled.error, "cancelled"), "a cancelled run says so" + cancelled.Why());

    const Ran missing = Capture("No such node", Chain({Input("rows")}), 9);
    Check(!missing.ok && Holds(missing.error, "not in the graph"), "a node the graph does not have" + missing.Why());
}

}  // namespace

int main() {
    g_work = fs::temp_directory_path() / "cyxwiz_step_run_capture";
    std::error_code ec;
    fs::remove_all(g_work, ec);
    const cyxwiz::RemoveAfter remove_work{g_work};
    const fs::path project = g_work / "project";
    fs::create_directories(project);
    fs::create_directories(g_work / "data");
    g_roots = {project.string(), (project / "artifacts").string(), (project / "exports").string(),
               (project / "cache" / "ingestion").string()};
    WriteRows("rows", RowsTable(60));
    WriteRows("new_rows", RowsTable(20));
    WriteRows("groups", GroupsTable());

    // A canvas result under the name the graph's own node 2 would give.
    const auto canvas = GroupsTable();
    cyxwiz::DataRegistry::Instance().RegisterArrowTable(canvas, "ds_filter_2");

    CheckSqlSteps();
    CheckFilters();
    CheckSeveralInputs();
    CheckModelSteps();
    CheckOtherPin();
    CheckSeparateTestInput();
    CheckFailures();

    const auto kept = cyxwiz::DataRegistry::Instance().GetArrowDataset("ds_filter_2");
    Check(kept && kept->GetArrowTable() == canvas, "the canvas's own result is untouched");

    std::cout << (g_failures == 0 ? "step run capture: OK\n" : "step run capture: FAILED\n");
    return g_failures == 0 ? 0 : 1;
}
