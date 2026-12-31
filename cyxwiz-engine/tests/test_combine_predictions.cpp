// Combine Predictions blends several prediction columns into one new column
// (TOFIX274 274.4a). The builder refuses each bad setting by its field and
// column and names its helper columns apart from the table's; pipeline runs
// check rank average (ties averaged, ranks scaled by the rows with a value as
// pandas' rank(pct=True), inside each group value), lower-means-sooner columns,
// weights, equal rank sums that tie exactly, a missing value, the row order, mean, the outcome lines, the
// model-output mark on the blend, the input marks kept, and a later feature
// list that leaves the blend out. Expected values are worked by hand below.
// Last, the node against pandas on 200 rows (ties, missing values, groups):
// the fixture of tests/computation_truth/reference/
// generate_combine_predictions_fixtures.py, to 1e-12.

#include "oracle/oracle_test.h"
#include "../src/core/combine_predictions.h"
#include "../src/core/arrow_dataset.h"
#include "../src/core/data_registry.h"
#include "../src/core/node_executors/feature_matrix_utils.h"
#include "../src/core/pipeline_executor.h"
#include "../src/core/split_partitioning.h"

#include <arrow/api.h>
#include <nlohmann/json.hpp>

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <locale>
#include <map>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#ifndef CYXWIZ_COMBINE_PREDICTIONS_FIXTURE
#error "CYXWIZ_COMBINE_PREDICTIONS_FIXTURE must name combine_predictions_pandas.json"
#endif

using namespace cyxwiz;
namespace fs = std::filesystem;

namespace {

void Check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        std::exit(1);
    }
}

bool Contains(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

const char* const kDot = " \xC2\xB7 ";

// ---------------------------------------------------------------- the builder

std::vector<CombinePredictionsColumn> TableColumns() {
    return {{"id", true}, {"g", false}, {"p1", true}, {"t2", true}, {"name", false}};
}

CombinePredictionsPlan Plan(const std::map<std::string, std::string>& parameters,
                            const std::vector<CombinePredictionsColumn>& columns = TableColumns()) {
    return PlanCombinePredictions(parameters, columns, "input", "result");
}

void ExpectRefusal(const std::map<std::string, std::string>& parameters, const std::string& field,
                   const std::string& detail, const std::string& what) {
    const auto plan = Plan(parameters);
    Check(!plan.error.empty() && plan.sql.empty(), what + ": expected a refusal, got a query");
    Check(Contains(plan.error, field) && Contains(plan.error, detail),
          what + ": expected a refusal naming '" + field + "' and '" + detail + "', got '" + plan.error + "'");
}

void CheckBuilder() {
    ExpectRefusal({}, "Prediction columns is empty", "", "no prediction columns");
    ExpectRefusal({{"columns", " , "}}, "Prediction columns is empty", "", "only commas");
    ExpectRefusal({{"columns", "p1, zz"}}, "Prediction columns", "column 'zz' is not in the table", "a missing column");
    ExpectRefusal({{"columns", "p1, p1"}}, "Prediction columns", "column 'p1' is listed twice", "a column twice");
    ExpectRefusal({{"columns", "p1, name"}}, "Prediction columns", "column 'name' is not numeric", "a text column");
    ExpectRefusal({{"columns", "p1, t2"}, {"lower_is_sooner", "id"}}, "Lower means sooner",
                  "'id' is not one of the prediction columns", "lower means sooner outside the list");
    ExpectRefusal({{"columns", "p1, t2"}, {"weights", "1"}}, "Weights", "1 weights for 2 prediction columns",
                  "too few weights");
    ExpectRefusal({{"columns", "p1, t2"}, {"weights", "1, 2, 3"}}, "Weights", "3 weights for 2 prediction columns",
                  "too many weights");
    ExpectRefusal({{"columns", "p1, t2"}, {"weights", "1, x"}}, "Weights", "'x' (for column 't2') is not a number",
                  "a weight that is not a number");
    ExpectRefusal({{"columns", "p1, t2"}, {"weights", "1, -0.5"}}, "Weights", "'-0.5' (for column 't2') is below 0",
                  "a negative weight");
    ExpectRefusal({{"columns", "p1, t2"}, {"weights", "0, 0"}}, "Weights", "sum to 0", "weights that sum to 0");
    ExpectRefusal({{"columns", "p1, t2"}, {"weights", "1e308, 1e308"}}, "Weights", "too large to add up",
                  "weights whose sum is not a finite number");
    ExpectRefusal({{"columns", "p1"}, {"group_col", "zz"}}, "Rank inside each", "column 'zz' is not in the table",
                  "a missing group column");
    ExpectRefusal({{"columns", "p1"}, {"output_col", " "}}, "Combined column is empty", "", "an empty output name");
    ExpectRefusal({{"columns", "p1"}, {"output_col", "P1"}}, "Combined column", "'P1' is already a column",
                  "an output name the table has (DuckDB matches names without case)");
    ExpectRefusal({{"columns", "p1"}, {"method", "median"}}, "Combine by", "unknown method 'median'",
                  "an unknown method");

    // A table's own column named rowid would take the place of the row
    // number the step orders by.
    {
        auto columns = TableColumns();
        columns.push_back({"RowId", true});
        const auto plan = Plan({{"columns", "p1"}}, columns);
        Check(plan.sql.empty() && Contains(plan.error, "a column named 'RowId'") && Contains(plan.error, "rename"),
              "a column named rowid is refused: " + plan.error);
    }

    // One column alone is allowed; mean does not read the group column.
    {
        const auto plan = Plan({{"columns", "p1"}});
        Check(plan.error.empty() && plan.column_count == 1 && plan.method_words == "rank average" &&
                  plan.output_col == "combined" && plan.group_col.empty(),
              "one column alone is planned, with the defaults: " + plan.error);
        Check(Contains(plan.sql, "1 * (CASE WHEN") && Contains(plan.sql, "COUNT(\"__cp_v0\") OVER ()"),
              "one column, no group: weight 1, ranked over every row:\n" + plan.sql);
        Check(Contains(plan.summary_sql, "CAST(0 AS BIGINT) AS group_count") && Contains(plan.summary_sql, "FROM \"result\""),
              "no group: the summary counts no groups:\n" + plan.summary_sql);
        Check(Contains(plan.sql, "ROUND(") && Contains(plan.sql, ",\n    12) AS DOUBLE)"),
              "a rank average is rounded to 12 decimal places:\n" + plan.sql);
    }
    // What the node's parameters say, before any table is there.
    {
        const auto unset = ReadCombinePredictionsChoices({});
        Check(unset.columns.empty() && unset.lower_is_sooner.empty() && unset.method == "rank_average" &&
                  unset.output_col == "combined",
              "a node that says nothing: a rank average, written to 'combined'");
        const auto set = ReadCombinePredictionsChoices(
            {{"columns", "p1, t2"}, {"lower_is_sooner", "t2"}, {"method", " Mean "}, {"output_col", " blend "}});
        Check(set.columns == std::vector<std::string>({"p1", "t2"}) &&
                  set.lower_is_sooner == std::vector<std::string>({"t2"}) && set.method == "mean" && set.output_col == "blend",
              "a node's own choices, spaces trimmed");
    }
    {
        const auto plan = Plan({{"columns", "p1"}, {"method", "mean"}, {"group_col", "zz"}});
        Check(plan.error.empty() && plan.group_col.empty() && plan.method_words == "mean" &&
                  !Contains(plan.sql, "OVER") && !Contains(plan.sql, "__cp_g"),
              "mean ignores the group column, even one the table lacks: " + plan.error + "\n" + plan.sql);
        Check(!Contains(plan.sql, "ROUND("), "a mean of values is not rounded:\n" + plan.sql);
        // A mean that comes out NaN (an infinite value against its opposite) is no value.
        Check(Contains(plan.sql, "CAST(CASE WHEN isnan(\n    1 * \"__cp_v0\") THEN NULL ELSE\n    1 * \"__cp_v0\"\n  END AS DOUBLE)"),
              "a NaN mean is written as no value:\n" + plan.sql);
        // The method's name in any case, as the run's own check reads it.
        const auto upper = Plan({{"columns", "p1"}, {"method", " Mean "}});
        Check(upper.error.empty() && upper.method_words == "mean", "the method is read in any case: " + upper.error);
    }
    // The query of the example: two columns, one group, one lower means
    // sooner, weights 2 and 1 (17 significant digits), rank average.
    {
        const auto plan =
            Plan({{"columns", "p1, t2"}, {"lower_is_sooner", "t2"}, {"weights", "2, 1"}, {"group_col", "g"}});
        Check(plan.error.empty(), "the example is planned: " + plan.error);
        for (const char* part :
             {"SELECT * EXCLUDE (\"__cp_row\", \"__cp_g\", \"__cp_v0\", \"__cp_v1\")", "0.66666666666666663 * (CASE",
              "+ 0.33333333333333331 * (CASE", "PARTITION BY \"__cp_g\" ORDER BY \"__cp_v0\" ASC NULLS LAST",
              "COUNT(*) OVER (PARTITION BY \"__cp_g\", \"__cp_v1\")", "COUNT(\"__cp_v1\") OVER (PARTITION BY \"__cp_g\")",
              "CASE WHEN \"__cp_g\" IS NULL THEN NULL ELSE", "AS DOUBLE) AS \"combined\"", "rowid AS \"__cp_row\"",
              "CASE WHEN CAST(\"g\" AS VARCHAR) = '' THEN NULL ELSE \"g\" END AS \"__cp_g\"",
              "CASE WHEN isnan(-CAST(\"t2\" AS DOUBLE)) THEN NULL ELSE -CAST(\"t2\" AS DOUBLE) + 0.0 END AS \"__cp_v1\"",
              "CASE WHEN isnan(CAST(\"p1\" AS DOUBLE)) THEN NULL ELSE CAST(\"p1\" AS DOUBLE) + 0.0 END AS \"__cp_v0\"",
              "FROM \"input\"", "ORDER BY \"__cp_row\""}) {
            Check(Contains(plan.sql, part), std::string("the example's query holds ") + part + ":\n" + plan.sql);
        }
        Check(Contains(plan.summary_sql, "COUNT(*) FILTER (WHERE \"combined\" IS NULL) AS no_value") &&
                  Contains(plan.summary_sql,
                           "COUNT(DISTINCT CASE WHEN CAST(\"g\" AS VARCHAR) = '' THEN NULL ELSE \"g\" END) AS group_count"),
              "the summary counts the rows without a blend and the groups:\n" + plan.summary_sql);
        Check(plan.column_count == 2 && plan.method_words == "rank average" && plan.group_col == "g",
              "the example's outcome facts");
    }
    // A numeric group column: a NaN group value is no group.
    {
        const auto plan = Plan({{"columns", "p1"}, {"group_col", "id"}});
        Check(Contains(plan.sql, "CASE WHEN isnan(CAST(\"id\" AS DOUBLE)) THEN NULL ELSE \"id\" END AS \"__cp_g\""),
              "a numeric group reads NaN as no group:\n" + plan.sql);
    }
    // Helper names never take an input column's name (in any case).
    {
        auto columns = TableColumns();
        columns.push_back({"__cp_row", true});
        columns.push_back({"__CP_V0", true});
        const auto plan = Plan({{"columns", "p1, __cp_row"}}, columns);
        Check(plan.error.empty() && Contains(plan.sql, "rowid AS \"__cp_row_1\"") &&
                  Contains(plan.sql, "AS \"__cp_v0_1\"") && Contains(plan.sql, "CAST(\"__cp_row\" AS DOUBLE)") &&
                  Contains(plan.sql, "ORDER BY \"__cp_row_1\""),
              "helper names step round the table's columns: " + plan.error + "\n" + plan.sql);
    }
    // A name with a quote is quoted as DuckDB reads it.
    {
        auto columns = TableColumns();
        columns.push_back({"say \"hi\"", true});
        const auto plan = Plan({{"columns", "\"say \"\"hi\"\"\""}, {"output_col", "out"}}, columns);
        Check(plan.error.empty() && Contains(plan.sql, "CAST(\"say \"\"hi\"\"\" AS DOUBLE)"),
              "a quote inside a name is doubled: " + plan.error + "\n" + plan.sql);
    }
}

// ---------------------------------------------------------------- pipeline runs

using Values = std::vector<std::optional<double>>;

Values ColumnValues(const std::shared_ptr<arrow::Table>& table, const std::string& name) {
    Values out;
    const auto column = table ? table->GetColumnByName(name) : nullptr;
    Check(column != nullptr, "column '" + name + "' present");
    for (const auto& chunk : column->chunks()) {
        for (int64_t i = 0; i < chunk->length(); ++i) {
            if (chunk->IsNull(i)) {
                out.push_back(std::nullopt);
                continue;
            }
            const auto scalar = chunk->GetScalar(i);
            Check(scalar.ok(), "read '" + name + "'");
            const auto as_double = (*scalar)->CastTo(arrow::float64());
            Check(as_double.ok(), "'" + name + "' as a number");
            out.push_back(std::static_pointer_cast<arrow::DoubleScalar>(*as_double)->value);
        }
    }
    return out;
}

void Expect(const Values& got, const Values& want, const std::string& what) {
    Check(got.size() == want.size(), what + ": " + std::to_string(want.size()) + " rows, got " +
                                         std::to_string(got.size()));
    for (size_t i = 0; i < want.size(); ++i) {
        const std::string row = what + ": row " + std::to_string(i + 1);
        if (!want[i]) {
            Check(!got[i], row + " has no value, got " + (got[i] ? std::to_string(*got[i]) : std::string()));
            continue;
        }
        Check(got[i].has_value(), row + " has a value, got none");
        if (got[i]) {
            Check(std::fabs(*got[i] - *want[i]) <= 1e-12,
                  row + " got " + std::to_string(*got[i]) + ", want " + std::to_string(*want[i]));
        }
    }
}

struct Ran {
    bool ok = false;
    std::string error;
    std::string outcome;
    std::shared_ptr<arrow::Table> input;
    std::shared_ptr<arrow::Table> output;
};

std::shared_ptr<arrow::Table> TableOf(const PipelineExecutor& run, int node) {
    const auto it = run.NodeResults().find(node);
    const auto dataset = it == run.NodeResults().end() ? nullptr : DataRegistry::Instance().GetArrowDataset(it->second);
    return dataset ? dataset->GetArrowTable() : nullptr;
}

// rows -> [a model step ->] Combine Predictions. An empty `label` names no
// label column.
Ran Run(const fs::path& csv, const std::string& label, const std::map<std::string, std::string>& parameters,
        bool split, const nlohmann::json& model_step = nullptr) {
    nlohmann::json blend = nlohmann::json::object();
    for (const auto& [key, value] : parameters) blend[key] = value;
    nlohmann::json input = {{"source_type", "file"}, {"file_path", csv.string()}, {"type", "csv"},
                            {"has_header", "true"}, {"delimiter", ","}, {"force_disk_backed", "false"}};
    if (!label.empty()) input["label_column"] = label;
    nlohmann::json j;
    j["nodes"] = nlohmann::json::array(
        {{{"id", 1}, {"type", "DataInput"}, {"name", "Rows"}, {"parameters", input}},
         {{"id", 2}, {"type", "CombinePredictions"}, {"name", "Blend"}, {"parameters", blend}}});
    j["links"] = nlohmann::json::array();
    if (model_step.is_null()) {
        j["links"].push_back(nlohmann::json{{"start_node", 1}, {"end_node", 2}});
    } else {
        const int model_id = model_step.at("id").get<int>();
        j["nodes"].push_back(model_step);
        j["links"].push_back(nlohmann::json{{"start_node", 1}, {"end_node", model_id}});
        j["links"].push_back(nlohmann::json{{"start_node", model_id}, {"end_node", 2}});
    }
    if (split) {
        j["training_split"] = {{"label_column", label}, {"train", 0.8}, {"val", 0.1}, {"test", 0.1},
                               {"seed", 42},           {"stratified", false}, {"shuffle", true}};
    }
    PipelineExecutor run;
    Ran ran;
    ran.ok = run.ExecutePipeline(j.dump());
    ran.error = run.GetLastError();
    if (!ran.ok) return ran;
    ran.input = TableOf(run, model_step.is_null() ? 1 : model_step.at("id").get<int>());
    ran.output = TableOf(run, 2);
    const auto facts = run.GetNodeRunFacts();
    if (const auto it = facts.find(2); it != facts.end()) ran.outcome = it->second.outcome;
    return ran;
}

// Ten rows in two groups (A: rows 1-4 and 10; B: rows 5-7 and 9) and a row
// with no group (8). p1 ties at 0.5 in A and at 0.7 in B; t2 (lower = sooner)
// ties at 3 in A and has no value in row 6.
fs::path WriteRows(const fs::path& dir) {
    const fs::path csv = dir / "rows.csv";
    std::ofstream out(csv, std::ios::binary);
    out << "id,g,p1,t2,event\n"
        << "1,A,0.9,5,1\n"
        << "2,A,0.5,3,0\n"
        << "3,A,0.5,8,1\n"
        << "4,A,0.1,3,0\n"
        << "5,B,0.7,2,1\n"
        << "6,B,0.2,,0\n"
        << "7,B,0.4,6,1\n"
        << "8,,0.8,1,0\n"
        << "9,B,0.7,4,0\n"
        << "10,A,0.3,9,1\n";
    return csv;
}

void CheckRuns() {
    const fs::path dir = fs::temp_directory_path() / "cyxwiz_test_combine_predictions";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir);
    const fs::path csv = WriteRows(dir);

    // Rank average inside each g, t2 turned round, weights 2 and 1 (2/3, 1/3).
    //   A, p1: 0.1 0.3 0.5 0.5 0.9 -> ranks 1 2 3.5 3.5 5, / 5 rows
    //   A, -t2: -9 -8 -5 -3 -3     -> ranks 1 2 3 4.5 4.5, / 5 rows
    //   B, p1: 0.2 0.4 0.7 0.7     -> ranks 1 2 3.5 3.5, / 4 rows
    //   B, -t2: -6 -4 -2 (row 6 has none) -> ranks 1 2 3, / 3 rows
    //   row 1: 2/3 x 5/5 + 1/3 x 3/5 = 13/15; row 2: 2/3 x 0.7 + 1/3 x 0.9 = 23/30;
    //   row 3: 2/3 x 0.7 + 1/3 x 0.4 = 3/5; row 4: 2/3 x 0.2 + 1/3 x 0.9 = 13/30;
    //   row 5: 2/3 x 0.875 + 1/3 x 1 = 11/12; row 6: no t2; row 7: 2/3 x 0.5 +
    //   1/3 x 1/3 = 4/9; row 8: no group; row 9: 2/3 x 0.875 + 1/3 x 2/3 = 29/36;
    //   row 10: 2/3 x 0.4 + 1/3 x 0.2 = 1/3.
    {
        const auto ran = Run(csv, "event",
                             {{"columns", "p1, t2"}, {"lower_is_sooner", "t2"}, {"weights", "2, 1"}, {"group_col", "g"}},
                             true);
        Check(ran.ok && ran.output && ran.input, "rank average inside groups runs: " + ran.error);
        Expect(ColumnValues(ran.output, "combined"),
               {13.0 / 15, 23.0 / 30, 3.0 / 5, 13.0 / 30, 11.0 / 12, std::nullopt, 4.0 / 9, std::nullopt, 29.0 / 36,
                1.0 / 3},
               "rank average inside each g");
        Expect(ColumnValues(ran.output, "id"), {1, 2, 3, 4, 5, 6, 7, 8, 9, 10}, "the rows keep their order");
        const auto schema = ran.output->schema();
        // The run hands the step the Data Input's rows with their partition:
        // one more column than the Data Input's own table, then the blend.
        Check(ran.output->num_columns() == ran.input->num_columns() + 2 &&
                  schema->field(schema->num_fields() - 1)->name() == "combined" &&
                  schema->GetFieldByName("combined")->type()->id() == arrow::Type::DOUBLE,
              "every input column passes through and the blend comes last, a DOUBLE: " + schema->ToString());
        for (const auto& field : ran.input->schema()->fields())
            Check(schema->GetFieldByName(field->name()) != nullptr, "input column '" + field->name() + "' passes through");
        // The partition the shared split rule gives the Data Input's rows.
        const auto marked = AddSplitPartitionColumn(
            ran.input, SplitPartitionOptions{"event", 0.8f, 0.1f, 0.1f, true, 42u, false, "test"});
        Check(marked.ok() && schema->GetFieldIndex(kSplitPartitionColumn) >= 0, "the rows' partition passes through");
        if (marked.ok() && schema->GetFieldIndex(kSplitPartitionColumn) >= 0) {
            Expect(ColumnValues(ran.output, kSplitPartitionColumn), ColumnValues(*marked, kSplitPartitionColumn),
                   "each row keeps its partition");
        }
        Check(IsModelOutputField(*schema->GetFieldByName("combined")), "the blend is marked as a model output");
        Check(!IsModelOutputField(*schema->GetFieldByName("p1")) && !IsModelOutputField(*schema->GetFieldByName("t2")),
              "the data columns stay unmarked");
        std::vector<std::string> features;
        Check(ResolveFeatureColumns(ran.output, {}, "event", "test", features).ok() &&
                  features == std::vector<std::string>({"id", "p1", "t2"}),
              "an empty feature list after the blend leaves it out");
        const std::string want = std::string("2 columns combined by rank average inside 2 groups of g") + kDot +
                                 "10 rows" + kDot + "2 rows with no value";
        Check(ran.outcome == want, "outcome line: expected '" + want + "', got '" + ran.outcome + "'");
    }

    // One ranking of every row, equal weights (1/2, 1/2).
    //   p1 over 10 rows: ranks r1 10, r2 5.5, r3 5.5, r4 1, r5 7.5, r6 2, r7 4,
    //   r8 9, r9 7.5, r10 3, / 10; -t2 over 9 rows: r1 4, r2 6.5, r3 2, r4 6.5,
    //   r5 8, r7 3, r8 9, r9 5, r10 1, / 9.
    {
        const auto ran = Run(csv, "event", {{"columns", "p1, t2"}, {"lower_is_sooner", "t2"}}, false);
        Check(ran.ok && ran.output, "rank average without groups runs: " + ran.error);
        Expect(ColumnValues(ran.output, "combined"),
               {13.0 / 18, 229.0 / 360, 139.0 / 360, 37.0 / 90, 59.0 / 72, std::nullopt, 11.0 / 30, 19.0 / 20,
                47.0 / 72, 37.0 / 180},
               "rank average over every row");
        const std::string want =
            std::string("2 columns combined by rank average") + kDot + "10 rows" + kDot + "1 row with no value";
        Check(ran.outcome == want, "outcome line: expected '" + want + "', got '" + ran.outcome + "'");
    }

    // Mean, weights 3 and 1 (3/4, 1/4), t2 turned round; the group column is
    // set and not used, so row 8 (no group) has a value.
    {
        const auto ran = Run(csv, "event",
                             {{"columns", "p1, t2"}, {"lower_is_sooner", "t2"}, {"weights", "3, 1"},
                              {"method", "mean"}, {"group_col", "g"}, {"output_col", "blend"}},
                             false);
        Check(ran.ok && ran.output, "mean runs: " + ran.error);
        Expect(ColumnValues(ran.output, "blend"),
               {-0.575, -0.375, -1.625, -0.675, 0.025, std::nullopt, -1.2, 0.35, -0.475, -2.025},
               "weighted mean of p1 and -t2");
        Check(ran.output->schema()->GetFieldByName("combined") == nullptr, "the blend takes the given name");
        const std::string want = std::string("2 columns combined by mean") + kDot + "10 rows" + kDot + "1 row with no value";
        Check(ran.outcome == want, "outcome line: expected '" + want + "', got '" + ran.outcome + "'");
    }

    // A refusal stops the run, in words.
    {
        const auto missing = Run(csv, "event", {}, false);
        Check(!missing.ok && Contains(missing.error, "columns"), "no prediction columns stops the run: " + missing.error);
        const auto unknown = Run(csv, "event", {{"columns", "p1"}, {"method", "median"}}, false);
        Check(!unknown.ok && Contains(unknown.error, "median"), "an unknown method stops the run: " + unknown.error);
        const auto absent = Run(csv, "event", {{"columns", "p1, zz"}}, false);
        Check(!absent.ok && Contains(absent.error, "Combine Predictions: Prediction columns: column 'zz' is not in the table"),
              "a missing prediction column stops the run: " + absent.error);
    }
    fs::remove_all(dir, ec);
}

// Rows whose ranks add up to the same score tie exactly (TOFIX274 274.4b).
// Thirty rows, weights 2 and 1: p1's rank is the row's number n and p2's is
// 31 - 2n for rows 1-15 and 62 - 2n for rows 16-30 (each of 1..30 once), so
// 2 x rank + rank is 31 for every row of the first half (row 1: 2 + 29, row 2:
// 4 + 27) and 62 for every row of the second. Without the rounding the last
// bit of the sums would put some of them before the others.
void CheckTies() {
    const fs::path dir = fs::temp_directory_path() / "cyxwiz_test_combine_predictions_ties";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir);
    const fs::path csv = dir / "rows.csv";
    {
        std::ofstream out(csv, std::ios::binary);
        out << "p1,p2\n";
        for (int n = 1; n <= 30; ++n) out << n << ',' << (n <= 15 ? 31 : 62) - 2 * n << '\n';
    }
    const auto ran = Run(csv, "", {{"columns", "p1, p2"}, {"weights", "2, 1"}}, false);
    Check(ran.ok && ran.output, "the rows with equal rank sums run: " + ran.error);
    const Values got = ColumnValues(ran.output, "combined");
    Values want;
    for (int n = 1; n <= 30; ++n) want.push_back((n <= 15 ? 31.0 : 62.0) / 90.0);
    Expect(got, want, "equal rank sums");
    for (size_t i = 0; i < got.size(); ++i) {
        const std::optional<double>& first = got[i < 15 ? 0 : 15];
        Check(got[i] && first && *got[i] == *first,
              "row " + std::to_string(i + 1) + " ties exactly with the rows whose ranks add up to the same");
    }
    fs::remove_all(dir, ec);
}

// A model step's marked prediction stays marked across the blend, and a
// later empty feature list leaves out both it and the blend.
void CheckInputMarksKept() {
    const fs::path dir = fs::temp_directory_path() / "cyxwiz_test_combine_predictions_marks";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir);
    const fs::path csv = dir / "rows.csv";
    {
        std::ofstream out(csv, std::ios::binary);
        out << "a,y\n";
        for (int i = 1; i <= 20; ++i) out << (i % 2 ? i : 100 + i) << ',' << i % 2 << '\n';
    }
    const nlohmann::json model = {{"id", 3}, {"type", "NaiveBayesClassifier"}, {"name", "First model"},
                                  {"parameters", {{"target_col", "y"}, {"model_path", (dir / "first.cyxclassic.json").string()}}}};
    const auto ran = Run(csv, "y", {{"columns", "a, prediction"}, {"method", "mean"}}, false, model);
    Check(ran.ok && ran.output && ran.input, "a model step, then the blend: " + ran.error);
    const auto schema = ran.output->schema();
    Check(schema->GetFieldByName("prediction") && IsModelOutputField(*schema->GetFieldByName("prediction")),
          "the model step's prediction is still marked after the blend");
    Check(schema->GetFieldByName("combined") && IsModelOutputField(*schema->GetFieldByName("combined")),
          "the blend is marked");
    Check(schema->GetFieldByName("a") && !IsModelOutputField(*schema->GetFieldByName("a")), "the data stays unmarked");
    std::vector<std::string> features;
    Check(ResolveFeatureColumns(ran.output, {}, "y", "test", features).ok() &&
              features == std::vector<std::string>({"a"}),
          "an empty feature list leaves out the prediction and the blend");
    const std::string want = std::string("2 columns combined by mean") + kDot + "20 rows";
    Check(ran.outcome == want, "outcome line: expected '" + want + "', got '" + ran.outcome + "'");
    fs::remove_all(dir, ec);
}

// The node against pandas: the fixture's 200 rows (ties, missing values, a
// group column with rows that have none) through rows -> Combine Predictions,
// each case's blend within 1e-12 of pandas' and the rows in their order.
void CheckAgainstPandas() {
    std::ifstream in(CYXWIZ_COMBINE_PREDICTIONS_FIXTURE);
    Check(in.good(), std::string("the fixture opens: ") + CYXWIZ_COMBINE_PREDICTIONS_FIXTURE);
    const nlohmann::json fixture = nlohmann::json::parse(in);
    const nlohmann::json& rows = fixture.at("rows");
    const std::vector<std::string> numbers = {"p1", "p2", "t3"};
    const size_t count = rows.at("g").size();
    Check(count == 200 && fixture.at("cases").size() >= 4, "the fixture holds 200 rows and its cases");

    const fs::path dir = fs::temp_directory_path() / "cyxwiz_test_combine_predictions_pandas";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir);
    const fs::path csv = dir / "rows.csv";
    {
        // 17 significant digits: each number reads back as the same double.
        std::ofstream out(csv, std::ios::binary);
        out.imbue(std::locale::classic());
        out << std::setprecision(17) << "row,p1,p2,t3,g\n";
        for (size_t r = 0; r < count; ++r) {
            out << r;
            for (const auto& name : numbers) {
                out << ',';
                if (!rows.at(name)[r].is_null()) out << rows.at(name)[r].get<double>();
            }
            out << ',' << (rows.at("g")[r].is_null() ? std::string() : rows.at("g")[r].get<std::string>()) << '\n';
        }
    }
    Values order;
    for (size_t r = 0; r < count; ++r) order.push_back(static_cast<double>(r));

    // A list of the fixture (names or weights) as the node's field holds it.
    const auto join = [](const nlohmann::json& words) {
        std::ostringstream out;
        out.imbue(std::locale::classic());
        out << std::setprecision(17);
        bool first = true;
        for (const auto& word : words) {
            if (!first) out << ", ";
            first = false;
            if (word.is_string()) {
                out << word.get<std::string>();
            } else {
                out << word.get<double>();
            }
        }
        return out.str();
    };
    for (const auto& c : fixture.at("cases")) {
        const std::string label = c.at("label").get<std::string>();
        const auto ran = Run(csv, "",
                             {{"columns", join(c.at("columns"))},
                              {"lower_is_sooner", join(c.at("lower_is_sooner"))},
                              {"weights", join(c.at("weights"))},
                              {"method", c.at("method").get<std::string>()},
                              {"group_col", c.at("group_col").get<std::string>()}},
                             false);
        Check(ran.ok && ran.output, "pandas, " + label + ": the run: " + ran.error);
        Values want;
        for (const auto& value : c.at("outputs")) {
            if (value.is_null()) {
                want.push_back(std::nullopt);
            } else {
                want.push_back(value.get<double>());
            }
        }
        Check(want.size() == count, "pandas, " + label + ": one blend per row");
        Expect(ColumnValues(ran.output, "combined"), want, "pandas, " + label);
        Expect(ColumnValues(ran.output, "row"), order, "pandas, " + label + ": the rows keep their order");
    }
    fs::remove_all(dir, ec);
}

} // namespace

int main() {
    if (!cyxwiz::test::BeginOracleTest("test_combine_predictions")) return 1;
    CheckBuilder();
    CheckRuns();
    CheckTies();
    CheckInputMarksKept();
    CheckAgainstPandas();
    std::cout << "Combine Predictions checks passed\n";
    return 0;
}
