#include "../src/core/node_executors/gradient_boosting_operator.h"
#include "../src/core/explore_presentation.h"
#include "../src/core/node_executors/feature_matrix_utils.h"
#include "../src/core/node_executors/gradient_boosting_trainer.h"
#include "../src/core/split_partitioning.h"

#include <arrow/api.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <map>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

void Check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << "\n";
        std::exit(1);
    }
}

std::shared_ptr<arrow::Array> FinishDoubleArray(
    const std::vector<double>& values) {
    arrow::DoubleBuilder builder;
    for (double value : values) {
        auto status = builder.Append(value);
        Check(status.ok(), status.ToString());
    }
    std::shared_ptr<arrow::Array> array;
    auto status = builder.Finish(&array);
    Check(status.ok(), status.ToString());
    return array;
}

std::shared_ptr<arrow::Array> FinishStringArray(
    const std::vector<std::string>& values) {
    arrow::StringBuilder builder;
    for (const auto& value : values) {
        auto status = builder.Append(value);
        Check(status.ok(), status.ToString());
    }
    std::shared_ptr<arrow::Array> array;
    auto status = builder.Finish(&array);
    Check(status.ok(), status.ToString());
    return array;
}

std::shared_ptr<arrow::Table> MakeNumericLabelTable() {
    auto schema = arrow::schema({
        arrow::field("x", arrow::float64()),
        arrow::field("z", arrow::float64()),
        arrow::field("label", arrow::float64()),
    });
    return arrow::Table::Make(schema, {
        FinishDoubleArray({0.00, 0.10, 0.20, 0.30, 0.70, 0.80, 0.90, 1.00}),
        FinishDoubleArray({8.00, 7.00, 6.00, 5.00, 4.00, 3.00, 2.00, 1.00}),
        FinishDoubleArray({0.00, 0.00, 0.00, 0.00, 1.00, 1.00, 1.00, 1.00}),
    });
}

std::shared_ptr<arrow::Table> MakeStringLabelTable() {
    auto schema = arrow::schema({
        arrow::field("x", arrow::float64()),
        arrow::field("z", arrow::float64()),
        arrow::field("label", arrow::utf8()),
    });
    return arrow::Table::Make(schema, {
        FinishDoubleArray({0.00, 0.10, 0.20, 0.30, 0.70, 0.80, 0.90, 1.00}),
        FinishDoubleArray({8.00, 7.00, 6.00, 5.00, 4.00, 3.00, 2.00, 1.00}),
        FinishStringArray({"low", "low", "low", "low",
                           "high", "high", "high", "high"}),
    });
}

double ReadDoubleValue(const std::shared_ptr<arrow::Table>& table,
                       const std::string& column_name,
                       int64_t row) {
    auto column = table->GetColumnByName(column_name);
    Check(column != nullptr, "numeric prediction column exists");
    auto scalar_result = column->GetScalar(row);
    Check(scalar_result.ok(), scalar_result.status().ToString());
    auto scalar = *scalar_result;
    Check(scalar && scalar->is_valid, "numeric prediction is valid");
    Check(scalar->type->id() == arrow::Type::DOUBLE,
          "numeric prediction column is double");
    return std::static_pointer_cast<arrow::DoubleScalar>(scalar)->value;
}

std::string ReadStringValue(const std::shared_ptr<arrow::Table>& table,
                            const std::string& column_name,
                            int64_t row) {
    auto column = table->GetColumnByName(column_name);
    Check(column != nullptr, "string prediction column exists");
    auto chunk = column->chunk(0);
    Check(chunk->type_id() == arrow::Type::STRING,
          "string prediction column is utf8");
    return std::static_pointer_cast<arrow::StringArray>(chunk)->GetString(row);
}

void TestNumericLabels() {
    cyxwiz::GradientBoostingClassifierOperator op;
    std::string error;
    Check(op.Configure({
        {"target_col", "label"},
        {"feature_cols", "x,z"},
        {"prediction_col", "gb_pred"},
        {"n_estimators", "30"},
        {"learning_rate", "0.4"},
        {"max_depth", "2"},
    }, error), error);

    std::vector<cyxwiz::PipelineOperatorProgress> progress_events;
    op.SetProgressCallback(
        [&](const cyxwiz::PipelineOperatorProgress& event) {
            progress_events.push_back(event);
        });

    auto result = op.Apply(MakeNumericLabelTable());
    Check(result.ok(), result.status().ToString());
    auto output = result.ValueOrDie();
    Check(output->num_columns() == 4, "prediction column should be appended");
    Check(ReadDoubleValue(output, "gb_pred", 0) == 0.0,
          "first numeric prediction should match class 0");
    Check(ReadDoubleValue(output, "gb_pred", 7) == 1.0,
          "last numeric prediction should match class 1");
    Check(progress_events.size() > 1,
          "GradientBoosting should emit a memory preflight event");
    Check(progress_events[1].stage ==
              "GradientBoostingClassifier memory preflight",
          "GradientBoosting should preflight after resolving features");
    Check(progress_events[1].memory_risk_level == "safe",
          "small GradientBoosting fixture should report safe memory risk");
    Check(progress_events[1].estimated_memory_bytes >
              8ULL * 35ULL * static_cast<uint64_t>(sizeof(double)),
          "GradientBoosting preflight should include estimator workspace");
}

void TestStringLabels() {
    cyxwiz::GradientBoostingClassifierOperator op;
    std::string error;
    Check(op.Configure({
        {"target_col", "label"},
        {"feature_cols", "x,z"},
        {"prediction_col", "gb_class"},
        {"n_estimators", "30"},
        {"learning_rate", "0.4"},
        {"max_depth", "2"},
    }, error), error);

    auto result = op.Apply(MakeStringLabelTable());
    Check(result.ok(), result.status().ToString());
    auto output = result.ValueOrDie();
    Check(ReadStringValue(output, "gb_class", 0) == "low",
          "first string prediction should match low class");
    Check(ReadStringValue(output, "gb_class", 7) == "high",
          "last string prediction should match high class");
}

void TestValidation() {
    cyxwiz::GradientBoostingClassifierOperator op;
    std::string error;
    Check(!op.Configure({{"feature_cols", "x"}}, error),
          "missing target_col should fail configure");
    Check(error.find("target_col") != std::string::npos,
          "missing target_col error should name target_col");

    Check(!op.Configure({
        {"target_col", "label"},
        {"n_estimators", "0"},
    }, error), "zero n_estimators should fail configure");
    Check(error.find("n_estimators") != std::string::npos,
          "bad n_estimators error should name n_estimators");

    Check(!op.Configure({
        {"target_col", "label"},
        {"learning_rate", "0"},
    }, error), "zero learning_rate should fail configure");
    Check(error.find("learning_rate") != std::string::npos,
          "bad learning_rate error should name learning_rate");

    Check(!op.Configure({
        {"target_col", "label"},
        {"learning_rate", "fast"},
    }, error), "non-numeric learning_rate should fail configure");
    Check(error.find("learning_rate") != std::string::npos,
          "invalid learning_rate error should name learning_rate");
}

// A table a Data Split marked, in mixed order. The Train rows say x 0 is "a"
// and x 10 is "b"; three of the four Validation and Test rows disagree with
// that rule.
struct PartRow {
    double x;
    const char* label;
    int8_t part;
};

const std::vector<PartRow>& PartRows() {
    static const std::vector<PartRow> rows = {
        {0.0, "a", 0},  {2.0, "b", 1}, {0.0, "a", 0},  {3.0, "b", 2},
        {0.0, "a", 0},  {0.0, "a", 0}, {10.0, "b", 0}, {8.0, "b", 1},
        {10.0, "b", 0}, {7.0, "a", 2}, {10.0, "b", 0}, {10.0, "b", 0}};
    return rows;
}

// The rows `keep` takes, in order, with the partition column when `marked`.
std::shared_ptr<arrow::Table> PartTable(
    bool marked, const std::function<bool(const PartRow&)>& keep) {
    std::vector<double> x;
    std::vector<std::string> labels;
    arrow::Int8Builder parts;
    for (const auto& row : PartRows()) {
        if (!keep(row)) continue;
        x.push_back(row.x);
        labels.push_back(row.label);
        Check(parts.Append(row.part).ok(), "append part");
    }
    std::vector<std::shared_ptr<arrow::Field>> fields = {
        arrow::field("x", arrow::float64()), arrow::field("label", arrow::utf8())};
    std::vector<std::shared_ptr<arrow::Array>> columns = {
        FinishDoubleArray(x), FinishStringArray(labels)};
    if (marked) {
        std::shared_ptr<arrow::Array> array;
        Check(parts.Finish(&array).ok(), "finish parts");
        fields.push_back(arrow::field(cyxwiz::kSplitPartitionColumn, arrow::int8()));
        columns.push_back(array);
    }
    return arrow::Table::Make(arrow::schema(fields), columns);
}

std::vector<std::string> Predictions(const std::shared_ptr<arrow::Table>& table) {
    std::vector<std::string> out;
    for (int64_t row = 0; row < table->num_rows(); ++row) {
        out.push_back(ReadStringValue(table, "prediction", row));
    }
    return out;
}

std::string ReadFile(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    Check(in.good(), "artifact readable: " + path.string());
    std::ostringstream text;
    text << in.rdbuf();
    return text.str();
}

// After a Data Split the boosted trees fit on the Train rows only and predict
// every row in input order; the outcome line gives each part's accuracy.
void TestTrainRows(const fs::path& dir) {
    const auto fit = [](const std::shared_ptr<arrow::Table>& table,
                        const fs::path& model_path, std::string& outcome) {
        cyxwiz::GradientBoostingClassifierOperator op;
        std::string error;
        Check(op.Configure({{"target_col", "label"},
                            {"n_estimators", "30"},
                            {"learning_rate", "0.4"},
                            {"max_depth", "2"},
                            {"model_path", model_path.string()}},
                           error),
              error);
        auto result = op.Apply(table);
        Check(result.ok(), result.status().ToString());
        outcome = op.OutcomeSummary();
        return *result;
    };
    const auto every = [](const PartRow&) { return true; };
    const auto train = [](const PartRow& row) { return row.part == 0; };
    const auto no_validation = [](const PartRow& row) { return row.part != 1; };
    const std::string dot = " \xC2\xB7 ";

    std::string marked_line, train_line, all_line, no_validation_line;
    const auto marked = fit(PartTable(true, every), dir / "marked.json", marked_line);
    fit(PartTable(false, train), dir / "train.json", train_line);
    fit(PartTable(false, every), dir / "all.json", all_line);
    fit(PartTable(true, no_validation), dir / "no_validation.json", no_validation_line);

    // Each round's trees split the Train rows at 5 (between 0 and 10).
    Check(marked->num_rows() == 12 &&
              Predictions(marked) == std::vector<std::string>{"a", "a", "a", "a", "a", "a",
                                                              "b", "b", "b", "b", "b", "b"},
          "the Train rows' rule predicts every row, in input order");
    Check(ReadFile(dir / "marked.json") == ReadFile(dir / "train.json"),
          "the marked table's trees are the trees of the Train rows alone");
    Check(ReadFile(dir / "all.json") != ReadFile(dir / "marked.json"),
          "the marked table's trees are not the trees of every row");

    Check(marked_line == "Train accuracy 1.000 (8 rows)" + dot + "validation 0.500 (2 rows)" +
                             dot + "test 0.000 (2 rows)" + dot + "30 rounds",
          "the outcome line gives each part's accuracy: " + marked_line);
    Check(train_line == "accuracy 1.000 (8 rows)" + dot + "30 rounds",
          "an unmarked table gives one accuracy: " + train_line);
    Check(no_validation_line == "Train accuracy 1.000 (8 rows)" + dot + "test 0.000 (2 rows)" +
                                    dot + "30 rounds",
          "a part with no rows is left out: " + no_validation_line);
    Check(all_line.rfind("accuracy ", 0) == 0 &&
              all_line.find(" (12 rows)" + dot + "30 rounds") != std::string::npos,
          "every row unmarked is one part: " + all_line);

    // Default Trees options: both shares 1, so nothing is drawn and the seed
    // changes nothing; l2 0 keeps the classic leaves.
    std::string seeded_line;
    {
        cyxwiz::GradientBoostingClassifierOperator op;
        std::string error;
        Check(op.Configure({{"target_col", "label"},
                            {"n_estimators", "30"},
                            {"learning_rate", "0.4"},
                            {"max_depth", "2"},
                            {"l2", "0"},
                            {"subsample", "1"},
                            {"colsample", "1"},
                            {"seed", "7"},
                            {"model_path", (dir / "seeded.json").string()}},
                           error),
              error);
        auto result = op.Apply(PartTable(true, every));
        Check(result.ok(), result.status().ToString());
        seeded_line = op.OutcomeSummary();
    }
    Check(ReadFile(dir / "seeded.json") == ReadFile(dir / "marked.json") && seeded_line == marked_line,
          "with both shares 1 the seed changes nothing: the same trees");
    Check(ReadFile(dir / "marked.json").find("\"objective\": \"classes\"") != std::string::npos,
          "a saved classes model names its objective");
}

// ---------------------------------------------------------------- numbers --
// The objective numbers on a table a Data Split marked: y rises with x and
// jumps at 8; 10 Train, 3 Validation and 3 Test rows, mixed.
struct NumberRow {
    double x;
    double z;
    double y;
    int8_t part;
};

const std::vector<NumberRow>& NumberRows() {
    static const std::vector<NumberRow> rows = {
        {0.0, 3.0, 1.0, 0},   {1.0, 1.0, 3.5, 1},   {2.0, 4.0, 5.0, 0},   {3.0, 1.0, 7.5, 2},
        {4.0, 5.0, 9.0, 0},   {5.0, 9.0, 11.0, 0},  {6.0, 2.0, 13.5, 1},  {7.0, 6.0, 15.0, 0},
        {8.0, 5.0, 22.0, 2},  {9.0, 3.0, 24.0, 0},  {10.0, 5.0, 26.5, 0}, {11.0, 8.0, 28.0, 1},
        {12.0, 9.0, 30.0, 0}, {13.0, 7.0, 32.5, 2}, {14.0, 9.0, 34.0, 0}, {15.0, 3.0, 36.0, 0}};
    return rows;
}

// The rows as a table: x, z and the target y (float64), with the partition
// column when `marked`. `targets` replaces a row's y by its index (NaN: no
// number; a missing entry keeps y), `null_rows` makes y empty there.
std::shared_ptr<arrow::Table> NumberTable(bool marked,
                                          const std::map<size_t, double>& targets = {},
                                          const std::vector<size_t>& null_rows = {}) {
    arrow::DoubleBuilder x, z, y;
    arrow::Int8Builder parts;
    const auto& rows = NumberRows();
    for (size_t i = 0; i < rows.size(); ++i) {
        Check(x.Append(rows[i].x).ok() && z.Append(rows[i].z).ok() && parts.Append(rows[i].part).ok(),
              "append number row");
        bool is_null = false;
        for (const size_t row : null_rows) is_null = is_null || row == i;
        const auto replaced = targets.find(i);
        const auto status = is_null ? y.AppendNull()
                                    : y.Append(replaced != targets.end() ? replaced->second : rows[i].y);
        Check(status.ok(), "append target");
    }
    std::shared_ptr<arrow::Array> xa, za, ya, pa;
    Check(x.Finish(&xa).ok() && z.Finish(&za).ok() && y.Finish(&ya).ok() && parts.Finish(&pa).ok(),
          "finish number table");
    std::vector<std::shared_ptr<arrow::Field>> fields = {
        arrow::field("x", arrow::float64()), arrow::field("z", arrow::float64()),
        arrow::field("y", arrow::float64())};
    std::vector<std::shared_ptr<arrow::Array>> columns = {xa, za, ya};
    if (marked) {
        fields.push_back(arrow::field(cyxwiz::kSplitPartitionColumn, arrow::int8()));
        columns.push_back(pa);
    }
    return arrow::Table::Make(arrow::schema(fields), columns);
}

std::map<std::string, std::string> NumberParams() {
    return {{"objective", "numbers"},
            {"target_col", "y"},
            {"feature_cols", "x,z"},
            {"n_estimators", "20"},
            {"learning_rate", "0.3"},
            {"max_depth", "2"},
            {"min_samples_leaf", "1"}};
}

// Runs the node; `outcome` gets its outcome line.
arrow::Result<std::shared_ptr<arrow::Table>> RunNumbers(
    const std::map<std::string, std::string>& params,
    const std::shared_ptr<arrow::Table>& table,
    std::string* outcome = nullptr) {
    cyxwiz::GradientBoostingClassifierOperator op;
    std::string error;
    if (!op.Configure(params, error)) return arrow::Status::Invalid(error);
    auto result = op.Apply(table);
    if (outcome) *outcome = op.OutcomeSummary();
    return result;
}

std::vector<double> NumberPredictions(const std::shared_ptr<arrow::Table>& table) {
    std::vector<double> out;
    for (int64_t row = 0; row < table->num_rows(); ++row) {
        out.push_back(ReadDoubleValue(table, "prediction", row));
    }
    return out;
}

// One part of an RMSE outcome line computed here from the appended column:
// "0.4123 (10 rows)". A row with no target number is not counted.
std::string RmsePart(const std::shared_ptr<arrow::Table>& input,
                     const std::vector<double>& predicted, int8_t part, bool marked) {
    const auto& rows = NumberRows();
    const auto target = std::static_pointer_cast<arrow::DoubleArray>(input->GetColumnByName("y")->chunk(0));
    double squared = 0.0;
    size_t count = 0;
    for (size_t i = 0; i < rows.size(); ++i) {
        if (marked && rows[i].part != part) continue;
        const int64_t row = static_cast<int64_t>(i);
        if (target->IsNull(row) || !std::isfinite(target->Value(row))) continue;
        const double difference = predicted[i] - target->Value(row);
        squared += difference * difference;
        ++count;
    }
    return cyxwiz::explore_view::Figure(std::sqrt(squared / static_cast<double>(count))) + " (" +
           cyxwiz::explore_view::Count(count, "row", "rows") + ")";
}

// Numbers on a split table: learns from the Train rows only, predicts every
// row as a float64 column marked as model output, and the outcome line gives
// the RMSE of each part.
void TestNumbersOnSplitTable() {
    const std::string dot = " \xC2\xB7 ";
    const auto table = NumberTable(true);
    std::string line;
    auto result = RunNumbers(NumberParams(), table, &line);
    Check(result.ok(), "numbers fit: " + result.status().ToString());
    const auto out = *result;
    Check(out->num_rows() == table->num_rows() && out->num_columns() == table->num_columns() + 1,
          "numbers: every row is predicted, one column added");
    const auto field = out->schema()->GetFieldByName("prediction");
    Check(field && field->type()->id() == arrow::Type::DOUBLE, "numbers: the prediction column is float64");
    Check(cyxwiz::IsModelOutputField(*field), "numbers: the prediction column is marked as model output");
    const auto predicted = NumberPredictions(out);
    for (const double value : predicted) Check(std::isfinite(value), "numbers: every prediction is a number");

    const std::string expected = "Train RMSE " + RmsePart(table, predicted, 0, true) + dot + "validation " +
                                 RmsePart(table, predicted, 1, true) + dot + "test " +
                                 RmsePart(table, predicted, 2, true) + dot + "20 rounds";
    Check(line == expected, "numbers: the outcome line gives each part's RMSE: " + line + " (expected " +
                                expected + ")");

    // The Validation and Test targets never reach the fit: nonsense there
    // changes no prediction.
    std::map<size_t, double> nonsense;
    for (size_t i = 0; i < NumberRows().size(); ++i) {
        if (NumberRows()[i].part != 0) nonsense[i] = 1.0e6 + static_cast<double>(i);
    }
    auto changed = RunNumbers(NumberParams(), NumberTable(true, nonsense));
    Check(changed.ok(), "numbers with nonsense held-out targets: " + changed.status().ToString());
    Check(NumberPredictions(*changed) == predicted,
          "numbers: the held-out rows' targets change no prediction (the fit reads the Train rows)");

    // A Test row with no target is predicted and left out of the test RMSE.
    const size_t test_row = 3;  // part 2
    auto missing = RunNumbers(NumberParams(), NumberTable(true, {}, {test_row}), &line);
    Check(missing.ok(), "numbers with an empty Test target: " + missing.status().ToString());
    Check(NumberPredictions(*missing) == predicted, "numbers: an empty Test target changes no prediction");
    Check(line.find(dot + "test ") != std::string::npos && line.find(" (2 rows)" + dot + "20 rounds") != std::string::npos,
          "numbers: the Test row with no target is not counted: " + line);
}

// Numbers on a table no Data Split marked: one RMSE part over every row.
void TestNumbersOnUnmarkedTable() {
    const std::string dot = " \xC2\xB7 ";
    const auto table = NumberTable(false);
    std::string line;
    auto result = RunNumbers(NumberParams(), table, &line);
    Check(result.ok(), "numbers unmarked fit: " + result.status().ToString());
    const auto predicted = NumberPredictions(*result);
    const std::string expected = "RMSE " + RmsePart(table, predicted, 0, false) + dot + "20 rounds";
    Check(line == expected, "numbers unmarked: one RMSE part: " + line + " (expected " + expected + ")");
}

// What the node refuses, each in words that name the field.
void TestNumbersRefusals(const fs::path& dir) {
    // A prediction column name already taken: refused before the fit, so a
    // model saved earlier under the same path stays.
    {
        const fs::path model_path = dir / "taken_name.json";
        std::ofstream(model_path) << "an earlier model";
        auto params = NumberParams();
        params["feature_cols"] = "x";
        params["prediction_col"] = "z";
        params["model_path"] = model_path.string();
        auto result = RunNumbers(params, NumberTable(false));
        Check(!result.ok() && result.status().message().find("'z' already exists") != std::string::npos,
              "numbers refuses a prediction column the table has: " + result.status().ToString());
        Check(ReadFile(model_path) == "an earlier model", "the refused run leaves the saved model as it was");
    }
    // A text target with the objective numbers.
    {
        arrow::StringBuilder text;
        for (const auto& row : NumberRows()) {
            Check(text.Append(std::to_string(row.y)).ok(), "append text target");
        }
        std::shared_ptr<arrow::Array> text_array;
        Check(text.Finish(&text_array).ok(), "finish text target");
        auto table = NumberTable(false);
        auto replaced = table->SetColumn(2, arrow::field("y", arrow::utf8()),
                                         std::make_shared<arrow::ChunkedArray>(text_array));
        Check(replaced.ok(), "text target table");
        auto result = RunNumbers(NumberParams(), *replaced);
        Check(!result.ok(), "numbers refuses a text target");
        const std::string message = result.status().message();
        Check(message.find("numbers objective") != std::string::npos && message.find("'y'") != std::string::npos,
              "the text-target refusal names the objective and the column: " + message);
    }
    // A Train row with no target: empty, or NaN.
    {
        auto result = RunNumbers(NumberParams(), NumberTable(true, {}, {0}));
        Check(!result.ok(), "numbers refuses an empty Train target");
        const std::string message = result.status().message();
        const std::string note = " (in the Train rows)";
        Check(message.find("target column") != std::string::npos && message.size() >= note.size() &&
                  message.compare(message.size() - note.size(), note.size(), note) == 0,
              "the empty-target refusal names the target column and the Train rows: " + message);
        auto nan_target = RunNumbers(NumberParams(),
                                     NumberTable(false, {{2, std::numeric_limits<double>::quiet_NaN()}}));
        Check(!nan_target.ok() && nan_target.status().message().find("target column") != std::string::npos &&
                  nan_target.status().message().find("Train rows") == std::string::npos,
              "a NaN target is refused, without the Train rows note on an unmarked table: " +
                  nan_target.status().ToString());
    }
    // Each option out of range, and an unknown objective.
    const std::vector<std::pair<std::string, std::string>> bad = {
        {"l2", "-1"},        {"subsample", "0"}, {"subsample", "1.5"}, {"colsample", "0"},
        {"colsample", "2"},  {"seed", "-1"},     {"objective", "ranks"}};
    for (const auto& [name, value] : bad) {
        auto params = NumberParams();
        params[name] = value;
        cyxwiz::GradientBoostingClassifierOperator op;
        std::string error;
        Check(!op.Configure(params, error), "refuses " + name + " = " + value);
        Check(error.find(name) != std::string::npos,
              "the refusal of " + name + " = " + value + " names it: " + error);
    }
}

// l2 shrinks each leaf: one round of depth 1 with learning rate 1 gives each
// row mean + sum(residual) / (rows + l2), exactly (halves only).
void TestNumbersL2() {
    arrow::DoubleBuilder x, y;
    const std::vector<double> xs = {0, 0, 0, 0, 10, 10, 10, 10};
    const std::vector<double> ys = {1, 2, 3, 6, 20, 30, 40, 54};  // mean 19.5
    Check(x.AppendValues(xs).ok() && y.AppendValues(ys).ok(), "l2 table values");
    std::shared_ptr<arrow::Array> xa, ya;
    Check(x.Finish(&xa).ok() && y.Finish(&ya).ok(), "l2 table");
    const auto table = arrow::Table::Make(
        arrow::schema({arrow::field("x", arrow::float64()), arrow::field("y", arrow::float64())}), {xa, ya});
    const std::map<std::string, std::string> base = {{"objective", "numbers"}, {"target_col", "y"},
                                                     {"feature_cols", "x"},    {"n_estimators", "1"},
                                                     {"learning_rate", "1"},   {"max_depth", "1"}};
    for (const double l2 : {0.0, 2.0}) {
        auto params = base;
        params["l2"] = l2 == 0.0 ? "0" : "2";
        auto result = RunNumbers(params, table);
        Check(result.ok(), "l2 fit: " + result.status().ToString());
        const auto predicted = NumberPredictions(*result);
        // Residuals y - mean: left 18.5 + ... = -66 summed as g = mean - y, so
        // the left leaf is -66 / (4 + l2) and the right one +66 / (4 + l2).
        const double left = 19.5 - 66.0 / (4.0 + l2);
        const double right = 19.5 + 66.0 / (4.0 + l2);
        for (size_t i = 0; i < predicted.size(); ++i) {
            Check(predicted[i] == (i < 4 ? left : right),
                  "l2 " + std::to_string(l2) + ": row " + std::to_string(i) + " is " +
                      std::to_string(predicted[i]) + ", expected " + std::to_string(i < 4 ? left : right));
        }
    }
}

// 20 rows, x1 = 0 with y = 0 in ten and x1 = 1 with y = 10 in ten; x2 is the
// same in every row, so no tree can split on it.
std::shared_ptr<arrow::Table> TwoLevelTable() {
    arrow::DoubleBuilder x1, x2, y;
    for (int i = 0; i < 20; ++i) {
        Check(x1.Append(i % 2).ok() && x2.Append(1.0).ok() && y.Append((i % 2) * 10.0).ok(), "two-level table values");
    }
    std::shared_ptr<arrow::Array> a1, a2, ay;
    Check(x1.Finish(&a1).ok() && x2.Finish(&a2).ok() && y.Finish(&ay).ok(), "two-level table");
    return arrow::Table::Make(arrow::schema({arrow::field("x1", arrow::float64()), arrow::field("x2", arrow::float64()),
                                             arrow::field("y", arrow::float64())}),
                              {a1, a2, ay});
}

// Row share, worked by hand on the two-level table with learning rate 1. The
// start is 5, so round one's leaves are -5 and +5 whichever rows it draws and
// every row's score is then its target. The later rounds add 0 only if round
// one moved the rows it did not draw too: such a row would still carry its +-5
// into a later draw.
void TestRowShareByHand() {
    const auto table = TwoLevelTable();
    const auto run = [&](const std::string& rounds, const std::string& min_rows, const std::string& seed) {
        auto result = RunNumbers({{"objective", "numbers"}, {"target_col", "y"}, {"feature_cols", "x1,x2"},
                                  {"n_estimators", rounds}, {"learning_rate", "1"}, {"max_depth", "1"},
                                  {"min_samples_split", min_rows}, {"subsample", "0.5"}, {"seed", seed}},
                                 table);
        Check(result.ok(), "row share fit: " + result.status().ToString());
        return NumberPredictions(*result);
    };
    for (const std::string seed : {"1", "2", "3"}) {
        const auto predicted = run("10", "2", seed);
        for (size_t i = 0; i < predicted.size(); ++i) {
            Check(predicted[i] == (i % 2 == 0 ? 0.0 : 10.0),
                  "row share, seed " + seed + ": row " + std::to_string(i) + " is " + std::to_string(predicted[i]));
        }
        // Half of 20 rows is 10: a tree that needs 10 rows to split does, one
        // that needs 11 gives every row the same number.
        Check(run("1", "10", seed)[0] != run("1", "10", seed)[1], "a share of 0.5 draws at least 10 of 20 rows");
        Check(run("1", "11", seed)[0] == run("1", "11", seed)[1], "a share of 0.5 draws fewer than 11 of 20 rows");
    }
}

// Column share, by hand: at 0.5 a tree may split on one of the two columns.
// The trees that draw x1 split, those that draw the constant x2 cannot; both
// happen over twenty seeds.
void TestColumnShareByHand() {
    const auto table = TwoLevelTable();
    int split = 0;
    int unsplit = 0;
    for (int seed = 1; seed <= 20; ++seed) {
        auto result = RunNumbers({{"objective", "numbers"}, {"target_col", "y"}, {"feature_cols", "x1,x2"},
                                  {"n_estimators", "1"}, {"learning_rate", "1"}, {"max_depth", "1"},
                                  {"colsample", "0.5"}, {"seed", std::to_string(seed)}},
                                 table);
        Check(result.ok(), "column share fit: " + result.status().ToString());
        const auto predicted = NumberPredictions(*result);
        if (predicted[0] == 0.0 && predicted[1] == 10.0) ++split;
        if (predicted[0] == 5.0 && predicted[1] == 5.0) ++unsplit;
    }
    Check(split > 0 && unsplit > 0 && split + unsplit == 20,
          "a column share of 0.5 gives each tree one of two columns: " + std::to_string(split) + " trees split, " +
              std::to_string(unsplit) + " did not");
}

// The class trees of one round learn from the same drawn rows. On a constant
// column every tree is one leaf: the mean of (is this class) - (the class's
// share of the rows) over the rows it drew. Over the same rows those means add
// up to 0; over a draw per class they would not.
void TestClassTreesShareTheirRows() {
    std::vector<std::vector<double>> features(30, std::vector<double>{1.0});
    std::vector<int> labels;
    for (int i = 0; i < 30; ++i) labels.push_back(i % 3);
    cyxwiz::GradientBoostingTrainingOptions options;
    options.n_estimators = 1;
    options.subsample = 0.5;
    double largest_leaf = 0.0;
    for (int seed = 1; seed <= 5; ++seed) {
        options.seed = seed;
        const auto model = cyxwiz::GradientBoostingTrainer(options).Fit(features, labels, 3, {"x"}, {"0", "1", "2"}, true);
        double sum = 0.0;
        for (const auto& tree : model.Trees().front()) {
            Check(tree.Nodes().size() == 1, "a constant column gives a tree of one leaf");
            sum += tree.Nodes().front().value;
            largest_leaf = std::max(largest_leaf, std::fabs(tree.Nodes().front().value));
        }
        Check(std::fabs(sum) < 1e-6, "seed " + std::to_string(seed) +
                                         ": the class trees of a round share their rows, their leaves add up to " +
                                         std::to_string(sum));
    }
    Check(largest_leaf > 0.01, "at least one draw is uneven over the classes, so the sums above say something");
}

// Row and column shares below 1 draw from the seed, each on its own: the same
// seed gives the same model, another seed another one, and both differ from
// the shares-1 model.
void TestNumbersShares() {
    arrow::DoubleBuilder b1, b2, b3, b4, by;
    for (int i = 0; i < 40; ++i) {
        const double x1 = i;
        const double x2 = (i * 7) % 11;
        const double x3 = ((i * 3) % 5) * 0.5;
        const double x4 = (i % 4) * 2.0;
        Check(b1.Append(x1).ok() && b2.Append(x2).ok() && b3.Append(x3).ok() && b4.Append(x4).ok() &&
                  by.Append(0.5 * x1 + x2 - 2.0 * x3 + x4 * x4 * 0.25 + (i % 3)).ok(),
              "shares table values");
    }
    std::shared_ptr<arrow::Array> a1, a2, a3, a4, ay;
    Check(b1.Finish(&a1).ok() && b2.Finish(&a2).ok() && b3.Finish(&a3).ok() && b4.Finish(&a4).ok() &&
              by.Finish(&ay).ok(),
          "shares table");
    const auto table = arrow::Table::Make(
        arrow::schema({arrow::field("x1", arrow::float64()), arrow::field("x2", arrow::float64()),
                       arrow::field("x3", arrow::float64()), arrow::field("x4", arrow::float64()),
                       arrow::field("y", arrow::float64())}),
        {a1, a2, a3, a4, ay});
    const auto run = [&](const std::string& objective, const std::string& target, const std::string& features,
                         const std::string& row_share, const std::string& column_share, const std::string& seed) {
        std::map<std::string, std::string> params = {{"objective", objective}, {"target_col", target},
                                                     {"feature_cols", features},  {"n_estimators", "10"},
                                                     {"learning_rate", "0.3"},    {"max_depth", "2"},
                                                     {"subsample", row_share},    {"colsample", column_share},
                                                     {"seed", seed}};
        auto result = RunNumbers(params, table);
        Check(result.ok(), "shares fit: " + result.status().ToString());
        return *result;
    };
    const std::string all = "x1,x2,x3,x4";
    const auto whole = NumberPredictions(run("numbers", "y", all, "1", "1", "1"));
    const std::vector<std::pair<std::string, std::string>> share_pairs = {{"0.5", "1"}, {"1", "0.5"}, {"0.5", "0.5"}};
    for (const auto& [rows, columns] : share_pairs) {
        const std::string name = "shares " + rows + " of the rows, " + columns + " of the columns: ";
        const auto first = NumberPredictions(run("numbers", "y", all, rows, columns, "1"));
        const auto again = NumberPredictions(run("numbers", "y", all, rows, columns, "1"));
        const auto other = NumberPredictions(run("numbers", "y", all, rows, columns, "2"));
        Check(first == again, name + "the same seed gives the same predictions");
        Check(first != other, name + "another seed gives other predictions");
        Check(first != whole && other != whole, name + "a draw differs from the shares-1 model");
    }

    // Classes draw too: x4 as a class.
    const auto classes_first = run("classes", "x4", "x1,x2,x3", "0.5", "0.5", "3");
    const auto classes_again = run("classes", "x4", "x1,x2,x3", "0.5", "0.5", "3");
    Check(classes_first->Equals(*classes_again), "shares with classes: the same seed gives the same model");
}

// ----------------------------------------------------------- time to event --
// The objective time to event on a table a Data Split marked: the larger x,
// the sooner the event, with a few rows out of order and a few censored; 14
// Train, 5 Validation and 5 Test rows, mixed.
struct TimedRow {
    double x;
    double z;
    double time;
    double event;
    int8_t part;
};

const std::vector<TimedRow>& TimedRows() {
    static const std::vector<TimedRow> rows = {
        {0.0, 3.0, 30.0, 0.0, 0},  {1.0, 1.0, 26.0, 1.0, 1},  {2.0, 4.0, 28.0, 1.0, 0},  {3.0, 1.0, 20.0, 1.0, 2},
        {4.0, 5.0, 24.0, 0.0, 0},  {5.0, 9.0, 22.0, 1.0, 0},  {6.0, 2.0, 21.0, 1.0, 1},  {7.0, 6.0, 19.0, 1.0, 0},
        {8.0, 5.0, 16.0, 0.0, 2},  {9.0, 3.0, 17.0, 1.0, 0},  {10.0, 5.0, 15.0, 1.0, 0}, {11.0, 8.0, 18.0, 1.0, 1},
        {12.0, 9.0, 12.0, 1.0, 0}, {13.0, 7.0, 9.0, 1.0, 2},  {14.0, 9.0, 11.0, 0.0, 0}, {15.0, 3.0, 8.0, 1.0, 0},
        {16.0, 6.0, 7.0, 1.0, 0},  {17.0, 2.0, 10.0, 1.0, 2}, {18.0, 8.0, 6.0, 1.0, 0},  {19.0, 4.0, 13.0, 0.0, 1},
        {20.0, 7.0, 4.0, 1.0, 0},  {21.0, 1.0, 5.0, 1.0, 0},  {22.0, 5.0, 3.0, 1.0, 1},  {23.0, 2.0, 2.0, 1.0, 2}};
    return rows;
}

// The rows as a table: x, z, time and event (float64), with the partition
// column when `marked`.
std::shared_ptr<arrow::Table> TimedTable(const std::vector<TimedRow>& rows, bool marked) {
    std::vector<double> x, z, time, event;
    arrow::Int8Builder parts;
    for (const auto& row : rows) {
        x.push_back(row.x);
        z.push_back(row.z);
        time.push_back(row.time);
        event.push_back(row.event);
        Check(parts.Append(row.part).ok(), "append part");
    }
    std::shared_ptr<arrow::Array> part_array;
    Check(parts.Finish(&part_array).ok(), "finish parts");
    std::vector<std::shared_ptr<arrow::Field>> fields = {
        arrow::field("x", arrow::float64()), arrow::field("z", arrow::float64()),
        arrow::field("time", arrow::float64()), arrow::field("event", arrow::float64())};
    std::vector<std::shared_ptr<arrow::Array>> columns = {FinishDoubleArray(x), FinishDoubleArray(z),
                                                          FinishDoubleArray(time), FinishDoubleArray(event)};
    if (marked) {
        fields.push_back(arrow::field(cyxwiz::kSplitPartitionColumn, arrow::int8()));
        columns.push_back(part_array);
    }
    return arrow::Table::Make(arrow::schema(fields), columns);
}

std::map<std::string, std::string> TimedParams() {
    return {{"objective", "time_to_event"}, {"target_col", "time"},     {"event_column", "event"},
            {"feature_cols", "x,z"},        {"prediction_col", "risk"}, {"n_estimators", "20"},
            {"learning_rate", "0.3"},       {"max_depth", "2"}};
}

std::vector<double> Risks(const std::shared_ptr<arrow::Table>& table) {
    std::vector<double> out;
    for (int64_t row = 0; row < table->num_rows(); ++row) {
        out.push_back(ReadDoubleValue(table, "risk", row));
    }
    return out;
}

// One part of a C-index outcome line counted here pair by pair: "0.912 (14
// rows)". A pair counts when the earlier row had the event (at equal times,
// when only one had it); equal risks count half.
std::string ConcordancePart(const std::vector<double>& risks, int8_t part, bool marked) {
    const auto& rows = TimedRows();
    double right = 0.0;
    double pairs = 0.0;
    size_t count = 0;
    for (size_t i = 0; i < rows.size(); ++i) {
        if (marked && rows[i].part != part) continue;
        ++count;
        if (rows[i].event != 1.0) continue;
        for (size_t j = 0; j < rows.size(); ++j) {
            if (marked && rows[j].part != part) continue;
            const bool sooner = rows[i].time < rows[j].time ||
                                (rows[i].time == rows[j].time && rows[j].event == 0.0);
            if (!sooner) continue;
            pairs += 1.0;
            right += risks[i] > risks[j] ? 1.0 : risks[i] == risks[j] ? 0.5 : 0.0;
        }
    }
    char text[32];
    std::snprintf(text, sizeof(text), "%.3f", right / pairs);
    return std::string(text) + " (" + cyxwiz::explore_view::Count(count, "row", "rows") + ")";
}

// Time to event on a split table: learns from the Train rows only, gives every
// row its risk as a float64 column marked as model output, and the outcome
// line gives the C-index of each part.
void TestTimeToEventOnSplitTable(const fs::path& dir) {
    const std::string dot = " \xC2\xB7 ";
    const auto table = TimedTable(TimedRows(), true);
    auto params = TimedParams();
    params["model_path"] = (dir / "timed.json").string();
    std::string line;
    auto result = RunNumbers(params, table, &line);
    Check(result.ok(), "time to event fit: " + result.status().ToString());
    const auto out = *result;
    Check(out->num_rows() == table->num_rows() && out->num_columns() == table->num_columns() + 1,
          "time to event: every row is predicted, one column added");
    const auto field = out->schema()->GetFieldByName("risk");
    Check(field && field->type()->id() == arrow::Type::DOUBLE, "time to event: the risk column is float64");
    Check(cyxwiz::IsModelOutputField(*field), "time to event: the risk column is marked as model output");
    const auto risks = Risks(out);
    for (const double value : risks) Check(std::isfinite(value), "time to event: every risk is a number");
    Check(risks.back() > risks.front(), "time to event: the row whose event came first has the higher risk");

    const std::string expected = "Train C-index " + ConcordancePart(risks, 0, true) + dot + "validation " +
                                 ConcordancePart(risks, 1, true) + dot + "test " + ConcordancePart(risks, 2, true) +
                                 dot + "20 rounds";
    Check(line == expected, "time to event: the outcome line gives each part's C-index: " + line + " (expected " +
                                expected + ")");
    Check(ReadFile(dir / "timed.json").find("\"objective\": \"time_to_event\"") != std::string::npos,
          "a saved time-to-event model names its objective");

    // The Validation and Test times and events never reach the fit: nonsense
    // there changes no risk. The one row whose nonsense is no time and no
    // event is left out of its part's C-index.
    auto nonsense = TimedRows();
    for (size_t i = 0; i < nonsense.size(); ++i) {
        if (nonsense[i].part == 0) continue;
        nonsense[i].time = 1.0e6 + static_cast<double>(i);
        nonsense[i].event = 1.0 - nonsense[i].event;
    }
    nonsense[1].time = -3.0;  // part 1
    nonsense[1].event = 7.0;
    auto changed = RunNumbers(TimedParams(), TimedTable(nonsense, true), &line);
    Check(changed.ok(), "time to event with nonsense held-out rows: " + changed.status().ToString());
    Check(Risks(*changed) == risks,
          "time to event: the held-out rows' times and events change no risk (the fit reads the Train rows)");
    Check(line.find(dot + "validation ") != std::string::npos && line.find(" (4 rows)" + dot + "test ") != std::string::npos,
          "time to event: a held-out row with no time is not counted: " + line);

    // An empty feature list takes every number column but the time and the
    // event: here x and z.
    auto automatic = TimedParams();
    automatic["feature_cols"] = "";
    auto detected = RunNumbers(automatic, table);
    Check(detected.ok(), "time to event with no feature list: " + detected.status().ToString());
    Check(Risks(*detected) == risks, "time to event: an empty feature list leaves out the time and the event");
}

// Time to event on a table no Data Split marked: one C-index over every row.
void TestTimeToEventOnUnmarkedTable() {
    const std::string dot = " \xC2\xB7 ";
    std::string line;
    auto result = RunNumbers(TimedParams(), TimedTable(TimedRows(), false), &line);
    Check(result.ok(), "time to event unmarked fit: " + result.status().ToString());
    const std::string expected = "C-index " + ConcordancePart(Risks(*result), 0, false) + dot + "20 rounds";
    Check(line == expected, "time to event unmarked: one C-index: " + line + " (expected " + expected + ")");
}

// What the node refuses with time to event, each in words.
void TestTimeToEventRefusals() {
    const auto contains = [](const std::string& text, const std::string& part) {
        return text.find(part) != std::string::npos;
    };
    // The settings.
    struct BadSetting {
        const char* name;
        const char* value;
        const char* words;
    };
    for (const BadSetting& bad : {BadSetting{"target_col", "", "choose the Time column"},
                                  BadSetting{"event_column", "", "choose the Event column"},
                                  BadSetting{"event_column", "time", "the Time and Event columns must differ"},
                                  BadSetting{"min_child_weight", "-1", "min_child_weight"},
                                  BadSetting{"min_child_weight", "heavy", "min_child_weight"}}) {
        auto params = TimedParams();
        params[bad.name] = bad.value;
        cyxwiz::GradientBoostingClassifierOperator op;
        std::string error;
        Check(!op.Configure(params, error), std::string("time to event refuses ") + bad.name + " = '" + bad.value + "'");
        Check(contains(error, bad.words), std::string("the refusal of ") + bad.name + " = '" + bad.value + "': " + error);
    }

    // The table: what `change` does to the rows (or the settings) ends in a
    // refusal that holds `words`.
    const auto refused = [&](const std::string& what, const std::function<void(std::vector<TimedRow>&)>& change,
                             bool marked, const std::map<std::string, std::string>& settings,
                             const std::vector<std::string>& words) {
        auto rows = TimedRows();
        change(rows);
        auto params = TimedParams();
        for (const auto& [name, value] : settings) params[name] = value;
        auto result = RunNumbers(params, TimedTable(rows, marked));
        Check(!result.ok(), "time to event refuses " + what);
        const std::string message = result.status().message();
        for (const auto& part : words) {
            Check(contains(message, part), "the refusal of " + what + " says '" + part + "': " + message);
        }
    };
    const auto nothing = [](std::vector<TimedRow>&) {};
    refused("a missing time column", nothing, false, {{"target_col", "days"}},
            {"the time column 'days' is not in the table"});
    refused("a missing event column", nothing, false, {{"event_column", "seen"}},
            {"the event column 'seen' is not in the table"});
    refused("an event that is not 0 or 1", [](std::vector<TimedRow>& rows) { rows[2].event = 2.0; }, true, {},
            {"the event column 'event' holds values other than 0 and 1", "in the Train rows"});
    refused("a time of 0", [](std::vector<TimedRow>& rows) { rows[2].time = 0.0; }, false, {},
            {"the time column 'time'", "not a number above 0"});
    refused("Train rows with no event",
            [](std::vector<TimedRow>& rows) {
                for (auto& row : rows) row.event = row.part == 0 ? 0.0 : 1.0;
            },
            true, {}, {"the event column 'event' holds no event (1) in the Train rows"});
    refused("the event as a feature", nothing, true, {{"feature_cols", "x,event"}},
            {"'event' is the time or the event, not a feature"});
    refused("a risk column the table has", nothing, true, {{"prediction_col", "z"}},
            {"the risk column 'z' is already in the table"});
}

// Min leaf weight: only time to event reads it, and a very small one may stop
// the fit in words but never gives a risk that is not a number.
void TestMinLeafWeight(const fs::path& dir) {
    // Numbers does not read it: a value time to event refuses is nothing to it.
    const auto numbers = RunNumbers(NumberParams(), NumberTable(true));
    auto weighted_params = NumberParams();
    weighted_params["min_child_weight"] = "-1";
    const auto weighted = RunNumbers(weighted_params, NumberTable(true));
    Check(numbers.ok() && weighted.ok() && NumberPredictions(*numbers) == NumberPredictions(*weighted),
          "numbers does not read Min leaf weight");

    // Time to event does: 1 is the default, and 1000 leaves no split, so every
    // row has the starting risk.
    const auto timed = TimedTable(TimedRows(), true);
    const auto standard = RunNumbers(TimedParams(), timed);
    auto one = TimedParams();
    one["min_child_weight"] = "1";
    const auto written = RunNumbers(one, timed);
    Check(standard.ok() && written.ok() && Risks(*standard) == Risks(*written), "Min leaf weight is 1 unless it is set");
    auto heavy = TimedParams();
    heavy["min_child_weight"] = "1000";
    const auto flat = RunNumbers(heavy, timed);
    Check(flat.ok(), "a large Min leaf weight: " + flat.status().ToString());
    for (const double risk : Risks(*flat)) Check(std::fabs(risk) < 1e-9, "no leaf holds a weight of 1000: every risk is 0");

    // One row alone at the far end of x has its event long before the others:
    // with Min leaf weight 0 and no L2 a leaf of that row alone has a second
    // derivative near 0 and a value near the number of rows.
    std::vector<TimedRow> alone = {{1000.0, 0.0, 0.5, 1.0, 0}};
    for (int i = 1; i < 40; ++i) {
        alone.push_back({static_cast<double>(i % 10), static_cast<double>((i * 3) % 7),
                         10.0 + static_cast<double>((i * 7) % 39), i % 3 == 0 ? 0.0 : 1.0, 0});
    }
    auto params = TimedParams();
    params["n_estimators"] = "50";
    params["max_depth"] = "3";
    const auto guarded = RunNumbers(params, TimedTable(alone, false));
    Check(guarded.ok(), "one early event alone, Min leaf weight 1: " + guarded.status().ToString());
    for (const double risk : Risks(*guarded)) Check(std::isfinite(risk), "one early event alone: every risk is a number");

    params["n_estimators"] = "200";
    params["learning_rate"] = "1";
    params["min_child_weight"] = "0";
    params["l2"] = "0";
    params["model_path"] = (dir / "alone.json").string();
    const auto loose = RunNumbers(params, TimedTable(alone, false));
    if (loose.ok()) {
        for (const double risk : Risks(*loose)) {
            Check(std::isfinite(risk), "one early event alone, Min leaf weight 0: every risk is a number");
        }
    } else {
        const std::string message = loose.status().message();
        Check(message.find("ran away in round") != std::string::npos &&
                  message.find("Min leaf weight") != std::string::npos,
              "one early event alone, Min leaf weight 0: the fit stops in words: " + message);
        Check(!fs::exists(dir / "alone.json"), "a fit that stopped saves no model");
    }
    std::cout << "one early event alone, Min leaf weight 0: "
              << (loose.ok() ? std::string("finite risks") : loose.status().message()) << "\n";

    // A learning rate no leaf value survives: the fit must stop, in the first
    // round, and save nothing.
    params["learning_rate"] = "1e308";
    params["model_path"] = (dir / "ran_away.json").string();
    const auto ran_away = RunNumbers(params, TimedTable(alone, false));
    Check(!ran_away.ok(), "scores that run away stop the fit");
    if (!ran_away.ok()) {
        const std::string message = ran_away.status().message();
        Check(message.find("the scores ran away in round 1 ") != std::string::npos &&
                  message.find("Min leaf weight") != std::string::npos &&
                  message.find("Learning rate") != std::string::npos,
              "scores that run away: the round and what to change: " + message);
    }
    Check(!fs::exists(dir / "ran_away.json"), "scores that run away: no model is saved");
}

} // namespace

int main() {
    TestNumericLabels();
    TestStringLabels();
    TestValidation();
    const fs::path dir = fs::temp_directory_path() / "cyxwiz_gradient_boosting_operator";
    fs::create_directories(dir);
    TestTrainRows(dir);
    TestNumbersOnSplitTable();
    TestNumbersOnUnmarkedTable();
    TestNumbersRefusals(dir);
    TestNumbersL2();
    TestRowShareByHand();
    TestColumnShareByHand();
    TestClassTreesShareTheirRows();
    TestNumbersShares();
    TestTimeToEventOnSplitTable(dir);
    TestTimeToEventOnUnmarkedTable();
    TestTimeToEventRefusals();
    TestMinLeafWeight(dir);
    fs::remove_all(dir);
    std::cout << "Gradient boosting operator passed\n";
    return 0;
}
