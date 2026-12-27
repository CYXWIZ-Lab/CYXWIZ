#include "../src/core/node_executors/gradient_boosting_operator.h"
#include "../src/core/split_partitioning.h"

#include <arrow/api.h>

#include <cstdlib>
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
}

} // namespace

int main() {
    TestNumericLabels();
    TestStringLabels();
    TestValidation();
    const fs::path dir = fs::temp_directory_path() / "cyxwiz_gradient_boosting_operator";
    fs::create_directories(dir);
    TestTrainRows(dir);
    fs::remove_all(dir);
    std::cout << "Gradient boosting operator passed\n";
    return 0;
}
