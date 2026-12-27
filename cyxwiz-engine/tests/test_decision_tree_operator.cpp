#include "../src/core/node_executors/decision_tree_operator.h"
#include "../src/core/split_partitioning.h"

#include <arrow/api.h>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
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
        FinishDoubleArray({0.0, 0.1, 0.9, 1.0}),
        FinishDoubleArray({4.0, 3.0, 2.0, 1.0}),
        FinishDoubleArray({0.0, 0.0, 1.0, 1.0}),
    });
}

std::shared_ptr<arrow::Table> MakeStringLabelTable() {
    auto schema = arrow::schema({
        arrow::field("x", arrow::float64()),
        arrow::field("z", arrow::float64()),
        arrow::field("label", arrow::utf8()),
    });
    return arrow::Table::Make(schema, {
        FinishDoubleArray({0.0, 0.1, 0.9, 1.0}),
        FinishDoubleArray({4.0, 3.0, 2.0, 1.0}),
        FinishStringArray({"low", "low", "high", "high"}),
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
    cyxwiz::DecisionTreeClassifierOperator op;
    std::string error;
    Check(op.Configure({
        {"target_col", "label"},
        {"feature_cols", "x,z"},
        {"prediction_col", "pred"},
        {"max_depth", "2"},
        {"criterion", "gini"},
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
    Check(ReadDoubleValue(output, "pred", 0) == 0.0,
          "first numeric prediction should match class 0");
    Check(ReadDoubleValue(output, "pred", 3) == 1.0,
          "last numeric prediction should match class 1");
    Check(progress_events.size() > 1,
          "DecisionTree should emit a memory preflight event");
    Check(progress_events[1].stage ==
              "DecisionTreeClassifier memory preflight",
          "DecisionTree should preflight after resolving features");
    Check(progress_events[1].memory_risk_level == "safe",
          "small DecisionTree fixture should report safe memory risk");
    Check(progress_events[1].estimated_memory_bytes >
              4ULL * 5ULL * static_cast<uint64_t>(sizeof(double)),
          "DecisionTree preflight should include matrix and model workspace");
}

void TestBlockedPreflightStopsBeforeFeatureRead() {
    cyxwiz::DecisionTreeClassifierOperator op;
    std::string error;
    Check(op.Configure({
        {"target_col", "label"},
        {"feature_cols", "x,z"},
    }, error), error);

    cyxwiz::MaterializationMemoryContext memory_context;
    memory_context.policy.hard_limit_bytes = 1;
    memory_context.snapshot_override = cyxwiz::MaterializationMemorySnapshot{
        1024, 1024, true};
    op.SetMaterializationMemoryContext(memory_context);

    std::vector<cyxwiz::PipelineOperatorProgress> progress_events;
    op.SetProgressCallback(
        [&](const cyxwiz::PipelineOperatorProgress& event) {
            progress_events.push_back(event);
        });

    const auto result = op.Apply(MakeNumericLabelTable());
    Check(!result.ok(),
          "DecisionTree should reject a request above the hard limit");
    Check(result.status().IsCapacityError(),
          "blocked DecisionTree should return CapacityError");
    Check(progress_events.size() == 2,
          "blocked DecisionTree should stop after resolve and preflight");
    Check(progress_events.back().status == "blocked",
          "blocked DecisionTree should expose blocked progress status");
    Check(progress_events.back().memory_risk_level == "blocked",
          "blocked DecisionTree should expose blocked memory risk");
    Check(progress_events.back().message.find("configured hard limit") !=
              std::string::npos,
          "blocked DecisionTree should explain its hard limit");
}

void TestStringLabels() {
    cyxwiz::DecisionTreeClassifierOperator op;
    std::string error;
    Check(op.Configure({
        {"target_col", "label"},
        {"feature_cols", "x,z"},
        {"prediction_col", "class_pred"},
        {"max_depth", "2"},
        {"criterion", "entropy"},
    }, error), error);

    auto result = op.Apply(MakeStringLabelTable());
    Check(result.ok(), result.status().ToString());
    auto output = result.ValueOrDie();
    Check(ReadStringValue(output, "class_pred", 0) == "low",
          "first string prediction should match low class");
    Check(ReadStringValue(output, "class_pred", 3) == "high",
          "last string prediction should match high class");
}

void TestValidation() {
    cyxwiz::DecisionTreeClassifierOperator op;
    std::string error;
    Check(!op.Configure({{"feature_cols", "x"}}, error),
          "missing target_col should fail configure");
    Check(error.find("target_col") != std::string::npos,
          "missing target_col error should name target_col");

    Check(!op.Configure({
        {"target_col", "label"},
        {"criterion", "gain_ratio"},
    }, error), "bad criterion should fail configure");
    Check(error.find("criterion") != std::string::npos,
          "bad criterion error should name criterion");
}

// A table a Data Split marked, in mixed order. The Train rows say x 0 is "a"
// and x 10 is "b" (any split between them, 5, fits them); three of the four
// Validation and Test rows disagree with that rule.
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

// After a Data Split the tree fits on the Train rows only and predicts every
// row in input order; the outcome line gives each part's accuracy.
void TestTrainRows(const fs::path& dir) {
    const auto fit = [](const std::shared_ptr<arrow::Table>& table,
                        const fs::path& model_path, std::string& outcome) {
        cyxwiz::DecisionTreeClassifierOperator op;
        std::string error;
        Check(op.Configure({{"target_col", "label"},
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
    const auto train_only = fit(PartTable(false, train), dir / "train.json", train_line);
    const auto all_rows = fit(PartTable(false, every), dir / "all.json", all_line);
    fit(PartTable(true, no_validation), dir / "no_validation.json", no_validation_line);

    Check(marked->num_rows() == 12 &&
              Predictions(marked) == std::vector<std::string>{"a", "a", "a", "a", "a", "a",
                                                              "b", "b", "b", "b", "b", "b"},
          "the Train rows' rule predicts every row, in input order");
    Check(ReadFile(dir / "marked.json") == ReadFile(dir / "train.json"),
          "the marked table's tree is the tree of the Train rows alone");
    Check(ReadFile(dir / "all.json") != ReadFile(dir / "marked.json"),
          "the marked table's tree is not the tree of every row");
    // Every row unmarked: x values of one class each, so the tree grows to
    // pure leaves and reproduces every label (row 1 is "b", where the Train
    // rows' tree says "a").
    Check(Predictions(all_rows) == std::vector<std::string>{"a", "b", "a", "b", "a", "a",
                                                            "b", "b", "b", "a", "b", "b"},
          "an unmarked table fits every row");

    // Train 8 of 8 right; validation x 2 "b" (predicted a) wrong, x 8 "b"
    // right; test x 3 "b" and x 7 "a" both wrong. One split: 3 nodes, depth 1.
    Check(marked_line == "Train accuracy 1.000 (8 rows)" + dot + "validation 0.500 (2 rows)" +
                             dot + "test 0.000 (2 rows)" + dot + "3 nodes, depth 1",
          "the outcome line gives each part's accuracy: " + marked_line);
    Check(train_line == "accuracy 1.000 (8 rows)" + dot + "3 nodes, depth 1",
          "an unmarked table gives one accuracy: " + train_line);
    Check(no_validation_line == "Train accuracy 1.000 (8 rows)" + dot + "test 0.000 (2 rows)" +
                                    dot + "3 nodes, depth 1",
          "a part with no rows is left out: " + no_validation_line);
    Check(all_line.rfind("accuracy 1.000 (12 rows)" + dot, 0) == 0,
          "every row unmarked is one part: " + all_line);
    Check(train_only->num_rows() == 8, "the Train rows alone predict their own rows");

    // A column the tree does not read (text here) changes nothing and stays
    // in the output: only the columns it reads are copied for the fit.
    {
        std::vector<std::string> notes(12, "n");
        auto with_note = PartTable(true, every)->AddColumn(
            0, arrow::field("note", arrow::utf8()),
            std::make_shared<arrow::ChunkedArray>(FinishStringArray(notes)));
        Check(with_note.ok(), "add a text column");
        std::string note_line;
        const auto noted = fit(*with_note, dir / "note.json", note_line);
        Check(note_line == marked_line && noted->schema()->GetFieldIndex("note") == 0 &&
                  ReadFile(dir / "note.json") == ReadFile(dir / "marked.json"),
              "a column the tree does not read changes nothing: " + note_line);
    }

    // Train rows of one class while Validation and Test hold the other: the
    // error says the one class is in the Train rows. An unmarked table of one
    // class is refused without those words.
    {
        const auto refusal = [&dir](const std::shared_ptr<arrow::Table>& table) {
            cyxwiz::DecisionTreeClassifierOperator op;
            std::string error;
            Check(op.Configure({{"target_col", "label"},
                                {"model_path", (dir / "one_class.json").string()}},
                               error),
                  error);
            const auto result = op.Apply(table);
            Check(!result.ok(), "a fit on one class is refused");
            return result.ok() ? std::string() : result.status().message();
        };
        const std::string in_train = refusal(PartTable(true, [](const PartRow& row) {
            return row.part != 0 || std::string(row.label) == "a";
        }));
        Check(in_train.find("at least two classes (in the Train rows)") != std::string::npos,
              "one class in the Train rows is refused in those words: " + in_train);
        const std::string plain = refusal(PartTable(false, [](const PartRow& row) {
            return std::string(row.label) == "a";
        }));
        Check(plain.find("at least two classes") != std::string::npos &&
                  plain.find("Train rows") == std::string::npos,
              "one class in an unmarked table is refused without naming the Train rows: " + plain);
    }
}

} // namespace

int main() {
    TestNumericLabels();
    TestBlockedPreflightStopsBeforeFeatureRead();
    TestStringLabels();
    TestValidation();
    const fs::path dir = fs::temp_directory_path() / "cyxwiz_decision_tree_operator";
    fs::create_directories(dir);
    TestTrainRows(dir);
    fs::remove_all(dir);
    std::cout << "Decision tree operator passed\n";
    return 0;
}
