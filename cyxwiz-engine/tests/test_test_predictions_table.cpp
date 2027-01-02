// BuildTestPredictionsTable (TOFIX140): the latest test run's per-sample
// results as a table for the ROC / PR nodes and panels - columns, binary
// "score" (positive class), multi-class "score_<class>" with duplicate-name
// fallback, and no score columns when the scores were not kept; (TOFIX157 B2)
// the row_id column and source metadata, and the regression table;
// (TOFIX178 1.5) each image's file after row_id.
#include "../src/core/test_predictions_table.h"
#include "../src/core/test_predictions_metrics.h"

#include <arrow/api.h>
#include <arrow/util/key_value_metadata.h>

#include <cmath>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

using cyxwiz::BuildTestPredictionsTable;

namespace {

int failures = 0;

void Check(bool condition, const std::string& message) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", message.c_str());
        ++failures;
    }
}

std::vector<std::string> Names(const std::shared_ptr<arrow::Table>& table) {
    std::vector<std::string> names;
    for (const auto& field : table->schema()->fields()) names.push_back(field->name());
    return names;
}

double DoubleAt(const std::shared_ptr<arrow::Table>& table, const std::string& column, int row) {
    const auto chunk = std::static_pointer_cast<arrow::DoubleArray>(table->GetColumnByName(column)->chunk(0));
    return chunk->Value(row);
}

void CheckPublishedRows() {
    const cyxwiz::TestPredictionsSource source{
        {9007199254740993LL, 7}, "images", 0.25, 1.5, true,
        {std::string(200, 'a') + ".jpg", "row-seven.png"}, (std::numeric_limits<uint64_t>::max)()};
    std::shared_ptr<arrow::Table> classifier, regression;
    {
        cyxwiz::TestingMetrics m;
        m.row_ids = source.row_ids;
        m.row_files = source.files;
        m.source_dataset = source.dataset;
        m.test_loss = 0.25f;
        m.total_time_seconds = 1.5f;
        m.partial = true;
        Check(!cyxwiz::PredictionsTableFromMetrics(m), "metadata alone cannot produce a classifier table");
        m.ground_truth = {1, 0};
        m.predictions = {1, 1};
        m.confidences = {1.0f, 0.75f};
        m.class_probabilities = {0, 1, 0.25f, 0.75f};
        m.probability_classes = 2;
        classifier = cyxwiz::PredictionsTableFromMetrics(m, source.model_serial);
        m.regression_mode = true;
        Check(!cyxwiz::PredictionsTableFromMetrics(m), "omitted regression rows must not export classifier data");
        m.regression_width = 2;
        m.regression_truth = {1, 2, 3, 4};
        m.regression_predictions = {1, 3, 5, 7};
        regression = cyxwiz::PredictionsTableFromMetrics(m, source.model_serial);
        m.row_ids[0] = 0;
        m.row_files[0][0] = 'x';
        m.source_dataset.clear();
    }
    // Published tables outlive the snapshot used by the GUI and must own all columns.
    const auto expected = BuildTestPredictionsTable({1, 0}, {1, 1}, {1.0f, 0.75f}, {0, 1, 0.25f, 0.75f}, 2, {}, source);
    const auto targets = cyxwiz::BuildRegressionPredictionsTable({1, 2, 3, 4}, {1, 3, 5, 7}, 2, source);
    Check(classifier && expected && classifier->Equals(*expected, true), "published classifier owns rows and metadata");
    Check(regression && targets && regression->Equals(*targets, true), "published regression owns rows and metadata");
    Check(regression && cyxwiz::TestPredictionsModelSerial(*regression) == source.model_serial,
          "the largest unsigned serial is preserved exactly");
    if (classifier) {
        for (const auto* bad : {"-1", "+42", " 42", "42junk", "18446744073709551616"}) {
            const auto metadata = arrow::key_value_metadata({cyxwiz::kTestPredictionsModelSerialKey}, {bad});
            Check(cyxwiz::TestPredictionsModelSerial(*classifier->ReplaceSchemaMetadata(metadata)) == 0,
                  "malformed model serial must not match a trained model");
        }
    }
}

}  // namespace

int main() {
    CheckPublishedRows();
    // Binary: score = P(class 1).
    const auto binary = BuildTestPredictionsTable({0, 1, 1}, {0, 1, 0}, {0.9f, 0.8f, 0.6f},
                                                  {0.9f, 0.1f, 0.2f, 0.8f, 0.6f, 0.4f}, 2, {"no", "yes"});
    Check(binary != nullptr, "binary table built");
    if (binary) {
        Check(binary->num_rows() == 3, "binary rows");
        Check(Names(binary) == std::vector<std::string>({"true_class", "predicted_class", "confidence", "score"}),
              "binary columns");
        Check(std::abs(DoubleAt(binary, "score", 1) - 0.8) < 1e-6, "binary score is the positive class");
    }

    // Multi-class: one score per class, named; a repeated name falls back to the index.
    const auto multi = BuildTestPredictionsTable({2, 0}, {2, 1}, {0.7f, 0.5f},
                                                 {0.1f, 0.2f, 0.7f, 0.3f, 0.5f, 0.2f}, 3, {"cat", "cat", "dog"});
    Check(multi != nullptr, "multi-class table built");
    if (multi) {
        Check(Names(multi) == std::vector<std::string>(
                                  {"true_class", "predicted_class", "confidence", "score_cat", "score_1", "score_dog"}),
              "multi-class columns");
        Check(std::abs(DoubleAt(multi, "score_dog", 0) - 0.7) < 1e-6, "multi-class score per class");
    }

    // The numeric fallback itself can already be a class name.
    const std::vector<float> probs{0.75f, 0.25f, 0.0f, 0.0f, 0.25f, 0.75f};
    const auto collision = BuildTestPredictionsTable({0, 2}, {0, 2}, {0.75f, 0.75f}, probs, 3, {"1", "1", "other"});
    cyxwiz::TestingMetrics recovered;
    std::string problem;
    Check(collision && collision->schema()->HasDistinctFieldNames() &&
              cyxwiz::MetricsFromPredictionsTable(*collision, recovered, problem) &&
              recovered.class_probabilities == probs, "duplicate numeric class names retain independent score columns");

    if (collision) {
        auto fields = collision->schema()->fields();
        fields[4] = fields[3];  // Legacy tables could contain two "score_1" fields.
        const auto legacy = arrow::Table::Make(arrow::schema(fields, collision->schema()->metadata()), collision->columns());
        Check(cyxwiz::MetricsFromPredictionsTable(*legacy, recovered, problem) && recovered.class_probabilities == probs,
              "legacy duplicate score fields are read by position");
        auto metadata = collision->schema()->metadata()->Copy();
        metadata->Append(cyxwiz::kTestPredictionsClassNamesJsonKey, R"(["a",2])");
        Check(!cyxwiz::MetricsFromPredictionsTable(*collision->ReplaceSchemaMetadata(metadata), recovered, problem) &&
                  problem.find("class_names_json") != std::string::npos && !recovered.is_complete,
              "malformed exact labels fail visibly");
    }

    // Scores not kept: the class columns only.
    const auto plain = BuildTestPredictionsTable({0, 1}, {0, 1}, {1.0f, 1.0f}, {}, 0, {});
    Check(plain != nullptr && plain->num_columns() == 3, "no score columns without scores");

    Check(plain && cyxwiz::MetricsFromPredictionsTable(*plain, recovered, problem) && std::isnan(recovered.test_loss),
          "a table without a measured loss does not claim zero loss");
    cyxwiz::TestPredictionsSource zero_loss;
    zero_loss.loss = 0.0;
    const auto exact = cyxwiz::BuildRegressionPredictionsTable({1}, {1}, 1, zero_loss);
    Check(exact && cyxwiz::MetricsFromPredictionsTable(*exact, recovered, problem) && recovered.test_loss == 0.0f,
          "a measured zero loss is preserved");
    zero_loss.loss = NAN;
    const auto unavailable = cyxwiz::BuildRegressionPredictionsTable({1}, {1}, 1, zero_loss);
    Check(unavailable && (!unavailable->schema()->metadata() ||
                          unavailable->schema()->metadata()->FindKey(cyxwiz::kTestPredictionsLossKey) < 0) &&
              cyxwiz::MetricsFromPredictionsTable(*unavailable, recovered, problem) && std::isnan(recovered.test_loss),
          "unavailable loss stays absent on save and reload");

    // Mismatched lengths are refused.
    Check(BuildTestPredictionsTable({0, 1}, {0}, {1.0f, 1.0f}, {}, 0, {}) == nullptr, "length mismatch refused");
    const auto partial = BuildTestPredictionsTable({0, 1}, {0, 1}, {1, 1}, {1, 0, 0, 1, 0}, 2, {});
    Check(partial && !partial->GetColumnByName("score"), "a trailing partial probability row is not a full matrix");

    // The rows of the tested table (TOFIX157 B2): row_id first, the table's
    // name in the schema metadata; row ids that do not match the rows are left out.
    const auto sourced = BuildTestPredictionsTable({0, 1}, {0, 1}, {1.0f, 1.0f}, {}, 0, {}, {{7, 2}, "iris"});
    Check(sourced && Names(sourced) == std::vector<std::string>({"row_id", "true_class", "predicted_class", "confidence"}),
          "row_id column first");
    if (sourced) {
        const auto ids = std::static_pointer_cast<arrow::Int64Array>(sourced->GetColumnByName("row_id")->chunk(0));
        Check(ids->Value(0) == 7 && ids->Value(1) == 2, "row ids kept in test order");
        const auto metadata = sourced->schema()->metadata();
        Check(metadata && metadata->FindKey(cyxwiz::kTestPredictionsSourceKey) >= 0 &&
                  metadata->value(metadata->FindKey(cyxwiz::kTestPredictionsSourceKey)) == "iris",
              "source dataset in the metadata");
    }
    const auto unsourced = BuildTestPredictionsTable({0, 1}, {0, 1}, {1.0f, 1.0f}, {}, 0, {}, {{7}, "iris"});
    {
        cyxwiz::TestPredictionsSource images{{4, 0}, "pets_index"};
        images.files = {"D:/pets/dog/4.jpg", "D:/pets/cat/0.jpg"};
        const auto named = BuildTestPredictionsTable({1, 0}, {1, 1}, {0.9f, 0.6f}, {}, 0, {"cat", "dog"}, images);
        Check(named && Names(named) == std::vector<std::string>(
                           {"row_id", "file", "true_class", "predicted_class", "confidence"}),
              "an image's file follows row_id");
        if (named) {
            const auto files = std::static_pointer_cast<arrow::StringArray>(named->GetColumnByName("file")->chunk(0));
            Check(files->GetString(1) == "D:/pets/cat/0.jpg", "files kept in test order");
        }
        images.files.pop_back();
        const auto short_files = BuildTestPredictionsTable({1, 0}, {1, 1}, {0.9f, 0.6f}, {}, 0, {}, images);
        Check(short_files && !short_files->GetColumnByName("file"), "a file per row or none");
    }
    Check(unsourced && unsourced->num_columns() == 3, "a row id per row or none");

    // The run's figures and class names in the metadata (TOFIX157), so a
    // kept table reads back whole.
    {
        cyxwiz::TestPredictionsSource run{{0, 1}, "iris"};
        run.loss = 0.25;
        run.seconds = 1.5;
        run.partial = true;
        const auto kept = BuildTestPredictionsTable({0, 1}, {0, 1}, {1.0f, 1.0f}, {}, 0, {"setosa", "virginica"}, run);
        const auto metadata = kept ? kept->schema()->metadata() : nullptr;
        const auto value = [&](const char* key) {
            const int at = metadata ? metadata->FindKey(key) : -1;
            return at >= 0 ? metadata->value(at) : std::string("(none)");
        };
        Check(value(cyxwiz::kTestPredictionsClassNamesKey) == "setosa\nvirginica", "class names, one per line");
        Check(std::abs(std::stod(value(cyxwiz::kTestPredictionsLossKey)) - 0.25) < 1e-9 &&
                  std::abs(std::stod(value(cyxwiz::kTestPredictionsSecondsKey)) - 1.5) < 1e-9,
              "loss and seconds");
        Check(value(cyxwiz::kTestPredictionsPartialKey) == "true", "a quick test is marked");
        Check(value(cyxwiz::kTestPredictionsSourceKey) == "iris", "the source stays");
        const auto bare = BuildTestPredictionsTable({0}, {0}, {1.0f}, {}, 0, {});
        Check(bare && !bare->schema()->metadata(), "nothing set: no metadata");
        // The tested model's serial (a decision boundary draws the rows of its own model's test).
        Check(cyxwiz::TestPredictionsModelSerial(*kept) == 0 && cyxwiz::TestPredictionsModelSerial(*bare) == 0,
              "no serial kept: 0");
        run.model_serial = 42;
        const auto serial = BuildTestPredictionsTable({0, 1}, {0, 1}, {1.0f, 1.0f}, {}, 0, {}, run);
        Check(serial && cyxwiz::TestPredictionsModelSerial(*serial) == 42, "the model serial reads back");
    }

    // Regression: one target, then two.
    const auto one = cyxwiz::BuildRegressionPredictionsTable({1.0f, 2.0f}, {1.5f, 1.0f}, 1, {{0, 1}, "houses"});
    Check(one && Names(one) == std::vector<std::string>({"row_id", "true_value", "predicted_value", "error"}),
          "regression columns");
    if (one) Check(std::abs(DoubleAt(one, "error", 1) + 1.0) < 1e-6, "error = predicted - true");
    const auto two = cyxwiz::BuildRegressionPredictionsTable({1, 2, 3, 4}, {1, 2, 3, 5}, 2);
    Check(two && Names(two) == std::vector<std::string>({"true_0", "predicted_0", "error_0", "true_1", "predicted_1",
                                                         "error_1"}),
          "two targets");
    if (two) Check(two->num_rows() == 2 && std::abs(DoubleAt(two, "error_1", 1) - 1.0) < 1e-6, "second target per row");
    Check(cyxwiz::BuildRegressionPredictionsTable({1, 2, 3}, {1, 2, 3}, 2) == nullptr, "values not a whole number of rows");

    // Preserve row identity even when adjacent IDs would round to the same double.
    const std::vector<int64_t> ids = {9007199254740992LL, 9007199254740993LL, (std::numeric_limits<int64_t>::max)()};
    const auto saved = cyxwiz::BuildRegressionPredictionsTable({1, 2, 3}, {2, 4, 5}, 1, {ids, "source"});
    cyxwiz::TestingMetrics read;
    std::string why;
    Check(saved && cyxwiz::MetricsFromPredictionsTable(*saved, read, why) && read.row_ids == ids,
          "prediction row IDs round-trip without a double conversion");

    auto values = [](std::initializer_list<double> numbers) {
        arrow::DoubleBuilder builder;
        for (double n : numbers)
            Check((std::isnan(n) ? builder.AppendNull() : builder.Append(n)).ok(), "append target");
        return builder.Finish().ValueOrDie();
    };
    auto chunks = [](arrow::ArrayVector arrays) { return std::make_shared<arrow::ChunkedArray>(std::move(arrays)); };
    const auto schema = arrow::schema({arrow::field("true_0", arrow::float64()),
                                       arrow::field("predicted_0", arrow::float64()),
                                       arrow::field("true_1", arrow::float64()),
                                       arrow::field("predicted_1", arrow::float64())});
    const auto varied = arrow::Table::Make(schema, {
        chunks({values({}), values({16777216}), values({3, 5})}),
        chunks({values({16777217, 5}), values({}), values({8})}),
        chunks({values({2, std::nan(""), 6})}),
        chunks({values({1}), values({0, 10})})});
    const bool loaded = cyxwiz::MetricsFromPredictionsTable(*varied, read, why);
    Check(loaded && read.regression_predictions == std::vector<float>({16777216, 1, 5, 0, 8, 10}) &&
              read.regression_truth.size() == 6 && std::isnan(read.regression_truth[3]) &&
              read.regression_truth[4] == 5 && read.total_target_values == 6,
          "mixed chunk boundaries, empty chunks, nulls and row-major target order");
    Check(loaded && std::abs(read.test_mae - 2.2f) < 1e-6f &&
              std::abs(read.test_rmse - std::sqrt(31.0 / 5.0)) < 1e-6,
          "accumulate errors before float conversion and omit missing pairs");

    const auto missing = cyxwiz::BuildRegressionPredictionsTable(
        {1}, {std::numeric_limits<float>::quiet_NaN()}, 1);
    Check(!cyxwiz::MetricsFromPredictionsTable(*missing, read, why) && !read.is_complete &&
              why == "no row has both a true and a predicted value",
          "a saved regression with no measurements cannot report zero MAE");
    const auto negative = cyxwiz::BuildRegressionPredictionsTable({1, 2}, {1, 2}, 1, {{0, -2}, "ids"});
    Check(cyxwiz::MetricsFromPredictionsTable(*negative, read, why) && read.row_ids.empty(),
          "negative optional source IDs are discarded as a group");

    arrow::UInt64Builder wide;
    Check(wide.AppendValues({0, 1, uint64_t{1} << 63}).ok(), "build unsigned source IDs");
    const auto with_ids = varied->AddColumn(0, arrow::field("row_id", arrow::uint64()),
                                          chunks({wide.Finish().ValueOrDie()}));
    Check(with_ids.ok() && cyxwiz::MetricsFromPredictionsTable(**with_ids, read, why) && read.row_ids.empty(),
          "unrepresentable optional row IDs are discarded as a group");

    arrow::DoubleBuilder labels;
    for (int i = 0; i < 21; ++i) Check(labels.Append(i).ok(), "build numeric labels");
    const auto distinct = labels.Finish().ValueOrDie();
    const auto guesses = arrow::Table::Make(
        arrow::schema({arrow::field("actual", arrow::float64()), arrow::field("prediction", arrow::float64())}),
        arrow::ArrayVector{distinct, distinct});
    Check(!cyxwiz::GuessPredictionColumns(*guesses->Slice(0, 20)).numbers &&
              cyxwiz::GuessPredictionColumns(*guesses).numbers,
          "infer regression only above twenty distinct whole labels");

    if (failures) {
        std::fprintf(stderr, "%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("test predictions table: columns, scores and refusals as expected. OK\n");
    return 0;
}
