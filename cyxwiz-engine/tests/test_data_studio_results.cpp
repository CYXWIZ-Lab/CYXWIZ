// Data Studio > Results' model (TOFIX157 B2): a test's errors joined back to
// the data by row, for a classifier and a regression. Generation previews are
// tested with their presentation model (test_training_generation_preview).
// The run's own figures read back from its table are checked in
// test_training_executor_arrow_parquet (one calculation, TOFIX157).

#include "../src/core/data_studio_results.h"
#include "../src/core/test_predictions_table.h"

#include <arrow/api.h>
#include <arrow/util/key_value_metadata.h>

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <nlohmann/json.hpp>
#include <string>

using namespace cyxwiz::studio;
namespace fs = std::filesystem;

namespace {
void Check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        std::exit(1);
    }
}
}  // namespace

int main() {
    // A test without its rows: they cannot be joined back.
    Check(!RowErrorsFromPredictions(cyxwiz::BuildTestPredictionsTable({0, 1}, {0, 0}, {0.9f, 0.8f}, {}, 0, {})).ok,
          "no row_id: the rows are not known");
    Check(!RowErrorsFromPredictions(nullptr).ok, "no table");

    // A kept table read back through a Data Input can have narrower integers.
    {
        arrow::UInt8Builder t8, p8;
        arrow::Int32Builder ids;
        (void)t8.AppendValues(std::vector<uint8_t>{0, 1, 1});
        (void)p8.AppendValues(std::vector<uint8_t>{0, 0, 1});
        (void)ids.AppendValues(std::vector<int32_t>{4, 9, 2});
        std::shared_ptr<arrow::Array> ta, pa, ia;
        (void)t8.Finish(&ta);
        (void)p8.Finish(&pa);
        (void)ids.Finish(&ia);
        const auto narrow = arrow::Table::Make(
            arrow::schema({arrow::field("row_id", arrow::int32()), arrow::field("true_class", arrow::uint8()),
                           arrow::field("predicted_class", arrow::uint8())},
                          arrow::key_value_metadata({cyxwiz::kTestPredictionsSourceKey}, {"blobs"})),
            {ia, ta, pa});
        const auto errors = RowErrorsFromPredictions(narrow);
        Check(errors.ok && errors.row_ids == std::vector<int64_t>({4, 9, 2}) &&
                  errors.errors == std::vector<double>({0, 1, 0}),
              "narrow integer columns: " + errors.error);
    }

    // The same test with its rows recorded (TOFIX157 B2): errors joined back to
    // the tested table's columns, read in two pieces like a file's row groups.
    {
        const cyxwiz::TestPredictionsSource source{{10, 3, 7, 0, 5, 8}, "cities"};
        const auto table = cyxwiz::BuildTestPredictionsTable({0, 0, 1, 1, 2, 2}, {0, 1, 1, 1, 2, 0},
                                                             {0.9f, 0.8f, 0.7f, 0.6f, 0.95f, 0.99f}, {}, 0, {}, source);
        const auto errors = RowErrorsFromPredictions(table);
        Check(errors.ok && errors.classifier && errors.source_dataset == "cities", "row errors: " + errors.error);
        Check(errors.errors == std::vector<double>({0, 1, 0, 0, 0, 1}), "a classifier's error is 1 when wrong");

        // The tested table: city A/B/C by row % 3, age = row * 10.
        const auto piece = [](int first, int count, bool numbers) {
            std::shared_ptr<arrow::Array> a;
            if (numbers) {
                arrow::Int64Builder b;
                for (int i = first; i < first + count; ++i) (void)b.Append(i * 10);
                (void)b.Finish(&a);
            } else {
                arrow::StringBuilder b;
                for (int i = first; i < first + count; ++i) (void)b.Append(i % 3 == 0 ? "A" : i % 3 == 1 ? "B" : "C");
                (void)b.Finish(&a);
            }
            return std::make_shared<arrow::ChunkedArray>(arrow::ArrayVector{a});
        };
        std::string why;
        cyxwiz::studio::GatheredColumn city;
        cyxwiz::studio::ColumnGatherer by_city(errors.row_ids);
        Check(by_city.Add(piece(0, 6, false), why) && !by_city.Complete() &&
                  by_city.Add(piece(6, 6, false), why) && by_city.Complete() &&
                  by_city.Finish(city, why),
              "gather city: " + why);
        Check(!city.numeric && city.labels == std::vector<std::string>({"B", "A", "B", "A", "C", "C"}), "city per test row");
        ColumnGatherer sorted({1, 1, 3});
        GatheredColumn repeated;
        Check(sorted.Add(piece(0, 6, true), why) && sorted.Complete() && sorted.Finish(repeated, why) &&
                  repeated.numbers == std::vector<double>({10, 10, 30}), "sorted duplicates finish in the first group");
        ColumnGatherer descending({7, 3, 3, 0});
        Check(descending.Add(piece(0, 6, true), why) && !descending.Complete() &&
                  descending.Add(piece(6, 6, true), why) && descending.Finish(repeated, why) &&
                  repeated.numbers == std::vector<double>({70, 30, 30, 0}), "descending duplicates keep their output slots");
        const auto by_value = SliceErrors(city, errors.errors);
        Check(!by_value.binned && by_value.slices.size() == 3 && std::abs(by_value.overall - 2.0 / 6.0) < 1e-9, "three cities");
        Check(by_value.slices[0].value == "A" && std::abs(by_value.slices[0].error - 0.5) < 1e-9 && by_value.slices[0].rows == 2 &&
                  by_value.slices[2].value == "B" && by_value.slices[2].error == 0.0,
              "highest error first");

        cyxwiz::studio::GatheredColumn age;
        cyxwiz::studio::ColumnGatherer by_age(errors.row_ids);
        Check(by_age.Add(piece(0, 6, true), why) && by_age.Add(piece(6, 6, true), why) && by_age.Finish(age, why),
              "gather age: " + why);
        const auto ranges = SliceErrors(age, errors.errors, 3, 2);
        Check(ranges.binned && ranges.slices.size() == 2, "six ages in two ranges");
        Check(ranges.slices.size() == 2 && ranges.slices[0].value == "0 to 50" && ranges.slices[1].value == "70 to 100" &&
                  std::abs(ranges.slices[0].error - 1.0 / 3.0) < 1e-9,
              "ranges of equal rows");

        cyxwiz::studio::GatheredColumn short_table;
        cyxwiz::studio::ColumnGatherer past_end(errors.row_ids);
        Check(past_end.Add(piece(0, 6, false), why) && !past_end.Finish(short_table, why) &&
                  why.find("changed since the test") != std::string::npos,
              "a table shorter than the test's rows is refused");
    }

    // An integer ID column is written exactly: a double holds integers only up
    // to 2^53, and above 9e15 its shortest text is in scientific notation.
    {
        arrow::Int64Builder ids;
        (void)ids.AppendValues({1234567890123456789LL, -9007199254740993LL, 42});
        (void)ids.AppendNull();
        arrow::UInt64Builder big;
        (void)big.AppendValues({18446744073709551615ULL, 0, 7, 9007199254740993ULL});
        std::shared_ptr<arrow::Array> id_array, big_array;
        (void)ids.Finish(&id_array);
        (void)big.Finish(&big_array);
        std::string why;
        cyxwiz::studio::GatheredColumn gathered, gathered_big;
        cyxwiz::studio::ColumnGatherer by_id({3, 0, 1, 2}, true), by_big({0, 3}, true), by_value({0, 2});
        Check(by_id.Add(std::make_shared<arrow::ChunkedArray>(arrow::ArrayVector{id_array}), why) &&
                  by_id.Finish(gathered, why),
              "gather int64 IDs: " + why);
        Check(gathered.integer && cyxwiz::studio::GatheredTexts(gathered) ==
                                      std::vector<std::string>({"", "1234567890123456789", "-9007199254740993", "42"}),
              "int64 IDs exactly, a missing one empty");
        Check(by_big.Add(std::make_shared<arrow::ChunkedArray>(arrow::ArrayVector{big_array}), why) &&
                  by_big.Finish(gathered_big, why) &&
                  cyxwiz::studio::GatheredTexts(gathered_big) ==
                      std::vector<std::string>({"18446744073709551615", "9007199254740993"}),
              "uint64 IDs exactly: " + why);
        // Slicing by value reads the numbers only: no digit strings kept.
        cyxwiz::studio::GatheredColumn numbers_only;
        Check(by_value.Add(std::make_shared<arrow::ChunkedArray>(arrow::ArrayVector{id_array}), why) &&
                  by_value.Finish(numbers_only, why) && !numbers_only.integer && numbers_only.labels.empty() &&
                  numbers_only.numbers.size() == 2,
              "without exact integers, numbers only: " + why);
    }

    // A regression test.
    {
        const auto table = cyxwiz::BuildRegressionPredictionsTable({1, 2, 3}, {1.5f, 2, 1}, 1, {{4, 5, 6}, "houses"});
        const auto errors = RowErrorsFromPredictions(table);
        Check(errors.ok && !errors.classifier && errors.source_dataset == "houses" &&
                  errors.row_ids == std::vector<int64_t>({4, 5, 6}) && std::abs(errors.errors[2] - 2.0) < 1e-6,
              "regression row errors are |error|");
    }

    // A missing target is not a perfect prediction. Exclude a row with no
    // measurements from both the group and overall denominator.
    {
        const float missing = std::numeric_limits<float>::quiet_NaN();
        const auto table = cyxwiz::BuildRegressionPredictionsTable(
            {0, 0, 0, 0, 0, 0}, {missing, 6, 2, 4, missing, missing}, 2, {{0, 1, 2}, "houses"});
        const auto errors = RowErrorsFromPredictions(table);
        Check(errors.ok && errors.errors.size() == 3 && errors.errors[0] == 6 && errors.errors[1] == 3 &&
                  std::isnan(errors.errors[2]), "average only the available targets per row");
        GatheredColumn city;
        city.valid = {1, 1, 1};
        city.labels = {"A", "A", "B"};
        const auto grouped = SliceErrors(city, errors.errors);
        Check(grouped.measured_rows == 2 && grouped.overall == 4.5 && grouped.slices.size() == 1 &&
                  grouped.slices.front().rows == 2 &&
                  grouped.slices.front().error == 4.5, "missing rows cannot dilute the mean or form a zero-error group");
        Check(!RowErrorsFromPredictions(table->Slice(2)).ok, "no measured target must be reported");
        Check(!RowErrorsFromPredictions(table->SelectColumns({0, 1, 2}).ValueOrDie()).ok,
              "a table without errors cannot report a perfect regression");
    }

    {
        const int64_t large = 9007199254740993LL;
        const auto table = cyxwiz::BuildTestPredictionsTable({1, 0}, {1, 1}, {1, 1}, {}, 0, {}, {{large, 7}, "ids"});
        const auto errors = RowErrorsFromPredictions(table);
        Check(errors.ok && errors.row_ids == std::vector<int64_t>({large, 7}), "row IDs retain all 64 bits");
        arrow::DoubleBuilder ids;
        Check(ids.AppendValues({1.5, 2.0}).ok(), "fractional row fixture");
        const auto invalid = table->SetColumn(0, arrow::field("row_id", arrow::float64()),
            std::make_shared<arrow::ChunkedArray>(ids.Finish().ValueOrDie())).ValueOrDie();
        Check(!RowErrorsFromPredictions(invalid).ok, "a fractional ID cannot silently select another row");
        Check(!RowErrorsFromPredictions(cyxwiz::BuildTestPredictionsTable(
                  {1}, {0}, {1}, {}, 0, {}, {{-1}, "ids"})).ok, "negative row IDs are invalid");
    }

    std::cout << "test_data_studio_results: all checks passed\n";
    return 0;
}
