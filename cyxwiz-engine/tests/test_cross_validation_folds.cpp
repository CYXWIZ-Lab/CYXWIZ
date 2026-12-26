// The fold plan of a cross-validation (TOFIX272 272.1,
// core/cross_validation_folds.h) and the pipeline run's marks made with it:
//  - every row used is held out exactly once per repeat;
//  - the graph's test rows (the shared split rule's partition 2, as the
//    pipeline run marks them) are in no part;
//  - each stratum's share of a fold is within one row of its share of the
//    rows used;
//  - the validation part is within one row of the asked share;
//  - the same seed gives the same plan, each repeat another;
//  - given folds are kept, and bad settings are refused in words;
//  - a split stratified by an event column with missing events is made,
//    each part keeping its share of events and of missing rows, and a
//    missing label is refused naming its column;
//  - a pipeline run with a fold leaves the test rows out and marks the rest
//    as the plan says, and its steps learn from the fold's training rows.
#include "oracle/oracle_test.h"
#include "../src/core/arrow_dataset.h"
#include "../src/core/cross_validation_folds.h"
#include "../src/core/data_registry.h"
#include "../src/core/pipeline_executor.h"
#include "../src/core/pipeline_type_names.h"
#include "../src/core/split_partitioning.h"
#include "../src/core/training_split_policy.h"

#include <arrow/api.h>
#include <arrow/compute/api.h>
#include <arrow/io/file.h>
#include <nlohmann/json.hpp>
#include <parquet/arrow/writer.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <map>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

int g_failures = 0;

void Check(bool condition, const std::string& what) {
    std::cout << (condition ? "  ok   " : "  FAIL ") << what << "\n";
    if (!condition) ++g_failures;
}

// 3 strata of 70, 50 and 23 rows (uneven, so the remainders matter).
std::vector<int> Strata() {
    std::vector<int> s;
    for (int i = 0; i < 143; ++i) s.push_back(i < 70 ? 0 : i < 120 ? 1 : 2);
    // Interleave them so the row order does not follow the stratum.
    std::vector<int> mixed(s.size());
    for (size_t i = 0; i < s.size(); ++i) mixed[(i * 37) % s.size()] = s[i];
    return mixed;
}

// The graph's test rows: the shared split rule's partition 2.
std::vector<char> TestRows(const std::vector<int>& strata, float test) {
    std::vector<uint32_t> classes(strata.begin(), strata.end());
    const auto parts = cyxwiz::AssignSplitPartitions(strata.size(), classes, 0.85f - test, 0.15f, test, true, 9);
    std::vector<char> out(parts.size(), 0);
    for (size_t i = 0; i < parts.size(); ++i) out[i] = parts[i] == 2 ? 1 : 0;
    return out;
}

}  // namespace

int main() {
    if (!cyxwiz::test::BeginOracleTest("test_cross_validation_folds")) return 1;
    const std::vector<int> strata = Strata();
    const std::vector<char> out = TestRows(strata, 0.15f);
    const size_t n = strata.size();
    size_t pool = 0;
    std::map<int, size_t> pool_per_stratum;
    for (size_t i = 0; i < n; ++i)
        if (!out[i]) {
            ++pool;
            ++pool_per_stratum[strata[i]];
        }

    std::cout << "five folds, two repeats, stratified, a validation part of 15%\n";
    {
        cyxwiz::FoldPlanSettings settings;
        settings.folds = 5;
        settings.repeats = 2;
        settings.seed = 17;
        settings.validation_share = 0.15;
        std::vector<std::vector<int>> repeats;
        for (int r = 0; r < settings.repeats; ++r) {
            std::string error;
            const auto fold_of_row = cyxwiz::FoldOfRows(out, strata, settings, r, error);
            Check(error.empty() && fold_of_row.size() == n, "repeat " + std::to_string(r + 1) + " planned" + (error.empty() ? "" : ": " + error));
            if (fold_of_row.size() != n) continue;
            repeats.push_back(fold_of_row);
            std::vector<int> held(n, 0);
            bool test_out = true, shares = true, validation = true;
            for (int k = 0; k < settings.folds; ++k) {
                const auto marks = cyxwiz::FoldMarks(fold_of_row, strata, settings, r, k);
                std::map<int, size_t> held_per_stratum;
                size_t training = 0, validating = 0;
                for (size_t i = 0; i < n; ++i) {
                    if (out[i]) test_out = test_out && marks[i] == cyxwiz::kFoldOut;
                    else test_out = test_out && marks[i] != cyxwiz::kFoldOut;
                    if (marks[i] == cyxwiz::kFoldHeldOut) {
                        ++held[i];
                        ++held_per_stratum[strata[i]];
                    }
                    if (marks[i] == cyxwiz::kFoldTrain || marks[i] == cyxwiz::kFoldValidation) ++training;
                    if (marks[i] == cyxwiz::kFoldValidation) ++validating;
                }
                for (const auto& [s, count] : pool_per_stratum) {
                    const double want = static_cast<double>(count) / settings.folds;
                    shares = shares && std::abs(static_cast<double>(held_per_stratum[s]) - want) <= 1.0;
                }
                validation = validation && std::abs(static_cast<double>(validating) - 0.15 * static_cast<double>(training)) <= 1.0;
            }
            bool once = true;
            for (size_t i = 0; i < n; ++i) once = once && held[i] == (out[i] ? 0 : 1);
            Check(once, "repeat " + std::to_string(r + 1) + ": every row used is held out exactly once (" + std::to_string(pool) + " rows)");
            Check(test_out, "repeat " + std::to_string(r + 1) + ": the graph's test rows are in no part, every other row in one");
            Check(shares, "repeat " + std::to_string(r + 1) + ": each stratum's share of a fold within one row of its share of the rows used");
            Check(validation, "repeat " + std::to_string(r + 1) + ": the validation part within one row of 15% of the fold's training rows");
        }
        std::string error;
        Check(repeats.size() == 2 && repeats[0] != repeats[1], "the two repeats draw other folds");
        Check(!repeats.empty() && cyxwiz::FoldOfRows(out, strata, settings, 0, error) == repeats[0], "the same seed gives the same plan");
        cyxwiz::FoldPlanSettings other = settings;
        other.seed = 18;
        Check(!repeats.empty() && cyxwiz::FoldOfRows(out, strata, other, 0, error) != repeats[0], "another seed gives another plan");
    }

    std::cout << "unstratified folds, no validation part\n";
    {
        cyxwiz::FoldPlanSettings settings;
        settings.folds = 4;
        std::string error;
        const auto fold_of_row = cyxwiz::FoldOfRows(out, {}, settings, 0, error);
        std::vector<size_t> sizes(4, 0);
        for (const int f : fold_of_row)
            if (f >= 0) ++sizes[static_cast<size_t>(f)];
        Check(error.empty() && *std::max_element(sizes.begin(), sizes.end()) - *std::min_element(sizes.begin(), sizes.end()) <= 1,
              "four folds within one row of each other");
        const auto marks = cyxwiz::FoldMarks(fold_of_row, {}, settings, 0, 2);
        Check(std::none_of(marks.begin(), marks.end(), [](int8_t m) { return m == cyxwiz::kFoldValidation; }),
              "no validation part when its share is 0");
    }

    std::cout << "given folds and refusals\n";
    {
        cyxwiz::FoldPlanSettings settings;
        settings.folds = 3;
        for (size_t i = 0; i < pool; ++i) settings.given_folds.push_back(static_cast<int>(i % 3) + 1);
        std::string error;
        const auto fold_of_row = cyxwiz::FoldOfRows(out, strata, settings, 0, error);
        bool kept = error.empty();
        size_t p = 0;
        for (size_t i = 0; kept && i < n; ++i)
            if (!out[i]) kept = fold_of_row[i] == static_cast<int>(p++ % 3);
        Check(kept, "given folds kept, in row order of the rows used");
        cyxwiz::FoldPlanSettings bad = settings;
        bad.repeats = 2;
        bool refused = cyxwiz::FoldOfRows(out, strata, bad, 0, error).empty() && error.find("cannot be repeated") != std::string::npos;
        Check(refused, "given folds with repeats refused: " + error);
        bad = settings;
        bad.given_folds.pop_back();
        refused = cyxwiz::FoldOfRows(out, strata, bad, 0, error).empty() && error.find("given folds name") != std::string::npos;
        Check(refused, "given folds of the wrong length refused: " + error);
        bad = settings;
        bad.given_folds[0] = 4;
        refused = cyxwiz::FoldOfRows(out, strata, bad, 0, error).empty() && error.find("not 1 to 3") != std::string::npos;
        Check(refused, "a given fold out of range refused: " + error);
        cyxwiz::FoldPlanSettings one;
        one.folds = 1;
        refused = cyxwiz::FoldOfRows(out, strata, one, 0, error).empty() && error.find("2 to 20") != std::string::npos;
        Check(refused, "one fold refused: " + error);
        cyxwiz::FoldPlanSettings many;
        many.folds = 20;
        refused = cyxwiz::FoldOfRows(std::vector<char>(30, 0), {}, many, 0, error).empty() && error.find("too few") != std::string::npos;
        Check(refused, "too few rows refused: " + error);
    }

    std::cout << "strata from a column\n";
    {
        arrow::StringBuilder text;
        arrow::Int64Builder numbers;
        for (const char* v : {"b", "10", "a", "b"}) (void)text.Append(v);
        (void)text.AppendNull();
        for (const int64_t v : {7, -2, 7, 30}) (void)numbers.Append(v);
        (void)numbers.AppendNull();
        std::shared_ptr<arrow::Array> t, m;
        (void)text.Finish(&t);
        (void)numbers.Finish(&m);
        const auto table = arrow::Table::Make(arrow::schema({arrow::field("t", arrow::utf8()), arrow::field("n", arrow::int64())}), {t, m});
        const auto by_text = cyxwiz::StrataOfColumn(table, "t");
        const auto by_number = cyxwiz::StrataOfColumn(table, "n");
        Check(by_text.ok() && *by_text == std::vector<int>({2, 0, 1, 2, -1}), "text classes in class-name order, a missing value -1");
        Check(by_number.ok() && *by_number == std::vector<int>({1, 0, 1, 2, -1}), "numbers by value, a missing value -1");
        Check(!cyxwiz::StrataOfColumn(table, "none").ok(), "a missing column refused");
    }

    std::cout << "a split stratified by an event column with missing values\n";
    {
        // A missing event (empty, or NaN) is a class of its own, as in the
        // folds' strata: the split is made and each part keeps its share of
        // events, of non-events and of missing rows (each within one row). A
        // missing label is still refused, naming its column.
        arrow::DoubleBuilder event, label;
        const size_t rows = 200;
        for (size_t i = 0; i < rows; ++i) {
            if (i % 10 == 3) (void)event.AppendNull();
            else if (i % 10 == 7) (void)event.Append(NAN);
            else (void)event.Append(i % 3 == 0 ? 1.0 : 0.0);
            (void)(i == 11 ? label.AppendNull() : label.Append(static_cast<double>(i % 2)));
        }
        std::shared_ptr<arrow::Array> event_array, label_array;
        (void)event.Finish(&event_array);
        (void)label.Finish(&label_array);
        const auto table = arrow::Table::Make(
            arrow::schema({arrow::field("event", arrow::float64()), arrow::field("label", arrow::float64())}),
            {event_array, label_array});
        cyxwiz::SplitPartitionOptions split;
        split.label_column = "label";
        split.train_split = 0.7f;
        split.val_split = 0.15f;
        split.test_split = 0.15f;
        split.stratified = true;
        split.stratify_column = "event";
        const auto marked = cyxwiz::AddSplitPartitionColumn(table, split);
        Check(marked.ok(), std::string("a missing event does not stop a split stratified by the event column") +
                               (marked.ok() ? "" : ": " + marked.status().message()));
        if (marked.ok()) {
            const auto parts = cyxwiz::PartitionValues(*marked);
            const double share[3] = {0.7, 0.15, 0.15};
            std::map<int, std::array<int, 3>> per_class;  // 1 event, 0 none, -1 missing
            std::map<int, int> class_rows;
            for (size_t i = 0; i < rows && i < parts.size(); ++i) {
                const int cls = i % 10 == 3 || i % 10 == 7 ? -1 : i % 3 == 0 ? 1 : 0;
                ++per_class[cls][static_cast<size_t>(parts[i])];
                ++class_rows[cls];
            }
            bool kept = parts.size() == rows && per_class.size() == 3;
            std::string counts;
            for (const auto& [cls, in_part] : per_class) {
                for (size_t p = 0; p < 3; ++p)
                    kept = kept && std::abs(in_part[p] - class_rows[cls] * share[p]) <= 1.0;
                counts += " " + std::to_string(cls) + ":" + std::to_string(in_part[0]) + "/" + std::to_string(in_part[1]) +
                          "/" + std::to_string(in_part[2]);
            }
            Check(kept, "each part keeps its share of events, non-events and missing events:" + counts);
        }
        split.stratify_column.clear();
        const auto refused = cyxwiz::AddSplitPartitionColumn(table, split);
        Check(!refused.ok() && refused.status().message().find("'label'") != std::string::npos,
              "a missing label is still refused, naming its column: " + refused.status().message());
    }

    std::cout << "a pipeline run with a fold\n";
    {
        const fs::path work = fs::temp_directory_path() / "cyxwiz_cross_validation_folds";
        std::error_code ec;
        fs::remove_all(work, ec);
        fs::create_directories(work);
        arrow::Int64Builder id, y;
        arrow::DoubleBuilder x;
        for (size_t i = 0; i < n; ++i) {
            (void)id.Append(static_cast<int64_t>(i));
            (void)y.Append(strata[i]);
            (void)x.Append(static_cast<double>((i * 7919) % 101) / 10.0 + strata[i]);
        }
        std::shared_ptr<arrow::Array> ia, ya, xa;
        (void)id.Finish(&ia);
        (void)y.Finish(&ya);
        (void)x.Finish(&xa);
        const auto source = arrow::Table::Make(
            arrow::schema({arrow::field("id", arrow::int64()), arrow::field("x", arrow::float64()), arrow::field("y", arrow::int64())}),
            {ia, xa, ya});
        const fs::path file = work / "rows.parquet";
        auto stream = arrow::io::FileOutputStream::Open(file.string());
        Check(stream.ok() && parquet::arrow::WriteTable(*source, arrow::default_memory_pool(), *stream, 1000).ok() && (*stream)->Close().ok(),
              "rows written");

        cyxwiz::TrainingSplitPolicy policy;
        policy.label_column = "y";
        policy.train = 0.7f;
        policy.val = 0.15f;
        policy.test = 0.15f;
        policy.seed = 9;
        policy.stratified = true;
        cyxwiz::TrainingSplitFold fold;
        fold.folds = 4;
        fold.fold = 1;
        fold.seed = 5;
        fold.stratify_column = "y";
        fold.validation_share = 0.2;
        policy.fold = fold;
        const auto round_trip = cyxwiz::TrainingSplitPolicyFromJson({{"training_split", cyxwiz::TrainingSplitPolicyJson(policy)}});
        Check(round_trip && round_trip->fold && round_trip->fold->fold == 1 && round_trip->fold->folds == 4 &&
                  round_trip->fold->stratify_column == "y" && std::abs(round_trip->fold->validation_share - 0.2) < 1e-12,
              "the fold block round trips through the pipeline JSON");

        nlohmann::json pipeline = {
            {"nodes",
             {{{"id", 1}, {"type", cyxwiz::PipelineTypeName(gui::NodeType::DataInput)}, {"name", "Rows"},
               {"parameters", {{"file_path", file.string()}, {"file_type", "parquet"}, {"dataset_name", "fold_rows"}, {"label_column", "y"}}}},
              {{"id", 2}, {"type", cyxwiz::PipelineTypeName(gui::NodeType::StandardScaler)}, {"name", "Scaler"},
               {"parameters", {{"columns", "x"}, {"label_col", "y"}}}}}},
            {"links", {{{"start_node", 1}, {"end_node", 2}, {"start_pin_index", 0}, {"end_pin_index", 0}}}},
            {"training_split", cyxwiz::TrainingSplitPolicyJson(policy)}};
        cyxwiz::PipelineExecutor executor;
        executor.SetArtifactRoot((work / "artifacts").string());
        executor.SetExportRoot((work / "exports").string());
        const bool ran = executor.ExecutePipeline(pipeline.dump());
        Check(ran, "the run with a fold ran" + (ran ? "" : ": " + executor.GetLastError()));
        const auto result = executor.NodeResults().find(2);
        const auto dataset = result == executor.NodeResults().end() ? nullptr
                                                                    : cyxwiz::DataRegistry::Instance().GetArrowDataset(result->second);
        const auto marked = dataset ? dataset->GetArrowTable() : nullptr;
        Check(marked != nullptr, "the scaler's result is a table");
        if (marked) {
            // The plan on the source rows: the split's test rows out, folds by y.
            auto split = cyxwiz::AddSplitPartitionColumn(
                source, cyxwiz::SplitPartitionOptions{"y", 0.7f, 0.15f, 0.15f, true, 9, true, "test", false});
            const auto split_parts = cyxwiz::PartitionValues(*split);
            std::vector<char> test_rows(n, 0);
            for (size_t i = 0; i < n; ++i) test_rows[i] = split_parts[i] == 2 ? 1 : 0;
            cyxwiz::FoldPlanSettings settings;
            settings.folds = 4;
            settings.seed = 5;
            settings.validation_share = 0.2;
            std::string error;
            const auto strata_y = *cyxwiz::StrataOfColumn(source, "y");
            const auto marks = cyxwiz::FoldMarks(cyxwiz::FoldOfRows(test_rows, strata_y, settings, 0, error), strata_y, settings, 0, 1);
            const auto parts = cyxwiz::PartitionValues(marked);
            const auto ids = marked->GetColumnByName("id");
            std::vector<int64_t> id_values;
            for (const auto& chunk : ids->chunks())
                for (int64_t i = 0; i < chunk->length(); ++i) id_values.push_back(std::static_pointer_cast<arrow::Int64Array>(chunk)->Value(i));
            size_t kept = 0;
            for (size_t i = 0; i < n; ++i) kept += marks[i] != cyxwiz::kFoldOut ? 1 : 0;
            bool same = id_values.size() == kept && parts.size() == kept;
            for (size_t i = 0; same && i < id_values.size(); ++i)
                same = marks[static_cast<size_t>(id_values[i])] == parts[i] && !test_rows[static_cast<size_t>(id_values[i])];
            Check(same, "the run leaves the split's test rows out (" + std::to_string(n - kept) + ") and marks the rest as the plan does");
            // The scaler learned from the rows marked 0 only (population mean).
            double sum = 0.0;
            size_t count = 0;
            for (size_t i = 0; i < n; ++i)
                if (marks[i] == cyxwiz::kFoldTrain) {
                    sum += static_cast<double>((i * 7919) % 101) / 10.0 + strata[i];
                    ++count;
                }
            const double mean = sum / static_cast<double>(count);
            // The scaler may hand back float32 on a device: read it as doubles.
            std::vector<double> scaled;
            if (auto cast = arrow::compute::Cast(marked->GetColumnByName("x"), arrow::float64()); cast.ok())
                for (const auto& chunk : cast->chunked_array()->chunks())
                    for (int64_t i = 0; i < chunk->length(); ++i)
                        scaled.push_back(std::static_pointer_cast<arrow::DoubleArray>(chunk)->Value(i));
            double scaled_train = 0.0;
            for (size_t i = 0; i < scaled.size() && i < parts.size(); ++i)
                if (parts[i] == cyxwiz::kFoldTrain) scaled_train += scaled[i];
            double scaled_all = 0.0;
            for (const double v : scaled) scaled_all += v;
            Check(scaled.size() == parts.size() && std::abs(scaled_train / static_cast<double>(count)) < 1e-4 &&
                      std::abs(scaled_all / static_cast<double>(scaled.size())) > 1e-3 && std::isfinite(mean),
                  "the scaler learned from the fold's training rows only (their scaled mean " +
                      std::to_string(scaled_train / static_cast<double>(count)) + ", every row's " +
                      std::to_string(scaled_all / static_cast<double>(std::max<size_t>(1, scaled.size()))) + ")");
        }
        executor.ReleaseAll();
        fs::remove_all(work, ec);
    }

    std::cout << "a run that keeps its files under its roots\n";
    {
        const fs::path work = fs::temp_directory_path() / "cyxwiz_cross_validation_folds_writes";
        std::error_code ec;
        fs::remove_all(work, ec);
        fs::create_directories(work);
        arrow::DoubleBuilder x, time;
        arrow::Int64Builder event;
        for (int i = 0; i < 120; ++i) {
            (void)x.Append(static_cast<double>((i * 31) % 23) / 5.0);
            (void)time.Append(1.0 + (i * 7) % 17);
            (void)event.Append(i % 3 != 0 ? 1 : 0);
        }
        std::shared_ptr<arrow::Array> xa, ta, ea;
        (void)x.Finish(&xa);
        (void)time.Finish(&ta);
        (void)event.Finish(&ea);
        const auto rows = arrow::Table::Make(arrow::schema({arrow::field("x", arrow::float64()), arrow::field("time", arrow::float64()),
                                                            arrow::field("event", arrow::int64())}),
                                             {xa, ta, ea});
        const fs::path file = work / "rows.parquet";
        auto stream = arrow::io::FileOutputStream::Open(file.string());
        Check(stream.ok() && parquet::arrow::WriteTable(*rows, arrow::default_memory_pool(), *stream, 1000).ok() && (*stream)->Close().ok(),
              "rows written");
        const fs::path named_model = work / "named" / "model.cyxclassic.json";
        const fs::path named_export = work / "named" / "rows.csv";
        const fs::path roots = work / "scratch";
        nlohmann::json pipeline = {
            {"nodes",
             {{{"id", 1}, {"type", cyxwiz::PipelineTypeName(gui::NodeType::DataInput)}, {"name", "Rows"},
               {"parameters", {{"file_path", file.string()}}}},
              {{"id", 2}, {"type", cyxwiz::PipelineTypeName(gui::NodeType::CoxModel)}, {"name", "Cox"},
               {"parameters", {{"target_col", "time"}, {"event_column", "event"}, {"feature_cols", "x"},
                               {"model_path", named_model.string()}}}},
              {{"id", 3}, {"type", cyxwiz::PipelineTypeName(gui::NodeType::ExportCSV)}, {"name", "Export"},
               {"parameters", {{"file_path", named_export.string()}}}}}},
            {"links",
             {{{"start_node", 1}, {"end_node", 2}, {"start_pin_index", 0}, {"end_pin_index", 0}},
              {{"start_node", 2}, {"end_node", 3}, {"start_pin_index", 0}, {"end_pin_index", 0}}}}};
        cyxwiz::PipelineExecutor executor;
        executor.SetArtifactRoot((roots / "artifacts").string());
        executor.SetExportRoot((roots / "exports").string());
        executor.KeepWritesUnderRoots(true);
        const bool ran = executor.ExecutePipeline(pipeline.dump());
        Check(ran, "the run ran" + (ran ? "" : ": " + executor.GetLastError()));
        size_t under_roots = 0;
        for (auto it = fs::recursive_directory_iterator(roots, ec); !ec && it != fs::recursive_directory_iterator(); it.increment(ec))
            if (it->is_regular_file(ec)) ++under_roots;
        Check(!fs::exists(named_model, ec) && !fs::exists(named_export, ec) && !fs::exists(work / "named", ec),
              "the model and export paths the steps name are not written");
        Check(under_roots >= 2, "the model and the export are written under the run's roots (" + std::to_string(under_roots) + " files)");
        executor.ReleaseAll();
        fs::remove_all(work, ec);
    }

    std::cout << (g_failures == 0 ? "cross-validation folds: OK\n" : "cross-validation folds: FAILED\n");
    return g_failures == 0 ? 0 : 1;
}
