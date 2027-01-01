#include "test_rows_table.h"

#include "data_registry.h"
#include "test_predictions_metrics.h"

#include <arrow/api.h>
#include <arrow/compute/api.h>

#include <algorithm>

namespace cyxwiz {

namespace {

// Those rows of a test of numbers alone, so a large test's table is not built
// for a few of them.
TestingMetrics RegressionRows(const TestingMetrics& m, std::span<const int> rows) {
    TestingMetrics few;
    few.regression_mode = true;
    few.source_dataset = m.source_dataset;
    few.test_loss = m.test_loss;
    few.test_mae = m.test_mae;
    few.total_time_seconds = m.total_time_seconds;
    few.partial = m.partial;
    few.regression_width = m.regression_width;
    const size_t all = m.row_errors.size(), width = static_cast<size_t>(std::max(m.regression_width, 0));
    const bool values = width > 0 && m.regression_truth.size() == all * width && m.regression_predictions.size() == all * width;
    for (const int row : rows) {
        const auto at = static_cast<size_t>(row);
        few.row_errors.push_back(m.row_errors[at]);
        if (m.row_ids.size() == all) few.row_ids.push_back(m.row_ids[at]);
        if (m.row_files.size() == all) few.row_files.push_back(m.row_files[at]);
        if (!values) continue;
        const auto from = static_cast<std::ptrdiff_t>(at * width), to = from + static_cast<std::ptrdiff_t>(width);
        few.regression_truth.insert(few.regression_truth.end(), m.regression_truth.begin() + from, m.regression_truth.begin() + to);
        few.regression_predictions.insert(few.regression_predictions.end(), m.regression_predictions.begin() + from, m.regression_predictions.begin() + to);
    }
    return few;
}

}  // namespace

std::shared_ptr<arrow::Table> TestRowsTable(const TestingMetrics& m, std::span<const int> rows, std::string& error) {
    if (m.regression_mode && !m.row_errors.empty()) return PredictionsTableFromMetrics(RegressionRows(m, rows));
    const std::shared_ptr<arrow::Table> table = PredictionsTableFromMetrics(m);
    if (!table) return nullptr;
    arrow::Int64Builder indices;
    std::shared_ptr<arrow::Array> take;
    arrow::Status status = indices.Reserve(static_cast<int64_t>(rows.size()));
    for (const int row : rows)
        if (status.ok()) status = indices.Append(row);
    if (status.ok()) status = indices.Finish(&take);
    auto taken = status.ok() ? arrow::compute::Take(table, take) : arrow::Result<arrow::Datum>(status);
    if (taken.ok()) return taken->table();
    error = taken.status().ToString();
    return nullptr;
}

std::string SaveTestRows(const TestingMetrics& m, std::span<const int> rows, const std::string& name) {
    std::string error;
    const std::shared_ptr<arrow::Table> table = TestRowsTable(m, rows, error);
    if (!table) return error.empty() ? "This run kept no rows to save." : "Could not take the rows: " + error;
    DataRegistry::Instance().RegisterArrowTable(table, name);
    return {};
}

}  // namespace cyxwiz
