#pragma once

// A test run as its per-row table and back (TOFIX157). A finished test
// publishes the table as "test_predictions"; Keep as node saves a copy to a
// file. Data Studio > Results > Test and the Test Evaluation
// node read a table back into the TestingMetrics a run produces, so one
// calculation (FinishClassifierMetrics; MAE / RMSE here) gives every view its
// numbers.

#include "test_executor.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace arrow {
class Table;
}

namespace cyxwiz {

// The run's per-row table (test_predictions_table.h): a classifier's or a
// regression's (a metric-learning test's 1-NN classes too); nullptr when the
// run kept no rows (a language model, or too many values to keep).
// `model_serial`: the tested model's ActiveModelInfo::serial (0: not kept).
std::shared_ptr<arrow::Table> PredictionsTableFromMetrics(const TestingMetrics& m, uint64_t model_serial = 0);

// The run back from its table: rows, row ids, source dataset, class names,
// loss, time and quick-test flag from the metadata, then the classifier's
// confusion matrix, per-class figures, averages and curves, or the regression's
// MAE / RMSE. False with `error` when the table is not a test's.
bool MetricsFromPredictionsTable(const arrow::Table& table, TestingMetrics& out, std::string& error);

// Any table read as a test (TOFIX129 D4, Results > Test > A table...): a
// true column and a predicted column, and for curves the scores. Classes: the
// labels (text or numbers) of both columns, sorted as the label encoder sorts
// them; `scores` is one column per class in that order, or one column for
// two classes (the score of `positive`, the second class when empty).
// Numbers (regression): true and predicted values. Rows missing a true or
// predicted value are left out (counted in `left_out`). Classifiers share
// FinishClassifierMetrics with the saved-table reader. Regression rounds
// to Float32 before computing errors. Both retain source row numbers.
struct PredictionColumns {
    std::string truth;
    std::string predicted;
    std::vector<std::string> scores;
    std::string positive;
    bool numbers = false;
    std::string dataset;
    // The rows scored; empty: every row. The classes are numbered over the
    // whole table either way, so a class none of these rows holds still counts
    // in the averages over classes (a cross-validation fold's held-out rows).
    std::vector<int64_t> rows;
};
bool MetricsFromColumns(const arrow::Table& table, const PredictionColumns& columns, TestingMetrics& out,
                        int64_t& left_out, std::string& error);

// A first guess at the columns (by name: true / actual / label / target, and
// predicted / prediction; score_<class> per class, or score / probability),
// with `numbers` set when both columns hold numbers with more than 20
// distinct values or fractions.
PredictionColumns GuessPredictionColumns(const arrow::Table& table);

// Match the prefix as in automatic detection. Keep the label's case intact.
bool IsClassScoreColumn(const std::string& name);

}  // namespace cyxwiz
