#pragma once

// Test Results exports (TOFIX129 B5 E-3): what Results > Test shows,
// written as CSV or JSON. The caller passes the results it shows, so an export
// never writes an older or cleared run.

#include "dataset_contract.h"
#include "test_executor.h"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace cyxwiz {

// Zero-based source IDs are non-negative. The last signed ID needs an
// unsigned result when displayed or exported as a one-based row number.
inline uint64_t DatasetRowNumber(int64_t id) { return static_cast<uint64_t>(id) + 1; }

// Overview, per-class metrics (with found / false alarms / missed), the
// confusion matrix with class names, and each prediction.
bool WriteTestResultsCsv(const TestingMetrics& results, const std::string& path, std::string* error = nullptr);

// Everything the CSV has, plus pair / retrieval metrics and the ROC and
// precision-recall curves.
bool WriteTestResultsJson(const TestingMetrics& results, const std::string& path, std::string* error = nullptr);

// ---- Per-row predictions with an ID (TOFIX269 269.4) ------------------------
// One line per test row: the tested table's ID column, then the model's
// prediction, for any model ("<id>,prediction", the shape a scoring site or
// another tool reads).

// What a row's prediction is: a time-to-event model's risk (its log risk,
// higher = the event sooner) or a regression's value (Value), a classifier's
// class, or its class probabilities.
enum class RowPrediction { Value, Class, Probability };

// The choices this test has, in that order: Value for a time-to-event model or
// a regression; Class, and Probability, for a classifier.
std::vector<RowPrediction> RowPredictionChoices(const TestingMetrics& results);
// "Risk", "Value", "Class", "Probability".
const char* RowPredictionLabel(const TestingMetrics& results, RowPrediction kind);

// The test rows the prediction covers (0 when they were not kept).
size_t RowPredictionRows(const TestingMetrics& results, RowPrediction kind);

// Why the test's rows cannot be written this way, in words; empty when they
// can (rows kept, each with its dataset row).
std::string RowPredictionsProblem(const TestingMetrics& results, RowPrediction kind);

// The ID column to start with for the tested `table`: the one picked for an
// earlier test of that same table (`picked`: table -> column, "": the dataset
// row) while the table has it, else the column the user gave the ID role
// (`user_roles`), else the first named like an ID ("id", "*_id", "* id"), else
// none ("").
std::string DefaultRowIdColumn(const std::vector<std::string>& columns,
                               const std::map<std::string, ColumnRole>& user_roles,
                               const std::string& table = {},
                               const std::map<std::string, std::string>& picked = {});

// The CSV text: the header "<id_column>,prediction" (several values a row:
// prediction_1 ..; a classifier's probabilities: one column per class, by
// name, and one "prediction" column, P(class 1), for two classes), then one
// line per test row, `ids` holding each row's ID in row_ids order. At most
// `max_rows` rows (0: every row). Empty when RowPredictionsProblem is not, or
// `ids` does not hold one ID per row (a preview, max_rows > 0: at least one
// per shown row, so a preview needs only its rows' IDs).
std::string RowPredictionsCsv(const TestingMetrics& results, RowPrediction kind, const std::string& id_column,
                              const std::vector<std::string>& ids, size_t max_rows = 0);
// Refuses, in words, IDs that are missing (empty): a line with no ID cannot be
// matched to its row. MissingRowIds counts them, and MissingRowIdsProblem is
// the refusal ("" when every row has an ID).
bool WriteRowPredictionsCsv(const TestingMetrics& results, RowPrediction kind, const std::string& id_column,
                            const std::vector<std::string>& ids, const std::string& path, std::string* error = nullptr);
size_t MissingRowIds(const std::vector<std::string>& ids);
std::string MissingRowIdsProblem(const std::vector<std::string>& ids, const std::string& id_column);
// The refusal for `missing` rows already counted ("" for none).
std::string MissingRowIdsText(size_t missing, const std::string& id_column);

}  // namespace cyxwiz
