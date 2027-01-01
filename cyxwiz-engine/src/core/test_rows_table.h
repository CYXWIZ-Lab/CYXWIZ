#pragma once

// Some rows of a test as a session table (Results > Test > Errors): a
// classifier's wrong rows, or the rows whose error is above a limit.

#include "test_executor.h"

#include <memory>
#include <span>
#include <string>

namespace arrow {
class Table;
}

namespace cyxwiz {

// The rows `rows` of the test's table (PredictionsTableFromMetrics), in that
// order. Null when the test kept no rows, or with `error` when it fails.
std::shared_ptr<arrow::Table> TestRowsTable(const TestingMetrics& m, std::span<const int> rows, std::string& error);

// Registers them as the session table `name`. Empty, or why it could not.
std::string SaveTestRows(const TestingMetrics& m, std::span<const int> rows, const std::string& name);

}  // namespace cyxwiz
