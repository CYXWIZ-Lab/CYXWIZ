#pragma once

// The Row Filter's condition (filter_condition.h) as a DuckDB expression over
// the columns it names: what a pipeline run filters a table with, and what
// keeps recordings and pictures out of training (media_row_filter.h).

#include "filter_condition.h"

#include <memory>
#include <string>
#include <vector>

namespace arrow {
class Schema;
}

namespace cyxwiz {

// False with `error` ("FilterRows: column 'x' not found") when the condition
// cannot be read or does not suit the columns. `tokens`: what it was read as.
bool FilterConditionSql(const arrow::Schema& schema, const std::string& condition, std::string& expression,
                        std::string& error, std::vector<FilterConditionToken>* tokens = nullptr);

}  // namespace cyxwiz
