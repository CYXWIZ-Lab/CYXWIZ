#pragma once

#include <string>

namespace cyxwiz {

// A column or table name as a DuckDB identifier: in double quotes, a double
// quote inside it doubled. Shared by the pipeline executor and the SQL
// builders that must not depend on it (combine_predictions.h).
inline std::string QuoteSqlIdentifier(const std::string& identifier) {
    std::string quoted = "\"";
    for (char c : identifier) {
        if (c == '"') {
            quoted += "\"\"";
        } else {
            quoted += c;
        }
    }
    quoted += '"';
    return quoted;
}

} // namespace cyxwiz
