#pragma once

// The one rule for NaN in the Engine's SQL: training counts a NaN as a missing
// value, so filling, the IS EMPTY test, the profile and every count of missing
// values read it as one too. Left as a value it is worse than wrong: it sorts
// above every number, and DuckDB refuses a standard deviation or a correlation
// over it, which fails the whole query. Shared by the pipeline executor, the
// profiler, Data Studio's Explore tabs and the dashboards.
// Text only, no Arrow: the installer builds the dashboard model without it.

#include <string>

namespace cyxwiz {

// A FLOAT or DOUBLE value (a quoted column or an expression) with NaN read as
// NULL. DuckDB has isnan for these two types only.
inline std::string NanAsNullSql(const std::string& value) {
    return "(CASE WHEN isnan(" + value + ") THEN NULL ELSE " + value + " END)";
}

// For a query whose writer does not know the column's type. DuckDB knows
// typeof(column) when it plans the query and drops the test for every other
// type, so it costs nothing there.
//
// True where a quoted column holds NaN.
inline std::string IsNanSql(const std::string& quoted) {
    return "(typeof(" + quoted + ") IN ('FLOAT', 'DOUBLE') AND isnan(TRY_CAST(" + quoted + " AS DOUBLE)))";
}
// A quoted column with NaN read as NULL; its type stays as it is.
inline std::string AnyColumnNanAsNullSql(const std::string& quoted) {
    return "(CASE WHEN " + IsNanSql(quoted) + " THEN NULL ELSE " + quoted + " END)";
}

}  // namespace cyxwiz
