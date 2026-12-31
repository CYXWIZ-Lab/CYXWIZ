#pragma once

// The Combine Predictions step (TOFIX274 274.4a): several prediction columns
// an earlier model step added (risks, scores) blended into one new column.
//
//   rank_average  each column's rank, ties averaged, divided by the count of
//                 rows with a value (pandas rank(pct=True)); with a group
//                 column the ranks are taken inside each group value; then
//                 the weighted mean of the ranks, rounded to 12 decimal
//                 places so that rows whose ranks add up to the same score
//                 tie (TOFIX274 274.4b).
//   mean          the weighted mean of the columns as they are; the group
//                 column is not used.
//
// A column listed in Lower means sooner is turned round (negated) first, so
// in the blend a higher value always means the event sooner. Weights are
// scaled to sum to 1. A row has no blend when one of its prediction columns
// has no value (NULL or NaN) or, ranking inside groups, its group has none
// (NULL, NaN or an empty text).
//
// This is the pure part: the parameters are checked against the table's
// columns and the SQL is written here, with no Arrow, no DuckDB and no GUI,
// so the pipeline run and a code export build the same query.

#include <cstddef>
#include <map>
#include <string>
#include <vector>

namespace cyxwiz {

// What the node's parameters say, before any table is there: the plan reads it,
// and so does the rule for the answer a cross-validation scores
// (fitted_model_step.h).
struct CombinePredictionsChoices {
    std::vector<std::string> columns;          // the prediction columns to blend
    std::vector<std::string> lower_is_sooner;  // of those, the ones turned round first
    std::string method;                        // lower case; "rank_average" when the node says nothing
    std::string output_col;                    // "combined" when the node has none; empty when cleared
};
CombinePredictionsChoices ReadCombinePredictionsChoices(const std::map<std::string, std::string>& parameters);

// One column of the step's input table.
struct CombinePredictionsColumn {
    std::string name;
    bool numeric = false;
};

struct CombinePredictionsPlan {
    // Empty when the plan holds a query; else the refusal in words, naming
    // the field and the column.
    std::string error;
    // The query over the input table: every input column in its order, the
    // blend (DOUBLE) last, the rows in their input order.
    std::string sql;
    // A one-row query over the step's result: "no_value" = the rows without
    // a blend, "group_count" = the group values with rows (0 without groups).
    std::string summary_sql;
    // What the outcome line needs.
    size_t column_count = 0;
    std::string method_words;  // "rank average" or "mean"
    std::string group_col;     // empty without ranking inside groups
    std::string output_col;
};

// The plan for `parameters` (the node's: columns, lower_is_sooner, weights,
// group_col, method, output_col) over a table with these columns. `input`
// names the table in the query; `result` names the step's result in
// summary_sql.
CombinePredictionsPlan PlanCombinePredictions(const std::map<std::string, std::string>& parameters,
                                              const std::vector<CombinePredictionsColumn>& table_columns,
                                              const std::string& input, const std::string& result);

} // namespace cyxwiz
