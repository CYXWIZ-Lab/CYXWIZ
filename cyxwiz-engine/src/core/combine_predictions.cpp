#include "combine_predictions.h"

#include "column_list.h"
#include "sql_identifier.h"

#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <locale>
#include <set>
#include <sstream>

namespace cyxwiz {

namespace {

std::string Trim(const std::string& text) {
    size_t begin = 0;
    size_t end = text.size();
    while (begin < end && std::isspace(static_cast<unsigned char>(text[begin]))) ++begin;
    while (end > begin && std::isspace(static_cast<unsigned char>(text[end - 1]))) --end;
    return text.substr(begin, end - begin);
}

// DuckDB matches names without regard to case.
std::string Lower(const std::string& text) {
    std::string lowered = text;
    for (char& c : lowered) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return lowered;
}

std::string Parameter(const std::map<std::string, std::string>& parameters, const char* key,
                      const std::string& fallback) {
    const auto it = parameters.find(key);
    return it != parameters.end() ? it->second : fallback;
}

// A weight as typed: a finite number, all of the text.
bool ParseWeight(const std::string& text, double& value) {
    const std::string trimmed = Trim(text);
    if (trimmed.empty()) return false;
    errno = 0;
    char* end = nullptr;
    value = std::strtod(trimmed.c_str(), &end);
    return end == trimmed.c_str() + trimmed.size() && errno != ERANGE && std::isfinite(value);
}

// A weight in the query: 17 significant digits, a point for the decimals
// whatever the locale.
std::string WeightLiteral(double value) {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::setprecision(17) << value;
    return out.str();
}

// A helper column name no input column (nor an earlier helper) has.
std::string FreeName(const std::string& base, std::set<std::string>& taken) {
    std::string name = base;
    for (int n = 1; taken.count(Lower(name)) > 0; ++n) name = base + "_" + std::to_string(n);
    taken.insert(Lower(name));
    return name;
}

const CombinePredictionsColumn* FindColumn(const std::vector<CombinePredictionsColumn>& columns,
                                           const std::string& name) {
    for (const auto& column : columns) {
        if (column.name == name) return &column;
    }
    return nullptr;
}

} // namespace

CombinePredictionsChoices ReadCombinePredictionsChoices(const std::map<std::string, std::string>& parameters) {
    CombinePredictionsChoices choices;
    choices.columns = ParseColumnList(Parameter(parameters, "columns", ""));
    choices.lower_is_sooner = ParseColumnList(Parameter(parameters, "lower_is_sooner", ""));
    // In any case, as the run's own check of the value reads it.
    choices.method = Lower(Trim(Parameter(parameters, "method", "")));
    if (choices.method.empty()) choices.method = "rank_average";
    choices.output_col = Trim(Parameter(parameters, "output_col", "combined"));
    return choices;
}

CombinePredictionsPlan PlanCombinePredictions(const std::map<std::string, std::string>& parameters,
                                              const std::vector<CombinePredictionsColumn>& table_columns,
                                              const std::string& input, const std::string& result) {
    CombinePredictionsPlan plan;
    const CombinePredictionsChoices choices = ReadCombinePredictionsChoices(parameters);

    // Combine by.
    const std::string& method = choices.method;
    if (method != "rank_average" && method != "mean") {
        plan.error = "Combine by: unknown method '" + method + "' (rank_average or mean)";
        return plan;
    }
    const bool ranks = method == "rank_average";

    // Prediction columns.
    const std::vector<std::string>& columns = choices.columns;
    if (columns.empty()) {
        plan.error = "Prediction columns is empty: name the columns to blend, comma-separated";
        return plan;
    }
    std::set<std::string> listed;
    for (const auto& name : columns) {
        const CombinePredictionsColumn* column = FindColumn(table_columns, name);
        if (column == nullptr) {
            plan.error = "Prediction columns: column '" + name + "' is not in the table";
            return plan;
        }
        if (!listed.insert(name).second) {
            plan.error = "Prediction columns: column '" + name + "' is listed twice";
            return plan;
        }
        if (!column->numeric) {
            plan.error = "Prediction columns: column '" + name + "' is not numeric";
            return plan;
        }
    }

    // Lower means sooner.
    std::set<std::string> turned;
    for (const auto& name : choices.lower_is_sooner) {
        if (listed.count(name) == 0) {
            plan.error = "Lower means sooner: '" + name + "' is not one of the prediction columns";
            return plan;
        }
        turned.insert(name);
    }

    // Weights.
    std::vector<double> weights(columns.size(), 1.0);
    const std::vector<std::string> weight_texts = ParseColumnList(Parameter(parameters, "weights", ""));
    if (!weight_texts.empty()) {
        if (weight_texts.size() != columns.size()) {
            plan.error = "Weights: " + std::to_string(weight_texts.size()) + " weights for " +
                         std::to_string(columns.size()) + " prediction columns; give one per column, or none";
            return plan;
        }
        for (size_t i = 0; i < weight_texts.size(); ++i) {
            if (!ParseWeight(weight_texts[i], weights[i])) {
                plan.error = "Weights: '" + weight_texts[i] + "' (for column '" + columns[i] + "') is not a number";
                return plan;
            }
            if (weights[i] < 0.0) {
                plan.error = "Weights: '" + weight_texts[i] + "' (for column '" + columns[i] + "') is below 0";
                return plan;
            }
        }
    }
    double weight_sum = 0.0;
    for (const double weight : weights) weight_sum += weight;
    if (!(weight_sum > 0.0)) {
        plan.error = "Weights: the weights sum to 0; give at least one column a weight above 0";
        return plan;
    }
    if (!std::isfinite(weight_sum)) {
        plan.error = "Weights: the weights are too large to add up; only their shares count, so use smaller numbers";
        return plan;
    }

    // Rank inside each (read only when ranking).
    const std::string group = Trim(Parameter(parameters, "group_col", ""));
    const CombinePredictionsColumn* group_column = nullptr;
    if (ranks && !group.empty()) {
        group_column = FindColumn(table_columns, group);
        if (group_column == nullptr) {
            plan.error = "Rank inside each: column '" + group + "' is not in the table";
            return plan;
        }
    }

    // Combined column.
    const std::string& output = choices.output_col;
    if (output.empty()) {
        plan.error = "Combined column is empty: name the column the blend is written to";
        return plan;
    }
    for (const auto& column : table_columns) {
        if (Lower(column.name) == Lower(output)) {
            plan.error = "Combined column: '" + output + "' is already a column of the table ('" + column.name +
                         "')";
            return plan;
        }
    }

    // The rows keep their order by DuckDB's rowid. A column of the table
    // with that name would be read in its place, and order the rows by its
    // values.
    for (const auto& column : table_columns) {
        if (Lower(column.name) == "rowid") {
            plan.error = "the table has a column named '" + column.name +
                         "', the name the step keeps the rows' order by: rename that column first";
            return plan;
        }
    }

    // Helper columns, named apart from every input column and the output.
    std::set<std::string> taken;
    for (const auto& column : table_columns) taken.insert(Lower(column.name));
    taken.insert(Lower(output));
    const std::string row = QuoteSqlIdentifier(FreeName("__cp_row", taken));
    const std::string group_helper = group_column ? QuoteSqlIdentifier(FreeName("__cp_g", taken)) : std::string();
    std::vector<std::string> values;
    for (size_t i = 0; i < columns.size(); ++i)
        values.push_back(QuoteSqlIdentifier(FreeName("__cp_v" + std::to_string(i), taken)));

    // The inner query: every input column, the row's place, the group value
    // (a NaN or an empty text read as no group, as the Row Filter's "is
    // empty" reads them) and each prediction as a DOUBLE with NaN read as
    // no value, turned round where lower means sooner. Adding
    // 0.0 makes a -0.0 (a turned-round 0, say) 0.0, so the two tie in the
    // ranks as they do in pandas; every other value is left as it is.
    std::string inner = "SELECT *, rowid AS " + row;
    std::string group_value;
    if (group_column) {
        const std::string quoted_group = QuoteSqlIdentifier(group);
        group_value = group_column->numeric ? "CASE WHEN isnan(CAST(" + quoted_group + " AS DOUBLE)) THEN NULL ELSE " +
                                                  quoted_group + " END"
                                            : "CASE WHEN CAST(" + quoted_group + " AS VARCHAR) = '' THEN NULL ELSE " +
                                                  quoted_group + " END";
        inner += ",\n    " + group_value + " AS " + group_helper;
    }
    for (size_t i = 0; i < columns.size(); ++i) {
        std::string value = "CAST(" + QuoteSqlIdentifier(columns[i]) + " AS DOUBLE)";
        if (turned.count(columns[i]) > 0) value = "-" + value;
        inner += ",\n    CASE WHEN isnan(" + value + ") THEN NULL ELSE " + value + " + 0.0 END AS " + values[i];
    }
    inner += "\n  FROM " + QuoteSqlIdentifier(input);

    // The blend: the weighted sum of the ranks (or of the values).
    const std::string partition = group_column ? "PARTITION BY " + group_helper : std::string();
    std::string blend;
    for (size_t i = 0; i < columns.size(); ++i) {
        const std::string& v = values[i];
        std::string term = v;
        if (ranks) {
            const std::string ties =
                group_column ? "PARTITION BY " + group_helper + ", " + v : "PARTITION BY " + v;
            const std::string ordered = partition.empty() ? "ORDER BY " + v + " ASC NULLS LAST"
                                                          : partition + " ORDER BY " + v + " ASC NULLS LAST";
            term = "(CASE WHEN " + v + " IS NULL THEN NULL ELSE (CAST(RANK() OVER (" + ordered +
                   ") AS DOUBLE) + (CAST(COUNT(*) OVER (" + ties + ") AS DOUBLE) - 1.0) / 2.0) / CAST(COUNT(" + v +
                   ") OVER (" + partition + ") AS DOUBLE) END)";
        }
        blend += (i == 0 ? "\n    " : "\n    + ") + WeightLiteral(weights[i] / weight_sum) + " * " + term;
    }
    // Different ranks can add up to the same score (2 x 3 + 4 = 2 x 4 + 2),
    // and the last bit of the two sums then puts one row before the other: a
    // C-index would count a tie as an order. So a rank average is rounded to
    // 12 decimal places, far below the step between two ranks (1 / rows). A
    // mean of values stays as it comes: their scale is the user's.
    if (ranks) blend = "\n    ROUND(" + blend + ",\n    12)";
    if (group_column) blend = "CASE WHEN " + group_helper + " IS NULL THEN NULL ELSE" + blend + "\n  END";
    // A mean can come out NaN (an infinite value against its opposite, or
    // under a weight of 0): no value, as a NaN going in. Ranks are finite.
    if (!ranks) blend = "CASE WHEN isnan(" + blend + ") THEN NULL ELSE" + blend + "\n  END";

    std::string excluded = row;
    if (group_column) excluded += ", " + group_helper;
    for (const auto& v : values) excluded += ", " + v;

    const std::string quoted_output = QuoteSqlIdentifier(output);
    plan.sql = "SELECT * EXCLUDE (" + excluded + "),\n  CAST(" + blend + " AS DOUBLE) AS " + quoted_output +
               "\nFROM (" + inner + ")\nORDER BY " + row;
    const std::string group_count = group_column ? "COUNT(DISTINCT " + group_value + ")" : "CAST(0 AS BIGINT)";
    plan.summary_sql = "SELECT COUNT(*) FILTER (WHERE " + quoted_output + " IS NULL) AS no_value, " + group_count +
                       " AS group_count FROM " + QuoteSqlIdentifier(result);
    plan.column_count = columns.size();
    plan.method_words = ranks ? "rank average" : "mean";
    plan.group_col = group_column ? group : std::string();
    plan.output_col = output;
    return plan;
}

} // namespace cyxwiz
