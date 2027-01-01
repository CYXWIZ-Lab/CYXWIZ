#pragma once

#include "named_inputs.h"

#include <cctype>
#include <map>
#include <string>
#include <vector>

namespace cyxwiz {

// SQL step contract (TOFIX101 packages C and C2), shared by the executor, the
// node editor (input pins) and Preparation Recipe validation. It needs no
// DuckDB, so the editor and recipe code read it too.
inline constexpr const char* kSqlContractParameter = "sql_contract_version";
inline constexpr const char* kSqlContractVersion = "1";
inline constexpr const char* kSqlQueryParameter = "query";
inline constexpr const char* kSqlInputAliasParameter = "input_alias";
inline constexpr const char* kSqlInputAliasesParameter = "input_aliases";
inline constexpr const char* kSqlDefaultInputAlias = "input";
inline constexpr size_t kSqlMaxInputs = 8;

// Why this alias cannot name an input table, or empty when it can.
inline std::string SqlInputAliasRejection(const std::string& alias) {
    if (alias.empty()) return "an input has no name";
    if (!(std::isalpha(static_cast<unsigned char>(alias[0])) || alias[0] == '_'))
        return "the input name '" + alias + "' must start with a letter or underscore";
    for (const unsigned char c : alias)
        if (!(std::isalnum(c) || c == '_'))
            return "the input name '" + alias + "' may only contain letters, digits and underscores";
    return {};
}

// The step's inputs as the SQL Query node declares them.
inline constexpr NamedInputsDefinition kSqlNamedInputs{
    .list_parameter = kSqlInputAliasesParameter,
    .single_parameter = kSqlInputAliasParameter,
    .default_name = kSqlDefaultInputAlias,
    .new_name_prefix = "input",
    .min_count = 1,
    .max_count = kSqlMaxInputs,
    .pin_type = ::gui::PinType::Dataset,
    .pin_description = "Table named '{name}' inside the query",
    .removed_reason = "the query of '{node}' no longer reads table '{name}'",
    .hint = "The name is the table name inside the query. Each input gets its own pin.",
    .full_advice = "Join some of them in a step before this one.",
    .name_problem = &SqlInputAliasRejection,
};

// The SQL step's input tables, in input-pin order. `input_aliases` (a
// comma-separated list such as "chapters, manifest") wins when set; otherwise
// the single `input_alias` (default "input"). Surrounding blanks are trimmed
// and empty entries dropped; validity of each name is checked where the query
// runs (SqlInputAliasRejection), so a typo is reported rather than hidden.
inline std::vector<std::string> SqlStepInputAliases(const std::map<std::string, std::string>& params) {
    return NamedInputNames(params, kSqlNamedInputs);
}

}  // namespace cyxwiz
