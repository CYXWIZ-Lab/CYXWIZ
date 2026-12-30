#include "pipeline_executor.h"
#include "graph_label_column.h"
#include "user_folders.h"
#include "column_list.h"
#include "combine_predictions.h"
#include "sql_identifier.h"
#include "fitted_state_link.h"
#include "cross_validation_folds.h"
#include "fitted_state_path.h"
#include "dataset_lineage.h"
#include "sha256_digest.h"
#include "hashing_output_stream.h"
#include <cyxwiz/device.h>
#include <cyxwiz/model_evaluation.h>
#include <cyxwiz/portable_regex.h>
#include <cyxwiz/utilities.h>
#include "project_data_path.h"
#include "sql_transform.h"
#include "filter_condition.h"
#include "archive_text_source.h"
#include "plain_text_source.h"
#include "html_document_text.h"
#include "error_codes.h"
#include "data_registry.h"
#include "sparse_feature_dataset.h"
#include "split_partitioning.h"
#include "test_evaluation_tables.h"
#include "test_predictions_metrics.h"
#include "data_budget.h"
#include "materialization_memory_guard.h"
#include "sql_step_presentation.h"
#include "parquet_backed_dataset.h"
#include "arrow_dataset.h"
#include <arrow/io/buffered.h>
#include <arrow/io/file.h>
#include <parquet/arrow/writer.h>
#include "data_convert_service.h"
#include "data_input_parameters.h"
#include "data_input_formats.h"
#ifdef CYXWIZ_HAS_HDF5
#include "hdf5_source_load_task.h"
#endif
#include "ner_sequence_builder.h"
#include "node_executors/feature_matrix_utils.h"
#include "node_executors/part_scores.h"
#include "explore_presentation.h"
#include "node_executors/pipeline_operator_factory.h"
#include "node_executors/word_embeddings_operator.h"
#include "preprocessing_state.h"
#include "parameter_visibility.h"
#include "pipeline_runtime_capabilities.h"
#include "sequence_vocabulary.h"
#include "token_lengths.h"
#include <arrow/api.h>
#include <arrow/compute/api.h>
#include <arrow/csv/api.h>
#include <arrow/scalar.h>
#include <arrow/table.h>
#include <arrow/visit_array_inline.h>
#include <spdlog/spdlog.h>
#include <nlohmann/json.hpp>
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <filesystem>
#include <queue>
#include <unordered_map>
#include <regex>
#include <sstream>
#include <iomanip>
#include <future>
#include <limits>
#include <thread>
#include <chrono>
#include <ctime>
#include <functional>
#include <set>
#include <mutex>
#include <optional>

namespace cyxwiz {

namespace {

// The transforms that fit values on their input's Train rows (TOFIX129 D2,
// D9): they share the fitted-state parameters, the saved-state path and the
// leakage guard.
bool IsFittedColumnTransform(const std::string& type) {
    return type == "StandardScaler" || type == "MinMaxScaler" || type == "RobustScaler" ||
           type == "MaxAbsScaler" || type == "QuantileTransform" || type == "PowerTransform" || type == "PCANode" ||
           type == "TruncatedSVD" || type == "Whitening";
}

// The nodes that fit values on their rows and hand them on by a State link
// (TOFIX253): the fitted transforms, Fill Missing and the vectorizers.
bool IsFittingStep(const std::optional<gui::NodeType>& type) {
    return type.has_value() && IsFitCapableNode(*type);
}

// The registry name of an operator node's result.
std::string OperatorOutputName(const std::string& type, int id) {
    return "ds_operator_" + type + "_" + std::to_string(id);
}

bool TryParseFiniteDouble(const std::string& value, double& out);
bool IsNumericArrowType(const std::shared_ptr<arrow::DataType>& type);
bool IsStringArrowType(const std::shared_ptr<arrow::DataType>& type);
std::string NanAsNullSql(const std::string& quoted, const std::shared_ptr<arrow::DataType>& type);
std::string ParameterOrDefault(
    const std::map<std::string, std::string>& parameters,
    const char* key,
    const std::string& fallback);
bool RequireRoleColumnKind(
    const std::shared_ptr<arrow::Table>& table,
    const std::string& node_type,
    const std::string& column,
    const std::string& role,
    const std::string& kind,
    bool (*predicate)(const std::shared_ptr<arrow::DataType>&),
    std::string& error);

bool HasNonEmptyParameter(const std::map<std::string, std::string>& parameters,
                          const std::string& name) {
    auto it = parameters.find(name);
    return it != parameters.end() && !it->second.empty();
}

std::string TrimString(const std::string& value) {
    auto begin = std::find_if_not(value.begin(), value.end(),
                                  [](unsigned char c) { return std::isspace(c); });
    auto end = std::find_if_not(value.rbegin(), value.rend(),
                                [](unsigned char c) { return std::isspace(c); }).base();
    if (begin >= end) {
        return {};
    }
    return std::string(begin, end);
}

std::string ToLowerAscii(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(),
                   [](unsigned char c) {
                       return static_cast<char>(std::tolower(c));
                   });
    return value;
}

size_t PositiveSizeParameterOrDefault(
    const std::map<std::string, std::string>& parameters,
    const char* key,
    size_t fallback) {
    auto it = parameters.find(key);
    if (it == parameters.end() || it->second.empty()) {
        return fallback;
    }
    try {
        const long long parsed = std::stoll(it->second);
        return parsed > 0 ? static_cast<size_t>(parsed) : fallback;
    } catch (...) {
        return fallback;
    }
}

std::string FormatBytesForLog(long double bytes) {
    constexpr long double kGiB =
        1024.0L * 1024.0L * 1024.0L;
    constexpr long double kMiB = 1024.0L * 1024.0L;
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(1);
    if (bytes >= kGiB) {
        oss << static_cast<double>(bytes / kGiB) << " GiB";
    } else {
        oss << static_cast<double>(bytes / kMiB) << " MiB";
    }
    return oss.str();
}

void WarnIfDenseTextVectorizerMaterializationIsLarge(
    const std::string& node_type,
    const std::map<std::string, std::string>& parameters,
    const std::shared_ptr<arrow::Table>& input_table) {
    if (!input_table) {
        return;
    }
    if (node_type != "TFIDFVectorizer" &&
        node_type != "CountVectorizer" &&
        node_type != "TextVectorize") {
        return;
    }

    constexpr long double kLargeBoundedOutputBytes =
        2.0L * 1024.0L * 1024.0L * 1024.0L;
    constexpr long double kElementBytes = 4.0L;
    const int64_t rows = input_table->num_rows();
    if (rows <= 0) {
        return;
    }
    const size_t max_features =
        PositiveSizeParameterOrDefault(parameters, "max_features", 2000);
    const long double estimated_bytes =
        static_cast<long double>(rows) *
        static_cast<long double>(max_features) *
        kElementBytes;
    if (estimated_bytes <= kLargeBoundedOutputBytes) {
        return;
    }

    const std::string ngram_range =
        ParameterOrDefault(parameters, "ngram_range", "1,1");
    const std::string stop_words =
        ParameterOrDefault(parameters, "stop_words", "english");
    spdlog::warn(
        "[Pipeline] {} dense materialization may pressure host memory: "
        "rows={}, max_features={}, ngram_range={}, stop_words={}, "
        "estimated feature allocation={}. Lower max_features, sample rows, "
        "or use the future sparse path before scaling this graph.",
        node_type,
        rows,
        max_features,
        ngram_range,
        stop_words,
        FormatBytesForLog(estimated_bytes));
}

std::string DetectFormatNameFromPath(const std::string& path) {
    std::filesystem::path file_path(path);
    std::string extension = file_path.extension().string();
    if (!extension.empty() && extension.front() == '.') {
        extension.erase(extension.begin());
    }
    return ToLowerAscii(extension);
}

std::shared_ptr<ArrowDataset> LoadDataConvertOutputDataset(
    const std::string& output_path,
    const std::string& dataset_name,
    const std::string& output_format) {
    std::string format = ToLowerAscii(TrimString(output_format));
    if (format.empty() || format == "auto") {
        format = DetectFormatNameFromPath(output_path);
    }

    DataConvertOptions load_options;
    load_options.input_path = output_path;
    load_options.input_format = format;
    load_options.has_header = true;
    load_options.auto_detect_delimiter = true;
    std::string error;
    auto table = DataConvertService::LoadTable(load_options, error);
    if (!table) {
        spdlog::warn("DataConvert output reload failed for '{}': {}",
                     output_path, error);
        return nullptr;
    }
    return std::make_shared<ArrowDataset>(table, dataset_name);
}

std::string ToUpperAscii(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(),
                   [](unsigned char c) {
                       return static_cast<char>(std::toupper(c));
                   });
    return value;
}

std::string ScalarToColumnName(const std::shared_ptr<arrow::Scalar>& scalar) {
    if (!scalar || !scalar->is_valid) {
        return {};
    }
    std::string value = TrimString(scalar->ToString());
    if (value.size() >= 2 && value.front() == '"' && value.back() == '"') {
        value = value.substr(1, value.size() - 2);
    }
    return TrimString(value);
}

std::string QuoteSqlStringLiteral(const std::string& value) {
    std::string quoted = "'";
    for (char c : value) {
        if (c == '\'') {
            quoted += "''";
        } else {
            quoted += c;
        }
    }
    quoted += "'";
    return quoted;
}

std::string QuoteJsonString(const std::string& value) {
    std::string quoted = "\"";
    const char* hex = "0123456789abcdef";
    for (unsigned char c : value) {
        switch (c) {
        case '"':
            quoted += "\\\"";
            break;
        case '\\':
            quoted += "\\\\";
            break;
        case '\b':
            quoted += "\\b";
            break;
        case '\f':
            quoted += "\\f";
            break;
        case '\n':
            quoted += "\\n";
            break;
        case '\r':
            quoted += "\\r";
            break;
        case '\t':
            quoted += "\\t";
            break;
        default:
            if (c < 0x20) {
                quoted += "\\u00";
                quoted.push_back(hex[(c >> 4) & 0x0f]);
                quoted.push_back(hex[c & 0x0f]);
            } else {
                quoted.push_back(static_cast<char>(c));
            }
            break;
        }
    }
    quoted += '"';
    return quoted;
}

std::string ScalarToJsonValue(const std::shared_ptr<arrow::Scalar>& scalar) {
    if (!scalar || !scalar->is_valid) {
        return "null";
    }

    switch (scalar->type->id()) {
    case arrow::Type::BOOL:
        return std::static_pointer_cast<arrow::BooleanScalar>(scalar)->value
                   ? "true"
                   : "false";
    case arrow::Type::STRING:
        return QuoteJsonString(
            ScalarToColumnName(scalar));
    case arrow::Type::LARGE_STRING:
        return QuoteJsonString(
            ScalarToColumnName(scalar));
    case arrow::Type::INT8:
    case arrow::Type::INT16:
    case arrow::Type::INT32:
    case arrow::Type::INT64:
    case arrow::Type::UINT8:
    case arrow::Type::UINT16:
    case arrow::Type::UINT32:
    case arrow::Type::UINT64:
    case arrow::Type::FLOAT:
    case arrow::Type::DOUBLE:
        return scalar->ToString();
    default:
        return QuoteJsonString(scalar->ToString());
    }
}

struct RuleEngineLiteral {
    std::string sql;
    bool numeric = false;
    bool null_value = false;
};

bool BuildRuleEngineLiteral(const std::string& raw_value,
                            RuleEngineLiteral& literal,
                            std::string& error) {
    const std::string value = TrimString(raw_value);
    if (value.empty()) {
        error = "RuleEngine: rule value is required";
        return false;
    }

    if (ToLowerAscii(value) == "null") {
        literal.sql = "NULL";
        literal.null_value = true;
        return true;
    }

    if (value.size() >= 2 &&
        ((value.front() == '\'' && value.back() == '\'') ||
         (value.front() == '"' && value.back() == '"'))) {
        literal.sql = QuoteSqlStringLiteral(value.substr(1, value.size() - 2));
        return true;
    }

    double numeric_value = 0.0;
    if (TryParseFiniteDouble(value, numeric_value)) {
        literal.sql = value;
        literal.numeric = true;
        return true;
    }

    literal.sql = QuoteSqlStringLiteral(value);
    return true;
}

bool BuildRuleEngineCondition(const std::shared_ptr<arrow::Table>& table,
                              const std::string& condition,
                              std::string& expression,
                              std::string& error) {
    static const std::vector<std::string> operators = {
        ">=", "<=", "!=", "==", "=", ">", "<"};
    for (const auto& op : operators) {
        const auto pos = condition.find(op);
        if (pos == std::string::npos) {
            continue;
        }

        const std::string column = TrimString(condition.substr(0, pos));
        const std::string raw_value = TrimString(condition.substr(pos + op.size()));
        if (column.empty() || raw_value.empty()) {
            error = "RuleEngine: condition must use column operator value";
            return false;
        }
        if (!table || !table->schema()) {
            error = "RuleEngine: input table schema is unavailable";
            return false;
        }

        const int column_index = table->schema()->GetFieldIndex(column);
        if (column_index < 0) {
            error = "RuleEngine: condition column '" + column + "' not found";
            return false;
        }

        RuleEngineLiteral literal;
        if (!BuildRuleEngineLiteral(raw_value, literal, error)) {
            return false;
        }
        const bool ordered_compare = op == ">" || op == "<" || op == ">=" || op == "<=";
        if (ordered_compare) {
            const auto field = table->schema()->field(column_index);
            if (!field || !IsNumericArrowType(field->type()) || !literal.numeric) {
                error = "RuleEngine: ordered comparisons require numeric columns and values";
                return false;
            }
        }

        const std::string sql_op = (op == "==" || op == "=") ? "=" : op;
        expression = QuoteSqlIdentifier(column) + " " + sql_op + " " + literal.sql;
        return true;
    }

    error = "RuleEngine: condition must contain a supported comparison operator";
    return false;
}

bool BuildRuleEngineCaseExpression(const std::shared_ptr<arrow::Table>& table,
                                   const std::string& rules,
                                   const std::string& default_value,
                                   std::string& expression,
                                   std::string& error) {
    RuleEngineLiteral default_literal;
    if (!BuildRuleEngineLiteral(default_value.empty() ? "NULL" : default_value,
                                default_literal, error)) {
        return false;
    }

    expression = "CASE";
    bool saw_rule = false;
    std::stringstream lines(rules);
    std::string line;
    while (std::getline(lines, line)) {
        line = TrimString(line);
        if (line.empty()) {
            continue;
        }

        const auto delimiter = line.find("=>");
        if (delimiter == std::string::npos) {
            error = "RuleEngine: rules must use condition => value";
            return false;
        }

        std::string condition_expression;
        if (!BuildRuleEngineCondition(table, TrimString(line.substr(0, delimiter)),
                                      condition_expression, error)) {
            return false;
        }

        RuleEngineLiteral value_literal;
        if (!BuildRuleEngineLiteral(TrimString(line.substr(delimiter + 2)),
                                    value_literal, error)) {
            return false;
        }

        expression += " WHEN " + condition_expression + " THEN " +
                      value_literal.sql;
        saw_rule = true;
    }

    if (!saw_rule) {
        error = "RuleEngine: rules are required";
        return false;
    }

    expression += " ELSE " + default_literal.sql + " END";
    return true;
}

// A literal that reads back as exactly `v` in DuckDB SQL.
std::string SqlDouble(double v) {
    std::ostringstream oss;
    oss << std::setprecision(17) << v;
    return "CAST(" + oss.str() + " AS DOUBLE)";
}

// The column converted from one unit to another of the shared table
// (Utilities::Units, the Utilities window's too): to = from * a + b.
bool BuildUnitConverterExpression(const std::string& category,
                                  const std::string& from_unit,
                                  const std::string& to_unit,
                                  const std::string& quoted_column,
                                  std::string& expression,
                                  std::string& error) {
    const std::string normalized_category = ToLowerAscii(TrimString(category));
    const auto categories = Utilities::GetUnitCategories();
    if (std::find(categories.begin(), categories.end(), normalized_category) == categories.end()) {
        error = "UnitConverter: unsupported category '" + category + "'";
        return false;
    }
    const UnitDefinition* from = Utilities::FindUnit(from_unit, normalized_category);
    const UnitDefinition* to = Utilities::FindUnit(to_unit, normalized_category);
    if (!from || !to) {
        error = "UnitConverter: unsupported " + normalized_category + " unit '" + (from ? to_unit : from_unit) + "'";
        return false;
    }
    const std::string column = "CAST(" + quoted_column + " AS DOUBLE)";
    if (normalized_category == "temperature") {
        // Through Celsius with the defining constants, as Utilities::ConvertUnit:
        // 0 C is 32 F exactly.
        std::string celsius = column;
        if (from->id == "kelvin") celsius = "(" + column + " - 273.15)";
        if (from->id == "fahrenheit") celsius = "((" + column + " - 32.0) * 5.0 / 9.0)";
        if (from->id == "rankine") celsius = "((" + column + " - 491.67) * 5.0 / 9.0)";
        expression = celsius;
        if (to->id == "kelvin") expression = "(" + celsius + " + 273.15)";
        if (to->id == "fahrenheit") expression = "(" + celsius + " * 9.0 / 5.0 + 32.0)";
        if (to->id == "rankine") expression = "((" + celsius + " + 273.15) * 9.0 / 5.0)";
        return true;
    }
    expression = "(" + column + " * " + SqlDouble(from->scale / to->scale) + ")";
    return true;
}

// A step's column list; a name with a comma or edge spaces is quoted.
std::vector<std::string> ParseCommaSeparatedNames(const std::string& value) {
    return cyxwiz::ParseColumnList(value);
}

bool ResolveDataInputColumnProjection(
    const std::map<std::string, std::string>& parameters,
    std::vector<std::string>& columns,
    std::string& error) {
    columns.clear();

    auto selected_it = parameters.find("selected_columns");
    if (selected_it != parameters.end() &&
        !TrimString(selected_it->second).empty()) {
        const std::string serialized = TrimString(selected_it->second);
        if (serialized == "*") {
            return true;
        }
        try {
            const auto parsed = nlohmann::json::parse(serialized);
            if (!parsed.is_array()) {
                error = "DataInput: selected_columns must be a JSON array of column names";
                return false;
            }
            for (const auto& item : parsed) {
                if (!item.is_string()) {
                    error = "DataInput: selected_columns contains a non-string value";
                    return false;
                }
                const std::string name = TrimString(item.get<std::string>());
                if (name.empty()) {
                    error = "DataInput: selected_columns contains an empty column name";
                    return false;
                }
                if (std::find(columns.begin(), columns.end(), name) ==
                    columns.end()) {
                    columns.push_back(name);
                }
            }
            // The dialog serializes an empty array to mean all columns.
            return true;
        } catch (const nlohmann::json::exception& e) {
            error = "DataInput: invalid selected_columns JSON: " +
                    std::string(e.what());
            return false;
        }
    }

    // Backward-compatible fallback for graphs that predate the canonical
    // selected_columns JSON parameter.
    auto columns_it = parameters.find("columns");
    if (columns_it == parameters.end()) {
        return true;
    }
    const std::string legacy = TrimString(columns_it->second);
    if (legacy.empty() || legacy == "*") {
        return true;
    }
    columns = ParseCommaSeparatedNames(legacy);
    if (columns.empty()) {
        error = "DataInput: columns projection does not contain a valid column name";
        return false;
    }
    return true;
}

bool ResolveExistingColumns(const std::shared_ptr<arrow::Table>& table,
                            const std::string& node_type,
                            const std::string& columns,
                            std::vector<std::string>& column_names,
                            std::string& error) {
    if (!table || !table->schema()) {
        error = node_type + ": input table schema is unavailable";
        return false;
    }

    column_names = ParseCommaSeparatedNames(columns);
    if (column_names.empty()) {
        error = node_type + ": no columns were provided";
        return false;
    }

    for (const auto& column : column_names) {
        if (table->schema()->GetFieldIndex(column) < 0) {
            error = node_type + ": column '" + column + "' not found";
            return false;
        }
    }
    return true;
}

std::string JoinQuotedColumns(const std::vector<std::string>& column_names) {
    std::string result;
    for (size_t i = 0; i < column_names.size(); ++i) {
        if (i > 0) {
            result += ", ";
        }
        result += QuoteSqlIdentifier(column_names[i]);
    }
    return result;
}

bool RequireColumnExists(const std::shared_ptr<arrow::Table>& table,
                         const std::string& node_type,
                         const std::string& column,
                         const std::string& table_role,
                         std::string& error) {
    if (!table || !table->schema()) {
        error = node_type + ": input table schema is unavailable";
        return false;
    }
    if (table->schema()->GetFieldIndex(column) < 0) {
        error = node_type + ": column '" + column + "' not found in " +
                table_role;
        return false;
    }
    return true;
}

bool IsNumericArrowType(const std::shared_ptr<arrow::DataType>& type) {
    if (!type) {
        return false;
    }
    switch (type->id()) {
        case arrow::Type::INT8:
        case arrow::Type::INT16:
        case arrow::Type::INT32:
        case arrow::Type::INT64:
        case arrow::Type::UINT8:
        case arrow::Type::UINT16:
        case arrow::Type::UINT32:
        case arrow::Type::UINT64:
        case arrow::Type::FLOAT:
        case arrow::Type::DOUBLE:
            return true;
        default:
            return false;
    }
}

// A float column's value with NaN read as missing: training counts a NaN as
// a missing value, so filling and the IS EMPTY test treat it as one too.
std::string NanAsNullSql(const std::string& quoted, const std::shared_ptr<arrow::DataType>& type) {
    if (!type || (type->id() != arrow::Type::FLOAT && type->id() != arrow::Type::DOUBLE)) return quoted;
    return "(CASE WHEN isnan(" + quoted + ") THEN NULL ELSE " + quoted + " END)";
}

bool IsStringArrowType(const std::shared_ptr<arrow::DataType>& type) {
    return type &&
           (type->id() == arrow::Type::STRING ||
            type->id() == arrow::Type::LARGE_STRING);
}

bool IsTextLabelArrowType(const std::shared_ptr<arrow::DataType>& type) {
    if (!type) {
        return false;
    }
    switch (type->id()) {
        case arrow::Type::STRING:
        case arrow::Type::LARGE_STRING:
        case arrow::Type::INT8:
        case arrow::Type::INT16:
        case arrow::Type::INT32:
        case arrow::Type::INT64:
        case arrow::Type::UINT8:
        case arrow::Type::UINT16:
        case arrow::Type::UINT32:
        case arrow::Type::FLOAT:
        case arrow::Type::DOUBLE:
            return true;
        default:
            return false;
    }
}

bool IsValidNumericLiteral(const std::string& value) {
    double parsed = 0.0;
    return TryParseFiniteDouble(value, parsed);
}

std::string FormatPreprocessingNumericLiteral(double value) {
    std::ostringstream stream;
    stream << std::setprecision(std::numeric_limits<double>::max_digits10)
           << value;
    return stream.str();
}

bool BuildFillMissingConstantExpression(
    const std::shared_ptr<arrow::Field>& field,
    const std::string& raw_value,
    std::string& expression,
    std::string& error) {
    if (!field || !field->type()) {
        error = "FillMissing: input field type is unavailable";
        return false;
    }

    const std::string trimmed_value = TrimString(raw_value);
    if (IsNumericArrowType(field->type())) {
        if (!IsValidNumericLiteral(trimmed_value)) {
            error = "FillMissing: constant value '" + raw_value +
                    "' is not numeric for column '" + field->name() + "'";
            return false;
        }
        expression = trimmed_value;
        return true;
    }

    if (IsStringArrowType(field->type())) {
        expression = QuoteSqlStringLiteral(raw_value);
        return true;
    }

    if (field->type()->id() == arrow::Type::BOOL) {
        const std::string normalized = ToLowerAscii(trimmed_value);
        if (normalized != "true" && normalized != "false") {
            error = "FillMissing: constant value '" + raw_value +
                    "' is not boolean for column '" + field->name() + "'";
            return false;
        }
        expression = normalized;
        return true;
    }

    error = "FillMissing: constant fill is not supported for column '" +
            field->name() + "' of type " + field->type()->ToString();
    return false;
}

class FilterRowsConditionParser {
public:
    FilterRowsConditionParser(const std::shared_ptr<arrow::Table>& table,
                              const std::vector<FilterConditionToken>& tokens)
        : table_(table), tokens_(tokens) {}

    bool Parse(std::string& expression, std::string& error) {
        if (!table_ || !table_->schema()) {
            error = "FilterRows: input table schema is unavailable";
            return false;
        }
        if (!ParseExpression(expression, error)) {
            return false;
        }
        if (Peek().kind != FilterConditionTokenKind::End) {
            error = "FilterRows: unexpected token '" + Peek().value + "'";
            return false;
        }
        return true;
    }

private:
    bool ParseExpression(std::string& expression, std::string& error) {
        if (!ParseTerm(expression, error)) {
            return false;
        }
        while (Peek().kind == FilterConditionTokenKind::Or) {
            Consume();
            std::string rhs;
            if (!ParseTerm(rhs, error)) {
                return false;
            }
            expression = "(" + expression + " OR " + rhs + ")";
        }
        return true;
    }

    bool ParseTerm(std::string& expression, std::string& error) {
        if (!ParseFactor(expression, error)) {
            return false;
        }
        while (Peek().kind == FilterConditionTokenKind::And) {
            Consume();
            std::string rhs;
            if (!ParseFactor(rhs, error)) {
                return false;
            }
            expression = "(" + expression + " AND " + rhs + ")";
        }
        return true;
    }

    bool ParseFactor(std::string& expression, std::string& error) {
        if (Peek().kind == FilterConditionTokenKind::LeftParen) {
            Consume();
            if (!ParseExpression(expression, error)) {
                return false;
            }
            if (Peek().kind != FilterConditionTokenKind::RightParen) {
                error = "FilterRows: expected ')'";
                return false;
            }
            Consume();
            expression = "(" + expression + ")";
            return true;
        }
        return ParseComparison(expression, error);
    }

    bool ParseComparison(std::string& expression, std::string& error) {
        if (Peek().kind != FilterConditionTokenKind::Identifier) {
            error = "FilterRows: expected a column name";
            return false;
        }
        const std::string column = Consume().value;
        const int column_index = table_->schema()->GetFieldIndex(column);
        if (column_index < 0) {
            error = "FilterRows: column '" + column + "' not found";
            return false;
        }

        if (Peek().kind == FilterConditionTokenKind::Is) {
            // column IS [NOT] EMPTY: missing, and for text also ''.
            Consume();
            const bool negated = Peek().kind == FilterConditionTokenKind::Not;
            if (negated) Consume();
            if (Peek().kind != FilterConditionTokenKind::Empty) {
                error = "FilterRows: expected EMPTY after IS for column '" + column + "'";
                return false;
            }
            Consume();
            const std::string name = QuoteSqlIdentifier(column);
            const auto& type = table_->schema()->field(column_index)->type();
            const bool text = IsStringArrowType(type);
            // A number column's NaN is empty too, as training counts it.
            const std::string value = NanAsNullSql(name, type);
            if (negated) {
                expression = text ? "(" + name + " IS NOT NULL AND " + name + " <> '')" : value + " IS NOT NULL";
            } else {
                expression = text ? "(" + name + " IS NULL OR " + name + " = '')" : value + " IS NULL";
            }
            return true;
        }
        if (Peek().kind != FilterConditionTokenKind::ComparisonOperator) {
            error = "FilterRows: expected a comparison operator after column '" +
                    column + "'";
            return false;
        }
        const std::string op = Consume().value;

        const auto field = table_->schema()->field(column_index);
        if (field->type()->id() == arrow::Type::BOOL) {
            if (op != "=" && op != "!=" && op != "<>") {
                error = "FilterRows: boolean column '" + column +
                        "' only supports equality comparisons (=, !=, <>)";
                return false;
            }
            if (Peek().kind != FilterConditionTokenKind::BooleanLiteral) {
                error = "FilterRows: boolean column '" + column +
                        "' requires an unquoted true or false literal";
                return false;
            }
            expression = QuoteSqlIdentifier(column) + " " + op + " " + Consume().value;
            return true;
        }

        if (IsNumericArrowType(field->type())) {
            if (Peek().kind != FilterConditionTokenKind::NumericLiteral) {
                error = "FilterRows: column '" + column +
                        "' requires a numeric literal";
                return false;
            }
            const std::string literal = Consume().value;
            // DuckDB orders NaN above finite values. Keep missing numbers
            // out of comparisons, just as for null cells and IS EMPTY.
            expression = NanAsNullSql(QuoteSqlIdentifier(column), field->type()) + " " + op + " " + literal;
            return true;
        }

        if (IsStringArrowType(field->type())) {
            if (op != "=" && op != "!=" && op != "<>") {
                error = "FilterRows: string column '" + column +
                        "' only supports equality comparisons";
                return false;
            }
            if (Peek().kind != FilterConditionTokenKind::StringLiteral) {
                error = "FilterRows: column '" + column +
                        "' requires a quoted string literal";
                return false;
            }
            const std::string literal = Consume().value;
            expression = QuoteSqlIdentifier(column) + " " + op + " " +
                         QuoteSqlStringLiteral(literal);
            return true;
        }

        error = "FilterRows: column '" + column +
                "' has unsupported type " + field->type()->ToString();
        return false;
    }

    const FilterConditionToken& Peek() const {
        return tokens_[index_];
    }

    const FilterConditionToken& Consume() {
        return tokens_[index_++];
    }

    std::shared_ptr<arrow::Table> table_;
    const std::vector<FilterConditionToken>& tokens_;
    size_t index_ = 0;
};

bool BuildFilterRowsConditionExpression(
    const std::shared_ptr<arrow::Table>& table,
    const std::string& condition,
    std::string& expression,
    std::string& error,
    std::vector<FilterConditionToken>* validated_tokens = nullptr) {
    std::vector<FilterConditionToken> tokens;
    if (!TokenizeFilterCondition(condition, tokens, error)) {
        return false;
    }
    FilterRowsConditionParser parser(table, tokens);
    if (!parser.Parse(expression, error)) {
        return false;
    }
    if (validated_tokens) {
        *validated_tokens = std::move(tokens);
    }
    return true;
}

enum class ArrowFilterRowsAttempt {
    Unsupported,
    Applied,
};

// Parse the literal once at the column's precision. Dispatch once per
// chunk so the mask builder can read values without boxing every row.
struct NumericEqualityMask {
    const arrow::Scalar& literal;
    arrow::BooleanBuilder& mask;

    template <typename T>
    arrow::Status Visit(const arrow::NumericArray<T>& values) {
        using Scalar = typename arrow::TypeTraits<T>::ScalarType;
        const auto wanted = static_cast<const Scalar&>(literal).value;
        ARROW_RETURN_NOT_OK(mask.Reserve(values.length()));
        for (int64_t row = 0; row < values.length(); ++row) {
            if (values.IsNull(row)) mask.UnsafeAppendNull();
            else mask.UnsafeAppend(values.Value(row) == wanted);
        }
        return arrow::Status::OK();
    }

    arrow::Status Visit(const arrow::Array&) {
        return arrow::Status::NotImplemented("Expected a numeric array");
    }
};

ArrowFilterRowsAttempt TryApplyArrowEqualityFilter(
    const std::shared_ptr<arrow::Table>& table,
    const std::vector<FilterConditionToken>& tokens,
    std::shared_ptr<arrow::Table>& result) {
    result.reset();
    if (!table || !table->schema() || tokens.size() != 4 ||
        tokens[0].kind != FilterConditionTokenKind::Identifier ||
        tokens[1].kind != FilterConditionTokenKind::ComparisonOperator ||
        tokens[1].value != "=" ||
        tokens[3].kind != FilterConditionTokenKind::End) {
        return ArrowFilterRowsAttempt::Unsupported;
    }

    const int column_index =
        table->schema()->GetFieldIndex(tokens[0].value);
    if (column_index < 0) {
        return ArrowFilterRowsAttempt::Unsupported;
    }
    const auto field = table->schema()->field(column_index);
    if (!field || !field->type()) {
        return ArrowFilterRowsAttempt::Unsupported;
    }

    std::shared_ptr<arrow::Scalar> literal;
    if (tokens[2].kind == FilterConditionTokenKind::NumericLiteral &&
        IsNumericArrowType(field->type())) {
        auto scalar_result =
            arrow::Scalar::Parse(field->type(), tokens[2].value);
        if (!scalar_result.ok()) {
            spdlog::debug(
                "[Pipeline] FilterRows Arrow scalar parse unavailable for "
                "'{}' (type={}): {}",
                field->name(), field->type()->ToString(),
                scalar_result.status().ToString());
            return ArrowFilterRowsAttempt::Unsupported;
        }
        literal = *scalar_result;
    } else {
        return ArrowFilterRowsAttempt::Unsupported;
    }

    std::vector<std::shared_ptr<arrow::Array>> mask_chunks;
    mask_chunks.reserve(
        static_cast<size_t>(table->column(column_index)->num_chunks()));
    for (const auto& chunk : table->column(column_index)->chunks()) {
        arrow::BooleanBuilder builder;
        NumericEqualityMask visitor{*literal, builder};
        if (!arrow::VisitArrayInline(*chunk, &visitor).ok()) {
            return ArrowFilterRowsAttempt::Unsupported;
        }
        std::shared_ptr<arrow::Array> mask_chunk;
        if (!builder.Finish(&mask_chunk).ok()) {
            return ArrowFilterRowsAttempt::Unsupported;
        }
        mask_chunks.push_back(std::move(mask_chunk));
    }
    auto mask = std::make_shared<arrow::ChunkedArray>(
        std::move(mask_chunks), arrow::boolean());

    auto filter_result = arrow::compute::Filter(
        arrow::Datum(table), arrow::Datum(mask),
        arrow::compute::FilterOptions::Defaults());
    if (!filter_result.ok() || filter_result->kind() != arrow::Datum::TABLE) {
        spdlog::debug(
            "[Pipeline] FilterRows Arrow filtering unavailable for '{}': {}",
            field->name(), filter_result.status().ToString());
        return ArrowFilterRowsAttempt::Unsupported;
    }

    result = filter_result->table();
    return ArrowFilterRowsAttempt::Applied;
}

bool RequireColumnKind(const std::shared_ptr<arrow::Table>& table,
                       const std::string& node_type,
                       const std::string& column,
                       const std::string& kind,
                       bool (*predicate)(const std::shared_ptr<arrow::DataType>&),
                       std::string& error) {
    if (!table || !table->schema()) {
        error = node_type + ": input table schema is unavailable";
        return false;
    }

    const int column_index = table->schema()->GetFieldIndex(column);
    if (column_index < 0) {
        error = node_type + ": column '" + column + "' not found";
        return false;
    }

    const auto field = table->schema()->field(column_index);
    if (!field || !predicate(field->type())) {
        const std::string found =
            field && field->type() ? field->type()->ToString() : "unknown";
        error = node_type + ": column '" + column + "' must be " + kind +
                " (found " + found + ")";
        return false;
    }
    return true;
}

std::vector<std::string> SplitSequenceTokens(const std::string& value) {
    std::vector<std::string> tokens;
    std::istringstream stream(value);
    std::string token;
    while (stream >> token) {
        tokens.push_back(token);
    }
    return tokens;
}

bool ExtractStringSequencesFromColumn(
    const std::shared_ptr<arrow::Table>& table,
    const std::string& node_type,
    const std::string& column_name,
    std::vector<std::vector<std::string>>& sequences,
    std::string& error) {
    std::string schema_error;
    if (!RequireColumnKind(table, node_type, column_name,
                           "string/large_string", IsStringArrowType,
                           schema_error)) {
        error = schema_error;
        return false;
    }

    const int column_index = table->schema()->GetFieldIndex(column_name);
    auto column = table->column(column_index);
    if (!column) {
        error = node_type + ": column '" + column_name + "' is not readable";
        return false;
    }

    sequences.clear();
    sequences.reserve(static_cast<size_t>(table->num_rows()));
    for (const auto& chunk : column->chunks()) {
        for (int64_t i = 0; i < chunk->length(); ++i) {
            if (chunk->IsNull(i)) {
                continue;
            }
            if (chunk->type_id() == arrow::Type::STRING) {
                sequences.push_back(SplitSequenceTokens(
                    std::static_pointer_cast<arrow::StringArray>(chunk)->GetString(i)));
            } else if (chunk->type_id() == arrow::Type::LARGE_STRING) {
                sequences.push_back(SplitSequenceTokens(
                    std::static_pointer_cast<arrow::LargeStringArray>(chunk)->GetString(i)));
            }
        }
    }

    if (sequences.empty()) {
        error = node_type + ": column '" + column_name +
                "' did not contain any vocabulary tokens";
        return false;
    }
    return true;
}

std::shared_ptr<arrow::Table> MakeSequenceVocabularyTable(
    const SequenceVocabulary& vocabulary) {
    arrow::StringBuilder value_builder;
    arrow::Int64Builder id_builder;

    const auto& values = vocabulary.Values();
    for (size_t i = 0; i < values.size(); ++i) {
        auto value_status = value_builder.Append(values[i]);
        if (!value_status.ok()) {
            throw std::runtime_error(value_status.ToString());
        }
        auto id_status = id_builder.Append(static_cast<int64_t>(i));
        if (!id_status.ok()) {
            throw std::runtime_error(id_status.ToString());
        }
    }

    std::shared_ptr<arrow::Array> value_array;
    std::shared_ptr<arrow::Array> id_array;
    auto value_finish = value_builder.Finish(&value_array);
    if (!value_finish.ok()) {
        throw std::runtime_error(value_finish.ToString());
    }
    auto id_finish = id_builder.Finish(&id_array);
    if (!id_finish.ok()) {
        throw std::runtime_error(id_finish.ToString());
    }

    return arrow::Table::Make(
        arrow::schema({
            arrow::field("value", arrow::utf8()),
            arrow::field("id", arrow::int64()),
        }),
        {value_array, id_array});
}

std::string JoinInt64Sequence(const std::vector<int64_t>& values,
                              size_t output_length,
                              int64_t pad_value) {
    std::ostringstream out;
    for (size_t i = 0; i < output_length; ++i) {
        if (i > 0) {
            out << ' ';
        }
        out << (i < values.size() ? values[i] : pad_value);
    }
    return out.str();
}

std::string BuildAttentionMaskString(size_t token_count, size_t output_length) {
    std::ostringstream out;
    const size_t visible_count = std::min(token_count, output_length);
    for (size_t i = 0; i < output_length; ++i) {
        if (i > 0) {
            out << ' ';
        }
        out << (i < visible_count ? 1 : 0);
    }
    return out.str();
}

bool ReadStringColumnValue(const std::shared_ptr<arrow::Table>& table,
                           int column_index,
                           int64_t row_index,
                           std::string& value,
                           std::string& error) {
    auto column = table->column(column_index);
    if (!column) {
        error = "string column is not readable";
        return false;
    }

    auto scalar_result = column->GetScalar(row_index);
    if (!scalar_result.ok()) {
        error = scalar_result.status().ToString();
        return false;
    }

    auto scalar = *scalar_result;
    if (!scalar || !scalar->is_valid) {
        value.clear();
        return true;
    }

    value = ScalarToColumnName(scalar);
    return true;
}

bool ExtractNERSequenceRowsFromTable(
    const std::shared_ptr<arrow::Table>& table,
    const std::map<std::string, std::string>& parameters,
    std::vector<NERSequenceRow>& rows,
    std::string& error) {
    const std::string token_column =
        ParameterOrDefault(parameters, "token_column", "tokens");
    const std::string pos_column =
        ParameterOrDefault(parameters, "pos_column", "");
    const std::string tag_column =
        ParameterOrDefault(parameters, "tag_column", "ner_tags");

    if (!RequireRoleColumnKind(table, "NERSequenceBuilder", token_column,
                               "token", "string/large_string",
                               IsStringArrowType, error)) {
        return false;
    }
    if (!pos_column.empty() &&
        !RequireRoleColumnKind(table, "NERSequenceBuilder", pos_column,
                               "POS", "string/large_string",
                               IsStringArrowType, error)) {
        return false;
    }
    if (!RequireRoleColumnKind(table, "NERSequenceBuilder", tag_column,
                               "tag", "string/large_string",
                               IsStringArrowType, error)) {
        return false;
    }

    const int token_index = table->schema()->GetFieldIndex(token_column);
    const int pos_index = pos_column.empty()
        ? -1
        : table->schema()->GetFieldIndex(pos_column);
    const int tag_index = table->schema()->GetFieldIndex(tag_column);

    rows.clear();
    rows.reserve(static_cast<size_t>(table->num_rows()));
    for (int64_t row_index = 0; row_index < table->num_rows(); ++row_index) {
        std::string tokens;
        std::string pos_tags;
        std::string ner_tags;
        if (!ReadStringColumnValue(table, token_index, row_index, tokens, error)) {
            error = "NERSequenceBuilder token row " +
                    std::to_string(row_index) + ": " + error;
            return false;
        }
        if (pos_index >= 0 &&
            !ReadStringColumnValue(table, pos_index, row_index, pos_tags, error)) {
            error = "NERSequenceBuilder POS row " +
                    std::to_string(row_index) + ": " + error;
            return false;
        }
        if (!ReadStringColumnValue(table, tag_index, row_index, ner_tags, error)) {
            error = "NERSequenceBuilder tag row " +
                    std::to_string(row_index) + ": " + error;
            return false;
        }

        rows.push_back({
            SplitSequenceTokens(tokens),
            SplitSequenceTokens(pos_tags),
            SplitSequenceTokens(ner_tags),
        });
    }
    return true;
}

std::shared_ptr<arrow::Table> MakeNERSequenceTable(
    const NERSequenceBuildResult& result) {
    arrow::StringBuilder word_builder;
    arrow::StringBuilder pos_builder;
    arrow::StringBuilder tag_builder;
    arrow::StringBuilder mask_builder;
    arrow::Int64Builder length_builder;

    const size_t configured_length =
        result.batcher_config.max_sequence_length;
    for (const auto& sample : result.samples) {
        const size_t output_length = configured_length > 0
            ? configured_length
            : sample.word_ids.size();

        auto word_status = word_builder.Append(
            JoinInt64Sequence(sample.word_ids, output_length,
                              result.batcher_config.word_pad_id));
        auto pos_status = pos_builder.Append(
            JoinInt64Sequence(sample.pos_ids, output_length,
                              result.batcher_config.pos_pad_id));
        auto tag_status = tag_builder.Append(
            JoinInt64Sequence(sample.tag_ids, output_length,
                              result.batcher_config.tag_ignore_index));
        auto mask_status = mask_builder.Append(
            BuildAttentionMaskString(sample.word_ids.size(), output_length));
        // The sentence's real tokens, as the batcher counts them (Batch::lengths)
        auto length_status = length_builder.Append(
            static_cast<int64_t>(ClampedTokenLength(sample.word_ids.size(), output_length)));

        if (!word_status.ok() || !pos_status.ok() ||
            !tag_status.ok() || !mask_status.ok() ||
            !length_status.ok()) {
            throw std::runtime_error("failed to build NER sequence output table");
        }
    }

    std::shared_ptr<arrow::Array> word_array;
    std::shared_ptr<arrow::Array> pos_array;
    std::shared_ptr<arrow::Array> tag_array;
    std::shared_ptr<arrow::Array> mask_array;
    std::shared_ptr<arrow::Array> length_array;
    auto word_finish = word_builder.Finish(&word_array);
    auto pos_finish = pos_builder.Finish(&pos_array);
    auto tag_finish = tag_builder.Finish(&tag_array);
    auto mask_finish = mask_builder.Finish(&mask_array);
    auto length_finish = length_builder.Finish(&length_array);
    if (!word_finish.ok() || !pos_finish.ok() ||
        !tag_finish.ok() || !mask_finish.ok() ||
        !length_finish.ok()) {
        throw std::runtime_error("failed to finish NER sequence output table");
    }

    return arrow::Table::Make(
        arrow::schema({
            arrow::field("word_ids", arrow::utf8()),
            arrow::field("pos_ids", arrow::utf8()),
            arrow::field("tag_ids", arrow::utf8()),
            arrow::field("attention_mask", arrow::utf8()),
            arrow::field("sequence_length", arrow::int64()),
        }),
        {word_array, pos_array, tag_array, mask_array, length_array});
}

bool RequireRoleColumnKind(
    const std::shared_ptr<arrow::Table>& table,
    const std::string& node_type,
    const std::string& column,
    const std::string& role,
    const std::string& kind,
    bool (*predicate)(const std::shared_ptr<arrow::DataType>&),
    std::string& error) {
    if (!table || !table->schema()) {
        error = node_type + ": input table schema is unavailable";
        return false;
    }

    const int column_index = table->schema()->GetFieldIndex(column);
    const std::string column_role =
        (role == "column") ? "column" : role + " column";
    if (column_index < 0) {
        error = node_type + ": " + column_role + " '" + column +
                "' not found";
        return false;
    }

    const auto field = table->schema()->field(column_index);
    if (!field || !predicate(field->type())) {
        const std::string found =
            field && field->type() ? field->type()->ToString() : "unknown";
        error = node_type + ": " + column_role + " '" + column +
                "' must be " + kind + " (found " + found + ")";
        return false;
    }
    return true;
}

bool IsSimpleSqlIdentifier(const std::string& value) {
    if (value.empty()) {
        return false;
    }
    const auto is_identifier_char = [](unsigned char c) {
        return std::isalnum(c) || c == '_';
    };
    if (!(std::isalpha(static_cast<unsigned char>(value.front())) ||
          value.front() == '_')) {
        return false;
    }
    return std::all_of(value.begin(), value.end(),
                       [is_identifier_char](unsigned char c) {
                           return is_identifier_char(c);
                       });
}

bool IsNumericAggregateFunction(const std::string& function_name) {
    return function_name == "SUM" || function_name == "AVG" ||
           function_name == "MEDIAN";
}

bool IsAllowedAggregateFunction(const std::string& function_name) {
    return function_name == "COUNT" || function_name == "SUM" ||
           function_name == "AVG" || function_name == "MIN" ||
           function_name == "MAX" || function_name == "MEDIAN" ||
           function_name == "MODE" || function_name == "STRING_AGG";
}

bool BuildGroupByAggregationExpression(
    const std::shared_ptr<arrow::Table>& table,
    const std::string& aggregation,
    const std::map<std::string, std::string>& parameters,
    std::string& expression,
    std::string& error) {
    const std::string spec = TrimString(aggregation);
    const auto open = spec.find('(');
    const auto close = spec.find(')', open == std::string::npos ? 0 : open + 1);
    if (open == std::string::npos || close == std::string::npos ||
        spec.find('(', open + 1) != std::string::npos ||
        spec.find(')', close + 1) != std::string::npos) {
        error = "GroupBy: unsupported aggregation '" + spec +
                "'; expected FUNC(column) or COUNT(*)";
        return false;
    }

    const std::string function_name =
        ToUpperAscii(TrimString(spec.substr(0, open)));
    if (!IsAllowedAggregateFunction(function_name)) {
        error = "GroupBy: aggregation function '" + function_name +
                "' is not supported";
        return false;
    }

    const std::string argument =
        TrimString(spec.substr(open + 1, close - open - 1));
    if (argument.empty()) {
        error = "GroupBy: aggregation '" + spec + "' has no column argument";
        return false;
    }

    std::string quoted_argument;
    bool whole_sum = false;
    if (argument == "*") {
        if (function_name != "COUNT") {
            error = "GroupBy: only COUNT(*) can use '*'";
            return false;
        }
        quoted_argument = "*";
    } else {
        if (!table || !table->schema()) {
            error = "GroupBy: input table schema is unavailable";
            return false;
        }
        const int column_index = table->schema()->GetFieldIndex(argument);
        if (column_index < 0) {
            error = "GroupBy: aggregation column '" + argument + "' not found";
            return false;
        }
        const auto field = table->schema()->field(column_index);
        if (IsNumericAggregateFunction(function_name) &&
            (!field || !IsNumericArrowType(field->type()))) {
            const std::string found =
                field && field->type() ? field->type()->ToString() : "unknown";
            error = "GroupBy: aggregation column '" + argument +
                    "' must be numeric for " + function_name +
                    " (found " + found + ")";
            return false;
        }
        quoted_argument = QuoteSqlIdentifier(argument);
        whole_sum = function_name == "SUM" && arrow::is_integer(field->type()->id());
    }

    expression = function_name + "(" + quoted_argument + ")";
    // DuckDB sums whole numbers as HUGEINT, which has no Arrow number type and
    // came back as text; the sum stays a whole number (as in guided_sql).
    if (whole_sum) expression = "CAST(" + expression + " AS BIGINT)";
    if (function_name == "STRING_AGG") {
        if (!RequireRoleColumnKind(table, "GroupBy", argument, "text aggregation",
                                   "string/large_string", IsStringArrowType, error)) {
            return false;
        }
        const std::string order_by = ParameterOrDefault(parameters, "text_order_by", "");
        if (TrimString(order_by).empty()) {
            error = "GroupBy: STRING_AGG requires 'text_order_by' columns";
            return false;
        }
        std::vector<std::string> order_columns;
        if (!ResolveExistingColumns(table, "GroupBy text_order_by", order_by,
                                    order_columns, error)) {
            return false;
        }
        std::string order_expression;
        for (const auto& column : order_columns) {
            const auto type = table->schema()->GetFieldByName(column)->type();
            if (!IsNumericArrowType(type) && !IsStringArrowType(type)) {
                error = "GroupBy: text_order_by column '" + column +
                        "' must be numeric or text";
                return false;
            }
            if (!order_expression.empty()) order_expression += ", ";
            order_expression += QuoteSqlIdentifier(column) + " ASC NULLS LAST";
        }
        const std::string separator = ParameterOrDefault(parameters, "text_separator", " ");
        if (separator.find('\0') != std::string::npos) {
            error = "GroupBy: text_separator cannot contain NUL";
            return false;
        }
        // A text tie-break makes equal order keys independent of input row order.
        // DuckDB STRING_AGG skips null text, retaining NULL for all-null groups.
        expression = "STRING_AGG(" + quoted_argument + ", " +
                     QuoteSqlStringLiteral(separator) + " ORDER BY " + order_expression +
                     ", " + quoted_argument + " ASC NULLS LAST)";
    }

    const std::string suffix = TrimString(spec.substr(close + 1));
    if (!suffix.empty()) {
        const std::string lowered_suffix = ToLowerAscii(suffix);
        if (lowered_suffix.rfind("as ", 0) != 0) {
            error = "GroupBy: aggregation alias must use AS";
            return false;
        }
        const std::string alias = TrimString(suffix.substr(3));
        if (!IsSimpleSqlIdentifier(alias)) {
            error = "GroupBy: aggregation alias '" + alias +
                    "' is not a valid identifier";
            return false;
        }
        expression += " AS " + QuoteSqlIdentifier(alias);
    } else if (whole_sum) {
        // The name DuckDB gives the sum without the cast.
        expression += " AS " + QuoteSqlIdentifier(
            "sum(" + (IsSimpleSqlIdentifier(argument) ? argument : quoted_argument) + ")");
    }
    return true;
}

bool BuildGroupByAggregationExpressions(
    const std::shared_ptr<arrow::Table>& table,
    const std::string& aggregations,
    const std::map<std::string, std::string>& parameters,
    std::string& expressions,
    std::string& error) {
    const std::vector<std::string> specs = ParseCommaSeparatedNames(aggregations);
    if (specs.empty()) {
        error = "GroupBy: no aggregations were provided";
        return false;
    }

    std::vector<std::string> built;
    built.reserve(specs.size());
    for (const auto& spec : specs) {
        std::string expression;
        if (!BuildGroupByAggregationExpression(table, spec, parameters, expression, error)) {
            return false;
        }
        built.push_back(expression);
    }

    for (size_t i = 0; i < built.size(); ++i) {
        if (i > 0) {
            expressions += ", ";
        }
        expressions += built[i];
    }
    return true;
}

bool BuildMathFormulaExpression(const std::shared_ptr<arrow::Table>& table,
                                const std::string& formula,
                                std::string& expression,
                                std::string& error) {
    if (!table || !table->schema()) {
        error = "MathFormula: input table schema is unavailable";
        return false;
    }

    expression.clear();
    bool saw_token = false;
    size_t index = 0;
    while (index < formula.size()) {
        const unsigned char c = static_cast<unsigned char>(formula[index]);
        if (std::isspace(c)) {
            expression.push_back(' ');
            ++index;
            continue;
        }

        if (std::isalpha(c) || c == '_') {
            const size_t start = index;
            ++index;
            while (index < formula.size()) {
                const unsigned char id_char =
                    static_cast<unsigned char>(formula[index]);
                if (!std::isalnum(id_char) && id_char != '_') {
                    break;
                }
                ++index;
            }

            const std::string column = formula.substr(start, index - start);
            const int column_index = table->schema()->GetFieldIndex(column);
            if (column_index < 0) {
                error = "MathFormula: formula references unknown column '" +
                        column + "'";
                return false;
            }
            const auto field = table->schema()->field(column_index);
            if (!field || !IsNumericArrowType(field->type())) {
                const std::string found =
                    field && field->type() ? field->type()->ToString()
                                           : "unknown";
                error = "MathFormula: formula column '" + column +
                        "' must be numeric (found " + found + ")";
                return false;
            }
            expression += QuoteSqlIdentifier(column);
            saw_token = true;
            continue;
        }

        if (std::isdigit(c) ||
            (formula[index] == '.' && index + 1 < formula.size() &&
             std::isdigit(static_cast<unsigned char>(formula[index + 1])))) {
            const size_t start = index;
            bool saw_digit = false;
            bool saw_dot = false;
            while (index < formula.size()) {
                const unsigned char number_char =
                    static_cast<unsigned char>(formula[index]);
                if (std::isdigit(number_char)) {
                    saw_digit = true;
                    ++index;
                    continue;
                }
                if (formula[index] == '.' && !saw_dot) {
                    saw_dot = true;
                    ++index;
                    continue;
                }
                break;
            }
            if (index < formula.size() &&
                (formula[index] == 'e' || formula[index] == 'E')) {
                const size_t exponent = index;
                ++index;
                if (index < formula.size() &&
                    (formula[index] == '+' || formula[index] == '-')) {
                    ++index;
                }
                const size_t exponent_digits = index;
                while (index < formula.size() &&
                       std::isdigit(static_cast<unsigned char>(formula[index]))) {
                    ++index;
                }
                if (exponent_digits == index) {
                    index = exponent;
                }
            }
            if (!saw_digit) {
                error = "MathFormula: invalid numeric literal";
                return false;
            }
            expression += formula.substr(start, index - start);
            saw_token = true;
            continue;
        }

        if (formula[index] == '+' || formula[index] == '-' ||
            formula[index] == '*' || formula[index] == '/' ||
            formula[index] == '(' || formula[index] == ')') {
            expression.push_back(formula[index]);
            ++index;
            saw_token = true;
            continue;
        }

        error = "MathFormula: formula contains unsupported token '" +
                std::string(1, formula[index]) + "'";
        return false;
    }

    if (!saw_token) {
        error = "MathFormula: Formula required";
        return false;
    }
    return true;
}

bool BuildCalculatorExpression(const std::string& formula,
                               std::string& expression,
                               std::string& error) {
    expression.clear();
    bool saw_token = false;
    size_t index = 0;
    while (index < formula.size()) {
        const unsigned char c = static_cast<unsigned char>(formula[index]);
        if (std::isspace(c)) {
            expression.push_back(' ');
            ++index;
            continue;
        }

        if (std::isdigit(c) ||
            (formula[index] == '.' && index + 1 < formula.size() &&
             std::isdigit(static_cast<unsigned char>(formula[index + 1])))) {
            const size_t start = index;
            bool saw_digit = false;
            bool saw_dot = false;
            while (index < formula.size()) {
                const unsigned char number_char =
                    static_cast<unsigned char>(formula[index]);
                if (std::isdigit(number_char)) {
                    saw_digit = true;
                    ++index;
                    continue;
                }
                if (formula[index] == '.' && !saw_dot) {
                    saw_dot = true;
                    ++index;
                    continue;
                }
                break;
            }
            if (index < formula.size() &&
                (formula[index] == 'e' || formula[index] == 'E')) {
                const size_t exponent = index;
                ++index;
                if (index < formula.size() &&
                    (formula[index] == '+' || formula[index] == '-')) {
                    ++index;
                }
                const size_t exponent_digits = index;
                while (index < formula.size() &&
                       std::isdigit(static_cast<unsigned char>(formula[index]))) {
                    ++index;
                }
                if (exponent_digits == index) {
                    index = exponent;
                }
            }
            if (!saw_digit) {
                error = "CalculatorNode: invalid numeric literal";
                return false;
            }
            expression += formula.substr(start, index - start);
            saw_token = true;
            continue;
        }

        if (formula[index] == '+' || formula[index] == '-' ||
            formula[index] == '*' || formula[index] == '/' ||
            formula[index] == '(' || formula[index] == ')') {
            expression.push_back(formula[index]);
            ++index;
            saw_token = true;
            continue;
        }

        error = "CalculatorNode: expression contains unsupported token '" +
                std::string(1, formula[index]) + "'";
        return false;
    }

    if (!saw_token) {
        error = "CalculatorNode: expression is required";
        return false;
    }
    return true;
}

std::string JsonValueToDatasetString(const nlohmann::ordered_json& value) {
    if (value.is_string()) {
        return value.get<std::string>();
    }
    return value.dump();
}

bool BuildRegexOptions(const std::string& flags,
                       std::regex::flag_type& options,
                       std::string& error) {
    options = std::regex::ECMAScript;
    for (char flag : flags) {
        if (std::isspace(static_cast<unsigned char>(flag))) {
            continue;
        }
        if (flag == 'i' || flag == 'I') {
            options |= std::regex::icase;
            continue;
        }
        if (flag == 'm' || flag == 'M') {
            options |= cyxwiz::portable::RegexMultiline();  // ^ and $ at every line
            continue;
        }
        error = "RegexTester: unsupported regex flag '" + std::string(1, flag) + "'";
        return false;
    }
    return true;
}

bool TryParseInteger(const std::string& value, int64_t& parsed) {
    if (value.empty()) {
        return false;
    }
    const char* begin = value.data();
    const char* end = value.data() + value.size();
    auto [ptr, ec] = std::from_chars(begin, end, parsed);
    return ec == std::errc() && ptr == end;
}

bool IsForbiddenIntegerValue(
    int64_t value,
    const std::vector<int64_t>& forbidden_values) {
    return std::find(forbidden_values.begin(), forbidden_values.end(), value) !=
           forbidden_values.end();
}

bool IsIntegerAtLeastExcept(const std::string& value,
                            int64_t minimum,
                            const std::vector<int64_t>& forbidden_values) {
    int64_t parsed = 0;
    return TryParseInteger(value, parsed) && parsed >= minimum &&
           !IsForbiddenIntegerValue(parsed, forbidden_values);
}

bool IsIntegerAtLeast(const std::string& value, int64_t minimum) {
    return IsIntegerAtLeastExcept(value, minimum, {});
}

bool TryParseFiniteDouble(const std::string& value, double& out) {
    const std::string trimmed = TrimString(value);
    if (trimmed.empty()) {
        return false;
    }

    errno = 0;
    char* end = nullptr;
    out = std::strtod(trimmed.c_str(), &end);
    return end == trimmed.c_str() + trimmed.size() && errno != ERANGE &&
           std::isfinite(out);
}

double FloatParameterOrDefault(
    const std::map<std::string, std::string>& parameters,
    const char* parameter_name,
    double default_value) {
    auto it = parameters.find(parameter_name);
    if (it == parameters.end() || it->second.empty()) {
        return default_value;
    }
    double value = default_value;
    return TryParseFiniteDouble(it->second, value) ? value : default_value;
}

bool TryParseBooleanParameterValue(const std::string& value, bool& out) {
    const std::string normalized_value = ToLowerAscii(TrimString(value));
    if (normalized_value == "true") {
        out = true;
        return true;
    }
    if (normalized_value == "false") {
        out = false;
        return true;
    }
    return false;
}

bool ValidateOptionalBooleanParameter(
    const std::map<std::string, std::string>& parameters,
    const std::string& node_type,
    const char* parameter_name,
    std::string& error) {
    auto it = parameters.find(parameter_name);
    if (it == parameters.end() || it->second.empty()) {
        return true;
    }

    bool parsed = false;
    if (!TryParseBooleanParameterValue(it->second, parsed)) {
        error = node_type + ": '" + parameter_name +
                "' must be 'true' or 'false'";
        return false;
    }
    return true;
}

bool OptionalBooleanParameterIsTrue(
    const std::map<std::string, std::string>& parameters,
    const char* parameter_name) {
    auto it = parameters.find(parameter_name);
    if (it == parameters.end() || it->second.empty()) {
        return false;
    }

    bool parsed = false;
    return TryParseBooleanParameterValue(it->second, parsed) && parsed;
}

std::string NormalizeSortOrder(
    const std::map<std::string, std::string>& parameters) {
    auto order_it = parameters.find("order");
    if (order_it != parameters.end() && !order_it->second.empty()) {
        return ToUpperAscii(TrimString(order_it->second));
    }

    auto ascending_it = parameters.find("ascending");
    if (ascending_it != parameters.end() && !ascending_it->second.empty() &&
        ToLowerAscii(TrimString(ascending_it->second)) == "false") {
        return "DESC";
    }
    return "ASC";
}

std::string NormalizeJoinTypeSql(const std::string& value) {
    const std::string join_type = ToLowerAscii(TrimString(value));
    if (join_type == "left") {
        return "LEFT";
    }
    if (join_type == "right") {
        return "RIGHT";
    }
    if (join_type == "outer") {
        return "FULL OUTER";
    }
    return "INNER";
}

std::string NormalizeDataInputFileType(const std::string& value) {
    return NormalizeDataInputFormat(value);
}

std::string NormalizeDataInputFileType(
    const std::map<std::string, std::string>& parameters) {
    std::string format;
    std::string error;
    return ResolveDataInputFormatAliases(parameters, format, error)
        ? format
        : "auto";
}

std::string NormalizeDatasetOutputFormat(
    const std::map<std::string, std::string>& parameters) {
    auto format_it = parameters.find("format");
    if (format_it != parameters.end() && !format_it->second.empty()) {
        return ToLowerAscii(TrimString(format_it->second));
    }

    auto file_type_it = parameters.find("file_type");
    if (file_type_it != parameters.end() && !file_type_it->second.empty()) {
        return ToLowerAscii(TrimString(file_type_it->second));
    }

    return "csv";
}

std::string NormalizeDataOutputPath(
    const std::map<std::string, std::string>& parameters) {
    auto file_path_it = parameters.find("file_path");
    if (file_path_it != parameters.end() && !file_path_it->second.empty()) {
        return TrimString(file_path_it->second);
    }

    auto path_it = parameters.find("path");
    if (path_it != parameters.end() && !path_it->second.empty()) {
        return TrimString(path_it->second);
    }

    return {};
}

bool HasTrailingDirectorySeparator(const std::string& value) {
    return !value.empty() &&
           (value.back() == '/' || value.back() == '\\');
}

std::string SanitizeExportFileStem(std::string stem) {
    stem = TrimString(stem);
    if (stem.empty()) {
        stem = "dataset_export";
    }
    for (char& c : stem) {
        const unsigned char uc = static_cast<unsigned char>(c);
        if (!std::isalnum(uc) && c != '-' && c != '_') {
            c = '_';
        }
    }
    while (!stem.empty() && stem.front() == '_') {
        stem.erase(stem.begin());
    }
    while (!stem.empty() && stem.back() == '_') {
        stem.pop_back();
    }
    return stem.empty() ? "dataset_export" : stem;
}

std::filesystem::path DefaultExportDirectory(
    const std::string& configured_root) {
    if (!configured_root.empty()) {
        return std::filesystem::path(configured_root);
    }

    std::error_code ec;
    auto temp = std::filesystem::temp_directory_path(ec);
    return ec ? RequireNoProjectRunDir("exports") : temp / "cyxwiz" / "exports";
}

// A relative output path resolves against the project folder when the node's
// path_base is "project" (new nodes, same rule as Data Input sources), and
// against the exports folder otherwise (graphs saved before path_base existed
// are migrated to "exports" on load; headless graphs without the key keep it).
std::string ResolveDatasetExportPath(
    const std::map<std::string, std::string>& parameters,
    const std::string& fallback_stem,
    const std::string& extension,
    const std::string& default_root,
    const std::string& project_root = {}) {

    const std::string raw_path = NormalizeDataOutputPath(parameters);
    const std::string clean_extension =
        extension.empty() || extension.front() == '.'
            ? extension
            : "." + extension;
    const std::string default_filename =
        SanitizeExportFileStem(fallback_stem) + clean_extension;

    std::filesystem::path resolved;
    if (raw_path.empty()) {
        resolved = DefaultExportDirectory(default_root) / default_filename;
    } else {
        std::filesystem::path candidate(raw_path);
        std::error_code is_dir_error;
        const bool is_existing_directory =
            std::filesystem::is_directory(candidate, is_dir_error);
        if (is_existing_directory || HasTrailingDirectorySeparator(raw_path) ||
            !candidate.has_filename()) {
            resolved = candidate / default_filename;
        } else {
            resolved = candidate;
            if (!clean_extension.empty() && resolved.extension().empty()) {
                resolved += clean_extension;
            }
        }
    }

    const auto base_it = parameters.find("path_base");
    const bool project_base = base_it != parameters.end() && base_it->second == "project" &&
                              !raw_path.empty() && !project_root.empty();
    if (resolved.is_relative()) {
        resolved = project_base ? std::filesystem::path(project_root) / resolved
                                : DefaultExportDirectory(default_root) / resolved;
    }

    const auto parent = resolved.parent_path();
    if (!parent.empty()) {
        std::error_code create_error;
        std::filesystem::create_directories(parent, create_error);
        if (create_error) {
            spdlog::warn("Failed to create export directory '{}': {}",
                         parent.string(), create_error.message());
        }
    }

    return resolved.string();
}

std::string ParameterOrDefault(
    const std::map<std::string, std::string>& parameters,
    const char* key,
    const std::string& fallback = {}) {
    auto it = parameters.find(key);
    return it != parameters.end() ? it->second : fallback;
}

bool OptionalBooleanParameterOrDefault(
    const std::map<std::string, std::string>& parameters,
    const char* key,
    bool fallback) {
    auto it = parameters.find(key);
    if (it == parameters.end() || it->second.empty()) {
        return fallback;
    }

    bool parsed = false;
    return TryParseBooleanParameterValue(it->second, parsed) ? parsed : fallback;
}

int64_t OptionalIntegerParameterOrDefault(
    const std::map<std::string, std::string>& parameters,
    const char* key,
    int64_t fallback) {
    auto it = parameters.find(key);
    if (it == parameters.end() || it->second.empty()) {
        return fallback;
    }

    int64_t parsed = fallback;
    return TryParseInteger(it->second, parsed) ? parsed : fallback;
}

std::string NormalizeBinningMethod(const std::string& value) {
    const std::string method = ToLowerAscii(TrimString(value));
    if (method == "equal_frequency") {
        return "equal_freq";
    }
    return method.empty() ? "equal_width" : method;
}

const char* MissingRequiredParameter(
    const std::string& node_type,
    const std::optional<gui::NodeType>& type,
    const std::map<std::string, std::string>& parameters,
    const std::vector<const char*>& required_parameters) {
    if (node_type == "DataInput") {
        const auto source_it = parameters.find("source_type");
        const std::string source_type =
            (source_it != parameters.end() && !source_it->second.empty())
                ? ToLowerAscii(TrimString(source_it->second))
                : "file";
        if (source_type == "file") {
            return HasNonEmptyParameter(parameters, "file_path") ? nullptr : "file_path";
        }
        return nullptr;
    }

    if (node_type == "RenameColumns") {
        return (HasNonEmptyParameter(parameters, "mapping") ||
                HasNonEmptyParameter(parameters, "rename_map"))
            ? nullptr
            : "mapping";
    }

    if (node_type == "ExportCSV" || node_type == "ExportJSON" ||
        node_type == "ExportParquet" || node_type == "DataOutput") {
        return nullptr;
    }

    if (node_type == "DataConvert") {
        if (!HasNonEmptyParameter(parameters, "output_path")) {
            return "output_path";
        }
        return nullptr;
    }

    for (const char* parameter : required_parameters) {
        // One Properties does not show for these settings is not read.
        if (type && !ParameterShownFor(*type, parameter, parameters)) {
            continue;
        }
        if (!HasNonEmptyParameter(parameters, parameter)) {
            return parameter;
        }
    }

    return nullptr;
}

bool HasSupportedParameterValues(
    const std::string& node_type,
    const std::map<std::string, std::string>& parameters,
    const std::vector<PipelineAllowedParameterValuesRuntimeCapability>&
        allowed_parameter_values,
    const std::vector<PipelineIntegerParameterRuntimeCapability>&
        integer_parameters,
    const std::vector<PipelineFloatParameterRuntimeCapability>&
        float_parameters,
    std::string& error) {
    if (!ValidatePipelineRuntimeParameterCapabilities(
            node_type,
            parameters,
            allowed_parameter_values,
            integer_parameters,
            float_parameters,
            "PipelineExecutor",
            error)) {
        return false;
    }

    if (node_type == "TimeSeriesSplit") {
        const double train_ratio =
            FloatParameterOrDefault(parameters, "train_ratio", 0.8);
        const double val_ratio =
            FloatParameterOrDefault(parameters, "val_ratio", 0.1);
        const double test_ratio =
            FloatParameterOrDefault(parameters, "test_ratio", 0.1);
        if (train_ratio <= 0.0) {
            error = "TimeSeriesSplit train_ratio must be > 0";
            return false;
        }
        const double sum = train_ratio + val_ratio + test_ratio;
        if (std::fabs(sum - 1.0) > 0.01) {
            error = "TimeSeriesSplit ratios must sum to 1.0";
            return false;
        }
    }

    if (node_type == "RobustScaler") {
        const double quantile_min =
            FloatParameterOrDefault(parameters, "quantile_min", 25.0);
        const double quantile_max =
            FloatParameterOrDefault(parameters, "quantile_max", 75.0);
        if (quantile_max <= quantile_min) {
            error = "RobustScaler quantile_min must be less than quantile_max";
            return false;
        }
    }

    if (node_type == "HierarchicalCluster") {
        const auto linkage_it = parameters.find("linkage");
        const std::string linkage =
            (linkage_it != parameters.end() && !linkage_it->second.empty())
                ? ToLowerAscii(TrimString(linkage_it->second))
                : "ward";
        const auto metric_it = parameters.find("metric");
        const std::string metric =
            (metric_it != parameters.end() && !metric_it->second.empty())
                ? ToLowerAscii(TrimString(metric_it->second))
                : "euclidean";
        if (linkage == "ward" && metric != "euclidean") {
            error = "HierarchicalCluster linkage='ward' requires metric='euclidean'";
            return false;
        }
    }

    if (node_type == "Convolution1D") {
        auto kernel_it = parameters.find("kernel");
        if (kernel_it != parameters.end()) {
            bool saw_value = false;
            std::stringstream tokens(kernel_it->second);
            std::string token;
            while (std::getline(tokens, token, ',')) {
                double value = 0.0;
                if (!TryParseFiniteDouble(token, value)) {
                    error = "Convolution1D kernel must be a comma-separated list of finite numbers";
                    return false;
                }
                saw_value = true;
            }
            if (!saw_value) {
                error = "Convolution1D kernel must be a comma-separated list of finite numbers";
                return false;
            }
        }
    }

    if (node_type == "FilterDesigner") {
        const auto filter_type_it = parameters.find("filter_type");
        const std::string filter_type =
            (filter_type_it != parameters.end() &&
             !filter_type_it->second.empty())
                ? ToLowerAscii(TrimString(filter_type_it->second))
                : "lowpass";
        if (filter_type == "bandpass" || filter_type == "bandstop") {
            if (!HasNonEmptyParameter(parameters, "cutoff_high")) {
                error = "FilterDesigner " + filter_type +
                        " requires cutoff_high";
                return false;
            }
            const double cutoff =
                FloatParameterOrDefault(parameters, "cutoff", 0.1);
            const double cutoff_high =
                FloatParameterOrDefault(parameters, "cutoff_high", 0.0);
            if (cutoff_high <= cutoff) {
                error = "FilterDesigner " + filter_type +
                        " requires cutoff_high > cutoff";
                return false;
            }
        }
    }

    if (node_type == "StringManipulation") {
        const auto operation_it = parameters.find("operation");
        const std::string operation =
            (operation_it != parameters.end() && !operation_it->second.empty())
                ? ToLowerAscii(TrimString(operation_it->second))
                : "trim";
        if (operation == "replace" &&
            !HasNonEmptyParameter(parameters, "param1")) {
            error = "StringManipulation replace requires param1";
            return false;
        }
        if (operation == "substring") {
            const auto start_it = parameters.find("param1");
            const auto length_it = parameters.find("param2");
            if (start_it == parameters.end() || start_it->second.empty() ||
                !IsIntegerAtLeast(start_it->second, 1)) {
                error = "StringManipulation substring param1 must be an integer >= 1";
                return false;
            }
            if (length_it == parameters.end() || length_it->second.empty() ||
                !IsIntegerAtLeast(length_it->second, 0)) {
                error = "StringManipulation substring param2 must be an integer >= 0";
                return false;
            }
        }
    }

    if (node_type == "TableCropper") {
        const auto start_row_it = parameters.find("start_row");
        const auto end_row_it = parameters.find("end_row");
        const int64_t start_row =
            (start_row_it != parameters.end() && !start_row_it->second.empty())
                ? std::stoll(start_row_it->second)
                : 0;
        const int64_t end_row =
            (end_row_it != parameters.end() && !end_row_it->second.empty())
                ? std::stoll(end_row_it->second)
                : -1;
        if (end_row >= 0 && end_row < start_row) {
            error = "TableCropper end_row must be >= start_row";
            return false;
        }
    }

    if (node_type == "TextCleanNode" || node_type == "TextClean") {
        if (!ValidateOptionalBooleanParameter(
                parameters, node_type, "lowercase", error) ||
            !ValidateOptionalBooleanParameter(
                parameters, node_type, "remove_html", error) ||
            !ValidateOptionalBooleanParameter(
                parameters, node_type, "remove_special_chars", error) ||
            !ValidateOptionalBooleanParameter(
                parameters, node_type, "remove_stopwords", error)) {
            return false;
        }
        const auto mode_it = parameters.find("html_mode");
        const std::string mode = mode_it == parameters.end() || mode_it->second.empty() ? "legacy_tags" : mode_it->second;
        if (mode != "legacy_tags" && mode != "parsed_html") {
            error = node_type + " html_mode must be legacy_tags or parsed_html";
            return false;
        }
        if (mode == "parsed_html") {
            if (!HtmlDocumentParserAvailable()) {
                error = node_type + " parsed HTML unavailable: enable html-parser feature and CYXWIZ_ENABLE_HTML_PARSER";
                return false;
            }
            if (!OptionalBooleanParameterIsTrue(parameters,"remove_html") ||
                OptionalBooleanParameterIsTrue(parameters,"lowercase") ||
                OptionalBooleanParameterIsTrue(parameters,"remove_special_chars")) {
                error = node_type + " parsed_html requires Remove HTML=true, Lowercase=false and Normalize special characters=false; it preserves paragraph boundaries and punctuation";
                return false;
            }
        }
        const auto remove_stopwords_it = parameters.find("remove_stopwords");
        if (remove_stopwords_it != parameters.end() &&
            OptionalBooleanParameterIsTrue(parameters, "remove_stopwords")) {
            error = node_type + " remove_stopwords is not supported by PipelineExecutor";
            return false;
        }
    }

    if (node_type == "TextVectorize" &&
        HasNonEmptyParameter(parameters, "max_features")) {
        error = "TextVectorize max_features is not supported by the legacy PipelineExecutor path; use CountVectorizer or TFIDFVectorizer";
        return false;
    }

    if (node_type == "TextTokenizer") {
        if (!ValidateOptionalBooleanParameter(
                parameters, node_type, "lowercase", error) ||
            !ValidateOptionalBooleanParameter(
                parameters, node_type, "vocab_build_if_missing", error)) {
            return false;
        }
    }

    if (node_type == "TSWindow") {
        const auto stride_it = parameters.find("stride");
        if (stride_it != parameters.end() && !stride_it->second.empty() &&
            std::stoi(stride_it->second) != 1) {
            error = "TSWindow stride values other than 1 are not supported by PipelineExecutor";
            return false;
        }
    }

    if (node_type == "BinningNode" || node_type == "Binning") {
        const auto columns_it = parameters.find("columns");
        if (columns_it != parameters.end() &&
            columns_it->second.find(',') != std::string::npos) {
            error = node_type + " columns supports exactly one column";
            return false;
        }
    }

    if (node_type == "PolynomialFeaturesNode" ||
        node_type == "PolynomialFeatures") {
        const auto columns_it = parameters.find("columns");
        if (columns_it != parameters.end() &&
            columns_it->second.find(',') != std::string::npos) {
            error = node_type + " columns supports exactly one column";
            return false;
        }
    }

    if (node_type == "DataInput") {
        if (!ValidateOptionalBooleanParameter(
                parameters, node_type, "has_header", error) ||
            !ValidateOptionalBooleanParameter(
                parameters, node_type, "json_lines", error)) {
            return false;
        }

        const auto source_it = parameters.find("source_type");
        const std::string source_type =
            (source_it != parameters.end() && !source_it->second.empty())
                ? ToLowerAscii(TrimString(source_it->second))
                : "file";

        std::string file_type;
        if (!ResolveDataInputFormatAliases(
                parameters, file_type, error)) {
            return false;
        }
        if (source_type == "file") {
            const auto path = parameters.find("file_path");
            file_type = data_input::ResolveFormat(
                file_type, path == parameters.end() ? "" : path->second);
            if (!data_input::IsExecutable(file_type)) {
                error = data_input::UnsupportedReason(file_type, data_input::kHdf5BuildAvailable);
                return false;
            }
        }
        if (source_type == "file" &&
            (file_type == "csv" || file_type == "tsv")) {
            const auto delimiter_it = parameters.find("delimiter");
            const std::string delimiter =
                delimiter_it != parameters.end() && !delimiter_it->second.empty()
                    ? delimiter_it->second
                    : (file_type == "tsv" ? "\t" : ",");
            const auto decimal_it = parameters.find("decimal_point");
            const std::string decimal_point =
                decimal_it != parameters.end() && !decimal_it->second.empty()
                    ? decimal_it->second
                    : ".";
            if (delimiter.size() != 1 || decimal_point.size() != 1) {
                error =
                    "DataInput delimiter and decimal_point must each be one character";
                return false;
            }
            if (delimiter[0] == decimal_point[0]) {
                error =
                    "DataInput delimiter and decimal_point must be different";
                return false;
            }
        }
        const auto skip_rows_it = parameters.find("skip_rows");
        if (source_type == "file" && skip_rows_it != parameters.end() &&
            !skip_rows_it->second.empty() &&
            !IsIntegerAtLeast(skip_rows_it->second, 0)) {
            error = "DataInput skip_rows must be a non-negative integer";
            return false;
        }
        if (source_type == "file" && file_type == "txt") {
            PlainTextOptions text_options;
            if (!ReadPlainTextOptions(parameters, text_options, error)) return false;
        }
        if (source_type == "file" && file_type == "zip_text") {
            const auto member = parameters.find("archive_member");
            if (member == parameters.end() || member->second.empty()) {
                error = "DataInput ZIP text requires archive_member (exact path inside ZIP)";
                return false;
            }
        }
        const auto sheet_idx_it = parameters.find("sheet_idx");
        if (source_type == "file" && file_type == "excel" &&
            sheet_idx_it != parameters.end() && !sheet_idx_it->second.empty() &&
            !IsIntegerAtLeast(sheet_idx_it->second, 0)) {
            error = "DataInput sheet_idx must be a non-negative integer";
            return false;
        }
    }

    if (node_type == "DataOutput" || node_type == "SaveDataset") {
        auto format_it = parameters.find("format");
        auto file_type_it = parameters.find("file_type");
        if (format_it != parameters.end() && !format_it->second.empty() &&
            file_type_it != parameters.end() && !file_type_it->second.empty()) {
            const std::string format =
                ToLowerAscii(TrimString(format_it->second));
            const std::string file_type =
                ToLowerAscii(TrimString(file_type_it->second));
            if (format != file_type) {
                error = node_type + " format and file_type disagree";
                return false;
            }
        }
    }

    if (node_type == "DataConvert") {
        const auto skip_rows_it = parameters.find("skip_rows");
        if (skip_rows_it != parameters.end() && !skip_rows_it->second.empty()) {
            int64_t parsed = 0;
            if (!TryParseInteger(skip_rows_it->second, parsed) || parsed < 0 ||
                parsed > std::numeric_limits<int>::max()) {
                error = "DataConvert skip_rows must be an integer between 0 and INT_MAX";
                return false;
            }
        }
        const auto row_group_it = parameters.find("row_group_size");
        if (row_group_it != parameters.end() && !row_group_it->second.empty() &&
            !IsIntegerAtLeast(row_group_it->second, 1)) {
            error = "DataConvert row_group_size must be an integer >= 1";
            return false;
        }
        for (const char* bool_param : {"header", "has_header",
                                       "allow_newlines_in_values",
                                       "overwrite",
                                       "create_parent_dirs",
                                       "write_manifest"}) {
            if (!ValidateOptionalBooleanParameter(parameters, node_type,
                                                  bool_param, error)) {
                return false;
            }
        }
    }

    return true;
}

bool ValidateOptionalRoleColumnKind(
    const std::shared_ptr<arrow::Table>& table,
    const std::string& node_type,
    const std::map<std::string, std::string>& parameters,
    const char* parameter_name,
    const std::string& role,
    const std::string& kind,
    bool (*predicate)(const std::shared_ptr<arrow::DataType>&),
    std::string& error) {
    auto it = parameters.find(parameter_name);
    if (it == parameters.end() || it->second.empty()) {
        return true;
    }
    return RequireRoleColumnKind(table, node_type, it->second, role, kind,
                                 predicate, error);
}

bool ValidateOptionalRoleColumnExists(
    const std::shared_ptr<arrow::Table>& table,
    const std::string& node_type,
    const std::map<std::string, std::string>& parameters,
    const char* parameter_name,
    const std::string& role,
    std::string& error) {
    auto it = parameters.find(parameter_name);
    if (it == parameters.end() || it->second.empty()) {
        return true;
    }
    if (!table || !table->schema()) {
        error = node_type + ": input table schema is unavailable";
        return false;
    }
    if (table->schema()->GetFieldIndex(it->second) < 0) {
        error = node_type + ": " + role + " column '" + it->second +
                "' not found";
        return false;
    }
    return true;
}

bool ValidateTextOperatorInputSchema(
    const std::shared_ptr<arrow::Table>& table,
    const std::string& node_type,
    const std::map<std::string, std::string>& parameters,
    std::string& error) {
    const auto text_it = parameters.find("text_col");
    if (text_it == parameters.end() || text_it->second.empty()) {
        return true;
    }
    if (!RequireRoleColumnKind(table, node_type, text_it->second, "text",
                               "string/large_string", IsStringArrowType,
                               error)) {
        return false;
    }
    return ValidateOptionalRoleColumnKind(
        table, node_type, parameters, "label_col", "label",
        "string or numeric label", IsTextLabelArrowType, error);
}

bool ValidateRequiredRoleColumnKind(
    const std::shared_ptr<arrow::Table>& table,
    const std::string& node_type,
    const std::map<std::string, std::string>& parameters,
    const char* parameter_name,
    const std::string& role,
    const std::string& kind,
    bool (*predicate)(const std::shared_ptr<arrow::DataType>&),
    std::string& error) {
    auto it = parameters.find(parameter_name);
    if (it == parameters.end() || it->second.empty()) {
        return true;
    }
    return RequireRoleColumnKind(table, node_type, it->second, role, kind,
                                 predicate, error);
}

bool ValidateOptionalRoleColumnListKind(
    const std::shared_ptr<arrow::Table>& table,
    const std::string& node_type,
    const std::map<std::string, std::string>& parameters,
    const char* parameter_name,
    const std::string& role,
    const std::string& kind,
    bool (*predicate)(const std::shared_ptr<arrow::DataType>&),
    std::string& error) {
    auto it = parameters.find(parameter_name);
    if (it == parameters.end() || it->second.empty()) {
        return true;
    }

    const std::vector<std::string> columns = ParseCommaSeparatedNames(it->second);
    if (columns.empty()) {
        const std::string column_role =
            (role == "column") ? "columns" : role + " columns";
        error = node_type + ": no " + column_role + " were provided";
        return false;
    }
    for (const auto& column : columns) {
        if (!RequireRoleColumnKind(table, node_type, column, role, kind,
                                   predicate, error)) {
            return false;
        }
    }
    return true;
}

bool ValidateOptionalRoleColumnListExists(
    const std::shared_ptr<arrow::Table>& table,
    const std::string& node_type,
    const std::map<std::string, std::string>& parameters,
    const char* parameter_name,
    const std::string& role,
    std::string& error) {
    auto it = parameters.find(parameter_name);
    if (it == parameters.end() || it->second.empty()) {
        return true;
    }
    if (!table || !table->schema()) {
        error = node_type + ": input table schema is unavailable";
        return false;
    }

    const std::vector<std::string> columns =
        ParseCommaSeparatedNames(it->second);
    if (columns.empty()) {
        error = node_type + ": no " + role + " columns were provided";
        return false;
    }
    for (const auto& column : columns) {
        if (table->schema()->GetFieldIndex(column) < 0) {
            error = node_type + ": " + role + " column '" + column +
                    "' not found";
            return false;
        }
    }
    return true;
}

bool ValidateSignalColumnInputSchema(
    const std::shared_ptr<arrow::Table>& table,
    const std::string& node_type,
    const std::map<std::string, std::string>& parameters,
    std::string& error) {
    return ValidateRequiredRoleColumnKind(
        table, node_type, parameters, "signal_col", "signal", "numeric",
        IsNumericArrowType, error);
}

bool ValidateValueColumnInputSchema(
    const std::shared_ptr<arrow::Table>& table,
    const std::string& node_type,
    const std::map<std::string, std::string>& parameters,
    std::string& error) {
    return ValidateRequiredRoleColumnKind(
        table, node_type, parameters, "value_col", "value", "numeric",
        IsNumericArrowType, error);
}

// The IFFT node reads the FFT node's table: numeric `real` and `imag` columns.
bool ValidateIFFTInputSchema(const std::shared_ptr<arrow::Table>& table, std::string& error) {
    if (!table) {
        error = "IFFTNode input table is missing";
        return false;
    }
    for (const char* name : {"real", "imag"}) {
        const int index = table->schema()->GetFieldIndex(name);
        if (index < 0) {
            error = std::string("IFFTNode needs the FFT node's table: column '") + name + "' is missing";
            return false;
        }
        if (!IsNumericArrowType(table->schema()->field(index)->type())) {
            error = std::string("IFFTNode column '") + name + "' must be numeric";
            return false;
        }
    }
    return true;
}

bool ValidateTimeSeriesWindowInputSchema(
    const std::shared_ptr<arrow::Table>& table,
    const std::string& node_type,
    const std::map<std::string, std::string>& parameters,
    std::string& error) {
    if (!ValidateValueColumnInputSchema(table, node_type, parameters,
                                        error)) {
        return false;
    }
    if (!ValidateOptionalRoleColumnListKind(
            table, node_type, parameters, "feature_cols", "feature",
            "numeric", IsNumericArrowType, error)) {
        return false;
    }
    return ValidateOptionalRoleColumnKind(
        table, node_type, parameters, "time_col", "time", "numeric",
        IsNumericArrowType, error);
}

bool ValidateFeatureColumnsInputSchema(
    const std::shared_ptr<arrow::Table>& table,
    const std::string& node_type,
    const std::map<std::string, std::string>& parameters,
    std::string& error) {
    return ValidateOptionalRoleColumnListKind(
        table, node_type, parameters, "feature_cols", "feature", "numeric",
        IsNumericArrowType, error);
}

bool ValidateFeatureColumnsWithLabelInputSchema(
    const std::shared_ptr<arrow::Table>& table,
    const std::string& node_type,
    const std::map<std::string, std::string>& parameters,
    std::string& error) {
    if (!ValidateFeatureColumnsInputSchema(table, node_type, parameters,
                                           error)) {
        return false;
    }
    return ValidateOptionalRoleColumnExists(
        table, node_type, parameters, "label_col", "label", error);
}

bool ValidateNumericColumnsInputSchema(
    const std::shared_ptr<arrow::Table>& table,
    const std::string& node_type,
    const std::map<std::string, std::string>& parameters,
    std::string& error) {
    return ValidateOptionalRoleColumnListKind(
        table, node_type, parameters, "columns", "column", "numeric",
        IsNumericArrowType, error);
}

bool ValidateNumericColumnsWithLabelInputSchema(
    const std::shared_ptr<arrow::Table>& table,
    const std::string& node_type,
    const std::map<std::string, std::string>& parameters,
    std::string& error) {
    if (!ValidateNumericColumnsInputSchema(table, node_type, parameters,
                                           error)) {
        return false;
    }
    if (!ValidateOptionalRoleColumnExists(
            table, node_type, parameters, "label_col", "label", error)) {
        return false;
    }
    if (IsFittedColumnTransform(node_type) || node_type == "LogTransform") {
        return ValidateOptionalRoleColumnListExists(
            table, node_type, parameters, "exclude_columns", "excluded",
            error);
    }
    return true;
}

bool ValidateOutlierDetectorInputSchema(
    const std::shared_ptr<arrow::Table>& table,
    const std::string& node_type,
    const std::map<std::string, std::string>& parameters,
    std::string& error) {
    const auto columns_it = parameters.find("columns");
    if (columns_it != parameters.end() &&
        ToLowerAscii(TrimString(columns_it->second)) == "all") {
        return ValidateOptionalRoleColumnExists(
            table, node_type, parameters, "label_col", "label", error);
    }
    return ValidateNumericColumnsWithLabelInputSchema(table, node_type,
                                                     parameters, error);
}

bool ValidateCategoricalColumnsInputSchema(
    const std::shared_ptr<arrow::Table>& table,
    const std::string& node_type,
    const std::map<std::string, std::string>& parameters,
    std::string& error) {
    return ValidateOptionalRoleColumnListKind(
        table, node_type, parameters, "columns", "categorical",
        "string/large_string", IsStringArrowType, error);
}

bool ValidatePCAInputSchema(
    const std::shared_ptr<arrow::Table>& table,
    const std::string& node_type,
    const std::map<std::string, std::string>& parameters,
    std::string& error) {
    if (!ValidateFeatureColumnsInputSchema(table, node_type, parameters,
                                           error)) {
        return false;
    }
    return ValidateOptionalRoleColumnKind(
        table, node_type, parameters, "label_col", "label",
        "string or numeric label", IsTextLabelArrowType, error);
}

bool ValidateLinearRegressionInputSchema(
    const std::shared_ptr<arrow::Table>& table,
    const std::string& node_type,
    const std::map<std::string, std::string>& parameters,
    std::string& error) {
    if (!ValidateFeatureColumnsInputSchema(table, node_type, parameters,
                                           error)) {
        return false;
    }
    return ValidateRequiredRoleColumnKind(
        table, node_type, parameters, "target_col", "target", "numeric",
        IsNumericArrowType, error);
}

bool ValidatePolynomialRegressionInputSchema(
    const std::shared_ptr<arrow::Table>& table,
    const std::string& node_type,
    const std::map<std::string, std::string>& parameters,
    std::string& error) {
    if (!ValidateRequiredRoleColumnKind(
            table, node_type, parameters, "feature_col", "feature",
            "numeric", IsNumericArrowType, error)) {
        return false;
    }
    return ValidateRequiredRoleColumnKind(
        table, node_type, parameters, "target_col", "target", "numeric",
        IsNumericArrowType, error);
}

bool ValidateTargetEncoderInputSchema(
    const std::shared_ptr<arrow::Table>& table,
    const std::string& node_type,
    const std::map<std::string, std::string>& parameters,
    std::string& error) {
    if (!ValidateCategoricalColumnsInputSchema(table, node_type, parameters,
                                               error)) {
        return false;
    }
    return ValidateRequiredRoleColumnKind(
        table, node_type, parameters, "target_col", "target", "numeric",
        IsNumericArrowType, error);
}

bool ValidatePipelineOperatorInputSchema(
    const std::shared_ptr<arrow::Table>& table,
    const std::string& node_type,
    const std::map<std::string, std::string>& parameters,
    gui::NodeType type,
    std::string& error) {
    switch (type) {
        case gui::NodeType::TextTokenizer:
        case gui::NodeType::CountVectorizer:
        case gui::NodeType::TFIDFVectorizer:
        case gui::NodeType::SentimentAnalyzer:
            return ValidateTextOperatorInputSchema(table, node_type,
                                                   parameters, error);
        case gui::NodeType::IFFTNode:
            return ValidateIFFTInputSchema(table, error);
        case gui::NodeType::FFTNode:
        case gui::NodeType::Convolution1D:
        case gui::NodeType::FilterDesigner:
        case gui::NodeType::WaveletTransform:
        case gui::NodeType::TimeSeriesDecomposition:
        case gui::NodeType::ACFNode:
        case gui::NodeType::PACFNode:
        case gui::NodeType::StationarityTest:
        case gui::NodeType::SeasonalityDetector:
        case gui::NodeType::ARIMAForecaster:
        case gui::NodeType::ExponentialSmoothing:
            return ValidateSignalColumnInputSchema(table, node_type,
                                                   parameters, error);
        case gui::NodeType::TimeSeriesWindow:
            return ValidateTimeSeriesWindowInputSchema(table, node_type,
                                                       parameters, error);
        case gui::NodeType::TimeSeriesFeatures:
        case gui::NodeType::Differencing:
            return ValidateValueColumnInputSchema(table, node_type,
                                                  parameters, error);
        case gui::NodeType::StandardScaler:
        case gui::NodeType::MinMaxScaler:
        case gui::NodeType::RobustScaler:
        case gui::NodeType::MaxAbsScaler:
        case gui::NodeType::QuantileTransform:
        case gui::NodeType::PowerTransform:
        case gui::NodeType::LogTransform:
            return ValidateNumericColumnsWithLabelInputSchema(
                table, node_type, parameters, error);
        case gui::NodeType::OutlierDetector:
            return ValidateOutlierDetectorInputSchema(table, node_type,
                                                      parameters, error);
        case gui::NodeType::PCANode:
            return ValidatePCAInputSchema(table, node_type, parameters,
                                          error);
        case gui::NodeType::KMeansCluster:
        case gui::NodeType::DBSCANCluster:
        case gui::NodeType::HierarchicalCluster:
        case gui::NodeType::GMMCluster:
        case gui::NodeType::TSNENode:
        case gui::NodeType::UMAPNode:
            return ValidateFeatureColumnsWithLabelInputSchema(
                table, node_type, parameters, error);
        case gui::NodeType::LinearRegressionNode:
            return ValidateLinearRegressionInputSchema(table, node_type,
                                                       parameters, error);
        case gui::NodeType::PolynomialRegressionNode:
            return ValidatePolynomialRegressionInputSchema(
                table, node_type, parameters, error);
        case gui::NodeType::LabelEncoder:
            return ValidateRequiredRoleColumnKind(
                table, node_type, parameters, "column", "column",
                "string/large_string", IsStringArrowType, error);
        case gui::NodeType::OrdinalEncoder:
            return ValidateCategoricalColumnsInputSchema(table, node_type,
                                                         parameters, error);
        case gui::NodeType::TargetEncoder:
            return ValidateTargetEncoderInputSchema(table, node_type,
                                                    parameters, error);
        default:
            return true;
    }
}

} // namespace

PipelineExecutor::PipelineExecutor()
    : executing_(false)
    , progress_(0.0f)
    , stop_requested_(false)
    , cancel_requested_(false)
    , deployment_ready_(false)
{
    // Steps that build SQL (FilterRows, SortRows, Join, GroupBy, ...) run it
    // like the SQL step: RunStepSql, one restricted DuckDB per step.
}

void PipelineExecutor::ReleaseNodes(const std::set<int>& node_ids, const std::set<std::string>& keep) {
    if (node_ids.empty()) return;
    std::set<std::string> release;
    {
        std::lock_guard<std::mutex> lock(owned_mutex_);
        // Move only the retiring outputs into the candidate set. A pass-through
        // result can also belong to a live node or a user-named output.
        for (int id : node_ids) {
            auto it = owned_names_.find(id);
            if (it == owned_names_.end() || kept_nodes_.count(id)) continue;
            release.merge(it->second);
            owned_names_.erase(it);
        }
        for (const auto& [id, names] : owned_names_) {
            if (release.empty()) break;
            for (const auto& name : names) release.erase(name);
        }
        for (int id : node_ids) {
            if (kept_nodes_.erase(id)) owned_names_.erase(id);
        }
        if (!keep.empty()) std::erase_if(release, [&](const auto& name) { return keep.contains(name); });
    }
    {
        std::lock_guard<std::mutex> lock(node_run_facts_mutex_);
        for (int id : node_ids) {
            node_run_facts_.erase(id);
            fact_inputs_.erase(id);
            node_started_seconds_.erase(id);
        }
    }
    for (const int id : node_ids) {
        run_cache_.erase(id);
        last_node_results_.erase(id);
        last_model_artifacts_.erase(id);
    }
    for (auto it = last_node_pin_results_.begin(); it != last_node_pin_results_.end();)
        it = node_ids.count(it->first.first) ? last_node_pin_results_.erase(it) : std::next(it);
    if (!release.empty()) {
        // The in-memory copy of a released input goes with it.
        static const std::string kAdmitted = "_in_memory";
        std::lock_guard<std::mutex> lock(step_files_mutex_);
        for (auto it = admitted_inputs_.begin(); it != admitted_inputs_.end();) {
            const std::string source = it->size() > kAdmitted.size() ? it->substr(0, it->size() - kAdmitted.size()) : "";
            if (release.count(source) && !keep.count(*it)) {
                release.insert(*it);
                it = admitted_inputs_.erase(it);
            } else {
                ++it;
            }
        }
    }
    auto& registry = DataRegistry::Instance();
    for (const auto& name : release) registry.UnregisterTabularDataset(name);
    if (!release.empty()) {
        spdlog::debug("[Pipeline] Released {} dataset(s) of {} node(s) that left the graph", release.size(),
                      node_ids.size());
        RemoveUnusedStepFiles();
    }
}

void PipelineExecutor::ReleaseAll(const std::set<std::string>& keep) {
    std::set<int> ids;
    {
        std::lock_guard<std::mutex> lock(owned_mutex_);
        for (const auto& [id, names] : owned_names_) ids.insert(id);
    }
    for (const auto& [id, cache] : run_cache_) ids.insert(id);
    ReleaseNodes(ids, keep);
    // Ownership may have been handed to a different executor. Forget the
    // local snapshot even for uncached outputs that no longer have an owner here.
    last_node_results_.clear();
    last_node_pin_results_.clear();
    last_model_artifacts_.clear();
    // Failed nodes and exports can have facts without an owned dataset.
    {
        std::lock_guard<std::mutex> lock(node_run_facts_mutex_);
        node_run_facts_.clear();
        fact_inputs_.clear();
        node_started_seconds_.clear();
    }
    std::vector<std::string> admitted;
    {
        std::lock_guard<std::mutex> lock(step_files_mutex_);
        for (auto it = admitted_inputs_.begin(); it != admitted_inputs_.end();) {
            if (keep.count(*it)) {
                ++it;
            } else {
                admitted.push_back(*it);
                it = admitted_inputs_.erase(it);
            }
        }
    }
    for (const auto& name : admitted) DataRegistry::Instance().UnregisterTabularDataset(name);
    if (!admitted.empty()) RemoveUnusedStepFiles();
}

std::set<std::string> PipelineExecutor::OwnedNames() {
    std::set<std::string> names;
    {
        std::lock_guard<std::mutex> lock(owned_mutex_);
        for (const auto& [id, owned] : owned_names_)
            if (!kept_nodes_.count(id)) names.insert(owned.begin(), owned.end());
    }
    std::lock_guard<std::mutex> lock(step_files_mutex_);
    names.insert(admitted_inputs_.begin(), admitted_inputs_.end());
    return names;
}

void PipelineExecutor::ReleaseAdmittedInputs() {
    std::vector<std::string> admitted;
    {
        std::lock_guard<std::mutex> lock(step_files_mutex_);
        admitted.swap(admitted_inputs_);
    }
    for (const auto& name : admitted) DataRegistry::Instance().UnregisterTabularDataset(name);
    if (!admitted.empty()) RemoveUnusedStepFiles();
}

void PipelineExecutor::AdoptOwnership(PipelineExecutor& from) {
    if (&from == this) return;
    std::map<int, std::set<std::string>> owned;
    std::set<int> kept;
    {
        std::lock_guard<std::mutex> lock(from.owned_mutex_);
        owned.swap(from.owned_names_);
        kept.swap(from.kept_nodes_);
    }
    std::vector<std::string> admitted;
    {
        std::lock_guard<std::mutex> lock(from.step_files_mutex_);
        admitted.swap(from.admitted_inputs_);
    }
    {
        std::lock_guard<std::mutex> lock(owned_mutex_);
        for (auto& [id, names] : owned) owned_names_[id].merge(names);
        kept_nodes_.merge(kept);
    }
    std::lock_guard<std::mutex> lock(step_files_mutex_);
    for (auto& name : admitted)
        if (std::find(admitted_inputs_.begin(), admitted_inputs_.end(), name) == admitted_inputs_.end())
            admitted_inputs_.push_back(std::move(name));
}

PipelineExecutor::~PipelineExecutor() {
    // Result files a dataset still uses stay until the next prune.
    RemoveUnusedStepFiles();
}

bool PipelineExecutor::ExecutePipeline(const std::string& pipeline_json) {
    if (executing_) {
        Error() = errors::FormatError(
            errors::Runtime::InvalidState,
            "Pipeline is already executing");
        return false;
    }

    // Operators compute on ArrayFire; run them on the selected device whichever
    // thread executes the pipeline (a task worker starts on ArrayFire's default).
    Device::ActivateProcessDeviceOnThisThread();

    executing_ = true;
    progress_ = 0.0f;
    stop_requested_ = false;
    cancel_requested_ = false;
    Error() = "";
    current_status_ = "Starting pipeline execution...";
    deployment_ready_ = false;
    deployment_dataset_.clear();
    for (const auto& name : admitted_inputs_) DataRegistry::Instance().UnregisterTabularDataset(name);
    admitted_inputs_.clear();
    RemoveUnusedStepFiles();

    spdlog::info("[Pipeline] Starting pipeline execution");

    // Parse pipeline
    std::vector<Node> nodes;
    if (!ParsePipeline(pipeline_json, nodes)) {
        const std::string parse_error = Error().empty()
            ? "Failed to parse pipeline"
            : "Failed to parse pipeline: " + Error();
        ReportError(parse_error);
        executing_ = false;
        NotifyCompletion(false);
        return false;
    }

    source_node_ids_.clear();
    for (const auto& node : nodes)
        if (node.type == "DataInput" || node.type == "FileInput") source_node_ids_.insert(node.id);
    // The first step after each Data Input that learns from the Train rows
    // (nearest first), for a split that cannot mark them.
    learning_step_after_.clear();
    if (split_policy_) {
        std::unordered_map<int, const Node*> by_id;
        for (const auto& node : nodes) by_id.emplace(node.id, &node);
        for (const int source : source_node_ids_) {
            std::set<int> seen{source};
            std::queue<int> pending;
            pending.push(source);
            while (!pending.empty() && !learning_step_after_.count(source)) {
                const auto at = by_id.find(pending.front());
                pending.pop();
                if (at == by_id.end()) continue;
                for (const int next : at->second->outputs) {
                    const auto step = by_id.find(next);
                    if (!seen.insert(next).second || step == by_id.end()) continue;
                    const Node& step_node = *step->second;
                    if (step_node.runtime_type && PipelineStepLearnsFromTrainRows(*step_node.runtime_type) &&
                        !IsTransformOnly(step_node.parameters)) {
                        learning_step_after_.emplace(source, step_node.name);
                        break;
                    }
                    pending.push(next);
                }
            }
        }
    }

    if (!ResolveAutomaticPreprocessingStatePaths(nodes)) {
        ReportError(Error().empty()
                        ? "Failed to resolve preprocessing artifact paths"
                        : Error());
        executing_ = false;
        NotifyCompletion(false);
        return false;
    }
    // Each fitting node keeps only its latest values file (fitted_state_link.h):
    // when the run ends, the files it saved replace the ones saved before.
    const std::string fitted_state_run = fitted_state_run_;
    // A node's kept result hands on its values file (its Transform Only
    // copies read it): busy until this run ends, though an earlier run saved it.
    std::vector<std::string> kept_files;
    for (const auto& node : nodes)
        if (const auto cache = run_cache_.find(node.id); cache != run_cache_.end() && !cache->second.model_artifact.empty())
            kept_files.push_back(cache->second.model_artifact);
    const uint64_t fitted_state_handle = BeginFittedStateRun(fitted_state_run, kept_files);
    const auto end_fitted_state_run = [this, fitted_state_handle, &nodes](void*) {
        // Held before the run ends, so nothing ending in between replaces them.
        if (hold_fitted_states_) {
            std::vector<std::shared_ptr<void>> held;
            for (const auto& [id, facts] : GetNodeRunFacts())
                if (!facts.fitted_state.empty()) held.push_back(HoldFittedStateFile(facts.fitted_state));
            held_fitted_states_ = std::move(held);
        }
        std::vector<std::string> saved, named;
        for (const auto& node : nodes) {
            const auto path = node.parameters.find("state_path");
            if (path == node.parameters.end() || path->second.empty()) continue;
            std::error_code error;
            if (!node.automatic_parameters.count("state_path")) named.push_back(path->second);
            else if (std::filesystem::is_regular_file(FittedStateIoPath(path->second), error)) saved.push_back(path->second);
        }
        EndFittedStateRun(fitted_state_handle, saved, named);
    };
    std::unique_ptr<void, decltype(end_fitted_state_run)> end_run(this, end_fitted_state_run);

    UpdateProgress(0.1f, "Pipeline parsed successfully");

    // Validate pipeline
    if (!ValidatePipeline(nodes)) {
        const std::string validation_error = Error().empty()
            ? "Pipeline validation failed"
            : "Pipeline validation failed: " + Error();
        ReportError(validation_error);
        executing_ = false;
        NotifyCompletion(false);
        return false;
    }

    UpdateProgress(0.2f, "Pipeline validated");

    // Phase 8: Mark nodes that need execution (lazy evaluation)
    RestoreRunCache(nodes);
    MarkDirtyNodes(nodes);

    int nodes_to_execute = 0;
    for (const auto& node : nodes) {
        if (node.needs_execution) {
            nodes_to_execute++;
        }
    }

    spdlog::debug("[Pipeline] Lazy evaluation: {} of {} nodes need execution",
                 nodes_to_execute, nodes.size());
    UpdateProgress(0.25f, "Marked " + std::to_string(nodes_to_execute) + " nodes for execution");

    // Phase 8: Use parallel execution instead of sequential
    if (!ExecuteParallel(nodes)) {
        executing_ = false;
        NotifyCompletion(false);
        return false;
    }

    executing_ = false;
    UpdateProgress(1.0f, "Pipeline execution completed");

    // Deployment status is set inside ExecuteParallel
    NotifyCompletion(true);

    spdlog::info("[Pipeline] Pipeline execution completed successfully");
    return true;
}

void PipelineExecutor::StopExecution() {
    if (executing_) {
        stop_requested_ = true;
        spdlog::info("[Pipeline] Stop requested for pipeline execution");
    }
}

void PipelineExecutor::SetOperatorFiguresCallback(std::function<void(const OperatorFigures&)> callback) {
    operator_figures_callback_ = std::move(callback);
}

void PipelineExecutor::SetProgressCallback(std::function<void(float, const std::string&)> callback) {
    progress_callback_ = std::move(callback);
}

void PipelineExecutor::SetNodeExecutionCallback(
    std::function<void(int, PipelineNodeExecutionEvent, const std::string&)> callback) {
    node_execution_callback_ = std::move(callback);
}

std::map<int, PipelineNodeRunFacts> PipelineExecutor::GetNodeRunFacts() const {
    std::lock_guard<std::mutex> lock(node_run_facts_mutex_);
    return node_run_facts_;
}

void PipelineExecutor::SyncNodeRunFacts(std::map<int, PipelineNodeRunFacts>& destination) const {
    std::lock_guard<std::mutex> lock(node_run_facts_mutex_);
    for (const auto& [id, facts] : node_run_facts_) {
        const auto [it, inserted] = destination.try_emplace(id, facts);
        if (inserted) continue;
        if (it->second.completion_id != facts.completion_id) it->second = facts;
        else it->second.stale = facts.stale;
    }
}

void PipelineExecutor::InvalidateDownstreamFacts(const std::vector<Node>& nodes) {
    // The submitted graph can stop at Run step. Walk the previous edges once
    // so omitted descendants never show a previous pass or table as current.
    std::lock_guard<std::mutex> lock(node_run_facts_mutex_);
    if (fact_inputs_.empty()) return;
    std::queue<int> pending;
    for (const auto& node : nodes)
        if (node.needs_execution) pending.push(node.id);
    if (pending.empty()) return;

    std::unordered_map<int, std::vector<int>> consumers;
    for (const auto& [id, inputs] : fact_inputs_)
        for (int input : inputs) consumers[input].push_back(id);
    while (!pending.empty()) {
        const auto it = consumers.find(pending.front());
        pending.pop();
        if (it == consumers.end()) continue;
        for (int id : it->second) {
            const auto result = node_run_facts_.find(id);
            if (result == node_run_facts_.end() || result->second.stale) continue;
            result->second.stale = true;
            pending.push(id);
        }
    }
}

void PipelineExecutor::RecordNodeRunFacts(const Node& node,
                                          PipelineNodeExecutionEvent event,
                                          const std::string& output_dataset,
                                          const std::string& outcome,
                                          const std::string& error,
                                          const std::string& written_path,
    const std::string& fitted_state,
    const std::map<int, std::string>& pin_outputs,
    const std::optional<StepSqlRecord>& sql) {
    const double now = std::chrono::duration<double>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    std::lock_guard<std::mutex> lock(node_run_facts_mutex_);
    if (event == PipelineNodeExecutionEvent::Executing) {
        node_started_seconds_[node.id] = now;
        return;
    }
    if (event != PipelineNodeExecutionEvent::Completed &&
        event != PipelineNodeExecutionEvent::Error) {
        return;
    }
    PipelineNodeRunFacts facts;
    facts.output_dataset = output_dataset;
    facts.outcome = outcome;
    facts.error = error;
    facts.written_path = written_path;
    facts.fitted_state = fitted_state;
    facts.pin_outputs = pin_outputs;
    facts.sql = sql;
    // Properties shows the latest values of any run, this one's included.
    if (!fitted_state.empty() && node.runtime_type)
        NoteLatestFittedState(node.id, *node.runtime_type, fitted_state);
    if (const auto started = node_started_seconds_.find(node.id);
        started != node_started_seconds_.end()) {
        facts.seconds = now - started->second;
        node_started_seconds_.erase(started);
    }
    if (!output_dataset.empty()) {
        if (const auto table = DataRegistry::Instance().GetTableRef(output_dataset)) {
            facts.rows = table->rows;
            facts.columns = table->columns;
        }
    }
    const std::time_t wall = std::time(nullptr);
    std::tm local{};
#if defined(_WIN32)
    localtime_s(&local, &wall);
#else
    localtime_r(&wall, &local);
#endif
    std::ostringstream clock;
    clock << std::put_time(&local, "%H:%M:%S");
    facts.finished_at = clock.str();
    facts.finished_unix_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
    // Several completions can share a second, including across executors.
    // Record only a fresh result. A reused cache entry retains its identity.
    static std::atomic<uint64_t> next_completion{1};
    facts.completion_id = next_completion.fetch_add(1, std::memory_order_relaxed);
    auto& inputs = fact_inputs_[node.id];
    inputs = node.inputs;
    for (int id : node.supplied_inputs)
        if (id >= 0) inputs.push_back(id);
    node_run_facts_[node.id] = std::move(facts);
}

void PipelineExecutor::SetCompletionCallback(std::function<void(bool)> callback) {
    completion_callback_ = callback;
}

void PipelineExecutor::RequestCancel() {
    cancel_requested_ = true;
    {
        std::lock_guard<std::mutex> lock(active_sql_mutex_);
        for (SqlTransform* sql : active_sql_) sql->Interrupt();
    }
    spdlog::info("[Pipeline] Cancellation requested");
}

bool PipelineExecutor::ExecuteSqlTransform(const Node& node, ExecutionContext& ctx) {
    const auto param = [&node](const char* key) {
        const auto it = node.parameters.find(key);
        return it == node.parameters.end() ? std::string() : it->second;
    };
    if (param(kSqlContractParameter) != kSqlContractVersion) {
        ReportError("SQLQuery '" + node.name + "' has no sql_contract_version=1: it is an older "
                    "source-shaped SQL node and is not executed. Recreate it as a SQL step "
                    "(one input table, read-only SELECT).");
        return false;
    }
    // One named table per input pin, in pin order (C2). A single input keeps
    // the older link form that carries no pin index.
    const auto aliases = SqlStepInputAliases(node.parameters);
    if (aliases.empty() || aliases.size() > kSqlMaxInputs) {
        ReportError("SQL step '" + node.name + "': takes 1 to " + std::to_string(kSqlMaxInputs) +
                    " named inputs, got " + std::to_string(aliases.size()));
        return false;
    }
    std::vector<StepSqlInput> inputs;
    int64_t input_rows = 0;
    auto& registry = DataRegistry::Instance();
    for (size_t pin = 0; pin < aliases.size(); ++pin) {
        const std::string dataset_name = aliases.size() == 1
            ? GetInputDatasetName(node, ctx)
            : GetInputDatasetForPin(node, ctx, static_cast<int>(pin));
        if (dataset_name.empty()) {
            return false;
        }
        const auto table = registry.GetTableRef(dataset_name);
        if (!table) {
            ReportError("SQL step '" + node.name + "': input '" + aliases[pin] + "' dataset '" +
                        dataset_name + "' is not a table");
            return false;
        }
        input_rows += table->rows;
        inputs.push_back({aliases[pin], dataset_name});
    }

    const std::string output_dataset_name = "ds_sql_" + std::to_string(node.id);
    if (!RunStepSql(node, ctx, inputs, param(kSqlQueryParameter), output_dataset_name, true,
                    "SQL step '" + node.name + "': ")) {
        return false;
    }
    ctx.node_results[node.id] = output_dataset_name;
    const auto output = registry.GetTableRef(output_dataset_name);
    spdlog::info("[Pipeline] SQL step '{}': {} input(s), {} rows in -> {} rows, {} columns{}",
                 node.name, inputs.size(), input_rows, output ? output->rows : 0, output ? output->columns : 0,
                 output && output->kind == TableRef::Kind::Parquet ? " (on disk)" : "");
    return true;
}

bool PipelineExecutor::ParsePipeline(const std::string& pipeline_json,
                                    std::vector<Node>& nodes) {
    try {
        auto j = nlohmann::json::parse(pipeline_json);

        struct PendingInputLink {
            int start_node = -1;
            std::optional<int> start_pin_index;
            std::optional<int> end_pin_index;
        };
        std::map<int, std::vector<PendingInputLink>> pending_inputs;
        std::unordered_map<int, size_t> by_id;
        by_id.reserve(j["nodes"].size());
        nodes.reserve(j["nodes"].size());

        graph_path_ = j.value("graph", std::string());
        split_policy_ = TrainingSplitPolicyFromJson(j);
        split_policy_key_ = split_policy_ ? TrainingSplitPolicyJson(*split_policy_).dump() : std::string();
        for (const auto& node_json : j["nodes"]) {
            Node node;
            node.id = node_json["id"];
            node.type = node_json["type"];
            node.runtime_type = ResolvePipelineRuntimeNodeType(node.type);
            node.name = node_json["name"];
            node.parameters = node_json["parameters"].get<std::map<std::string, std::string>>();
            node.recipe = node_json.value("recipe", std::string());
            if (node.runtime_type.has_value()) {
                CanonicalizePipelineParameterAliases(
                    *node.runtime_type, node.parameters);
            }
            if (!by_id.emplace(node.id, nodes.size()).second) {
                Error() = errors::FormatError(errors::Runtime::PipelineMalformed,
                                             "Pipeline contains duplicate node id: " + std::to_string(node.id));
                return false;
            }
            nodes.push_back(std::move(node));
        }

        // Build input/output connections
        for (const auto& link_json : j["links"]) {
            int start_node = link_json["start_node"];
            int end_node = link_json["end_node"];

            const auto start_it = by_id.find(start_node);
            const auto end_it = by_id.find(end_node);
            if (start_it == by_id.end()) {
                Error() = errors::FormatError(
                    errors::Runtime::PipelineMalformed,
                    "Link references missing start node id: " +
                        std::to_string(start_node));
                return false;
            }
            if (end_it == by_id.end()) {
                Error() = errors::FormatError(
                    errors::Runtime::PipelineMalformed,
                    "Link references missing end node id: " +
                        std::to_string(end_node));
                return false;
            }

            nodes[start_it->second].outputs.push_back(end_node);
            PendingInputLink pending;
            pending.start_node = start_node;
            if (link_json.contains("start_pin_index") &&
                link_json["start_pin_index"].is_number_integer()) {
                pending.start_pin_index =
                    link_json["start_pin_index"].get<int>();
            }
            if (link_json.contains("end_pin_index") &&
                link_json["end_pin_index"].is_number_integer()) {
                pending.end_pin_index =
                    link_json["end_pin_index"].get<int>();
            } else if (link_json.contains("end_pin") &&
                       link_json["end_pin"].is_number_integer()) {
                // Backward-compatible support for older headless snapshots.
                pending.end_pin_index = link_json["end_pin"].get<int>();
            }
            pending_inputs[end_node].push_back(std::move(pending));
        }

        for (auto& [end_node, inputs] : pending_inputs) {
            std::set<int> seen_pins;
            bool all_pinned = !inputs.empty();
            for (const auto& input : inputs) {
                all_pinned = all_pinned && input.end_pin_index.has_value();
                if (input.end_pin_index.has_value() &&
                    !seen_pins.insert(*input.end_pin_index).second) {
                    Error() = errors::FormatError(
                        errors::Runtime::PipelineMalformed,
                        "Node " + std::to_string(end_node) +
                            " has multiple links targeting input pin " +
                            std::to_string(*input.end_pin_index));
                    return false;
                }
            }
            if (all_pinned) {
                std::stable_sort(
                    inputs.begin(), inputs.end(),
                    [](const PendingInputLink& lhs,
                       const PendingInputLink& rhs) {
                        return *lhs.end_pin_index < *rhs.end_pin_index;
                    });
            }

            auto* end_it = &nodes[by_id.at(end_node)];
            for (const auto& input : inputs) {
                end_it->inputs.push_back(input.start_node);
                end_it->input_links.push_back({
                    input.start_node,
                    input.start_pin_index,
                    input.end_pin_index});
            }
            // PartitionedSource appends supplied rows only outside a fold.
            // Keep these edges separate from the ordered SQL/operator pins.
            if (split_policy_ && split_policy_->Supplies() && !split_policy_->fold &&
                std::find(end_it->inputs.begin(), end_it->inputs.end(), split_policy_->training_input) != end_it->inputs.end()) {
                end_it->supplied_inputs = {split_policy_->validation_input, split_policy_->test_input};
                for (int id : end_it->supplied_inputs) {
                    if (id >= 0 && !by_id.count(id)) {
                        Error() = "Missing supplied split input " + std::to_string(id);
                        return false;
                    }
                }
            }
        }

        return true;

    } catch (const std::exception& e) {
        Error() = errors::FormatError(
            errors::Runtime::PipelineMalformed,
            "JSON parse error",
            e.what());
        return false;
    }
}

bool PipelineExecutor::ResolveAutomaticPreprocessingStatePaths(
    std::vector<Node>& nodes) {
    const auto now = std::chrono::system_clock::now();
    const auto timestamp = std::chrono::system_clock::to_time_t(now);
    const auto milliseconds =
        std::chrono::duration_cast<std::chrono::milliseconds>(
            now.time_since_epoch()) % 1000;
    std::tm local_time{};
#ifdef _WIN32
    localtime_s(&local_time, &timestamp);
#else
    localtime_r(&timestamp, &local_time);
#endif
    std::ostringstream run_id;
    run_id << "pipeline-"
           << std::put_time(&local_time, "%Y%m%d-%H%M%S")
           << '-' << std::setfill('0') << std::setw(3)
           << milliseconds.count();

    // No project open: the user's no-project folder, never the working folder.
    const std::filesystem::path artifact_root = artifact_root_.empty()
        ? RequireNoProjectRunDir("artifacts")
        : std::filesystem::path(artifact_root_);

    fitted_state_run_ = (artifact_root / "preprocessing" / run_id.str()).string();
    const auto node_slug = [](const Node& node, const std::string& fallback) {
        std::string slug = node.name.empty() ? node.type : node.name;
        std::transform(slug.begin(), slug.end(), slug.begin(),
                       [](unsigned char c) {
                           return std::isalnum(c)
                               ? static_cast<char>(std::tolower(c))
                               : '_';
                       });
        while (!slug.empty() && slug.back() == '_') {
            slug.pop_back();
        }
        return slug.empty() ? fallback : slug;
    };

    for (auto& node : nodes) {
        // A run that keeps its files under its roots: the step's own output
        // path is not used, so the default (under the roots) is. The model
        // and vectors writers below take their default the same way.
        if (keep_writes_under_roots_) {
            if (node.type == "DataOutput" || node.type == "ExportCSV" || node.type == "ExportJSON" ||
                node.type == "ExportParquet") {
                node.parameters.erase("file_path");
                node.parameters.erase("path");
            }
            if (node.type == "DataConvert") {
                const std::filesystem::path configured(ParameterOrDefault(node.parameters, "output_path", ""));
                node.parameters["output_path"] =
                    (DefaultExportDirectory(export_root_) / configured.filename()).string();
            }
        }
        if (node.type == "LinearRegressionNode" ||
            node.type == "PolynomialRegressionNode") {
            const std::string configured_path = TrimString(
                ParameterOrDefault(node.parameters, "model_path", ""));
            if (configured_path.empty() || keep_writes_under_roots_) {
                const auto path = artifact_root / "regression" /
                    run_id.str() /
                    (std::to_string(node.id) + "_" +
                     node_slug(node, "regression") +
                     ".cyxregression.json");
                node.parameters["model_path"] = path.string();
                spdlog::info(
                    "[Regression] Node '{}' will save its fitted Model "
                    "artifact to '{}'.",
                    node.name, path.string());
            }
            continue;
        }
        // Tree trainers: their Model output (TOFIX134 P4.7) is the saved
        // tree model, so one is always written.
        if (node.type == "DecisionTreeClassifier" ||
            node.type == "RandomForestClassifier" ||
            node.type == "GradientBoostingClassifier") {
            const std::string configured_path = TrimString(
                ParameterOrDefault(node.parameters, "model_path", ""));
            if (configured_path.empty() || keep_writes_under_roots_) {
                const auto path = artifact_root / "tree_model" /
                    run_id.str() /
                    (std::to_string(node.id) + "_" +
                     node_slug(node, "tree") + ".cyxtree.json");
                node.parameters["model_path"] = path.string();
            }
            continue;
        }
        // Word Embeddings (TOFIX152): the vectors are always saved, by
        // default at one place per node in the artifacts, where an Embedding
        // layer can load them run after run.
        if (node.type == "WordEmbeddings") {
            if (keep_writes_under_roots_ ||
                TrimString(ParameterOrDefault(node.parameters, "vectors_path", "")).empty()) {
                const auto path = artifact_root / WordEmbeddingsOperator::DefaultVectorsFile(node.id, node.name);
                node.parameters["vectors_path"] = path.string();
            }
            continue;
        }
        // Classic ML classifiers (TOFIX145): the Model output is the saved
        // fitted model, so one is always written.
        if (node.type == "NaiveBayesClassifier" ||
            node.type == "KNNClassifier" ||
            node.type == "LogisticRegressionNode" ||
            node.type == "SVMClassifier" ||
            node.type == "SVMRegressor" ||
            node.type == "CoxModel") {
            const std::string configured_path = TrimString(
                ParameterOrDefault(node.parameters, "model_path", ""));
            if (configured_path.empty() || keep_writes_under_roots_) {
                const auto path = artifact_root / "classic_model" /
                    run_id.str() /
                    (std::to_string(node.id) + "_" +
                     node_slug(node, "classic") + ".cyxclassic.json");
                node.parameters["model_path"] = path.string();
            }
            continue;
        }
        // A node that fits always saves its values, at a new place in the
        // artifacts each run, and its State output carries them (TOFIX253).
        // The Mode decides: a path left from Transform Only is not used.
        if (!IsFittingStep(node.runtime_type) || IsTransformOnly(node.parameters)) {
            continue;
        }
        const auto path = std::filesystem::path(fitted_state_run_) /
            (std::to_string(node.id) + "_" +
             node_slug(node, "preprocessing") +
             ".cyxstate.json");
        node.parameters["state_path"] = path.string();
        node.automatic_parameters.insert("state_path");
        spdlog::debug(
            "[Preprocessing] Node '{}' will save its fitted values to '{}'.",
            node.name, path.string());
    }
    return true;
}

PipelineRuntimeSupport
PipelineExecutor::ResolveNodeRuntimeSupport(const Node& node) const {
    if (node.runtime_type.has_value()) {
        auto support = ResolvePipelineRuntimeSupport(*node.runtime_type);
        if (support.mode != PipelineRuntimeSupportMode::Unknown) {
            return support;
        }
    }
    return ResolvePipelineRuntimeSupport(node.type);
}

bool PipelineExecutor::ValidatePipeline(const std::vector<Node>& nodes) {
    // Check that there's at least one node
    if (nodes.empty()) {
        Error() = errors::FormatError(
            errors::Runtime::PipelineMalformed,
            "Pipeline is empty");
        return false;
    }

    std::set<int> ids;
    for (const auto& node : nodes) {
        if (!ids.insert(node.id).second) {
            Error() = errors::FormatError(
                errors::Runtime::PipelineMalformed,
                "Pipeline contains duplicate node id: " +
                    std::to_string(node.id));
            return false;
        }
    }

    // Validation runs before ExecuteParallel can publish a step failure.
    // Use the same facts and event for the Studio status and canvas badge.
    const auto reject = [this](const Node& node) {
        // A corrected retry must replace this error even if the settings
        // exactly match an earlier cached success.
        InvalidateDownstreamFacts({node});
        run_cache_.erase(node.id);
        last_node_results_.erase(node.id);
        last_model_artifacts_.erase(node.id);
        std::erase_if(last_node_pin_results_, [&](const auto& result) { return result.first.first == node.id; });
        RecordNodeRunFacts(node, PipelineNodeExecutionEvent::Error, "", "", Error());
        NotifyNodeExecution(node, PipelineNodeExecutionEvent::Error, Error());
        return false;
    };

    for (const auto& node : nodes) {
        for (int input_id : node.inputs) {
            if (ids.find(input_id) == ids.end()) {
                Error() = errors::FormatError(
                    errors::Runtime::PipelineMalformed,
                    "Node '" + node.name + "' has missing input node id: " +
                        std::to_string(input_id));
                return reject(node);
            }
            if (input_id == node.id) {
                Error() = errors::FormatError(
                    errors::Runtime::PipelineMalformed,
                    "Node '" + node.name + "' cannot connect to itself");
                return reject(node);
            }
        }

        for (int output_id : node.outputs) {
            if (ids.find(output_id) == ids.end()) {
                Error() = errors::FormatError(
                    errors::Runtime::PipelineMalformed,
                    "Node '" + node.name + "' has missing output node id: " +
                        std::to_string(output_id));
                return reject(node);
            }
            if (output_id == node.id) {
                Error() = errors::FormatError(
                    errors::Runtime::PipelineMalformed,
                    "Node '" + node.name + "' cannot connect to itself");
                return reject(node);
            }
        }

        const auto runtime_support = ResolveNodeRuntimeSupport(node);
        const bool is_source = runtime_support.source_node;
        const bool is_data_convert = node.type == "DataConvert";
        auto required_input_count = runtime_support.required_input_count;
        if (node.type == "SQLQuery") {
            // A SQL step takes one input per name in its alias list (C2).
            required_input_count =
                static_cast<int>(SqlStepInputAliases(node.parameters).size());
        }
        if (node.type == "LinearSolve") {
            // Data, plus b when it is connected (else b's columns are in Data).
            const bool b_linked = std::any_of(
                node.input_links.begin(), node.input_links.end(),
                [](const auto& link) { return link.target_pin_index == 1; });
            required_input_count = b_linked ? 2 : 1;
        }
        if (node.type == "ClassicModelPredictor") {
            // Data, plus the Model input when it is connected (optional:
            // without it the saved model file is used).
            const bool model_linked = std::any_of(
                node.input_links.begin(), node.input_links.end(),
                [](const auto& link) { return link.target_pin_index == 1; });
            required_input_count = model_linked ? 2 : 1;
        }
        if (IsFittingStep(node.runtime_type)) {
            // Data, plus the State input when it is linked (TOFIX253).
            const bool state_linked = std::any_of(
                node.input_links.begin(), node.input_links.end(),
                [](const auto& link) { return link.target_pin_index == kStatePinIndex; });
            required_input_count = state_linked ? 2 : 1;
        }

        if (is_data_convert && node.inputs.empty() &&
            !HasNonEmptyParameter(node.parameters, "input_path")) {
            Error() = errors::FormatError(
                errors::Runtime::InputDatasetMissing,
                "DataConvert node '" + node.name +
                    "' requires either input_path or one input connection");
            return reject(node);
        }

        if (is_source && !node.inputs.empty() && !is_data_convert) {
            Error() = errors::FormatError(
                errors::Runtime::PipelineMalformed,
                "Source node '" + node.name +
                    "' must not have input connections");
            return reject(node);
        }

        if (!is_source && node.inputs.empty()) {
            Error() = errors::FormatError(
                errors::Runtime::InputDatasetMissing,
                "Node '" + node.name + "' requires an input connection");
            return reject(node);
        }

        if (required_input_count.has_value() &&
            static_cast<int>(node.inputs.size()) != *required_input_count) {
            Error() = errors::FormatError(
                errors::Runtime::PipelineMalformed,
                "Node '" + node.name + "' requires exactly " +
                    std::to_string(*required_input_count) +
                    " input connections");
            return reject(node);
        }

        if (!required_input_count.has_value() && node.inputs.size() > 1) {
            Error() = errors::FormatError(
                errors::Runtime::PipelineMalformed,
                "Node '" + node.name +
                    "' has multiple inputs, but node type '" + node.type +
                    "' does not define multi-input execution");
            return reject(node);
        }

        if (const char* missing_parameter =
                MissingRequiredParameter(node.type, node.runtime_type, node.parameters,
                                         runtime_support.required_parameters);
            missing_parameter != nullptr) {
            Error() = errors::FormatError(
                errors::Runtime::InvalidParameter,
                "Node '" + node.name + "' of type '" + node.type +
                    "' is missing required parameter '" + missing_parameter +
                    "'");
            return reject(node);
        }

        // A value kept in a field the node does not show is not read, so it is
        // not checked either.
        std::string parameter_error;
        if (!HasSupportedParameterValues(
                node.type,
                node.runtime_type ? ShownParameters(*node.runtime_type, node.parameters) : node.parameters,
                runtime_support.allowed_parameter_values,
                runtime_support.integer_parameters,
                runtime_support.float_parameters,
                parameter_error)) {
            Error() = errors::FormatError(
                errors::Runtime::InvalidParameter,
                "Node '" + node.name + "': " + parameter_error);
            return reject(node);
        }

        if (runtime_support.mode == PipelineRuntimeSupportMode::Unknown) {
            Error() = errors::FormatError(
                errors::Runtime::UnsupportedNode,
                "Node '" + node.name + "' has unsupported node type '" +
                    node.type + "' for PipelineExecutor");
            return reject(node);
        }

        if (!runtime_support.pipeline_executor_supported) {
            std::string message =
                "Node '" + node.name + "' of type '" + node.type +
                "' is not supported by PipelineExecutor";
            if (runtime_support.fail_closed_reason != nullptr) {
                message += ": ";
                message += runtime_support.fail_closed_reason;
            }
            Error() = errors::FormatError(
                errors::Runtime::UnsupportedNode,
                message);
            return reject(node);
        }
    }

    // Stateful preprocessing must never silently fit on validation, test, or
    // inference inputs. Keep this graph-level so every execution surface gets
    // the same guard and diagnostic.
    std::map<int, const Node*> nodes_by_id;
    for (const auto& node : nodes) {
        nodes_by_id[node.id] = &node;
    }
    // Fitted values reach only the State input of the same kind of node in
    // Transform Only (TOFIX253); the canvas and Compile say so in the same words.
    const auto pin_type_at = [](const Node& end, std::optional<int> pin, bool output) {
        if (!pin || !IsFittingStep(end.runtime_type)) return gui::PinType::Dataset;
        const bool state_side = output ? !IsTransformOnly(end.parameters) : IsTransformOnly(end.parameters);
        return state_side && *pin == kStatePinIndex ? gui::PinType::State : gui::PinType::Dataset;
    };
    for (const auto& node : nodes) {
        for (const auto& link : node.input_links) {
            const auto from = nodes_by_id.find(link.node_id);
            if (from == nodes_by_id.end()) continue;
            const gui::PinType from_pin = pin_type_at(*from->second, link.source_pin_index, true);
            const gui::PinType to_pin = pin_type_at(node, link.target_pin_index, false);
            if (from_pin != gui::PinType::State && to_pin != gui::PinType::State) continue;
            const std::string words = StateLinkRefusal(
                {from->second->runtime_type.value_or(gui::NodeType::Unknown), from_pin},
                {node.runtime_type.value_or(gui::NodeType::Unknown), to_pin});
            if (words.empty()) continue;
            Error() = errors::FormatError(errors::Runtime::PipelineMalformed,
                                          "Node '" + node.name + "': " + words);
            return reject(node);
        }
    }

    for (const auto& node : nodes) {
        if (!IsFittingStep(node.runtime_type)) {
            continue;
        }

        const std::string operation_mode = IsTransformOnly(node.parameters) ? "transform_only" : "fit_transform";
        const std::string state_path = TrimString(
            ParameterOrDefault(node.parameters, "state_path", ""));
        const bool state_linked = std::any_of(
            node.input_links.begin(), node.input_links.end(),
            [](const auto& link) { return link.target_pin_index == kStatePinIndex; });
        if (operation_mode == "transform_only" && !state_linked && state_path.empty()) {
            Error() = errors::FormatError(
                errors::Runtime::InvalidParameter,
                "Node '" + node.name +
                    "' is not ready: Transform Only needs fitted values. "
                    "Link a State, or pick a state file.");
            spdlog::error("[Preprocessing] {}", Error());
            return reject(node);
        }

        std::set<int> visited_upstream;
        std::vector<int> pending_upstream(node.inputs.begin(),
                                          node.inputs.end());
        std::set<std::string> source_roles;
        while (!pending_upstream.empty()) {
            const int upstream_id = pending_upstream.back();
            pending_upstream.pop_back();
            if (!visited_upstream.insert(upstream_id).second) {
                continue;
            }
            const auto upstream_it = nodes_by_id.find(upstream_id);
            if (upstream_it == nodes_by_id.end()) {
                continue;
            }
            const Node& upstream = *upstream_it->second;
            if (upstream.type == "DataInput") {
                source_roles.insert(ToLowerAscii(TrimString(
                    ParameterOrDefault(upstream.parameters, "dataset_role",
                                       "unspecified"))));
            }
            pending_upstream.insert(pending_upstream.end(),
                                    upstream.inputs.begin(),
                                    upstream.inputs.end());
        }

        if (operation_mode == "fit_transform") {
            for (const auto& role : source_roles) {
                if (role == "dev" || role == "validation" ||
                    role == "test" || role == "inference") {
                    Error() = errors::FormatError(
                        errors::Runtime::InvalidParameter,
                        "Preprocessing node '" + node.name +
                            "' cannot Fit + Transform data whose Dataset role "
                            "is '" + role +
                            "'. This would leak evaluation data into fitted "
                            "statistics. Change Mode to Transform Only and "
                            "select the training state artifact.");
                    spdlog::error("[Preprocessing] {}", Error());
                    return reject(node);
                }
            }
            // Roles come from the graph's Data Split (the steps learn from
            // its Train rows); a Data Input has no role of its own.
        } else {
            spdlog::debug(
                "[Preprocessing] Node '{}' applies {}.", node.name,
                state_linked ? std::string("the fitted values of its State link")
                             : "the fitted values in '" + state_path + "'");
        }
    }

    if (nodes.size() > 1) {
        std::set<int> visited;
        std::queue<int> pending;
        pending.push(nodes.front().id);
        visited.insert(nodes.front().id);

        while (!pending.empty()) {
            const int current = pending.front();
            pending.pop();

            auto current_it = std::find_if(
                nodes.begin(), nodes.end(),
                [current](const Node& node) { return node.id == current; });
            if (current_it == nodes.end()) {
                continue;
            }

            for (int input_id : current_it->inputs) {
                if (visited.insert(input_id).second) {
                    pending.push(input_id);
                }
            }
            for (int output_id : current_it->outputs) {
                if (visited.insert(output_id).second) {
                    pending.push(output_id);
                }
            }
            // A supplied Validation / Test input joins the training input's
            // rows (TOFIX178 S0-g4): it is connected through it.
            if (split_policy_ && split_policy_->Supplies()) {
                const auto& policy = *split_policy_;
                std::vector<int> joined;
                if (current == policy.training_input) joined = {policy.validation_input, policy.test_input};
                else if (current == policy.validation_input || current == policy.test_input)
                    joined = {policy.training_input};
                for (const int id : joined)
                    if (id >= 0 && visited.insert(id).second) pending.push(id);
            }
        }

        if (visited.size() != nodes.size()) {
            Error() = "Pipeline contains disconnected nodes";
            return false;
        }
    }

    if (TopologicalSort(nodes).empty() && !nodes.empty()) {
        Error() = "Pipeline contains a cycle";
        return false;
    }

    return true;
}

std::vector<int> PipelineExecutor::TopologicalSort(const std::vector<Node>& nodes) {
    std::vector<int> result;
    std::map<int, int> in_degree;
    std::map<int, std::vector<int>> adj_list;

    // Build adjacency list and in-degree map
    for (const auto& node : nodes) {
        in_degree[node.id] = static_cast<int>(node.inputs.size());
        adj_list[node.id] = node.outputs;
    }

    // Queue for nodes with no dependencies
    std::queue<int> q;
    for (const auto& [id, degree] : in_degree) {
        if (degree == 0) {
            q.push(id);
        }
    }

    // Process nodes
    while (!q.empty()) {
        int current = q.front();
        q.pop();
        result.push_back(current);

        // Reduce in-degree for neighbors
        for (int neighbor : adj_list[current]) {
            in_degree[neighbor]--;
            if (in_degree[neighbor] == 0) {
                q.push(neighbor);
            }
        }
    }

    // Check if all nodes were processed (cycle detection)
    if (result.size() != nodes.size()) {
        return {};  // Cycle detected
    }

    return result;
}

bool PipelineExecutor::ExecuteNode(const Node& node, ExecutionContext& ctx) {
    if (!IsFittingStep(node.runtime_type)) return ExecuteNodeOperation(node, ctx);
    const std::string state_path = TrimString(ParameterOrDefault(node.parameters, "state_path", ""));
    if (!IsTransformOnly(node.parameters)) {
        // It fits, saves the values and hands the file on its State output.
        if (!ExecuteNodeOperation(node, ctx)) return false;
        std::error_code error;
        if (state_path.empty() || !std::filesystem::is_regular_file(FittedStateIoPath(state_path), error)) {
            ReportError(node.name + ": the fitted values were not saved");
            return false;
        }
        ctx.model_artifacts[node.id] = state_path;
        ctx.fitted_states[node.id] = state_path;
        return true;
    }
    const auto state_link = std::find_if(node.input_links.begin(), node.input_links.end(),
                                         [](const InputLink& link) { return link.target_pin_index == kStatePinIndex; });
    if (state_link == node.input_links.end()) {
        // A state file from another project or an earlier run.
        if (!ExecuteNodeOperation(node, ctx)) return false;
        ctx.fitted_states[node.id] = state_path;
        return true;
    }
    // A linked State wins: the node applies the values its source saved this
    // run, and reads its rows from the Data input alone.
    const std::string linked = GetInputModelArtifactForPin(node, ctx, kStatePinIndex, "State");
    if (linked.empty()) return false;
    Node applied = node;
    applied.parameters["state_path"] = linked;
    applied.inputs.clear();
    applied.input_links.clear();
    for (size_t i = 0; i < node.input_links.size() && i < node.inputs.size(); ++i) {
        if (node.input_links[i].target_pin_index == kStatePinIndex) continue;
        applied.inputs.push_back(node.inputs[i]);
        applied.input_links.push_back(node.input_links[i]);
    }
    if (!ExecuteNodeOperation(applied, ctx)) return false;
    ctx.fitted_states[node.id] = linked;
    return true;
}

bool PipelineExecutor::ExecuteNodeOperation(const Node& node, ExecutionContext& ctx) {
    spdlog::debug("[Pipeline] Executing node: {} (type: {})", node.name, node.type);

    const auto support = ResolveNodeRuntimeSupport(node);
    if (support.mode == PipelineRuntimeSupportMode::FailClosed &&
        support.fail_closed_reason != nullptr) {
        return FailUnsupportedNode(node, support.fail_closed_reason);
    }

    if (support.mode == PipelineRuntimeSupportMode::OperatorBacked &&
        support.operator_type.has_value()) {
        return ExecutePipelineOperatorNode(node, ctx, *support.operator_type);
    }

    bool typed_legacy_handled = false;
    if (ExecuteTypedLegacyNode(node, ctx, typed_legacy_handled)) {
        return true;
    }
    if (typed_legacy_handled) {
        return false;
    }

    ReportError("Unknown node type: " + node.type);
    return false;
}

bool PipelineExecutor::ExecuteTypedLegacyNode(const Node& node,
                                              ExecutionContext& ctx,
                                              bool& handled) {
    handled = false;
    if (!node.runtime_type.has_value()) {
        return false;
    }

    handled = true;
    switch (*node.runtime_type) {
    case gui::NodeType::CSVFile:
        return ExecuteFileInput(node, ctx);
    case gui::NodeType::DataInput:
        return ExecuteDataInput(node, ctx);
    case gui::NodeType::DataOutput:
        if (node.type == "SaveDataset") {
            return ExecuteSaveDataset(node, ctx);
        }
        return ExecuteDataOutput(node, ctx);
    case gui::NodeType::DeployToNodeEditorNode:
        return ExecuteDeployToNodeEditor(node, ctx);
    case gui::NodeType::DataConvert:
        return ExecuteDataConvert(node, ctx);
    case gui::NodeType::FilterRows:
        return ExecuteFilterRows(node, ctx);
    case gui::NodeType::SQLQuery:
        return ExecuteSqlTransform(node, ctx);
    case gui::NodeType::SelectColumns:
        return ExecuteSelectColumns(node, ctx);
    case gui::NodeType::RemoveDuplicateRows:
        return ExecuteRemoveDuplicates(node, ctx);
    case gui::NodeType::BinningNode:
        return ExecuteBinning(node, ctx);
    case gui::NodeType::PolynomialFeaturesNode:
        return ExecutePolynomialFeatures(node, ctx);
    case gui::NodeType::TimeSeriesLag:
        return ExecuteTSLag(node, ctx);
    case gui::NodeType::TimeSeriesWindow:
        return ExecuteTSWindow(node, ctx);
    case gui::NodeType::TimeSeriesFeatures:
        return ExecuteTSFeatures(node, ctx);
    case gui::NodeType::Differencing:
        return ExecuteTSDiff(node, ctx);
    case gui::NodeType::FillMissingValues:
        return ExecuteFillMissing(node, ctx);
    case gui::NodeType::SortRows:
        return ExecuteSortRows(node, ctx);
    case gui::NodeType::JoinTables:
        return ExecuteJoin(node, ctx);
    case gui::NodeType::GroupByAggregate:
        return ExecuteGroupBy(node, ctx);
    case gui::NodeType::ExportCSV:
        return ExecuteExportCSV(node, ctx);
    case gui::NodeType::ExportJSON:
        return ExecuteExportJSON(node, ctx);
    case gui::NodeType::ExportParquet:
        return ExecuteExportParquet(node, ctx);
    case gui::NodeType::RuleEngine:
        return ExecuteRuleEngine(node, ctx);
    case gui::NodeType::UnitConverter:
        return ExecuteUnitConverter(node, ctx);
    case gui::NodeType::CalculatorNode:
        return ExecuteCalculatorNode(node, ctx);
    case gui::NodeType::JSONPathExtractor:
        return ExecuteJSONPathExtractor(node, ctx);
    case gui::NodeType::RegexTester:
        return ExecuteRegexTester(node, ctx);
    case gui::NodeType::DataProfiler:
        return ExecuteDataProfiler(node, ctx);
    case gui::NodeType::RegressionMetricsNode:
        return ExecuteRegressionMetrics(node, ctx);
    case gui::NodeType::ClassificationMetricsNode:
        return ExecuteClassificationMetrics(node, ctx);
    case gui::NodeType::TestEvaluationNode:
        return ExecuteTestEvaluation(node, ctx);
    case gui::NodeType::ConfusionMatrixNode:
        return ExecuteConfusionMatrix(node, ctx);
    case gui::NodeType::ROCCurveNode:
        return ExecuteROCCurve(node, ctx);
    case gui::NodeType::PRCurveNode:
        return ExecutePRCurve(node, ctx);
    case gui::NodeType::DataValidator:
        return ExecuteDataValidator(node, ctx);
    case gui::NodeType::SampleRows:
        return ExecuteSampleRows(node, ctx);
    case gui::NodeType::ValueCounts:
        return ExecuteValueCounts(node, ctx);
    case gui::NodeType::DescribeStats:
        return ExecuteDescribeStats(node, ctx);
    case gui::NodeType::CorrelationMatrix:
        return ExecuteCorrelationMatrix(node, ctx);
    case gui::NodeType::RowToColumnNames:
        return ExecuteRowToColumnNames(node, ctx);
    case gui::NodeType::TableCropper:
        return ExecuteTableCropper(node, ctx);
    case gui::NodeType::StringManipulation:
        return ExecuteStringManipulation(node, ctx);
    case gui::NodeType::MathFormula:
        return ExecuteMathFormula(node, ctx);
    case gui::NodeType::CombinePredictions:
        return ExecuteCombinePredictions(node, ctx);
    case gui::NodeType::RenameColumns:
        return ExecuteRenameColumns(node, ctx);
    case gui::NodeType::CellExtractor:
        return ExecuteCellExtractor(node, ctx);
    case gui::NodeType::CellUpdater:
        return ExecuteCellUpdater(node, ctx);
    case gui::NodeType::RowAppender:
        return ExecuteRowAppender(node, ctx);
    case gui::NodeType::ColumnAppender:
        return ExecuteColumnAppender(node, ctx);
    case gui::NodeType::Unpivot:
        return ExecuteUnpivot(node, ctx);
    case gui::NodeType::CountVectorizer:
        return ExecuteTextVectorize(node, ctx);
    case gui::NodeType::TextTokenizer:
        return ExecuteTextTokenize(node, ctx);
    case gui::NodeType::TextCleanNode:
        return ExecuteTextClean(node, ctx);
    case gui::NodeType::NERSequenceBuilder:
        return ExecuteNERSequenceBuilder(node, ctx);
    case gui::NodeType::TokenVocabulary:
    case gui::NodeType::POSVocabulary:
    case gui::NodeType::NERTagVocabulary:
        return ExecuteSequenceVocabulary(node, ctx);
    default:
        handled = false;
        return false;
    }
}

bool PipelineExecutor::ExecuteFileInput(const Node& node, ExecutionContext& ctx) {
    auto path_it = node.parameters.find("path");
    if (path_it == node.parameters.end() || path_it->second.empty()) {
        ReportError(GetImprovedErrorMessage("FileInput", "missing_parameter", "path"));
        return false;
    }

    const std::string file_path =
        ResolveProjectDataPath(path_it->second, project_root_);
    auto format_it = node.parameters.find("format");
    const std::string format =
        (format_it != node.parameters.end() && !format_it->second.empty())
            ? NormalizeDataInputFileType(format_it->second)
            : "auto";
    std::string dataset_name = "ds_input_" + std::to_string(node.id);

    spdlog::info("[Pipeline] Loading file: {} as dataset '{}' (format: {})",
                 file_path, dataset_name, format);

    try {
        // Use DataRegistry's Arrow support to load the file
        auto& registry = DataRegistry::Instance();
        std::shared_ptr<ArrowDataset> arrow_dataset;
        if (format == "csv") {
            arrow_dataset = registry.LoadCSVToArrow(file_path, dataset_name);
        } else if (format == "parquet") {
            arrow_dataset = registry.LoadParquetToArrow(file_path, dataset_name);
        } else {
            arrow_dataset = registry.LoadArrowTable(file_path, dataset_name);
        }

        if (!arrow_dataset) {
            ReportError(GetImprovedErrorMessage("FileInput", "invalid_path", file_path));
            return false;
        }

        // Store the dataset name for downstream nodes
        ctx.node_results[node.id] = dataset_name;
        if (ctx.input_dataset.empty()) {
            ctx.input_dataset = dataset_name;
        }

        spdlog::info("[Pipeline] FileInput loaded {} rows, {} columns",
                    arrow_dataset->GetNumRows(), arrow_dataset->GetNumColumns());
        return true;

    } catch (const std::exception& e) {
        ReportError("FileInput error: " + std::string(e.what()));
        return false;
    }
}

bool PipelineExecutor::ExecuteDataInput(const Node& node, ExecutionContext& ctx) {
    // Universal DataInput node - supports multiple source types from DataInputDialog
    // Parameters: source_type, file_path, folder_path, file_category, type, etc.

    auto source_type_it = node.parameters.find("source_type");
    std::string source_type =
        (source_type_it != node.parameters.end() && !source_type_it->second.empty())
            ? ToLowerAscii(TrimString(source_type_it->second))
            : "file";

    std::string dataset_name = "ds_datainput_" + std::to_string(node.id);

    try {
        auto& registry = DataRegistry::Instance();
        std::shared_ptr<ArrowDataset> arrow_dataset;
        // A table above the data budget's threshold stays a Parquet file;
        // each step admits it (AdmitInputTable) or stops with the numbers.
        bool disk_backed = false;

        if (source_type == "file") {
            // File input mode
            auto path_it = node.parameters.find("file_path");
            if (path_it == node.parameters.end() || path_it->second.empty()) {
                ReportError(GetImprovedErrorMessage("DataInput", "missing_parameter", "file_path"));
                return false;
            }
            const std::string file_path =
                ResolveProjectDataPath(path_it->second, project_root_);
            spdlog::debug("[Pipeline] DataInput loading file: {}", file_path);

            std::vector<std::string> selected_columns;
            std::string projection_error;
            if (!ResolveDataInputColumnProjection(
                    node.parameters, selected_columns, projection_error)) {
                ReportError(projection_error);
                return false;
            }
            if (!selected_columns.empty()) {
                spdlog::info(
                    "[Pipeline] DataInput applying source column projection: {} column(s)",
                    selected_columns.size());
            }
            // ZIP text and HDF5 read every column, then keep the projected ones.
            const auto register_projected = [&](const std::shared_ptr<arrow::Table>& table, const char* source) {
                auto dataset = registry.RegisterArrowTable(table, dataset_name);
                if (!dataset || selected_columns.empty()) return dataset;
                auto selected = dataset->SelectColumns(selected_columns);
                if (!selected || selected->GetNumColumns() != static_cast<int64_t>(selected_columns.size()))
                    throw std::runtime_error(std::string(source) + ": selected columns do not match the source columns");
                return registry.RegisterArrowTable(selected->GetArrowTable(), dataset_name);
            };

            // Get file type and options from parameters
            std::string file_type =
                NormalizeDataInputFileType(node.parameters);
            if (node.type == "ParquetInput" && file_type == "auto") {
                file_type = "parquet";
            }
            const bool auto_detected = file_type == "auto";
            file_type = data_input::ResolveFormat(file_type, file_path);
            if (!data_input::IsExecutable(file_type)) {
                ReportError(data_input::UnsupportedReason(file_type, data_input::kHdf5BuildAvailable));
                return false;
            }

            // Load based on file type
            if (file_type == "csv" || file_type == "tsv") {
                // Preserve the generic Auto reader's header default for saved graphs.
                const auto header = node.parameters.find("has_header");
                bool has_header =
                    (auto_detected && (header == node.parameters.end() || header->second.empty())) ||
                    OptionalBooleanParameterIsTrue(node.parameters, "has_header");
                std::string delimiter = (file_type == "tsv") ? "\t" : ",";
                auto delim_it = node.parameters.find("delimiter");
                if (delim_it != node.parameters.end() && !delim_it->second.empty()) {
                    delimiter = delim_it->second;
                }
                int skip_rows = 0;
                auto skip_it = node.parameters.find("skip_rows");
                if (skip_it != node.parameters.end()) {
                    skip_rows = std::stoi(skip_it->second);
                }
                int64_t max_rows = 0;
                auto max_rows_it = node.parameters.find("max_rows");
                if (max_rows_it != node.parameters.end() &&
                    !max_rows_it->second.empty()) {
                    max_rows = std::stoll(max_rows_it->second);
                }
                auto missing_tokens = DefaultTabularMissingValueTokens();
                auto missing_it = node.parameters.find("missing_value_tokens");
                if (missing_it != node.parameters.end()) {
                    missing_tokens = ParseMissingValueTokens(missing_it->second);
                }
                char decimal_point = '.';
                auto decimal_it = node.parameters.find("decimal_point");
                if (decimal_it != node.parameters.end() &&
                    !decimal_it->second.empty()) {
                    decimal_point = decimal_it->second[0];
                }
                const auto quote_it = node.parameters.find("quote_char");
                const char quote_char = QuoteCharFromParameter(
                    quote_it == node.parameters.end() ? nullptr : &quote_it->second);

                const bool force_disk_backed =
                    OptionalBooleanParameterIsTrue(
                        node.parameters, "force_disk_backed");
                std::string load_status;
                const auto backend = registry.LoadTabularCSV(
                    file_path, dataset_name, has_header, delimiter[0],
                    skip_rows, max_rows, force_disk_backed,
                    missing_tokens, selected_columns, decimal_point,
                    false,
                    [this](float, const std::string&) {
                        return !cancel_requested_.load();
                    },
                    &load_status, ingestion_cache_root_, quote_char);
                if (backend ==
                    DataRegistry::TabularLoadBackend::InMemory) {
                    arrow_dataset =
                        registry.GetArrowDataset(dataset_name);
                    spdlog::info(
                        "[Pipeline] DataInput CSV backend: {}",
                        load_status.empty() ? "Loaded in memory"
                                            : load_status);
                } else if (
                    backend ==
                    DataRegistry::TabularLoadBackend::DiskBacked) {
                    disk_backed = true;
                    spdlog::info("[Pipeline] DataInput CSV backend: {}",
                                 load_status.empty() ? "on disk" : load_status);
                }
            } else if (file_type == "zip_text") {
                const auto member = node.parameters.find("archive_member");
                if (member == node.parameters.end() || member->second.empty()) {
                    ReportError("DataInput ZIP text: set archive_member to an exact UTF-8 member path");
                    return false;
                }
                auto table = LoadZipTextSelection(file_path, member->second, {},
                    [this] { return cancel_requested_.load(); });
                arrow_dataset = register_projected(table, "DataInput ZIP text");
            } else if (file_type == "txt") {
                // One text cut into document_id, split, text rows: the same
                // reader as the dialog's Apply, so both make this table.
                PlainTextOptions text_options;
                std::string text_error;
                if (!ReadPlainTextOptions(node.parameters, text_options, text_error)) {
                    ReportError(text_error);
                    return false;
                }
                auto text = LoadPlainTextTable(file_path, text_options,
                    [this] { return cancel_requested_.load(); });
                spdlog::info("[Pipeline] DataInput text file {}{}: {} rows from {} of {} characters{}",
                             std::filesystem::path(file_path).filename().string(),
                             text.summary.member.empty() ? "" : " (" + text.summary.member + ")",
                             text.summary.rows, text.summary.characters_used, text.summary.characters_total,
                             text.summary.replaced ? ", " + std::to_string(text.summary.replaced) +
                                                         " invalid byte sequences replaced"
                                                   : "");
                arrow_dataset = register_projected(text.table, "DataInput text file");
            } else if (file_type == "parquet") {
                std::string load_status;
                const auto backend = registry.LoadTabularParquet(
                    file_path, dataset_name,
                    OptionalBooleanParameterIsTrue(node.parameters, "force_disk_backed"),
                    selected_columns, &load_status, ingestion_cache_root_);
                if (backend == DataRegistry::TabularLoadBackend::InMemory) {
                    arrow_dataset = registry.GetArrowDataset(dataset_name);
                } else if (backend == DataRegistry::TabularLoadBackend::DiskBacked) {
                    disk_backed = true;
                }
                spdlog::info("[Pipeline] DataInput Parquet backend: {}", load_status);
            } else if (data_input::IsExternalFormatName(file_type)) {
                // A plugin's dataset format, streamed into a Parquet cache (TOFIX181).
                std::string load_status;
                const auto backend = registry.LoadTabularExternal(
                    file_type, file_path, dataset_name,
                    OptionalBooleanParameterIsTrue(node.parameters, "force_disk_backed"),
                    selected_columns, &load_status, ingestion_cache_root_,
                    [this] { return cancel_requested_.load(); });
                if (backend == DataRegistry::TabularLoadBackend::InMemory) {
                    arrow_dataset = registry.GetArrowDataset(dataset_name);
                } else if (backend == DataRegistry::TabularLoadBackend::DiskBacked) {
                    disk_backed = true;
                } else {
                    ReportError("DataInput: " + load_status);
                    return false;
                }
                spdlog::info("[Pipeline] DataInput {} backend: {}", file_type, load_status);
#ifdef CYXWIZ_HAS_HDF5
            } else if (file_type == "hdf5") {
                // One numeric dataset (rank 1 or 2) and its optional labels,
                // within the node's own memory cap (TOFIX189).
                const auto settings = ReadHdf5InputSettings(node.parameters);
                if (!settings.ok) {
                    ReportError("DataInput HDF5: " + settings.error);
                    return false;
                }
                Hdf5SourceLoadRequest request;
                request.path = file_path;
                request.settings = settings.settings;
                request.cancel_requested = [this] { return cancel_requested_.load(); };
                auto loaded = PrepareHdf5Source(request);
                if (loaded.read.status != Hdf5TableStatus::Ok) {
                    ReportError("DataInput HDF5: " + loaded.read.error);
                    return false;
                }
                arrow_dataset = register_projected(loaded.read.table, "DataInput HDF5");
#endif
            } else if (file_type == "json") {
                const auto lines = node.parameters.find("json_lines");
                const bool json_lines = (lines != node.parameters.end() && lines->second == "true") ||
                    std::filesystem::path(file_path).extension() == ".jsonl";
                if (!json_lines) {
                    ReportError("DataInput JSON: only JSON Lines is supported; set json_lines=true or use a .jsonl file");
                    return false;
                }
                arrow_dataset = registry.LoadJSONToArrow(file_path, dataset_name, true);
            } else if (file_type == "auto" || file_type == "feather" ||
                       file_type == "arrow" || file_type == "ipc") {
                // Default: try auto-detect via LoadArrowTable
                arrow_dataset = registry.LoadArrowTable(file_path, dataset_name);
            } else {
                ReportError("DataInput: file type '" + file_type +
                            "' is not supported by PipelineExecutor");
                return false;
            }

        } else {
            ReportError("DataInput: Unknown source type: " + source_type);
            return false;
        }

        // A time series keeps its rows in the order of its time column.
        const auto category = node.parameters.find("file_category");
        const auto time_column = node.parameters.find("time_column");
        if (category != node.parameters.end() && category->second == "timeseries" &&
            time_column != node.parameters.end() && !time_column->second.empty() &&
            (arrow_dataset || disk_backed)) {
            if (disk_backed) {
                ReportError("DataInput: the table is kept on disk, so its rows cannot be put in time order; "
                            "clear Time column or sort the file first");
                return false;
            }
            std::string sort_error;
            if (!registry.SortArrowTableByColumn(dataset_name, time_column->second, sort_error)) {
                ReportError("DataInput: " + sort_error);
                return false;
            }
            arrow_dataset = registry.GetArrowDataset(dataset_name);
        }

        const auto table = registry.GetTableRef(dataset_name);
        if ((!arrow_dataset && !disk_backed) || !table) {
            ReportError("DataInput: Failed to load dataset");
            return false;
        }

        // Store result for downstream nodes
        ctx.node_results[node.id] = dataset_name;
        if (ctx.input_dataset.empty()) {
            ctx.input_dataset = dataset_name;
        }

        spdlog::info("[Pipeline] DataInput loaded {} rows, {} columns{}",
                    table->rows, table->columns,
                    table->kind == TableRef::Kind::Parquet ? " (on disk)" : "");
        return true;

    } catch (const std::exception& e) {
        ReportError("DataInput error: " + std::string(e.what()));
        return false;
    }
}

bool PipelineExecutor::ExecuteDataOutput(const Node& node, ExecutionContext& ctx) {
    // Universal DataOutput node - exports data to various formats

    std::string input_dataset_name = GetInputDatasetName(node, ctx);
    if (input_dataset_name.empty()) {
        ReportMissingInput("DataOutput");
        return false;
    }

    std::string format = NormalizeDatasetOutputFormat(node.parameters);
    std::string extension;
    if (format == "csv") {
        extension = ".csv";
    } else if (format == "parquet") {
        extension = ".parquet";
    } else {
        ReportError("DataOutput: Unsupported export format: " + format);
        return false;
    }
    const std::string output_path = ResolveDatasetExportPath(
        node.parameters, input_dataset_name, extension, export_root_, project_root_);
    const auto writing = LockExportPath(output_path);

    spdlog::info("[Pipeline] DataOutput exporting to {} (format: {})", output_path, format);

    try {
        // In memory or on disk: written a piece at a time (TOFIX157).
        auto& registry = DataRegistry::Instance();
        TabularExport written;
        bool success = false;
        if (format == "csv") {
            success = registry.ExportTableCSV(input_dataset_name, output_path, &written);
        } else if (format == "parquet") {
            success = registry.ExportTableParquet(input_dataset_name, output_path, &written);
        }

        if (!success) {
            ReportError("DataOutput: Export failed");
            return false;
        }

        // Pass through the dataset for any downstream nodes
        ctx.node_results[node.id] = input_dataset_name;
        ctx.output_dataset = output_path;
        ctx.node_written[node.id] = output_path;
        WriteExportLineage(node, ctx, written, output_path, format);

        spdlog::info("[Pipeline] DataOutput successfully exported to {}", output_path);
        return true;

    } catch (const std::exception& e) {
        ReportError("DataOutput error: " + std::string(e.what()));
        return false;
    }
}

bool PipelineExecutor::ExecuteDataConvert(const Node& node, ExecutionContext& ctx) {
    DataConvertOptions options;
    options.input_path = ParameterOrDefault(node.parameters, "input_path");
    options.output_path = ParameterOrDefault(node.parameters, "output_path");
    options.input_format = ParameterOrDefault(node.parameters, "input_format", "auto");
    options.output_format = ParameterOrDefault(node.parameters, "output_format", "auto");
    options.excel_sheet = ParameterOrDefault(node.parameters, "excel_sheet");
    options.excel_start_column = ParameterOrDefault(node.parameters, "excel_start_column", "A");

    const std::string delimiter =
        ToLowerAscii(TrimString(ParameterOrDefault(node.parameters,
                                                  "delimiter", "auto")));
    if (delimiter == "auto" || delimiter.empty()) {
        options.auto_detect_delimiter = true;
        options.delimiter = ',';
    } else {
        options.auto_detect_delimiter = false;
        options.delimiter = delimiter.front();
    }

    options.has_header = OptionalBooleanParameterOrDefault(
        node.parameters, "has_header",
        OptionalBooleanParameterOrDefault(node.parameters, "header", true));
    const std::string decimal_point = ParameterOrDefault(
        node.parameters, "decimal_point", ".");
    options.decimal_point = decimal_point.empty() ? '.' : decimal_point.front();
    options.allow_newlines_in_values = OptionalBooleanParameterOrDefault(
        node.parameters, "allow_newlines_in_values", true);
    options.skip_rows = static_cast<int>(OptionalIntegerParameterOrDefault(
        node.parameters, "skip_rows", 0));
    options.parquet_compression = ParameterOrDefault(
        node.parameters, "compression", "snappy");
    options.row_group_size = OptionalIntegerParameterOrDefault(
        node.parameters, "row_group_size", 1024 * 1024);
    options.overwrite = OptionalBooleanParameterOrDefault(
        node.parameters, "overwrite", false);
    options.create_parent_dirs = OptionalBooleanParameterOrDefault(
        node.parameters, "create_parent_dirs", true);
    options.write_manifest = OptionalBooleanParameterOrDefault(
        node.parameters, "write_manifest", true);
    options.retain_output_table = true;

    try {
        std::string input_label = options.input_path;
        if (!node.inputs.empty()) {
            std::string input_dataset_name = GetInputDatasetName(node, ctx);
            if (input_dataset_name.empty() && options.input_path.empty()) {
                ReportError("DataConvert: input dataset connection could not be resolved");
                return false;
            }

            if (!input_dataset_name.empty()) {
                auto input_dataset =
                    DataRegistry::Instance().GetArrowDataset(input_dataset_name);
                if (!input_dataset) {
                    ReportError("DataConvert: input dataset '" + input_dataset_name +
                                "' is not an in-memory Arrow dataset");
                    return false;
                }

                options.input_table = input_dataset->GetArrowTable();
                if (!options.input_table) {
                    ReportError("DataConvert: input dataset '" + input_dataset_name +
                                "' has no Arrow table");
                    return false;
                }
                input_label = input_dataset_name;
            }
        } else if (options.input_path.empty()) {
            ReportError("DataConvert: missing input_path. Connect an upstream dataset or select an input file.");
            return false;
        }

        spdlog::info("[Pipeline] DataConvert converting '{}' -> '{}'",
                     input_label, options.output_path);

        auto result = DataConvertService::Convert(options);
        if (!result.ok) {
            ReportError("DataConvert: " + result.error);
            return false;
        }

        const std::string dataset_name = "ds_dataconvert_" + std::to_string(node.id);
        auto output_dataset = result.output_table
            ? std::make_shared<ArrowDataset>(result.output_table, dataset_name)
            : LoadDataConvertOutputDataset(
                  result.output_path, dataset_name, options.output_format);
        if (!output_dataset || !output_dataset->GetArrowTable()) {
            ReportError("DataConvert: conversion succeeded, but generated output could not be loaded: " +
                        result.output_path);
            return false;
        }

        auto registered = DataRegistry::Instance().RegisterArrowTable(
            output_dataset->GetArrowTable(), dataset_name);
        if (!registered) {
            ReportError("DataConvert: conversion succeeded, but output dataset could not be registered");
            return false;
        }

        ctx.node_results[node.id] = dataset_name;
        if (ctx.input_dataset.empty()) {
            ctx.input_dataset = dataset_name;
        }
        ctx.output_dataset = result.output_path;

        spdlog::info("[Pipeline] DataConvert wrote {} rows, {} columns to {}",
                     result.rows_written, result.columns, result.output_path);
        return true;
    } catch (const std::exception& e) {
        ReportError("DataConvert error: " + std::string(e.what()));
        return false;
    }
}

bool PipelineExecutor::ExecuteFilterRows(const Node& node, ExecutionContext& ctx) {
    std::string input_dataset_name = GetInputDatasetName(node, ctx);
    if (input_dataset_name.empty()) {
        return false;
    }

    // Get filter condition from parameters
    auto condition_it = node.parameters.find("condition");
    if (condition_it == node.parameters.end() || condition_it->second.empty()) {
        ReportError("FilterRows: Missing 'condition' parameter");
        return false;
    }

    const std::string& condition = condition_it->second;
    std::string output_dataset_name = "ds_filter_" + std::to_string(node.id);

    spdlog::info("[Pipeline] Filtering rows from '{}' with condition: {}",
                input_dataset_name, condition);

    try {
        auto& registry = DataRegistry::Instance();
        auto input_table = InputSchemaTable(input_dataset_name);
        if (!input_table) {
            ReportError("FilterRows: Input dataset not found in registry");
            return false;
        }
        // The Arrow fast path reads rows: only for an input in memory.
        const bool in_memory = registry.GetArrowDataset(input_dataset_name) != nullptr;
        std::string filter_expression;
        std::string filter_error;
        std::vector<FilterConditionToken> validated_tokens;
        if (!BuildFilterRowsConditionExpression(input_table, condition,
                                                filter_expression,
                                                filter_error,
                                                &validated_tokens)) {
            ReportError(filter_error);
            return false;
        }

        // The query both ways below answer.
        const std::string temp_table = "temp_" + std::to_string(node.id);
        const std::string sql = "SELECT * FROM " + temp_table + " WHERE " + filter_expression;
        const std::vector<StepSqlInput> sql_inputs = {{temp_table, input_dataset_name}};

        std::shared_ptr<arrow::Table> result_table;
        const auto arrow_attempt = in_memory
            ? TryApplyArrowEqualityFilter(input_table, validated_tokens, result_table)
            : ArrowFilterRowsAttempt::Unsupported;
        if (arrow_attempt == ArrowFilterRowsAttempt::Applied) {
            if (!result_table) {
                ReportError("FilterRows: Query execution failed");
                return false;
            }
            registry.RegisterArrowTable(result_table, output_dataset_name);
            RecordStepSql(node, ctx, sql_inputs, sql);
            spdlog::info(
                "[Pipeline] FilterRows used Arrow-native numeric equality");
        } else {
            // Preserve the general SQL path for compound expressions,
            // inequalities, and Arrow types/kernels outside the narrow fast
            // path.
            if (!RunStepSql(node, ctx, sql_inputs, sql, output_dataset_name, false, "FilterRows: ")) {
                return false;
            }
            spdlog::info(
                "[Pipeline] FilterRows used DuckDB expression fallback");
        }

        // Store result for downstream nodes
        ctx.node_results[node.id] = output_dataset_name;

        spdlog::info("[Pipeline] FilterRows: {} -> {} rows",
                    DatasetRows(input_dataset_name), DatasetRows(output_dataset_name));
        return true;

    } catch (const std::exception& e) {
        ReportError("FilterRows error: " + std::string(e.what()));
        return false;
    }
}

bool PipelineExecutor::ExecuteSelectColumns(const Node& node, ExecutionContext& ctx) {
    std::string input_dataset_name = GetInputDatasetName(node, ctx);
    if (input_dataset_name.empty()) {
        return false;
    }

    // Get columns from parameters
    auto columns_it = node.parameters.find("columns");
    if (columns_it == node.parameters.end() || columns_it->second.empty()) {
        ReportError("SelectColumns: Missing 'columns' parameter");
        return false;
    }

    const std::string& columns = columns_it->second;
    std::string output_dataset_name = "ds_select_" + std::to_string(node.id);

    spdlog::info("[Pipeline] Selecting columns from '{}': {}",
                input_dataset_name, columns);

    try {
        auto input_table = InputSchemaTable(input_dataset_name);
        if (!input_table) {
            ReportError("SelectColumns: Input dataset not found in registry");
            return false;
        }
        std::vector<std::string> selected_columns;
        std::string schema_error;
        if (!ResolveExistingColumns(input_table, "SelectColumns", columns,
                                    selected_columns, schema_error)) {
            ReportError(schema_error);
            return false;
        }
        // The rows keep the split's marks, which are no column of the data:
        // the steps after this one still learn from the Train rows only.
        std::vector<std::string> read_columns = selected_columns;
        if (input_table->schema()->GetFieldIndex(kSplitPartitionColumn) >= 0 &&
            std::find(read_columns.begin(), read_columns.end(), kSplitPartitionColumn) == read_columns.end())
            read_columns.push_back(kSplitPartitionColumn);
        const std::string quoted_columns = JoinQuotedColumns(read_columns);

        // DuckDB reads the input under this name
        std::string temp_table = "temp_" + std::to_string(node.id);

        // Execute SELECT columns query
        std::string sql = "SELECT " + quoted_columns + " FROM " + temp_table;
        if (!RunStepSql(node, ctx, {{temp_table, input_dataset_name}}, sql, output_dataset_name, false, "SelectColumns: ")) {
            return false;
        }

        // Store result for downstream nodes
        ctx.node_results[node.id] = output_dataset_name;

        spdlog::info("[Pipeline] SelectColumns: {} -> {} columns",
                    input_table->num_columns(), selected_columns.size());
        return true;

    } catch (const std::exception& e) {
        ReportError("SelectColumns error: " + std::string(e.what()));
        return false;
    }
}

bool PipelineExecutor::ExecuteRemoveDuplicates(const Node& node, ExecutionContext& ctx) {
    const std::string diagnostic_name =
        node.type == "RemoveDuplicateRows" ? "RemoveDuplicateRows" :
                                              "RemoveDuplicates";
    std::string input_dataset_name = GetInputDatasetName(node, ctx);
    if (input_dataset_name.empty()) {
        return false;
    }

    std::string output_dataset_name = "ds_dedup_" + std::to_string(node.id);

    spdlog::info("[Pipeline] Removing duplicates from '{}'", input_dataset_name);

    try {
        auto input_table = InputSchemaTable(input_dataset_name);
        if (!input_table || !input_table->schema()) {
            ReportError(diagnostic_name + ": Input table schema is unavailable");
            return false;
        }

        // DuckDB reads the input under this name
        std::string temp_table = "temp_" + std::to_string(node.id);

        // Rows are compared on their data columns only. The internal "__"
        // columns (the split's partition, a row's role) are not data: with
        // them, a row in Train and its copy in Test were two distinct rows,
        // and the copy the step exists to remove stayed (TOFIX223 0.10). Of
        // the copies, the one with the lowest internal values is kept (the
        // Train copy), so the result does not depend on scan order.
        std::vector<std::string> internal_columns, data_columns;
        for (const auto& field : input_table->schema()->fields()) {
            (field->name().rfind("__", 0) == 0 ? internal_columns : data_columns).push_back(field->name());
        }
        std::string sql = "SELECT DISTINCT * FROM " + temp_table;
        auto columns_it = node.parameters.find("columns");
        const bool named_columns = columns_it != node.parameters.end() && !TrimString(columns_it->second).empty();
        if (named_columns || !internal_columns.empty()) {
            std::vector<std::string> dedupe_columns = data_columns;
            std::string column_error;
            if (named_columns &&
                !ResolveExistingColumns(input_table, diagnostic_name,
                                        columns_it->second, dedupe_columns,
                                        column_error)) {
                ReportError(column_error);
                return false;
            }
            if (dedupe_columns.empty()) {
                ReportError(diagnostic_name + ": the table has no data columns to compare");
                return false;
            }

            std::vector<std::string> output_columns;
            output_columns.reserve(input_table->schema()->num_fields());
            for (const auto& field : input_table->schema()->fields()) {
                output_columns.push_back(field->name());
            }

            std::string rank_column = "__cyxwiz_dedup_rank";
            while (input_table->schema()->GetFieldIndex(rank_column) >= 0) {
                rank_column += "_";
            }

            const std::string keep_order =
                internal_columns.empty() ? std::string() : " ORDER BY " + JoinQuotedColumns(internal_columns);
            sql = "SELECT " + JoinQuotedColumns(output_columns) +
                  " FROM (SELECT *, ROW_NUMBER() OVER (PARTITION BY " +
                  JoinQuotedColumns(dedupe_columns) + keep_order + ") AS " +
                  QuoteSqlIdentifier(rank_column) + " FROM " + temp_table +
                  ") WHERE " + QuoteSqlIdentifier(rank_column) + " = 1";
        }
        if (!RunStepSql(node, ctx, {{temp_table, input_dataset_name}}, sql, output_dataset_name, false,
                        diagnostic_name + ": ")) {
            return false;
        }

        // Store result for downstream nodes
        ctx.node_results[node.id] = output_dataset_name;

        spdlog::info("[Pipeline] {}: {} -> {} rows",
                    diagnostic_name, DatasetRows(input_dataset_name),
                    DatasetRows(output_dataset_name));
        return true;

    } catch (const std::exception& e) {
        ReportError(diagnostic_name + " error: " + std::string(e.what()));
        return false;
    }
}

bool PipelineExecutor::ExecuteSaveDataset(const Node& node, ExecutionContext& ctx) {
    std::string input_dataset_name = GetInputDatasetName(node, ctx);
    if (input_dataset_name.empty()) {
        return false;
    }

    // Get the desired output name from parameters
    auto name_it = node.parameters.find("name");
    std::string output_name = (name_it != node.parameters.end() && !name_it->second.empty())
                              ? name_it->second
                              : "ds_output_" + std::to_string(node.id);
    const std::string raw_output_path = NormalizeDataOutputPath(node.parameters);
    const std::string format = NormalizeDatasetOutputFormat(node.parameters);
    std::string output_path;
    if (!raw_output_path.empty()) {
        std::string extension;
        if (format == "csv") {
            extension = ".csv";
        } else if (format == "parquet") {
            extension = ".parquet";
        } else {
            ReportError("SaveDataset: Unsupported export format: " + format);
            return false;
        }
        output_path = ResolveDatasetExportPath(
            node.parameters, output_name, extension, export_root_, project_root_);
    }
    const auto writing = LockExportPath(output_path);

    spdlog::info("[Pipeline] Saving dataset '{}' as '{}'", input_dataset_name, output_name);

    try {
        auto& registry = DataRegistry::Instance();

        // Get the Arrow dataset from the input
        auto arrow_dataset = registry.GetArrowDataset(input_dataset_name);
        if (!arrow_dataset) {
            ReportError("SaveDataset: Input dataset not found in registry: " + input_dataset_name);
            return false;
        }

        // If the user specified a different name, register it again with the new name
        if (output_name != input_dataset_name) {
            auto arrow_table = arrow_dataset->GetArrowTable();
            registry.RegisterArrowTable(arrow_table, output_name);
        }

        if (!output_path.empty()) {
            bool success = false;
            if (format == "csv") {
                success = registry.ExportTableCSV(input_dataset_name, output_path);
            } else if (format == "parquet") {
                success = registry.ExportTableParquet(input_dataset_name, output_path);
            }

            if (!success) {
                ReportError("SaveDataset: Export failed");
                return false;
            }
        }

        // Store the output dataset name in context
        ctx.node_results[node.id] = output_name;
        ctx.output_dataset = output_path.empty() ? output_name : output_path;

        spdlog::info("[Pipeline] Dataset saved successfully as '{}'",
                     ctx.output_dataset);
        return true;

    } catch (const std::exception& e) {
        ReportError("SaveDataset error: " + std::string(e.what()));
        return false;
    }
}

// ============================================================================
// Phase 2 Week 4 - Additional Tabular Transformation Nodes
// ============================================================================

bool PipelineExecutor::ExecuteFillMissing(const Node& node, ExecutionContext& ctx) {
    std::string input_dataset_name = GetInputDatasetName(node, ctx);
    if (input_dataset_name.empty()) {
        return false;
    }

    const std::string strategy = ToLowerAscii(TrimString(
        ParameterOrDefault(node.parameters, "strategy", "mean")));
    std::string fill_value =
        ParameterOrDefault(node.parameters, "value", "");
    if (fill_value.empty()) {
        fill_value =
            ParameterOrDefault(node.parameters, "fill_value", "0");
    }
    const std::string operation_mode = ToLowerAscii(TrimString(
        ParameterOrDefault(node.parameters, "operation_mode",
                           "fit_transform")));
    const std::string state_path = TrimString(
        ParameterOrDefault(node.parameters, "state_path", ""));
    // Fit + Transform saves at the path the run gave it (TOFIX253).
    const bool save_state = operation_mode == "fit_transform" && !state_path.empty();
    const std::string label_col = TrimString(
        ParameterOrDefault(node.parameters, "label_col", ""));

    std::string output_dataset_name = "ds_fillmissing_" + std::to_string(node.id);

    spdlog::info(
        "[Preprocessing] FillMissing starting mode={} strategy={} input='{}' "
        "save_state={} state_path='{}'",
        operation_mode, strategy, input_dataset_name, save_state, state_path);

    try {
        auto input_table = InputSchemaTable(input_dataset_name);
        if (!input_table) {
            ReportError("FillMissing: Input table is null");
            return false;
        }

        if (operation_mode != "fit_transform" &&
            operation_mode != "transform_only") {
            ReportError(
                "FillMissing: 'operation_mode' must be 'fit_transform' or "
                "'transform_only' (got '" + operation_mode + "')");
            return false;
        }
        if (operation_mode == "transform_only" && state_path.empty()) {
            ReportError(
                "FillMissing: Transform Only needs fitted values. Link a "
                "State, or pick a state file.");
            return false;
        }
        if (strategy != "constant" && strategy != "mean" &&
            strategy != "median" && strategy != "mode") {
            ReportError("FillMissing: Unsupported strategy '" + strategy + "'");
            return false;
        }

        std::vector<std::string> selected_columns = ParseCommaSeparatedNames(
            ParameterOrDefault(node.parameters, "columns", ""));
        if (selected_columns.empty()) {
            for (const auto& field : input_table->schema()->fields()) {
                if (field->name() != label_col && field->name().rfind("__", 0) != 0) {
                    selected_columns.push_back(field->name());
                }
            }
        }
        std::set<std::string> selected_set;
        std::vector<std::string> deduplicated_columns;
        for (const auto& column : selected_columns) {
            if (column == label_col) {
                spdlog::warn(
                    "[Preprocessing] FillMissing excluded label column '{}' "
                    "from fitted preprocessing",
                    label_col);
                continue;
            }
            if (input_table->schema()->GetFieldIndex(column) < 0) {
                ReportError(
                    "FillMissing: configured column '" + column +
                    "' is not present. Update Columns or use a dataset with "
                    "the training schema.");
                return false;
            }
            if (selected_set.insert(column).second) {
                deduplicated_columns.push_back(column);
            }
        }
        selected_columns = std::move(deduplicated_columns);
        if (selected_columns.empty()) {
            ReportError(
                "FillMissing: no feature columns remain after excluding the "
                "label. Select at least one feature column.");
            return false;
        }

        // DuckDB reads the input under this name
        std::string temp_table = "temp_" + std::to_string(node.id);

        FittedPreprocessingState state;
        if (operation_mode == "transform_only") {
            std::string state_error;
            if (!LoadFittedPreprocessingState(
                    state_path, "FillMissing", state, state_error)) {
                ReportError("FillMissing: " + state_error);
                return false;
            }
            if (!ValidateFittedPreprocessingStateSchema(
                    state, input_table->schema(), state_error)) {
                ReportError(state_error);
                return false;
            }
            const auto fitted_strategy =
                state.configuration.find("strategy");
            if (fitted_strategy == state.configuration.end() ||
                fitted_strategy->second != strategy) {
                ReportError(
                    "FillMissing: node strategy '" + strategy +
                    "' does not match the fitted artifact strategy '" +
                    (fitted_strategy == state.configuration.end()
                         ? std::string("unknown")
                         : fitted_strategy->second) +
                    "'. Select the matching artifact or update Strategy.");
                return false;
            }
            selected_columns.clear();
            selected_set.clear();
            for (const auto& feature : state.features) {
                selected_columns.push_back(feature.name);
                selected_set.insert(feature.name);
            }
            spdlog::info(
                "[Preprocessing] FillMissing Transform Only loaded '{}' "
                "(fit_rows={}, features={}, schema={})",
                state_path, state.fit_rows, state.features.size(),
                state.input_schema_fingerprint);
        } else {
            state.operator_name = "FillMissing";
            // The rows the values are fitted from: the Train rows when the
            // run marked them (the fit below reads only those).
            if (input_table->schema()->GetFieldIndex(kSplitPartitionColumn) >= 0) {
                const std::vector<int8_t> parts = PartitionValues(input_table);
                state.fit_rows = static_cast<int64_t>(std::count(parts.begin(), parts.end(), int8_t{0}));
            } else {
                state.fit_rows = DatasetRows(input_dataset_name);
            }
            state.input_schema_fingerprint =
                FingerprintPreprocessingSchema(input_table->schema());
            state.configuration["strategy"] = strategy;
            state.configuration["label_col"] = label_col;

            if (strategy == "constant") {
                for (const auto& column : selected_columns) {
                    const int field_index =
                        input_table->schema()->GetFieldIndex(column);
                    const auto& field =
                        input_table->schema()->field(field_index);
                    std::string ignored_expression;
                    std::string constant_error;
                    if (!BuildFillMissingConstantExpression(
                            field, fill_value, ignored_expression,
                            constant_error)) {
                        ReportError(constant_error);
                        return false;
                    }
                    PreprocessingFeatureState feature;
                    feature.name = column;
                    feature.data_type = field->type()->ToString();
                    double numeric_value = 0.0;
                    if (IsNumericArrowType(field->type()) &&
                        TryParseFiniteDouble(fill_value, numeric_value)) {
                        feature.numeric_values["fill_value"] = numeric_value;
                    } else {
                        feature.string_values["fill_value"] = fill_value;
                    }
                    state.features.push_back(std::move(feature));
                }
            } else {
                std::string aggregate_sql = "SELECT ";
                for (size_t i = 0; i < selected_columns.size(); ++i) {
                    const std::string& column = selected_columns[i];
                    const int field_index =
                        input_table->schema()->GetFieldIndex(column);
                    const auto& field =
                        input_table->schema()->field(field_index);
                    if ((strategy == "mean" || strategy == "median") &&
                        !IsNumericArrowType(field->type())) {
                        ReportError(
                            "FillMissing: strategy '" + strategy +
                            "' requires numeric column '" + column +
                            "' (found " + field->type()->ToString() +
                            "). Set Label column or explicitly choose numeric "
                            "feature Columns.");
                        return false;
                    }
                    if (i > 0) aggregate_sql += ", ";
                    const std::string quoted = QuoteSqlIdentifier(column);
                    const std::string aggregate =
                        strategy == "mean"
                            ? "AVG"
                            : (strategy == "median" ? "MEDIAN" : "MODE");
                    // NaN is missing: it is not averaged, nor counted as a value.
                    aggregate_sql += aggregate + "(" + NanAsNullSql(quoted, field->type()) + ") AS " +
                                     quoted;
                }
                aggregate_sql += " FROM " + temp_table;
                // Fitted on the Train rows when the run marked them (TOFIX178 S0-g3).
                if (input_table->schema()->GetFieldIndex(kSplitPartitionColumn) >= 0)
                    aggregate_sql += " WHERE " + QuoteSqlIdentifier(kSplitPartitionColumn) + " = 0";
                auto fitted_table = FetchStepSql({{temp_table, input_dataset_name}}, aggregate_sql,
                                                 "FillMissing: ");
                if (!fitted_table || fitted_table->num_rows() != 1) {
                    ReportError(
                        "FillMissing: could not compute fitted " + strategy +
                        " values from training data.");
                    return false;
                }
                for (int i = 0; i < fitted_table->num_columns(); ++i) {
                    const auto& column = selected_columns[static_cast<size_t>(i)];
                    const int field_index =
                        input_table->schema()->GetFieldIndex(column);
                    const auto& field =
                        input_table->schema()->field(field_index);
                    auto scalar_result =
                        fitted_table->column(i)->chunk(0)->GetScalar(0);
                    if (!scalar_result.ok() ||
                        !scalar_result.ValueOrDie()->is_valid) {
                        ReportError(
                            "FillMissing: column '" + column +
                            "' has no training values (every Train cell is empty or NaN), so " +
                            strategy +
                            " cannot be fitted. Remove the column or use a "
                            "constant fill value.");
                        return false;
                    }
                    const std::string fitted_value =
                        scalar_result.ValueOrDie()->ToString();
                    PreprocessingFeatureState feature;
                    feature.name = column;
                    feature.data_type = field->type()->ToString();
                    double numeric_value = 0.0;
                    if (IsNumericArrowType(field->type()) &&
                        TryParseFiniteDouble(fitted_value, numeric_value)) {
                        feature.numeric_values["fill_value"] = numeric_value;
                    } else {
                        feature.string_values["fill_value"] = fitted_value;
                    }
                    state.features.push_back(std::move(feature));
                }
            }
        }

        std::map<std::string, const PreprocessingFeatureState*> feature_state;
        for (const auto& feature : state.features) {
            feature_state[feature.name] = &feature;
        }
        std::vector<std::string> select_exprs;
        select_exprs.reserve(input_table->num_columns());
        for (int i = 0; i < input_table->num_columns(); ++i) {
            const auto& field = input_table->schema()->field(i);
            const std::string quoted_column = QuoteSqlIdentifier(field->name());
            std::string expression = quoted_column;

            const auto selected = feature_state.find(field->name());
            if (selected != feature_state.end()) {
                const auto* feature = selected->second;
                std::string fitted_value;
                const auto numeric =
                    feature->numeric_values.find("fill_value");
                if (numeric != feature->numeric_values.end()) {
                    fitted_value =
                        FormatPreprocessingNumericLiteral(numeric->second);
                } else {
                    const auto text =
                        feature->string_values.find("fill_value");
                    if (text == feature->string_values.end()) {
                        ReportError(
                            "FillMissing: state for column '" + field->name() +
                            "' has no fill value. Refit the artifact.");
                        return false;
                    }
                    fitted_value = text->second;
                }
                std::string constant_expression;
                std::string constant_error;
                if (!BuildFillMissingConstantExpression(
                        field, fitted_value, constant_expression,
                        constant_error)) {
                    ReportError(constant_error);
                    return false;
                }
                // NaN in a number column is filled as an empty cell is.
                expression = "COALESCE(" + NanAsNullSql(quoted_column, field->type()) + ", " +
                             constant_expression + ")";
            }

            select_exprs.push_back(expression + " AS " + quoted_column);
        }

        std::string sql = "SELECT ";
        for (size_t i = 0; i < select_exprs.size(); ++i) {
            if (i > 0) {
                sql += ", ";
            }
            sql += select_exprs[i];
        }
        sql += " FROM " + temp_table;

        if (!RunStepSql(node, ctx, {{temp_table, input_dataset_name}}, sql, output_dataset_name, false,
                        "FillMissing: ")) {
            return false;
        }

        if (save_state) {
            std::string state_error;
            if (!SaveFittedPreprocessingState(
                    state_path, state, state_error)) {
                ReportError(
                    "FillMissing: failed to save fitted state: " +
                    state_error);
                return false;
            }
            spdlog::info(
                "[Preprocessing] FillMissing saved fitted state '{}' "
                "(fit_rows={}, features={}, strategy={}, schema={})",
                state_path, state.fit_rows, state.features.size(), strategy,
                state.input_schema_fingerprint);
        }

        // Store result for downstream nodes
        ctx.node_results[node.id] = output_dataset_name;

        spdlog::info(
            "[Preprocessing] FillMissing completed mode={} strategy={} "
            "rows={} features={}",
            operation_mode, strategy, DatasetRows(output_dataset_name),
            state.features.size());
        return true;

    } catch (const std::exception& e) {
        ReportError("FillMissing error: " + std::string(e.what()));
        return false;
    }
}

bool PipelineExecutor::ExecuteSortRows(const Node& node, ExecutionContext& ctx) {
    std::string input_dataset_name = GetInputDatasetName(node, ctx);
    if (input_dataset_name.empty()) {
        return false;
    }

    // Get parameters
    auto columns_it = node.parameters.find("columns");
    if (columns_it == node.parameters.end() || columns_it->second.empty()) {
        ReportError("SortRows: Missing 'columns' parameter");
        return false;
    }

    const std::string order = NormalizeSortOrder(node.parameters);

    const std::string& sort_columns = columns_it->second;
    std::string output_dataset_name = "ds_sort_" + std::to_string(node.id);

    spdlog::info("[Pipeline] Sorting '{}' by columns: {} {}",
                input_dataset_name, sort_columns, order);

    try {
        auto input_table = InputSchemaTable(input_dataset_name);
        if (!input_table) {
            ReportError("SortRows: Input dataset not found in registry");
            return false;
        }
        std::vector<std::string> selected_columns;
        std::string schema_error;
        if (!ResolveExistingColumns(input_table, "SortRows", sort_columns,
                                    selected_columns, schema_error)) {
            ReportError(schema_error);
            return false;
        }
        const std::string quoted_columns = JoinQuotedColumns(selected_columns);

        // DuckDB reads the input under this name
        std::string temp_table = "temp_" + std::to_string(node.id);

        // Execute ORDER BY query
        std::string sql = "SELECT * FROM " + temp_table +
                          " ORDER BY " + quoted_columns + " " + order;
        if (!RunStepSql(node, ctx, {{temp_table, input_dataset_name}}, sql, output_dataset_name, false, "SortRows: ")) {
            return false;
        }

        // Store result for downstream nodes
        ctx.node_results[node.id] = output_dataset_name;

        spdlog::info("[Pipeline] SortRows completed: {} rows", DatasetRows(output_dataset_name));
        return true;

    } catch (const std::exception& e) {
        ReportError("SortRows error: " + std::string(e.what()));
        return false;
    }
}

bool PipelineExecutor::ExecuteJoin(const Node& node, ExecutionContext& ctx) {
    const auto input_dataset_names = GetInputDatasetNames(node, ctx, 2);
    if (input_dataset_names.empty()) {
        return false;
    }

    // Get parameters
    auto join_type_it = node.parameters.find("join_type");
    const std::string raw_join_type =
        (join_type_it != node.parameters.end()) ? join_type_it->second : "inner";
    const std::string join_type = NormalizeJoinTypeSql(raw_join_type);

    auto left_on_it = node.parameters.find("left_on");
    auto right_on_it = node.parameters.find("right_on");
    if (left_on_it == node.parameters.end() || left_on_it->second.empty()) {
        ReportError("Join: Missing 'left_on' parameter");
        return false;
    }
    if (right_on_it == node.parameters.end() || right_on_it->second.empty()) {
        ReportError("Join: Missing 'right_on' parameter");
        return false;
    }

    const std::string& left_dataset_name = input_dataset_names[0];
    const std::string& right_dataset_name = input_dataset_names[1];
    const std::string left_on = TrimString(left_on_it->second);
    const std::string right_on = TrimString(right_on_it->second);
    if (left_on.empty()) {
        ReportError("Join: Missing 'left_on' parameter");
        return false;
    }
    if (right_on.empty()) {
        ReportError("Join: Missing 'right_on' parameter");
        return false;
    }
    std::string output_dataset_name = "ds_join_" + std::to_string(node.id);

    spdlog::info(
        "[Pipeline] Joining '{}' ({}) and '{}' ({}) using {} join",
        left_dataset_name, left_on, right_dataset_name, right_on, join_type);

    try {
        auto left_table = InputSchemaTable(left_dataset_name);
        auto right_table = InputSchemaTable(right_dataset_name);
        if (!left_table || !right_table) {
            ReportError("Join: Input datasets not found in registry");
            return false;
        }
        std::string schema_error;
        if (!RequireColumnExists(left_table, "Join", left_on,
                                 "left input", schema_error) ||
            !RequireColumnExists(right_table, "Join", right_on,
                                 "right input", schema_error)) {
            ReportError(schema_error);
            return false;
        }
        const std::string quoted_left_on = QuoteSqlIdentifier(left_on);
        const std::string quoted_right_on = QuoteSqlIdentifier(right_on);

        // DuckDB reads both inputs under these names
        std::string left_temp = "temp_left_" + std::to_string(node.id);
        std::string right_temp = "temp_right_" + std::to_string(node.id);

        // Execute JOIN query
        std::string sql = "SELECT * FROM " + left_temp + " " + join_type + " JOIN " +
                         right_temp + " ON " + left_temp + "." + quoted_left_on +
                         " = " + right_temp + "." + quoted_right_on;

        if (!RunStepSql(node, ctx, {{left_temp, left_dataset_name}, {right_temp, right_dataset_name}}, sql,
                        output_dataset_name, false, "Join: ")) {
            return false;
        }
        const auto result = DataRegistry::Instance().GetTableRef(output_dataset_name);

        // Store result for downstream nodes
        ctx.node_results[node.id] = output_dataset_name;

        spdlog::info("[Pipeline] Join completed: {} rows, {} columns",
                    result ? result->rows : 0, result ? result->columns : 0);
        return true;

    } catch (const std::exception& e) {
        ReportError("Join error: " + std::string(e.what()));
        return false;
    }
}

bool PipelineExecutor::ExecuteGroupBy(const Node& node, ExecutionContext& ctx) {
    std::string input_dataset_name = GetInputDatasetName(node, ctx);
    if (input_dataset_name.empty()) {
        return false;
    }

    // Get parameters
    auto group_columns_it = node.parameters.find("group_columns");
    if (group_columns_it == node.parameters.end() || group_columns_it->second.empty()) {
        ReportError("GroupBy: Missing 'group_columns' parameter");
        return false;
    }

    auto agg_it = node.parameters.find("aggregations");
    if (agg_it == node.parameters.end() || agg_it->second.empty()) {
        ReportError("GroupBy: Missing 'aggregations' parameter");
        return false;
    }

    const std::string& group_columns = group_columns_it->second;
    const std::string& aggregations = agg_it->second;
    std::string output_dataset_name = "ds_groupby_" + std::to_string(node.id);

    spdlog::info("[Pipeline] GroupBy on '{}': columns={}, agg={}",
                input_dataset_name, group_columns, aggregations);

    try {
        auto input_table = InputSchemaTable(input_dataset_name);
        if (!input_table) {
            ReportError("GroupBy: Input dataset not found in registry");
            return false;
        }
        std::vector<std::string> selected_columns;
        std::string schema_error;
        if (!ResolveExistingColumns(input_table, "GroupBy", group_columns,
                                    selected_columns, schema_error)) {
            ReportError(schema_error);
            return false;
        }
        const std::string quoted_group_columns = JoinQuotedColumns(selected_columns);
        std::string aggregation_expressions;
        if (!BuildGroupByAggregationExpressions(input_table, aggregations, node.parameters,
                                                aggregation_expressions,
                                                schema_error)) {
            ReportError(schema_error);
            return false;
        }

        // DuckDB reads the input under this name
        std::string temp_table = "temp_" + std::to_string(node.id);

        // Execute GROUP BY query
        // Aggregations format: "COUNT(*) as count, SUM(amount) as total"
        std::string sql = "SELECT " + quoted_group_columns + ", " +
                         aggregation_expressions +
                         " FROM " + temp_table + " GROUP BY " + quoted_group_columns;

        if (!RunStepSql(node, ctx, {{temp_table, input_dataset_name}}, sql, output_dataset_name, false, "GroupBy: ")) {
            return false;
        }

        // Store result for downstream nodes
        ctx.node_results[node.id] = output_dataset_name;

        spdlog::info("[Pipeline] GroupBy completed: {} groups", DatasetRows(output_dataset_name));
        return true;

    } catch (const std::exception& e) {
        ReportError("GroupBy error: " + std::string(e.what()));
        return false;
    }
}

void PipelineExecutor::UpdateProgress(float progress, const std::string& status) {
    progress_ = progress;
    std::string shown;
    {
        std::lock_guard<std::mutex> lock(status_mutex_);
        if (!status.empty()) current_status_ = status;
        shown = current_status_;
    }
    if (progress_callback_) {
        progress_callback_(progress, shown);
    }
}

namespace {
// The error slot of the node task on this thread (PipelineExecutor::Error).
thread_local std::string* task_error = nullptr;

struct TaskErrorScope {
    explicit TaskErrorScope(std::string& error) { task_error = &error; }
    ~TaskErrorScope() { task_error = nullptr; }
};
}  // namespace

std::string& PipelineExecutor::Error() { return task_error ? *task_error : last_error_; }

// Keep the cancellation registry valid even if input setup or Run throws.
struct PipelineExecutor::ActiveSql {
    PipelineExecutor& owner;
    SqlTransform transform;

    explicit ActiveSql(PipelineExecutor& executor) : owner(executor) {
        std::lock_guard<std::mutex> lock(owner.active_sql_mutex_);
        if (owner.cancel_requested_) transform.Interrupt();
        owner.active_sql_.insert(&transform);
    }
    ~ActiveSql() {
        std::lock_guard<std::mutex> lock(owner.active_sql_mutex_);
        owner.active_sql_.erase(&transform);
    }
};

void PipelineExecutor::ReportError(const std::string& error) {
    Error() = error;
    spdlog::error("[Pipeline] Pipeline execution error: {}", error);
}

void PipelineExecutor::ReportMissingInput(const std::string& step) {
    // The input lookups (GetInputDatasetName, AdmitInputTable) report why they
    // failed, e.g. an input over the data budget; keep that reason and add the
    // generic one only when none was given.
    if (Error().empty()) ReportError(step + ": No input connection or dataset not found");
}

void PipelineExecutor::NotifyNodeExecution(
    const Node& node,
    PipelineNodeExecutionEvent event,
    const std::string& status) {
    if (node_execution_callback_) {
        node_execution_callback_(node.id, event,
                                 status.empty() ? node.name : status);
    }
}

// Phase 7: Improved error message helper with actionable suggestions
std::string PipelineExecutor::GetImprovedErrorMessage(const std::string& node_type, const std::string& error_category, const std::string& details) {
    std::string message;

    if (error_category == "no_input") {
        message = node_type + ": No input dataset connected\n"
                  "Suggestion: Connect a FileInput or upstream transformation node";
    } else if (error_category == "dataset_not_found") {
        message = node_type + ": Input dataset not found\n"
                  "Suggestion: Ensure the upstream node executed successfully";
    } else if (error_category == "missing_parameter") {
        message = node_type + ": Missing required parameter '" + details + "'\n"
                  "Suggestion: Configure the node by right-clicking and selecting 'Configure'";
    } else if (error_category == "column_not_found") {
        message = node_type + ": Column '" + details + "' not found in dataset\n"
                  "Suggestion: Check dataset schema or use SelectColumns node first";
    } else if (error_category == "query_failed") {
        message = node_type + ": SQL query execution failed\n"
                  "Details: " + details + "\n"
                  "Suggestion: Check your filter conditions, column names, or SQL syntax";
    } else if (error_category == "empty_result") {
        message = node_type + ": Query returned 0 rows\n"
                  "Suggestion: Check filter conditions or use less restrictive thresholds";
    } else if (error_category == "type_mismatch") {
        message = node_type + ": Cannot apply numeric operation to text column\n"
                  "Suggestion: Use TextVectorize node to convert text to numbers first";
    } else if (error_category == "invalid_path") {
        message = node_type + ": File not found at path: " + details + "\n"
                  "Suggestion: Check file path, ensure file exists, and has correct permissions";
    } else if (error_category == "register_failed") {
        message = node_type + ": Failed to register table with DuckDB\n"
                  "Details: " + details + "\n"
                  "Suggestion: Check dataset format and memory availability";
    } else {
        // Fallback to generic message
        message = node_type + ": " + details;
    }

    return message;
}

void PipelineExecutor::NotifyCompletion(bool success) {
    if (completion_callback_) {
        completion_callback_(success);
    }
}

// ============================================================================
// Phase 5 Week 7 - Node Editor Handoff
// ============================================================================

bool PipelineExecutor::ExecuteDeployToNodeEditor(const Node& node, ExecutionContext& ctx) {
    std::string input_dataset_name = GetInputDatasetName(node, ctx);
    if (input_dataset_name.empty()) {
        return false;
    }

    // Get the desired output name from parameters (optional)
    auto name_it = node.parameters.find("name");
    std::string deployment_name = (name_it != node.parameters.end() && !name_it->second.empty())
                                  ? name_it->second
                                  : "deployed_" + std::to_string(node.id);

    spdlog::info("[Pipeline] Preparing dataset '{}' for Node Editor deployment as '{}'",
                input_dataset_name, deployment_name);

    try {
        auto& registry = DataRegistry::Instance();

        // Get the Arrow dataset from the input
        auto arrow_dataset = registry.GetArrowDataset(input_dataset_name);
        if (!arrow_dataset) {
            ReportError("DeployToNodeEditor: Input dataset not found in registry: " + input_dataset_name);
            return false;
        }

        // If the user specified a different name, register it again with the new name
        if (deployment_name != input_dataset_name) {
            auto arrow_table = arrow_dataset->GetArrowTable();
            registry.RegisterArrowTable(arrow_table, deployment_name);
        }

        // Tag dataset for deployment
        ctx.deployment_dataset = deployment_name;
        ctx.deployment_ready = true;

        // Also store in output_dataset for consistency
        ctx.node_results[node.id] = deployment_name;
        ctx.output_dataset = deployment_name;

        spdlog::info("[Pipeline] Dataset ready for deployment: '{}'", deployment_name);
        return true;

    } catch (const std::exception& e) {
        ReportError("DeployToNodeEditor error: " + std::string(e.what()));
        return false;
    }
}

// ============================================================================
// Phase 6 Week 8-9: Advanced Nodes Implementation
// ============================================================================

const std::string* PipelineExecutor::ResultForOutput(const ExecutionContext& ctx, int node_id,
                                                     std::optional<int> source_pin) {
    if (source_pin.has_value() && *source_pin > 0) {
        const auto pin_result = ctx.node_pin_results.find({node_id, *source_pin});
        if (pin_result != ctx.node_pin_results.end() && !pin_result->second.empty()) return &pin_result->second;
    }
    const auto result = ctx.node_results.find(node_id);
    if (result == ctx.node_results.end() || result->second.empty()) return nullptr;
    return &result->second;
}

std::string PipelineExecutor::PartitionedSource(int input_node, const std::string& name, const ExecutionContext& ctx) {
    if (!split_policy_ || !source_node_ids_.count(input_node)) return name;
    // A supplied Validation / Test input joins the training input's rows; it
    // is not a source of its own.
    if (input_node == split_policy_->validation_input || input_node == split_policy_->test_input) return name;
    if (split_policy_->training_input >= 0 && input_node != split_policy_->training_input) return name;
    auto& registry = DataRegistry::Instance();
    const auto dataset = registry.GetArrowDataset(name);
    if (!dataset || !dataset->GetArrowTable()) {
        // Train on all rows keeps the graph's test rows out of what its steps
        // learn, so it needs the rows in memory to mark them.
        if (split_policy_->all_rows) {
            ReportError("Training on all rows needs the rows of '" + name +
                        "' in memory to keep the graph's test rows out of what the data steps learn, and they are "
                        "kept on disk");
            return {};
        }
        // A table kept on disk is not partitioned yet: its steps fit on every row.
        spdlog::warn("[Pipeline] '{}' is on disk: the steps after it learn from every row, not the Train rows only",
                     name);
        return name;
    }
    const auto& policy = *split_policy_;
    // Train on all rows has no validation part: a separate Validation input
    // would have nowhere to go.
    if (policy.all_rows && policy.validation_input >= 0) {
        ReportError("Training on all rows trains on the training and validation rows together, and this Data Split "
                    "takes a separate Validation input: remove that input to train on all rows");
        return {};
    }
    // A cross-validation fold carves its own validation part from the
    // training rows; a separate Validation input has no place in it.
    if (policy.fold && policy.validation_input >= 0) {
        ReportError("Cross-validation carves each fold's validation part from the training rows, and this Data Split "
                    "takes a separate Validation input: remove that input to cross-validate the graph");
        return {};
    }
    // The tables this source's copy is made from: its own, then the supplied
    // Validation / Test tables when it is the training input (a fold leaves
    // a supplied Test input out: its marks 2 are the fold's held-out rows).
    struct SuppliedInput {
        int8_t part;
        std::string role, label;
        std::shared_ptr<arrow::Table> table;
    };
    std::vector<SuppliedInput> supplied_inputs;
    if (policy.Supplies() && input_node == policy.training_input && !policy.fold) {
        for (const auto& [supplied_node, part, role, supplied_label] :
             {std::tuple{policy.validation_input, int8_t{1}, std::string("Validation"), policy.validation_label_column},
              std::tuple{policy.test_input, int8_t{2}, std::string("Test"), policy.test_label_column}}) {
            if (supplied_node < 0) continue;
            const std::string* supplied_name = ResultForOutput(ctx, supplied_node, std::nullopt);
            const auto supplied = supplied_name ? registry.GetArrowDataset(*supplied_name) : nullptr;
            if (!supplied || !supplied->GetArrowTable()) {
                spdlog::warn("[Pipeline] the {} input is not in memory: training reads its rows without the steps "
                             "before the Data Split",
                             role);
                continue;
            }
            supplied_inputs.push_back({part, role, supplied_label, supplied->GetArrowTable()});
        }
    }
    std::vector<std::shared_ptr<arrow::Table>> made_from = {dataset->GetArrowTable()};
    for (const auto& supplied : supplied_inputs) made_from.push_back(supplied.table);

    const std::string key = name + "|" + split_policy_key_;
    std::lock_guard<std::mutex> lock(partitioned_mutex_);
    if (const auto it = partitioned_sources_.find(key);
        it != partitioned_sources_.end() && registry.GetArrowDataset(it->second.name)) {
        bool same_tables = it->second.made_from.size() == made_from.size();
        for (size_t i = 0; same_tables && i < made_from.size(); ++i)
            same_tables = it->second.made_from[i].lock() == made_from[i];
        if (same_tables) return it->second.name;
        spdlog::info("[Pipeline] '{}' changed since its split was marked: marking it again", name);
    }
    // Stratified by the label, or by the event column of a time-to-event
    // target (owner D7).
    const SplitPartitionOptions split =
        SplitOptionsOf(policy, *dataset->GetArrowTable(), "[Pipeline] Train rows of '" + name + "'");
    if (policy.stratified && !split.stratified && policy.training_input >= 0 &&
        policy.stratify_column.empty() && !policy.shares_by_model && !policy.whole_classes) {
        const auto reason = policy.label_column.empty() ? "no source label is selected" :
            "source label '" + policy.label_column + "' is missing or ambiguous";
        ReportError("Data Split cannot stratify '" + name + "' before preprocessing because " + reason +
                    ". Select a label available on Data Input or turn off Stratified.");
        return {};
    }
    if (policy.stratified && !split.stratified)
        spdlog::warn("[Pipeline] the column '{}'{} is not in '{}', or gives no shares there: its partition is not stratified",
                     policy.stratify_column.empty() ? policy.label_column : policy.stratify_column,
                     policy.stratify_fallback_column.empty() ? std::string()
                                                             : " (nor '" + policy.stratify_fallback_column + "')",
                     name);
    // A cross-validation fold marks by the fold plan; the split's test rows
    // are left out of the table.
    auto partitioned = policy.fold ? MarkFoldRows(dataset->GetArrowTable(), split, *policy.fold, split.log_context)
                                   : AddSplitPartitionColumn(dataset->GetArrowTable(), split);
    if (!partitioned.ok()) {
        // A fold's rows must be its own: the step fails with the reason.
        if (policy.fold) {
            ReportError(partitioned.status().message());
            return {};
        }
        // The way out at the Data Split: parts of whole classes need a class
        // in every row whatever Stratified says.
        const char* const at_the_split = policy.whole_classes ? "set the Data Split's Parts are made of to Rows"
                                                              : "turn the Data Split's Stratified off";
        // A step after it that learns from the Train rows would learn from
        // every row, the Validation and Test rows too: the run stops with the
        // reason. With none, the rows go on unmarked (training splits the
        // steps' table itself).
        if (const auto learner = learning_step_after_.find(input_node); learner != learning_step_after_.end()) {
            ReportError("'" + name + "' cannot be marked into Train, Validation and Test rows (" +
                        partitioned.status().message() + "), and '" + learner->second +
                        "' after it learns from the Train rows: it would learn from every row, the Validation and "
                        "Test rows too. Fix that column in the data the Data Input reads, or " + at_the_split);
            return {};
        }
        // Train on all rows keeps the graph's test rows by these marks: no
        // marks, no test rows to keep out.
        if (policy.all_rows) {
            ReportError("Training on all rows marks the rows of '" + name +
                        "' into training and test rows, and they cannot be marked (" + partitioned.status().message() +
                        "). Fix that column in the data the Data Input reads, or " + at_the_split);
            return {};
        }
        spdlog::warn("[Pipeline] '{}' could not be partitioned ({}): no step after it learns from the Train rows, so "
                     "its rows go on unmarked",
                     name, partitioned.status().ToString());
        return name;
    }
    std::shared_ptr<arrow::Table> rows = partitioned.ValueOrDie();
    // Train on all rows: the split's validation rows train with its training
    // rows, so the steps learn from the whole pool; its test rows stay out.
    if (policy.all_rows && !policy.fold) {
        auto pooled = JoinValidationToTrain(rows);
        if (!pooled.ok()) {
            ReportError(pooled.status().message());
            return {};
        }
        rows = pooled.ValueOrDie();
    }
    // The supplied Validation / Test rows (TOFIX178 S0-g4): the steps after
    // the training input transform them as they transform its rows.
    for (const auto& supplied : supplied_inputs) {
        auto joined = AppendSuppliedRows(rows, supplied.table, supplied.part, policy.label_column, supplied.label,
                                         supplied.role);
        if (!joined.ok()) {
            ReportError(joined.status().message());
            return {};  // the step fails with the reason
        }
        spdlog::info("[Pipeline] the {} input's {} rows join '{}': the steps transform them as they transform "
                     "its rows, with what they learned from its Train rows",
                     supplied.role, supplied.table->num_rows(), name);
        rows = joined.ValueOrDie();
    }
    const std::string partitioned_name = name + "__split";
    if (!registry.RegisterArrowTable(rows, partitioned_name)) return name;
    partitioned_sources_[key] = PartitionedCopy{partitioned_name, {made_from.begin(), made_from.end()}};
    {
        std::lock_guard<std::mutex> owned(owned_mutex_);
        owned_names_[input_node].insert(partitioned_name);  // released with its Data Input
    }
    return partitioned_name;
}

std::string PipelineExecutor::ResultAsRead(int node_id) {
    const auto result = last_node_results_.find(node_id);
    if (result == last_node_results_.end()) return {};
    std::lock_guard<std::mutex> lock(partitioned_mutex_);
    const auto marked = partitioned_sources_.find(result->second + "|" + split_policy_key_);
    return marked == partitioned_sources_.end() ? result->second : marked->second.name;
}

void PipelineExecutor::WarnWhenMarksWereLost(const Node& node, const std::vector<Node>& nodes,
                                             const ExecutionContext& ctx) {
    if (!split_policy_ || !node.runtime_type || !PipelineStepLearnsFromTrainRows(*node.runtime_type) ||
        IsTransformOnly(node.parameters))
        return;
    // The rows a node hands on are marked: a Data Input by its marked copy, a
    // step by its table. A result that is no table has no marks to lose.
    const auto marked = [&](int id) {
        const auto result = ctx.node_results.find(id);
        if (result == ctx.node_results.end()) return false;
        if (source_node_ids_.count(id)) {
            std::lock_guard<std::mutex> lock(partitioned_mutex_);
            return partitioned_sources_.count(result->second + "|" + split_policy_key_) > 0;
        }
        const auto table = InputSchemaTable(result->second);
        return !table || table->schema()->GetFieldIndex(kSplitPartitionColumn) >= 0;
    };
    std::set<int> seen;
    std::queue<int> pending;
    const auto look_at = [&](const Node& reader) {
        for (const auto& link : reader.input_links)  // an extra output (coefficients) is no table of the rows
            if (link.source_pin_index.value_or(0) == 0 && !source_node_ids_.count(link.node_id) &&
                !marked(link.node_id) && seen.insert(link.node_id).second)
                pending.push(link.node_id);
    };
    look_at(node);
    while (!pending.empty()) {
        const Node* step = FindNodeById(nodes, pending.front());
        pending.pop();
        if (!step) continue;
        if (std::none_of(step->input_links.begin(), step->input_links.end(),
                         [&](const InputLink& link) { return marked(link.node_id); })) {
            look_at(*step);
            continue;
        }
        spdlog::warn("[Pipeline] '{}' learns from every row, the Validation and Test rows too: '{}' before it left out "
                     "the rows' Train, Validation and Test marks. {}",
                     node.name, step->name,
                     step->type == "SQLQuery"
                         ? std::string("Add ") + kSplitPartitionColumn + " to the columns its query selects"
                         : std::string("Prepare its table in a graph of its own and read that table with a Data Input"));
        return;
    }
}

std::string PipelineExecutor::GetInputDatasetName(const Node& node, ExecutionContext& ctx) {
    const auto input_dataset_names = GetInputDatasetNames(node, ctx, 1);
    if (input_dataset_names.empty()) {
        return "";
    }
    return input_dataset_names.front();
}

bool PipelineExecutor::StepReadsInputFiles(const Node& node) {
    using gui::NodeType;
    static const std::set<NodeType> sql_steps = {
        NodeType::FilterRows, NodeType::SelectColumns, NodeType::RemoveDuplicateRows,
        NodeType::FillMissingValues, NodeType::SortRows, NodeType::JoinTables, NodeType::GroupByAggregate,
        NodeType::TextCleanNode, NodeType::TextTokenizer, NodeType::CountVectorizer,
        NodeType::TimeSeriesWindow, NodeType::TimeSeriesFeatures, NodeType::TimeSeriesLag,
        NodeType::Differencing, NodeType::PolynomialFeaturesNode, NodeType::BinningNode,
        NodeType::RuleEngine, NodeType::UnitConverter, NodeType::ValueCounts, NodeType::CellExtractor,
        NodeType::CellUpdater, NodeType::RowAppender, NodeType::Unpivot, NodeType::StringManipulation,
        NodeType::MathFormula, NodeType::CombinePredictions};
    if (node.type == "SQLQuery" || (node.runtime_type && sql_steps.count(*node.runtime_type) > 0)) return true;
    // Exports write a table on disk a row group at a time (TOFIX157).
    if (node.type == "DataOutput" || node.type == "ExportCSV" || node.type == "ExportJSON" || node.type == "ExportParquet")
        return true;
    // Operators that stream read their input a row group at a time.
    auto& factory = PipelineOperatorFactory::Instance();
    if (!node.runtime_type || !factory.HasOperator(*node.runtime_type)) return false;
    const auto op = factory.Create(*node.runtime_type);
    return op && op->SupportsStreaming();
}

std::filesystem::path PipelineExecutor::PipelineCacheRoot() const {
    if (!project_root_.empty()) return std::filesystem::path(project_root_) / "cache" / "pipeline";
    std::error_code error;
    return std::filesystem::temp_directory_path(error) / "cyxwiz" / "pipeline";
}

std::shared_ptr<arrow::Table> PipelineExecutor::InputSchemaTable(const std::string& dataset) const {
    auto& registry = DataRegistry::Instance();
    if (const auto memory = registry.GetArrowDataset(dataset)) return memory->GetArrowTable();
    if (const auto disk = registry.GetParquetBackedDataset(dataset))
        return arrow::Table::MakeEmpty(disk->GetSchema()).ValueOr(nullptr);
    return nullptr;
}

int64_t PipelineExecutor::DatasetRows(const std::string& dataset) const {
    const auto table = DataRegistry::Instance().GetTableRef(dataset);
    return table ? table->rows : 0;
}

std::shared_ptr<std::mutex> PipelineExecutor::NameLock(const std::string& key) {
    std::lock_guard<std::mutex> lock(step_files_mutex_);
    auto& entry = name_locks_[key];
    if (!entry) entry = std::make_shared<std::mutex>();
    return entry;
}

std::unique_lock<std::mutex> PipelineExecutor::LockExportPath(const std::string& path) {
    if (path.empty()) return {};
    // The lock lives in name_locks_ until the next run starts.
    return std::unique_lock<std::mutex>(*NameLock("export:" + path));
}

void PipelineExecutor::RemoveUnusedStepFiles() {
    std::lock_guard<std::mutex> lock(step_files_mutex_);
    name_locks_.clear();
    std::error_code error;
    auto& registry = DataRegistry::Instance();
    for (auto it = step_result_files_.begin(); it != step_result_files_.end();) {
        const auto disk = registry.GetParquetBackedDataset(it->first);
        if (disk && disk->GetFilePath() == it->second) {
            ++it;
            continue;
        }
        std::filesystem::remove(it->second, error);
        it = error ? std::next(it) : step_result_files_.erase(it);  // still mapped: next time
    }
}

bool PipelineExecutor::PrepareStepSqlInputs(const std::vector<StepSqlInput>& inputs, const std::string& sql,
                                            std::vector<SqlTransformInput>& files, uint64_t& input_bytes,
                                            bool& any_on_disk) {
    // The time-series steps order rows by DuckDB's rowid, which a table has
    // and a view on a file does not: a file input is loaded into DuckDB.
    static const std::regex rowid_pattern(R"(\browid\b)", std::regex::icase);
    const bool needs_rowid = std::regex_search(sql, rowid_pattern);
    input_bytes = 0;
    any_on_disk = false;
    for (const auto& input : inputs) {
        SqlTransformInput file;
        file.alias = input.alias;
        // A disk table's own file, read in place; a memory table as it is
        // (DuckDB scans its Arrow batches, TOFIX178 0.5).
        auto& registry = DataRegistry::Instance();
        if (const auto disk = registry.GetParquetBackedDataset(input.dataset)) {
            file.parquet_path = disk->GetFilePath();
            file.schema = disk->GetSchema();
            file.load_file = needs_rowid;
            input_bytes += disk->GetInMemoryBytesEstimate();
            any_on_disk = true;
        } else if (const auto memory = registry.GetArrowDataset(input.dataset);
                   memory && memory->GetArrowTable()) {
            file.table = memory->GetArrowTable();
            if (!input.columns.empty()) {
                std::vector<int> wanted;
                for (const auto& name : input.columns) {
                    const int index = file.table->schema()->GetFieldIndex(name);
                    if (index >= 0) wanted.push_back(index);
                }
                if (const auto narrowed = file.table->SelectColumns(wanted); narrowed.ok()) file.table = *narrowed;
            }
            input_bytes += memory->GetMemoryUsage();
        } else {
            ReportError("input dataset '" + input.dataset + "' is not a table");
            return false;
        }
        files.push_back(std::move(file));
    }
    return true;
}

std::shared_ptr<arrow::Table> PipelineExecutor::FetchStepSql(const std::vector<StepSqlInput>& inputs,
                                                             const std::string& sql,
                                                             const std::string& error_prefix) {
    std::vector<SqlTransformInput> files;
    uint64_t input_bytes = 0;
    bool any_on_disk = false;
    if (!PrepareStepSqlInputs(inputs, sql, files, input_bytes, any_on_disk)) return nullptr;
    ActiveSql active(*this);
    active.transform.AllowAnyTypes();
    const auto result = active.transform.Run(sql, files);
    if (!result.ok) {
        if (!result.cancelled) ReportError(error_prefix + result.error);
        return nullptr;
    }
    return result.table;
}

void PipelineExecutor::RecordStepSql(const Node& node, ExecutionContext& ctx, const std::vector<StepSqlInput>& inputs,
                                     const std::string& sql) {
    StepSqlRecord record;
    record.sql = sql;
    for (const auto& input : inputs) record.inputs.emplace_back(input.alias, input.dataset);
    ctx.node_sql[node.id] = std::move(record);
}

bool PipelineExecutor::RunStepSql(const Node& node, ExecutionContext& ctx, const std::vector<StepSqlInput>& inputs,
                                  const std::string& sql, const std::string& output_name, bool exact_types,
                                  const std::string& error_prefix, const std::vector<std::string>& new_model_outputs) {
    std::vector<SqlTransformInput> files;
    uint64_t input_bytes = 0;
    bool any_on_disk = false;
    if (!PrepareStepSqlInputs(inputs, sql, files, input_bytes, any_on_disk)) return false;
    // A result from a large input may be large too: DuckDB writes it to a
    // file instead of handing back a table (D1).
    const bool to_file = any_on_disk || input_bytes > DataResultThresholdBytes();
    // The cache folder is made only for a result that goes there: a run in a
    // scratch folder leaves nothing in the project.
    const std::string result_path = to_file ? NewStepResultPath(output_name) : std::string();
    std::error_code error;

    ActiveSql active(*this);
    if (!exact_types) active.transform.AllowAnyTypes();
    if (to_file) active.transform.WriteResultTo(result_path);
    const auto result = active.transform.Run(sql, files);
    if (!result.ok) {
        if (to_file) std::filesystem::remove(result_path, error);
        if (!result.cancelled) ReportError(error_prefix + result.error);
        return false;
    }
    RecordStepSql(node, ctx, inputs, sql);
    // DuckDB hands back plain fields: a result column with the name of an
    // input column a model step added is that column still (TOFIX274 274.2a).
    std::vector<std::shared_ptr<arrow::Schema>> input_schemas;
    for (const auto& file : files) input_schemas.push_back(file.table ? file.table->schema() : file.schema);
    if (!to_file) {
        DataRegistry::Instance().RegisterArrowTable(
            KeepModelOutputMarks(result.table, input_schemas, new_model_outputs), output_name);
        return true;
    }
    return RegisterStepResultFile(node, output_name, result_path, result.rows_written, input_schemas,
                                  new_model_outputs);
}

std::string PipelineExecutor::NewStepResultPath(const std::string& output_name) const {
    const auto results = PipelineCacheRoot() / "results";
    std::error_code error;
    std::filesystem::create_directories(results, error);
    return (results / (output_name + "_" +
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".parquet")).string();
}

bool PipelineExecutor::RegisterStepResultFile(const Node& node, const std::string& output_name,
                                              const std::string& path, int64_t rows,
                                              const std::vector<std::shared_ptr<arrow::Schema>>& mark_sources,
                                              const std::vector<std::string>& new_model_outputs) {
    // A result up to the threshold is read back into memory (as before);
    // a larger one stays a Parquet file.
    auto& registry = DataRegistry::Instance();
    std::error_code error;
    auto written = ParquetBackedDataset::Open(path, output_name);
    if (!written) {
        ReportError(node.name + ": could not open its result '" + path + "'");
        return false;
    }
    if (written->GetInMemoryBytesEstimate() <= DataResultThresholdBytes()) {
        auto table = written->ReadAll();
        written.reset();
        if (!table) {
            ReportError(node.name + ": could not read its result '" + path + "'");
            return false;
        }
        registry.RegisterArrowTable(KeepModelOutputMarks(table, mark_sources, new_model_outputs), output_name);
        std::filesystem::remove(path, error);
        return true;
    }
    registry.UnregisterTabularDataset(output_name);
    registry.RegisterParquetBacked(output_name, written);
    {
        std::lock_guard<std::mutex> lock(step_files_mutex_);
        step_result_files_[output_name] = path;
    }
    spdlog::info("[Pipeline] {}: {} rows kept on disk ({})", node.name, rows, path);
    return true;
}

bool PipelineExecutor::PassInputThrough(const Node& node, const std::string& input_dataset,
                                        const std::string& output_name) {
    // A check's output is its input: the same table, or the same file.
    auto& registry = DataRegistry::Instance();
    const auto disk = registry.GetParquetBackedDataset(input_dataset);
    if (!disk) {
        const auto memory = registry.GetArrowDataset(input_dataset);
        if (!memory) {
            ReportError(node.type + ": input dataset '" + input_dataset + "' is not a table");
            return false;
        }
        registry.RegisterArrowTable(memory->GetArrowTable(), output_name);
        return true;
    }
    auto same = ParquetBackedDataset::Open(disk->GetFilePath(), output_name);
    if (!same) {
        ReportError(node.type + ": could not open '" + disk->GetFilePath() + "'");
        return false;
    }
    registry.UnregisterTabularDataset(output_name);
    registry.RegisterParquetBacked(output_name, same);
    return true;
}

bool PipelineExecutor::RunStreamingOperator(const Node& node, IPipelineOperator& op,
                                            const std::string& input_dataset, const std::string& output_name) {
    auto& registry = DataRegistry::Instance();
    const auto disk = registry.GetParquetBackedDataset(input_dataset);
    const auto memory = disk ? nullptr : registry.GetArrowDataset(input_dataset);
    const auto memory_table = memory ? memory->GetArrowTable() : nullptr;
    if (!disk && !memory_table) {
        ReportError(node.type + ": input dataset '" + input_dataset + "' is not a table");
        return false;
    }
    // One row group of a file, or 128K rows of a table, at a time.
    constexpr int64_t kBatchRows = 128 * 1024;
    const int batches = disk ? disk->GetNumRowGroups()
                             : static_cast<int>((memory_table->num_rows() + kBatchRows - 1) / kBatchRows);
    auto batch_at = [&](int index) -> std::shared_ptr<arrow::Table> {
        if (disk) return disk->ReadRowGroup(index);
        return memory_table->Slice(static_cast<int64_t>(index) * kBatchRows, kBatchRows);
    };
    const auto schema = disk ? disk->GetSchema() : memory_table->schema();
    auto fail = [&](const std::string& message) {
        ReportError(node.type + ": " + message);
        return false;
    };
    if (auto status = op.BeginStream(schema); !status.ok()) return fail(status.ToString());
    if (op.PassesInputThrough()) {
        // A check reads every batch; its output is its input, not copied.
        for (int index = 0; index < batches; ++index) {
            if (cancel_requested_) return fail("cancelled");
            const auto batch = batch_at(index);
            if (!batch) return fail("could not read rows of '" + input_dataset + "'");
            if (auto status = op.FitBatch(batch); !status.ok()) return fail(status.ToString());
        }
        if (auto status = op.EndFit(); !status.ok()) return fail(status.ToString());
        if (auto status = op.EndStream(); !status.ok()) return fail(status.ToString());
        return PassInputThrough(node, input_dataset, output_name);
    }
    if (op.NeedsFitPass()) {
        for (int index = 0; index < batches; ++index) {
            if (cancel_requested_) return fail("cancelled");
            const auto batch = batch_at(index);
            if (!batch) return fail("could not read rows of '" + input_dataset + "'");
            // Learns from the Train rows only (TOFIX178 S0-g3); every row is transformed.
            auto train_rows = TrainRowsOf(batch);
            if (!train_rows.ok()) return fail(train_rows.status().ToString());
            if (auto status = op.FitBatch(train_rows.ValueOrDie()); !status.ok()) return fail(status.ToString());
        }
        if (auto status = op.EndFit(); !status.ok()) return fail(status.ToString());
    }
    const std::string path = NewStepResultPath(output_name);
    std::shared_ptr<arrow::io::FileOutputStream> out;
    std::unique_ptr<parquet::arrow::FileWriter> writer;
    std::error_code error;
    auto abandon = [&](const std::string& message) {
        if (writer) (void)writer->Close();
        if (out) (void)out->Close();
        std::filesystem::remove(path, error);
        return fail(message);
    };
    int64_t rows = 0;
    for (int index = 0; index < batches; ++index) {
        if (cancel_requested_) return abandon("cancelled");
        const auto batch = batch_at(index);
        if (!batch) return abandon("could not read rows of '" + input_dataset + "'");
        auto applied = op.ApplyBatch(batch);
        if (!applied.ok()) return abandon(applied.status().ToString());
        const auto table = applied.ValueOrDie();
        if (!writer) {
            auto opened = arrow::io::FileOutputStream::Open(path);
            if (!opened.ok()) return abandon(opened.status().ToString());
            out = *opened;
            auto props = parquet::WriterProperties::Builder().compression(parquet::Compression::ZSTD)->build();
            // The Arrow schema is stored so field metadata (a label's class
            // names) survives the round trip; the fit pass already saw every
            // row, so the first batch's metadata is the whole table's.
            auto arrow_props = parquet::ArrowWriterProperties::Builder().store_schema()->build();
            auto made = parquet::arrow::FileWriter::Open(*table->schema(), arrow::default_memory_pool(), out, props,
                                                         arrow_props);
            if (!made.ok()) return abandon(made.status().ToString());
            writer = std::move(*made);
        }
        if (auto status = writer->WriteTable(*table, kBatchRows); !status.ok()) return abandon(status.ToString());
        rows += table->num_rows();
    }
    if (!writer) {
        // No rows: an empty table with the output's schema.
        auto applied = op.ApplyBatch(arrow::Table::MakeEmpty(schema).ValueOr(nullptr));
        if (!applied.ok()) return fail(applied.status().ToString());
        registry.RegisterArrowTable(applied.ValueOrDie(), output_name);
        auto status = op.EndStream();
        return status.ok() || fail(status.ToString());
    }
    auto closed = writer->Close();
    if (closed.ok()) closed = out->Close();
    writer.reset();
    out.reset();
    if (!closed.ok()) return abandon(closed.ToString());
    if (auto status = op.EndStream(); !status.ok()) return abandon(status.ToString());
    spdlog::info("[Pipeline] {}: streamed {} rows in {} batches", node.name, rows, batches);
    return RegisterStepResultFile(node, output_name, path, rows);
}

std::string PipelineExecutor::AdmitInputTable(const Node& node, const std::string& name) {
    // Steps read their input as an in-memory table (TOFIX154 step 2). An input
    // kept on disk is read whole when that fits the data budget (reading needs
    // about twice the table); otherwise the run stops here, before loading.
    auto& registry = DataRegistry::Instance();
    if (registry.GetArrowDataset(name)) return name;
    const auto disk = registry.GetParquetBackedDataset(name);
    if (!disk) return name;  // not a table (images, text): the step reports it
    // One copy per run, shared by the steps that read it; a copy from another
    // run or executor may be stale and is replaced.
    const std::string admitted = name + "_in_memory";
    // A sibling reading the same input now: wait for it, then share its copy.
    const auto name_lock = NameLock("admit:" + name);
    std::lock_guard<std::mutex> reading(*name_lock);
    bool this_run = false;
    {
        std::lock_guard<std::mutex> lock(step_files_mutex_);
        this_run = std::find(admitted_inputs_.begin(), admitted_inputs_.end(), admitted) != admitted_inputs_.end();
    }
    if (this_run && registry.GetArrowDataset(admitted)) return admitted;
    registry.UnregisterTabularDataset(admitted);
    const uint64_t table_bytes = disk->GetInMemoryBytesEstimate();
    const uint64_t budget = DataBudgetShareBytes();  // siblings running now read theirs too
    if (table_bytes * 2 > budget) {
        ReportError(node.name + ": its input (" + sqlstep::FormatCount(disk->GetNumRows()) + " rows) is on disk and needs about " +
                    FormatDataBytes(table_bytes * 2) + " of memory to read, over the data budget of " +
                    FormatDataBytes(budget) + ". Select fewer columns in Data Input, or raise the data budget "
                    "in Preferences > Data.");
        return "";
    }
    spdlog::info("[Pipeline] {}: reading its input from disk ({} rows, about {})", node.name,
                 disk->GetNumRows(), FormatDataBytes(table_bytes));
    auto table = disk->ReadAll();
    if (!table || !registry.RegisterArrowTable(table, admitted)) {
        ReportError(node.name + ": could not read its input from '" + disk->GetFilePath() + "'");
        return "";
    }
    {
        std::lock_guard<std::mutex> lock(step_files_mutex_);
        admitted_inputs_.push_back(admitted);
    }
    return admitted;
}

std::vector<std::string> PipelineExecutor::GetInputDatasetNames(
    const Node& node,
    ExecutionContext& ctx,
    size_t expected_count) {
    if (node.inputs.size() != expected_count) {
        ReportError(node.type + ": expected " + std::to_string(expected_count) +
                    " input dataset(s), got " + std::to_string(node.inputs.size()));
        return {};
    }

    std::vector<std::string> dataset_names;
    dataset_names.reserve(expected_count);
    for (size_t i = 0; i < node.inputs.size(); ++i) {
        const int input_node_id = node.inputs[i];
        // input_links runs parallel to inputs; a link from output pin >= 1
        // reads that pin's table.
        const std::optional<int> source_pin =
            i < node.input_links.size() ? node.input_links[i].source_pin_index : std::nullopt;
        const std::string* name = ResultForOutput(ctx, input_node_id, source_pin);
        if (name == nullptr) {
            ReportError(node.type + ": input dataset from node " +
                        std::to_string(input_node_id) + " not found");
            return {};
        }
        // Steps that read files (SQL, streaming operators) are not admitted.
        const std::string source = PartitionedSource(input_node_id, *name, ctx);
        if (source.empty()) return {};
        const std::string admitted = StepReadsInputFiles(node) ? source : AdmitInputTable(node, source);
        if (admitted.empty()) return {};
        dataset_names.push_back(admitted);
    }
    return dataset_names;
}

std::string PipelineExecutor::GetInputDatasetForPin(
    const Node& node,
    ExecutionContext& ctx,
    int target_pin_index) {
    for (const auto& link : node.input_links) {
        if (link.target_pin_index != target_pin_index) {
            continue;
        }
        const std::string* result = ResultForOutput(ctx, link.node_id, link.source_pin_index);
        if (result == nullptr) {
            ReportError(node.type + ": Data input on pin " +
                        std::to_string(target_pin_index) +
                        " is not available from node " +
                        std::to_string(link.node_id));
            return {};
        }
        const std::string source = PartitionedSource(link.node_id, *result, ctx);
        if (source.empty()) return {};
        return StepReadsInputFiles(node) ? source : AdmitInputTable(node, source);
    }
    ReportError(node.type + ": required Data input pin " +
                std::to_string(target_pin_index) + " is not connected");
    return {};
}

std::string PipelineExecutor::GetInputModelArtifactForPin(
    const Node& node,
    ExecutionContext& ctx,
    int target_pin_index,
    const std::string& what) {
    for (const auto& link : node.input_links) {
        if (link.target_pin_index != target_pin_index) {
            continue;
        }
        if (link.source_pin_index.has_value() &&
            *link.source_pin_index != 1) {
            ReportError(node.type + ": " + what + " input must come from the "
                        "upstream " + what + " output connector");
            return {};
        }
        const auto artifact = ctx.model_artifacts.find(link.node_id);
        if (artifact == ctx.model_artifacts.end() || artifact->second.empty()) {
            ReportError(node.type + ": fitted " + what + " from node " +
                        std::to_string(link.node_id) + " is not available");
            return {};
        }
        return artifact->second;
    }
    ReportError(node.type + ": required " + what + " input pin " +
                std::to_string(target_pin_index) + " is not connected");
    return {};
}

bool PipelineExecutor::FailUnsupportedNode(const Node& node, const std::string& reason) {
    ReportError(node.type + " is not executable in the legacy Data Studio pipeline path: " +
                reason);
    return false;
}

namespace {
// Thrown from an operator's progress report when the process grew past the
// safe memory budget; caught around the operator's run.
struct OperatorMemoryLimitReached {
    std::string message;
};
}  // namespace

bool PipelineExecutor::ExecutePipelineOperatorNode(
    const Node& node,
    ExecutionContext& ctx,
    gui::NodeType type) {
    const std::string output_dataset_name = OperatorOutputName(node.type, node.id);
    std::map<std::string, std::string> operator_parameters = node.parameters;
    // File parameters saved project-relative resolve against the project root,
    // like Data Input and export paths (otherwise the process directory is used).
    for (const char* file_parameter : {"vocab_file", "vectors_file", "vectors_path"}) {
        auto file_it = operator_parameters.find(file_parameter);
        if (file_it != operator_parameters.end() && !file_it->second.empty()) {
            file_it->second = ResolveProjectDataPath(file_it->second, project_root_);
        }
    }
    std::string input_dataset_name;
    if (type == gui::NodeType::RegressionModelPredictor) {
        input_dataset_name = GetInputDatasetForPin(node, ctx, 0);
        const std::string model_path =
            GetInputModelArtifactForPin(node, ctx, 1);
        if (input_dataset_name.empty() || model_path.empty()) {
            return false;
        }
        operator_parameters["model_path"] = model_path;
    } else if (type == gui::NodeType::ClassicModelPredictor) {
        // The Model input (this run's fitted model) wins; without it the saved
        // model file, project-relative like Data Input files.
        input_dataset_name = GetInputDatasetForPin(node, ctx, 0);
        if (input_dataset_name.empty()) {
            return false;
        }
        const bool model_linked = std::any_of(
            node.input_links.begin(), node.input_links.end(),
            [](const auto& link) { return link.target_pin_index == 1; });
        if (model_linked) {
            const std::string model_path =
                GetInputModelArtifactForPin(node, ctx, 1);
            if (model_path.empty()) {
                return false;
            }
            operator_parameters["model_path"] = model_path;
        } else {
            auto saved = operator_parameters.find("model_path");
            if (saved != operator_parameters.end() && !TrimString(saved->second).empty()) {
                saved->second = ResolveProjectDataPath(TrimString(saved->second), project_root_);
            }
        }
    } else if (type == gui::NodeType::LinearSolve || type == gui::NodeType::LinearProjection) {
        // The rows on pin 0; a second table on pin 1 (handed to the operator below).
        input_dataset_name = GetInputDatasetForPin(node, ctx, 0);
    } else {
        input_dataset_name = GetInputDatasetName(node, ctx);
    }
    if (input_dataset_name.empty()) {
        ReportMissingInput(node.type);
        return false;
    }

    auto& registry = DataRegistry::Instance();
    auto input_table = InputSchemaTable(input_dataset_name);
    // Sparse features (a vectorizer set to Sparse) go to a step that reads them (TOFIX129 D9).
    const auto sparse_input = input_table ? nullptr : registry.GetSparseFeatureDataset(input_dataset_name);
    if (!input_table && !sparse_input) {
        ReportError(node.type + ": input dataset '" + input_dataset_name + "' is not a table");
        return false;
    }

    auto& factory = PipelineOperatorFactory::Instance();
    if (!factory.HasOperator(type)) {
        ReportError(node.type + ": no PipelineOperatorFactory registration exists");
        return false;
    }

    auto op = factory.Create(type);
    if (!op) {
        ReportError(node.type + ": PipelineOperatorFactory returned null operator");
        return false;
    }
    PipelineOperatorExecutionContext operator_context;
    operator_context.cancellation_requested =
        [this]() { return cancel_requested_.load(); };
    op->SetExecutionContext(std::move(operator_context));
    if (const int pin = op->SecondTablePin(); pin >= 0) {
        const bool linked = std::any_of(node.input_links.begin(), node.input_links.end(),
                                        [pin](const auto& link) { return link.target_pin_index == pin; });
        std::shared_ptr<arrow::Table> second;
        if (linked) {
            const std::string name = GetInputDatasetForPin(node, ctx, pin);
            second = name.empty() ? nullptr : InputSchemaTable(name);
            if (!second) {
                ReportError(node.type + ": its second input (pin " + std::to_string(pin + 1) + ") is not a table");
                return false;
            }
        }
        op->SetSecondTable(second);
    }
    // The runtime memory guard (TOFIX178 S0-e2, as training's own preparation
    // had): a step whose process memory grows by the safe budget - the data
    // budget, at most 90% of the memory free when it starts - stops with the
    // numbers instead of exhausting the machine.
    const std::function<ProcessMemorySnapshot()> read_memory =
        process_memory_probe_ ? process_memory_probe_ : std::function<ProcessMemorySnapshot()>(DetectProcessMemorySnapshot);
    const auto memory_baseline = read_memory();
    const MaterializationMemoryPolicy memory_policy;
    const uint64_t safe_budget = SaturatingScaleBytes(
        DetectMaterializationMemorySnapshot().available_bytes, memory_policy.blocked_fraction);
    const uint64_t data_budget = DataBudgetBytes();
    const uint64_t memory_limit = data_budget > 0 && safe_budget > 0 ? std::min(data_budget, safe_budget)
                                                                      : std::max(data_budget, safe_budget);
    // A long step (word2vec training, a vectorizer) reports its own progress:
    // Background Tasks shows it as the run's status, the run's share unchanged.
    op->SetProgressCallback([this, id = node.id, name = node.name, memory_baseline, memory_limit,
                             read_memory](const PipelineOperatorProgress& event) {
        if (memory_limit > 0 && memory_baseline.detected) {
            const auto now = read_memory();
            if (now.detected && now.resident_bytes > memory_baseline.resident_bytes &&
                now.resident_bytes - memory_baseline.resident_bytes >= memory_limit) {
                throw OperatorMemoryLimitReached{
                    "the memory guard stopped '" + name + "': the Engine grew by " +
                    FormatMaterializationBytes(now.resident_bytes - memory_baseline.resident_bytes) +
                    " while it ran, the limit is " + FormatMaterializationBytes(memory_limit) +
                    ". Use fewer rows or columns (Sample Rows, Select Columns) and run it again."};
            }
        }
        if (operator_figures_callback_ && (!event.figures.empty() || !event.notes.empty())) {
            OperatorFigures figures = event.Figures();
            figures.node_id = id;
            figures.node_name = name;
            operator_figures_callback_(figures);
        }
        if (event.message.empty()) return;
        UpdateProgress(progress_.load(), name + ": " + event.message + " (" +
                                             std::to_string(static_cast<int>(event.progress * 100.0f + 0.5f)) + "%)");
    });

    std::string configure_error;
    if (!op->Configure(operator_parameters, configure_error)) {
        ReportError(configure_error.empty()
                        ? node.type + ": operator configuration failed"
                        : configure_error);
        return false;
    }

    if (sparse_input) {
        if (!op->AcceptsSparseInput()) {
            ReportError(node.type + ": its input is sparse features (a vectorizer set to Sparse), which this step cannot read: "
                                    "set the vectorizer's Output format to Dense, or put Truncated SVD between them");
            return false;
        }
        arrow::Result<std::shared_ptr<arrow::Table>> mapped;
        try {
            mapped = op->ApplySparseInput(*sparse_input);
        } catch (const OperatorMemoryLimitReached& stop) {
            ReportError(node.type + ": " + stop.message);
            return false;
        }
        if (!mapped.ok()) {
            ReportError(node.type + ": operator execution failed: " + mapped.status().ToString());
            return false;
        }
        if (!registry.RegisterArrowTable(mapped.ValueOrDie(), output_dataset_name)) {
            ReportError(node.type + ": failed to register operator output dataset");
            return false;
        }
        ctx.node_results[node.id] = output_dataset_name;
        ctx.output_dataset = output_dataset_name;
        if (std::string outcome = op->OutcomeSummary(); !outcome.empty()) ctx.node_outcomes[node.id] = std::move(outcome);
        return true;
    }

    std::string schema_error;
    if (!ValidatePipelineOperatorInputSchema(input_table, node.type,
                                             operator_parameters, type,
                                             schema_error)) {
        ReportError(schema_error);
        return false;
    }

    // Sparse output (a Count / TF-IDF vectorizer set to Sparse, TOFIX178
    // S0-f): a CSR feature dataset made from the whole input; training batches
    // it as sparse, made dense only at the model.
    std::string output_format =
        operator_parameters.count("output_format") ? operator_parameters.at("output_format") : std::string();
    std::transform(output_format.begin(), output_format.end(), output_format.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (output_format == "sparse") {
        if (!op->SupportsSparseFeatureOutput()) {
            ReportError(node.type + ": its Output format is Sparse, but this step makes tables only");
            return false;
        }
        if (const auto ref = registry.GetTableRef(input_dataset_name); ref && ref->kind == TableRef::Kind::Parquet) {
            input_dataset_name = AdmitInputTable(node, input_dataset_name);
            if (input_dataset_name.empty()) return false;
            input_table = InputSchemaTable(input_dataset_name);
        }
        arrow::Result<std::shared_ptr<SparseFeatureDataset>> sparse;
        try {
            sparse = op->ApplySparse(input_table, output_dataset_name);
        } catch (const OperatorMemoryLimitReached& stop) {
            ReportError(node.type + ": " + stop.message);
            return false;
        }
        if (!sparse.ok()) {
            ReportError(node.type + ": operator execution failed: " + sparse.status().ToString());
            return false;
        }
        if (!registry.RegisterSparseFeatureDataset(sparse.ValueOrDie())) {
            ReportError(node.type + ": failed to register its sparse features");
            return false;
        }
        spdlog::info("[Pipeline] {}: {} rows, {} sparse features", node.name, sparse.ValueOrDie()->GetNumRows(),
                     sparse.ValueOrDie()->GetNumFeatures());
        ctx.node_results[node.id] = output_dataset_name;
        ctx.output_dataset = output_dataset_name;
        if (std::string outcome = op->OutcomeSummary(); !outcome.empty()) ctx.node_outcomes[node.id] = std::move(outcome);
        return true;
    }

    // An operator that streams runs a row group at a time when its input is
    // on disk or large (TOFIX154 step 4); the others read it whole (admitted).
    const auto input_ref = registry.GetTableRef(input_dataset_name);
    if (op->SupportsStreaming() && input_ref &&
        (input_ref->kind == TableRef::Kind::Parquet || input_ref->bytes > DataResultThresholdBytes())) {
        try {
            if (!RunStreamingOperator(node, *op, input_dataset_name, output_dataset_name)) return false;
        } catch (const OperatorMemoryLimitReached& stop) {
            ReportError(node.type + ": " + stop.message);
            return false;
        }
        ctx.node_results[node.id] = output_dataset_name;
        ctx.output_dataset = output_dataset_name;
        if (std::string outcome = op->OutcomeSummary(); !outcome.empty()) {
            ctx.node_outcomes[node.id] = std::move(outcome);
        }
        return true;
    }

    // A check that needs every row judges an input on disk with one query.
    if (input_ref && input_ref->kind == TableRef::Kind::Parquet && op->PassesInputThrough()) {
        if (const auto sql = op->CheckSql(); !sql.empty()) {
            const auto verdict = FetchStepSql({{"input", input_dataset_name}}, sql, node.type + ": ");
            if (!verdict) return false;
            if (auto status = op->JudgeSql(verdict); !status.ok()) {
                ReportError(node.type + ": " + status.ToString());
                return false;
            }
            if (!PassInputThrough(node, input_dataset_name, output_dataset_name)) return false;
            ctx.node_results[node.id] = output_dataset_name;
            ctx.output_dataset = output_dataset_name;
            if (std::string outcome = op->OutcomeSummary(); !outcome.empty()) {
                ctx.node_outcomes[node.id] = std::move(outcome);
            }
            return true;
        }
    }

    // Not streaming (this configuration needs every row at once): an input
    // on disk is admitted now, read whole or stopped with the numbers.
    if (input_ref && input_ref->kind == TableRef::Kind::Parquet) {
        input_dataset_name = AdmitInputTable(node, input_dataset_name);
        if (input_dataset_name.empty()) return false;
        input_table = InputSchemaTable(input_dataset_name);
    }

    WarnIfDenseTextVectorizerMaterializationIsLarge(
        node.type, operator_parameters, input_table);

    arrow::Result<std::shared_ptr<arrow::Table>> result;
    try {
        result = op->Apply(input_table);
    } catch (const OperatorMemoryLimitReached& stop) {
        ReportError(node.type + ": " + stop.message);
        return false;
    }
    if (!result.ok()) {
        ReportError(node.type + ": operator execution failed: " +
                    result.status().ToString());
        return false;
    }

    auto output_table = result.ValueOrDie();
    auto output_dataset = registry.RegisterArrowTable(output_table, output_dataset_name);
    if (!output_dataset) {
        ReportError(node.type + ": failed to register operator output dataset");
        return false;
    }

    ctx.node_results[node.id] = output_dataset_name;
    ctx.output_dataset = output_dataset_name;
    const auto extra_outputs = op->ExtraOutputs();
    for (size_t i = 0; i < extra_outputs.size(); ++i) {
        if (!extra_outputs[i]) continue;
        const int pin = static_cast<int>(i) + 1;
        const std::string pin_dataset_name = output_dataset_name + "_pin" + std::to_string(pin);
        if (!registry.RegisterArrowTable(extra_outputs[i], pin_dataset_name)) {
            ReportError(node.type + ": failed to register output pin " + std::to_string(pin));
            return false;
        }
        ctx.node_pin_results[{node.id, pin}] = pin_dataset_name;
    }
    if (std::string outcome = op->OutcomeSummary(); !outcome.empty()) {
        ctx.node_outcomes[node.id] = std::move(outcome);
    }

    if (type == gui::NodeType::LinearRegressionNode ||
        type == gui::NodeType::PolynomialRegressionNode ||
        type == gui::NodeType::DecisionTreeClassifier ||
        type == gui::NodeType::RandomForestClassifier ||
        type == gui::NodeType::GradientBoostingClassifier ||
        type == gui::NodeType::NaiveBayesClassifier ||
        type == gui::NodeType::KNNClassifier ||
        type == gui::NodeType::LogisticRegressionNode ||
        type == gui::NodeType::SVMClassifier ||
        type == gui::NodeType::SVMRegressor ||
        type == gui::NodeType::CoxModel) {
        const auto model_path = operator_parameters.find("model_path");
        if (model_path == operator_parameters.end() ||
            model_path->second.empty() ||
            !std::filesystem::is_regular_file(model_path->second)) {
            ReportError(node.type +
                        ": fitted Model artifact was not produced");
            return false;
        }
        ctx.model_artifacts[node.id] = model_path->second;
        spdlog::info("[Pipeline] {} Model output registered: '{}'",
                     node.type, model_path->second);
    }

    spdlog::debug("[Pipeline] {} routed through PipelineOperatorFactory: {} rows, {} columns",
                 node.type, output_table->num_rows(), output_table->num_columns());
    return true;
}

// ============================================================================
// Text Processing Nodes
// ============================================================================

bool PipelineExecutor::ExecuteTextClean(const Node& node, ExecutionContext& ctx) {
    const std::string diagnostic_name =
        node.type == "TextCleanNode" ? "TextCleanNode" : "TextClean";
    std::string input_dataset_name = GetInputDatasetName(node, ctx);
    if (input_dataset_name.empty()) {
        ReportMissingInput(diagnostic_name);
        return false;
    }

    // Get parameters
    bool lowercase = OptionalBooleanParameterIsTrue(node.parameters, "lowercase");
    bool remove_html = OptionalBooleanParameterIsTrue(node.parameters, "remove_html");
    bool remove_special_chars =
        OptionalBooleanParameterIsTrue(node.parameters,
                                       "remove_special_chars");
    // remove_stopwords=true is rejected by ValidateNodeRuntimeParameters
    // until dictionary-backed stop-word removal is implemented.

    auto column_it = node.parameters.find("text_column");
    std::string text_column = (column_it != node.parameters.end()) ? column_it->second : "text";

    std::string output_dataset_name = "ds_textclean_" + std::to_string(node.id);

    spdlog::info("[Pipeline] {} on column '{}' from '{}'",
                 diagnostic_name, text_column, input_dataset_name);

    try {
        auto& registry = DataRegistry::Instance();
        auto input_table = InputSchemaTable(input_dataset_name);
        if (!input_table) {
            ReportError(diagnostic_name + ": Input dataset not found");
            return false;
        }
        std::string schema_error;
        if (!RequireColumnKind(input_table, diagnostic_name, text_column,
                               "string", IsStringArrowType, schema_error)) {
            ReportError(schema_error);
            return false;
        }
        if (const auto mode = node.parameters.find("html_mode");
            mode != node.parameters.end() && mode->second == "parsed_html") {
            const auto parameter = [&](const char* key) {
                const auto value = node.parameters.find(key);
                return value == node.parameters.end() ? std::string{} : value->second;
            };
            auto table = CleanHtmlDocumentTable(input_table, text_column,
                parameter("html_begin_comment"), parameter("html_end_comment"),
                [this] { return cancel_requested_.load(); });
            if (!registry.RegisterArrowTable(table, output_dataset_name))
                throw std::runtime_error("Failed to register parsed HTML result");
            ctx.node_results[node.id] = output_dataset_name;
            spdlog::info("[Pipeline] {} parsed HTML completed: {} rows; original text and source fields preserved", diagnostic_name, table->num_rows());
            return true;
        }
        const std::string quoted_text_column = QuoteSqlIdentifier(text_column);
        const std::string quoted_output_column =
            QuoteSqlIdentifier(text_column + "_cleaned");
        std::string temp_table = "temp_" + std::to_string(node.id);

        // Build SQL transformation chain
        std::string sql = "SELECT *, ";
        std::string transform = quoted_text_column;

        if (remove_html) {
            transform = "regexp_replace(" + transform + ", '<[^>]*>', '', 'g')";
        }
        if (remove_special_chars) {
            // Punctuation and symbols go; letters, digits and accents of
            // every script stay (TOFIX129 D8: [^a-zA-Z0-9] erased accented
            // letters and every non-Latin word).
            transform = "regexp_replace(" + transform + ", '[^\\p{L}\\p{N}\\p{M}\\s]', '', 'g')";
        }
        if (lowercase) {
            transform = "lower(" + transform + ")";
        }
        // Remove extra whitespace
        transform = "regexp_replace(" + transform + ", '\\s+', ' ', 'g')";
        transform = "trim(" + transform + ")";

        sql += transform + " AS " + quoted_output_column + " FROM " + temp_table;

        if (!RunStepSql(node, ctx, {{temp_table, input_dataset_name}}, sql, output_dataset_name, false, diagnostic_name + ": ")) {
            return false;
        }
        ctx.node_results[node.id] = output_dataset_name;

        spdlog::info("[Pipeline] {} completed: {} rows",
                     diagnostic_name, DatasetRows(output_dataset_name));
        return true;

    } catch (const std::exception& e) {
        ReportError(diagnostic_name + " error: " + std::string(e.what()));
        return false;
    }
}

bool PipelineExecutor::ExecuteTextTokenize(const Node& node, ExecutionContext& ctx) {
    std::string input_dataset_name = GetInputDatasetName(node, ctx);
    if (input_dataset_name.empty()) {
        ReportMissingInput("TextTokenize");
        return false;
    }

    auto column_it = node.parameters.find("text_column");
    std::string text_column = (column_it != node.parameters.end()) ? column_it->second : "text";

    auto method_it = node.parameters.find("method");
    std::string method =
        (method_it != node.parameters.end() && !method_it->second.empty())
            ? ToLowerAscii(TrimString(method_it->second))
            : "word";

    std::string output_dataset_name = "ds_texttokenize_" + std::to_string(node.id);

    spdlog::info("[Pipeline] TextTokenize ({}) on column '{}' from '{}'",
                method, text_column, input_dataset_name);

    try {
        auto input_table = InputSchemaTable(input_dataset_name);
        if (!input_table) {
            ReportError("TextTokenize: Input dataset not found");
            return false;
        }
        std::string schema_error;
        if (!RequireColumnKind(input_table, "TextTokenize", text_column,
                               "string", IsStringArrowType, schema_error)) {
            ReportError(schema_error);
            return false;
        }
        const std::string quoted_text_column = QuoteSqlIdentifier(text_column);
        const std::string quoted_tokens_column =
            QuoteSqlIdentifier(text_column + "_tokens");
        std::string temp_table = "temp_" + std::to_string(node.id);

        std::string sql;
        if (method == "word") {
            // Split on whitespace and punctuation
            sql = "SELECT *, string_split_regex(" + quoted_text_column +
                  ", '\\s+') AS " + quoted_tokens_column + " FROM " + temp_table;
        } else if (method == "sentence") {
            // Split on sentence boundaries
            sql = "SELECT *, string_split_regex(" + quoted_text_column +
                  ", '[.!?]+') AS " + quoted_tokens_column + " FROM " + temp_table;
        } else if (method == "character") {
            // Split into characters (list of individual chars)
            sql = "SELECT *, string_split(" + quoted_text_column +
                  ", '') AS " + quoted_tokens_column + " FROM " + temp_table;
        } else {
            sql = "SELECT *, string_split(" + quoted_text_column +
                  ", ' ') AS " + quoted_tokens_column + " FROM " + temp_table;
        }

        if (!RunStepSql(node, ctx, {{temp_table, input_dataset_name}}, sql, output_dataset_name, false, "TextTokenize: ")) {
            return false;
        }
        ctx.node_results[node.id] = output_dataset_name;

        spdlog::info("[Pipeline] TextTokenize completed: {} rows", DatasetRows(output_dataset_name));
        return true;

    } catch (const std::exception& e) {
        ReportError("TextTokenize error: " + std::string(e.what()));
        return false;
    }
}

bool PipelineExecutor::ExecuteTextVectorize(const Node& node, ExecutionContext& ctx) {
    std::string input_dataset_name = GetInputDatasetName(node, ctx);
    if (input_dataset_name.empty()) {
        ReportMissingInput("TextVectorize");
        return false;
    }

    auto column_it = node.parameters.find("text_column");
    std::string text_column = (column_it != node.parameters.end()) ? column_it->second : "text";

    auto method_it = node.parameters.find("method");
    std::string method =
        (method_it != node.parameters.end() && !method_it->second.empty())
            ? ToLowerAscii(TrimString(method_it->second))
            : "count";

    std::string output_dataset_name = "ds_textvectorize_" + std::to_string(node.id);

    spdlog::info("[Pipeline] TextVectorize ({}) on column '{}' from '{}'",
                method, text_column, input_dataset_name);

    try {
        // For MVP: Create simple word count features
        // Full implementation would use TF-IDF or embeddings from backend
        auto input_table = InputSchemaTable(input_dataset_name);
        if (!input_table) {
            ReportError("TextVectorize: Input dataset not found");
            return false;
        }
        std::string schema_error;
        if (!RequireColumnKind(input_table, "TextVectorize", text_column,
                               "string", IsStringArrowType, schema_error)) {
            ReportError(schema_error);
            return false;
        }
        const std::string quoted_text_column = QuoteSqlIdentifier(text_column);
        std::string temp_table = "temp_" + std::to_string(node.id);

        // Create simple features: text length, word count
        std::string sql = "SELECT *, "
                         "length(" + quoted_text_column + ") AS " +
                         QuoteSqlIdentifier("text_length") + ", "
                         "length(" + quoted_text_column + ") - length(replace(" +
                         quoted_text_column + ", ' ', '')) + 1 AS " +
                         QuoteSqlIdentifier("word_count") + " "
                         "FROM " + temp_table;

        if (!RunStepSql(node, ctx, {{temp_table, input_dataset_name}}, sql, output_dataset_name, false, "TextVectorize: ")) {
            return false;
        }
        ctx.node_results[node.id] = output_dataset_name;

        spdlog::info("[Pipeline] TextVectorize completed: {} rows, basic features added",
                    DatasetRows(output_dataset_name));
        return true;

    } catch (const std::exception& e) {
        ReportError("TextVectorize error: " + std::string(e.what()));
        return false;
    }
}

bool PipelineExecutor::ExecuteNERSequenceBuilder(const Node& node,
                                                 ExecutionContext& ctx) {
    const std::string input_dataset_name = GetInputDatasetName(node, ctx);
    if (input_dataset_name.empty()) {
        ReportError(
            "NERSequenceBuilder: No input connection or input dataset not found");
        return false;
    }

    try {
        auto& registry = DataRegistry::Instance();
        auto input_dataset = registry.GetArrowDataset(input_dataset_name);
        if (!input_dataset) {
            ReportError("NERSequenceBuilder: Input dataset not found: " +
                        input_dataset_name);
            return false;
        }

        auto input_table = input_dataset->GetArrowTable();
        std::vector<NERSequenceRow> rows;
        std::string row_error;
        if (!ExtractNERSequenceRowsFromTable(input_table, node.parameters,
                                             rows, row_error)) {
            ReportError(row_error);
            return false;
        }

        NERSequenceBuilderConfig config;
        config.token_vocabulary.lowercase =
            OptionalBooleanParameterIsTrue(node.parameters, "lowercase");

        const int64_t min_frequency = OptionalIntegerParameterOrDefault(
            node.parameters, "min_frequency",
            OptionalIntegerParameterOrDefault(node.parameters, "min_freq", 1));
        const int64_t max_size = OptionalIntegerParameterOrDefault(
            node.parameters, "max_size",
            OptionalIntegerParameterOrDefault(node.parameters, "max_vocab_size",
                                              0));

        config.token_vocabulary.min_frequency =
            static_cast<size_t>(std::max<int64_t>(1, min_frequency));
        config.pos_vocabulary.min_frequency =
            static_cast<size_t>(std::max<int64_t>(1, min_frequency));
        config.tag_vocabulary.min_frequency =
            static_cast<size_t>(std::max<int64_t>(1, min_frequency));
        config.token_vocabulary.max_size =
            static_cast<size_t>(std::max<int64_t>(0, max_size));
        config.pos_vocabulary.max_size =
            static_cast<size_t>(std::max<int64_t>(0, max_size));
        config.tag_vocabulary.max_size =
            static_cast<size_t>(std::max<int64_t>(0, max_size));

        config.batcher.max_sequence_length = static_cast<size_t>(
            std::max<int64_t>(0, OptionalIntegerParameterOrDefault(
                                     node.parameters, "max_sequence_length", 0)));
        config.batcher.tag_ignore_index = OptionalIntegerParameterOrDefault(
            node.parameters, "ignore_index", -100);
        config.use_pos_tags =
            !ParameterOrDefault(node.parameters, "pos_column", "").empty();
        config.require_tags = true;

        const auto result = BuildNERSequenceData(rows, config);
        auto output_table =
            MakeNERSequenceTable(result);
        const std::string output_dataset_name =
            "ds_ner_sequence_" + std::to_string(node.id);
        registry.RegisterArrowTable(output_table, output_dataset_name);
        ctx.node_results[node.id] = output_dataset_name;

        spdlog::info(
            "NERSequenceBuilder node {} materialized {} encoded sequence rows",
            node.id, output_table->num_rows());
        return true;
    } catch (const std::exception& ex) {
        ReportError(std::string("NERSequenceBuilder error: ") + ex.what());
        return false;
    }
}

bool PipelineExecutor::ExecuteSequenceVocabulary(const Node& node, ExecutionContext& ctx) {
    const std::string input_dataset_name = GetInputDatasetName(node, ctx);
    if (input_dataset_name.empty()) {
        ReportMissingInput(node.type);
        return false;
    }

    const bool is_token = node.runtime_type == gui::NodeType::TokenVocabulary;
    const bool is_pos = node.runtime_type == gui::NodeType::POSVocabulary;
    const bool is_tag = node.runtime_type == gui::NodeType::NERTagVocabulary;
    const char* default_column =
        is_token ? "tokens" : (is_pos ? "pos_tags" : "ner_tags");
    const std::string column =
        ParameterOrDefault(node.parameters, "column", default_column);

    try {
        auto& registry = DataRegistry::Instance();
        auto input_dataset = registry.GetArrowDataset(input_dataset_name);
        if (!input_dataset) {
            ReportError(node.type + ": Input dataset not found");
            return false;
        }

        auto input_table = input_dataset->GetArrowTable();
        std::vector<std::vector<std::string>> sequences;
        std::string sequence_error;
        if (!ExtractStringSequencesFromColumn(input_table, node.type, column,
                                              sequences, sequence_error)) {
            ReportError(sequence_error);
            return false;
        }

        SequenceVocabularyConfig config;
        config.kind = is_tag ? SequenceVocabularyKind::Tag
                    : (is_pos ? SequenceVocabularyKind::PartOfSpeech
                              : SequenceVocabularyKind::Token);
        config.lowercase =
            OptionalBooleanParameterIsTrue(node.parameters, "lowercase");
        config.min_frequency = static_cast<size_t>(OptionalIntegerParameterOrDefault(
            node.parameters, "min_frequency",
            OptionalIntegerParameterOrDefault(node.parameters, "min_freq", 1)));
        config.max_size = static_cast<size_t>(OptionalIntegerParameterOrDefault(
            node.parameters, "max_size",
            OptionalIntegerParameterOrDefault(node.parameters, "max_vocab_size", 0)));
        config.pad_token = ParameterOrDefault(node.parameters, "pad_token", "[PAD]");
        config.unk_token = ParameterOrDefault(node.parameters, "unk_token", "[UNK]");

        const auto vocabulary = BuildSequenceVocabulary(sequences, config);
        const auto vocabulary_table = MakeSequenceVocabularyTable(vocabulary);
        const std::string output_dataset_name =
            "ds_sequence_vocab_" + std::to_string(node.id);

        registry.RegisterArrowTable(vocabulary_table, output_dataset_name);
        ctx.node_results[node.id] = output_dataset_name;
        spdlog::info("[Pipeline] {} built {} entries from column '{}'",
                     node.type, vocabulary.Size(), column);
        return true;
    } catch (const std::exception& e) {
        ReportError(node.type + " error: " + std::string(e.what()));
        return false;
    }
}

// ============================================================================
// Time-Series Nodes
// ============================================================================

bool PipelineExecutor::ExecuteTSWindow(const Node& node, ExecutionContext& ctx) {
    std::string input_dataset_name = GetInputDatasetName(node, ctx);
    if (input_dataset_name.empty()) {
        ReportMissingInput("TSWindow");
        return false;
    }

    auto window_it = node.parameters.find("input_width");
    if (window_it == node.parameters.end()) {
        window_it = node.parameters.find("window_size");
    }
    int window_size = (window_it != node.parameters.end()) ? std::stoi(window_it->second) : 10;

    auto stride_it = node.parameters.find("stride");
    int stride = (stride_it != node.parameters.end()) ? std::stoi(stride_it->second) : 1;

    auto target_it = node.parameters.find("value_col");
    if (target_it == node.parameters.end()) {
        target_it = node.parameters.find("target_column");
    }
    std::string target_column = (target_it != node.parameters.end()) ? target_it->second : "value";

    std::string output_dataset_name = "ds_tswindow_" + std::to_string(node.id);

    spdlog::info("[Pipeline] TSWindow (size={}, stride={}) on '{}' from '{}'",
                window_size, stride, target_column, input_dataset_name);

    try {
        auto input_table = InputSchemaTable(input_dataset_name);
        if (!input_table) {
            ReportError("TSWindow: Input dataset not found");
            return false;
        }
        std::string schema_error;
        if (!RequireColumnKind(input_table, "TSWindow", target_column,
                               "numeric", IsNumericArrowType,
                               schema_error)) {
            ReportError(schema_error);
            return false;
        }
        const std::string quoted_target_column = QuoteSqlIdentifier(target_column);
        std::string temp_table = "temp_" + std::to_string(node.id);

        // Create windows using LAG function
        std::string sql = "SELECT *, ";
        for (int i = 0; i < window_size; i++) {
            if (i > 0) sql += ", ";
            sql += "LAG(" + quoted_target_column + ", " +
                   std::to_string(i) + ") OVER (ORDER BY rowid) AS " +
                   QuoteSqlIdentifier("window_t" + std::to_string(i));
        }
        sql += " FROM " + temp_table;

        if (!RunStepSql(node, ctx, {{temp_table, input_dataset_name}}, sql, output_dataset_name, false, "TSWindow: ")) {
            return false;
        }
        ctx.node_results[node.id] = output_dataset_name;

        spdlog::info("[Pipeline] TSWindow completed: {} rows with {} timestep windows",
                    DatasetRows(output_dataset_name), window_size);
        return true;

    } catch (const std::exception& e) {
        ReportError("TSWindow error: " + std::string(e.what()));
        return false;
    }
}

bool PipelineExecutor::ExecuteTSFeatures(const Node& node, ExecutionContext& ctx) {
    std::string input_dataset_name = GetInputDatasetName(node, ctx);
    if (input_dataset_name.empty()) {
        ReportMissingInput("TSFeatures");
        return false;
    }

    auto column_it = node.parameters.find("value_col");
    if (column_it == node.parameters.end()) {
        column_it = node.parameters.find("columns");
    }
    std::string columns = (column_it != node.parameters.end()) ? column_it->second : "value";

    auto window_it = node.parameters.find("rolling_windows");
    if (window_it == node.parameters.end()) {
        window_it = node.parameters.find("rolling_window");
    }
    std::string rolling_window_value =
        (window_it != node.parameters.end()) ? window_it->second : "7";
    const size_t comma = rolling_window_value.find(',');
    if (comma != std::string::npos) {
        rolling_window_value = rolling_window_value.substr(0, comma);
    }
    int rolling_window = std::stoi(rolling_window_value);

    std::string output_dataset_name = "ds_tsfeatures_" + std::to_string(node.id);

    spdlog::info("[Pipeline] TSFeatures (window={}) on '{}' from '{}'",
                rolling_window, columns, input_dataset_name);

    try {
        auto input_table = InputSchemaTable(input_dataset_name);
        if (!input_table) {
            ReportError("TSFeatures: Input dataset not found");
            return false;
        }
        std::string schema_error;
        if (!RequireColumnKind(input_table, "TSFeatures", columns,
                               "numeric", IsNumericArrowType,
                               schema_error)) {
            ReportError(schema_error);
            return false;
        }
        const std::string quoted_column = QuoteSqlIdentifier(columns);
        std::string temp_table = "temp_" + std::to_string(node.id);

        // Create rolling statistics
        std::string sql = "SELECT *, "
                         "AVG(" + quoted_column + ") OVER (ORDER BY rowid ROWS BETWEEN " +
                         std::to_string(rolling_window - 1) + " PRECEDING AND CURRENT ROW) AS " +
                         QuoteSqlIdentifier(columns + "_rolling_mean") + ", "
                         "STDDEV(" + quoted_column + ") OVER (ORDER BY rowid ROWS BETWEEN " +
                         std::to_string(rolling_window - 1) + " PRECEDING AND CURRENT ROW) AS " +
                         QuoteSqlIdentifier(columns + "_rolling_std") + ", "
                         "MIN(" + quoted_column + ") OVER (ORDER BY rowid ROWS BETWEEN " +
                         std::to_string(rolling_window - 1) + " PRECEDING AND CURRENT ROW) AS " +
                         QuoteSqlIdentifier(columns + "_rolling_min") + ", "
                         "MAX(" + quoted_column + ") OVER (ORDER BY rowid ROWS BETWEEN " +
                         std::to_string(rolling_window - 1) + " PRECEDING AND CURRENT ROW) AS " +
                         QuoteSqlIdentifier(columns + "_rolling_max") + " "
                         "FROM " + temp_table;

        if (!RunStepSql(node, ctx, {{temp_table, input_dataset_name}}, sql, output_dataset_name, false, "TSFeatures: ")) {
            return false;
        }
        ctx.node_results[node.id] = output_dataset_name;

        spdlog::info("[Pipeline] TSFeatures completed: {} rows with rolling statistics",
                    DatasetRows(output_dataset_name));
        return true;

    } catch (const std::exception& e) {
        ReportError("TSFeatures error: " + std::string(e.what()));
        return false;
    }
}

bool PipelineExecutor::ExecuteTSLag(const Node& node, ExecutionContext& ctx) {
    const std::string diagnostic_name =
        node.type == "TimeSeriesLag" ? "TimeSeriesLag" : "TSLag";
    std::string input_dataset_name = GetInputDatasetName(node, ctx);
    if (input_dataset_name.empty()) {
        ReportMissingInput(diagnostic_name);
        return false;
    }

    auto column_it = node.parameters.find("columns");
    std::string columns = (column_it != node.parameters.end()) ? column_it->second : "value";

    auto lags_it = node.parameters.find("lag_periods");
    std::string lag_periods = (lags_it != node.parameters.end()) ? lags_it->second : "1,7,30";

    std::string output_dataset_name = "ds_tslag_" + std::to_string(node.id);

    spdlog::info("[Pipeline] {} (periods={}) on '{}' from '{}'",
                 diagnostic_name, lag_periods, columns, input_dataset_name);

    try {
        auto input_table = InputSchemaTable(input_dataset_name);
        if (!input_table) {
            ReportError(diagnostic_name + ": Input dataset not found");
            return false;
        }
        std::string schema_error;
        if (!RequireColumnKind(input_table, diagnostic_name, columns,
                               "numeric", IsNumericArrowType,
                               schema_error)) {
            ReportError(schema_error);
            return false;
        }
        const std::string quoted_column = QuoteSqlIdentifier(columns);
        std::string temp_table = "temp_" + std::to_string(node.id);

        // Parse lag periods (comma-separated)
        std::string sql = "SELECT *, ";
        std::stringstream ss(lag_periods);
        std::string lag_str;
        bool first = true;

        while (std::getline(ss, lag_str, ',')) {
            int lag = std::stoi(lag_str);
            if (!first) sql += ", ";
            sql += "LAG(" + quoted_column + ", " + std::to_string(lag) +
                   ") OVER (ORDER BY rowid) AS " +
                   QuoteSqlIdentifier(columns + "_lag" + std::to_string(lag));
            first = false;
        }

        sql += " FROM " + temp_table;

        if (!RunStepSql(node, ctx, {{temp_table, input_dataset_name}}, sql, output_dataset_name, false, diagnostic_name + ": ")) {
            return false;
        }
        ctx.node_results[node.id] = output_dataset_name;

        spdlog::info("[Pipeline] {} completed: {} rows with lag features",
                     diagnostic_name, DatasetRows(output_dataset_name));
        return true;

    } catch (const std::exception& e) {
        ReportError(diagnostic_name + " error: " + std::string(e.what()));
        return false;
    }
}

bool PipelineExecutor::ExecuteTSDiff(const Node& node, ExecutionContext& ctx) {
    std::string input_dataset_name = GetInputDatasetName(node, ctx);
    if (input_dataset_name.empty()) {
        ReportMissingInput("TSDiff");
        return false;
    }

    auto column_it = node.parameters.find("columns");
    std::string columns = (column_it != node.parameters.end()) ? column_it->second : "value";

    auto order_it = node.parameters.find("order");
    int order = (order_it != node.parameters.end()) ? std::stoi(order_it->second) : 1;

    std::string output_dataset_name = "ds_tsdiff_" + std::to_string(node.id);

    spdlog::info("[Pipeline] TSDiff (order={}) on '{}' from '{}'",
                order, columns, input_dataset_name);

    try {
        auto input_table = InputSchemaTable(input_dataset_name);
        if (!input_table) {
            ReportError("TSDiff: Input dataset not found");
            return false;
        }
        std::string schema_error;
        if (!RequireColumnKind(input_table, "TSDiff", columns,
                               "numeric", IsNumericArrowType,
                               schema_error)) {
            ReportError(schema_error);
            return false;
        }
        const std::string quoted_column = QuoteSqlIdentifier(columns);
        std::string temp_table = "temp_" + std::to_string(node.id);

        // Create difference features
        std::string sql = "SELECT *, ";
        for (int i = 1; i <= order; i++) {
            if (i > 1) sql += ", ";
            sql += quoted_column + " - LAG(" + quoted_column + ", " +
                   std::to_string(i) + ") OVER (ORDER BY rowid) AS " +
                   QuoteSqlIdentifier(columns + "_diff" + std::to_string(i));
        }
        sql += " FROM " + temp_table;

        if (!RunStepSql(node, ctx, {{temp_table, input_dataset_name}}, sql, output_dataset_name, false, "TSDiff: ")) {
            return false;
        }
        ctx.node_results[node.id] = output_dataset_name;

        spdlog::info("[Pipeline] TSDiff completed: {} rows with difference features",
                    DatasetRows(output_dataset_name));
        return true;

    } catch (const std::exception& e) {
        ReportError("TSDiff error: " + std::string(e.what()));
        return false;
    }
}

// ============================================================================
// Feature Engineering Nodes
// ============================================================================

bool PipelineExecutor::ExecutePolynomialFeatures(const Node& node, ExecutionContext& ctx) {
    const std::string diagnostic_name =
        node.type == "PolynomialFeaturesNode" ? "PolynomialFeaturesNode"
                                               : "PolynomialFeatures";
    std::string input_dataset_name = GetInputDatasetName(node, ctx);
    if (input_dataset_name.empty()) {
        ReportMissingInput(diagnostic_name);
        return false;
    }

    auto degree_it = node.parameters.find("degree");
    int degree = (degree_it != node.parameters.end()) ? std::stoi(degree_it->second) : 2;

    auto columns_it = node.parameters.find("columns");
    std::string column = (columns_it != node.parameters.end()) ? columns_it->second : "";
    if (column.empty()) {
        ReportError(diagnostic_name + ": Column name required");
        return false;
    }

    std::string output_dataset_name = "ds_poly_" + std::to_string(node.id);

    spdlog::info("[Pipeline] {} (degree={}) on '{}' from '{}'",
                 diagnostic_name, degree, column, input_dataset_name);

    try {
        auto input_table = InputSchemaTable(input_dataset_name);
        if (!input_table) {
            ReportError(diagnostic_name + ": Input dataset not found");
            return false;
        }
        std::string schema_error;
        if (!RequireColumnKind(input_table, diagnostic_name, column,
                               "numeric", IsNumericArrowType, schema_error)) {
            ReportError(schema_error);
            return false;
        }
        std::string temp_table = "temp_" + std::to_string(node.id);

        const std::string quoted_column = QuoteSqlIdentifier(column);
        std::string sql = "SELECT *";
        for (int power = 2; power <= degree; ++power) {
            std::string expr;
            for (int factor = 0; factor < power; ++factor) {
                if (!expr.empty()) {
                    expr += " * ";
                }
                expr += quoted_column;
            }

            std::string suffix;
            if (power == 2) {
                suffix = "_squared";
            } else if (power == 3) {
                suffix = "_cubed";
            } else {
                suffix = "_pow" + std::to_string(power);
            }
            sql += ", " + expr + " AS " + QuoteSqlIdentifier(column + suffix);
        }
        sql += " FROM " + temp_table;

        if (!RunStepSql(node, ctx, {{temp_table, input_dataset_name}}, sql, output_dataset_name, false, diagnostic_name + ": ")) {
            return false;
        }
        ctx.node_results[node.id] = output_dataset_name;

        spdlog::info("[Pipeline] {} completed: {} rows",
                     diagnostic_name, DatasetRows(output_dataset_name));
        return true;

    } catch (const std::exception& e) {
        ReportError(diagnostic_name + " error: " + std::string(e.what()));
        return false;
    }
}

bool PipelineExecutor::ExecuteBinning(const Node& node, ExecutionContext& ctx) {
    const std::string diagnostic_name =
        node.type == "BinningNode" ? "BinningNode" : "Binning";
    std::string input_dataset_name = GetInputDatasetName(node, ctx);
    if (input_dataset_name.empty()) {
        ReportMissingInput(diagnostic_name);
        return false;
    }

    auto column_it = node.parameters.find("columns");
    std::string column = (column_it != node.parameters.end()) ? column_it->second : "";
    if (column.empty()) {
        ReportError(diagnostic_name + ": Column name required");
        return false;
    }

    auto n_bins_it = node.parameters.find("n_bins");
    int n_bins = (n_bins_it != node.parameters.end()) ? std::stoi(n_bins_it->second) : 10;

    auto method_it = node.parameters.find("method");
    std::string method =
        (method_it != node.parameters.end())
            ? NormalizeBinningMethod(method_it->second)
            : "equal_width";

    std::string output_dataset_name = "ds_binning_" + std::to_string(node.id);

    spdlog::info("[Pipeline] {} (method={}, bins={}) on '{}' from '{}'",
                diagnostic_name, method, n_bins, column, input_dataset_name);

    try {
        auto input_table = InputSchemaTable(input_dataset_name);
        if (!input_table) {
            ReportError(diagnostic_name + ": Input dataset not found");
            return false;
        }
        std::string schema_error;
        if (!RequireColumnKind(input_table, diagnostic_name, column,
                               "numeric", IsNumericArrowType, schema_error)) {
            ReportError(schema_error);
            return false;
        }
        std::string temp_table = "temp_" + std::to_string(node.id);

        const std::string quoted_column = QuoteSqlIdentifier(column);
        const std::string quoted_bin_column = QuoteSqlIdentifier(column + "_bin");
        const std::string base_column = "base." + quoted_column;

        std::string sql;
        if (method == "equal_freq") {
            sql = "SELECT *, NTILE(" + std::to_string(n_bins) + ") OVER (ORDER BY " +
                  quoted_column + ") AS " + quoted_bin_column + " FROM " + temp_table;
        } else if (method == "equal_width") {
            const std::string n_bins_text = std::to_string(n_bins);
            sql = "SELECT base.*, CASE "
                  "WHEN stats.min_value = stats.max_value THEN 1 "
                  "ELSE LEAST(" + n_bins_text + ", GREATEST(1, CAST(FLOOR(((CAST(" +
                  base_column + " AS DOUBLE) - stats.min_value) / "
                  "NULLIF(stats.max_value - stats.min_value, 0)) * " +
                  n_bins_text + ") + 1 AS BIGINT))) END AS " + quoted_bin_column +
                  " FROM " + temp_table + " base CROSS JOIN (SELECT CAST(MIN(" +
                  quoted_column + ") AS DOUBLE) AS min_value, CAST(MAX(" +
                  quoted_column + ") AS DOUBLE) AS max_value FROM " + temp_table +
                  ") stats";
        } else {
            ReportError(diagnostic_name + ": Unsupported method '" + method + "'");
            return false;
        }

        if (!RunStepSql(node, ctx, {{temp_table, input_dataset_name}}, sql, output_dataset_name, false, diagnostic_name + ": ")) {
            return false;
        }
        ctx.node_results[node.id] = output_dataset_name;

        spdlog::info("[Pipeline] {} completed: {} rows with {} bins",
                    diagnostic_name, DatasetRows(output_dataset_name), n_bins);
        return true;

    } catch (const std::exception& e) {
        ReportError(diagnostic_name + " error: " + std::string(e.what()));
        return false;
    }
}

// ============================================================================
// Phase 8: Performance Optimization Implementation
// ============================================================================

/* Memory Optimization Strategy (Streaming Mode)
 *
 * For large datasets (>1GB), we can implement chunk-based processing:
 *
 * 1. Check dataset size before loading:
 *    if (file_size > memory_limit_) { streaming_mode_ = true; }
 *
 * 2. Use Arrow RecordBatch API instead of full Table:
 *    auto reader = arrow::ipc::RecordBatchFileReader::Open(file);
 *    for (int i = 0; i < reader->num_record_batches(); i++) {
 *        auto batch = reader->ReadRecordBatch(i);
 *        ProcessChunk(batch);  // Process in chunks
 *    }
 *
 * 3. Example: Streaming RemoveDuplicates
 *    std::unordered_set<std::string> seen_hashes;
 *    for (int64_t offset = 0; offset < total_rows; offset += chunk_size_) {
 *        auto batch = table->Slice(offset, chunk_size_);
 *        for (int64_t i = 0; i < batch->num_rows(); i++) {
 *            std::string row_hash = ComputeRowHash(batch, i);
 *            if (seen_hashes.insert(row_hash).second) {
 *                output_batches.push_back(batch->Slice(i, 1));
 *            }
 *        }
 *        ReportProgress((float)offset / total_rows, "Deduplicating chunk...");
 *    }
 *
 * 4. Combine output batches:
 *    auto result = arrow::Table::FromRecordBatches(output_batches);
 *
 * This approach keeps memory usage bounded even for TB-scale datasets.
 */

uint64_t PipelineExecutor::ComputeNodeHash(const Node& node) const {
    // Simple hash combining node type and parameters
    // Using FNV-1a hash algorithm for fast hashing
    uint64_t hash = 14695981039346656037ULL;  // FNV offset basis
    constexpr uint64_t prime = 1099511628211ULL;  // FNV prime

    // Delimit each field. Concatenating adjacent keys and values can otherwise
    // hide a removed parameter or a change in where the value starts.
    auto mix = [&hash](const std::string& text) {
        hash ^= static_cast<uint64_t>(text.size());
        hash *= prime;
        for (unsigned char c : text) {
            hash ^= c;
            hash *= prime;
        }
    };
    mix(node.type);
    mix(node.recipe);
    if (!node.inputs.empty()) mix(split_policy_key_);
    // parameters is already a sorted map. Skip run-generated paths.
    for (const auto& [key, value] : node.parameters) {
        if (node.automatic_parameters.count(key)) continue;
        mix(key);
        mix(value);
    }
    // Either end of a wire can change the meaning of the input, even when
    // the list of predecessor nodes remains in exactly the same order.
    mix(std::to_string(node.inputs.size()));
    for (size_t i = 0; i < node.inputs.size(); ++i) {
        mix(std::to_string(node.inputs[i]));
        const auto* link = i < node.input_links.size() ? &node.input_links[i] : nullptr;
        mix(link && link->source_pin_index ? std::to_string(*link->source_pin_index) : "-");
        mix(link && link->target_pin_index ? std::to_string(*link->target_pin_index) : "-");
    }
    // A parameter naming a file (a source, a vocabulary, a fitted state) makes
    // the node depend on that file's size and time, so an edited file reruns.
    for (const auto& [key, value] : node.parameters) {
        if (node.automatic_parameters.count(key)) continue;
        if (value.empty() || value.size() > 1024) continue;
        std::error_code error;
        std::filesystem::path path = ResolveProjectDataPath(value, project_root_);
        if (key == "state_path") path = FittedStateIoPath(std::move(path));
        if (!std::filesystem::is_regular_file(path, error)) continue;
        const auto size = std::filesystem::file_size(path, error);
        const auto time = static_cast<long long>(std::filesystem::last_write_time(path, error).time_since_epoch().count());
        if (!error) mix(key + "@" + std::to_string(size) + "@" + std::to_string(time));
    }

    return hash;
}

std::optional<std::string> PipelineExecutor::CurrentNodeResult(const std::string& pipeline_json, int node_id) {
    if (executing_) return std::nullopt;
    // The same steps a run starts with, without running anything.
    std::vector<Node> nodes;
    const std::string kept_error = Error();
    const bool parsed = ParsePipeline(pipeline_json, nodes) && ResolveAutomaticPreprocessingStatePaths(nodes);
    Error() = kept_error;
    if (!parsed) {
        spdlog::debug("[Pipeline] Node {}: no current result (the graph does not parse)", node_id);
        return std::nullopt;
    }
    RestoreRunCache(nodes);
    MarkDirtyNodes(nodes);
    const Node* node = FindNodeById(nodes, node_id);
    if (!node || node->needs_execution || node->cached_output_dataset.empty()) {
        spdlog::debug("[Pipeline] Node {}: no current result ({})", node_id,
                      !node ? "not in the graph"
                      : node->needs_execution ? "it or a step before it changed or has not run"
                                              : "no result kept");
        return std::nullopt;
    }
    return node->cached_output_dataset;
}

void PipelineExecutor::RestoreRunCache(std::vector<Node>& nodes) {
    auto& registry = DataRegistry::Instance();
    for (auto& node : nodes) {
        const auto it = run_cache_.find(node.id);
        if (it == run_cache_.end()) continue;
        const NodeRunCache& cache = it->second;
        std::error_code error;
        const bool output_kept = !cache.output.empty() && (registry.GetTableRef(cache.output).has_value() ||
                                                           registry.IsSparseFeatureDataset(cache.output));
        const bool artifact_kept = cache.model_artifact.empty() ||
                                   std::filesystem::exists(FittedStateIoPath(cache.model_artifact), error);
        if (!output_kept || !artifact_kept) {
            run_cache_.erase(it);
            continue;
        }
        // Run step can replace an input without submitting this consumer.
        // Its ID, dataset name and wiring can all remain identical. Refuse
        // the older result and let MarkDirtyNodes propagate to descendants.
        const auto newer = [&](int id) {
            const auto input = run_cache_.find(id);
            return input != run_cache_.end() && input->second.revision > cache.revision;
        };
        if (std::any_of(node.inputs.begin(), node.inputs.end(), newer) ||
            std::any_of(node.supplied_inputs.begin(), node.supplied_inputs.end(),
                        [&](int id) { return id >= 0 && newer(id); })) continue;
        node.last_execution_hash = cache.hash;
        node.cached_output_dataset = cache.output;
    }
}

void PipelineExecutor::MarkDirtyNodes(std::vector<Node>& nodes) {
    // Step 1: Mark nodes whose parameters changed
    for (auto& node : nodes) {
        uint64_t current_hash = ComputeNodeHash(node);
        if (node.cached_output_dataset.empty() || current_hash != node.last_execution_hash) {
            node.needs_execution = true;
            node.last_execution_hash = current_hash;
            // Name what changed since the kept run: a key, or the wiring or a file.
            std::string changed;
            if (const auto cache = run_cache_.find(node.id); cache != run_cache_.end()) {
                std::map<std::string, std::string> now;
                for (const auto& [key, value] : node.parameters)
                    if (!node.automatic_parameters.count(key)) now.emplace(key, value);
                for (const auto& [key, value] : now) {
                    const auto was = cache->second.parameters.find(key);
                    if (was == cache->second.parameters.end() || was->second != value) changed += (changed.empty() ? "" : ", ") + key;
                }
                for (const auto& [key, value] : cache->second.parameters)
                    if (!now.count(key)) changed += (changed.empty() ? "" : ", ") + key + " (removed)";
                if (changed.empty()) changed = "its inputs or a file it reads";
            }
            spdlog::debug("[Pipeline] Node {} marked dirty (parameters changed{}{})", node.name,
                          changed.empty() ? "" : ": ", changed);
        } else {
            node.needs_execution = false;
            spdlog::debug("[Pipeline] Node {} cache valid", node.name);
        }
    }

    // Traverse each dirty node once, regardless of the JSON storage order.
    // ParsePipeline builds the reverse edges alongside the input list.
    std::queue<Node*> pending;
    // A supplied source can be dirty in this very run, before a newer
    // revision exists. Seed its consumers before traversing explicit links.
    bool supplied_dirty = false;
    for (auto& node : nodes) {
        if (!node.needs_execution) continue;
        pending.push(&node);
        if (split_policy_ && (node.id == split_policy_->validation_input || node.id == split_policy_->test_input))
            supplied_dirty = true;
    }
    if (supplied_dirty) {
        for (auto& node : nodes) {
            if (node.needs_execution || (node.supplied_inputs[0] < 0 && node.supplied_inputs[1] < 0)) continue;
            node.needs_execution = true;
            pending.push(&node);
        }
    }
    if (pending.empty() || pending.size() == nodes.size()) return;

    std::unordered_map<int, Node*> by_id;
    by_id.reserve(nodes.size());
    for (auto& node : nodes) by_id.emplace(node.id, &node);
    while (!pending.empty()) {
        const auto* source = pending.front();
        pending.pop();
        for (int id : source->outputs) {
            const auto found = by_id.find(id);
            if (found == by_id.end() || found->second->needs_execution) continue;
            auto* next = found->second;
            next->needs_execution = true;
            pending.push(next);
            spdlog::debug("[Pipeline] Node {} marked dirty (upstream dependency changed)", next->name);
        }
    }
}

std::vector<int> PipelineExecutor::FindReadyNodes(
    const std::vector<Node>& nodes,
    const std::set<int>& completed) const {

    std::vector<int> ready;

    for (const auto& node : nodes) {
        // Skip if already completed
        if (completed.find(node.id) != completed.end()) {
            continue;
        }

        // Skip if doesn't need execution (cached)
        if (!node.needs_execution) {
            continue;
        }

        // Check if all input nodes are completed
        bool all_inputs_ready = true;
        for (int input_id : node.inputs) {
            if (completed.find(input_id) == completed.end()) {
                all_inputs_ready = false;
                break;
            }
        }
        for (int id : node.supplied_inputs)
            if (id >= 0 && !completed.count(id)) all_inputs_ready = false;

        if (all_inputs_ready) {
            ready.push_back(node.id);
        }
    }

    return ready;
}

bool PipelineExecutor::ExecuteParallel(std::vector<Node>& nodes) {
    run_nodes_ = &nodes;
    struct ClearRunNodes {
        const std::vector<Node>*& nodes;
        ~ClearRunNodes() { nodes = nullptr; }
    } clear_run_nodes{run_nodes_};
    std::set<int> completed;
    ExecutionContext ctx;

    struct NodeExecutionResult {
        bool success = false;
        ExecutionContext ctx;
        std::string error;  // why the node failed (its own, not a sibling's)
    };

    InvalidateDownstreamFacts(nodes);
    // Count aliases lazily, only if replacing a cached result. Erasing each
    // entry used to scan the entire cache, even on a full graph rerun.
    bool replaced_cache_entry = false;
    std::unordered_map<std::string, size_t> output_users;
    int total_nodes_to_execute = 0;
    for (const auto& node : nodes) {
        if (node.needs_execution) {
            total_nodes_to_execute++;
            // An operator node's result from an earlier run goes first: when
            // this run fails at it, or before it, nothing stale is left that
            // looks current (a check that no longer holds).
            DataRegistry::Instance().UnregisterTabularDataset(OperatorOutputName(node.type, node.id));
            // Its earlier output goes too (a pass-through output is another
            // node's table and stays).
            if (const auto cached = run_cache_.find(node.id); cached != run_cache_.end()) {
                bool last_user;
                if (!replaced_cache_entry) {
                    // One edited step is common. Avoid building an index for
                    // a single query and stop at the first shared output.
                    replaced_cache_entry = true;
                    last_user = std::none_of(run_cache_.begin(), run_cache_.end(), [&](const auto& entry) {
                        return entry.first != node.id && entry.second.output == cached->second.output;
                    });
                } else {
                    if (output_users.empty()) {
                        output_users.reserve(run_cache_.size());
                        for (const auto& entry : run_cache_) ++output_users[entry.second.output];
                    }
                    last_user = --output_users.at(cached->second.output) == 0;
                }
                if (last_user) DataRegistry::Instance().UnregisterTabularDataset(cached->second.output);
                run_cache_.erase(cached);
            }
            {
                // It reads "not run" until the run reaches it.
                std::lock_guard<std::mutex> lock(node_run_facts_mutex_);
                node_run_facts_.erase(node.id);
                fact_inputs_.erase(node.id);
            }
            NotifyNodeExecution(node, PipelineNodeExecutionEvent::Pending);
        } else {
            // Node doesn't need execution, use cached result
            if (!node.cached_output_dataset.empty()) {
                ctx.node_results[node.id] = node.cached_output_dataset;
                const NodeRunCache& cache = run_cache_.at(node.id);
                for (const auto& [pin, dataset] : cache.pin_outputs) ctx.node_pin_results[{node.id, pin}] = dataset;
                if (!cache.model_artifact.empty()) ctx.model_artifacts[node.id] = cache.model_artifact;
                if (!cache.outcome.empty()) ctx.node_outcomes[node.id] = cache.outcome;
                if (node.type == "DataInput" && ctx.input_dataset.empty()) ctx.input_dataset = cache.output;
                spdlog::info("[Pipeline] Using cached result for node: {}", node.name);
                completed.insert(node.id);
                NotifyNodeExecution(node, PipelineNodeExecutionEvent::Completed,
                                    "Using cached result for " + node.name);
            } else {
                ReportError("Cached node '" + node.name +
                            "' has no cached output dataset and cannot be marked complete");
                NotifyNodeExecution(node, PipelineNodeExecutionEvent::Error,
                                    Error());
                return false;
            }
        }
    }

    if (total_nodes_to_execute == 0) {
        spdlog::info("[Pipeline] All nodes up-to-date, using cached results");
        UpdateProgress(1.0f, "All nodes up-to-date");
        last_node_results_ = std::move(ctx.node_results);
        last_node_pin_results_ = std::move(ctx.node_pin_results);
        last_model_artifacts_ = std::move(ctx.model_artifacts);
        return true;
    }

    int nodes_executed = 0;
    float base_progress = 0.3f;
    float progress_range = 0.7f;

    // Independent branches run at once (TOFIX157 A2): a node starts as soon
    // as its inputs are done and a slot is free, whatever its siblings are
    // doing. Each task works on its own copy of the context; results merge
    // here, on this thread. After a failure or Cancel nothing new starts, and
    // the nodes running finish and report their own outcome.
    constexpr size_t kMaxRunningNodes = 4;
    const auto copy_entry = [](const auto& source, auto& target, const auto& key) {
        if (const auto it = source.find(key); it != source.end()) target.insert_or_assign(key, it->second);
    };
    std::map<int, std::future<NodeExecutionResult>> running;
    bool failed = false;

    while (true) {
        if (!failed && !cancel_requested_) {
            for (const int node_id : FindReadyNodes(nodes, completed)) {
                if (running.size() >= kMaxRunningNodes) break;
                if (running.count(node_id)) continue;
                auto* node = FindNodeById(nodes, node_id);
                if (!node) continue;
                // Workers own their input snapshot. Only direct links can supply
                // a table, extra output pin or fitted artifact to this step.
                ExecutionContext task_ctx;
                for (const auto& link : node->input_links) {
                    copy_entry(ctx.node_results, task_ctx.node_results, link.node_id);
                    copy_entry(ctx.model_artifacts, task_ctx.model_artifacts, link.node_id);
                    if (link.source_pin_index && *link.source_pin_index > 0)
                        copy_entry(ctx.node_pin_results, task_ctx.node_pin_results,
                                   std::pair{link.node_id, *link.source_pin_index});

                }
                for (int id : node->supplied_inputs)
                    if (id >= 0) copy_entry(ctx.node_results, task_ctx.node_results, id);
                // Export lineage records checks from indirect ancestors too.
                task_ctx.node_outcomes = ctx.node_outcomes;
                WarnWhenMarksWereLost(*node, nodes, ctx);
                running.emplace(node_id, std::async(std::launch::async,
                    [this, node, task_ctx = std::move(task_ctx)]() mutable {
                        NodeExecutionResult result;
                        result.ctx = std::move(task_ctx);
                        TaskErrorScope error_scope(result.error);
                        // A new thread starts on ArrayFire's default device.
                        Device::ActivateProcessDeviceOnThisThread();
                        NotifyNodeExecution(*node, PipelineNodeExecutionEvent::Executing,
                                            "Executing " + node->name);
                        RecordNodeRunFacts(*node, PipelineNodeExecutionEvent::Executing, "", "", "");
                        DataBudgetShare budget_share;
                        result.success = ExecuteNode(*node, result.ctx);
                        return result;
                    }));
                spdlog::debug("[Pipeline] Started executing node: {} ({} running)", node->name, running.size());
            }
        }
        if (running.empty()) break;

        // The first node that finishes.
        auto finished = running.end();
        while (finished == running.end()) {
            for (auto it = running.begin(); it != running.end(); ++it) {
                if (it->second.wait_for(std::chrono::milliseconds(0)) == std::future_status::ready) {
                    finished = it;
                    break;
                }
            }
            if (finished == running.end())
                running.begin()->second.wait_for(std::chrono::milliseconds(10));
        }
        const int node_id = finished->first;
        NodeExecutionResult result = finished->second.get();
        running.erase(finished);
        auto* node = FindNodeById(nodes, node_id);

        if (result.success && node) {
            // Publish this node's outputs only. Its input snapshot belongs
            // to earlier completions and must not be copied back over them.
            copy_entry(result.ctx.node_results, ctx.node_results, node_id);
            copy_entry(result.ctx.model_artifacts, ctx.model_artifacts, node_id);
            copy_entry(result.ctx.node_outcomes, ctx.node_outcomes, node_id);
            for (const auto& [pin, name] : result.ctx.node_pin_results)
                if (pin.first == node_id) ctx.node_pin_results[pin] = name;
            if (result.ctx.deployment_ready) {
                ctx.deployment_ready = true;
                ctx.deployment_dataset = result.ctx.deployment_dataset;
            }
            if (!result.ctx.output_dataset.empty()) {
                ctx.output_dataset = result.ctx.output_dataset;
            }
            if (!result.ctx.deployment_dataset.empty()) {
                ctx.deployment_dataset = result.ctx.deployment_dataset;
            }

            completed.insert(node_id);
            nodes_executed++;
            {
                const auto dataset = result.ctx.node_results.find(node_id);
                const auto outcome = result.ctx.node_outcomes.find(node_id);
                const auto written = result.ctx.node_written.find(node_id);
                const auto fitted = result.ctx.fitted_states.find(node_id);
                std::optional<StepSqlRecord> sql;
                if (const auto ran = result.ctx.node_sql.find(node_id); ran != result.ctx.node_sql.end())
                    sql = ran->second;
                std::map<int, std::string> pins;
                for (const auto& [key, pin_dataset] : result.ctx.node_pin_results)
                    if (key.first == node_id && !pin_dataset.empty()) pins[key.second] = pin_dataset;
                RecordNodeRunFacts(*node, PipelineNodeExecutionEvent::Completed,
                                   dataset == result.ctx.node_results.end() ? "" : dataset->second,
                                   outcome == result.ctx.node_outcomes.end() ? "" : outcome->second, "",
                                   written == result.ctx.node_written.end() ? "" : written->second,
                                   fitted == result.ctx.fitted_states.end() ? "" : fitted->second, pins, sql);
            }

            // The editor reads facts when the event arrives. Publish them first.
            NotifyNodeExecution(*node, PipelineNodeExecutionEvent::Completed,
                                "Completed " + node->name);

            // What it registered, released when it leaves the graph.
            {
                std::lock_guard<std::mutex> lock(owned_mutex_);
                auto& names = owned_names_[node_id];
                if (const auto dataset = result.ctx.node_results.find(node_id);
                    dataset != result.ctx.node_results.end() && !dataset->second.empty())
                    names.insert(dataset->second);
                for (const auto& [key, dataset] : result.ctx.node_pin_results)
                    if (key.first == node_id && !dataset.empty()) names.insert(dataset);
                // DataOutput writes a file and passes its input through. Only a
                // named save or a deployment keeps a table beyond this graph.
                if (node->type == "SaveDataset" || node->runtime_type == gui::NodeType::DeployToNodeEditorNode)
                    kept_nodes_.insert(node_id);
            }

            // Cache the output for the next run on this executor; a node
            // that wrote a file or prepared a deployment always runs.
            auto result_it = ctx.node_results.find(node_id);
            if (result_it != ctx.node_results.end()) {
                node->cached_output_dataset = result_it->second;
                if (!result.ctx.node_written.count(node_id) && !result.ctx.deployment_ready) {
                    NodeRunCache cache;
                    cache.hash = node->last_execution_hash;
                    cache.revision = ++cache_revision_;
                    cache.output = result_it->second;
                    for (const auto& [key, value] : node->parameters)
                        if (!node->automatic_parameters.count(key)) cache.parameters.emplace(key, value);
                    for (const auto& [key, dataset] : result.ctx.node_pin_results)
                        if (key.first == node_id) cache.pin_outputs[key.second] = dataset;
                    if (const auto model = result.ctx.model_artifacts.find(node_id);
                        model != result.ctx.model_artifacts.end())
                        cache.model_artifact = model->second;
                    if (const auto outcome = result.ctx.node_outcomes.find(node_id);
                        outcome != result.ctx.node_outcomes.end())
                        cache.outcome = outcome->second;
                    run_cache_[node_id] = std::move(cache);
                }
            }

            float progress = base_progress +
                (progress_range * nodes_executed / total_nodes_to_execute);
            UpdateProgress(progress,
                "Completed " + node->name + " (" +
                std::to_string(nodes_executed) + "/" +
                std::to_string(total_nodes_to_execute) + ")");

            spdlog::info("[Pipeline] Completed node: {} ({}/{})",
                       node->name, nodes_executed, total_nodes_to_execute);
        } else if (node && cancel_requested_ && result.error.empty()) {
            // An interrupted step has no result. The cancelled task clears
            // its pending badge. Preserve any genuine error reported above.
            {
                std::lock_guard<std::mutex> lock(node_run_facts_mutex_);
                node_started_seconds_.erase(node_id);
            }
            NotifyNodeExecution(*node, PipelineNodeExecutionEvent::Pending);
        } else if (node) {
            // The run stops at the first failure; it is the run's error.
            const std::string error = result.error.empty()
                ? "Pipeline node execution failed"
                : result.error;
            if (!failed) last_error_ = error;
            failed = true;
            RecordNodeRunFacts(*node, PipelineNodeExecutionEvent::Error, "", "", error);
            NotifyNodeExecution(*node, PipelineNodeExecutionEvent::Error, error);
        } else {
            failed = true;
        }
    }

    if (cancel_requested_) {
        last_error_ = "Pipeline execution cancelled by user";
        spdlog::info("[Pipeline] {}", last_error_);
        return false;
    }
    if (failed) return false;
    if (completed.size() < nodes.size()) {
        // Deadlock or cycle detected
        ReportError("Pipeline execution stuck (possible cycle or missing dependencies)");
        return false;
    }

    last_node_results_ = std::move(ctx.node_results);
    last_node_pin_results_ = std::move(ctx.node_pin_results);
    last_model_artifacts_ = std::move(ctx.model_artifacts);

    // Transfer deployment status from context to executor state
    if (ctx.deployment_ready) {
        deployment_ready_ = true;
        deployment_dataset_ = ctx.deployment_dataset;
        spdlog::info("[Pipeline] Deployment ready: '{}'", deployment_dataset_);
    }

    return true;
}

PipelineExecutor::Node* PipelineExecutor::FindNodeById(std::vector<Node>& nodes, int node_id) {
    auto it = std::find_if(nodes.begin(), nodes.end(),
                          [node_id](const Node& n) { return n.id == node_id; });
    return (it != nodes.end()) ? &(*it) : nullptr;
}

const PipelineExecutor::Node* PipelineExecutor::FindNodeById(
    const std::vector<Node>& nodes, int node_id) const {
    auto it = std::find_if(nodes.begin(), nodes.end(),
                          [node_id](const Node& n) { return n.id == node_id; });
    return (it != nodes.end()) ? &(*it) : nullptr;
}


// ============================================================================
// KNIME-Style Table Manipulation Nodes
// ============================================================================

namespace {

// An input file for the lineage. Its SHA-256 is known when the file was
// hashed before, by path, size and time (also while a large CSV was
// converted); otherwise a file up to the data budget's result threshold is
// hashed now, and a larger one (a Parquet file opened in place) is not read
// again just for this: its size and write time identify it (TOFIX157).
LineageFile LineageInput(const std::filesystem::path& path, const std::filesystem::path& digest_store) {
    LineageFile input;
    input.path = path.string();
    const std::string stamp = FileStamp(path, &input.bytes);
    if (stamp.empty()) return input;
    std::error_code ec;
    const auto time = std::filesystem::last_write_time(path, ec);
    if (!ec) {
        // file_time -> system_clock without clock_cast (missing from libstdc++
        // and libc++ on the release runners), as the Asset Browser does.
        const auto wall = std::chrono::system_clock::to_time_t(
            std::chrono::time_point_cast<std::chrono::system_clock::duration>(
                time - std::filesystem::file_time_type::clock::now() + std::chrono::system_clock::now()));
        std::tm local{};
#if defined(_WIN32)
        localtime_s(&local, &wall);
#else
        localtime_r(&wall, &local);
#endif
        std::ostringstream text;
        text << std::put_time(&local, "%Y-%m-%d %H:%M:%S");
        input.modified = text.str();
    }
    input.sha256 = KnownFileDigest(stamp, digest_store);
    if (!input.sha256.empty()) return input;
    if (input.bytes > DataResultThresholdBytes()) {
        input.note = "not hashed: larger than the data budget's result threshold (" + FormatDataBytes(DataResultThresholdBytes()) +
                     "); size and write time identify it";
        return input;
    }
    std::string error;
    if (Sha256File(path, input.sha256, error)) RememberFileDigest(stamp, digest_store, input.sha256);
    return input;
}

}  // namespace

void PipelineExecutor::WriteExportLineage(const Node& node, const ExecutionContext& ctx, const TabularExport& written,
                                          const std::string& output_path, const std::string& format) {
    if (!run_nodes_) return;
    // The steps above the export, in run order (inputs before the steps that read them).
    std::vector<int> order;
    std::set<int> seen;
    std::function<void(int)> visit = [&](int id) {
        if (!seen.insert(id).second) return;
        const Node* n = FindNodeById(*run_nodes_, id);
        if (!n) return;
        for (int input : n->inputs) visit(input);
        order.push_back(id);
    };
    for (int input : node.inputs) visit(input);

    DatasetLineage lineage;
    {
        const std::time_t wall = std::time(nullptr);
        std::tm local{};
#if defined(_WIN32)
        localtime_s(&local, &wall);
#else
        localtime_r(&wall, &local);
#endif
        std::ostringstream clock;
        clock << std::put_time(&local, "%Y-%m-%d %H:%M:%S");
        lineage.written_at = clock.str();
    }
    lineage.engine = "CyxWiz Engine";
    lineage.graph = graph_path_;
    lineage.format = format;
    for (int id : order) {
        const Node* n = FindNodeById(*run_nodes_, id);
        LineageStep step;
        step.id = n->id;
        step.type = n->type;
        step.name = n->name;
        step.recipe = n->recipe;
        step.parameters = n->parameters;
        step.inputs = n->inputs;
        if (const auto o = ctx.node_outcomes.find(id); o != ctx.node_outcomes.end()) step.outcome = o->second;
        if (n->type == "DataInput") {
            const auto file = n->parameters.find("file_path");
            if (file != n->parameters.end() && !file->second.empty()) {
                const std::filesystem::path store =
                    ingestion_cache_root_.empty() ? ParquetBackedDataset::GetCacheDir() : ingestion_cache_root_;
                lineage.inputs.push_back(LineageInput(ResolveProjectDataPath(file->second, project_root_), store));
            }
        }
        if (!n->recipe.empty()) lineage.recipe = n->recipe;  // the nearest recipe above the export wins
        lineage.steps.push_back(std::move(step));
    }
    lineage.recipe_revision = RecipeRevision(lineage.steps, lineage.recipe);
    lineage.checks = LineageChecks(lineage.steps);
    // What the export wrote, hashed while it was written (TOFIX157).
    lineage.rows = written.rows;
    if (written.schema) {
        lineage.columns = written.schema->num_fields();
        for (const auto& field : written.schema->fields()) lineage.schema.emplace_back(field->name(), field->type()->ToString());
    }
    lineage.output.path = output_path;
    lineage.output.bytes = written.bytes;
    lineage.output.sha256 = written.sha256;
    std::string error;
    if (!WriteLineage(lineage, error)) {
        spdlog::warn("Lineage of '{}' not written: {}", output_path, error);
        return;
    }
    spdlog::info("Lineage written: {} ({} steps, {} checks)", LineagePathFor(output_path), lineage.steps.size(),
                 lineage.checks.size());
}

bool PipelineExecutor::ExecuteExportCSV(const Node& node, ExecutionContext& ctx) {
    std::string input_dataset_name = GetInputDatasetName(node, ctx);
    if (input_dataset_name.empty()) {
        ReportError("ExportCSV: No input dataset");
        return false;
    }

    const std::string output_path = ResolveDatasetExportPath(
        node.parameters, input_dataset_name, ".csv", export_root_, project_root_);
    const auto writing = LockExportPath(output_path);

    spdlog::info("[Pipeline] Exporting to CSV: {}", output_path);
    TabularExport written;
    if (!DataRegistry::Instance().ExportTableCSV(input_dataset_name, output_path, &written)) {
        ReportError("ExportCSV: Export failed (see the log)");
        return false;
    }

    ctx.node_results[node.id] = input_dataset_name;
    ctx.output_dataset = output_path;
    ctx.node_written[node.id] = output_path;
    WriteExportLineage(node, ctx, written, output_path, "csv");
    return true;
}

bool PipelineExecutor::ExecuteExportJSON(const Node& node, ExecutionContext& ctx) {
    std::string input_dataset_name = GetInputDatasetName(node, ctx);
    if (input_dataset_name.empty()) {
        ReportError("ExportJSON: No input dataset");
        return false;
    }

    const std::string output_path = ResolveDatasetExportPath(
        node.parameters, input_dataset_name, ".json", export_root_, project_root_);
    const auto writing = LockExportPath(output_path);

    spdlog::info("[Pipeline] Exporting to JSON: {}", output_path);
    // An array of objects, written a piece at a time (a table on disk one
    // row group at a time) and hashed as it is written (TOFIX157).
    auto file = arrow::io::FileOutputStream::Open(output_path);
    if (!file.ok()) {
        ReportError("ExportJSON: Failed to open output file: " + file.status().ToString());
        return false;
    }
    auto hashed = std::make_shared<HashingOutputStream>(*file);
    auto buffered = arrow::io::BufferedOutputStream::Create(1 << 20, arrow::default_memory_pool(), hashed);
    if (!buffered.ok()) {
        ReportError("ExportJSON: " + buffered.status().ToString());
        return false;
    }
    const auto output = *buffered;
    TabularExport written;
    std::string error;
    const auto write = [&](const std::string& text, std::string& why) {
        const auto status = output->Write(text.data(), static_cast<int64_t>(text.size()));
        if (!status.ok()) why = "Failed to write output file: " + status.ToString();
        return status.ok();
    };
    bool ok = write("[\n", error) &&
              DataRegistry::Instance().VisitExportedPieces(input_dataset_name, [&](const std::shared_ptr<arrow::Table>& piece, std::string& why) {
                  std::vector<std::string> names;
                  for (const auto& field : piece->schema()->fields()) names.push_back(QuoteJsonString(field->name()) + ": ");
                  std::string text;
                  for (int64_t row = 0; row < piece->num_rows(); ++row) {
                      text += written.rows + row > 0 ? ",\n  {" : "  {";
                      for (int column = 0; column < piece->num_columns(); ++column) {
                          auto scalar = piece->column(column)->GetScalar(row);
                          if (!scalar.ok()) {
                              why = "Failed to read scalar value";
                              return false;
                          }
                          text += (column > 0 ? ", " : "") + names[static_cast<size_t>(column)] + ScalarToJsonValue(*scalar);
                      }
                      text += "}";
                      if (text.size() > (1u << 20) && !write(text, why)) return false;
                      if (text.size() > (1u << 20)) text.clear();
                  }
                  written.rows += piece->num_rows();
                  return write(text, why);
              }, &written.schema, error) &&
              write(written.rows > 0 ? "\n]\n" : "]\n", error);
    const auto closed = output->Close();
    if (!ok || !closed.ok()) {
        ReportError("ExportJSON: " + (ok ? closed.ToString() : error));
        return false;
    }
    written.bytes = hashed->bytes();
    written.sha256 = hashed->Finish();

    ctx.node_results[node.id] = input_dataset_name;
    ctx.output_dataset = output_path;
    ctx.node_written[node.id] = output_path;
    WriteExportLineage(node, ctx, written, output_path, "json");
    return true;
}

bool PipelineExecutor::ExecuteExportParquet(const Node& node, ExecutionContext& ctx) {
    std::string input_dataset_name = GetInputDatasetName(node, ctx);
    if (input_dataset_name.empty()) {
        ReportError("ExportParquet: No input dataset");
        return false;
    }

    const std::string output_path = ResolveDatasetExportPath(
        node.parameters, input_dataset_name, ".parquet", export_root_, project_root_);
    const auto writing = LockExportPath(output_path);

    spdlog::info("[Pipeline] Exporting to Parquet: {}", output_path);
    TabularExport written;
    if (!DataRegistry::Instance().ExportTableParquet(input_dataset_name, output_path, &written)) {
        ReportError("ExportParquet: Export failed (see the log)");
        return false;
    }

    ctx.node_results[node.id] = input_dataset_name;
    ctx.output_dataset = output_path;
    ctx.node_written[node.id] = output_path;
    WriteExportLineage(node, ctx, written, output_path, "parquet");
    return true;
}

bool PipelineExecutor::ExecuteRuleEngine(const Node& node, ExecutionContext& ctx) {
    std::string input_dataset_name = GetInputDatasetName(node, ctx);
    if (input_dataset_name.empty()) {
        ReportError("RuleEngine: No input dataset");
        return false;
    }

    const auto rules_it = node.parameters.find("rules");
    const std::string rules =
        rules_it != node.parameters.end() ? rules_it->second : "";
    const auto output_column_it = node.parameters.find("output_column");
    const std::string output_column =
        output_column_it != node.parameters.end() &&
                !output_column_it->second.empty()
            ? output_column_it->second
            : "result";
    const auto default_value_it = node.parameters.find("default_value");
    const std::string default_value =
        default_value_it != node.parameters.end() ? default_value_it->second
                                                  : "NULL";
    if (rules.empty()) {
        ReportError("RuleEngine: rules are required");
        return false;
    }

    const std::string output_dataset_name = "ds_ruleengine_" + std::to_string(node.id);
    try {
        auto input_table = InputSchemaTable(input_dataset_name);
        if (!input_table) {
            ReportError("RuleEngine: Input dataset not found");
            return false;
        }
        std::string case_expression;
        std::string rule_error;
        if (!BuildRuleEngineCaseExpression(input_table, rules, default_value,
                                           case_expression, rule_error)) {
            ReportError(rule_error);
            return false;
        }

        const std::string temp_table = "temp_rule_" + std::to_string(node.id);

        const std::string sql = "SELECT *, " + case_expression + " AS " +
                                QuoteSqlIdentifier(output_column) + " FROM " +
                                temp_table;
        if (!RunStepSql(node, ctx, {{temp_table, input_dataset_name}}, sql, output_dataset_name, false, "RuleEngine: ")) {
            return false;
        }
        ctx.node_results[node.id] = output_dataset_name;
        return true;
    } catch (const std::exception& e) {
        ReportError("RuleEngine error: " + std::string(e.what()));
        return false;
    }
}

bool PipelineExecutor::ExecuteUnitConverter(const Node& node, ExecutionContext& ctx) {
    std::string input_dataset_name = GetInputDatasetName(node, ctx);
    if (input_dataset_name.empty()) {
        ReportError("UnitConverter: No input dataset");
        return false;
    }

    const std::string category =
        ParameterOrDefault(node.parameters, "category", "length");
    const std::string from_unit =
        ParameterOrDefault(node.parameters, "from_unit", "m");
    const std::string to_unit =
        ParameterOrDefault(node.parameters, "to_unit", "ft");
    const std::string output_dataset_name =
        "ds_unitconverter_" + std::to_string(node.id);

    try {
        auto input_table = InputSchemaTable(input_dataset_name);
        if (!input_table) {
            ReportError("UnitConverter: Input dataset not found");
            return false;
        }
        if (!input_table || !input_table->schema()) {
            ReportError("UnitConverter: Input table is null");
            return false;
        }

        std::vector<std::string> select_expressions;
        select_expressions.reserve(input_table->num_columns());
        bool converted_column = false;
        for (int i = 0; i < input_table->num_columns(); ++i) {
            const auto field = input_table->schema()->field(i);
            const std::string quoted_column = QuoteSqlIdentifier(field->name());
            if (field && IsNumericArrowType(field->type()) && field->name().rfind("__", 0) != 0) {
                std::string converted_expression;
                std::string conversion_error;
                if (!BuildUnitConverterExpression(
                        category, from_unit, to_unit, quoted_column,
                        converted_expression, conversion_error)) {
                    ReportError(conversion_error);
                    return false;
                }
                select_expressions.push_back(converted_expression + " AS " +
                                             quoted_column);
                converted_column = true;
            } else {
                select_expressions.push_back(quoted_column);
            }
        }

        if (!converted_column) {
            ReportError("UnitConverter: input table has no numeric columns");
            return false;
        }

        const std::string temp_table = "temp_unit_" + std::to_string(node.id);

        std::string sql = "SELECT ";
        for (size_t i = 0; i < select_expressions.size(); ++i) {
            if (i > 0) {
                sql += ", ";
            }
            sql += select_expressions[i];
        }
        sql += " FROM " + temp_table;

        if (!RunStepSql(node, ctx, {{temp_table, input_dataset_name}}, sql, output_dataset_name, false, "UnitConverter: ")) {
            return false;
        }
        ctx.node_results[node.id] = output_dataset_name;
        return true;
    } catch (const std::exception& e) {
        ReportError("UnitConverter error: " + std::string(e.what()));
        return false;
    }
}

bool PipelineExecutor::ExecuteCalculatorNode(const Node& node, ExecutionContext& ctx) {
    const std::string expression =
        ParameterOrDefault(node.parameters, "expression", "2 + 2");
    const int64_t precision =
        OptionalIntegerParameterOrDefault(node.parameters, "precision", 6);
    std::string calculator_expression;
    std::string calculator_error;
    if (!BuildCalculatorExpression(expression, calculator_expression,
                                   calculator_error)) {
        ReportError(calculator_error);
        return false;
    }

    const std::string sql = "SELECT ROUND((" + calculator_expression + "), " +
                            std::to_string(precision) + ") AS result";
    try {
        auto output_table = FetchStepSql({}, sql, "CalculatorNode: ");
        if (!output_table) {
            return false;
        }

        const std::string output_dataset_name =
            "ds_calculator_" + std::to_string(node.id);
        DataRegistry::Instance().RegisterArrowTable(output_table,
                                                    output_dataset_name);
        ctx.node_results[node.id] = output_dataset_name;
        return true;
    } catch (const std::exception& e) {
        ReportError("CalculatorNode error: " + std::string(e.what()));
        return false;
    }
}

bool PipelineExecutor::ExecuteJSONPathExtractor(const Node& node, ExecutionContext& ctx) {
    std::string input_dataset_name = GetInputDatasetName(node, ctx);
    if (input_dataset_name.empty()) {
        ReportError("JSONPathExtractor: No input dataset");
        return false;
    }

    // The Utilities window's and pycyxwiz.utilities' path rule
    // (Utilities::LookUpJSON): keys by dots, array items by [n], "$." allowed.
    const std::string path = TrimString(ParameterOrDefault(node.parameters, "path", "$"));
    if (path.empty()) {
        ReportError("JSONPathExtractor: path is required");
        return false;
    }
    if (const JSONLookup check = Utilities::LookUpJSON("{}", path); !check.path_valid) {
        ReportError("JSONPathExtractor: " + check.error);
        return false;
    }

    try {
        auto& registry = DataRegistry::Instance();
        auto input_dataset = registry.GetArrowDataset(input_dataset_name);
        if (!input_dataset) {
            ReportError("JSONPathExtractor: Input dataset not found");
            return false;
        }

        auto input_table = input_dataset->GetArrowTable();
        if (!input_table || !input_table->schema()) {
            ReportError("JSONPathExtractor: Input table is null");
            return false;
        }

        std::string json_column =
            ParameterOrDefault(node.parameters, "json_column", "");
        if (json_column.empty()) {
            json_column = ParameterOrDefault(node.parameters, "column", "");
        }
        int column_index = json_column.empty()
                               ? -1
                               : input_table->schema()->GetFieldIndex(json_column);
        if (column_index < 0 && !json_column.empty()) {
            ReportError("JSONPathExtractor: json column '" + json_column +
                        "' not found");
            return false;
        }
        if (column_index < 0) {
            for (int i = 0; i < input_table->num_columns(); ++i) {
                const auto field = input_table->schema()->field(i);
                if (field && IsStringArrowType(field->type())) {
                    column_index = i;
                    json_column = field->name();
                    break;
                }
            }
        }
        if (column_index < 0) {
            ReportError("JSONPathExtractor: input table has no JSON string column");
            return false;
        }

        arrow::StringBuilder result_builder;
        const auto column = input_table->column(column_index);
        for (int64_t row = 0; row < input_table->num_rows(); ++row) {
            auto scalar_result = column->GetScalar(row);
            if (!scalar_result.ok()) {
                ReportError("JSONPathExtractor: Failed to read JSON scalar");
                return false;
            }
            const auto scalar = *scalar_result;
            if (!scalar || !scalar->is_valid) {
                auto status = result_builder.AppendNull();
                if (!status.ok()) {
                    ReportError("JSONPathExtractor: Failed to append null result");
                    return false;
                }
                continue;
            }

            std::string json_text;
            if (scalar->type->id() == arrow::Type::STRING) {
                json_text = ScalarToColumnName(scalar);
            } else if (scalar->type->id() == arrow::Type::LARGE_STRING) {
                json_text = ScalarToColumnName(scalar);
            } else {
                ReportError("JSONPathExtractor: selected column must be string");
                return false;
            }

            const JSONLookup found = Utilities::LookUpJSON(json_text, path);
            if (!found.parsed) {
                ReportError("JSONPathExtractor: invalid JSON at row " + std::to_string(row));
                return false;
            }
            const nlohmann::ordered_json value =
                found.found ? nlohmann::ordered_json::parse(found.value_json) : nlohmann::ordered_json();
            if (value.is_null()) {
                auto status = result_builder.AppendNull();
                if (!status.ok()) {
                    ReportError("JSONPathExtractor: Failed to append null result");
                    return false;
                }
                continue;
            }

            auto status = result_builder.Append(JsonValueToDatasetString(value));
            if (!status.ok()) {
                ReportError("JSONPathExtractor: Failed to append extracted value");
                return false;
            }
        }

        std::shared_ptr<arrow::Array> result_array;
        auto finish_status = result_builder.Finish(&result_array);
        if (!finish_status.ok()) {
            ReportError("JSONPathExtractor: Failed to build result array");
            return false;
        }

        auto output_table = arrow::Table::Make(
            arrow::schema({arrow::field("value", arrow::utf8())}),
            {result_array});
        const std::string output_dataset_name =
            "ds_jsonpath_" + std::to_string(node.id);
        registry.RegisterArrowTable(output_table, output_dataset_name);
        ctx.node_results[node.id] = output_dataset_name;
        return true;
    } catch (const std::exception& e) {
        ReportError("JSONPathExtractor error: " + std::string(e.what()));
        return false;
    }
}

bool PipelineExecutor::ExecuteRegexTester(const Node& node, ExecutionContext& ctx) {
    std::string input_dataset_name = GetInputDatasetName(node, ctx);
    if (input_dataset_name.empty()) {
        ReportError("RegexTester: No input dataset");
        return false;
    }

    const std::string pattern = ParameterOrDefault(node.parameters, "pattern", ".*");
    if (pattern.empty()) {
        ReportError("RegexTester: pattern is required");
        return false;
    }

    std::regex::flag_type regex_options;
    std::string flags_error;
    if (!BuildRegexOptions(ParameterOrDefault(node.parameters, "flags", ""),
                           regex_options, flags_error)) {
        ReportError(flags_error);
        return false;
    }

    try {
        const std::regex regex_pattern(pattern, regex_options);
        auto& registry = DataRegistry::Instance();
        auto input_dataset = registry.GetArrowDataset(input_dataset_name);
        if (!input_dataset) {
            ReportError("RegexTester: Input dataset not found");
            return false;
        }

        auto input_table = input_dataset->GetArrowTable();
        if (!input_table || !input_table->schema()) {
            ReportError("RegexTester: Input table is null");
            return false;
        }

        std::string text_column =
            ParameterOrDefault(node.parameters, "text_column", "");
        if (text_column.empty()) {
            text_column = ParameterOrDefault(node.parameters, "column", "");
        }
        int column_index = text_column.empty()
                               ? -1
                               : input_table->schema()->GetFieldIndex(text_column);
        if (column_index < 0 && !text_column.empty()) {
            ReportError("RegexTester: text column '" + text_column + "' not found");
            return false;
        }
        if (column_index < 0) {
            for (int i = 0; i < input_table->num_columns(); ++i) {
                const auto field = input_table->schema()->field(i);
                if (field && IsStringArrowType(field->type())) {
                    column_index = i;
                    text_column = field->name();
                    break;
                }
            }
        }
        if (column_index < 0) {
            ReportError("RegexTester: input table has no string column");
            return false;
        }

        const auto field = input_table->schema()->field(column_index);
        if (!field || !IsStringArrowType(field->type())) {
            ReportError("RegexTester: selected column must be string");
            return false;
        }

        arrow::StringBuilder text_builder;
        arrow::BooleanBuilder matched_builder;
        arrow::StringBuilder match_builder;
        arrow::StringBuilder groups_builder;
        const auto column = input_table->column(column_index);
        for (int64_t row = 0; row < input_table->num_rows(); ++row) {
            auto scalar_result = column->GetScalar(row);
            if (!scalar_result.ok()) {
                ReportError("RegexTester: Failed to read text scalar");
                return false;
            }
            const auto scalar = *scalar_result;
            if (!scalar || !scalar->is_valid) {
                if (!text_builder.AppendNull().ok() ||
                    !matched_builder.Append(false).ok() ||
                    !match_builder.AppendNull().ok() ||
                    !groups_builder.Append("[]").ok()) {
                    ReportError("RegexTester: Failed to append null result");
                    return false;
                }
                continue;
            }

            std::string text;
            if (scalar->type->id() == arrow::Type::STRING) {
                text = ScalarToColumnName(scalar);
            } else if (scalar->type->id() == arrow::Type::LARGE_STRING) {
                text = ScalarToColumnName(scalar);
            } else {
                ReportError("RegexTester: selected column must be string");
                return false;
            }

            std::smatch match;
            const bool matched = std::regex_search(text, match, regex_pattern);
            nlohmann::json groups = nlohmann::json::array();
            if (matched) {
                for (size_t i = 1; i < match.size(); ++i) {
                    groups.push_back(match[i].matched ? match[i].str() : "");
                }
            }

            if (!text_builder.Append(text).ok() ||
                !matched_builder.Append(matched).ok()) {
                ReportError("RegexTester: Failed to append match result");
                return false;
            }
            if (matched) {
                if (!match_builder.Append(match.str()).ok()) {
                    ReportError("RegexTester: Failed to append match text");
                    return false;
                }
            } else if (!match_builder.AppendNull().ok()) {
                ReportError("RegexTester: Failed to append missing match");
                return false;
            }
            if (!groups_builder.Append(groups.dump()).ok()) {
                ReportError("RegexTester: Failed to append capture groups");
                return false;
            }
        }

        std::shared_ptr<arrow::Array> text_array;
        std::shared_ptr<arrow::Array> matched_array;
        std::shared_ptr<arrow::Array> match_array;
        std::shared_ptr<arrow::Array> groups_array;
        if (!text_builder.Finish(&text_array).ok() ||
            !matched_builder.Finish(&matched_array).ok() ||
            !match_builder.Finish(&match_array).ok() ||
            !groups_builder.Finish(&groups_array).ok()) {
            ReportError("RegexTester: Failed to build output arrays");
            return false;
        }

        auto output_table = arrow::Table::Make(
            arrow::schema({arrow::field("text", arrow::utf8()),
                           arrow::field("matched", arrow::boolean()),
                           arrow::field("match", arrow::utf8()),
                           arrow::field("groups", arrow::utf8())}),
            {text_array, matched_array, match_array, groups_array});
        const std::string output_dataset_name =
            "ds_regextester_" + std::to_string(node.id);
        registry.RegisterArrowTable(output_table, output_dataset_name);
        ctx.node_results[node.id] = output_dataset_name;
        return true;
    } catch (const std::regex_error& e) {
        ReportError("RegexTester: invalid regex pattern: " + std::string(e.what()));
        return false;
    } catch (const std::exception& e) {
        ReportError("RegexTester error: " + std::string(e.what()));
        return false;
    }
}

bool PipelineExecutor::ExecuteDataProfiler(const Node& node, ExecutionContext& ctx) {
    std::string input_dataset_name = GetInputDatasetName(node, ctx);
    if (input_dataset_name.empty()) {
        ReportError("DataProfiler: No input dataset");
        return false;
    }

    try {
        auto& registry = DataRegistry::Instance();
        auto input_dataset = registry.GetArrowDataset(input_dataset_name);
        if (!input_dataset) {
            ReportError("DataProfiler: Input dataset not found");
            return false;
        }

        auto input_table = input_dataset->GetArrowTable();
        if (!input_table || !input_table->schema()) {
            ReportError("DataProfiler: Input table is null");
            return false;
        }

        arrow::StringBuilder column_builder;
        arrow::StringBuilder type_builder;
        arrow::BooleanBuilder nullable_builder;
        arrow::Int64Builder row_count_builder;
        arrow::Int64Builder null_count_builder;
        arrow::Int64Builder non_null_count_builder;
        const int64_t row_count = input_table->num_rows();

        for (int i = 0; i < input_table->num_columns(); ++i) {
            const auto field = input_table->schema()->field(i);
            const auto column = input_table->column(i);
            const int64_t null_count = column ? column->null_count() : row_count;
            const std::string type_name =
                field && field->type() ? field->type()->ToString() : "unknown";

            if (!column_builder.Append(field ? field->name() : "").ok() ||
                !type_builder.Append(type_name).ok() ||
                !nullable_builder.Append(field ? field->nullable() : true).ok() ||
                !row_count_builder.Append(row_count).ok() ||
                !null_count_builder.Append(null_count).ok() ||
                !non_null_count_builder.Append(row_count - null_count).ok()) {
                ReportError("DataProfiler: Failed to append profile row");
                return false;
            }
        }

        std::shared_ptr<arrow::Array> column_array;
        std::shared_ptr<arrow::Array> type_array;
        std::shared_ptr<arrow::Array> nullable_array;
        std::shared_ptr<arrow::Array> row_count_array;
        std::shared_ptr<arrow::Array> null_count_array;
        std::shared_ptr<arrow::Array> non_null_count_array;
        if (!column_builder.Finish(&column_array).ok() ||
            !type_builder.Finish(&type_array).ok() ||
            !nullable_builder.Finish(&nullable_array).ok() ||
            !row_count_builder.Finish(&row_count_array).ok() ||
            !null_count_builder.Finish(&null_count_array).ok() ||
            !non_null_count_builder.Finish(&non_null_count_array).ok()) {
            ReportError("DataProfiler: Failed to build profile table");
            return false;
        }

        auto output_table = arrow::Table::Make(
            arrow::schema({arrow::field("column", arrow::utf8()),
                           arrow::field("type", arrow::utf8()),
                           arrow::field("nullable", arrow::boolean()),
                           arrow::field("row_count", arrow::int64()),
                           arrow::field("null_count", arrow::int64()),
                           arrow::field("non_null_count", arrow::int64())}),
            {column_array, type_array, nullable_array, row_count_array,
             null_count_array, non_null_count_array});
        const std::string output_dataset_name =
            "ds_dataprofiler_" + std::to_string(node.id);
        registry.RegisterArrowTable(output_table, output_dataset_name);
        ctx.node_results[node.id] = output_dataset_name;
        return true;
    } catch (const std::exception& e) {
        ReportError("DataProfiler error: " + std::string(e.what()));
        return false;
    }
}

bool PipelineExecutor::ExecuteRegressionMetrics(const Node& node, ExecutionContext& ctx) {
    std::string input_dataset_name = GetInputDatasetName(node, ctx);
    if (input_dataset_name.empty()) {
        ReportError("RegressionMetricsNode: No input dataset");
        return false;
    }

    const auto get_parameter = [&](std::initializer_list<const char*> names) {
        for (const char* name : names) {
            auto it = node.parameters.find(name);
            if (it != node.parameters.end() && !TrimString(it->second).empty()) {
                return TrimString(it->second);
            }
        }
        return std::string{};
    };

    const std::string actual_col = get_parameter(
        {"actual_col", "y_true_col", "truth_col", "target_col", "ground_truth_col"});
    const std::string predicted_col = get_parameter(
        {"predicted_col", "y_pred_col", "prediction_col"});
    if (actual_col.empty()) {
        ReportError("RegressionMetricsNode: actual_col is required");
        return false;
    }
    if (predicted_col.empty()) {
        ReportError("RegressionMetricsNode: predicted_col is required");
        return false;
    }

    try {
        auto& registry = DataRegistry::Instance();
        auto input_dataset = registry.GetArrowDataset(input_dataset_name);
        if (!input_dataset) {
            ReportError("RegressionMetricsNode: Input dataset not found");
            return false;
        }

        auto input_table = input_dataset->GetArrowTable();
        if (!input_table || !input_table->schema()) {
            ReportError("RegressionMetricsNode: Input table is null");
            return false;
        }

        std::string schema_error;
        if (!RequireColumnKind(input_table, "RegressionMetricsNode", actual_col,
                               "numeric", IsNumericArrowType, schema_error) ||
            !RequireColumnKind(input_table, "RegressionMetricsNode", predicted_col,
                               "numeric", IsNumericArrowType, schema_error)) {
            ReportError(schema_error);
            return false;
        }

        const int actual_index = input_table->schema()->GetFieldIndex(actual_col);
        const int predicted_index = input_table->schema()->GetFieldIndex(predicted_col);
        auto actual_column = input_table->column(actual_index);
        auto predicted_column = input_table->column(predicted_index);
        if (!actual_column || !predicted_column) {
            ReportError("RegressionMetricsNode: metric columns are missing");
            return false;
        }

        const auto scalar_to_double = [](const std::shared_ptr<arrow::Scalar>& scalar,
                                         double& value) {
            if (!scalar || !scalar->is_valid || !scalar->type) {
                return false;
            }
            switch (scalar->type->id()) {
                case arrow::Type::INT8:
                    value = std::static_pointer_cast<arrow::Int8Scalar>(scalar)->value;
                    return true;
                case arrow::Type::INT16:
                    value = std::static_pointer_cast<arrow::Int16Scalar>(scalar)->value;
                    return true;
                case arrow::Type::INT32:
                    value = std::static_pointer_cast<arrow::Int32Scalar>(scalar)->value;
                    return true;
                case arrow::Type::INT64:
                    value = static_cast<double>(
                        std::static_pointer_cast<arrow::Int64Scalar>(scalar)->value);
                    return true;
                case arrow::Type::UINT8:
                    value = std::static_pointer_cast<arrow::UInt8Scalar>(scalar)->value;
                    return true;
                case arrow::Type::UINT16:
                    value = std::static_pointer_cast<arrow::UInt16Scalar>(scalar)->value;
                    return true;
                case arrow::Type::UINT32:
                    value = std::static_pointer_cast<arrow::UInt32Scalar>(scalar)->value;
                    return true;
                case arrow::Type::UINT64:
                    value = static_cast<double>(
                        std::static_pointer_cast<arrow::UInt64Scalar>(scalar)->value);
                    return true;
                case arrow::Type::FLOAT:
                    value = std::static_pointer_cast<arrow::FloatScalar>(scalar)->value;
                    return true;
                case arrow::Type::DOUBLE:
                    value = std::static_pointer_cast<arrow::DoubleScalar>(scalar)->value;
                    return true;
                default:
                    return false;
            }
        };

        int64_t count = 0;
        double sum_abs_error = 0.0;
        double sum_squared_error = 0.0;
        double sum_actual = 0.0;
        double sum_actual_squared = 0.0;
        for (int64_t row = 0; row < input_table->num_rows(); ++row) {
            auto actual_scalar_result = actual_column->GetScalar(row);
            auto predicted_scalar_result = predicted_column->GetScalar(row);
            if (!actual_scalar_result.ok() || !predicted_scalar_result.ok()) {
                ReportError("RegressionMetricsNode: Failed to read metric column value");
                return false;
            }

            double actual = 0.0;
            double predicted = 0.0;
            if (!scalar_to_double(*actual_scalar_result, actual) ||
                !scalar_to_double(*predicted_scalar_result, predicted)) {
                continue;
            }

            const double error = actual - predicted;
            sum_abs_error += std::fabs(error);
            sum_squared_error += error * error;
            sum_actual += actual;
            sum_actual_squared += actual * actual;
            ++count;
        }

        if (count == 0) {
            ReportError("RegressionMetricsNode: no non-null actual/predicted pairs");
            return false;
        }

        const double mse = sum_squared_error / static_cast<double>(count);
        const double rmse = std::sqrt(mse);
        const double mae = sum_abs_error / static_cast<double>(count);
        const double actual_mean = sum_actual / static_cast<double>(count);
        const double ss_total =
            sum_actual_squared - static_cast<double>(count) * actual_mean * actual_mean;
        const double r2 =
            (std::fabs(ss_total) <= 1e-12)
                ? (std::fabs(sum_squared_error) <= 1e-12 ? 1.0 : 0.0)
                : (1.0 - (sum_squared_error / ss_total));

        spdlog::info(
            "[Pipeline] RegressionMetricsNode: count={}, MSE={:.10g}, "
            "RMSE={:.10g}, MAE={:.10g}, R2={:.10g}",
            count, mse, rmse, mae, r2);

        std::vector<std::string> metrics;
        auto metrics_it = node.parameters.find("metrics");
        if (metrics_it != node.parameters.end() &&
            !TrimString(metrics_it->second).empty()) {
            ParseCommaList(metrics_it->second, metrics);
        }
        if (metrics.empty()) {
            metrics = {"mse", "rmse", "mae", "r2"};
        }

        arrow::StringBuilder metric_builder;
        arrow::DoubleBuilder value_builder;
        for (std::string metric : metrics) {
            metric = ToLowerAscii(TrimString(metric));
            double value = 0.0;
            if (metric == "mse") {
                value = mse;
            } else if (metric == "rmse") {
                value = rmse;
            } else if (metric == "mae") {
                value = mae;
            } else if (metric == "r2" || metric == "r_squared") {
                metric = "r2";
                value = r2;
            } else if (metric == "count" || metric == "n") {
                metric = "count";
                value = static_cast<double>(count);
            } else {
                ReportError("RegressionMetricsNode: unsupported metric '" + metric + "'");
                return false;
            }

            if (!metric_builder.Append(metric).ok() ||
                !value_builder.Append(value).ok()) {
                ReportError("RegressionMetricsNode: Failed to append metric row");
                return false;
            }
        }

        std::shared_ptr<arrow::Array> metric_array;
        std::shared_ptr<arrow::Array> value_array;
        if (!metric_builder.Finish(&metric_array).ok() ||
            !value_builder.Finish(&value_array).ok()) {
            ReportError("RegressionMetricsNode: Failed to build metrics table");
            return false;
        }

        auto output_table = arrow::Table::Make(
            arrow::schema({arrow::field("metric", arrow::utf8()),
                           arrow::field("value", arrow::float64())}),
            {metric_array, value_array});
        const std::string output_dataset_name =
            "ds_regression_metrics_" + std::to_string(node.id);
        registry.RegisterArrowTable(output_table, output_dataset_name);
        ctx.node_results[node.id] = output_dataset_name;
        return true;
    } catch (const std::exception& e) {
        ReportError("RegressionMetricsNode error: " + std::string(e.what()));
        return false;
    }
}

bool PipelineExecutor::ExecuteClassificationMetrics(const Node& node, ExecutionContext& ctx) {
    std::string input_dataset_name = GetInputDatasetName(node, ctx);
    if (input_dataset_name.empty()) {
        ReportError("ClassificationMetricsNode: No input dataset");
        return false;
    }

    const auto get_parameter = [&](std::initializer_list<const char*> names) {
        for (const char* name : names) {
            auto it = node.parameters.find(name);
            if (it != node.parameters.end() && !TrimString(it->second).empty()) {
                return TrimString(it->second);
            }
        }
        return std::string{};
    };

    const std::string actual_col = get_parameter(
        {"actual_col", "y_true_col", "truth_col", "target_col", "label_col"});
    const std::string predicted_col = get_parameter(
        {"predicted_col", "y_pred_col", "prediction_col"});
    if (actual_col.empty()) {
        ReportError("ClassificationMetricsNode: actual_col is required");
        return false;
    }
    if (predicted_col.empty()) {
        ReportError("ClassificationMetricsNode: predicted_col is required");
        return false;
    }

    try {
        auto& registry = DataRegistry::Instance();
        auto input_dataset = registry.GetArrowDataset(input_dataset_name);
        if (!input_dataset) {
            ReportError("ClassificationMetricsNode: Input dataset not found");
            return false;
        }

        auto input_table = input_dataset->GetArrowTable();
        if (!input_table || !input_table->schema()) {
            ReportError("ClassificationMetricsNode: Input table is null");
            return false;
        }

        const int actual_index = input_table->schema()->GetFieldIndex(actual_col);
        if (actual_index < 0) {
            ReportError("ClassificationMetricsNode: column '" + actual_col + "' not found");
            return false;
        }
        const int predicted_index = input_table->schema()->GetFieldIndex(predicted_col);
        if (predicted_index < 0) {
            ReportError("ClassificationMetricsNode: column '" + predicted_col + "' not found");
            return false;
        }

        auto actual_column = input_table->column(actual_index);
        auto predicted_column = input_table->column(predicted_index);
        if (!actual_column || !predicted_column) {
            ReportError("ClassificationMetricsNode: label columns are missing");
            return false;
        }

        std::map<std::string, int64_t> true_positive;
        std::map<std::string, int64_t> actual_totals;
        std::map<std::string, int64_t> predicted_totals;
        std::set<std::string> labels;
        int64_t valid_count = 0;
        int64_t correct_count = 0;

        for (int64_t row = 0; row < input_table->num_rows(); ++row) {
            auto actual_scalar_result = actual_column->GetScalar(row);
            auto predicted_scalar_result = predicted_column->GetScalar(row);
            if (!actual_scalar_result.ok() || !predicted_scalar_result.ok()) {
                ReportError("ClassificationMetricsNode: Failed to read label column value");
                return false;
            }

            auto actual_scalar = *actual_scalar_result;
            auto predicted_scalar = *predicted_scalar_result;
            if (!actual_scalar || !predicted_scalar ||
                !actual_scalar->is_valid || !predicted_scalar->is_valid) {
                continue;
            }

            const std::string actual_label = actual_scalar->ToString();
            const std::string predicted_label = predicted_scalar->ToString();
            labels.insert(actual_label);
            labels.insert(predicted_label);
            ++actual_totals[actual_label];
            ++predicted_totals[predicted_label];
            if (actual_label == predicted_label) {
                ++true_positive[actual_label];
                ++correct_count;
            }
            ++valid_count;
        }

        if (valid_count == 0) {
            ReportError("ClassificationMetricsNode: no non-null actual/predicted pairs");
            return false;
        }

        double macro_precision = 0.0;
        double macro_recall = 0.0;
        double macro_f1 = 0.0;
        double weighted_f1 = 0.0;
        for (const std::string& label : labels) {
            const double tp = static_cast<double>(true_positive[label]);
            const double predicted_total = static_cast<double>(predicted_totals[label]);
            const double actual_total = static_cast<double>(actual_totals[label]);
            const double precision = predicted_total > 0.0 ? tp / predicted_total : 0.0;
            const double recall = actual_total > 0.0 ? tp / actual_total : 0.0;
            const double f1 =
                (precision + recall) > 0.0
                    ? (2.0 * precision * recall) / (precision + recall)
                    : 0.0;
            macro_precision += precision;
            macro_recall += recall;
            macro_f1 += f1;
            weighted_f1 += f1 * actual_total;
        }

        const double class_count = static_cast<double>(labels.size());
        if (class_count > 0.0) {
            macro_precision /= class_count;
            macro_recall /= class_count;
            macro_f1 /= class_count;
        }
        weighted_f1 /= static_cast<double>(valid_count);
        const double accuracy =
            static_cast<double>(correct_count) / static_cast<double>(valid_count);

        std::vector<std::string> metrics;
        auto metrics_it = node.parameters.find("metrics");
        if (metrics_it != node.parameters.end() &&
            !TrimString(metrics_it->second).empty()) {
            ParseCommaList(metrics_it->second, metrics);
        }
        if (metrics.empty()) {
            metrics = {"accuracy", "precision", "recall", "f1", "weighted_f1", "count"};
        }

        arrow::StringBuilder metric_builder;
        arrow::DoubleBuilder value_builder;
        for (std::string metric : metrics) {
            metric = ToLowerAscii(TrimString(metric));
            double value = 0.0;
            if (metric == "accuracy" || metric == "acc") {
                metric = "accuracy";
                value = accuracy;
            } else if (metric == "precision" || metric == "macro_precision") {
                metric = "precision";
                value = macro_precision;
            } else if (metric == "recall" || metric == "macro_recall") {
                metric = "recall";
                value = macro_recall;
            } else if (metric == "f1" || metric == "macro_f1") {
                metric = "f1";
                value = macro_f1;
            } else if (metric == "weighted_f1") {
                value = weighted_f1;
            } else if (metric == "count" || metric == "n") {
                metric = "count";
                value = static_cast<double>(valid_count);
            } else if (metric == "classes" || metric == "class_count") {
                metric = "class_count";
                value = class_count;
            } else {
                ReportError("ClassificationMetricsNode: unsupported metric '" + metric + "'");
                return false;
            }

            if (!metric_builder.Append(metric).ok() ||
                !value_builder.Append(value).ok()) {
                ReportError("ClassificationMetricsNode: Failed to append metric row");
                return false;
            }
        }

        std::shared_ptr<arrow::Array> metric_array;
        std::shared_ptr<arrow::Array> value_array;
        if (!metric_builder.Finish(&metric_array).ok() ||
            !value_builder.Finish(&value_array).ok()) {
            ReportError("ClassificationMetricsNode: Failed to build metrics table");
            return false;
        }

        auto output_table = arrow::Table::Make(
            arrow::schema({arrow::field("metric", arrow::utf8()),
                           arrow::field("value", arrow::float64())}),
            {metric_array, value_array});
        const std::string output_dataset_name =
            "ds_classification_metrics_" + std::to_string(node.id);
        registry.RegisterArrowTable(output_table, output_dataset_name);
        ctx.node_results[node.id] = output_dataset_name;
        return true;
    } catch (const std::exception& e) {
        ReportError("ClassificationMetricsNode error: " + std::string(e.what()));
        return false;
    }
}

bool PipelineExecutor::ExecuteTestEvaluation(const Node& node, ExecutionContext& ctx) {
    const std::string input_dataset_name = GetInputDatasetName(node, ctx);
    if (input_dataset_name.empty()) {
        ReportError("Test Evaluation: no input; connect a test's predictions (a Data Input of a kept test)");
        return false;
    }
    auto& registry = DataRegistry::Instance();
    // The whole table, in memory or on disk (a test's rows are one per test sample).
    std::vector<std::shared_ptr<arrow::Table>> pieces;
    std::shared_ptr<arrow::Schema> schema;
    std::string error;
    if (!registry.VisitTablePieces(input_dataset_name, [&](const std::shared_ptr<arrow::Table>& piece, std::string&) {
            pieces.push_back(piece);
            return true;
        }, &schema, error)) {
        ReportError("Test Evaluation: cannot read the input: " + error);
        return false;
    }
    std::shared_ptr<arrow::Table> rows;
    if (pieces.size() == 1) {
        rows = pieces.front();
    } else {
        auto joined = arrow::ConcatenateTables(pieces);
        if (!joined.ok()) {
            ReportError("Test Evaluation: " + joined.status().ToString());
            return false;
        }
        rows = *joined;
    }
    TestingMetrics run;
    if (!rows || !MetricsFromPredictionsTable(*rows, run, error)) {
        ReportError("Test Evaluation: the input is not a test's predictions: " + error);
        return false;
    }
    size_t worst_rows = 20;
    if (const auto it = node.parameters.find("worst_rows"); it != node.parameters.end()) {
        try {
            worst_rows = static_cast<size_t>(std::clamp(std::stoll(TrimString(it->second)), 1LL, 10000LL));
        } catch (const std::exception&) {
            ReportError("Test Evaluation: worst_rows must be a whole number");
            return false;
        }
    }
    TestEvaluationTables tables;
    if (!BuildTestEvaluationTables(run, worst_rows, tables, error)) {
        ReportError("Test Evaluation: " + error);
        return false;
    }
    const std::string base = "ds_test_evaluation_" + std::to_string(node.id);
    if (!registry.RegisterArrowTable(tables.metrics, base)) {
        ReportError("Test Evaluation: cannot register its metrics");
        return false;
    }
    ctx.node_results[node.id] = base;
    const std::shared_ptr<arrow::Table> extra[] = {tables.confusion, tables.per_class, tables.worst_rows};
    for (int pin = 1; pin <= 3; ++pin) {
        const std::string name = base + "_pin" + std::to_string(pin);
        if (!registry.RegisterArrowTable(extra[pin - 1], name)) {
            ReportError("Test Evaluation: cannot register output " + std::to_string(pin + 1));
            return false;
        }
        ctx.node_pin_results[{node.id, pin}] = name;
    }
    spdlog::info("Test Evaluation node {}: {} test rows{}", node.id, run.total_samples,
                 run.regression_mode ? ", MAE " + std::to_string(run.test_mae)
                                     : ", accuracy " + std::to_string(run.test_accuracy));
    return true;
}

bool PipelineExecutor::ExecuteConfusionMatrix(const Node& node, ExecutionContext& ctx) {
    std::string input_dataset_name = GetInputDatasetName(node, ctx);
    if (input_dataset_name.empty()) {
        ReportError("ConfusionMatrixNode: No input dataset");
        return false;
    }

    const auto get_parameter = [&](std::initializer_list<const char*> names) {
        for (const char* name : names) {
            auto it = node.parameters.find(name);
            if (it != node.parameters.end() && !TrimString(it->second).empty()) {
                return TrimString(it->second);
            }
        }
        return std::string{};
    };

    const std::string actual_col = get_parameter(
        {"actual_col", "y_true_col", "truth_col", "target_col", "label_col"});
    const std::string predicted_col = get_parameter(
        {"predicted_col", "y_pred_col", "prediction_col"});
    if (actual_col.empty()) {
        ReportError("ConfusionMatrixNode: actual_col is required");
        return false;
    }
    if (predicted_col.empty()) {
        ReportError("ConfusionMatrixNode: predicted_col is required");
        return false;
    }

    std::string normalize = "none";
    auto normalize_it = node.parameters.find("normalize");
    if (normalize_it != node.parameters.end() &&
        !TrimString(normalize_it->second).empty()) {
        normalize = ToLowerAscii(TrimString(normalize_it->second));
    }
    if (normalize == "false") {
        normalize = "none";
    }
    if (normalize != "none" && normalize != "true" &&
        normalize != "pred" && normalize != "all") {
        ReportError("ConfusionMatrixNode: normalize must be one of none, true, pred, all");
        return false;
    }

    try {
        auto& registry = DataRegistry::Instance();
        auto input_dataset = registry.GetArrowDataset(input_dataset_name);
        if (!input_dataset) {
            ReportError("ConfusionMatrixNode: Input dataset not found");
            return false;
        }

        auto input_table = input_dataset->GetArrowTable();
        if (!input_table || !input_table->schema()) {
            ReportError("ConfusionMatrixNode: Input table is null");
            return false;
        }

        const int actual_index = input_table->schema()->GetFieldIndex(actual_col);
        if (actual_index < 0) {
            ReportError("ConfusionMatrixNode: column '" + actual_col + "' not found");
            return false;
        }
        const int predicted_index = input_table->schema()->GetFieldIndex(predicted_col);
        if (predicted_index < 0) {
            ReportError("ConfusionMatrixNode: column '" + predicted_col + "' not found");
            return false;
        }

        auto actual_column = input_table->column(actual_index);
        auto predicted_column = input_table->column(predicted_index);
        if (!actual_column || !predicted_column) {
            ReportError("ConfusionMatrixNode: label columns are missing");
            return false;
        }

        std::map<std::pair<std::string, std::string>, int64_t> counts;
        std::map<std::string, int64_t> actual_totals;
        std::map<std::string, int64_t> predicted_totals;
        int64_t valid_count = 0;

        for (int64_t row = 0; row < input_table->num_rows(); ++row) {
            auto actual_scalar_result = actual_column->GetScalar(row);
            auto predicted_scalar_result = predicted_column->GetScalar(row);
            if (!actual_scalar_result.ok() || !predicted_scalar_result.ok()) {
                ReportError("ConfusionMatrixNode: Failed to read label column value");
                return false;
            }

            auto actual_scalar = *actual_scalar_result;
            auto predicted_scalar = *predicted_scalar_result;
            if (!actual_scalar || !predicted_scalar ||
                !actual_scalar->is_valid || !predicted_scalar->is_valid) {
                continue;
            }

            const std::string actual_label = actual_scalar->ToString();
            const std::string predicted_label = predicted_scalar->ToString();
            ++counts[{actual_label, predicted_label}];
            ++actual_totals[actual_label];
            ++predicted_totals[predicted_label];
            ++valid_count;
        }

        if (valid_count == 0) {
            ReportError("ConfusionMatrixNode: no non-null actual/predicted pairs");
            return false;
        }

        arrow::StringBuilder actual_builder;
        arrow::StringBuilder predicted_builder;
        arrow::Int64Builder count_builder;
        arrow::DoubleBuilder value_builder;

        for (const auto& entry : counts) {
            const std::string& actual_label = entry.first.first;
            const std::string& predicted_label = entry.first.second;
            const int64_t count = entry.second;
            double value = static_cast<double>(count);
            if (normalize == "true") {
                value = static_cast<double>(count) /
                        static_cast<double>(actual_totals[actual_label]);
            } else if (normalize == "pred") {
                value = static_cast<double>(count) /
                        static_cast<double>(predicted_totals[predicted_label]);
            } else if (normalize == "all") {
                value = static_cast<double>(count) /
                        static_cast<double>(valid_count);
            }

            if (!actual_builder.Append(actual_label).ok() ||
                !predicted_builder.Append(predicted_label).ok() ||
                !count_builder.Append(count).ok() ||
                !value_builder.Append(value).ok()) {
                ReportError("ConfusionMatrixNode: Failed to append matrix row");
                return false;
            }
        }

        std::shared_ptr<arrow::Array> actual_array;
        std::shared_ptr<arrow::Array> predicted_array;
        std::shared_ptr<arrow::Array> count_array;
        std::shared_ptr<arrow::Array> value_array;
        if (!actual_builder.Finish(&actual_array).ok() ||
            !predicted_builder.Finish(&predicted_array).ok() ||
            !count_builder.Finish(&count_array).ok() ||
            !value_builder.Finish(&value_array).ok()) {
            ReportError("ConfusionMatrixNode: Failed to build matrix table");
            return false;
        }

        auto output_table = arrow::Table::Make(
            arrow::schema({arrow::field("actual_label", arrow::utf8()),
                           arrow::field("predicted_label", arrow::utf8()),
                           arrow::field("count", arrow::int64()),
                           arrow::field("value", arrow::float64())}),
            {actual_array, predicted_array, count_array, value_array});
        const std::string output_dataset_name =
            "ds_confusion_matrix_" + std::to_string(node.id);
        registry.RegisterArrowTable(output_table, output_dataset_name);
        ctx.node_results[node.id] = output_dataset_name;
        return true;
    } catch (const std::exception& e) {
        ReportError("ConfusionMatrixNode error: " + std::string(e.what()));
        return false;
    }
}

bool PipelineExecutor::ExecuteROCCurve(const Node& node, ExecutionContext& ctx) {
    std::string input_dataset_name = GetInputDatasetName(node, ctx);
    if (input_dataset_name.empty()) {
        ReportError("ROCCurveNode: No input dataset");
        return false;
    }

    const auto get_parameter = [&](std::initializer_list<const char*> names) {
        for (const char* name : names) {
            auto it = node.parameters.find(name);
            if (it != node.parameters.end() && !TrimString(it->second).empty()) {
                return TrimString(it->second);
            }
        }
        return std::string{};
    };

    const std::string actual_col = get_parameter(
        {"actual_col", "y_true_col", "truth_col", "target_col", "label_col"});
    const std::string score_col = get_parameter(
        {"score_col", "y_score_col", "probability_col", "prediction_score_col"});
    const std::string positive_label =
        get_parameter({"positive_label", "positive_class"}).empty()
            ? "1"
            : get_parameter({"positive_label", "positive_class"});
    if (actual_col.empty()) {
        ReportError("ROCCurveNode: actual_col is required");
        return false;
    }
    if (score_col.empty()) {
        ReportError("ROCCurveNode: score_col is required");
        return false;
    }

    try {
        auto& registry = DataRegistry::Instance();
        auto input_dataset = registry.GetArrowDataset(input_dataset_name);
        if (!input_dataset) {
            ReportError("ROCCurveNode: Input dataset not found");
            return false;
        }

        auto input_table = input_dataset->GetArrowTable();
        if (!input_table || !input_table->schema()) {
            ReportError("ROCCurveNode: Input table is null");
            return false;
        }

        const int actual_index = input_table->schema()->GetFieldIndex(actual_col);
        if (actual_index < 0) {
            ReportError("ROCCurveNode: column '" + actual_col + "' not found");
            return false;
        }
        std::string schema_error;
        if (!RequireColumnKind(input_table, "ROCCurveNode", score_col,
                               "numeric", IsNumericArrowType, schema_error)) {
            ReportError(schema_error);
            return false;
        }

        auto actual_column = input_table->column(actual_index);
        auto score_column = input_table->column(
            input_table->schema()->GetFieldIndex(score_col));
        if (!actual_column || !score_column) {
            ReportError("ROCCurveNode: ROC columns are missing");
            return false;
        }

        const auto scalar_to_double = [](const std::shared_ptr<arrow::Scalar>& scalar,
                                         double& value) {
            if (!scalar || !scalar->is_valid || !scalar->type) {
                return false;
            }
            switch (scalar->type->id()) {
                case arrow::Type::INT8:
                    value = std::static_pointer_cast<arrow::Int8Scalar>(scalar)->value;
                    return true;
                case arrow::Type::INT16:
                    value = std::static_pointer_cast<arrow::Int16Scalar>(scalar)->value;
                    return true;
                case arrow::Type::INT32:
                    value = std::static_pointer_cast<arrow::Int32Scalar>(scalar)->value;
                    return true;
                case arrow::Type::INT64:
                    value = static_cast<double>(
                        std::static_pointer_cast<arrow::Int64Scalar>(scalar)->value);
                    return true;
                case arrow::Type::UINT8:
                    value = std::static_pointer_cast<arrow::UInt8Scalar>(scalar)->value;
                    return true;
                case arrow::Type::UINT16:
                    value = std::static_pointer_cast<arrow::UInt16Scalar>(scalar)->value;
                    return true;
                case arrow::Type::UINT32:
                    value = std::static_pointer_cast<arrow::UInt32Scalar>(scalar)->value;
                    return true;
                case arrow::Type::UINT64:
                    value = static_cast<double>(
                        std::static_pointer_cast<arrow::UInt64Scalar>(scalar)->value);
                    return true;
                case arrow::Type::FLOAT:
                    value = std::static_pointer_cast<arrow::FloatScalar>(scalar)->value;
                    return true;
                case arrow::Type::DOUBLE:
                    value = std::static_pointer_cast<arrow::DoubleScalar>(scalar)->value;
                    return true;
                default:
                    return false;
            }
        };

        struct RocPointInput {
            std::string label;
            double score = 0.0;
            bool positive = false;
        };
        std::vector<RocPointInput> samples;
        int64_t positive_count = 0;
        int64_t negative_count = 0;
        for (int64_t row = 0; row < input_table->num_rows(); ++row) {
            auto actual_scalar_result = actual_column->GetScalar(row);
            auto score_scalar_result = score_column->GetScalar(row);
            if (!actual_scalar_result.ok() || !score_scalar_result.ok()) {
                ReportError("ROCCurveNode: Failed to read ROC column value");
                return false;
            }

            auto actual_scalar = *actual_scalar_result;
            if (!actual_scalar || !actual_scalar->is_valid) {
                continue;
            }
            double score = 0.0;
            if (!scalar_to_double(*score_scalar_result, score)) {
                continue;
            }

            RocPointInput sample;
            sample.label = actual_scalar->ToString();
            sample.score = score;
            sample.positive = sample.label == positive_label;
            if (sample.positive) {
                ++positive_count;
            } else {
                ++negative_count;
            }
            samples.push_back(sample);
        }

        if (samples.empty()) {
            ReportError("ROCCurveNode: no non-null label/score pairs");
            return false;
        }
        if (positive_count == 0 || negative_count == 0) {
            ReportError("ROCCurveNode: ROC requires at least one positive and one negative sample");
            return false;
        }

        // The curve itself comes from ModelEvaluation, on the device (one
        // implementation for the node, the ROC panel and test results).
        std::vector<int> y_true;
        std::vector<double> y_scores;
        y_true.reserve(samples.size());
        y_scores.reserve(samples.size());
        for (const auto& sample : samples) {
            y_true.push_back(sample.positive ? 1 : 0);
            y_scores.push_back(sample.score);
        }
        const ROCCurveData roc = ModelEvaluation::ComputeROC(y_true, y_scores);
        if (!roc.success) {
            ReportError("ROCCurveNode: " + roc.error_message);
            return false;
        }

        struct RocPoint {
            double threshold = 0.0;
            double fpr = 0.0;
            double tpr = 0.0;
        };
        // One row per distinct threshold, high to low (the curve's leading
        // (0, 0) point at +infinity is not a threshold row).
        std::vector<RocPoint> points;
        for (size_t i = 1; i < roc.fpr.size(); ++i) {
            points.push_back({roc.thresholds[i], roc.fpr[i], roc.tpr[i]});
        }
        const double auc = roc.auc;

        arrow::DoubleBuilder threshold_builder;
        arrow::DoubleBuilder fpr_builder;
        arrow::DoubleBuilder tpr_builder;
        arrow::DoubleBuilder auc_builder;
        for (const auto& point : points) {
            if (!threshold_builder.Append(point.threshold).ok() ||
                !fpr_builder.Append(point.fpr).ok() ||
                !tpr_builder.Append(point.tpr).ok() ||
                !auc_builder.Append(auc).ok()) {
                ReportError("ROCCurveNode: Failed to append ROC point");
                return false;
            }
        }

        std::shared_ptr<arrow::Array> threshold_array;
        std::shared_ptr<arrow::Array> fpr_array;
        std::shared_ptr<arrow::Array> tpr_array;
        std::shared_ptr<arrow::Array> auc_array;
        if (!threshold_builder.Finish(&threshold_array).ok() ||
            !fpr_builder.Finish(&fpr_array).ok() ||
            !tpr_builder.Finish(&tpr_array).ok() ||
            !auc_builder.Finish(&auc_array).ok()) {
            ReportError("ROCCurveNode: Failed to build ROC table");
            return false;
        }

        auto output_table = arrow::Table::Make(
            arrow::schema({arrow::field("threshold", arrow::float64()),
                           arrow::field("fpr", arrow::float64()),
                           arrow::field("tpr", arrow::float64()),
                           arrow::field("auc", arrow::float64())}),
            {threshold_array, fpr_array, tpr_array, auc_array});
        const std::string output_dataset_name =
            "ds_roc_curve_" + std::to_string(node.id);
        registry.RegisterArrowTable(output_table, output_dataset_name);
        ctx.node_results[node.id] = output_dataset_name;
        return true;
    } catch (const std::exception& e) {
        ReportError("ROCCurveNode error: " + std::string(e.what()));
        return false;
    }
}

bool PipelineExecutor::ExecutePRCurve(const Node& node, ExecutionContext& ctx) {
    std::string input_dataset_name = GetInputDatasetName(node, ctx);
    if (input_dataset_name.empty()) {
        ReportError("PRCurveNode: No input dataset");
        return false;
    }

    const auto get_parameter = [&](std::initializer_list<const char*> names) {
        for (const char* name : names) {
            auto it = node.parameters.find(name);
            if (it != node.parameters.end() && !TrimString(it->second).empty()) {
                return TrimString(it->second);
            }
        }
        return std::string{};
    };

    const std::string actual_col = get_parameter(
        {"actual_col", "y_true_col", "truth_col", "target_col", "label_col"});
    const std::string score_col = get_parameter(
        {"score_col", "y_score_col", "probability_col", "prediction_score_col"});
    const std::string positive_label =
        get_parameter({"positive_label", "positive_class"}).empty()
            ? "1"
            : get_parameter({"positive_label", "positive_class"});
    if (actual_col.empty()) {
        ReportError("PRCurveNode: actual_col is required");
        return false;
    }
    if (score_col.empty()) {
        ReportError("PRCurveNode: score_col is required");
        return false;
    }

    try {
        auto& registry = DataRegistry::Instance();
        auto input_dataset = registry.GetArrowDataset(input_dataset_name);
        if (!input_dataset) {
            ReportError("PRCurveNode: Input dataset not found");
            return false;
        }

        auto input_table = input_dataset->GetArrowTable();
        if (!input_table || !input_table->schema()) {
            ReportError("PRCurveNode: Input table is null");
            return false;
        }

        const int actual_index = input_table->schema()->GetFieldIndex(actual_col);
        if (actual_index < 0) {
            ReportError("PRCurveNode: column '" + actual_col + "' not found");
            return false;
        }
        std::string schema_error;
        if (!RequireColumnKind(input_table, "PRCurveNode", score_col,
                               "numeric", IsNumericArrowType, schema_error)) {
            ReportError(schema_error);
            return false;
        }

        auto actual_column = input_table->column(actual_index);
        auto score_column = input_table->column(
            input_table->schema()->GetFieldIndex(score_col));
        if (!actual_column || !score_column) {
            ReportError("PRCurveNode: PR columns are missing");
            return false;
        }

        const auto scalar_to_double = [](const std::shared_ptr<arrow::Scalar>& scalar,
                                         double& value) {
            if (!scalar || !scalar->is_valid || !scalar->type) {
                return false;
            }
            switch (scalar->type->id()) {
                case arrow::Type::INT8:
                    value = std::static_pointer_cast<arrow::Int8Scalar>(scalar)->value;
                    return true;
                case arrow::Type::INT16:
                    value = std::static_pointer_cast<arrow::Int16Scalar>(scalar)->value;
                    return true;
                case arrow::Type::INT32:
                    value = std::static_pointer_cast<arrow::Int32Scalar>(scalar)->value;
                    return true;
                case arrow::Type::INT64:
                    value = static_cast<double>(
                        std::static_pointer_cast<arrow::Int64Scalar>(scalar)->value);
                    return true;
                case arrow::Type::UINT8:
                    value = std::static_pointer_cast<arrow::UInt8Scalar>(scalar)->value;
                    return true;
                case arrow::Type::UINT16:
                    value = std::static_pointer_cast<arrow::UInt16Scalar>(scalar)->value;
                    return true;
                case arrow::Type::UINT32:
                    value = std::static_pointer_cast<arrow::UInt32Scalar>(scalar)->value;
                    return true;
                case arrow::Type::UINT64:
                    value = static_cast<double>(
                        std::static_pointer_cast<arrow::UInt64Scalar>(scalar)->value);
                    return true;
                case arrow::Type::FLOAT:
                    value = std::static_pointer_cast<arrow::FloatScalar>(scalar)->value;
                    return true;
                case arrow::Type::DOUBLE:
                    value = std::static_pointer_cast<arrow::DoubleScalar>(scalar)->value;
                    return true;
                default:
                    return false;
            }
        };

        struct PRPointInput {
            std::string label;
            double score = 0.0;
            bool positive = false;
        };
        std::vector<PRPointInput> samples;
        int64_t positive_count = 0;
        int64_t negative_count = 0;
        for (int64_t row = 0; row < input_table->num_rows(); ++row) {
            auto actual_scalar_result = actual_column->GetScalar(row);
            auto score_scalar_result = score_column->GetScalar(row);
            if (!actual_scalar_result.ok() || !score_scalar_result.ok()) {
                ReportError("PRCurveNode: Failed to read PR column value");
                return false;
            }

            auto actual_scalar = *actual_scalar_result;
            if (!actual_scalar || !actual_scalar->is_valid) {
                continue;
            }
            double score = 0.0;
            if (!scalar_to_double(*score_scalar_result, score)) {
                continue;
            }

            PRPointInput sample;
            sample.label = actual_scalar->ToString();
            sample.score = score;
            sample.positive = sample.label == positive_label;
            if (sample.positive) {
                ++positive_count;
            } else {
                ++negative_count;
            }
            samples.push_back(sample);
        }

        if (samples.empty()) {
            ReportError("PRCurveNode: no non-null label/score pairs");
            return false;
        }
        if (positive_count == 0 || negative_count == 0) {
            ReportError("PRCurveNode: precision-recall requires at least one positive and one negative sample");
            return false;
        }

        // The curve itself comes from ModelEvaluation, on the device.
        std::vector<int> y_true;
        std::vector<double> y_scores;
        y_true.reserve(samples.size());
        y_scores.reserve(samples.size());
        for (const auto& sample : samples) {
            y_true.push_back(sample.positive ? 1 : 0);
            y_scores.push_back(sample.score);
        }
        const PRCurveData pr = ModelEvaluation::ComputePRCurve(y_true, y_scores);
        if (!pr.success) {
            ReportError("PRCurveNode: " + pr.error_message);
            return false;
        }

        struct PRPoint {
            double threshold = 0.0;
            double precision = 0.0;
            double recall = 0.0;
        };
        // One row per distinct threshold, high to low: ModelEvaluation reports
        // thresholds ascending with a closing (precision 1, recall 0) point.
        std::vector<PRPoint> points;
        for (size_t i = pr.thresholds.size(); i-- > 0;) {
            points.push_back({pr.thresholds[i], pr.precision[i], pr.recall[i]});
        }
        const double average_precision = pr.average_precision;

        arrow::DoubleBuilder threshold_builder;
        arrow::DoubleBuilder precision_builder;
        arrow::DoubleBuilder recall_builder;
        arrow::DoubleBuilder ap_builder;
        for (const auto& point : points) {
            if (!threshold_builder.Append(point.threshold).ok() ||
                !precision_builder.Append(point.precision).ok() ||
                !recall_builder.Append(point.recall).ok() ||
                !ap_builder.Append(average_precision).ok()) {
                ReportError("PRCurveNode: Failed to append PR point");
                return false;
            }
        }

        std::shared_ptr<arrow::Array> threshold_array;
        std::shared_ptr<arrow::Array> precision_array;
        std::shared_ptr<arrow::Array> recall_array;
        std::shared_ptr<arrow::Array> ap_array;
        if (!threshold_builder.Finish(&threshold_array).ok() ||
            !precision_builder.Finish(&precision_array).ok() ||
            !recall_builder.Finish(&recall_array).ok() ||
            !ap_builder.Finish(&ap_array).ok()) {
            ReportError("PRCurveNode: Failed to build PR table");
            return false;
        }

        auto output_table = arrow::Table::Make(
            arrow::schema({arrow::field("threshold", arrow::float64()),
                           arrow::field("precision", arrow::float64()),
                           arrow::field("recall", arrow::float64()),
                           arrow::field("average_precision", arrow::float64())}),
            {threshold_array, precision_array, recall_array, ap_array});
        const std::string output_dataset_name =
            "ds_pr_curve_" + std::to_string(node.id);
        registry.RegisterArrowTable(output_table, output_dataset_name);
        ctx.node_results[node.id] = output_dataset_name;
        return true;
    } catch (const std::exception& e) {
        ReportError("PRCurveNode error: " + std::string(e.what()));
        return false;
    }
}

bool PipelineExecutor::ExecuteDataValidator(const Node& node, ExecutionContext& ctx) {
    std::string input_dataset_name = GetInputDatasetName(node, ctx);
    if (input_dataset_name.empty()) {
        ReportError("DataValidator: No input dataset");
        return false;
    }

    for (const char* unsupported_param : {"column_types", "value_ranges", "regex_patterns"}) {
        auto it = node.parameters.find(unsupported_param);
        if (it != node.parameters.end() && !TrimString(it->second).empty()) {
            ReportError("DataValidator: parameter '" + std::string(unsupported_param) +
                        "' is not supported by PipelineExecutor yet");
            return false;
        }
    }

    try {
        auto& registry = DataRegistry::Instance();
        auto input_dataset = registry.GetArrowDataset(input_dataset_name);
        if (!input_dataset) {
            ReportError("DataValidator: Input dataset not found");
            return false;
        }

        auto input_table = input_dataset->GetArrowTable();
        if (!input_table || !input_table->schema()) {
            ReportError("DataValidator: Input table is null");
            return false;
        }

        struct ValidationIssue {
            std::string rule;
            std::string column;
            int64_t row_index = -1;
            std::string message;
        };
        std::vector<ValidationIssue> issues;

        const auto parse_columns = [&](const char* parameter_name) {
            std::vector<std::string> columns;
            auto it = node.parameters.find(parameter_name);
            if (it != node.parameters.end() && !TrimString(it->second).empty()) {
                ParseCommaList(it->second, columns);
            }
            return columns;
        };

        const auto required_columns = parse_columns("required_columns");
        for (const auto& column : required_columns) {
            if (input_table->schema()->GetFieldIndex(column) < 0) {
                issues.push_back({"required_column", column, -1,
                                  "required column '" + column + "' is missing"});
            }
        }

        const auto not_null_columns = parse_columns("not_null_columns");
        for (const auto& column : not_null_columns) {
            const int column_index = input_table->schema()->GetFieldIndex(column);
            if (column_index < 0) {
                issues.push_back({"not_null", column, -1,
                                  "not-null column '" + column + "' is missing"});
                continue;
            }
            auto chunked = input_table->column(column_index);
            if (!chunked) {
                issues.push_back({"not_null", column, -1,
                                  "not-null column '" + column + "' is unavailable"});
                continue;
            }
            for (int64_t row = 0; row < input_table->num_rows(); ++row) {
                auto scalar_result = chunked->GetScalar(row);
                if (!scalar_result.ok() || !*scalar_result ||
                    !(*scalar_result)->is_valid) {
                    issues.push_back({"not_null", column, row,
                                      "column '" + column + "' contains null"});
                }
            }
        }

        const auto unique_columns = parse_columns("unique_columns");
        for (const auto& column : unique_columns) {
            const int column_index = input_table->schema()->GetFieldIndex(column);
            if (column_index < 0) {
                issues.push_back({"unique", column, -1,
                                  "unique column '" + column + "' is missing"});
                continue;
            }
            auto chunked = input_table->column(column_index);
            if (!chunked) {
                issues.push_back({"unique", column, -1,
                                  "unique column '" + column + "' is unavailable"});
                continue;
            }
            std::map<std::string, int64_t> first_seen_row_by_value;
            for (int64_t row = 0; row < input_table->num_rows(); ++row) {
                auto scalar_result = chunked->GetScalar(row);
                if (!scalar_result.ok() || !*scalar_result ||
                    !(*scalar_result)->is_valid) {
                    continue;
                }
                const std::string value = (*scalar_result)->ToString();
                auto [it, inserted] = first_seen_row_by_value.emplace(value, row);
                if (!inserted) {
                    issues.push_back({"unique", column, row,
                                      "column '" + column + "' duplicates row " +
                                          std::to_string(it->second)});
                }
            }
        }

        arrow::StringBuilder rule_builder;
        arrow::StringBuilder column_builder;
        arrow::Int64Builder row_index_builder;
        arrow::StringBuilder message_builder;
        for (const auto& issue : issues) {
            if (!rule_builder.Append(issue.rule).ok() ||
                !column_builder.Append(issue.column).ok() ||
                !row_index_builder.Append(issue.row_index).ok() ||
                !message_builder.Append(issue.message).ok()) {
                ReportError("DataValidator: Failed to append validation issue");
                return false;
            }
        }

        std::shared_ptr<arrow::Array> rule_array;
        std::shared_ptr<arrow::Array> column_array;
        std::shared_ptr<arrow::Array> row_index_array;
        std::shared_ptr<arrow::Array> message_array;
        if (!rule_builder.Finish(&rule_array).ok() ||
            !column_builder.Finish(&column_array).ok() ||
            !row_index_builder.Finish(&row_index_array).ok() ||
            !message_builder.Finish(&message_array).ok()) {
            ReportError("DataValidator: Failed to build issue table");
            return false;
        }

        auto output_table = arrow::Table::Make(
            arrow::schema({arrow::field("rule", arrow::utf8()),
                           arrow::field("column", arrow::utf8()),
                           arrow::field("row_index", arrow::int64()),
                           arrow::field("message", arrow::utf8())}),
            {rule_array, column_array, row_index_array, message_array});
        const std::string output_dataset_name =
            "ds_datavalidator_" + std::to_string(node.id);
        registry.RegisterArrowTable(output_table, output_dataset_name);
        ctx.node_results[node.id] = output_dataset_name;
        return true;
    } catch (const std::exception& e) {
        ReportError("DataValidator error: " + std::string(e.what()));
        return false;
    }
}

bool PipelineExecutor::ExecuteSampleRows(const Node& node, ExecutionContext& ctx) {
    std::string input_dataset_name = GetInputDatasetName(node, ctx);
    if (input_dataset_name.empty()) {
        ReportError("SampleRows: No input dataset");
        return false;
    }

    int64_t count = 100;
    auto count_it = node.parameters.find("count");
    auto n_it = node.parameters.find("n");
    const std::string count_value =
        (count_it != node.parameters.end() && !TrimString(count_it->second).empty())
            ? TrimString(count_it->second)
            : ((n_it != node.parameters.end()) ? TrimString(n_it->second) : "");
    if (!count_value.empty()) {
        try {
            size_t parsed = 0;
            count = std::stoll(count_value, &parsed);
            if (parsed != count_value.size()) {
                ReportError("SampleRows: count must be an integer >= 0");
                return false;
            }
        } catch (...) {
            ReportError("SampleRows: count must be an integer >= 0");
            return false;
        }
    }
    if (count < 0) {
        ReportError("SampleRows: count must be an integer >= 0");
        return false;
    }

    auto random_state_it = node.parameters.find("random_state");
    if (random_state_it != node.parameters.end() &&
        !TrimString(random_state_it->second).empty()) {
        spdlog::warn("SampleRows: random_state is accepted for UI compatibility but deterministic head sampling is used");
    }

    try {
        auto& registry = DataRegistry::Instance();
        auto input_dataset = registry.GetArrowDataset(input_dataset_name);
        if (!input_dataset) {
            ReportError("SampleRows: Input dataset not found");
            return false;
        }

        auto input_table = input_dataset->GetArrowTable();
        if (!input_table) {
            ReportError("SampleRows: Input table is null");
            return false;
        }

        const int64_t sample_count = std::min<int64_t>(count, input_table->num_rows());
        auto output_table = input_table->Slice(0, sample_count);
        const std::string output_dataset_name =
            "ds_samplerows_" + std::to_string(node.id);
        registry.RegisterArrowTable(output_table, output_dataset_name);
        ctx.node_results[node.id] = output_dataset_name;
        return true;
    } catch (const std::exception& e) {
        ReportError("SampleRows error: " + std::string(e.what()));
        return false;
    }
}

bool PipelineExecutor::ExecuteValueCounts(const Node& node, ExecutionContext& ctx) {
    std::string input_dataset_name = GetInputDatasetName(node, ctx);
    if (input_dataset_name.empty()) {
        ReportError("ValueCounts: No input dataset");
        return false;
    }

    auto column_it = node.parameters.find("column");
    if (column_it == node.parameters.end() || TrimString(column_it->second).empty()) {
        ReportError("ValueCounts: column is required");
        return false;
    }
    const std::string column = TrimString(column_it->second);

    try {
        auto input_table = InputSchemaTable(input_dataset_name);
        if (!input_table) {
            ReportError("ValueCounts: Input dataset not found");
            return false;
        }
        std::string schema_error;
        if (!RequireColumnExists(input_table, "ValueCounts", column,
                                 "input", schema_error)) {
            ReportError(schema_error);
            return false;
        }

        const std::string temp_table = "temp_valuecounts_" + std::to_string(node.id);
        const std::string output_dataset_name =
            "ds_valuecounts_" + std::to_string(node.id);

        const std::string quoted_column = QuoteSqlIdentifier(column);
        const std::string sql =
            "SELECT " + quoted_column + " AS value, COUNT(*) AS count FROM " +
            temp_table + " GROUP BY " + quoted_column +
            " ORDER BY count DESC, value ASC";
        if (!RunStepSql(node, ctx, {{temp_table, input_dataset_name}}, sql, output_dataset_name, false, "ValueCounts: ")) {
            return false;
        }
        ctx.node_results[node.id] = output_dataset_name;
        return true;
    } catch (const std::exception& e) {
        ReportError("ValueCounts error: " + std::string(e.what()));
        return false;
    }
}

bool PipelineExecutor::ExecuteDescribeStats(const Node& node, ExecutionContext& ctx) {
    std::string input_dataset_name = GetInputDatasetName(node, ctx);
    if (input_dataset_name.empty()) {
        ReportError("DescribeStats: No input dataset");
        return false;
    }

    try {
        auto& registry = DataRegistry::Instance();
        auto input_dataset = registry.GetArrowDataset(input_dataset_name);
        if (!input_dataset) {
            ReportError("DescribeStats: Input dataset not found");
            return false;
        }

        auto input_table = input_dataset->GetArrowTable();
        if (!input_table || !input_table->schema()) {
            ReportError("DescribeStats: Input table is null");
            return false;
        }

        const auto scalar_to_double = [](const std::shared_ptr<arrow::Scalar>& scalar,
                                         double& value) {
            if (!scalar || !scalar->is_valid || !scalar->type) {
                return false;
            }
            switch (scalar->type->id()) {
                case arrow::Type::INT8:
                    value = std::static_pointer_cast<arrow::Int8Scalar>(scalar)->value;
                    return true;
                case arrow::Type::INT16:
                    value = std::static_pointer_cast<arrow::Int16Scalar>(scalar)->value;
                    return true;
                case arrow::Type::INT32:
                    value = std::static_pointer_cast<arrow::Int32Scalar>(scalar)->value;
                    return true;
                case arrow::Type::INT64:
                    value = static_cast<double>(
                        std::static_pointer_cast<arrow::Int64Scalar>(scalar)->value);
                    return true;
                case arrow::Type::UINT8:
                    value = std::static_pointer_cast<arrow::UInt8Scalar>(scalar)->value;
                    return true;
                case arrow::Type::UINT16:
                    value = std::static_pointer_cast<arrow::UInt16Scalar>(scalar)->value;
                    return true;
                case arrow::Type::UINT32:
                    value = std::static_pointer_cast<arrow::UInt32Scalar>(scalar)->value;
                    return true;
                case arrow::Type::UINT64:
                    value = static_cast<double>(
                        std::static_pointer_cast<arrow::UInt64Scalar>(scalar)->value);
                    return true;
                case arrow::Type::FLOAT:
                    value = std::static_pointer_cast<arrow::FloatScalar>(scalar)->value;
                    return true;
                case arrow::Type::DOUBLE:
                    value = std::static_pointer_cast<arrow::DoubleScalar>(scalar)->value;
                    return true;
                default:
                    return false;
            }
        };

        arrow::StringBuilder column_builder;
        arrow::Int64Builder count_builder;
        arrow::DoubleBuilder mean_builder;
        arrow::DoubleBuilder min_builder;
        arrow::DoubleBuilder max_builder;

        for (int column_index = 0; column_index < input_table->num_columns(); ++column_index) {
            const auto field = input_table->schema()->field(column_index);
            if (!field || !field->type() || !IsNumericArrowType(field->type())) {
                continue;
            }

            auto column = input_table->column(column_index);
            if (!column) {
                continue;
            }

            int64_t count = 0;
            double sum = 0.0;
            double min_value = 0.0;
            double max_value = 0.0;
            bool have_value = false;
            for (int64_t row = 0; row < input_table->num_rows(); ++row) {
                auto scalar_result = column->GetScalar(row);
                if (!scalar_result.ok()) {
                    ReportError("DescribeStats: Failed to read numeric value");
                    return false;
                }
                double value = 0.0;
                if (!scalar_to_double(*scalar_result, value)) {
                    continue;
                }
                if (!have_value) {
                    min_value = value;
                    max_value = value;
                    have_value = true;
                } else {
                    min_value = std::min(min_value, value);
                    max_value = std::max(max_value, value);
                }
                sum += value;
                ++count;
            }

            if (!have_value) {
                continue;
            }

            if (!column_builder.Append(field->name()).ok() ||
                !count_builder.Append(count).ok() ||
                !mean_builder.Append(sum / static_cast<double>(count)).ok() ||
                !min_builder.Append(min_value).ok() ||
                !max_builder.Append(max_value).ok()) {
                ReportError("DescribeStats: Failed to append summary row");
                return false;
            }
        }

        std::shared_ptr<arrow::Array> column_array;
        std::shared_ptr<arrow::Array> count_array;
        std::shared_ptr<arrow::Array> mean_array;
        std::shared_ptr<arrow::Array> min_array;
        std::shared_ptr<arrow::Array> max_array;
        if (!column_builder.Finish(&column_array).ok() ||
            !count_builder.Finish(&count_array).ok() ||
            !mean_builder.Finish(&mean_array).ok() ||
            !min_builder.Finish(&min_array).ok() ||
            !max_builder.Finish(&max_array).ok()) {
            ReportError("DescribeStats: Failed to build summary table");
            return false;
        }

        auto output_table = arrow::Table::Make(
            arrow::schema({arrow::field("column", arrow::utf8()),
                           arrow::field("count", arrow::int64()),
                           arrow::field("mean", arrow::float64()),
                           arrow::field("min", arrow::float64()),
                           arrow::field("max", arrow::float64())}),
            {column_array, count_array, mean_array, min_array, max_array});
        const std::string output_dataset_name =
            "ds_describestats_" + std::to_string(node.id);
        registry.RegisterArrowTable(output_table, output_dataset_name);
        ctx.node_results[node.id] = output_dataset_name;
        return true;
    } catch (const std::exception& e) {
        ReportError("DescribeStats error: " + std::string(e.what()));
        return false;
    }
}

bool PipelineExecutor::ExecuteCorrelationMatrix(const Node& node, ExecutionContext& ctx) {
    std::string input_dataset_name = GetInputDatasetName(node, ctx);
    if (input_dataset_name.empty()) {
        ReportError("CorrelationMatrix: No input dataset");
        return false;
    }

    std::string method = "pearson";
    auto method_it = node.parameters.find("method");
    if (method_it != node.parameters.end() && !TrimString(method_it->second).empty()) {
        method = ToLowerAscii(TrimString(method_it->second));
    }
    if (method != "pearson") {
        ReportError("CorrelationMatrix: only pearson correlation is supported by PipelineExecutor");
        return false;
    }

    try {
        auto& registry = DataRegistry::Instance();
        auto input_dataset = registry.GetArrowDataset(input_dataset_name);
        if (!input_dataset) {
            ReportError("CorrelationMatrix: Input dataset not found");
            return false;
        }

        auto input_table = input_dataset->GetArrowTable();
        if (!input_table || !input_table->schema()) {
            ReportError("CorrelationMatrix: Input table is null");
            return false;
        }

        const auto scalar_to_double = [](const std::shared_ptr<arrow::Scalar>& scalar,
                                         double& value) {
            if (!scalar || !scalar->is_valid || !scalar->type) {
                return false;
            }
            switch (scalar->type->id()) {
                case arrow::Type::INT8:
                    value = std::static_pointer_cast<arrow::Int8Scalar>(scalar)->value;
                    return true;
                case arrow::Type::INT16:
                    value = std::static_pointer_cast<arrow::Int16Scalar>(scalar)->value;
                    return true;
                case arrow::Type::INT32:
                    value = std::static_pointer_cast<arrow::Int32Scalar>(scalar)->value;
                    return true;
                case arrow::Type::INT64:
                    value = static_cast<double>(
                        std::static_pointer_cast<arrow::Int64Scalar>(scalar)->value);
                    return true;
                case arrow::Type::UINT8:
                    value = std::static_pointer_cast<arrow::UInt8Scalar>(scalar)->value;
                    return true;
                case arrow::Type::UINT16:
                    value = std::static_pointer_cast<arrow::UInt16Scalar>(scalar)->value;
                    return true;
                case arrow::Type::UINT32:
                    value = std::static_pointer_cast<arrow::UInt32Scalar>(scalar)->value;
                    return true;
                case arrow::Type::UINT64:
                    value = static_cast<double>(
                        std::static_pointer_cast<arrow::UInt64Scalar>(scalar)->value);
                    return true;
                case arrow::Type::FLOAT:
                    value = std::static_pointer_cast<arrow::FloatScalar>(scalar)->value;
                    return true;
                case arrow::Type::DOUBLE:
                    value = std::static_pointer_cast<arrow::DoubleScalar>(scalar)->value;
                    return true;
                default:
                    return false;
            }
        };

        struct NumericColumnValues {
            std::string name;
            std::vector<double> values;
        };
        std::vector<NumericColumnValues> numeric_columns;
        for (int column_index = 0; column_index < input_table->num_columns(); ++column_index) {
            const auto field = input_table->schema()->field(column_index);
            if (!field || !field->type() || !IsNumericArrowType(field->type())) {
                continue;
            }
            auto column = input_table->column(column_index);
            if (!column) {
                continue;
            }

            NumericColumnValues numeric_column;
            numeric_column.name = field->name();
            numeric_column.values.resize(static_cast<size_t>(input_table->num_rows()),
                                         std::numeric_limits<double>::quiet_NaN());
            for (int64_t row = 0; row < input_table->num_rows(); ++row) {
                auto scalar_result = column->GetScalar(row);
                if (!scalar_result.ok()) {
                    ReportError("CorrelationMatrix: Failed to read numeric value");
                    return false;
                }
                double value = 0.0;
                if (scalar_to_double(*scalar_result, value)) {
                    numeric_column.values[static_cast<size_t>(row)] = value;
                }
            }
            numeric_columns.push_back(std::move(numeric_column));
        }

        if (numeric_columns.empty()) {
            ReportError("CorrelationMatrix: no numeric columns available");
            return false;
        }

        const auto compute_correlation =
            [](const std::vector<double>& x, const std::vector<double>& y) {
                int64_t count = 0;
                double sum_x = 0.0;
                double sum_y = 0.0;
                for (size_t i = 0; i < x.size() && i < y.size(); ++i) {
                    if (std::isnan(x[i]) || std::isnan(y[i])) {
                        continue;
                    }
                    sum_x += x[i];
                    sum_y += y[i];
                    ++count;
                }
                if (count < 2) {
                    return std::numeric_limits<double>::quiet_NaN();
                }

                const double mean_x = sum_x / static_cast<double>(count);
                const double mean_y = sum_y / static_cast<double>(count);
                double numerator = 0.0;
                double sum_x2 = 0.0;
                double sum_y2 = 0.0;
                for (size_t i = 0; i < x.size() && i < y.size(); ++i) {
                    if (std::isnan(x[i]) || std::isnan(y[i])) {
                        continue;
                    }
                    const double dx = x[i] - mean_x;
                    const double dy = y[i] - mean_y;
                    numerator += dx * dy;
                    sum_x2 += dx * dx;
                    sum_y2 += dy * dy;
                }
                const double denominator = std::sqrt(sum_x2 * sum_y2);
                if (denominator <= 0.0) {
                    return std::numeric_limits<double>::quiet_NaN();
                }
                return numerator / denominator;
            };

        arrow::StringBuilder column_x_builder;
        arrow::StringBuilder column_y_builder;
        arrow::DoubleBuilder correlation_builder;
        for (const auto& left : numeric_columns) {
            for (const auto& right : numeric_columns) {
                const double correlation =
                    compute_correlation(left.values, right.values);
                if (!column_x_builder.Append(left.name).ok() ||
                    !column_y_builder.Append(right.name).ok()) {
                    ReportError("CorrelationMatrix: Failed to append correlation labels");
                    return false;
                }
                if (std::isnan(correlation)) {
                    if (!correlation_builder.AppendNull().ok()) {
                        ReportError("CorrelationMatrix: Failed to append null correlation");
                        return false;
                    }
                } else if (!correlation_builder.Append(correlation).ok()) {
                    ReportError("CorrelationMatrix: Failed to append correlation");
                    return false;
                }
            }
        }

        std::shared_ptr<arrow::Array> column_x_array;
        std::shared_ptr<arrow::Array> column_y_array;
        std::shared_ptr<arrow::Array> correlation_array;
        if (!column_x_builder.Finish(&column_x_array).ok() ||
            !column_y_builder.Finish(&column_y_array).ok() ||
            !correlation_builder.Finish(&correlation_array).ok()) {
            ReportError("CorrelationMatrix: Failed to build correlation table");
            return false;
        }

        auto output_table = arrow::Table::Make(
            arrow::schema({arrow::field("column_x", arrow::utf8()),
                           arrow::field("column_y", arrow::utf8()),
                           arrow::field("correlation", arrow::float64())}),
            {column_x_array, column_y_array, correlation_array});
        const std::string output_dataset_name =
            "ds_correlationmatrix_" + std::to_string(node.id);
        registry.RegisterArrowTable(output_table, output_dataset_name);
        ctx.node_results[node.id] = output_dataset_name;
        return true;
    } catch (const std::exception& e) {
        ReportError("CorrelationMatrix error: " + std::string(e.what()));
        return false;
    }
}

bool PipelineExecutor::ExecuteRenameColumns(const Node& node, ExecutionContext& ctx) {
    std::string input_dataset_name = GetInputDatasetName(node, ctx);
    if (input_dataset_name.empty()) {
        ReportMissingInput("RenameColumns");
        return false;
    }

    const auto rename_map = ParseRenameMapping(node.parameters);
    if (rename_map.empty()) {
        ReportError("RenameColumns: mapping must contain old_name:new_name pairs");
        return false;
    }

    std::string output_dataset_name = "ds_renamed_" + std::to_string(node.id);
    spdlog::info("[Pipeline] Renaming columns in '{}'", input_dataset_name);

    try {
        auto& registry = DataRegistry::Instance();
        auto input_dataset = registry.GetArrowDataset(input_dataset_name);
        if (!input_dataset) {
            ReportError("RenameColumns: Input dataset not found");
            return false;
        }
        auto input_table = input_dataset->GetArrowTable();
        std::vector<std::shared_ptr<arrow::Field>> fields;
        fields.reserve(input_table->num_columns());
        std::set<std::string> output_names;
        std::set<std::string> matched_input_names;
        for (int i = 0; i < input_table->num_columns(); ++i) {
            const auto field = input_table->schema()->field(i);
            auto rename_it = rename_map.find(field->name());
            const std::string output_name =
                rename_it == rename_map.end() ? field->name() : rename_it->second;
            if (!output_names.insert(output_name).second) {
                ReportError("RenameColumns: duplicate output column name '" +
                            output_name + "'");
                return false;
            }
            if (rename_it != rename_map.end()) {
                matched_input_names.insert(field->name());
            }
            fields.push_back(rename_it == rename_map.end()
                                 ? field
                                 : field->WithName(output_name));
        }
        if (matched_input_names.size() != rename_map.size()) {
            for (const auto& [old_name, _] : rename_map) {
                if (matched_input_names.find(old_name) == matched_input_names.end()) {
                    ReportError("RenameColumns: input column '" + old_name +
                                "' does not exist");
                    return false;
                }
            }
        }
        auto renamed_table = arrow::Table::Make(
            arrow::schema(fields), input_table->columns(), input_table->num_rows());
        registry.RegisterArrowTable(renamed_table, output_dataset_name);
        ctx.node_results[node.id] = output_dataset_name;
        return true;
    } catch (const std::exception& e) {
        ReportError("RenameColumns error: " + std::string(e.what()));
        return false;
    }
}

bool PipelineExecutor::ExecuteCellExtractor(const Node& node, ExecutionContext& ctx) {
    std::string input_dataset_name = GetInputDatasetName(node, ctx);
    if (input_dataset_name.empty()) {
        ReportError("CellExtractor: No input dataset");
        return false;
    }

    const auto column_it = node.parameters.find("column");
    const std::string column =
        (column_it != node.parameters.end()) ? column_it->second : "";
    if (column.empty()) {
        ReportError("CellExtractor: column is required");
        return false;
    }

    const auto row_it = node.parameters.find("row");
    const int row =
        (row_it != node.parameters.end() && !row_it->second.empty())
            ? std::stoi(row_it->second)
            : 0;

    std::string output_dataset_name = "ds_cell_" + std::to_string(node.id);
    spdlog::info("[Pipeline] CellExtractor row={} column='{}' from '{}'",
                 row, column, input_dataset_name);

    try {
        auto input_table = InputSchemaTable(input_dataset_name);
        if (!input_table || !input_table->schema()) {
            ReportError("CellExtractor: Input table is null");
            return false;
        }
        if (input_table->schema()->GetFieldIndex(column) < 0) {
            ReportError("CellExtractor: column '" + column + "' not found");
            return false;
        }
        if (row >= DatasetRows(input_dataset_name)) {
            ReportError("CellExtractor: row index out of range");
            return false;
        }

        const std::string temp_table = "temp_" + std::to_string(node.id);

        const std::string sql =
            "SELECT " + QuoteSqlIdentifier(column) + " AS value FROM " +
            temp_table + " LIMIT 1 OFFSET " + std::to_string(row);
        if (!RunStepSql(node, ctx, {{temp_table, input_dataset_name}}, sql, output_dataset_name, false,
                        "CellExtractor: ")) {
            return false;
        }
        if (DatasetRows(output_dataset_name) != 1) {
            ReportError("CellExtractor: Query failed");
            return false;
        }
        ctx.node_results[node.id] = output_dataset_name;
        return true;
    } catch (const std::exception& e) {
        ReportError("CellExtractor error: " + std::string(e.what()));
        return false;
    }
}

bool PipelineExecutor::ExecuteCellUpdater(const Node& node, ExecutionContext& ctx) {
    std::string input_dataset_name = GetInputDatasetName(node, ctx);
    if (input_dataset_name.empty()) {
        ReportError("CellUpdater: No input dataset");
        return false;
    }

    const auto column_it = node.parameters.find("column");
    const std::string column =
        (column_it != node.parameters.end()) ? column_it->second : "";
    if (column.empty()) {
        ReportError("CellUpdater: column is required");
        return false;
    }

    const auto value_it = node.parameters.find("value");
    const std::string value =
        (value_it != node.parameters.end()) ? value_it->second : "";
    if (value.empty()) {
        ReportError("CellUpdater: value is required");
        return false;
    }

    const auto row_it = node.parameters.find("row");
    const int row =
        (row_it != node.parameters.end() && !row_it->second.empty())
            ? std::stoi(row_it->second)
            : 0;
    if (row < 0) {
        ReportError("CellUpdater: row must be >= 0");
        return false;
    }

    std::string output_dataset_name = "ds_cell_update_" + std::to_string(node.id);
    spdlog::info("[Pipeline] CellUpdater row={} column='{}' from '{}'",
                 row, column, input_dataset_name);

    try {
        auto input_table = InputSchemaTable(input_dataset_name);
        if (!input_table || !input_table->schema()) {
            ReportError("CellUpdater: Input table is null");
            return false;
        }
        const int column_index = input_table->schema()->GetFieldIndex(column);
        if (column_index < 0) {
            ReportError("CellUpdater: column '" + column + "' not found");
            return false;
        }
        if (row >= DatasetRows(input_dataset_name)) {
            ReportError("CellUpdater: row index out of range");
            return false;
        }

        std::string update_value_expression;
        std::string value_error;
        if (!BuildFillMissingConstantExpression(
                input_table->schema()->field(column_index), value,
                update_value_expression, value_error)) {
            ReportError("CellUpdater: unsupported value for column '" + column + "'");
            return false;
        }

        const std::string temp_table = "temp_" + std::to_string(node.id);

        std::vector<std::string> select_exprs;
        select_exprs.reserve(input_table->num_columns());
        for (int i = 0; i < input_table->num_columns(); ++i) {
            const auto field = input_table->schema()->field(i);
            const std::string quoted_column = QuoteSqlIdentifier(field->name());
            if (field->name() == column) {
                select_exprs.push_back(
                    "CASE WHEN row_number() OVER () - 1 = " +
                    std::to_string(row) + " THEN " + update_value_expression +
                    " ELSE " + quoted_column + " END AS " + quoted_column);
            } else {
                select_exprs.push_back(quoted_column);
            }
        }

        std::string sql = "SELECT ";
        for (size_t i = 0; i < select_exprs.size(); ++i) {
            if (i > 0) {
                sql += ", ";
            }
            sql += select_exprs[i];
        }
        sql += " FROM " + temp_table;

        if (!RunStepSql(node, ctx, {{temp_table, input_dataset_name}}, sql, output_dataset_name, false,
                        "CellUpdater: ")) {
            return false;
        }
        ctx.node_results[node.id] = output_dataset_name;
        return true;
    } catch (const std::exception& e) {
        ReportError("CellUpdater error: " + std::string(e.what()));
        return false;
    }
}

bool PipelineExecutor::ExecuteRowAppender(const Node& node, ExecutionContext& ctx) {
    const auto input_dataset_names = GetInputDatasetNames(node, ctx, 2);
    if (input_dataset_names.empty()) {
        return false;
    }

    const std::string& top_dataset_name = input_dataset_names[0];
    const std::string& bottom_dataset_name = input_dataset_names[1];
    std::string output_dataset_name = "ds_row_append_" + std::to_string(node.id);

    spdlog::info("[Pipeline] RowAppender appending '{}' and '{}'",
                 top_dataset_name, bottom_dataset_name);

    try {
        auto top_table = InputSchemaTable(top_dataset_name);
        auto bottom_table = InputSchemaTable(bottom_dataset_name);
        if (!top_table || !bottom_table || !top_table->schema() ||
            !bottom_table->schema()) {
            ReportError("RowAppender: Input table is null");
            return false;
        }
        if (top_table->num_columns() != bottom_table->num_columns()) {
            ReportError("RowAppender: input schemas must have the same column count");
            return false;
        }
        if (top_table->num_columns() == 0) {
            ReportError("RowAppender: input tables must have at least one column");
            return false;
        }

        std::vector<std::string> output_columns;
        output_columns.reserve(top_table->num_columns());
        for (int i = 0; i < top_table->num_columns(); ++i) {
            const auto top_field = top_table->schema()->field(i);
            const auto bottom_field = bottom_table->schema()->field(i);
            if (top_field->name() != bottom_field->name()) {
                ReportError("RowAppender: input column names differ at index " +
                            std::to_string(i));
                return false;
            }
            if (!top_field->type()->Equals(*bottom_field->type())) {
                ReportError("RowAppender: input column type differs for '" +
                            top_field->name() + "'");
                return false;
            }
            output_columns.push_back(top_field->name());
        }

        const std::string top_table_name = "temp_top_" + std::to_string(node.id);
        const std::string bottom_table_name =
            "temp_bottom_" + std::to_string(node.id);

        const std::string selected_columns = JoinQuotedColumns(output_columns);
        const std::string sql = "SELECT " + selected_columns + " FROM " +
                                top_table_name + " UNION ALL SELECT " +
                                selected_columns + " FROM " +
                                bottom_table_name;
        if (!RunStepSql(node, ctx, {{top_table_name, top_dataset_name}, {bottom_table_name, bottom_dataset_name}}, sql,
                        output_dataset_name, false, "RowAppender: ")) {
            return false;
        }
        ctx.node_results[node.id] = output_dataset_name;
        return true;
    } catch (const std::exception& e) {
        ReportError("RowAppender error: " + std::string(e.what()));
        return false;
    }
}

bool PipelineExecutor::ExecuteColumnAppender(const Node& node, ExecutionContext& ctx) {
    const auto input_dataset_names = GetInputDatasetNames(node, ctx, 2);
    if (input_dataset_names.empty()) {
        return false;
    }

    const std::string& left_dataset_name = input_dataset_names[0];
    const std::string& right_dataset_name = input_dataset_names[1];
    const auto suffix_it = node.parameters.find("suffix");
    const std::string suffix =
        (suffix_it != node.parameters.end() && !suffix_it->second.empty())
            ? suffix_it->second
            : "_right";
    std::string output_dataset_name =
        "ds_column_append_" + std::to_string(node.id);

    spdlog::info("[Pipeline] ColumnAppender appending '{}' and '{}'",
                 left_dataset_name, right_dataset_name);

    try {
        auto& registry = DataRegistry::Instance();
        auto left_dataset = registry.GetArrowDataset(left_dataset_name);
        auto right_dataset = registry.GetArrowDataset(right_dataset_name);
        if (!left_dataset || !right_dataset) {
            ReportError("ColumnAppender: Input datasets not found");
            return false;
        }

        auto left_table = left_dataset->GetArrowTable();
        auto right_table = right_dataset->GetArrowTable();
        if (!left_table || !right_table || !left_table->schema() ||
            !right_table->schema()) {
            ReportError("ColumnAppender: Input table is null");
            return false;
        }
        if (left_table->num_rows() != right_table->num_rows()) {
            ReportError("ColumnAppender: input row counts must match");
            return false;
        }

        std::vector<std::shared_ptr<arrow::Field>> fields;
        std::vector<std::shared_ptr<arrow::ChunkedArray>> columns;
        fields.reserve(left_table->num_columns() + right_table->num_columns());
        columns.reserve(left_table->num_columns() + right_table->num_columns());

        std::set<std::string> output_names;
        for (int i = 0; i < left_table->num_columns(); ++i) {
            const auto field = left_table->schema()->field(i);
            if (!output_names.insert(field->name()).second) {
                ReportError("ColumnAppender: duplicate left column name '" +
                            field->name() + "'");
                return false;
            }
            fields.push_back(field);
            columns.push_back(left_table->column(i));
        }

        for (int i = 0; i < right_table->num_columns(); ++i) {
            const auto field = right_table->schema()->field(i);
            std::string output_name = field->name();
            if (output_names.find(output_name) != output_names.end()) {
                output_name += suffix;
            }
            if (!output_names.insert(output_name).second) {
                ReportError("ColumnAppender: duplicate output column name '" +
                            output_name + "'");
                return false;
            }
            fields.push_back(output_name == field->name()
                                 ? field
                                 : field->WithName(output_name));
            columns.push_back(right_table->column(i));
        }

        auto output_table = arrow::Table::Make(
            arrow::schema(fields), columns, left_table->num_rows());
        registry.RegisterArrowTable(output_table, output_dataset_name);
        ctx.node_results[node.id] = output_dataset_name;
        return true;
    } catch (const std::exception& e) {
        ReportError("ColumnAppender error: " + std::string(e.what()));
        return false;
    }
}

bool PipelineExecutor::ExecuteUnpivot(const Node& node, ExecutionContext& ctx) {
    std::string input_dataset_name = GetInputDatasetName(node, ctx);
    if (input_dataset_name.empty()) {
        ReportError("Unpivot: No input dataset");
        return false;
    }

    const auto value_name_it = node.parameters.find("value_name");
    const std::string value_name =
        (value_name_it != node.parameters.end() && !value_name_it->second.empty())
            ? TrimString(value_name_it->second)
            : "value";
    const auto variable_name_it = node.parameters.find("variable_name");
    const std::string variable_name =
        (variable_name_it != node.parameters.end() &&
         !variable_name_it->second.empty())
            ? TrimString(variable_name_it->second)
            : "variable";
    if (value_name.empty() || variable_name.empty()) {
        ReportError("Unpivot: value_name and variable_name are required");
        return false;
    }
    if (value_name == variable_name) {
        ReportError("Unpivot: value_name and variable_name must differ");
        return false;
    }

    const auto id_columns_it = node.parameters.find("id_columns");
    const std::vector<std::string> requested_id_columns =
        id_columns_it != node.parameters.end()
            ? ParseCommaSeparatedNames(id_columns_it->second)
            : std::vector<std::string>{};
    const std::string output_dataset_name =
        "ds_unpivot_" + std::to_string(node.id);

    spdlog::info("[Pipeline] Unpivot '{}' with {} id columns",
                 input_dataset_name, requested_id_columns.size());

    try {
        auto input_table = InputSchemaTable(input_dataset_name);
        if (!input_table) {
            ReportError("Unpivot: Input dataset not found");
            return false;
        }
        if (!input_table || !input_table->schema()) {
            ReportError("Unpivot: Input table is null");
            return false;
        }

        std::set<std::string> id_column_names;
        std::vector<std::string> id_columns;
        id_columns.reserve(requested_id_columns.size());
        for (const auto& column : requested_id_columns) {
            if (input_table->schema()->GetFieldIndex(column) < 0) {
                ReportError("Unpivot: id column '" + column + "' not found");
                return false;
            }
            if (!id_column_names.insert(column).second) {
                ReportError("Unpivot: duplicate id column '" + column + "'");
                return false;
            }
            if (column == value_name || column == variable_name) {
                ReportError("Unpivot: id column '" + column +
                            "' conflicts with output column names");
                return false;
            }
            id_columns.push_back(column);
        }

        std::vector<std::string> value_columns;
        for (int i = 0; i < input_table->num_columns(); ++i) {
            const std::string field_name = input_table->schema()->field(i)->name();
            if (field_name.rfind("__", 0) == 0) {
                // The run's own columns (the rows' partition) stay with each row.
                if (id_column_names.insert(field_name).second) id_columns.push_back(field_name);
            } else if (id_column_names.find(field_name) == id_column_names.end()) {
                value_columns.push_back(field_name);
            }
        }
        if (value_columns.empty()) {
            ReportError("Unpivot: no value columns remain after id_columns");
            return false;
        }

        const std::string temp_table = "temp_unpivot_" + std::to_string(node.id);

        std::string sql;
        for (size_t value_index = 0; value_index < value_columns.size();
             ++value_index) {
            if (value_index > 0) {
                sql += " UNION ALL ";
            }
            sql += "SELECT ";
            for (const auto& id_column : id_columns) {
                sql += QuoteSqlIdentifier(id_column) + ", ";
            }
            sql += QuoteSqlStringLiteral(value_columns[value_index]) + " AS " +
                   QuoteSqlIdentifier(variable_name) + ", CAST(" +
                   QuoteSqlIdentifier(value_columns[value_index]) +
                   " AS VARCHAR) AS " + QuoteSqlIdentifier(value_name) +
                   " FROM " + temp_table;
        }

        if (!RunStepSql(node, ctx, {{temp_table, input_dataset_name}}, sql, output_dataset_name, false, "Unpivot: ")) {
            return false;
        }
        ctx.node_results[node.id] = output_dataset_name;
        return true;
    } catch (const std::exception& e) {
        ReportError("Unpivot error: " + std::string(e.what()));
        return false;
    }
}

bool PipelineExecutor::ExecuteRowToColumnNames(const Node& node, ExecutionContext& ctx) {
    std::string input_dataset_name = GetInputDatasetName(node, ctx);
    if (input_dataset_name.empty()) {
        ReportError("RowToColumnNames: No input dataset");
        return false;
    }

    auto row_idx_it = node.parameters.find("row_index");
    int row_index = (row_idx_it != node.parameters.end()) ? std::stoi(row_idx_it->second) : 0;

    std::string output_dataset_name = "ds_newheaders_" + std::to_string(node.id);
    spdlog::info("[Pipeline] Promoting row {} to column names", row_index);

    try {
        auto& registry = DataRegistry::Instance();
        auto input_dataset = registry.GetArrowDataset(input_dataset_name);
        if (!input_dataset) {
            ReportError("RowToColumnNames: Input dataset not found");
            return false;
        }
        auto input_table = input_dataset->GetArrowTable();
        if (!input_table) {
            ReportError("RowToColumnNames: Input table is null");
            return false;
        }
        if (row_index < 0 || row_index >= input_table->num_rows()) {
            ReportError("RowToColumnNames: Row index out of bounds");
            return false;
        }

        std::vector<std::shared_ptr<arrow::Field>> fields;
        fields.reserve(input_table->num_columns());
        std::set<std::string> output_names;
        for (int i = 0; i < input_table->num_columns(); ++i) {
            auto scalar_result = input_table->column(i)->GetScalar(row_index);
            if (!scalar_result.ok()) {
                ReportError("RowToColumnNames: Failed to read header cell");
                return false;
            }
            const std::string column_name = ScalarToColumnName(scalar_result.ValueOrDie());
            if (column_name.empty()) {
                ReportError("RowToColumnNames: Header row contains an empty column name");
                return false;
            }
            if (!output_names.insert(column_name).second) {
                ReportError("RowToColumnNames: duplicate output column name '" +
                            column_name + "'");
                return false;
            }
            fields.push_back(input_table->schema()->field(i)->WithName(column_name));
        }

        std::shared_ptr<arrow::Table> data_table;
        if (row_index == 0) {
            data_table = input_table->Slice(1);
        } else if (row_index == input_table->num_rows() - 1) {
            data_table = input_table->Slice(0, row_index);
        } else {
            auto top = input_table->Slice(0, row_index);
            auto bottom = input_table->Slice(row_index + 1);
            auto concat_result = arrow::ConcatenateTables({top, bottom});
            if (!concat_result.ok()) {
                ReportError("RowToColumnNames: Failed to remove promoted row");
                return false;
            }
            data_table = concat_result.ValueOrDie();
        }

        auto output_table = arrow::Table::Make(
            arrow::schema(fields), data_table->columns(), data_table->num_rows());
        registry.RegisterArrowTable(output_table, output_dataset_name);
        ctx.node_results[node.id] = output_dataset_name;
        return true;
    } catch (const std::exception& e) {
        ReportError("RowToColumnNames error: " + std::string(e.what()));
        return false;
    }
}

bool PipelineExecutor::ExecuteTableCropper(const Node& node, ExecutionContext& ctx) {
    std::string input_dataset_name = GetInputDatasetName(node, ctx);
    if (input_dataset_name.empty()) {
        ReportError("TableCropper: No input dataset");
        return false;
    }

    auto start_row_it = node.parameters.find("start_row");
    auto end_row_it = node.parameters.find("end_row");

    int64_t start_row =
        (start_row_it != node.parameters.end() && !start_row_it->second.empty())
            ? std::stoll(start_row_it->second)
            : 0;
    int64_t end_row =
        (end_row_it != node.parameters.end() && !end_row_it->second.empty())
            ? std::stoll(end_row_it->second)
            : -1;

    std::string output_dataset_name = "ds_cropped_" + std::to_string(node.id);
    spdlog::info("[Pipeline] Cropping table rows {}:{}", start_row, end_row);

    try {
        auto& registry = DataRegistry::Instance();
        auto input_dataset = registry.GetArrowDataset(input_dataset_name);
        if (!input_dataset) {
            ReportError("TableCropper: Input dataset not found");
            return false;
        }

        auto input_table = input_dataset->GetArrowTable();
        if (!input_table) {
            ReportError("TableCropper: Input table is null");
            return false;
        }
        int64_t num_rows = input_table->num_rows();

        if (end_row < 0) end_row = num_rows;
        if (start_row > num_rows) {
            ReportError("TableCropper: start_row out of bounds");
            return false;
        }
        if (end_row > num_rows) {
            ReportError("TableCropper: end_row out of bounds");
            return false;
        }
        if (end_row < start_row) {
            ReportError("TableCropper: end_row must be >= start_row");
            return false;
        }
        int64_t length = end_row - start_row;

        auto cropped_table = input_table->Slice(start_row, length);
        registry.RegisterArrowTable(cropped_table, output_dataset_name);
        ctx.node_results[node.id] = output_dataset_name;
        return true;
    } catch (const std::exception& e) {
        ReportError("TableCropper error: " + std::string(e.what()));
        return false;
    }
}

bool PipelineExecutor::ExecuteStringManipulation(const Node& node, ExecutionContext& ctx) {
    std::string input_dataset_name = GetInputDatasetName(node, ctx);
    if (input_dataset_name.empty()) {
        ReportError("StringManipulation: No input dataset");
        return false;
    }

    auto column_it = node.parameters.find("column");
    auto operation_it = node.parameters.find("operation");

    std::string column = (column_it != node.parameters.end()) ? column_it->second : "";
    std::string operation =
        (operation_it != node.parameters.end() && !operation_it->second.empty())
            ? ToLowerAscii(TrimString(operation_it->second))
            : "trim";

    if (column.empty()) {
        ReportError("StringManipulation: Column name required");
        return false;
    }

    std::string output_dataset_name = "ds_string_" + std::to_string(node.id);
    spdlog::info("[Pipeline] String {} on column '{}'", operation, column);

    try {
        auto input_table = InputSchemaTable(input_dataset_name);
        if (!input_table) {
            ReportError("StringManipulation: Input dataset not found");
            return false;
        }
        std::string schema_error;
        if (!RequireColumnKind(input_table, "StringManipulation", column,
                               "string", IsStringArrowType, schema_error)) {
            ReportError(schema_error);
            return false;
        }
        std::string temp_table = "temp_" + std::to_string(node.id);

        const std::string quoted_column = QuoteSqlIdentifier(column);
        const std::string quoted_output = QuoteSqlIdentifier(column + "_modified");

        std::string expr;
        if (operation == "trim") {
            expr = "TRIM(" + quoted_column + ")";
        } else if (operation == "upper") {
            expr = "UPPER(" + quoted_column + ")";
        } else if (operation == "lower") {
            expr = "LOWER(" + quoted_column + ")";
        } else if (operation == "replace") {
            const auto find_it = node.parameters.find("param1");
            const auto replacement_it = node.parameters.find("param2");
            const std::string find_value =
                (find_it != node.parameters.end()) ? find_it->second : "";
            const std::string replacement =
                (replacement_it != node.parameters.end()) ? replacement_it->second : "";
            if (find_value.empty()) {
                ReportError("StringManipulation: replace requires param1");
                return false;
            }
            expr = "REPLACE(" + quoted_column + ", " +
                   QuoteSqlStringLiteral(find_value) + ", " +
                   QuoteSqlStringLiteral(replacement) + ")";
        } else if (operation == "substring") {
            const auto start_it = node.parameters.find("param1");
            const auto length_it = node.parameters.find("param2");
            if (start_it == node.parameters.end() || length_it == node.parameters.end() ||
                start_it->second.empty() || length_it->second.empty()) {
                ReportError("StringManipulation: substring requires param1 and param2");
                return false;
            }
            expr = "SUBSTRING(" + quoted_column + ", " + start_it->second +
                   ", " + length_it->second + ")";
        } else {
            ReportError("StringManipulation: Unsupported operation '" + operation + "'");
            return false;
        }

        std::string sql =
            "SELECT *, " + expr + " AS " + quoted_output + " FROM " + temp_table;
        if (!RunStepSql(node, ctx, {{temp_table, input_dataset_name}}, sql, output_dataset_name, false, "StringManipulation: ")) {
            return false;
        }
        ctx.node_results[node.id] = output_dataset_name;
        return true;
    } catch (const std::exception& e) {
        ReportError("StringManipulation error: " + std::string(e.what()));
        return false;
    }
}

bool PipelineExecutor::ExecuteMathFormula(const Node& node, ExecutionContext& ctx) {
    std::string input_dataset_name = GetInputDatasetName(node, ctx);
    if (input_dataset_name.empty()) {
        ReportError("MathFormula: No input dataset");
        return false;
    }

    auto output_col_it = node.parameters.find("output_column");
    auto formula_it = node.parameters.find("formula");

    std::string output_column = (output_col_it != node.parameters.end()) ? output_col_it->second : "result";
    std::string formula = (formula_it != node.parameters.end()) ? formula_it->second : "";
    if (formula.empty()) {
        ReportError("MathFormula: Formula required");
        return false;
    }

    std::string output_dataset_name = "ds_math_" + std::to_string(node.id);
    spdlog::info("[Pipeline] MathFormula: {} = {}", output_column, formula);

    try {
        auto input_table = InputSchemaTable(input_dataset_name);
        if (!input_table) {
            ReportError("MathFormula: Input dataset not found");
            return false;
        }
        std::string formula_expression;
        std::string formula_error;
        if (!BuildMathFormulaExpression(input_table, formula, formula_expression,
                                        formula_error)) {
            ReportError(formula_error);
            return false;
        }

        std::string temp_table = "temp_" + std::to_string(node.id);

        std::string sql = "SELECT *, (" + formula_expression + ") AS " +
                          QuoteSqlIdentifier(output_column) + " FROM " + temp_table;
        if (!RunStepSql(node, ctx, {{temp_table, input_dataset_name}}, sql, output_dataset_name, false, "MathFormula: ")) {
            return false;
        }
        ctx.node_results[node.id] = output_dataset_name;
        return true;
    } catch (const std::exception& e) {
        ReportError("MathFormula error: " + std::string(e.what()));
        return false;
    }
}

// Several prediction columns blended into one (TOFIX274 274.4a): the query
// is planned in combine_predictions.cpp; here it runs, the blend is marked
// as a model output, and a second small query counts the groups and the
// rows without a blend for the outcome line.
bool PipelineExecutor::ExecuteCombinePredictions(const Node& node, ExecutionContext& ctx) {
    const std::string step = "Combine Predictions";
    const std::string input_dataset_name = GetInputDatasetName(node, ctx);
    if (input_dataset_name.empty()) {
        ReportMissingInput(step);
        return false;
    }
    const std::string output_dataset_name = "ds_combine_predictions_" + std::to_string(node.id);
    try {
        const auto input_table = InputSchemaTable(input_dataset_name);
        if (!input_table || !input_table->schema()) {
            ReportError(step + ": input dataset not found");
            return false;
        }
        std::vector<CombinePredictionsColumn> columns;
        for (const auto& field : input_table->schema()->fields())
            columns.push_back({field->name(), IsNumericArrowType(field->type())});

        const std::string temp_table = "temp_" + std::to_string(node.id);
        const std::string result_table = "result_" + std::to_string(node.id);
        const CombinePredictionsPlan plan =
            PlanCombinePredictions(node.parameters, columns, temp_table, result_table);
        if (!plan.error.empty()) {
            ReportError(step + ": " + plan.error);
            return false;
        }
        if (!RunStepSql(node, ctx, {{temp_table, input_dataset_name}}, plan.sql, output_dataset_name, false, step + ": ",
                        {plan.output_col})) {
            return false;
        }
        // The outcome line's counts read the blend and the group column only.
        std::vector<std::string> counted = {plan.output_col};
        if (!plan.group_col.empty()) counted.push_back(plan.group_col);
        const auto summary =
            FetchStepSql({{result_table, output_dataset_name, counted}}, plan.summary_sql, step + ": ");
        if (!summary) return false;
        ctx.node_results[node.id] = output_dataset_name;
        const auto count_of = [&summary](const char* name) -> size_t {
            const auto column = summary->GetColumnByName(name);
            if (!column || column->length() != 1) return 0;
            const auto scalar = column->GetScalar(0);
            if (!scalar.ok() || !(*scalar)->is_valid || (*scalar)->type->id() != arrow::Type::INT64) return 0;
            return static_cast<size_t>(std::static_pointer_cast<arrow::Int64Scalar>(*scalar)->value);
        };
        const size_t no_value = count_of("no_value");
        const size_t groups = count_of("group_count");
        const size_t rows = static_cast<size_t>(DatasetRows(output_dataset_name));

        // "2 columns combined by rank average inside 2 groups of variant
        // · 1,500 rows · 12 rows with no value".
        std::string line = explore_view::Count(plan.column_count, "column", "columns") + " combined by " +
                           plan.method_words;
        if (!plan.group_col.empty())
            line += " inside " + explore_view::Count(groups, "group", "groups") + " of " + plan.group_col;
        AppendOutcomePart(line, explore_view::Count(rows, "row", "rows"));
        if (no_value > 0) AppendOutcomePart(line, explore_view::Count(no_value, "row with no value", "rows with no value"));
        spdlog::info("[Pipeline] {}: {}", step, line);
        ctx.node_outcomes[node.id] = std::move(line);
        return true;
    } catch (const std::exception& e) {
        ReportError(step + " error: " + std::string(e.what()));
        return false;
    }
}

} // namespace cyxwiz
