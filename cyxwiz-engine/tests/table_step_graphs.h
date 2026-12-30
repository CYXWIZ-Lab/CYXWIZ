#pragma once

// What the tests of a run's table steps share (test_step_run_capture,
// test_table_package): rows with every kind of empty cell, and the text of a
// small graph over them.

#include "../src/core/graph_model.h"
#include "../src/core/sql_step_contract.h"

#include <arrow/api.h>
#include <arrow/compute/api.h>
#include <nlohmann/json.hpp>

#include <cmath>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace cyxwiz::test {

// ---- The rows ----

// Missing where there is no value.
template <typename Builder, typename Value>
std::shared_ptr<arrow::Array> Column(const std::vector<std::optional<Value>>& values) {
    Builder builder;
    for (const auto& value : values) (void)(value ? builder.Append(*value) : builder.AppendNull());
    std::shared_ptr<arrow::Array> array;
    (void)builder.Finish(&array);
    return array;
}

// Numbers with missing values, NaN and a negative zero, a group with missing
// values, and a time and event two features decide.
inline std::shared_ptr<arrow::Table> RowsTable(int count) {
    std::vector<std::optional<int64_t>> id, whole, event;
    std::vector<std::optional<double>> a, b, x, y, until;
    std::vector<std::optional<float>> narrow;
    std::vector<std::optional<std::string>> kind;
    for (int i = 0; i < count; ++i) {
        const double x_value = std::fmod(i * 0.618033988749895, 1.0), y_value = std::fmod(i * 0.754877666246693, 1.0);
        id.push_back(i);
        whole.push_back(i % 7 == 0 ? std::nullopt : std::optional<int64_t>(i % 3));
        event.push_back(i % 4 == 0 ? 0 : 1);
        a.push_back(i % 10 == 3   ? std::nullopt
                    : i % 10 == 7 ? std::optional<double>(NAN)
                    : i == 5      ? std::optional<double>(-0.0)
                                  : std::optional<double>(i % 5));
        b.push_back(i % 6 == 1   ? std::nullopt
                    : i % 6 == 4 ? std::optional<double>(NAN)
                                 : std::optional<double>(i * 0.37));
        narrow.push_back(i % 9 == 0   ? std::nullopt
                         : i % 9 == 4 ? std::optional<float>(NAN)
                                      : std::optional<float>(static_cast<float>(i % 4) * 0.1f));
        kind.push_back(i % 11 == 0 ? std::nullopt : std::optional<std::string>("k" + std::to_string(i % 4)));
        x.push_back(x_value);
        y.push_back(y_value);
        until.push_back(1.0 + 8.0 * std::exp(y_value - x_value) + 3.0 * std::fmod(i * 0.414213562373095, 1.0));
    }
    const auto field = [](const char* name, const std::shared_ptr<arrow::Array>& values) {
        return arrow::field(name, values->type());
    };
    const std::vector<std::shared_ptr<arrow::Array>> arrays = {
        Column<arrow::Int64Builder>(id),    Column<arrow::DoubleBuilder>(a),    Column<arrow::DoubleBuilder>(b),
        Column<arrow::FloatBuilder>(narrow), Column<arrow::Int64Builder>(whole), Column<arrow::StringBuilder>(kind),
        Column<arrow::DoubleBuilder>(x),    Column<arrow::DoubleBuilder>(y),    Column<arrow::DoubleBuilder>(until),
        Column<arrow::Int64Builder>(event)};
    return arrow::Table::Make(
        arrow::schema({field("id", arrays[0]), field("a", arrays[1]), field("b", arrays[2]), field("narrow", arrays[3]),
                       field("whole", arrays[4]), field("kind", arrays[5]), field("x", arrays[6]), field("y", arrays[7]),
                       field("time", arrays[8]), field("event", arrays[9])}),
        arrays);
}

// One row per group, one of them in no row and one group of the rows left out.
inline std::shared_ptr<arrow::Table> GroupsTable() {
    const std::vector<std::optional<std::string>> key = {"k0", "k1", "k2", "k9"};
    const std::vector<std::optional<double>> weight = {1.5, std::nullopt, NAN, 4.0};
    const auto keys = Column<arrow::StringBuilder>(key);
    const auto weights = Column<arrow::DoubleBuilder>(weight);
    return arrow::Table::Make(
        arrow::schema({arrow::field("key", keys->type()), arrow::field("weight", weights->type())}), {keys, weights});
}

inline std::vector<double> Doubles(const std::shared_ptr<arrow::Table>& table, const std::string& name) {
    std::vector<double> out;
    const auto column = table ? table->GetColumnByName(name) : nullptr;
    if (!column) return out;
    auto cast = arrow::compute::Cast(column, arrow::float64());
    if (!cast.ok()) return out;
    for (const auto& chunk : cast->chunked_array()->chunks()) {
        const auto values = std::static_pointer_cast<arrow::DoubleArray>(chunk);
        for (int64_t i = 0; i < values->length(); ++i) out.push_back(values->IsNull(i) ? NAN : values->Value(i));
    }
    return out;
}

// ---- The graphs ----

struct Step {
    gui::NodeType type;
    std::string name;
    std::map<std::string, std::string> parameters;
};

// Between the output pin `from_pin` of node `from` and the input pin `to_pin`
// of node `to` (pins by position).
struct Wire {
    int from;
    int to;
    int to_pin = 0;
    int from_pin = 0;
};

// The steps under the node ids 1, 2, ..., as a graph file holds them.
inline std::string GraphText(const std::vector<Step>& steps, const std::vector<Wire>& wires) {
    nlohmann::json nodes = nlohmann::json::array();
    nlohmann::json links = nlohmann::json::array();
    int id = 0;
    for (const auto& step : steps) {
        ++id;
        nodes.push_back({{"id", id}, {"type", static_cast<int>(step.type)}, {"name", step.name}, {"parameters", step.parameters}});
    }
    int link = 0;
    for (const auto& wire : wires) {
        ++link;
        links.push_back({{"id", link}, {"from_node", wire.from}, {"from_pin", 100 + link}, {"from_pin_index", wire.from_pin},
                         {"to_node", wire.to}, {"to_pin", 200 + link}, {"to_pin_index", wire.to_pin}, {"link_type", 0}});
    }
    const nlohmann::json graph = {{"version", "1.0"}, {"data_boundary_version", 2}, {"classical_tree_table_contract_version", 2},
                                  {"nodes", nodes}, {"links", links}};
    return graph.dump();
}

// `steps` one after the other.
inline std::vector<Wire> InARow(const std::vector<Step>& steps) {
    std::vector<Wire> wires;
    for (int id = 2; id <= static_cast<int>(steps.size()); ++id) wires.push_back({id - 1, id});
    return wires;
}

// A Data Input that reads the table file `path`; `more` adds to its settings
// or replaces them.
inline Step TableInput(const std::string& name, const std::string& path, const std::map<std::string, std::string>& more = {}) {
    Step step{gui::NodeType::DataInput, name,
              {{"dataset_name", name}, {"file_category", "tabular"}, {"source_type", "file"}, {"file_path", path},
               {"file_type", "parquet"}}};
    for (const auto& [key, value] : more) step.parameters[key] = value;
    return step;
}

inline Step Sql(const std::string& name, const std::string& query) {
    return {gui::NodeType::SQLQuery, name,
            {{kSqlContractParameter, kSqlContractVersion}, {kSqlQueryParameter, query}}};
}

inline Step Fill(const std::string& strategy) {
    return {gui::NodeType::FillMissingValues, "Fill", {{"strategy", strategy}, {"columns", "a,b"}, {"fill_value", "-1.25"}}};
}

inline Step Cox(const std::string& answer) {
    return {gui::NodeType::CoxModel, "Cox Model",
            {{"target_col", "time"}, {"event_column", "event"}, {"feature_cols", "x,y"}, {"prediction_col", answer}}};
}

inline Step Boosted(const std::string& answer) {
    return {gui::NodeType::GradientBoostingClassifier, "Boosted Trees",
            {{"objective", "time_to_event"}, {"target_col", "time"}, {"event_column", "event"}, {"feature_cols", "x,y"},
             {"prediction_col", answer}, {"n_estimators", "5"}, {"max_depth", "2"}}};
}

inline Step Blend(const std::string& columns, const std::string& method) {
    return {gui::NodeType::CombinePredictions, "Blend", {{"columns", columns}, {"method", method}, {"output_col", "combined"}}};
}

inline Step Split() {
    return {gui::NodeType::DataSplit, "Split",
            {{"seed", "42"}, {"train_ratio", "0.6"}, {"val_ratio", "0.2"}, {"test_ratio", "0.2"}}};
}

}  // namespace cyxwiz::test
