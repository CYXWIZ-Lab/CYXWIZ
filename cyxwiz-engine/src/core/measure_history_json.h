#pragma once

// A run's own measure (run_measure.h) in a JSON file: one value an epoch, null
// for an epoch with nothing to measure (NaN in memory; JSON has no such
// number). A checkpoint and an exported model's training history hold it under
// the measure's key. A checkpoint keeps the best epoch's table too.

#include "run_measure.h"

#include <nlohmann/json.hpp>

#include <cmath>
#include <limits>
#include <vector>

namespace cyxwiz {

inline nlohmann::json MeasuresToJson(const std::vector<float>& values) {
    nlohmann::json out = nlohmann::json::array();
    for (const float value : values)
        out.push_back(std::isfinite(value) ? nlohmann::json(value) : nlohmann::json(nullptr));
    return out;
}

inline std::vector<float> MeasuresFromJson(const nlohmann::json& values) {
    std::vector<float> out;
    for (const auto& value : values)
        out.push_back(value.is_null() ? std::numeric_limits<float>::quiet_NaN() : value.get<float>());
    return out;
}

inline nlohmann::json MeasureTableToJson(const RunMeasureTable& table) {
    nlohmann::json rows = nlohmann::json::array();
    for (const RunMeasureTable::Row& row : table.rows) rows.push_back({{"name", row.name}, {"cells", row.cells}});
    nlohmann::json j = {{"title", table.title},
                        {"row_title", table.row_title},
                        {"columns", table.columns},
                        {"rows", std::move(rows)},
                        {"chance", {{"name", table.chance.name}, {"cells", table.chance.cells}}},
                        {"about", table.about},
                        {"warning", table.warning}};
    if (table.chance_value) j["chance"]["value"] = *table.chance_value;
    return j;
}

inline RunMeasureTable MeasureTableFromJson(const nlohmann::json& j) {
    const auto row = [](const nlohmann::json& r) {
        return RunMeasureTable::Row{r.at("name").get<std::string>(), r.at("cells").get<std::vector<std::string>>()};
    };
    RunMeasureTable table;
    table.title = j.at("title").get<std::string>();
    table.row_title = j.at("row_title").get<std::string>();
    table.columns = j.at("columns").get<std::vector<std::string>>();
    for (const auto& r : j.at("rows")) table.rows.push_back(row(r));
    table.chance = row(j.at("chance"));
    if (j.at("chance").contains("value")) table.chance_value = j.at("chance").at("value").get<double>();
    table.about = j.at("about").get<std::string>();
    table.warning = j.at("warning").get<std::string>();
    return table;
}

}  // namespace cyxwiz
