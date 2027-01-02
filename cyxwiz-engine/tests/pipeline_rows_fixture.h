#pragma once

// Rows and a graph for the pipeline job tests (Engine core and Server Node): a
// Parquet file of 8 float features and a class, and a graph as the Engine
// saves it that trains a Dense stack on them (Data Input -> Split -> Loader ->
// Dense 32 -> ReLU -> Dense 16 -> ReLU -> Dense 4 -> cross entropy -> Adam ->
// Output; five compiled layers).

#include "../src/core/graph_model.h"

#include <arrow/api.h>
#include <arrow/io/file.h>
#include <nlohmann/json.hpp>
#include <parquet/arrow/writer.h>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace cyxwiz::test {

inline constexpr size_t kPipelineFeatures = 8;

// `rows` rows of 8 float features x0..x7 and a class 0..3 in `class` (the
// largest of the first four features): a task the model can learn. The same
// numbers on every platform.
inline bool WritePipelineRows(const std::filesystem::path& path, size_t rows) {
    uint64_t state = 0x9E3779B97F4A7C15ull;
    const auto next = [&state] {
        state = state * 6364136223846793005ull + 1442695040888963407ull;
        return static_cast<float>(static_cast<double>(state >> 11) / static_cast<double>(1ull << 53) * 2.0 - 1.0);
    };
    std::vector<std::vector<float>> features(kPipelineFeatures);
    std::vector<int64_t> classes;
    for (size_t row = 0; row < rows; ++row) {
        float values[kPipelineFeatures];
        for (float& value : values) value = next();
        for (size_t column = 0; column < kPipelineFeatures; ++column) features[column].push_back(values[column]);
        classes.push_back(std::max_element(values, values + 4) - values);
    }
    std::vector<std::shared_ptr<arrow::Array>> arrays(kPipelineFeatures + 1);
    std::vector<std::shared_ptr<arrow::Field>> fields;
    for (size_t column = 0; column < kPipelineFeatures; ++column) {
        arrow::FloatBuilder builder;
        if (!builder.AppendValues(features[column]).ok() || !builder.Finish(&arrays[column]).ok()) return false;
        fields.push_back(arrow::field("x" + std::to_string(column), arrow::float32()));
    }
    arrow::Int64Builder builder;
    if (!builder.AppendValues(classes).ok() || !builder.Finish(&arrays[kPipelineFeatures]).ok()) return false;
    fields.push_back(arrow::field("class", arrow::int64()));
    auto table = arrow::Table::Make(arrow::schema(fields), arrays);
    auto out = arrow::io::FileOutputStream::Open(path.string());
    return out.ok() && parquet::arrow::WriteTable(*table, arrow::default_memory_pool(), *out, 1024).ok() &&
           (*out)->Close().ok();
}

// The graph over `dataset_name` ("stage_rows"), with the Loader's batch size
// and model seed; `step_schedule` adds a StepLR schedule to the optimizer;
// `units`, above 0, is the width of both inner Dense layers.
inline std::string PipelineGraph(size_t batch, int model_seed, bool step_schedule = false, size_t units = 0,
                                 const std::string& dataset_name = "stage_rows") {
    using gui::NodeType;
    using nlohmann::json;
    json nodes = json::array();
    const auto add = [&nodes](int id, NodeType type, const char* name, json parameters) {
        nodes.push_back({{"id", id}, {"type", static_cast<int>(type)}, {"name", name}, {"parameters", parameters}});
    };
    add(1, NodeType::DataInput, "Rows",
        {{"dataset_name", dataset_name}, {"file_category", "tabular"}, {"file_type", "parquet"}, {"label_column", "class"}});
    add(2, NodeType::DataSplit, "Split",
        {{"seed", "42"}, {"stratified", "false"}, {"train_ratio", "0.8"}, {"val_ratio", "0.1"}, {"test_ratio", "0.1"}});
    add(3, NodeType::DataLoader, "Loader",
        {{"batch_size", std::to_string(batch)}, {"epochs", "1"}, {"shuffle", "true"}, {"seed", "11"},
         {"model_seed", std::to_string(model_seed)}});
    add(4, NodeType::Dense, "Dense A", {{"units", std::to_string(units ? units : 32)}});
    add(5, NodeType::ReLU, "ReLU A", json::object());
    add(6, NodeType::Dense, "Dense B", {{"units", std::to_string(units ? units : 16)}});
    add(7, NodeType::ReLU, "ReLU B", json::object());
    add(8, NodeType::Dense, "Classes", {{"units", "4"}});
    add(9, NodeType::CrossEntropyLoss, "Cross entropy", json::object());
    add(10, NodeType::Adam, "Adam", {{"learning_rate", "0.01"}});
    add(11, NodeType::Output, "Output", {{"num_classes", "4"}});
    if (step_schedule) add(12, NodeType::StepLR, "Step", {{"step_size", "2"}, {"gamma", "0.5"}});
    json links = json::array();
    int link_id = 1;
    const auto link = [&](int from, int from_index, int to, int to_index) {
        links.push_back({{"id", link_id}, {"from_node", from}, {"from_pin", 100 + link_id}, {"from_pin_index", from_index},
                         {"to_node", to}, {"to_pin", 200 + link_id}, {"to_pin_index", to_index}, {"link_type", 0}});
        ++link_id;
    };
    link(1, 0, 2, 0);
    link(2, 0, 3, 0);
    link(3, 0, 4, 0);
    link(4, 0, 5, 0);
    link(5, 0, 6, 0);
    link(6, 0, 7, 0);
    link(7, 0, 8, 0);
    link(8, 0, 9, 0);
    link(3, 1, 9, 1);
    link(9, 0, 10, 0);
    link(10, 0, 11, 0);
    if (step_schedule) link(10, 0, 12, 0);
    return json{{"version", "1.0"}, {"data_boundary_version", 2}, {"nodes", nodes}, {"links", links}}.dump();
}

}  // namespace cyxwiz::test
