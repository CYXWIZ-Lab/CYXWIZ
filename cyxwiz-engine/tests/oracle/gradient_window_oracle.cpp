// The reference SGD steps train on whole windows. The executor sees three
// rows at a time, including a fully ignored batch and a five-row final window.
#include "training_oracle_test.h"

#include "core/arrow_dataset.h"
#include "core/training_executor.h"

#include <arrow/api.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using nlohmann::json;
namespace fs = std::filesystem;

std::shared_ptr<cyxwiz::ArrowDataset> WindowRows(const json& fixture) {
    const auto rows = fixture.at("features").get<std::vector<std::vector<float>>>();
    const auto labels = fixture.at("labels").get<std::vector<float>>();
    if (rows.size() != 17 || labels.size() != rows.size())
        throw std::runtime_error("Unexpected gradient window fixture length");
    arrow::FieldVector fields;
    std::vector<std::shared_ptr<arrow::Array>> columns;
    for (size_t i = 0; i <= 10; ++i) {
        const std::string name = i == 10 ? "label" : "x" + std::to_string(i);
        fields.push_back(arrow::field(name, arrow::float32()));
        arrow::FloatBuilder column;
        for (size_t row = 0; row < rows.size(); ++row) {
            const auto status = column.Append(i == 10 ? labels[row] : rows[row].at(i));
            if (!status.ok()) throw std::runtime_error(status.ToString());
        }
        auto data = column.Finish();
        if (!data.ok()) throw std::runtime_error(data.status().ToString());
        columns.push_back(*data);
    }
    return std::make_shared<cyxwiz::ArrowDataset>(arrow::Table::Make(arrow::schema(fields), columns),
                                                  "gradient_window");
}

void CheckTrajectory(const json& example, const std::shared_ptr<cyxwiz::ArrowDataset>& rows) {
    const std::string reduction = example.at("reduction").get<std::string>();
    const bool weighted = !example.at("weights").is_null();
    const std::string name = weighted ? "weighted " + reduction : reduction;
    cyxwiz::TrainingConfiguration c;
    c.is_valid = true;
    c.dataset_name = "gradient_window";
    c.input_shape = {10};
    c.input_size = 10;
    c.output_size = 3;
    c.batch_size = 3;
    c.grad_accum_steps = 4;
    c.epochs = 1;
    c.train_ratio = 1.f;
    c.val_ratio = c.test_ratio = 0.f;
    c.has_data_split = true;
    c.dataset_roles.policy.shuffle = false;
    c.shuffle = false;
    c.num_workers = 0;
    c.save_best_checkpoint = false;
    c.early_stopping_patience = 0;
    c.strict_execution = true;
    c.log_interval = 1;
    c.optimizer_type = gui::NodeType::SGD;
    c.learning_rate = 0.03f;
    c.momentum = 0.f;
    c.loss_type = gui::NodeType::CrossEntropyLoss;
    c.loss_params = {{"ignore_index", "-100"}, {"reduction", reduction}};
    if (weighted) c.loss_params["class_weights"] = example.at("weights").dump();
    c.initialize_from_weights_file = (fs::path(CYXWIZ_GRADIENT_WINDOW_FIXTURE_DIR) /
                                      "data_parity/sparse_linear_init.pth").string();
    c.checkpoint_dir = (fs::temp_directory_path() /
        ("cyxwiz_window_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()))).string();
    cyxwiz::CompiledLayer layer;
    layer.type = gui::NodeType::Dense;
    layer.name = "layer0";  // Match the keys in sparse_linear_init.pth.
    layer.units = 3;
    c.layers.push_back(layer);

    cyxwiz::test::PinTrainingDevice();
    cyxwiz::TrainingExecutor executor(c, cyxwiz::RunBatchers::Table(rows, "label"));
    int steps = 0;
    int batches = 0;
    double worst = 0;
    executor.Train(1, c.batch_size, [&](int, int batch, int, float, float) {
        ++batches;
        const bool update = batch == 4 || batch == 6;
        if (batch != batches || executor.GetMetrics().optimizer_step_count != steps + (update ? 1 : 0))
            throw std::runtime_error(name + " optimizer cadence differs from PyTorch");
        if (!update) return;
        const auto& expected = example.at("updates").at(static_cast<size_t>(steps++));
        auto* model = executor.GetModel();
        if (!model) throw std::runtime_error(name + " missing Dense model");
        const auto actual = model->GetParameters();
        for (const std::string key : {"weight", "bias"}) {
            const auto& tensor = actual.at("layer0." + key);
            const auto values = expected.at(key).get<std::vector<float>>();
            if (tensor.NumElements() != values.size()) throw std::runtime_error(name + " wrong " + key + " size");
            const auto* data = tensor.ReadData<float>();
            for (size_t i = 0; i < values.size(); ++i) {
                const double error = std::abs(static_cast<double>(data[i]) - values[i]);
                if (!std::isfinite(error) || error > 2e-6 + 2e-5 * std::abs(values[i]))
                    throw std::runtime_error(name + " step " + std::to_string(steps) + " " + key + "[" +
                                             std::to_string(i) + "] differs from PyTorch by " + std::to_string(error));
                worst = std::max(worst, error);
            }
        }
    }, nullptr, nullptr);
    const auto metrics = executor.GetMetrics();
    if (steps != 2 || batches != 6 || metrics.terminal_status != "completed")
        throw std::runtime_error(name + " incomplete gradient trajectory: " + metrics.terminal_reason);
    const double loss_error = std::abs(metrics.train_loss - example.at("loss").get<double>());
    const double accuracy_error = std::abs(metrics.train_accuracy - example.at("accuracy").get<double>());
    if (!(loss_error <= 2e-5 && accuracy_error <= 1e-6))
        throw std::runtime_error(name + " epoch metrics differ from PyTorch, loss error " + std::to_string(loss_error) +
                                 ", accuracy error " + std::to_string(accuracy_error));
    std::cout << "PyTorch " << name << " two SGD windows, max parameter error " << worst
              << ", loss error " << loss_error << ", accuracy error " << accuracy_error << '\n';
}

}  // namespace

void CheckGradientWindowOracle() {
    std::ifstream input(fs::path(CYXWIZ_GRADIENT_WINDOW_FIXTURE_DIR) / "gradient_window_pytorch.json");
    const auto fixture = json::parse(input);
    const auto rows = WindowRows(fixture);
    const auto& cases = fixture.at("cases");
    if (cases.size() != 3) throw std::runtime_error("Expected mean, weighted mean and sum fixtures");
    for (const auto& example : cases) CheckTrajectory(example, rows);
}
