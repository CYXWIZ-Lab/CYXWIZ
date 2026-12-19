#pragma once

// A small trained network for tests of the trained model outside training
// (TOFIX134 decision boundary slice S2, TOFIX145 G48): two moons as a table
// (x1, x2, label), and a Dense 16 - ReLU - Dense 16 - ReLU - Dense 2 network
// trained on it with Normalize "From the training rows", cross-entropy and
// Adam, seeded.

#include "../../src/core/arrow_dataset.h"
#include "../../src/core/executable_model.h"
#include "../../src/core/graph_compiler.h"
#include "../../src/core/training_executor.h"
#include "../oracle/training_oracle_test.h"

#include <arrow/api.h>

#include <cmath>
#include <cstdint>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>

namespace cyxwiz::test {

// `rows` points on two interleaved half circles (scikit-learn's make_moons
// shape) with Gaussian noise; `offset` is added to both features (far from
// 0, a model fed unscaled rows sees values it never trained on).
inline std::shared_ptr<ArrowDataset> MoonsDataset(int rows, uint32_t seed, double offset = 0.0, double noise = 0.2,
                                                  const std::string& name = "moons") {
    std::mt19937 random(seed);
    std::normal_distribution<double> jitter(0.0, noise);
    std::uniform_real_distribution<double> angle(0.0, 3.14159265358979323846);
    arrow::DoubleBuilder x1, x2;
    arrow::Int64Builder label;
    for (int i = 0; i < rows; ++i) {
        const int c = i % 2;
        const double t = angle(random);
        const double a = c == 0 ? std::cos(t) : 1.0 - std::cos(t);
        const double b = c == 0 ? std::sin(t) : 0.5 - std::sin(t);
        (void)x1.Append(a + jitter(random) + offset);
        (void)x2.Append(b + jitter(random) + offset);
        (void)label.Append(c);
    }
    std::shared_ptr<arrow::Array> a, b, l;
    (void)x1.Finish(&a);
    (void)x2.Finish(&b);
    (void)label.Finish(&l);
    auto schema = arrow::schema({arrow::field("x1", arrow::float64()), arrow::field("x2", arrow::float64()),
                                 arrow::field("label", arrow::int64())});
    return std::make_shared<ArrowDataset>(arrow::Table::Make(schema, {a, b, l}), name);
}

inline TrainingConfiguration MoonsMlpConfig(const std::string& dataset_name) {
    TrainingConfiguration config;
    config.dataset_name = dataset_name;
    config.input_size = 2;
    config.input_shape = {2};
    config.output_size = 2;
    config.loss_type = gui::NodeType::CrossEntropyLoss;
    config.optimizer_type = gui::NodeType::Adam;
    config.learning_rate = 0.01f;
    config.train_ratio = 0.7f;
    config.val_ratio = 0.1f;
    config.test_ratio = 0.2f;
    config.has_data_split = true;
    config.shuffle = true;
    config.batch_size = 32;
    config.num_workers = 0;
    config.model_seed = 7;
    config.dataloader_seed = 7;
    config.split_seed = 7;
    config.save_best_checkpoint = false;
    config.early_stopping_patience = 0;
    config.log_interval = 0;
    config.preprocessing.has_normalization = true;
    config.preprocessing.norm_statistics = "training";
    for (const int units : {16, 16, 2}) {
        CompiledLayer dense;
        dense.type = gui::NodeType::Dense;
        dense.units = units;
        config.layers.push_back(dense);
        if (units == 2) break;
        CompiledLayer relu;
        relu.type = gui::NodeType::ReLU;
        config.layers.push_back(relu);
    }
    return config;
}

struct TrainedMoons {
    std::shared_ptr<IExecutableModel> model;
    TrainingConfiguration trained;  // as the model keeps it: the measured Normalize
};

inline TrainedMoons TrainMoonsMlp(const std::shared_ptr<ArrowDataset>& dataset, int epochs) {
    PinTrainingDevice();  // the test device, qualified, Strict
    TrainingConfiguration config = MoonsMlpConfig(dataset->GetName());
    config.epochs = epochs;
    TrainingExecutor executor(config, RunBatchers::Table(dataset, "label"));
    executor.Train(epochs, config.batch_size, nullptr, nullptr, nullptr);
    TrainedMoons out;
    out.trained = executor.GetConfig();
    out.model = std::shared_ptr<IExecutableModel>(executor.ReleaseModel());
    if (!out.model || !out.trained.preprocessing.norm_measured)
        throw std::runtime_error("the moons network did not train (no model or no measured Normalize)");
    return out;
}

}  // namespace cyxwiz::test
