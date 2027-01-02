// A padded target trains as PyTorch's masked mean (TOFIX251 251.14 commit 2),
// training-core only: the step gives the regression loss its target's
// lengths, so a pass's loss is the loss over every real element of its
// batches (each batch weighs its real elements, not its rows), its MAE and
// RMSE are over the same elements, log(1 + target) is taken in the step's
// cast, a [B, T] target meets a [B, T, 1] prediction, and gradient
// accumulation over two batches is one step on the two batches together.
// The loss itself is held to PyTorch at level 1
// (test_computation_truth_tfidf_loss, masked_regression_loss_matrix_f32); the
// references here are that formula worked on the host.
#include "../src/core/data_parts.h"
#include "../src/core/loss_node_types.h"
#include "../src/core/model_builder.h"
#include "../src/core/training_executor.h"
#include "../src/core/training_pass.h"
#include "oracle/training_oracle_test.h"

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

void Check(bool condition, const std::string& what) {
    if (!condition) {
        std::cerr << "FAIL: " << what << "\n";
        std::exit(1);
    }
}

bool Near(double actual, double expected, double tolerance = 1e-6) {
    return std::abs(actual - expected) <= tolerance * std::max(1.0, std::abs(expected));
}

// A batch of two named parts, both [rows, 3]: "audio" (Float32, the model's
// input) and "durations" (Int32, the loss's targets, padded: 0 after each
// row's lengths[b] steps, which it carries).
struct PaddedRows {
    size_t rows = 0;
    std::vector<float> audio;
    std::vector<int32_t> durations;
    std::vector<int32_t> lengths;
};
constexpr size_t kSteps = 3;

cyxwiz::Batch MakeBatch(const PaddedRows& rows) {
    cyxwiz::Batch batch;
    batch.size = rows.rows;
    const cyxwiz::Tensor lengths({rows.rows}, rows.lengths.data(), cyxwiz::DataType::Int32);
    batch.fields = {{"audio", cyxwiz::Tensor(std::vector<size_t>{rows.rows, kSteps}, rows.audio.data()), cyxwiz::Tensor()},
                    {"durations",
                     cyxwiz::Tensor(std::vector<size_t>{rows.rows, kSteps}, rows.durations.data(),
                                    cyxwiz::DataType::Int32),
                     lengths}};
    return batch;
}

// Batch 1: 4 real steps of 6; batch 2: 5 real steps of 9 (the pads hold 0,
// as the batcher writes them; the audio's pads hold anything).
const PaddedRows kFirst{2, {0.5f, -1.0f, 2.0f, 1.5f, 9.0f, -9.0f}, {2, 1, 4, 3, 0, 0}, {3, 1}};
const PaddedRows kSecond{3, {1.0f, 0.0f, -0.5f, 2.0f, 2.5f, 7.0f, -1.0f, 3.0f, 8.0f}, {1, 5, 0, 2, 2, 0, 6, 0, 0},
                         {2, 2, 1}};
// The two together: one batch of five rows.
PaddedRows Together() {
    PaddedRows rows{kFirst.rows + kSecond.rows, kFirst.audio, kFirst.durations, kFirst.lengths};
    rows.audio.insert(rows.audio.end(), kSecond.audio.begin(), kSecond.audio.end());
    rows.durations.insert(rows.durations.end(), kSecond.durations.begin(), kSecond.durations.end());
    rows.lengths.insert(rows.lengths.end(), kSecond.lengths.begin(), kSecond.lengths.end());
    return rows;
}

// Hands out its batches in order, Train only.
class PaddedBatches final : public cyxwiz::IBatcher {
public:
    explicit PaddedBatches(std::vector<PaddedRows> batches) : batches_(std::move(batches)) {}
    cyxwiz::Batch GetNextBatch() override {
        if (next_ >= batches_.size()) {
            ended_ = true;
            return cyxwiz::Batch{};
        }
        cyxwiz::Batch batch = MakeBatch(batches_[next_++]);
        batch.last = next_ == batches_.size();
        return batch;
    }
    void Reset() override {
        next_ = 0;
        ended_ = false;
    }
    bool IsEpochComplete() const override { return ended_; }
    size_t GetNumBatches() const override { return batches_.size(); }
    size_t GetNumSamples() const override {
        size_t rows = 0;
        for (const auto& batch : batches_) rows += batch.rows;
        return rows;
    }
    bool HasPhase(cyxwiz::BatcherPhase phase) const override { return phase == cyxwiz::BatcherPhase::Train; }
    void SetRoleTransform(const cyxwiz::RoleTransform&) override {}
    void SetFlatten(bool) override {}

private:
    std::vector<PaddedRows> batches_;
    size_t next_ = 0;
    bool ended_ = false;
};

cyxwiz::CompiledFieldPin Field(const char* name, int pin, cyxwiz::FieldRole role, bool padded,
                               cyxwiz::DataType dtype) {
    cyxwiz::CompiledFieldPin field;
    field.name = name;
    const std::string part = name;
    field.type = part == "text" ? cyxwiz::kTextType : part == "speaker" ? cyxwiz::kCategoryType : part == "audio" ? cyxwiz::kSoundType : cyxwiz::kNumberListType;
    field.pin_id = pin;
    field.role = role;
    field.lengths_padded = padded;
    field.dtype = dtype;
    return field;
}

// audio (pin 12) -> Dense 3 (2) -> MSE Loss (4) <- durations (pin 13, padded) ; SGD (5).
cyxwiz::TrainingConfiguration MaskedConfig(const std::map<std::string, std::string>& loss_params = {}) {
    cyxwiz::TrainingConfiguration config;
    config.loss_type = gui::NodeType::MSELoss;
    config.loss_params = loss_params;
    config.optimizer_type = gui::NodeType::SGD;
    config.learning_rate = 0.1f;
    config.momentum = 0.0f;
    config.input_size = kSteps;
    config.output_size = kSteps;
    config.input_shape = {kSteps};
    config.fields = {Field("audio", 12, cyxwiz::FieldRole::Input, false, cyxwiz::DataType::Float32),
                     Field("durations", 13, cyxwiz::FieldRole::Target, true, cyxwiz::DataType::Int32)};
    auto& plan = config.graph_plan;
    plan.available = true;
    plan.data_node_id = 1;
    plan.heads = {{4, 41, 42, 43}};
    plan.optimizer_node_id = 5;
    plan.field_pins = config.fields;
    plan.field_node_id = 1;
    const auto node = [](int id, gui::NodeType type, std::vector<int> in, std::vector<int> out) {
        cyxwiz::CompiledGraphNode compiled;
        compiled.node_id = id;
        compiled.type = type;
        compiled.input_pin_ids = std::move(in);
        compiled.output_pin_ids = std::move(out);
        return compiled;
    };
    plan.nodes = {node(1, gui::NodeType::DataInput, {}, {11, 12, 13}), node(2, gui::NodeType::Dense, {21}, {22}),
                  node(4, gui::NodeType::MSELoss, {41, 42}, {43}), node(5, gui::NodeType::SGD, {51}, {})};
    plan.edges = {{1, 12, 2, 21}, {2, 22, 4, 41}, {1, 13, 4, 42}, {4, 43, 5, 51}};
    cyxwiz::CompiledLayer dense;
    dense.node_id = 2;
    dense.type = gui::NodeType::Dense;
    dense.name = "Dense";
    dense.units = kSteps;
    dense.parameters = {{"units", std::to_string(kSteps)}};
    dense.input_shape = {kSteps};
    dense.output_shape = {kSteps};
    config.layers = {dense};
    return config;
}

// A prediction for each step, [rows, 3, 1] (one value a step, as a Dense 1
// head gives), made up from the row and the step.
cyxwiz::Tensor Predictions(size_t rows, size_t first_row) {
    std::vector<float> values;
    for (size_t r = 0; r < rows; ++r)
        for (size_t s = 0; s < kSteps; ++s) values.push_back(0.5f * static_cast<float>(first_row + r) + 0.75f * s - 1.0f);
    return cyxwiz::Tensor(std::vector<size_t>{rows, kSteps, 1}, values.data());
}

// The host reference over every real element of the batches: the masked
// squared and absolute errors, their count.
struct Reference {
    double squared = 0.0, absolute = 0.0;
    size_t count = 0;
};
Reference Worked(const std::vector<PaddedRows>& batches, bool log1p) {
    Reference out;
    size_t first_row = 0;
    for (const auto& batch : batches) {
        for (size_t r = 0; r < batch.rows; ++r) {
            for (size_t s = 0; s < static_cast<size_t>(batch.lengths[r]); ++s) {
                const float prediction = 0.5f * static_cast<float>(first_row + r) + 0.75f * s - 1.0f;
                const float duration = static_cast<float>(batch.durations[r * kSteps + s]);
                const double error = prediction - (log1p ? std::log1p(duration) : duration);
                out.squared += error * error;
                out.absolute += std::abs(error);
                ++out.count;
            }
        }
        first_row += batch.rows;
    }
    return out;
}

const std::vector<std::string> kNoTags;

// One pass through the step's own functions (TrainingPassBatches, AddStepLoss,
// PassMetrics), as training, validation and Run Test take it.
cyxwiz::PassMetrics Pass(const cyxwiz::TrainingConfiguration& config, cyxwiz::Loss& loss,
                         const std::vector<PaddedRows>& data) {
    PaddedBatches batcher(data);
    cyxwiz::TrainingPassBatches batches(batcher, config);
    cyxwiz::PassMetrics metrics(config, kNoTags, false);
    cyxwiz::TrainingStepInput step;
    size_t first_row = 0;
    while (batches.Next(step)) {
        Check(step.target_lengths != nullptr && step.target_lengths->MaxLength() == kSteps,
              "the step carries the target part's lengths");
        cyxwiz::AddStepLoss(loss, Predictions(step.size, first_row), step, metrics, true);
        first_row += step.size;
    }
    metrics.Read("test", "test");
    return metrics;
}

// The pass's loss is the loss over every real element (each batch weighed by
// its real elements, not its rows), Sum the sum; MAE and RMSE over the same
// elements; log(1 + target) on the device; then a step without lengths reads
// every element again.
void CheckPassOverRealElements() {
    const std::vector<PaddedRows> data = {kFirst, kSecond};
    const Reference plain = Worked(data, false);
    Check(plain.count == 9, "the reference counts 9 real steps");

    const auto config = MaskedConfig();
    auto mean = cyxwiz::BuildLossFromConfig(config);
    const auto pass = Pass(config, *mean, data);
    Check(Near(pass.Loss(cyxwiz::Reduction::Mean), plain.squared / plain.count),
          "the pass's mean is over every real element (" + std::to_string(pass.Loss(cyxwiz::Reduction::Mean)) +
              ", worked " + std::to_string(plain.squared / plain.count) + ")");
    Check(pass.totals.regression_values == plain.count, "the metrics count the real elements");
    Check(Near(pass.Mae(), plain.absolute / plain.count) && Near(pass.Rmse(), std::sqrt(plain.squared / plain.count)),
          "MAE and RMSE are over the real elements");

    const auto summed_config = MaskedConfig({{"reduction", "sum"}});
    auto sum = cyxwiz::BuildLossFromConfig(summed_config);
    Check(Near(Pass(summed_config, *sum, data).Loss(cyxwiz::Reduction::Sum), plain.squared),
          "a Sum loss's pass is the sum over every real element");

    const Reference logged = Worked(data, true);
    const auto log_config = MaskedConfig({{cyxwiz::kLossTargetsParameter, cyxwiz::kLossTargetsLog1p}});
    auto log_loss = cyxwiz::BuildLossFromConfig(log_config);
    const auto log_pass = Pass(log_config, *log_loss, data);
    Check(Near(log_pass.Loss(cyxwiz::Reduction::Mean), logged.squared / logged.count) &&
              Near(log_pass.Mae(), logged.absolute / logged.count),
          "targets log1p: the loss and MAE are against log(1 + durations)");

    // The same loss on a step without lengths, after the masked ones: every
    // element counts, as for a loss that never had lengths (ruling Q2).
    const std::vector<float> values = {1.0f, 2.0f, 3.0f, 4.0f};
    const cyxwiz::Tensor predictions(std::vector<size_t>{2, 2}, values.data());
    const std::vector<float> wanted = {0.0f, 2.0f, 5.0f, 1.0f};
    cyxwiz::Batch rows;
    rows.size = 2;
    rows.labels = cyxwiz::Tensor(std::vector<size_t>{2, 2}, wanted.data());
    cyxwiz::TrainingStepInput plain_step;
    plain_step.batch = &rows;
    plain_step.targets = &rows.labels;
    plain_step.size = 2;
    const float after = cyxwiz::StepLossForward(*mean, predictions, plain_step).ReadData<float>()[0];
    auto fresh = cyxwiz::BuildLossFromConfig(config);
    const float never = fresh->Forward(predictions, rows.labels).ReadData<float>()[0];
    Check(after == never, "a step without lengths after masked ones reads every element");
    std::cout << "  a pass is over every real element (mean, sum, MAE, RMSE, log1p)\n";
}

// Gradient accumulation over two batches of 4 and 5 real steps is one step
// on the two together. Mean uses the device denominator over all real
// elements. Sum passes the unscaled accumulated gradients to the optimizer.
void CheckAccumulationIsOneBatch(const std::string& reduction) {
    const fs::path work = fs::temp_directory_path() /
                          ("cyxwiz_masked_regression_" +
                           std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    const auto run = [&work, &reduction](std::vector<PaddedRows> data, int accumulation, const std::string& name) {
        auto config = MaskedConfig({{"reduction", reduction}});
        config.grad_accum_steps = accumulation;
        config.model_seed = 251;
        config.shuffle = false;
        config.epochs = 1;
        config.batch_size = 5;
        config.train_ratio = 1.0f;
        config.val_ratio = 0.0f;
        config.test_ratio = 0.0f;
        config.save_best_checkpoint = false;
        config.early_stopping_patience = 0;
        config.log_interval = 0;
        config.checkpoint_dir = (work / name).string();
        auto batcher = std::make_shared<PaddedBatches>(std::move(data));
        cyxwiz::RoleBatcherFactory factory = [batcher](const cyxwiz::TrainingConfiguration&, int) {
            cyxwiz::RoleBatchers batchers;
            batchers.train = batcher;
            return batchers;
        };
        auto executor = std::make_unique<cyxwiz::TrainingExecutor>(config, cyxwiz::RunBatchers::RolesFrom(factory));
        executor->Train(1, 5, nullptr, nullptr, nullptr);
        const auto metrics = executor->GetMetrics();
        Check(metrics.terminal_status == "completed" && metrics.optimizer_step_count == 1,
              name + ": the run completes in one optimizer step (" + metrics.terminal_status + ", " +
                  std::to_string(metrics.optimizer_step_count) + " steps)");
        auto model = executor->ReleaseModel();
        Check(model != nullptr, name + ": the model is kept");
        return std::make_pair(metrics.train_loss, model->GetParameters());
    };
    const auto compare = [](const auto& accumulated, const auto& direct, const std::string& what) {
        Check(Near(accumulated.first, direct.first), what + ": same epoch loss (" +
                  std::to_string(accumulated.first) + ", " + std::to_string(direct.first) + ")");
        const auto& window = accumulated.second;
        const auto& together = direct.second;
        Check(window.size() == together.size() && !window.empty(), what + ": same parameter count");
        for (const auto& [name, value] : window) {
            const auto found = together.find(name);
            Check(found != together.end() && found->second.Shape() == value.Shape(), what + ": " + name + " shape");
            const float* a = value.template ReadData<float>();
            const float* b = found->second.template ReadData<float>();
            for (size_t i = 0; i < value.NumElements(); ++i)
                Check(Near(a[i], b[i]), what + ": " + name + "[" + std::to_string(i) + "] (" +
                          std::to_string(a[i]) + ", " + std::to_string(b[i]) + ")");
        }
    };
    const auto together = run({Together()}, 1, "together");
    compare(run({kFirst, kSecond}, 2, "window"), together, reduction + " window");
    if (reduction == "mean") {
        const PaddedRows empty{1, {0.1f, -0.2f, 0.3f}, {0, 0, 0}, {0}};
        compare(run({empty, kFirst, kSecond}, 4, "partial"), together, "zero-weight batch in a short window");
        const auto zero = run({empty}, 1, "zero");
        Check(zero.first == 0.f, "all-padding regression yields zero loss");
        compare(run({empty, empty}, 2, "all_padding"), zero, "all-padding regression window");
    }
    std::error_code ec;
    fs::remove_all(work, ec);
    std::cout << "  " << reduction << " gradient accumulation over two batches is one step on both\n";
}

}  // namespace

int main() {
    if (!cyxwiz::test::BeginTrainingOracleTest("test_masked_regression_training")) return 1;
    std::cout << "masked regression training\n";
    CheckPassOverRealElements();
    CheckAccumulationIsOneBatch("mean");
    CheckAccumulationIsOneBatch("sum");
    const std::string device_problem = cyxwiz::test::TrainingDeviceProblem();
    Check(device_problem.empty(), "all training runs on the requested device: " + device_problem);
    std::cout << "masked regression training tests passed\n";
    return 0;
}
