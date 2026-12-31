// Training-core regression for count-weighted device gradient windows.
#include "../src/core/gradient_window_weights.h"
#include "../src/core/training_executor.h"
#include "algorithms/arrayfire_backend_utils.h"
#include "oracle/training_oracle_test.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

void CheckGradientWindowOracle();

namespace {

using cyxwiz::DataType;
using cyxwiz::Tensor;
using cyxwiz::training_detail::NextGradientWeights;

void Check(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}

Tensor Mass(float value) { return Tensor({1}, &value, DataType::Float32); }

int reads = 0;
void CountRead(const cyxwiz::ArrayFireHostSyncEvent&) { ++reads; }

void CheckShares() {
    constexpr float limit = (std::numeric_limits<float>::max)();
    constexpr float huge = 1.5e38f;
    constexpr float inf = std::numeric_limits<float>::infinity();
    constexpr float nan = std::numeric_limits<float>::quiet_NaN();
    const float old[] = {huge, huge, limit, -limit, nan, inf};
    const float now[] = {huge, -huge, limit, -limit, 0.f, 0.f};
    const Tensor a({6}, old, DataType::Float32), b({6}, now, DataType::Float32);
    Tensor result, host_result, absent, new_key, empty;
    {
        const cyxwiz::ScopedArrayFireHostSyncObserver observer(&CountRead);
        const auto first = NextGradientWeights(Mass(3), nullptr, false);
        const auto second = NextGradientWeights(Mass(1), &first.total, false);
        const af::array prior = first.ScaleCurrent(a.GetSemanticArray());
        prior.eval();
        const af::array mixed = second.Combine(prior, b.GetSemanticArray());
        mixed.eval();
        result = Tensor::FromSemanticArray(mixed, {6});
        const auto host = cyxwiz::training_detail::NextHostGradientWeights(1.f, 3.0);
        host_result = Tensor::FromSemanticArray(host.Combine(prior, b.GetSemanticArray()), {6});
        // A parameter can be missing from either backward pass.
        const auto one = Mass(1).GetSemanticArray();
        absent = Tensor::FromSemanticArray(second.ScalePrevious(one), {1});
        new_key = Tensor::FromSemanticArray(second.ScaleCurrent(one), {1});
        const auto zero = NextGradientWeights(Mass(0), nullptr, false);
        const auto zeros = NextGradientWeights(Mass(0), &zero.total, false);
        empty = Tensor::FromSemanticArray(zeros.Combine(one, one), {1});
        Check(reads == 0, "device accumulation downloaded a count or gradient");
    }
    const float* v = result.ReadData<float>();
    Check(std::abs(v[0] / huge - 1.f) < 2e-6f && std::abs(v[1] / huge - 0.5f) < 2e-6f,
          "a finite gradient overflowed when weighted by a row count");
    Check(std::abs(v[2] / limit - 1.f) < 2e-6f && std::abs(v[3] / limit + 1.f) < 2e-6f,
          "a mean at the Float32 limit must stay finite");
    Check(std::isnan(v[4]) && std::isinf(v[5]), "nonfinite input gradients must stay visible");
    const float* h = host_result.ReadData<float>();
    Check(std::equal(v, v + 4, h, [](float a, float b) { return std::abs(b / a - 1.f) < 2e-6f; }) &&
              std::isnan(h[4]) && std::isinf(h[5]),
          "host-counted gradients must use the same bounded mean");
    const auto wide = cyxwiz::training_detail::NextHostGradientWeights(limit, limit);
    Check(wide.total > limit && wide.current == 0.5f && wide.previous == 0.5f,
          "finite host counts must not overflow when combined");
    Check(absent.ReadData<float>()[0] == 0.75f && new_key.ReadData<float>()[0] == 0.25f,
          "a skipped parameter must still share the window denominator");
    // 2^24 + 1 rounds down in Float32. Two independent ratios can
    // then give 1 and 2^-24, overflowing a mean of two finite maxima.
    const float large = 16777216.f;
    for (float first_count : {large, 1.f, 2.f, 5.f}) {
        const float second_count = first_count == 1.f ? large : 1.f;
        const auto first = NextGradientWeights(Mass(first_count), nullptr, false);
        const auto weights = NextGradientWeights(Mass(second_count), &first.total, false);
        const auto max_value = Mass(limit).GetSemanticArray();
        const auto both = Tensor::FromSemanticArray(weights.Combine(max_value, max_value), {1});
        const float value = both.ReadData<float>()[0];
        Check(std::isfinite(value) && std::abs(value / limit - 1.f) < 2e-6f,
              "unequal counts must keep a finite mean near Float32 maximum");
        const auto smaller = Tensor::FromSemanticArray(
            first_count <= second_count ? weights.previous : weights.current, {1});
        Check(smaller.ReadData<float>()[0] > 0.f, "retain the smaller contribution in either arrival order");
    }
    Check(empty.ReadData<float>()[0] == 0.f, "an empty window contributes zero");
}

// 29 rows at 3 rows per microbatch make two full windows of four, then
// a window of two. The ignored rows give neighbouring batches unequal mass.
class Rows final : public cyxwiz::IBatcher {
public:
    Rows(size_t batch, bool marked, bool regression)
        : batch_(batch), marked_(marked), regression_(regression) {}
    cyxwiz::Batch GetNextBatch() override {
        cyxwiz::Batch result;
        if (next_ == kRows) return result;
        result.size = std::min(batch_, kRows - next_);
        std::vector<float> data;
        std::vector<int32_t> labels;
        std::vector<float> targets;
        for (size_t i = 0; i < result.size; ++i, ++next_) {
            const int row = static_cast<int>(next_);
            result.row_ids.push_back(row);
            data.push_back((row % 7 - 3) * 0.25f);
            data.push_back(((row * 5) % 11 - 5) * 0.125f);
            if (regression_) targets.push_back(0.25f * (row % 5));
            else labels.push_back(row % 6 == 1 ? -100 : (row + row / 3) % 3);
        }
        result.data = Tensor({result.size, 2}, data.data(), DataType::Float32);
        result.labels = regression_ ? Tensor({result.size, 1}, targets.data(), DataType::Float32)
                                    : Tensor({result.size}, labels.data(), DataType::Int32);
        // The unmarked run changes residency within a window, in both
        // directions. Its result must still agree with a full batch.
        if (!regression_ && !marked_ && next_ == 2 * batch_) {
            const auto device_ids = result.labels.GetSemanticArray();
            result.labels.SetFromSemanticArray(device_ids, {result.size});
            Check(!result.labels.HasCurrentHostData(), "mixed window needs device-only labels");
        }
        result.last = marked_ && next_ == kRows;
        return result;
    }
    void Reset() override { next_ = 0; }
    bool IsEpochComplete() const override { return next_ == kRows; }
    size_t GetNumBatches() const override { return (kRows + batch_ - 1) / batch_; }
    size_t GetNumSamples() const override { return kRows; }
    bool HasPhase(cyxwiz::BatcherPhase phase) const override { return phase == cyxwiz::BatcherPhase::Train; }
    void SetRoleTransform(const cyxwiz::RoleTransform&) override {}
    void SetFlatten(bool) override {}

private:
    static constexpr size_t kRows = 29;
    size_t batch_;
    bool marked_;
    bool regression_;
    size_t next_ = 0;
};

struct Run {
    double loss, accuracy;
    std::map<std::string, Tensor> parameters;
};

Run Train(gui::NodeType optimizer, int accumulation, bool marked, const std::filesystem::path& work,
          bool regression = false) {
    cyxwiz::TrainingConfiguration config;
    config.is_valid = true;
    config.input_size = 2;
    config.input_shape = {2};
    config.output_size = regression ? 1 : 3;
    config.loss_type = regression ? gui::NodeType::MSELoss : gui::NodeType::CrossEntropyLoss;
    config.loss_params["reduction"] = "mean";
    if (!regression) config.loss_params["ignore_index"] = "-100";
    config.optimizer_type = optimizer;
    config.learning_rate = 0.01f;
    config.momentum = 0.f;
    config.grad_accum_steps = accumulation;
    config.model_seed = 87;
    config.shuffle = false;
    config.epochs = 1;
    config.batch_size = 12 / accumulation;
    config.train_ratio = 1.f;
    config.val_ratio = config.test_ratio = 0.f;
    config.save_best_checkpoint = false;
    config.early_stopping_patience = 0;
    config.strict_execution = true;
    config.log_interval = 1;
    config.checkpoint_dir = work.string();
    cyxwiz::CompiledLayer dense;
    dense.type = gui::NodeType::Dense;
    dense.units = regression ? 1 : 3;
    config.layers = {dense};
    auto batcher = std::make_shared<Rows>(config.batch_size, marked, regression);
    const auto factory = [batcher](const cyxwiz::TrainingConfiguration&, int) {
        cyxwiz::RoleBatchers batchers;
        batchers.train = batcher;
        return batchers;
    };
    auto executor = std::make_unique<cyxwiz::TrainingExecutor>(config, cyxwiz::RunBatchers::RolesFrom(factory));
    executor->Train(1, config.batch_size, nullptr, nullptr, nullptr);
    const auto metrics = executor->GetMetrics();
    Check(metrics.terminal_status == "completed" && metrics.optimizer_step_count == 3,
          "expected two complete updates and one partial update: " + metrics.terminal_reason);
    auto model = executor->ReleaseModel();
    Check(model != nullptr, "trained model missing");
    return {metrics.train_loss, metrics.train_accuracy, model->GetParameters()};
}

void Compare(const Run& expected, const Run& actual, const std::string& name) {
    Check(std::abs(expected.loss - actual.loss) < 2e-5 && expected.accuracy == actual.accuracy,
          name + " loss or accuracy differs from whole batches");
    Check(!expected.parameters.empty() && expected.parameters.size() == actual.parameters.size(),
          name + " parameter count mismatch");
    double largest = 0;
    for (const auto& [key, expected_tensor] : expected.parameters) {
        const Tensor& observed = actual.parameters.at(key);
        Check(observed.Shape() == expected_tensor.Shape() && observed.GetDataType() == DataType::Float32,
              name + " shape or dtype mismatch for " + key);
        const auto* a = expected_tensor.ReadData<float>();
        const auto* b = observed.ReadData<float>();
        for (size_t i = 0; i < observed.NumElements(); ++i) {
            const auto error = std::abs(static_cast<double>(a[i]) - b[i]);
            Check(error <= 2e-6 + 2e-5 * std::abs(a[i]), name + " parameter mismatch for " + key);
            largest = std::max(largest, error);
        }
    }
    std::cout << name << " max absolute parameter error " << largest << "\n";
}

}  // namespace

int main() try {
    if (!cyxwiz::test::BeginTrainingOracleTest("test_gradient_window")) return 1;
    CheckShares();
    const auto root = std::filesystem::temp_directory_path() /
        ("cyxwiz_gradient_window_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    for (const auto opt : {gui::NodeType::SGD, gui::NodeType::Adam}) {
        const std::string name = opt == gui::NodeType::SGD ? "SGD" : "Adam";
        const auto direct = Train(opt, 1, true, root / name / "direct");
        Compare(direct, Train(opt, 4, true, root / name / "marked"), name + " marked");
        Compare(direct, Train(opt, 4, false, root / name / "flush"), name + " flush");
    }
    // Unmasked MSE obtains its denominator from the host batch size.
    const auto mse = Train(gui::NodeType::SGD, 1, true, root / "mse_direct", true);
    Compare(mse, Train(gui::NodeType::SGD, 4, false, root / "mse_flush", true), "host MSE flush");
    CheckGradientWindowOracle();
    const auto problem = cyxwiz::test::TrainingDeviceProblem();
    Check(problem.empty(), problem);
    std::cout << "Gradient window tests passed\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << "FAIL: " << e.what() << "\n";
    return 1;
}
