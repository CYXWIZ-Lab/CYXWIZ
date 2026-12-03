#include "../src/core/crash_run_recorder.h"
#include "../src/core/data_registry.h"
#include "../src/core/dataset_base.h"
#include "../src/core/debug_run_paths.h"
#include "../src/core/execution_device_context.h"
#include "../src/core/execution_device_preferences.h"
#include "../src/core/training_executor.h"
#include "../src/core/training_trace_collector.h"
#include "route_qualification_test_fixture.h"

#include <cyxwiz/device.h>

#include <algorithm>
#include <cstdint>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

void Check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        std::exit(1);
    }
}

class LifecycleDataset final : public cyxwiz::Dataset {
public:
    LifecycleDataset() {
        cyxwiz::SplitConfig split;
        split.train_ratio = 1.0f;
        split.val_ratio = 0.0f;
        split.test_ratio = 0.0f;
        split.shuffle = false;
        SetSplit(split);
    }

    size_t Size() const override {
        return samples_.size();
    }

    std::pair<std::vector<float>, int> GetItem(
        size_t index) const override {
        return {samples_.at(index), labels_.at(index)};
    }

    cyxwiz::DatasetInfo GetInfo() const override {
        cyxwiz::DatasetInfo info;
        info.name = "legacy_lifecycle_dataset";
        info.shape = {2};
        info.num_samples = samples_.size();
        info.num_classes = 2;
        info.train_count = samples_.size();
        info.is_loaded = true;
        return info;
    }

private:
    const std::vector<std::vector<float>> samples_ = {
        {0.0f, 0.0f},
        {0.1f, 0.2f},
        {0.2f, 0.1f},
        {0.8f, 0.9f},
        {0.9f, 0.8f},
        {1.0f, 1.0f},
    };
    const std::vector<int> labels_ = {0, 0, 0, 1, 1, 1};
};

cyxwiz::TrainingConfiguration MakeConfig(
    const std::filesystem::path& checkpoint_dir) {
    cyxwiz::TrainingConfiguration config;
    config.dataset_name = "legacy_lifecycle_dataset";
    config.input_size = 2;
    config.input_shape = {2};
    config.output_size = 2;
    config.loss_type = gui::NodeType::CrossEntropyLoss;
    config.optimizer_type = gui::NodeType::SGD;
    config.learning_rate = 0.01f;
    config.train_ratio = 1.0f;
    config.val_ratio = 0.0f;
    config.test_ratio = 0.0f;
    config.has_data_split = true;
    config.shuffle = false;
    config.num_workers = 0;
    config.batch_size = 2;
    config.epochs = 1;
    config.log_interval = 0;
    config.save_best_checkpoint = false;
    config.early_stopping_patience = 0;
    config.strict_execution = true;
    config.checkpoint_dir = checkpoint_dir.string();

    cyxwiz::CompiledLayer dense;
    dense.type = gui::NodeType::Dense;
    dense.units = 2;
    config.layers.push_back(dense);
    return config;
}

// Host-built batchers over the DatasetHandle (TOFIX242 2.3d): training no
// longer reads DatasetHandle datasets (the Engine refuses them), so the
// lifecycle runs on the test's own factory: one split's rows in order, two
// features and a class index each (the DatasetBatcher went with 2.3e).
class HandleRows final : public cyxwiz::IBatcher {
public:
    HandleRows(cyxwiz::DatasetHandle dataset, cyxwiz::DatasetSplit split, size_t batch_size)
        : dataset_(std::move(dataset)), rows_(dataset_.GetSplitIndices(split)), batch_size_(batch_size) {}

    cyxwiz::Batch GetNextBatch() override {
        cyxwiz::Batch batch;
        if (next_ >= rows_.size()) return batch;
        const size_t count = std::min(batch_size_, rows_.size() - next_);
        std::vector<float> features;
        std::vector<int32_t> labels;
        for (size_t i = 0; i < count; ++i) {
            const auto sample = dataset_.GetSample(rows_[next_ + i]);
            features.insert(features.end(), sample.first.begin(), sample.first.end());
            labels.push_back(static_cast<int32_t>(sample.second));
            batch.row_ids.push_back(static_cast<int64_t>(rows_[next_ + i]));
        }
        next_ += count;
        batch.data = cyxwiz::Tensor(std::vector<size_t>{count, 2}, features.data());
        batch.labels = cyxwiz::Tensor(std::vector<size_t>{count}, labels.data(), cyxwiz::DataType::Int32);
        batch.size = count;
        batch.last = next_ >= rows_.size();
        return batch;
    }
    void Reset() override { next_ = 0; }
    bool IsEpochComplete() const override { return next_ >= rows_.size(); }
    size_t GetNumBatches() const override { return (rows_.size() + batch_size_ - 1) / batch_size_; }
    size_t GetNumSamples() const override { return rows_.size(); }
    void SetNormalization(float, float) override {}
    void SetOneHotEncoding(size_t) override {}
    void SetFlatten(bool) override {}

private:
    cyxwiz::DatasetHandle dataset_;
    std::vector<size_t> rows_;
    size_t batch_size_ = 1;
    size_t next_ = 0;
};

cyxwiz::RoleBatcherFactory HostBatchers(cyxwiz::DatasetHandle dataset) {
    return [dataset](const cyxwiz::TrainingConfiguration&, int batch_size) {
        cyxwiz::RoleBatchers batchers;
        batchers.train = std::make_shared<HandleRows>(dataset, cyxwiz::DatasetSplit::Train, batch_size);
        batchers.dev = std::make_shared<HandleRows>(dataset, cyxwiz::DatasetSplit::Validation, batch_size);
        return batchers;
    };
}

enum class PausedAction {
    Resume,
    Cancel,
};

void CommitCpuPreferencesSelection() {
    const auto result = cyxwiz::CommitExecutionDeviceSelection(
        {cyxwiz::DeviceType::CPU, 0, {}});
    Check(result.committed &&
              result.stage ==
                  cyxwiz::DeviceSelectionTransactionStage::Complete &&
              result.status ==
                  cyxwiz::DeviceSelectionTransactionStatus::Committed &&
              result.activation.success &&
              result.activation.execution_validated &&
              result.activation.effective_type == cyxwiz::DeviceType::CPU &&
              result.activation.effective_device_id == 0,
          "Preferences must verify and commit exact ArrayFire CPU device 0");
}

void CheckPausedLifecycle(
    const cyxwiz::DatasetHandle& dataset,
    const std::filesystem::path& work_dir,
    PausedAction action) {
    const bool cancel = action == PausedAction::Cancel;
    const std::string action_name = cancel ? "cancel" : "resume";
    CommitCpuPreferencesSelection();
    cyxwiz::TrainingExecutor executor(
        MakeConfig(work_dir / action_name), cyxwiz::RunBatchers::RolesFrom(HostBatchers(dataset)));
    std::atomic<int> batch_callback_count{0};
    std::atomic<bool> pause_requested{false};
    cyxwiz::TrainingMetrics final_metrics;
    int completion_callback_count = 0;
    std::exception_ptr training_error;

    std::thread training_thread([&]() {
        try {
            executor.Train(
                1,
                2,
                [&](int, int batch, int, float, float) {
                    ++batch_callback_count;
                    if (batch == 1) {
                        executor.Pause();
                        pause_requested.store(true);
                    }
                },
                nullptr,
                [&](const cyxwiz::TrainingMetrics& metrics) {
                    ++completion_callback_count;
                    final_metrics = metrics;
                });
        } catch (...) {
            training_error = std::current_exception();
        }
    });

    const auto deadline = std::chrono::steady_clock::now() +
        std::chrono::seconds(10);
    while (!pause_requested.load() &&
           std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    if (!pause_requested.load() || !executor.IsPaused()) {
        executor.Stop();
        training_thread.join();
        Check(false, "legacy pause/" + action_name +
                         " should reach the paused state");
    }

    const auto paused_metrics = executor.GetMetrics();
    std::this_thread::sleep_for(std::chrono::milliseconds(250));
    const auto stable_metrics = executor.GetMetrics();
    Check(paused_metrics.current_batch == 1 &&
              paused_metrics.optimizer_step_count == 1 &&
              stable_metrics.current_batch == 1 &&
              stable_metrics.optimizer_step_count == 1 &&
              batch_callback_count.load() == 1,
          "legacy pause/" + action_name +
              " must not advance or duplicate work while paused");

    if (cancel) {
        executor.Stop();
    } else {
        executor.Resume();
    }
    training_thread.join();

    Check(training_error == nullptr,
          "legacy pause/" + action_name + " should not throw");
    Check(completion_callback_count == 1,
          "legacy pause/" + action_name +
              " should invoke completion exactly once");
    Check(!final_metrics.is_training && !final_metrics.is_paused &&
              final_metrics.is_complete,
          "legacy pause/" + action_name +
              " should close lifecycle state");

    if (cancel) {
        Check(batch_callback_count.load() == 1 &&
                  final_metrics.current_batch == 1 &&
                  final_metrics.optimizer_step_count == 1,
              "legacy cancellation must not consume another batch");
        Check(final_metrics.current_epoch == 1 &&
                  final_metrics.last_executed_epoch == 0 &&
                  final_metrics.loss_history.empty() &&
                  final_metrics.terminal_status == "cancelled" &&
                  final_metrics.terminal_reason == "user_cancelled",
              "legacy cancellation must preserve partial-epoch truth");
    } else {
        Check(batch_callback_count.load() == 3 &&
                  final_metrics.current_batch == 3 &&
                  final_metrics.optimizer_step_count == 3,
              "legacy resume must consume all three batches exactly once");
        Check(final_metrics.current_epoch == 1 &&
                  final_metrics.last_executed_epoch == 1 &&
                  final_metrics.loss_history.size() == 1 &&
                  final_metrics.terminal_status == "completed" &&
                  final_metrics.terminal_reason == "completed_all_epochs",
              "legacy resume must preserve completed terminal truth");
    }

    const auto trace = cyxwiz::TrainingTraceCollector::Instance().Snapshot();
    Check(trace.execution_platform == "arrayfire" &&
              trace.requested_backend == "arrayfire_cpu" &&
              trace.requested_device_id == 0 &&
              trace.effective_backend == "arrayfire_cpu" &&
              trace.effective_device_id == 0,
          "legacy lifecycle must retain the exact requested/effective CPU "
          "route identity");
    Check(trace.requested_qualification_evidence_available &&
              trace.requested_route_qualified &&
              trace.effective_qualification_evidence_available &&
              trace.effective_route_qualified &&
              trace.activation_succeeded && trace.execution_validated &&
              !trace.selection_fallback_applied &&
              trace.preflight_stage == "complete",
          "legacy lifecycle must retain certified exact-route preflight "
          "truth without selection fallback");
    Check(trace.execution_policy == "strict",
          "legacy lifecycle must retain the strict execution policy");
}

void CheckRuntimeFailureLifecycle(
    const cyxwiz::DatasetHandle& dataset,
    const std::filesystem::path& work_dir) {
    CommitCpuPreferencesSelection();
    cyxwiz::TrainingExecutor executor(
        MakeConfig(work_dir / "runtime-failure"), cyxwiz::RunBatchers::RolesFrom(HostBatchers(dataset)));
    constexpr const char* reason =
        "injected_legacy_dataset_lifecycle_failure";
    int completion_callback_count = 0;
    bool threw = false;
    try {
        executor.Train(
            1,
            2,
            [](int, int, int, float, float) {
                throw std::runtime_error(
                    "injected_legacy_dataset_lifecycle_failure");
            },
            nullptr,
            [&](const cyxwiz::TrainingMetrics&) {
                ++completion_callback_count;
            });
    } catch (const std::runtime_error& error) {
        threw = std::string(error.what()).find(reason) != std::string::npos;
    }

    const auto metrics = executor.GetMetrics();
    Check(threw, "legacy runtime failure should propagate to the caller");
    Check(completion_callback_count == 0,
          "legacy runtime failure must not invoke completion");
    Check(metrics.is_complete && !metrics.is_training &&
              !metrics.is_paused && metrics.current_epoch == 1 &&
              metrics.last_executed_epoch == 0 &&
              metrics.terminal_status == "failed" &&
              metrics.terminal_reason.find(reason) != std::string::npos,
          "legacy runtime failure should preserve exact terminal truth");

    const auto crash_run = cyxwiz::CrashRunRecorder::LoadLastRun();
    Check(crash_run.has_value() && crash_run->status == "failed" &&
              crash_run->terminal_reason == metrics.terminal_reason &&
              crash_run->failure_reason == metrics.terminal_reason &&
              crash_run->epoch == 1 &&
              crash_run->last_executed_epoch == 0,
          "legacy runtime failure should persist exact debug-run truth");

    const auto trace = cyxwiz::TrainingTraceCollector::Instance().Snapshot();
    Check(trace.available && trace.status == "failed",
          "legacy runtime failure should terminate the trace as failed");
    int terminal_event_count = 0;
    for (const auto& event : trace.recent_events) {
        if (event.stage == "TrainingTerminal" &&
            event.status == "failed" &&
            event.terminal_reason == metrics.terminal_reason) {
            ++terminal_event_count;
        }
    }
    Check(terminal_event_count == 1,
          "legacy runtime failure should record one terminal event");
}

// Each sample names its dataset row (TOFIX242 2.1f): a shuffled pass serves
// every row once, and the features of a batch row are that row's sample.
} // namespace

int main() {
    namespace fs = std::filesystem;
    const auto nonce = std::chrono::steady_clock::now()
                           .time_since_epoch()
                           .count();
    const fs::path work_dir = fs::temp_directory_path() /
        ("cyxwiz_legacy_dataset_lifecycle_" + std::to_string(nonce));
    fs::create_directories(work_dir);
    const cyxwiz::ScopedDebugRunRootOverrideForTesting debug_root(
        work_dir / "debug_runs");

    const auto activation =
        cyxwiz::Device(cyxwiz::DeviceType::CPU, 0).ActivateExact(true);
    Check(activation.success && activation.execution_validated,
          "legacy lifecycle harness requires exact ArrayFire CPU activation");
    cyxwiz::test::InstallQualifiedRouteSnapshot();

    auto underlying = std::make_shared<LifecycleDataset>();
    cyxwiz::DatasetHandle dataset(
        underlying, "legacy_lifecycle_dataset");
    Check(dataset.IsValid() && dataset.Size(cyxwiz::DatasetSplit::Train) == 6,
          "legacy lifecycle fixture must expose six training samples");

    CheckPausedLifecycle(dataset, work_dir, PausedAction::Resume);
    CheckPausedLifecycle(dataset, work_dir, PausedAction::Cancel);
    CheckRuntimeFailureLifecycle(dataset, work_dir);

    fs::remove_all(work_dir);
    std::cout << "Legacy DatasetHandle lifecycle contracts passed\n";
    return 0;
}
