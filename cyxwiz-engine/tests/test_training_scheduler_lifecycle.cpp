#include "../src/core/arrow_dataset.h"
#include "../src/core/training_checkpoint.h"
#include "../src/core/debug_run_paths.h"
#include "../src/core/execution_device_context.h"
#include "../src/core/execution_device_preferences.h"
#include "../src/core/training_executor.h"
#include "../src/core/training_trace_collector.h"
#include "route_qualification_test_fixture.h"

#include <cyxwiz/device.h>
#include <cyxwiz/optimizers/sgd.h>
#include <cyxwiz/optimizers/adam.h>
#include <cyxwiz/optimizers/gradient_clipping.h>
#include <cyxwiz/scheduler.h>

#include <arrow/api.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace {

void Check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        std::exit(1);
    }
}

void CheckNear(double actual,
               double expected,
               double tolerance,
               const std::string& message) {
    if (std::abs(actual - expected) > tolerance) {
        std::cerr << "FAIL: " << message << " actual=" << actual
                  << " expected=" << expected << '\n';
        std::exit(1);
    }
}

std::shared_ptr<arrow::Array> FinishFloatArray(
    const std::vector<float>& values) {
    arrow::FloatBuilder builder;
    for (float value : values) {
        const auto status = builder.Append(value);
        Check(status.ok(), status.ToString());
    }

    std::shared_ptr<arrow::Array> array;
    const auto status = builder.Finish(&array);
    Check(status.ok(), status.ToString());
    return array;
}

std::shared_ptr<cyxwiz::ArrowDataset> MakeDataset() {
    auto schema = arrow::schema({
        arrow::field("x0", arrow::float32()),
        arrow::field("x1", arrow::float32()),
        arrow::field("label", arrow::float32()),
    });
    auto table = arrow::Table::Make(
        schema,
        {
            FinishFloatArray({0.0f, 0.1f, 0.9f, 1.0f, 0.2f, 0.8f}),
            FinishFloatArray({0.0f, 0.2f, 0.8f, 1.0f, 0.1f, 0.9f}),
            FinishFloatArray({0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 1.0f}),
        },
        6);
    return std::make_shared<cyxwiz::ArrowDataset>(
        std::move(table), "scheduler_lifecycle");
}

cyxwiz::TrainingConfiguration MakeConfig(
    const std::filesystem::path& checkpoint_dir) {
    cyxwiz::TrainingConfiguration config;
    config.dataset_name = "scheduler_lifecycle";
    config.input_size = 2;
    config.input_shape = {2};
    config.output_size = 2;
    config.loss_type = gui::NodeType::CrossEntropyLoss;
    config.optimizer_type = gui::NodeType::SGD;
    config.learning_rate = 0.08f;
    // Train the first two thirds, Validation the rest, in file order (the cut
    // a run without a Data Split once got; it is now the seeded rule at its
    // three shares, so the cut is asked for).
    config.train_ratio = 0.67f;
    config.val_ratio = 0.33f;
    config.test_ratio = 0.0f;
    config.dataset_roles.policy.shuffle = false;
    config.shuffle = false;
    config.num_workers = 0;
    config.batch_size = 2;
    config.save_best_checkpoint = false;
    config.early_stopping_patience = 0;
    config.log_interval = 0;
    config.checkpoint_dir = checkpoint_dir.string();

    cyxwiz::CompiledLayer dense;
    dense.type = gui::NodeType::Dense;
    dense.units = 2;
    config.layers.push_back(dense);
    return config;
}

void SelectStrictArrayFireCpu() {
    const auto devices = cyxwiz::Device::GetAvailableDevices();
    const auto cpu = std::find_if(
        devices.begin(), devices.end(), [](const cyxwiz::DeviceInfo& device) {
            return device.type == cyxwiz::DeviceType::CPU;
        });
    Check(cpu != devices.end(),
          "scheduler lifecycle requires an ArrayFire CPU route");
    cyxwiz::test::InstallQualifiedRouteSnapshot(devices);
    cyxwiz::ClearPendingExecutionDeviceSelection();
    cyxwiz::SetPendingExecutionDeviceSelection(
        cyxwiz::DeviceType::CPU, cpu->device_id);
    cyxwiz::ClearSessionExecutionPolicy();
    cyxwiz::SetSessionExecutionPolicy(
        cyxwiz::ExecutionPolicy::Strict);
}

cyxwiz::TrainingMetrics Run(
    cyxwiz::TrainingExecutor& executor,
    int epochs) {
    SelectStrictArrayFireCpu();
    cyxwiz::TrainingMetrics final_metrics;
    int completion_count = 0;
    executor.Train(
        epochs,
        2,
        nullptr,
        nullptr,
        [&](const cyxwiz::TrainingMetrics& metrics) {
            final_metrics = metrics;
            ++completion_count;
        });
    Check(completion_count == 1,
          "scheduler lifecycle run should complete exactly once");
    Check(final_metrics.terminal_status == "completed" &&
              final_metrics.terminal_reason == "completed_all_epochs",
          "scheduler lifecycle run should complete all epochs");
    return final_metrics;
}

void TestEpochSchedulerFamilyBindings() {
    struct Case {
        std::string name;
        cyxwiz::TrainingSchedulerSpec specification;
        double expected_initial_lr;
        double expected_epoch_one_lr;
    };
    const std::vector<Case> cases = {
        {"ExponentialLR",
         cyxwiz::ExponentialLRSchedulerSpec{0.5},
         0.08,
         0.04},
        {"CosineAnnealingLR",
         cyxwiz::CosineAnnealingLRSchedulerSpec{2, 0.0},
         0.08,
         0.04},
        {"LinearWarmupLR",
         cyxwiz::LinearWarmupLRSchedulerSpec{2, 0.08, 0.0},
         0.0,
         0.04},
    };

    for (const auto& test_case : cases) {
        cyxwiz::SGDOptimizer optimizer(0.08);
        cyxwiz::TrainingSchedulerController controller(
            test_case.specification);
        std::string error;
        Check(controller.Attach(optimizer, std::nullopt, error),
              test_case.name + " should attach: " + error);
        Check(controller.GetCadence() ==
                  cyxwiz::TrainingSchedulerCadence::CompletedEpoch,
              test_case.name + " should use completed-epoch cadence");
        CheckNear(optimizer.GetLearningRate(),
                  test_case.expected_initial_lr,
                  1.0e-12,
                  test_case.name + " initial learning rate");

        Check(!controller.OnOptimizerStep().stepped &&
                  !controller.OnOptimizerStep().stepped,
              test_case.name +
                  " should not advance at optimizer-update boundaries");
        const auto epoch_advance =
            controller.OnEpochCompleted(std::nullopt);
        Check(epoch_advance.ok && epoch_advance.stepped,
              test_case.name + " should advance after a completed epoch");
        CheckNear(epoch_advance.learning_rate,
                  test_case.expected_epoch_one_lr,
                  1.0e-12,
                  test_case.name + " epoch-one learning rate");

        cyxwiz::TrainingSchedulerResumeState state;
        Check(controller.ExportResumeState(state, error),
              test_case.name + " should export lifecycle state: " + error);
        Check(state.completed_epochs == 1 &&
                  state.completed_optimizer_steps == 2 &&
                  state.scheduler_state.last_step == 1,
              test_case.name + " should retain exact lifecycle cursors");
    }
}

void TestExplicitResumeRequiresSchedulerState() {
    auto config = MakeConfig(
        std::filesystem::temp_directory_path() /
        "cyxwiz_training_scheduler_invalid_resume");
    cyxwiz::TrainingExecutor executor(config, cyxwiz::RunBatchers::Table(MakeDataset(), "label"));
    cyxwiz::TrainingSchedulerResumeState incomplete_resume;
    incomplete_resume.completed_epochs = 2;
    incomplete_resume.completed_optimizer_steps = 4;
    std::string error;
    Check(!executor.ConfigureScheduler(
              cyxwiz::StepLRSchedulerSpec{1, 0.5},
              incomplete_resume,
              error),
          "explicit scheduler resume should reject a missing backend state");
    Check(error.find("scheduler state") != std::string::npos,
          "incomplete scheduler resume should explain the missing state");
}

void TestEpochCadencePersistedResume(
    const std::shared_ptr<cyxwiz::ArrowDataset>& dataset,
    const std::filesystem::path& work_dir) {
    auto config = MakeConfig(work_dir / "source-checkpoints");
    cyxwiz::TrainingExecutor source(config, cyxwiz::RunBatchers::Table(dataset, "label"));
    std::string error;
    Check(source.ConfigureScheduler(
              cyxwiz::StepLRSchedulerSpec{1, 0.5}, error),
          "StepLR configuration should be accepted: " + error);

    const auto source_metrics = Run(source, 2);
    Check(source_metrics.optimizer_step_count == 4,
          "two epochs should perform four optimizer updates");
    Check(source_metrics.scheduler_step_count == 2,
          "StepLR should advance once per completed epoch");
    Check(source_metrics.learning_rate_history.size() == 2,
          "StepLR should record one LR value per scheduler advance");
    CheckNear(source_metrics.learning_rate_history[0], 0.04, 1.0e-8,
              "StepLR epoch 1 learning rate");
    CheckNear(source_metrics.learning_rate_history[1], 0.02, 1.0e-8,
              "StepLR epoch 2 learning rate");

    const auto source_state = source.ExportSchedulerResumeState(error);
    Check(source_state.has_value(),
          "StepLR lifecycle state should export: " + error);
    Check(source_state->completed_epochs == 2 &&
              source_state->completed_optimizer_steps == 4 &&
              source_state->scheduler_state.last_step == 2,
          "StepLR lifecycle state should retain absolute cursors");

    // Through a checkpoint's scheduler.json (training_checkpoint.h).
    const auto loaded = cyxwiz::SchedulerResumeStateFromJson(
        cyxwiz::SchedulerResumeStateJson(*source_state), error);
    Check(loaded.has_value(), "StepLR state should read back from scheduler.json: " + error);
    cyxwiz::SGDOptimizer payload_optimizer(
        static_cast<double>(config.learning_rate));
    cyxwiz::StepLR payload_scheduler(&payload_optimizer, 1, 0.5);
    Check(payload_scheduler.ImportState(loaded->scheduler_state, error),
          "StepLR state from scheduler.json should import: " + error);
    const cyxwiz::TrainingSchedulerResumeState& resume_state = *loaded;

    auto resumed_config = MakeConfig(work_dir / "resumed-checkpoints");
    cyxwiz::TrainingExecutor resumed(resumed_config, cyxwiz::RunBatchers::Table(dataset, "label"));
    Check(resumed.ConfigureScheduler(
              cyxwiz::StepLRSchedulerSpec{1, 0.5},
              resume_state,
              error),
          "persisted StepLR resume should be accepted: " + error);

    const auto resumed_metrics = Run(resumed, 1);
    Check(resumed_metrics.optimizer_step_count == 2 &&
              resumed_metrics.scheduler_step_count == 1,
          "resumed run should report only newly executed update/scheduler work");
    Check(resumed_metrics.learning_rate_history.size() == 1,
          "resumed StepLR run should record one new LR value");
    CheckNear(resumed_metrics.learning_rate_history.front(), 0.01, 1.0e-8,
              "resumed StepLR should continue at absolute epoch 3");

    const auto resumed_state = resumed.ExportSchedulerResumeState(error);
    Check(resumed_state.has_value(),
          "resumed StepLR state should export: " + error);
    Check(resumed_state->completed_epochs == 3 &&
              resumed_state->completed_optimizer_steps == 6 &&
              resumed_state->scheduler_state.last_step == 3,
          "resumed StepLR should advance absolute lifecycle cursors");
}

void TestPlateauUsesValidationCadenceOnly(
    const std::shared_ptr<cyxwiz::ArrowDataset>& dataset,
    const std::filesystem::path& work_dir) {
    auto config = MakeConfig(work_dir / "plateau-checkpoints");
    config.validation_freq = 2;
    cyxwiz::TrainingExecutor executor(config, cyxwiz::RunBatchers::Table(dataset, "label"));
    std::string error;
    Check(executor.ConfigureScheduler(
              cyxwiz::ReduceLROnPlateauSchedulerSpec{
                  "min", 0.5, 10, 1.0e-4, 0.0},
              error),
          "ReduceLROnPlateau configuration should be accepted: " + error);

    const auto metrics = Run(executor, 3);
    Check(metrics.optimizer_step_count == 6,
          "plateau run should perform six optimizer updates");
    Check(metrics.scheduler_step_count == 2 &&
              metrics.learning_rate_history.size() == 2,
          "plateau scheduler should advance only on validation epochs 2 and 3");

    const auto state = executor.ExportSchedulerResumeState(error);
    Check(state.has_value(),
          "plateau lifecycle state should export: " + error);
    Check(state->completed_epochs == 3 &&
              state->completed_optimizer_steps == 6 &&
              state->scheduler_state.last_step == 3,
          "plateau state should retain the last validation epoch and run cursors");
}

void TestPlateauSkipsEmptyValidationPartition(
    const std::shared_ptr<cyxwiz::ArrowDataset>& dataset,
    const std::filesystem::path& work_dir) {
    auto config = MakeConfig(work_dir / "empty-validation-checkpoints");
    // Every row trains: no validation share (the shares are normalised, so a
    // validation share left beside train 1.0 would still take rows).
    config.train_ratio = 1.0f;
    config.val_ratio = 0.0f;
    config.validation_freq = 1;
    cyxwiz::TrainingExecutor executor(config, cyxwiz::RunBatchers::Table(dataset, "label"));
    std::string error;
    Check(executor.ConfigureScheduler(
              cyxwiz::ReduceLROnPlateauSchedulerSpec{
                  "min", 0.5, 10, 1.0e-4, 0.0},
              error),
          "empty-validation plateau configuration should be accepted: " +
              error);

    const auto metrics = Run(executor, 2);
    Check(metrics.val_sample_count == 0,
          "empty-validation fixture should expose zero validation samples");
    Check(metrics.scheduler_step_count == 0 &&
              metrics.learning_rate_history.empty(),
          "plateau scheduler must not advance on a fabricated empty metric");

    const auto state = executor.ExportSchedulerResumeState(error);
    Check(state.has_value(),
          "empty-validation plateau state should export: " + error);
    Check(state->completed_epochs == 2 &&
              state->completed_optimizer_steps == 6 &&
              state->scheduler_state.last_step == 0,
          "empty-validation plateau state should retain run cursors without "
          "a scheduler step");
}

void TestOneCycleUsesRealOptimizerUpdates(
    const std::shared_ptr<cyxwiz::ArrowDataset>& dataset,
    const std::filesystem::path& work_dir) {
    auto config = MakeConfig(work_dir / "one-cycle-checkpoints");
    config.grad_accum_steps = 3;
    cyxwiz::TrainingExecutor executor(config, cyxwiz::RunBatchers::Table(dataset, "label"));
    std::string error;
    Check(executor.ConfigureScheduler(
              cyxwiz::OneCycleLRSchedulerSpec{
                  0.1, 3, 0.3, 25.0, 10000.0},
              error),
          "OneCycleLR configuration should be accepted: " + error);

    const auto metrics = Run(executor, 3);
    Check(metrics.optimizer_step_count == 3,
          "forced partial accumulation should produce one update per epoch");
    Check(metrics.scheduler_step_count == metrics.optimizer_step_count &&
              metrics.learning_rate_history.size() == 3,
          "OneCycleLR should advance exactly after each real optimizer update");

    const auto state = executor.ExportSchedulerResumeState(error);
    Check(state.has_value(),
          "OneCycleLR lifecycle state should export: " + error);
    Check(state->completed_epochs == 3 &&
              state->completed_optimizer_steps == 3 &&
              state->scheduler_state.last_step == 3,
          "OneCycleLR state should match completed epoch/update truth");

    const auto trace = cyxwiz::TrainingTraceCollector::Instance().Snapshot();
    int scheduler_events = 0;
    for (const auto& event : trace.recent_events) {
        if (event.stage == "TrainingScheduler.Advance") {
            ++scheduler_events;
        }
    }
    Check(scheduler_events == metrics.scheduler_step_count,
          "trace scheduler events should reconcile with TrainingMetrics");
    Check(trace.requested_backend == "arrayfire_cpu" &&
              trace.effective_backend == "arrayfire_cpu",
          "scheduler lifecycle trace should preserve exact CPU route identity");
}

void TestBestCheckpointRestoresSchedulerCursor(
    const std::shared_ptr<cyxwiz::ArrowDataset>& dataset,
    const std::filesystem::path& work_dir) {
    auto config = MakeConfig(work_dir / "best-checkpoints");
    config.save_best_checkpoint = true;
    cyxwiz::TrainingExecutor executor(config, cyxwiz::RunBatchers::Table(dataset, "label"));
    std::string error;
    Check(executor.ConfigureScheduler(
              cyxwiz::StepLRSchedulerSpec{1, 0.0}, error),
          "best-checkpoint StepLR configuration should be accepted: " +
              error);

    const auto metrics = Run(executor, 3);
    Check(metrics.last_executed_epoch == 3 &&
              metrics.restored_checkpoint_epoch == 1,
          "run history should retain epoch 3 while the active model restores "
          "the frozen epoch-1 checkpoint");
    Check(metrics.scheduler_step_count == 3 &&
              metrics.learning_rate_history.size() == 3,
          "scheduler metrics should retain all executed scheduler work");

    const auto state = executor.ExportSchedulerResumeState(error);
    Check(state.has_value(),
          "restored best scheduler state should export: " + error);
    Check(state->completed_epochs == 1 &&
              state->completed_optimizer_steps == 2 &&
              state->scheduler_state.last_step == 1,
          "active scheduler cursor should align with the restored best model");
}

// Graph training recipe (optimizer node, tofix112 2026-09-25): per-update
// warmup + cosine schedule attached from the real batch count, global-norm
// clipping and AdamW weight-decay exclusions.
double ExpectedWarmupCosine(int update, int warmup, int total, double peak, double min_ratio) {
    update = std::max(1, std::min(update, total));
    if (update <= warmup) return peak * update / warmup;
    const double floor = peak * min_ratio;
    const double progress = static_cast<double>(update - warmup) / (total - warmup);
    return floor + (peak - floor) * 0.5 * (1.0 + std::cos(3.14159265358979323846 * progress));
}

void TestGraphLearningRateScheduleAndRecipe(
    const std::shared_ptr<cyxwiz::ArrowDataset>& dataset,
    const std::filesystem::path& work_dir) {
    auto config = MakeConfig(work_dir / "graph-schedule-checkpoints");
    config.optimizer_type = gui::NodeType::AdamW;
    config.weight_decay = 0.01f;
    config.weight_decay_exclude = "norms_and_biases";
    config.lr_schedule = "warmup_cosine";
    config.warmup_ratio = 0.25f;
    config.min_lr_ratio = 0.1f;
    config.grad_clip_norm = 0.05f;
    cyxwiz::TrainingExecutor executor(config, cyxwiz::RunBatchers::Table(dataset, "label"));
    const auto metrics = Run(executor, 4);
    // 4 training rows, batch 2: 2 updates per epoch, 8 in total, warmup 2.
    Check(metrics.optimizer_step_count == 8, "graph schedule run should make 8 updates");
    Check(metrics.learning_rate_history.size() == 8,
          "warmup_cosine should advance after every optimizer update");
    for (int n = 1; n <= 8; ++n) {
        CheckNear(metrics.learning_rate_history[n - 1],
                  ExpectedWarmupCosine(n + 1, 2, 8, static_cast<double>(0.08f), static_cast<double>(0.1f)), 1e-9,
                  "warmup_cosine rate after update " + std::to_string(n));
    }
    Check(metrics.grad_norm > 0.0f, "grad_clip_norm should record the gradient norm");

    {
        // lr_schedule one_cycle: torch 2.10 OneCycleLR(max_lr=float32(0.08), total_steps=8, pct_start=0.25,
        // cycle_momentum=False), the rate after each optimizer.step() + scheduler.step(). The eighth is past the
        // cycle's last value (step 7) and no update uses it; torch extrapolates the cosine there.
        auto cycle_config = MakeConfig(work_dir / "one-cycle-graph-checkpoints");
        cycle_config.lr_schedule = "one_cycle";
        cycle_config.warmup_ratio = 0.25f;
        cyxwiz::TrainingExecutor cycle(cycle_config, cyxwiz::RunBatchers::Table(dataset, "label"));
        const auto cycled = Run(cycle, 4);
        const double expected[] = {0.07999999821186066,  0.07464103591895575, 0.060000078658893695,
                                   0.04000015910592675,  0.02000023955295981, 0.005359282292897761,
                                   3.199999928474426e-07, 0.005359282292897765};
        Check(cycled.optimizer_step_count == 8 && cycled.learning_rate_history.size() == 8,
              "one_cycle should advance after every optimizer update");
        for (int n = 0; n < 8 && n < static_cast<int>(cycled.learning_rate_history.size()); ++n)
            CheckNear(cycled.learning_rate_history[static_cast<size_t>(n)], expected[n], 1e-9,
                      "one_cycle rate after update " + std::to_string(n + 1));
    }

    // Scheduler unit values, export/import.
    cyxwiz::SGDOptimizer sgd(0.1);
    cyxwiz::WarmupDecayLR schedule(&sgd, 0.1, 10, 110, "cosine", 0.1);
    CheckNear(sgd.GetLearningRate(), 0.01, 1e-12, "first update uses peak / warmup");
    CheckNear(schedule.RateForUpdate(10), 0.1, 1e-12, "end of warmup reaches peak");
    CheckNear(schedule.RateForUpdate(60), 0.01 + 0.09 * 0.5, 1e-12, "cosine midpoint");
    CheckNear(schedule.RateForUpdate(110), 0.01, 1e-12, "cosine ends at the floor");
    cyxwiz::WarmupDecayLR linear(&sgd, 0.1, 0, 100, "linear", 0.0);
    CheckNear(linear.RateForUpdate(50), 0.05, 1e-12, "linear decay midpoint");
    schedule.Step(37);
    cyxwiz::SchedulerState state;
    std::string error;
    Check(schedule.ExportState(state, error), "WarmupDecayLR export: " + error);
    cyxwiz::SGDOptimizer other(0.1);
    cyxwiz::WarmupDecayLR restored(&other, 0.1, 10, 110, "cosine", 0.1);
    Check(restored.ImportState(state, error), "WarmupDecayLR import: " + error);
    CheckNear(other.GetLearningRate(), schedule.RateForUpdate(38), 1e-12, "restored schedule continues");
    cyxwiz::WarmupDecayLR mismatched(&other, 0.1, 10, 120, "cosine", 0.1);
    Check(!mismatched.ImportState(state, error), "state for a different schedule must be refused");

    // Global-norm clipping.
    const float values[] = {3.0f, 4.0f};
    std::map<std::string, cyxwiz::Tensor> grads{{"g", cyxwiz::Tensor({2}, values, cyxwiz::DataType::Float32)}};
    const float norm = cyxwiz::ClipGradientsByGlobalNorm(grads, 1.0f);
    CheckNear(norm, 5.0, 1e-5, "global norm before clipping");
    const float* clipped = grads.at("g").Data<float>();
    CheckNear(clipped[0], 0.6, 1e-5, "clipped gradient x");
    CheckNear(clipped[1], 0.8, 1e-5, "clipped gradient y");

    // AdamW no-decay set: with zero gradients only the decay moves weights.
    cyxwiz::AdamWOptimizer adamw(0.1, 0.9, 0.999, 1e-8, 0.5);
    adamw.SetNoDecayParameters({"bias"});
    const float ones[] = {1.0f, 1.0f};
    const float zeros[] = {0.0f, 0.0f};
    std::map<std::string, cyxwiz::Tensor> params{
        {"weight", cyxwiz::Tensor({2}, ones, cyxwiz::DataType::Float32)},
        {"bias", cyxwiz::Tensor({2}, ones, cyxwiz::DataType::Float32)}};
    std::map<std::string, cyxwiz::Tensor> zero_grads{
        {"weight", cyxwiz::Tensor({2}, zeros, cyxwiz::DataType::Float32)},
        {"bias", cyxwiz::Tensor({2}, zeros, cyxwiz::DataType::Float32)}};
    adamw.Step(params, zero_grads);
    CheckNear(params.at("weight").Data<float>()[0], 0.95, 1e-6, "decayed parameter");
    CheckNear(params.at("bias").Data<float>()[0], 1.0, 1e-6, "excluded parameter keeps its value");
}

// Exercise the checkpoint boundaries with scalars, without training billions of batches.
void TestScheduleBoundaries() {
    using namespace cyxwiz;
    constexpr int last = (std::numeric_limits<int>::max)();
    std::string error;
    int failed = 0;
    const auto expect = [&](bool ok, const char* why) {
        if (!ok) {
            ++failed;
            std::cerr << "schedule boundary: " << why << '\n';
        }
    };
    const auto refused = [&](auto call, const char* why) {
        try {
            call();
            expect(false, why);
        } catch (const std::invalid_argument&) {
        } catch (const std::out_of_range&) {
        } catch (const std::overflow_error&) {
        }
    };

    TrainingConfiguration recipe;
    recipe.lr_schedule = "warmup_linear";
    recipe.warmup_ratio = 0.5f;
    refused([&] { OptimizerNodeScheduleSpec(recipe, static_cast<long long>(last) + 1); },
            "too many updates narrowed to int");
    refused([&] { OptimizerNodeScheduleSpec(recipe, 0); }, "zero updates");
    recipe.warmup_ratio = 1.0f;
    refused([&] { OptimizerNodeScheduleSpec(recipe, 10); }, "invalid warmup ratio");
    recipe.lr_schedule = "one_cycle";
    recipe.warmup_ratio = 0;
    refused([&] { OptimizerNodeScheduleSpec(recipe, -1); }, "negative cycle length");

    SGDOptimizer opt(0.1);
    SchedulerState saved;
    WarmupDecayLR warm(&opt, 0.1, 1, last, "linear", 0.25);
    warm.Step(last);
    expect(std::abs(warm.GetLR() - 0.025) < 1e-12, "last warmup update restarted the schedule");
    Check(warm.ExportState(saved, error), "warmup state");
    warm.Reset();
    expect(warm.ImportState(saved, error) && std::abs(opt.GetLearningRate() - 0.025) < 1e-12,
           "warmup restore overflowed at the last update");

    opt.SetLearningRate(0.1);
    StepLR step(&opt, 1, 1e20);
    refused([&] { step.Step(2); }, "scheduled rate above Float32");
    expect(step.ExportState(saved, error) && saved.last_step == 0 && opt.GetLearningRate() == 0.1,
           "rate rejection moved the optimizer or scheduler");
    saved.current_learning_rate = 1e-100;
    expect(!step.ImportState(saved, error), "restored nonzero rate rounded to zero");
    saved.current_learning_rate = 1e100;
    expect(!step.ImportState(saved, error), "restored rate above Float32");
    opt.SetLearningRate(0.1);
    refused([&] { OneCycleLR cycle(&opt, 1.0, 20, 0.3, 1e-100); }, "cycle division overflow");
    opt.SetLearningRate(0.1);
    ReduceLROnPlateau plateau(&opt, "min", 0.5, 0, 0.0, 0.2);
    plateau.Step(1, 1.0f);
    plateau.Step(2, 1.0f);
    expect(plateau.GetLR() == 0.1 && opt.GetLearningRate() == 0.1, "plateau raised its own rate above the optimizer");
    Check(plateau.ExportState(saved, error), "plateau state");
    saved.values["num_bad_epochs"] = 1;
    expect(!plateau.ImportState(saved, error), "bad epoch count greater than patience");
    saved.values["num_bad_epochs"] = static_cast<double>(last) + 1;
    expect(!plateau.ImportState(saved, error), "bad epoch count outside int range");

    opt.SetLearningRate(0.1);
    TrainingSchedulerController controller(StepLRSchedulerSpec{1, 1.0});
    TrainingSchedulerResumeState state;
    Check(controller.Attach(opt, std::nullopt, error) && controller.ExportResumeState(state, error),
          "controller setup");
    state.completed_epochs = state.completed_optimizer_steps = state.scheduler_state.last_step = last;
    const auto encoded = nlohmann::json::parse(SchedulerResumeStateJson(state));
    for (const auto& invalid : std::vector<nlohmann::json>{-1, 1.5, 4294967297ULL, true, "3"}) {
        auto corrupt = encoded;
        corrupt["completed_optimizer_steps"] = invalid;
        expect(!SchedulerResumeStateFromJson(corrupt.dump(), error), "invalid scheduler JSON counter");
        corrupt = encoded;
        corrupt["state"]["last_step"] = invalid;
        expect(!SchedulerResumeStateFromJson(corrupt.dump(), error), "invalid scheduler JSON last_step");
    }
    const auto valid = SchedulerResumeStateFromJson(encoded.dump(), error);
    Check(valid && controller.Restore(*valid, error), "restore last representable cursors");
    expect(!controller.OnOptimizerStep().ok && controller.GetCompletedOptimizerSteps() == last,
           "optimizer cursor wrapped");
    expect(!controller.OnEpochCompleted(std::nullopt).ok && controller.GetCompletedEpochs() == last,
           "epoch cursor wrapped");
    Check(failed == 0, "optimizer schedule boundary checks");
}

}  // namespace

int main() {
    namespace fs = std::filesystem;
    const fs::path work_dir =
        fs::temp_directory_path() / "cyxwiz_training_scheduler_lifecycle";
    fs::remove_all(work_dir);
    fs::create_directories(work_dir);
    const cyxwiz::ScopedDebugRunRootOverrideForTesting debug_root(
        work_dir / "debug_runs");

    const auto dataset = MakeDataset();
    TestScheduleBoundaries();
    TestEpochSchedulerFamilyBindings();
    TestExplicitResumeRequiresSchedulerState();
    TestEpochCadencePersistedResume(dataset, work_dir);
    TestPlateauUsesValidationCadenceOnly(dataset, work_dir);
    TestPlateauSkipsEmptyValidationPartition(dataset, work_dir);
    TestOneCycleUsesRealOptimizerUpdates(dataset, work_dir);
    TestBestCheckpointRestoresSchedulerCursor(dataset, work_dir);
    TestGraphLearningRateScheduleAndRecipe(dataset, work_dir);

    fs::remove_all(work_dir);
    std::cout << "Training scheduler lifecycle passed\n";
    return 0;
}
