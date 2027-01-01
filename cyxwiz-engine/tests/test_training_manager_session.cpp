#include "../src/core/arrow_dataset.h"
#include "../src/core/audio_manifest.h"
#include "../src/core/node_executors/text_tokenizer_operator.h"
#include "../src/core/sparse_feature_dataset.h"
#include "../src/core/sparse_feature_dataset_cache.h"
#include "../src/core/sha256_digest.h"
#include "../src/gui/engine_graph_training_dispatch.h"
#include "audio_file_test_util.h"
#include <opencv2/imgcodecs.hpp>
#include "../src/core/data_registry.h"
#include "../src/core/graph_training_prep.h"
#include <fstream>
#include "../src/core/backward_history.h"
#include "../src/core/studio_restart.h"
#include "../src/core/parquet_backed_dataset.h"
#include <arrow/io/file.h>
#include <parquet/arrow/writer.h>
#include "../src/core/async_task_manager.h"
#include "../src/core/crash_run_recorder.h"
#include "../src/core/debug_run_paths.h"
#include "../src/core/runtime_truth_query.h"
#include "../src/core/test_executor.h"
#include "../src/core/training_checkpoint.h"
#include "../src/core/training_manager.h"
#include "../src/core/training_recipe.h"
#include "../src/core/training_trace_collector.h"
#include "../src/core/training_activity.h"
#include "../src/gui/panels/training_plot_panel.h"
#include "route_qualification_test_fixture.h"
#include "../src/core/execution_device_preferences.h"

#include <arrow/api.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <iostream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace {

// Train starts tables through an Arrow recipe (training_recipe.h).
bool StartArrow(cyxwiz::TrainingManager& manager, cyxwiz::TrainingConfiguration config,
                std::shared_ptr<cyxwiz::ArrowDataset> dataset, const std::string& label, int epochs, int batch_size,
                std::weak_ptr<cyxwiz::TrainingPlotPanel> panel, std::function<void(bool)> callback = nullptr) {
    return manager.StartTrainingRecipe(cyxwiz::ArrowTrainingRecipe(std::move(dataset), label), std::move(config),
                                       epochs, batch_size, panel, std::move(callback));
}
std::string expected_backend;

void Check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        std::exit(1);
    }
}

std::shared_ptr<arrow::Array> FinishFloatArray(
    const std::vector<float>& values) {
    arrow::FloatBuilder builder;
    for (float value : values) {
        Check(builder.Append(value).ok(), "failed to append float fixture");
    }
    std::shared_ptr<arrow::Array> array;
    Check(builder.Finish(&array).ok(), "failed to finish float fixture");
    return array;
}

std::shared_ptr<arrow::Array> FinishIntArray(
    const std::vector<int32_t>& values) {
    arrow::Int32Builder builder;
    for (int32_t value : values) {
        Check(builder.Append(value).ok(), "failed to append label fixture");
    }
    std::shared_ptr<arrow::Array> array;
    Check(builder.Finish(&array).ok(), "failed to finish label fixture");
    return array;
}

std::shared_ptr<cyxwiz::ArrowDataset> MakeDataset() {
    auto schema = arrow::schema({
        arrow::field("x0", arrow::float32()),
        arrow::field("x1", arrow::float32()),
        arrow::field("label", arrow::int32()),
    });
    auto table = arrow::Table::Make(schema, {
        FinishFloatArray({0.0f, 0.1f, 0.2f, 0.8f, 0.9f, 1.0f}),
        FinishFloatArray({0.0f, 0.2f, 0.1f, 0.9f, 0.8f, 1.0f}),
        FinishIntArray({0, 0, 0, 1, 1, 1}),
    }, 6);
    return std::make_shared<cyxwiz::ArrowDataset>(
        table, "training_manager_session");
}

cyxwiz::TrainingConfiguration MakeConfig(
    const std::filesystem::path& checkpoint_dir) {
    cyxwiz::TrainingConfiguration config;
    config.is_valid = true;
    config.dataset_name = "training_manager_session";
    config.input_size = 2;
    config.input_shape = {2};
    config.output_size = 2;
    config.loss_type = gui::NodeType::CrossEntropyLoss;
    config.optimizer_type = gui::NodeType::SGD;
    config.learning_rate = 0.01f;
    config.train_ratio = 2.0f / 3.0f;
    config.val_ratio = 1.0f / 3.0f;
    config.test_ratio = 0.0f;
    config.has_data_split = true;
    config.dataset_roles.policy.shuffle = false;  // the split in file order (it once followed config.shuffle)
    config.shuffle = false;
    config.num_workers = 0;
    config.prefetch_factor = 0;
    config.batch_size = 2;
    config.epochs = 1;
    config.log_interval = 1;
    config.validation_freq = 1;
    config.save_best_checkpoint = false;
    config.early_stopping_patience = 0;
    config.checkpoint_dir = checkpoint_dir.string();
    config.target.primary_column = "label";
    config.dataset_roles.train.label_column = "label";

    cyxwiz::CompiledLayer dense;
    dense.type = gui::NodeType::Dense;
    dense.units = 2;
    config.layers.push_back(dense);
    return config;
}

#include "studio_reader_restart.inl"

bool WaitFor(const std::function<bool()>& predicate,
             std::chrono::milliseconds timeout) {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (std::chrono::steady_clock::now() < deadline) {
        cyxwiz::AsyncTaskManager::Instance().ProcessCompletedCallbacks();
        if (predicate()) {
            return true;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    cyxwiz::AsyncTaskManager::Instance().ProcessCompletedCallbacks();
    return predicate();
}

std::shared_ptr<cyxwiz::AsyncTask> WaitForTerminalTask(
    cyxwiz::TrainingManager& manager,
    cyxwiz::AsyncTaskManager& tasks,
    uint64_t task_id,
    const std::string& session_name) {
    Check(WaitFor([&] { return !manager.IsTrainingActive(); },
                  std::chrono::seconds(60)),
          session_name + " should finish within the timeout");
    manager.WaitForTrainingStop();
    Check(WaitFor([&] {
              const auto task = tasks.GetTask(task_id);
              return task &&
                  (task->GetState() == cyxwiz::TaskState::Completed ||
                   task->GetState() == cyxwiz::TaskState::Failed ||
                   task->GetState() == cyxwiz::TaskState::Cancelled);
          }, std::chrono::seconds(10)),
          session_name + " task should publish a terminal state");
    return tasks.GetTask(task_id);
}

void CheckTerminalTrace(const cyxwiz::TrainingMetrics& metrics,
                        const std::string& expected_status) {
    const auto trace = cyxwiz::TrainingTraceCollector::Instance().Snapshot();
    Check(trace.available && trace.status == expected_status,
          "debugger trace should publish the expected terminal status");
    Check(!trace.effective_backend.empty() && trace.execution_validated,
          "debugger trace should publish validated effective backend truth");
    if (!expected_backend.empty()) {
        Check(trace.effective_backend == expected_backend && trace.requested_backend == expected_backend,
              "worker must use the requested test backend");
    }

    const std::string expected_terminal_stage =
        expected_status == "early_stopped"
        ? "EarlyStopped"
        : "TrainingTerminal";
    int terminal_events = 0;
    for (const auto& event : trace.recent_events) {
        if (event.stage == expected_terminal_stage &&
            event.status == metrics.terminal_status &&
            event.terminal_reason == metrics.terminal_reason) {
            ++terminal_events;
            Check(event.epoch == metrics.current_epoch,
                  "debugger terminal event should preserve final epoch");
        }
    }
    Check(terminal_events == 1,
          "debugger trace should contain one canonical terminal event");

    const auto crash_run = cyxwiz::CrashRunRecorder::LoadLastRun();
    Check(crash_run.has_value(),
          "manager session should persist debug-run evidence");
    Check(crash_run->status == metrics.terminal_status &&
              crash_run->terminal_reason == metrics.terminal_reason,
          "debug-run status and reason should match manager metrics");
    Check(crash_run->last_executed_epoch == metrics.last_executed_epoch,
          "debug-run executed epoch should match manager metrics");
    Check(crash_run->checkpoint_used == metrics.checkpoint_used &&
              crash_run->restored_checkpoint_epoch ==
                  metrics.restored_checkpoint_epoch &&
              crash_run->restored_checkpoint_step ==
                  metrics.restored_checkpoint_step &&
              crash_run->active_model_provenance ==
                  metrics.active_model_provenance,
          "debug-run checkpoint provenance should match manager metrics");
}

} // namespace

int main(int argc, char** argv) {
    namespace fs = std::filesystem;

    if (argc == 4) {
        const std::string backend = argv[1], action = argv[2], kind = argv[3];
        Check(backend == "cpu" || backend == "cuda" || backend == "opencl", "backend");
        Check(action == "record" || action == "verify", "mode");
        Check(kind == "image" || kind == "audio" || kind == "sequence" || kind == "stream" || kind == "sparse", "reader");
        auto root = fs::temp_directory_path() / ("cyxwiz_reader_restart_" + backend + "_" + kind);
        if (action == "record") fs::remove_all(root);
        fs::create_directories(root / "private");
        const cyxwiz::ScopedDebugRunRootOverrideForTesting isolated(root / "private");
        cyxwiz::test::InstallQualifiedRouteSnapshot();
        const auto type = backend == "cpu" ? cyxwiz::DeviceType::CPU :
            backend == "cuda" ? cyxwiz::DeviceType::CUDA : cyxwiz::DeviceType::OPENCL;
        const auto active = cyxwiz::Device(type,0).ActivateExact(true);
        Check(active.success && active.execution_validated,"activate replay device");
        cyxwiz::CommitExecutionDeviceSelectionState({type,0,{}});
        TestReaderRestart(root,kind,action == "record");
        return 0;
    }

    const auto work_dir = fs::temp_directory_path() /
        "cyxwiz_training_manager_session";
    fs::remove_all(work_dir);
    fs::create_directories(work_dir);
    const cyxwiz::ScopedDebugRunRootOverrideForTesting debug_root(
        work_dir / "debug_runs");
    {
        cyxwiz::TrainingPlotPanel panel;
        panel.SetPreparationState(true);
        panel.SetPreparationFailed("Route check", true);
        Check(panel.GetStatusSnapshot().preparation_failed && panel.ClearVerifiedDeviceFailure(),
              "an authorized route releases a device-only preparation refusal");
        const auto idle = panel.GetStatusSnapshot();
        Check(!idle.preparation_failed && !idle.is_preparing && !idle.is_training &&
              idle.terminal_status.empty() && idle.status_message.empty() &&
              idle.terminal_reason.empty() && !panel.ClearVerifiedDeviceFailure(),
              "verification clears the dashboard and viewport without starting a run");
        panel.SetPreparationFailed("Route check", true);
        panel.SetPreparationFailed("Missing column");
        Check(!panel.ClearVerifiedDeviceFailure() && panel.GetStatusSnapshot().status_message=="Missing column",
              "late verification cannot erase a newer data error");
        panel.SetPreparationFailed("Route check", true);
        panel.SetPreparationState(true, "Loading");
        Check(!panel.ClearVerifiedDeviceFailure() && panel.GetStatusSnapshot().is_preparing,
              "a new preparation owns its status");
    }
    {
        namespace bh=cyxwiz::backward_history;
        bh::Pass pass;
        pass.run="sample-origin";
        pass.epoch=pass.batch=1;
        pass.rows={15,22,15};
        pass.transforms.push_back({"Gain","Clip","Clip",{"Gain 1","Skipped","Gain 2"}});
        pass.origin={bh::ReaderKind::Audio,0,1};
        bh::Save(pass);
        auto saved=bh::Load(pass.run,1);
        Check(saved && saved->origin.reader==bh::ReaderKind::Audio && saved->origin.stages==1 &&
              saved->rows==pass.rows && saved->transforms[0].decisions[2]=="Gain 2",
              "reader identity and distinct occurrences survive reopening with no pin events");
        pass.epoch=2;
        pass.origin={};
        bh::Save(pass);
        saved=bh::Load(pass.run,2);
        Check(saved && saved->origin.reader==bh::ReaderKind::Unknown && saved->transforms.size()==1,
              "legacy decisions remain readable without guessing the reader");
        pass.epoch=3;
        pass.origin={bh::ReaderKind::Image,0,35};
        pass.transforms.resize(32,pass.transforms.front());
        bh::Save(pass);
        saved=bh::Load(pass.run,3);
        Check(saved && saved->origin.stages==35 && saved->transforms.size()==32,
              "omitted stages remain explicit after saving");
        pass.epoch=4;
        pass.origin.first_draw=99;
        bh::Save(pass);
        saved=bh::Load(pass.run,4);
        Check(saved && saved->origin.reader==bh::ReaderKind::Unknown && saved->rows==pass.rows,
              "reject inconsistent draw offset without discarding valid rows");
    }
    cyxwiz::test::InstallQualifiedRouteSnapshot();
    {
        auto& registry = cyxwiz::DataRegistry::Instance();
        const auto csv = (work_dir / "source.csv").string();
        std::ofstream(csv) << "x,label\n1.5,0\n-3.1,1\n0.3,0\n4.7,1\n";
        std::string status;
        auto load = [&] {
            Check(registry.LoadTabularCSV(csv, "source", true, ',', 0, 0, false, {}, {}, '.', true,
                                          {}, &status, work_dir.string()) ==
                      cyxwiz::DataRegistry::TabularLoadBackend::InMemory, "load replay CSV");
            auto data = registry.GetArrowDataset("source");
            Check(bool(data), "resident CSV reader");
            cyxwiz::TrainingRecipe recipe;
            recipe.replay_inputs.push_back({"source", "train", "label", data, {}});
            cyxwiz::RunIdentity identity;
            identity.dataset_manifest_json = cyxwiz::DataFilesManifestJson({{"source", csv}});
            Check(cyxwiz::IdentifyReplayInputs(identity, recipe).empty(), "bind resident CSV");
            registry.UnregisterTabularDataset("source");
            return std::pair{data->GetMemoryUsage(), identity.dataset_manifest_json};
        };
        const auto first = load();
        const auto cached = load();
        Check(status == "Restored from persistent ingestion cache", "restart must exercise the cache");
        Check(first.first == cached.first, "cached CSV does not change the recorded graph memory field");
        Check(first.second == cached.second, "same prepared CSV values retain replay identity");
        cyxwiz::ResolvedDatasetRoles roles;
        roles.train.label_column = "target";
        roles.dev.dataset_name = "validation";
        roles.dev.externally_supplied = true;
        roles.test.dataset_name = "test";
        roles.test.externally_supplied = true;
        roles.test.label_column = "other";
        cyxwiz::ResolveSuppliedRoleInputs(roles);
        Check(roles.dev.label_column == "target" && roles.test.label_column == "other",
              "restart inherits only missing supplied labels");
        std::ofstream(work_dir / "nullable.csv") << "x,label\n1.5,0\nNA,1\n3.5,0\n";
        for (int attempt = 0; attempt < 2; ++attempt) {
            Check(registry.LoadTabularCSV((work_dir / "nullable.csv").string(), "nullable", true, ',', 0, 0,
                                          false, {"NA"}, {}, '.', true, {}, &status, work_dir.string()) ==
                      cyxwiz::DataRegistry::TabularLoadBackend::InMemory, "nullable CSV reader");
            auto data = registry.GetArrowDataset("nullable");
            Check(data && data->GetArrowTable()->column(0)->chunk(0)->IsNull(1),
                  "preserve real missing values when reloading CSV");
            registry.UnregisterTabularDataset("nullable");
        }
    }
    {
        const auto table=MakeDataset();
        const auto path=(work_dir/"prepared.parquet").string();
        auto file=arrow::io::FileOutputStream::Open(path).ValueOrDie();
        Check(parquet::arrow::WriteTable(*table->GetArrowTable(),arrow::default_memory_pool(),file,2).ok()
              && file->Close().ok(),"write multi-group replay fixture");
        auto stream=cyxwiz::ParquetBackedDataset::Open(path,"table");
        Check(stream && stream->GetNumRowGroups()==3,"streamed fixture has three groups");
        cyxwiz::TrainingRecipe recipe;
        recipe.replay_inputs.push_back({"table","train","label",{},stream});
        cyxwiz::RunIdentity first;
        first.dataset_manifest_json=cyxwiz::DataFilesManifestJson({{"table",path}});
        auto reopened=first;
        Check(cyxwiz::IdentifyReplayInputs(first,recipe).empty() &&
              cyxwiz::IdentifyReplayInputs(reopened,recipe).empty() &&
              first.dataset_fingerprint==reopened.dataset_fingerprint &&
              first.dataset_manifest_json.find("replay_groups")!=std::string::npos,
              "stream evidence is reproducible across restart checks");
        const auto other=(work_dir/"dev.parquet").string();
        fs::copy_file(path,other);
        recipe.replay_inputs.push_back({"held","validation","label",table,{}});
        cyxwiz::RunIdentity pair;
        pair.dataset_manifest_json=cyxwiz::DataFilesManifestJson({{"table",path},{"held",other}});
        auto changed=pair;
        auto prepared_pair = pair;
        auto window_recipe = recipe;
        window_recipe.replay_sequence = "window-reader-settings";
        for (auto& input : window_recipe.replay_inputs) input.kind = "sequence";
        window_recipe.replay_inputs.front().name = "prepared_train";
        Check(cyxwiz::IdentifyReplayInputs(prepared_pair, window_recipe).empty(),
              "match prepared training data and a named supplied file");
        auto ambiguous = pair;
        window_recipe.replay_inputs.back().name = "unknown";
        Check(!cyxwiz::IdentifyReplayInputs(ambiguous, window_recipe).empty(),
              "unknown supplied input cannot authorize a guessed train source");
        Check(cyxwiz::IdentifyReplayInputs(pair,recipe).empty(),"bind a different reader to each supplied role");
        recipe.replay_inputs.back().role="test";
        Check(cyxwiz::IdentifyReplayInputs(changed,recipe).empty() && pair.dataset_fingerprint!=changed.dataset_fingerprint,
              "equal file contents with different roles do not share replay identity");
        recipe.replay_inputs.back().name="table";
        changed.dataset_manifest_json=cyxwiz::DataFilesManifestJson({{"table",path},{"held",other}});
        Check(!cyxwiz::IdentifyReplayInputs(changed,recipe).empty(),"reject ambiguous bindings");
    }

    if (argc == 2) {
        const std::string backend = argv[1];
        Check(backend == "cpu" || backend == "cuda" || backend == "opencl", "backend argument");
        const auto type = backend == "cpu" ? cyxwiz::DeviceType::CPU :
            backend == "cuda" ? cyxwiz::DeviceType::CUDA : cyxwiz::DeviceType::OPENCL;
        const auto activation = cyxwiz::Device(type, 0).ActivateExact(true);
        Check(activation.success && activation.execution_validated, "exact backend activation");
        cyxwiz::CommitExecutionDeviceSelectionState({type, 0, {}});
        expected_backend = cyxwiz::ExecutionDeviceSelectionBackendName(type);
    } else Check(argc == 1, "Usage: test_training_manager_session [cpu|cuda|opencl]");

    auto& tasks = cyxwiz::AsyncTaskManager::Instance();
    tasks.Initialize(1);
    auto& manager = cyxwiz::TrainingManager::Instance();
    manager.ClearTrainedModel();

    // Hold completion open to deterministically expose the restart interval.
    // Release and join before asserting so old code fails without deadlocking.
    std::atomic<bool> completion_entered{false}, release_completion{false};
    manager.SetOnTrainingEnd([&](bool, const cyxwiz::TrainingMetrics&) {
        completion_entered.store(true);
        while (!release_completion.load()) std::this_thread::yield();
    });
    auto restart_config = MakeConfig(work_dir / "restart_checkpoints");
    Check(StartArrow(manager, restart_config, MakeDataset(), "label", 1, 2, {}),
          "restart fixture should start");
    const auto restart_task_id = manager.GetCurrentTaskId();
    const bool reached_completion = WaitFor([&] { return completion_entered.load(); }, std::chrono::seconds(60));
    const bool admission_closed = manager.IsTrainingActive();
    bool restart_rejected = false;
    if (reached_completion && admission_closed) {
        restart_rejected = !StartArrow(manager, restart_config, MakeDataset(), "label", 1, 2, {});
    }
    release_completion.store(true);
    manager.WaitForTrainingStop();
    Check(reached_completion && admission_closed && restart_rejected,
          "training must reject restart until completion and model cleanup finish");
    Check(manager.HasTrainedModel(), "inactive training must expose its preserved model");
    WaitForTerminalTask(manager, tasks, restart_task_id, "restart barrier");
    manager.SetOnTrainingEnd(nullptr);
    manager.ClearTrainedModel();
    std::cout << "PASS: completion barrier rejects premature restart; inactive model is ready\n";

    // While a run trains, the manager's current metrics hold its series so
    // far: the Health of the epochs done (TOFIX242 2.2d). They held none
    // until the run ended, so the Model window's Health and the Dashboard's
    // health warning stayed empty during training.
    {
        std::atomic<int> health_epochs{-1};
        std::atomic<float> samples_per_second{-1.0f};
        std::atomic<int64_t> samples_trained{-1};
        std::atomic<float> report_loss{0.0f};
        manager.SetOnProgress([&](int epoch, float, float) {
            if (epoch != 2) return;
            const cyxwiz::TrainingRunLive live = manager.GetLiveMetrics();
            samples_trained.store(live.samples_trained);
            report_loss.store(live.report_loss);
            health_epochs.store(static_cast<int>(manager.GetCurrentMetrics().health.epochs.size()));
            samples_per_second.store(manager.GetLiveMetrics().samples_per_second);
        });
        Check(StartArrow(manager, MakeConfig(work_dir / "live_series"), MakeDataset(), "label", 3, 2, {}),
              "the live-series run should start");
        WaitForTerminalTask(manager, tasks, manager.GetCurrentTaskId(), "live series");
        manager.SetOnProgress(nullptr);
        manager.ClearTrainedModel();
        Check(health_epochs.load() == 2, "during the run the manager's metrics hold the Health of the 2 epochs done (" +
                                             std::to_string(health_epochs.load()) + ")");
        // The Dashboard's samples per second (TOFIX242 2.2e): the manager's
        // figure was never set, so it read 0 during every run.
        Check(samples_per_second.load() > 0.0f, "during the run the manager reports the samples per second (" +
                                                     std::to_string(samples_per_second.load()) + ")");
        // The canvas's lights start at the first trained rows, and its loss
        // and accuracy labels are the latest Dashboard point: both stayed 0
        // in the manager's record until the run ended.
        Check(samples_trained.load() > 0, "during the run the manager reports the rows trained (" +
                                              std::to_string(samples_trained.load()) + ")");
        Check(report_loss.load() > 0.0f, "during the run the manager reports the latest Dashboard loss (" +
                                             std::to_string(report_loss.load()) + ")");
        std::cout << "PASS: the manager's metrics hold the run's series while it trains\n";
    }

    {
        cyxwiz::TrainingActivity rl(cyxwiz::TrainingActivity::Kind::RL);
        auto& trace = cyxwiz::TrainingTraceCollector::Instance();
        const auto started = trace.RunStartedNs();
        Check(rl && !StartArrow(manager, MakeConfig(work_dir / "rl_busy"), MakeDataset(), "label", 1, 2, {}) &&
              !manager.IsTrainingActive() && started == trace.RunStartedNs(),
              "manager refuses to attach to RL without replacing its trace");
        Check(manager.VerifyReplay("busy", {}, {}, [] { return false; }) ==
                  "Replay requires an idle training runtime.",
              "replay refuses a busy runtime before touching the device or checkpoints");
    }
    {
        using Activity = cyxwiz::TrainingActivity;
        Activity replay(Activity::Kind::Replay);
        Check(replay && !Activity{} && !Activity(Activity::Kind::RL) && !Activity(Activity::Kind::Probe) &&
                  !Activity(Activity::Kind::Replay),
              "replay excludes competing training, probes and other replays");
        Check(!StartArrow(manager, MakeConfig(work_dir / "replay_busy"), MakeDataset(), "label", 1, 2, {}),
              "manager cannot start during replay verification");
    }

    // Neither tracker runs until both recipes have finished. Reading the
    // manager's current result at that point gives both tasks the second error.
    {
        std::atomic<bool> blocked{false}, release{false};
        tasks.RunAsync("Delay training trackers", [&](cyxwiz::LambdaTask& task) {
            blocked = true;
            while (!release.load() && !task.ShouldStop()) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        });
        Check(WaitFor([&] { return blocked.load(); }, std::chrono::seconds(5)),
              "the single task worker is busy");
        auto fail_run = [&](const std::string& reason) {
            const auto recipe = cyxwiz::MakeTrainingRecipe(
                "Delayed tracker", reason,
                [reason](cyxwiz::TrainingConfiguration, int, std::string& error)
                    -> std::unique_ptr<cyxwiz::TrainingExecutor> {
                    error = reason;
                    return nullptr;
                });
            uint64_t id = 0;
            manager.SetOnTrainingEnd([&](bool, const cyxwiz::TrainingMetrics&) {
                id = manager.GetCurrentTaskId();
            });
            Check(manager.StartTrainingRecipe(recipe, MakeConfig(work_dir / reason), 1, 2, {}),
                  "start " + reason);
            Check(WaitFor([&] { return !manager.IsTrainingActive(); }, std::chrono::seconds(10)),
                  "finish " + reason);
            manager.WaitForTrainingStop();
            manager.SetOnTrainingEnd(nullptr);
            const auto trace = cyxwiz::TrainingTraceCollector::Instance().Snapshot();
            Check(trace.status == "failed" && !trace.recent_events.empty() &&
                      trace.recent_events.back().stage == "TrainingTerminal" &&
                      trace.recent_events.back().terminal_reason.find(reason) != std::string::npos,
                  "setup failure closes its own trace before the tracker runs");
            return id;
        };
        const auto first = fail_run("first_recipe_error");
        const auto first_start = cyxwiz::TrainingTraceCollector::Instance().RunStartedNs();
        const auto second = fail_run("second_recipe_error");
        Check(cyxwiz::TrainingTraceCollector::Instance().RunStartedNs() != first_start,
              "a failed setup is never continued as the next run");

        // Do not rely on winning the 100 ms polling race. Freeze the worker
        // and read the same task list the GUI draws at an epoch boundary.
        int live_reads = 0;
        auto provider = cyxwiz::CreateEngineRuntimeTruthProvider();
        manager.SetOnProgress([&](int epoch, float, float) {
            const auto live = manager.GetLiveMetrics();
            const auto id = manager.GetCurrentTaskId();
            const auto device = provider->GetDeviceTruth(true);
            Check(device.inventory_status == "deferred_while_execution_context_is_active",
                  "device inventory stays deferred during training");
            const auto diagnostic = provider->GetCurrentTraining();
            Check(device.active_available && device.active_execution_validated &&
                      device.active_run_id == diagnostic.run_id &&
                      device.active_backend == diagnostic.effective_backend &&
                      device.active_device_id == diagnostic.effective_device_id &&
                      diagnostic.batch == live.current_batch,
                  "compact device query and full training diagnostics agree");
            const auto tracker = tasks.GetTask(id);
            Check(tracker && tracker->GetState() == cyxwiz::TaskState::Pending &&
                      tracker->GetProgress() == 0.0f, "worker has not sampled this run");
            const auto expected = "Epoch " + std::to_string(epoch) + "/2 - batch " +
                                  std::to_string(live.current_batch) + "/" + std::to_string(live.total_batches);
            const auto list = tasks.GetTaskList(0);
            for (const auto& row : list.active) {
                if (row.id != id) continue;
                Check(live.current_batch > 0 && live.current_batch == live.total_batches &&
                          row.state == cyxwiz::TaskState::Running &&
                          row.status_message.find(expected) == 0 && row.progress == epoch * 0.5f,
                      "current callback reaches the GUI while tracker is queued: " + row.status_message);
                ++live_reads;
            }
        });
        Check(StartArrow(manager, MakeConfig(work_dir / "live_tasks"), MakeDataset(), "label", 2, 2, {}),
              "start a run with no tracker worker available");
        manager.WaitForTrainingStop();
        manager.SetOnProgress(nullptr);
        Check(live_reads == 2, "both task list reads report live counters");
        manager.ClearTrainedModel();
        std::cout << "PASS: GUI reads both epochs while task sampling remains at zero\n";
        // A queued tracker does not run its body when cancelled. The real
        // executor must still see the stop before processing the first batch.
        uint64_t pending = 0;
        const auto cancel_pending = cyxwiz::MakeTrainingRecipe(
            "Cancel pending tracker", "Cancel pending tracker",
            [&](cyxwiz::TrainingConfiguration config, int batch_size, std::string& error) {
                auto made = cyxwiz::ArrowTrainingRecipe(MakeDataset(), "label").make(config, batch_size, error);
                pending = manager.GetCurrentTaskId();
                tasks.Cancel(pending);
                return made;
            });
        Check(manager.StartTrainingRecipe(cancel_pending, MakeConfig(work_dir / "pending"), 1, 2, {}),
              "start run with pending tracker");
        manager.WaitForTrainingStop();
        auto& traces = cyxwiz::TrainingTraceCollector::Instance();
        const auto terminal = traces.Snapshot();
        Check(terminal.status == "cancelled", "pre-batch cancellation closes its trace");
        release = true;
        const auto stopped = manager.GetCurrentMetrics();
        Check(stopped.terminal_status == "cancelled" && stopped.last_executed_epoch == 0,
              "task cancellation reaches training before the tracker can start");
        const auto cancelled = WaitForTerminalTask(manager, tasks, pending, "pending tracker");
        Check(cancelled && cancelled->GetState() == cyxwiz::TaskState::Cancelled,
              "the pending task also retires cancelled");
        manager.ClearTrainedModel();
        const auto a = WaitForTerminalTask(manager, tasks, first, "first delayed tracker");
        const auto b = WaitForTerminalTask(manager, tasks, second, "second delayed tracker");
        Check(a && b && a->GetErrorMessage().find("first_recipe_error") != std::string::npos &&
                  b->GetErrorMessage().find("second_recipe_error") != std::string::npos,
              "delayed trackers retain their own terminal reasons");
        const auto after = traces.Snapshot();
        Check(after.status == terminal.status && after.recent_events.size() == terminal.recent_events.size() &&
                  after.warnings == terminal.warnings, "late tasks cannot rewrite the last run");
        std::cout << "PASS: delayed training tasks report their own run's failure\n";
    }

    // The run is made on the training thread (TOFIX242 2.3d): the caller only
    // hands the recipe over, and a make that fails ends the run as a failed
    // training does (it once failed the start, on the caller's thread).
    {
        std::atomic<bool> made_on_caller{true};
        const auto caller = std::this_thread::get_id();
        const auto failing = cyxwiz::MakeTrainingRecipe(
            "Training Model (failing make)", "Training from a recipe that cannot be made",
            [&made_on_caller, caller](cyxwiz::TrainingConfiguration, int, std::string& error)
                -> std::unique_ptr<cyxwiz::TrainingExecutor> {
                made_on_caller.store(std::this_thread::get_id() == caller);
                error = "the test's data cannot be read";
                return nullptr;
            });
        // The end callback holds the run open until its task id is read (the
        // failure ends it at once and clears the id).
        std::atomic<int> failed_ends{0};
        std::atomic<bool> release_end{false};
        manager.SetOnTrainingEnd([&](bool success, const cyxwiz::TrainingMetrics&) {
            if (!success) ++failed_ends;
            while (!release_end.load()) std::this_thread::yield();
        });
        Check(manager.StartTrainingRecipe(failing, MakeConfig(work_dir / "failing_make"), 1, 2, {}),
              "a recipe is handed over without being made on the caller's thread");
        const uint64_t failed_task_id = manager.GetCurrentTaskId();
        release_end.store(true);
        const auto failed_task = WaitForTerminalTask(manager, tasks, failed_task_id, "failing make");
        manager.SetOnTrainingEnd(nullptr);
        const auto failed = manager.GetCurrentMetrics();
        Check(!made_on_caller.load(), "the run is made on the training thread");
        Check(failed.terminal_status == "failed" &&
                  failed.terminal_reason.find("the test's data cannot be read") != std::string::npos,
              "a make that fails ends the run failed, with its reason: " + failed.terminal_reason);
        Check(failed_ends.load() == 1, "the end callback reports the failed run once");
        Check(failed_task && failed_task->GetState() == cyxwiz::TaskState::Failed,
              "the Tasks panel shows the run failed");
        Check(!manager.HasTrainedModel(), "a run that was never made leaves no model in use");
        std::cout << "PASS: the run is made on the training thread; a failed make ends it as failed\n";
    }

    // A stop is never lost (TOFIX242 2.6a, TRN-19): Train once cleared the
    // executor's stop flag, so a Stop that came before Train (the manager
    // publishes the executor, then calls Train) was erased and the run
    // trained every epoch. An executor trains once.
    {
        std::string error;
        auto stopped = cyxwiz::ArrowTrainingRecipe(MakeDataset(), "label")
                           .make(MakeConfig(work_dir / "stopped_before_train"), 2, error);
        Check(stopped != nullptr, "the stopped run is made: " + error);
        int batches = 0;
        stopped->Stop();
        stopped->Train(3, 2, [&](int, int, int, float, float) { ++batches; });
        const auto metrics = stopped->GetMetrics();
        Check(metrics.terminal_status == "cancelled" && batches == 0,
              "a Stop before Train ends the run cancelled before its first epoch (" + metrics.terminal_status +
                  ", " + std::to_string(batches) + " batches)");

        auto once = cyxwiz::ArrowTrainingRecipe(MakeDataset(), "label")
                        .make(MakeConfig(work_dir / "trains_once"), 2, error);
        Check(once != nullptr, "the run is made: " + error);
        int first_batches = 0, second_batches = 0;
        once->Train(1, 2, [&](int, int, int, float, float) { ++first_batches; });
        const auto first = once->GetMetrics();
        once->Train(1, 2, [&](int, int, int, float, float) { ++second_batches; });
        Check(first.terminal_status == "completed" && first_batches > 0 && second_batches == 0 &&
                  once->GetMetrics().terminal_status == "completed",
              "an executor trains once: a second Train is refused (" + std::to_string(second_batches) +
                  " batches)");

        // The manager: a StopTraining while the run is made (no executor to
        // stop yet) reaches the executor when it is published.
        std::atomic<int> manager_epochs{0};
        const auto make_then_stop = cyxwiz::MakeTrainingRecipe(
            "Training Model (stopped while made)", "Training stopped while it was made",
            [&manager](cyxwiz::TrainingConfiguration config, int batch_size, std::string& make_error)
                -> std::unique_ptr<cyxwiz::TrainingExecutor> {
                auto made = cyxwiz::ArrowTrainingRecipe(MakeDataset(), "label").make(config, batch_size, make_error);
                manager.StopTraining();
                return made;
            });
        manager.SetOnProgress([&](int, float, float) { ++manager_epochs; });
        // The end callback holds the run open until its task id is read.
        std::atomic<bool> release_end{false};
        manager.SetOnTrainingEnd([&](bool, const cyxwiz::TrainingMetrics&) {
            while (!release_end.load()) std::this_thread::yield();
        });
        Check(manager.StartTrainingRecipe(make_then_stop, MakeConfig(work_dir / "stopped_while_made"), 3, 2, {}),
              "the run stopped while made starts");
        const uint64_t stopped_task_id = manager.GetCurrentTaskId();
        release_end.store(true);
        WaitForTerminalTask(manager, tasks, stopped_task_id, "stopped while made");
        manager.SetOnTrainingEnd(nullptr);
        manager.SetOnProgress(nullptr);
        const auto stopped_metrics = manager.GetCurrentMetrics();
        Check(stopped_metrics.terminal_status == "cancelled" && manager_epochs.load() == 0 &&
                  stopped_metrics.last_executed_epoch == 0,
              "a StopTraining while the run is made ends it cancelled before epoch 1 (" +
                  stopped_metrics.terminal_status + ", " + std::to_string(manager_epochs.load()) + " epochs)");
        manager.ClearTrainedModel();
        std::cout << "PASS: a stop before Train is kept; an executor trains once\n";
    }

    // A stopped run keeps its best checkpoint, and says where: the windows
    // that use a trained model (Speak, Clean a Recording, Compare Voices) read
    // it from there. The model in use is its state at the stop.
    {
        auto config = MakeConfig(work_dir / "stopped_with_best");
        config.train_ratio = 0.5f;
        config.val_ratio = 1.0f / 6.0f;
        config.test_ratio = 1.0f / 3.0f;
        config.save_best_checkpoint = true;
        manager.SetOnProgress([&](int epoch, float, float) {
            if (epoch >= 2) manager.StopTraining();
        });
        std::atomic<bool> release_end{false};
        manager.SetOnTrainingEnd([&](bool, const cyxwiz::TrainingMetrics&) {
            while (!release_end.load()) std::this_thread::yield();
        });
        Check(manager.StartTrainingRecipe(cyxwiz::ArrowTrainingRecipe(MakeDataset(), "label"), config, 50, 2, {}),
              "the run to stop starts");
        const uint64_t task_id = manager.GetCurrentTaskId();
        release_end.store(true);
        WaitForTerminalTask(manager, tasks, task_id, "stopped with a best checkpoint");
        manager.SetOnTrainingEnd(nullptr);
        manager.SetOnProgress(nullptr);
        const auto metrics = manager.GetCurrentMetrics();
        const auto info = manager.GetActiveModelSnapshot().info;
        Check(metrics.terminal_status == "cancelled" && metrics.last_executed_epoch < 50,
              "the run was stopped (" + metrics.terminal_status + ")");
        Check(info && info->checkpoint_path.empty() && !info->best_checkpoint_kept.empty() &&
                  std::filesystem::is_directory(info->best_checkpoint_kept),
              "a stopped run names the best checkpoint it kept");
        manager.ClearTrainedModel();
        std::cout << "PASS: a stopped run names the best checkpoint it kept\n";
    }

    // Load Checkpoint for Testing reads a checkpoint v2 (TOFIX242 2.6c): the
    // run's label policy and Train role transform come with it, and Run Test
    // with them gives the run's own test loss. It once needed metadata.json.
    {
        auto config = MakeConfig(work_dir / "v2_for_testing");
        config.train_ratio = 0.5f;
        config.val_ratio = 1.0f / 6.0f;
        config.test_ratio = 1.0f / 3.0f;
        config.target.required_by_objective = true;
        config.target.origin = cyxwiz::TargetOrigin::DatasetColumn;
        config.dataset_roles.train = {"training_manager_session", "label", 1, true};
        std::string error;
        auto executor = cyxwiz::ArrowTrainingRecipe(MakeDataset(), "label").make(config, 2, error);
        Check(executor != nullptr, "the run is made: " + error);
        cyxwiz::RunIdentity identity;
        identity.run_id = "v2-for-testing";
        executor->SetRunFolder(work_dir / "v2_for_testing_run");
        executor->EnableResumeCheckpoints(identity, 5);
        cyxwiz::TrainingMetrics trained;
        executor->Train(2, 2, nullptr, nullptr, [&](const cyxwiz::TrainingMetrics& m) { trained = m; });
        Check(trained.terminal_status == "completed" && trained.has_test_metrics,
              "the run trains and tests its held-out rows: " + trained.terminal_reason);
        const auto checkpoint =
            cyxwiz::FindRunCheckpoint(work_dir / "v2_for_testing_run", cyxwiz::RunCheckpoint::LatestResume);
        Check(checkpoint.has_value(), "the run's last checkpoint");
        const auto loaded =
            manager.LoadCheckpointForEvaluation(executor->GetConfig(), MakeDataset(), checkpoint->string());
        Check(loaded.success, "a checkpoint v2 loads for testing: " + loaded.error_message);
        const auto info = manager.GetActiveModelInfo();
        const auto run_policy = executor->GetLabelPolicy();
        Check(info.label_policy && run_policy && info.label_policy->train_counts == run_policy->train_counts &&
                  info.label_policy->class_weights == run_policy->class_weights && info.trained_role_transform,
              "the loaded checkpoint keeps the run's classes, class weights and Train role transform");
        cyxwiz::TestExecutor tester(*info.evaluation_config, cyxwiz::ArrowTrainingRecipe(MakeDataset(), "label").make_test);
        tester.SetModel(manager.GetActiveModel());
        tester.SetTrainedRun(cyxwiz::TrainedRun{*info.evaluation_config, info.label_policy});
        tester.Test(2);
        const auto tested = tester.GetMetrics();
        Check(tested.is_complete && std::fabs(tested.test_loss - trained.test_loss) <= 1e-6,
              "Run Test of the loaded checkpoint gives the run's test loss (Run Test " +
                  std::to_string(tested.test_loss) + ", run " + std::to_string(trained.test_loss) + ")");
        manager.ClearTrainedModel();
        std::cout << "PASS: a checkpoint v2 loads for testing with the run's classes; Run Test gives its loss\n";
    }

    std::atomic<int> start_callbacks{0};
    std::atomic<int> end_callbacks{0};
    std::atomic<int> progress_callbacks{0};
    std::atomic<int> node_started{0};
    std::atomic<int> node_finished{0};
    std::atomic<bool> callback_success{false};
    manager.SetOnTrainingStart([&](const std::string&) {
        ++start_callbacks;
    });
    manager.SetOnTrainingEnd(
        [&](bool success, const cyxwiz::TrainingMetrics&) {
            callback_success.store(success);
            ++end_callbacks;
        });
    manager.SetOnProgress([&](int, float, float) {
        ++progress_callbacks;
    });

    auto panel = std::make_shared<cyxwiz::TrainingPlotPanel>();
    auto config = MakeConfig(work_dir / "checkpoints");
    const bool started = StartArrow(manager, 
        config,
        MakeDataset(),
        "label",
        config.epochs,
        config.batch_size,
        panel,
        [&](bool active) {
            if (active) {
                ++node_started;
            } else {
                ++node_finished;
            }
        });
    Check(started, "TrainingManager should accept the Arrow session");
    const uint64_t task_id = manager.GetCurrentTaskId();
    Check(task_id != 0, "TrainingManager should publish a task id");
    Check(manager.IsTrainingActive(),
          "TrainingManager should report an active session after launch");

    const auto task = WaitForTerminalTask(
        manager, tasks, task_id, "TrainingManager session");

    const auto metrics = manager.GetCurrentMetrics();
    Check(metrics.is_complete && !metrics.is_training,
          "manager metrics should close the active state");
    Check(metrics.current_epoch == 1 && metrics.last_executed_epoch == 1,
          "manager metrics should report one executed epoch");
    Check(metrics.terminal_status == "completed" &&
              metrics.terminal_reason == "completed_all_epochs",
          "manager metrics should preserve exact terminal truth");
    Check(start_callbacks.load() == 1 && end_callbacks.load() == 1 &&
              callback_success.load(),
          "manager start/end callbacks should execute exactly once");
    Check(progress_callbacks.load() == 1,
          "manager progress callback should execute once per completed epoch");
    Check(node_started.load() == 1 && node_finished.load() == 1,
          "node-editor activity should open and close exactly once");

    Check(task && task->GetState() == cyxwiz::TaskState::Completed,
          "task panel state should report completed");
    const auto task_info = task->GetInfo();
    Check(task_info.status_message.find("1/1 executed epochs") !=
              std::string::npos &&
              task_info.status_message.find("completed_all_epochs") !=
                  std::string::npos,
          "task status should expose executed epoch and terminal reason");

    const auto dashboard = panel->GetStatusSnapshot();
    Check(dashboard.has_data && !dashboard.is_training,
          "dashboard should retain completed session data");
    Check(dashboard.current_epoch == metrics.current_epoch &&
              dashboard.last_executed_epoch == metrics.last_executed_epoch &&
              dashboard.total_epochs == metrics.total_epochs,
          "dashboard epoch truth should match manager metrics");
    Check(dashboard.terminal_status == metrics.terminal_status &&
              dashboard.terminal_reason == metrics.terminal_reason,
          "dashboard terminal truth should match manager metrics");
    Check(dashboard.metric_points >= 1,
          "dashboard should receive the completed epoch metrics");

    Check(manager.HasTrainedModel(),
          "manager should preserve the completed model");
    const auto active_model = manager.GetActiveModelInfo();
    Check(active_model.origin == cyxwiz::ActiveModelOrigin::TrainedInSession &&
              active_model.effective_dataset_name == config.dataset_name &&
              active_model.effective_label_column == "label",
          "active-model provenance should identify the completed session");
    CheckTerminalTrace(metrics, "completed");

    manager.ClearTrainedModel();
    start_callbacks.store(0);
    end_callbacks.store(0);
    progress_callbacks.store(0);
    node_started.store(0);
    node_finished.store(0);
    callback_success.store(true);

    auto cancelled_config = MakeConfig(work_dir / "cancelled_checkpoints");
    cancelled_config.epochs = 1000;
    auto cancelled_panel = std::make_shared<cyxwiz::TrainingPlotPanel>();
    const bool cancel_started = StartArrow(manager, 
        cancelled_config,
        MakeDataset(),
        "label",
        cancelled_config.epochs,
        cancelled_config.batch_size,
        cancelled_panel,
        [&](bool active) {
            if (active) {
                ++node_started;
            } else {
                ++node_finished;
            }
        });
    Check(cancel_started,
          "TrainingManager should accept the cancellation session");
    const uint64_t cancelled_task_id = manager.GetCurrentTaskId();
    Check(cancelled_task_id != 0,
          "cancellation session should publish a task id");
    Check(WaitFor([&] {
              const auto live_metrics = manager.GetCurrentMetrics();
              return manager.IsTrainingActive() &&
                  live_metrics.current_batch > 0;
          }, std::chrono::seconds(10)),
          "cancellation session should enter a real training batch");
    Check(tasks.Cancel(cancelled_task_id),
          "task-panel cancellation request should be accepted");

    const auto cancelled_task = WaitForTerminalTask(
        manager, tasks, cancelled_task_id, "cancelled manager session");

    const auto cancelled_metrics = manager.GetCurrentMetrics();
    Check(cancelled_metrics.is_complete && !cancelled_metrics.is_training,
          "cancelled manager metrics should close the active state");
    Check(cancelled_metrics.last_executed_epoch <
              cancelled_metrics.total_epochs,
          "cancelled manager metrics should not claim all epochs executed");
    Check(cancelled_metrics.terminal_status == "cancelled" &&
              cancelled_metrics.terminal_reason == "user_cancelled",
          "cancelled manager metrics should preserve exact terminal truth");
    Check(start_callbacks.load() == 1 && end_callbacks.load() == 1 &&
              !callback_success.load(),
          "cancelled manager callbacks should close exactly once as unsuccessful");
    Check(node_started.load() == 1 && node_finished.load() == 1,
          "cancelled node-editor activity should open and close exactly once");

    Check(cancelled_task &&
              cancelled_task->GetState() == cyxwiz::TaskState::Cancelled,
          "task panel state should report cancelled");
    const auto cancelled_task_info = cancelled_task->GetInfo();
    Check(cancelled_task_info.status_message.find("executed epochs") !=
              std::string::npos &&
              cancelled_task_info.status_message.find("user_cancelled") !=
                  std::string::npos,
          "cancelled task status should expose executed epochs and reason");

    const auto cancelled_dashboard = cancelled_panel->GetStatusSnapshot();
    Check(cancelled_dashboard.has_data && !cancelled_dashboard.is_training,
          "dashboard should retain cancelled session data");
    Check(cancelled_dashboard.current_epoch ==
              cancelled_metrics.current_epoch &&
              cancelled_dashboard.last_executed_epoch ==
                  cancelled_metrics.last_executed_epoch &&
              cancelled_dashboard.total_epochs ==
                  cancelled_metrics.total_epochs,
          "cancelled dashboard epoch truth should match manager metrics");
    Check(cancelled_dashboard.terminal_status ==
              cancelled_metrics.terminal_status &&
              cancelled_dashboard.terminal_reason ==
                  cancelled_metrics.terminal_reason,
          "cancelled dashboard terminal truth should match manager metrics");
    Check(manager.HasTrainedModel(),
          "manager should preserve the partial model after cancellation");
    CheckTerminalTrace(cancelled_metrics, "cancelled");

    manager.ClearTrainedModel();
    start_callbacks.store(0);
    end_callbacks.store(0);
    progress_callbacks.store(0);
    node_started.store(0);
    node_finished.store(0);
    callback_success.store(false);

    auto early_stop_config = MakeConfig(work_dir / "early_stop_checkpoints");
    early_stop_config.epochs = 5;
    early_stop_config.learning_rate = 0.0f;
    early_stop_config.save_best_checkpoint = true;
    early_stop_config.early_stopping_patience = 1;
    // Export must retain the graph at launch, even if another graph replaces
    // the editor document while the worker runs.
    const std::string trained_json = R"({"nodes":[{"id":1,"name":"Dense","parameters":{"units":"2"}}],"links":[]})";
    cyxwiz::TrainingManager::RunCheckpointPlan canvas;
    canvas.identity.graph_json = trained_json;
    canvas.graph_path = "train.cyxgraph";
    canvas.graph_hash = 42;
    manager.SetNextRunCheckpoints(canvas);
    canvas.identity.graph_json = R"({"nodes":[],"links":[]})";
    canvas.graph_path = "other.cyxgraph";
    canvas.graph_hash = 43;
    auto early_stop_panel = std::make_shared<cyxwiz::TrainingPlotPanel>();
    const bool early_stop_started = StartArrow(manager, 
        early_stop_config,
        MakeDataset(),
        "label",
        early_stop_config.epochs,
        early_stop_config.batch_size,
        early_stop_panel,
        [&](bool active) {
            if (active) {
                ++node_started;
            } else {
                ++node_finished;
            }
        });
    Check(early_stop_started,
          "TrainingManager should accept the early-stop session");
    const uint64_t early_stop_task_id = manager.GetCurrentTaskId();
    Check(early_stop_task_id != 0,
          "early-stop session should publish a task id");
    const auto early_stop_task = WaitForTerminalTask(
        manager, tasks, early_stop_task_id, "early-stop manager session");

    const auto early_stop_metrics = manager.GetCurrentMetrics();
    Check(early_stop_metrics.is_complete && !early_stop_metrics.is_training,
          "early-stop metrics should close the active state");
    Check(early_stop_metrics.current_epoch == 2 &&
              early_stop_metrics.last_executed_epoch == 2 &&
              early_stop_metrics.total_epochs == 5,
          "early-stop metrics should report the two executed epochs");
    Check(early_stop_metrics.terminal_status == "early_stopped" &&
              early_stop_metrics.terminal_reason ==
                  "validation_loss_plateau_patience_1",
          "early-stop metrics should preserve exact terminal truth");
    Check(!early_stop_metrics.checkpoint_used.empty() &&
              early_stop_metrics.restored_checkpoint_epoch == 1 &&
              early_stop_metrics.restored_checkpoint_step == 2 &&
              early_stop_metrics.active_model_provenance ==
                  "restored_best_checkpoint",
          "early-stop metrics should identify the restored best checkpoint");
    Check(start_callbacks.load() == 1 && end_callbacks.load() == 1 &&
              callback_success.load(),
          "early-stop callbacks should close exactly once as successful");
    Check(progress_callbacks.load() == 2,
          "early-stop progress should report exactly the executed epochs");
    Check(node_started.load() == 1 && node_finished.load() == 1,
          "early-stop node activity should open and close exactly once");
    Check(early_stop_task &&
              early_stop_task->GetState() == cyxwiz::TaskState::Completed,
          "early-stop task should be a successful terminal task");
    const auto early_stop_task_info = early_stop_task->GetInfo();
    Check(early_stop_task_info.status_message.find("Early stopped after 2/5") !=
              std::string::npos &&
              early_stop_task_info.status_message.find(
                  "validation_loss_plateau_patience_1") != std::string::npos &&
              early_stop_task_info.status_message.find(
                  "checkpoint epoch 1 step 2") != std::string::npos,
          "early-stop task should expose epoch, reason, and checkpoint truth");

    const auto early_stop_dashboard = early_stop_panel->GetStatusSnapshot();
    Check(early_stop_dashboard.has_data &&
              !early_stop_dashboard.is_training &&
              early_stop_dashboard.terminal_status ==
                  early_stop_metrics.terminal_status &&
              early_stop_dashboard.terminal_reason ==
                  early_stop_metrics.terminal_reason &&
              early_stop_dashboard.current_epoch == 2 &&
              early_stop_dashboard.last_executed_epoch == 2 &&
              early_stop_dashboard.total_epochs == 5,
          "early-stop dashboard should match manager terminal truth");
    Check(early_stop_dashboard.checkpoint_used ==
              early_stop_metrics.checkpoint_used &&
              early_stop_dashboard.checkpoint_epoch == 1 &&
              early_stop_dashboard.checkpoint_step == 2 &&
              early_stop_dashboard.active_model_provenance ==
                  "restored_best_checkpoint",
          "early-stop dashboard should expose restored checkpoint provenance");
    Check(manager.HasTrainedModel(),
          "manager should preserve the early-stopped model");
    const auto early_stop_model = manager.GetActiveModelInfo();
    const auto trained_graph = early_stop_model.export_graph;
    Check(trained_graph && trained_graph->json == trained_json &&
              trained_graph->path == "train.cyxgraph" && trained_graph->hash == 42,
          "training publishes the original graph, name and revision with its weights");
    Check(early_stop_model.origin ==
              cyxwiz::ActiveModelOrigin::TrainedInSession &&
              early_stop_model.checkpoint_path ==
                  early_stop_metrics.checkpoint_used,
          "active model should identify the restored checkpoint path");
    // What an exported model's training history names as the best epoch.
    Check(manager.GetActiveModelSnapshot().metrics->best_loss_epoch == 1,
          "the trained model's metrics name the epoch the validation loss chose");
    CheckTerminalTrace(early_stop_metrics, "early_stopped");

    // Checkpoint admission must fail closed on device activation failure,
    // leaving the previously trained model available to the user.
    Check(early_stop_model.model_device.has_value(), "trained model records its device owner");
    const auto owner = *early_stop_model.model_device;
    const auto selected = cyxwiz::Device::GetProcessDevice().value_or(owner);
    const auto preserved_model = manager.GetActiveModel();
    cyxwiz::Device::RecordProcessDevice(owner.type, 1000000);
    const auto rejected_load = manager.LoadCheckpointForEvaluation(
        early_stop_config, MakeDataset(), early_stop_metrics.checkpoint_used);
    Check(!rejected_load.success &&
              rejected_load.error_message.find("no fallback was attempted") != std::string::npos,
          "checkpoint load rejects unavailable selected device before model construction");
    Check(manager.GetActiveModel() == preserved_model,
          "device failure preserves the existing active model");
    Check(manager.GetActiveModelSnapshot().info->export_graph == trained_graph,
          "a rejected checkpoint keeps the existing model's source graph");
    cyxwiz::Device::RecordProcessDevice(owner.type, owner.device_id);
    cyxwiz::CheckpointEvaluationLoadResult loaded;
    const auto checkpoint_graph = std::make_shared<const cyxwiz::ModelExportGraph>(
        cyxwiz::ModelExportGraph{trained_json, "reload.cyxgraph", 44});
    std::thread checkpoint_worker([&] {
        loaded = manager.LoadCheckpointForEvaluation(
            early_stop_config, MakeDataset(), early_stop_metrics.checkpoint_used, "", {}, checkpoint_graph);
    });
    checkpoint_worker.join();
    Check(loaded.success, "checkpoint loads on selected device from a separate worker: " + loaded.error_message);
    const auto reloaded = manager.GetActiveModelInfo();
    Check(reloaded.export_graph == checkpoint_graph && trained_graph->path == "train.cyxgraph",
          "a checkpoint publishes its own graph without changing an earlier export");
    Check(reloaded.model_device && reloaded.model_device->type == owner.type &&
              reloaded.model_device->device_id == owner.device_id,
          "checkpoint load publishes the actual weight owner for later testing");
    Check(manager.GetActiveModelSnapshot().metrics->best_loss_epoch == 1,
          "a loaded checkpoint's metrics name its run's best epoch");
    cyxwiz::Device::RecordProcessDevice(selected.type, selected.device_id);
    // A kept decision (TOFIX129 D11) goes into the checkpoint and comes back with it.
    {
        cyxwiz::ModelDecision decision;
        decision.calibration = cyxwiz::ModelDecision::Calibration::Temperature;
        decision.temperature = 0.776;
        Check(manager.SetActiveModelDecision(decision).empty(), "a decision is kept with the loaded model");
        const auto again = manager.LoadCheckpointForEvaluation(early_stop_config, MakeDataset(), early_stop_metrics.checkpoint_used);
        const auto info = manager.GetActiveModelInfo();
        Check(!info.export_graph, "a load without a captured graph cannot inherit another model's document");
        Check(again.success && info.evaluation_config && info.evaluation_config->decision.temperature == 0.776 &&
                  info.evaluation_config->decision.calibration == cyxwiz::ModelDecision::Calibration::Temperature,
              "the checkpoint brings the kept temperature back");
        Check(manager.SetActiveModelDecision(cyxwiz::ModelDecision{}).empty(), "the decision is forgotten");
        const auto forgotten = manager.LoadCheckpointForEvaluation(early_stop_config, MakeDataset(), early_stop_metrics.checkpoint_used);
        Check(forgotten.success && manager.GetActiveModelInfo().evaluation_config->decision.Empty(),
              "a forgotten decision stays forgotten after a reload");
    }
    std::cout << "PASS: checkpoint device rejection preserves model; worker reload publishes owner\n";

    // A learning rate range test (the Model window, TOFIX129 D11) runs through
    // the manager but keeps the trained model in use and the Dashboard's runs.
    {
        const auto model_before = manager.GetActiveModel();
        const uint64_t serial_before = manager.GetLastRangeTest().serial;
        auto range_config = early_stop_config;
        range_config.learning_rate_range.enabled = true;
        range_config.learning_rate_range.start = 1e-4;
        range_config.learning_rate_range.end = 1e-2;
        range_config.learning_rate_range.steps = 6;
        auto range_panel = std::make_shared<cyxwiz::TrainingPlotPanel>();
        Check(StartArrow(manager, range_config, MakeDataset(), "label", 6, range_config.batch_size, range_panel),
              "a range test starts through the manager");
        const uint64_t range_task = manager.GetCurrentTaskId();
        WaitForTerminalTask(manager, tasks, range_task, "range test");
        const auto range = manager.GetLastRangeTest();
        Check(range.serial == serial_before + 1 && range.points.size() == 6 && range.stop_reason == "All 6 steps ran.",
              "the range test's curve is kept: " + std::to_string(range.points.size()) + " steps (" + range.stop_reason + ")");
        Check(manager.GetActiveModel() == model_before, "a range test keeps the trained model in use");
        std::cout << "PASS: a range test keeps the trained model and reports its curve\n";
    }


    manager.ClearTrainedModel();
    start_callbacks.store(0);
    end_callbacks.store(0);
    progress_callbacks.store(0);
    node_started.store(0);
    node_finished.store(0);
    callback_success.store(true);

    auto failure_config = MakeConfig(work_dir / "failure_checkpoints");
    failure_config.optimizer_type = gui::NodeType::Output;
    auto failure_panel = std::make_shared<cyxwiz::TrainingPlotPanel>();
    const bool failure_started = StartArrow(manager, 
        failure_config,
        MakeDataset(),
        "label",
        failure_config.epochs,
        failure_config.batch_size,
        failure_panel,
        [&](bool active) {
            if (active) {
                ++node_started;
            } else {
                ++node_finished;
            }
        });
    Check(failure_started,
          "TrainingManager should accept the deterministic failure session");
    const uint64_t failure_task_id = manager.GetCurrentTaskId();
    Check(failure_task_id != 0,
          "failure session should publish a task id");
    const auto failure_task = WaitForTerminalTask(
        manager, tasks, failure_task_id, "failure manager session");

    const auto failure_metrics = manager.GetCurrentMetrics();
    Check(failure_metrics.is_complete && !failure_metrics.is_training,
          "failure metrics should close the active state");
    Check(failure_metrics.terminal_status == "failed" &&
              failure_metrics.terminal_reason.find(
                  "execution_preflight_failed") != std::string::npos,
          "failure metrics should preserve executor preflight truth");
    Check(failure_metrics.current_epoch == 0 &&
              failure_metrics.last_executed_epoch == 0,
          "preflight failure should not claim executed training");
    Check(start_callbacks.load() == 1 && end_callbacks.load() == 1 &&
              !callback_success.load(),
          "failure callbacks should close exactly once as unsuccessful");
    Check(progress_callbacks.load() == 0,
          "preflight failure should not report epoch progress");
    Check(node_started.load() == 1 && node_finished.load() == 1,
          "failure node activity should open and close exactly once");
    Check(failure_task &&
              failure_task->GetState() == cyxwiz::TaskState::Failed,
          "preflight failure should publish a failed task");
    Check(failure_task->GetInfo().status_message.find(
              failure_metrics.terminal_reason) != std::string::npos,
          "failed task should expose the exact preflight reason");

    const auto failure_dashboard = failure_panel->GetStatusSnapshot();
    Check(!failure_dashboard.has_data &&
              failure_dashboard.metric_points == 0 &&
              !failure_dashboard.is_training &&
              failure_dashboard.terminal_status == "failed" &&
              failure_dashboard.terminal_reason ==
                  failure_metrics.terminal_reason &&
              failure_dashboard.current_epoch == 0 &&
              failure_dashboard.last_executed_epoch == 0 &&
              failure_dashboard.total_epochs == 1,
          "failure dashboard should match manager preflight truth");
    Check(!manager.HasTrainedModel(),
          "manager should not preserve a model after preflight failure");
    Check(failure_metrics.checkpoint_used.empty() &&
              failure_metrics.restored_checkpoint_epoch == 0 &&
              failure_metrics.restored_checkpoint_step == 0 &&
              failure_metrics.active_model_provenance.empty(),
          "preflight failure should not claim active-model provenance");
    CheckTerminalTrace(failure_metrics, "failed");

    // Fail before any device context or model exists: this used to be reported
    // as successful completion after zero epochs.
    cyxwiz::ClearRouteQualificationSnapshot();
    start_callbacks.store(0);
    end_callbacks.store(0);
    progress_callbacks.store(0);
    callback_success.store(true);
    auto device_failure_panel = std::make_shared<cyxwiz::TrainingPlotPanel>();
    auto device_failure_config = MakeConfig(work_dir / "device_failure_checkpoints");
    Check(StartArrow(manager, device_failure_config, MakeDataset(), "label",
              1, 2, device_failure_panel), "accept device-preflight failure fixture");
    const auto device_failure_task = WaitForTerminalTask(manager, tasks,
        manager.GetCurrentTaskId(), "device preflight failure");
    const auto device_failure = manager.GetCurrentMetrics();
    Check(device_failure.terminal_status == "failed" && device_failure.is_complete &&
          device_failure.terminal_reason.find("device_preflight_failed") != std::string::npos &&
          device_failure.last_executed_epoch == 0 && device_failure.total_epochs == 1,
          "device-preflight exception must preserve failed zero-epoch terminal truth");
    Check(device_failure_task->GetState() == cyxwiz::TaskState::Failed &&
          device_failure_task->GetInfo().status_message.find(device_failure.terminal_reason) != std::string::npos,
          "task must expose the device-preflight failure reason");
    Check(end_callbacks.load() == 1 && !callback_success.load() && progress_callbacks.load() == 0 &&
          !manager.HasTrainedModel(), "device-preflight failure must not publish progress, success or a model");
    const auto device_failure_dashboard = device_failure_panel->GetStatusSnapshot();
    Check(device_failure_dashboard.terminal_status == "failed" &&
          device_failure_dashboard.terminal_reason == device_failure.terminal_reason,
          "dashboard must retain the exact device-preflight failure");
    const auto device_failure_trace = cyxwiz::TrainingTraceCollector::Instance().Snapshot();
    Check(device_failure_trace.available && device_failure_trace.status == "failed" &&
          !device_failure_trace.execution_validated,
          "device-preflight trace must terminate without claiming a validated device");
    int device_terminal_events = 0;
    for (const auto& event : device_failure_trace.recent_events) {
        if (event.stage == "TrainingTerminal" && event.status == "failed" &&
            event.terminal_reason == device_failure.terminal_reason) {
            ++device_terminal_events;
        }
    }
    Check(device_terminal_events == 1, "device-preflight failure must emit one canonical terminal event");
    const auto device_crash_run = cyxwiz::CrashRunRecorder::LoadLastRun();
    Check(device_crash_run && device_crash_run->status == "failed" &&
          device_crash_run->terminal_reason == device_failure.terminal_reason,
          "persisted run must retain the device-preflight failure");
    cyxwiz::test::InstallQualifiedRouteSnapshot();
    device_failure_panel.reset();

    manager.SetOnTrainingStart(nullptr);
    manager.SetOnTrainingEnd(nullptr);
    manager.SetOnProgress(nullptr);
    manager.ClearTrainedModel();
    panel.reset();
    cancelled_panel.reset();
    early_stop_panel.reset();
    failure_panel.reset();
    tasks.Shutdown();
    fs::remove_all(work_dir);

    std::cout << "TrainingManager session orchestration passed\n";
    return 0;
}
