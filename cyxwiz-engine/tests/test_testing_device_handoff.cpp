#include "core/arrow_dataset.h"
#include "core/executable_model.h"
#include "core/training_checkpoint.h"
#include <cyxwiz/optimizers/sgd.h>
#include "core/sequence_arrow_batcher.h"
#include "core/test_executor.h"
#include "core/test_manager.h"
#include <cyxwiz/cyxwiz.h>
#include <cyxwiz/device.h>
#include <arrow/api.h>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <limits>
#include <thread>

namespace {
void Check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

void CheckOptionalResultBudgets() {
    // Exercise the production caps using logical row counts, without allocating 80 MB.
    constexpr size_t limit = 20'000'000;
    cyxwiz::TestingMetrics classification;
    classification.class_probabilities = {0.25f, 0.75f};
    classification.probability_classes = 2;
    classification.predictions = {1};
    classification.row_ids = {7};
    Check(classification.CheckCurveBudget(limit - 2), "curve budget rejected exact fit");
    Check(!classification.CheckCurveBudget((std::numeric_limits<size_t>::max)()),
          "curve count addition wrapped");
    Check(classification.class_probabilities.capacity() == 0 && classification.probability_classes == 0 &&
              !classification.curves_note.empty() && !classification.CheckCurveBudget(2),
          "oversized curves retained scores or resumed collection");
    Check(classification.predictions.size() == 1 && classification.row_ids.size() == 1,
          "skipped curves lost the classification table");

    cyxwiz::TestingMetrics regression;
    regression.regression_truth = {1.0f, 2.0f};
    regression.regression_predictions = {0.5f, 2.5f};
    regression.regression_width = 2;
    regression.row_ids = {7};
    regression.row_files = {"image.png"};
    regression.total_samples = 1;
    regression.test_mae = 0.5f;
    Check(regression.CheckRegressionBudget(limit / 2 - 1, 2), "regression budget rejected exact fit");
    Check(!regression.CheckRegressionBudget(limit / 2, 2), "regression ignored earlier rows");
    Check(regression.regression_truth.capacity() == 0 && regression.regression_predictions.capacity() == 0 &&
              regression.row_ids.capacity() == 0 && regression.row_files.capacity() == 0 &&
              regression.regression_width == 0 && !regression.regression_note.empty() &&
              !regression.CheckRegressionBudget(1, 2),
          "skipped regression retained rows or resumed collection");
    Check(regression.total_samples == 1 && regression.test_mae == 0.5f,
          "skipped regression table changed aggregate metrics");

    cyxwiz::TestingMetrics projector;
    projector.layer_features = {{0, 2, {-3.5f, 2.0f}}, {3, 2, {1.0f, 4.0f}}};
    constexpr size_t available = cyxwiz::TestingMetrics::kLayerFeatureBytes / sizeof(float) - 4;
    Check(projector.CheckLayerBudget(3, available / 2, 2) && projector.layer_features.size() == 2,
          "projector rejected an exact fit");
    Check(!projector.CheckLayerBudget(3, available / 2 + 1, 2) &&
              projector.layer_features.size() == 1 && projector.layer_features[0].layer == 0 &&
              projector.layer_features[0].values == std::vector<float>{-3.5f, 2.0f} &&
              projector.layer_features_note.find("layer 3") != std::string::npos,
          "projector must discard the entire oversized layer and keep the other layer intact");
    Check(!projector.CheckLayerBudget(7, (std::numeric_limits<size_t>::max)() / 2 + 1, 2) &&
              projector.layer_features.size() == 1 && projector.CheckLayerBudget(0, available / 2 + 1, 2),
          "projector sample count wrapped or dropped capacity was not reclaimed");
}

cyxwiz::DeviceType ParseDevice(const std::string& name) {
    if (name == "cpu") return cyxwiz::DeviceType::CPU;
    if (name == "cuda") return cyxwiz::DeviceType::CUDA;
    if (name == "opencl") return cyxwiz::DeviceType::OPENCL;
    if (name == "oneapi") return cyxwiz::DeviceType::ONEAPI;
    throw std::runtime_error("Use cpu, cuda, opencl or oneapi");
}
std::shared_ptr<cyxwiz::SequentialModel> MakeModel(size_t vocabulary) {
    auto model = std::make_shared<cyxwiz::SequentialModel>();
    model->Add<cyxwiz::EmbeddingModule>(vocabulary, 4);
    model->Add<cyxwiz::TimeDistributedDenseModule>(4, vocabulary);
    return model;
}
}

int main(int argc, char** argv) {
    try {
        Check(argc == 3, "usage: test_testing_device_handoff <owner> <worker>");
        CheckOptionalResultBudgets();
        cyxwiz::Initialize();
        const auto owner = ParseDevice(argv[1]);
        const auto worker = ParseDevice(argv[2]);
        Check(cyxwiz::Device(owner, 0).ActivateExact(true).success, "owner activation");
        arrow::StringBuilder tokens, groups;
        for (auto text : {"x x y", "x y", "y x y"})
            Check(tokens.Append(text).ok(), "tokens append");
        for (auto group : {"a", "b", "c"})
            Check(groups.Append(group).ok(), "groups append");
        std::shared_ptr<arrow::Array> t, g;
        Check(tokens.Finish(&t).ok() && groups.Finish(&g).ok(), "fixture arrays");
        auto dataset = std::make_shared<cyxwiz::ArrowDataset>(arrow::Table::Make(
            arrow::schema({arrow::field("tokens", arrow::utf8()),
                           arrow::field("group", arrow::utf8())}), {t, g}), "device_handoff");
        cyxwiz::TrainingConfiguration config;
        config.sequence_batch.enabled = true;
        config.sequence_batch.create_causal_lm_targets = true;
        config.sequence_batch.token_column = "tokens";
        config.sequence_batch.sentence_id_column = "group";
        config.sequence_batch.max_sequence_length = 4;
        config.shuffle = false;
        config.drop_last = false;
        config.train_ratio = 1.0f;
        config.val_ratio = config.test_ratio = 0.0f;
        config.strict_execution = true;
        config.loss_type = gui::NodeType::CrossEntropyLoss;
        config.loss_params["ignore_index"] = "-100";
        config.loss_params["reduction"] = "mean";
        auto batchers = cyxwiz::BuildSequenceBatcherFromArrowDataset(dataset, config, 2);
        Check(batchers.success(), "sequence fixture");
        cyxwiz::ApplySequenceBatcherBuildResultToTrainingConfig(batchers, config);

        const auto directory = std::filesystem::temp_directory_path() /
            ("cyxwiz_test_device_" + std::to_string(
                std::chrono::steady_clock::now().time_since_epoch().count()));
        auto initial = MakeModel(config.output_size);
        std::string checkpoint_error;
        {
            cyxwiz::SequentialExecutableModel saving(initial);
            cyxwiz::SGDOptimizer optimizer(0.1);
            cyxwiz::TrainingCheckpointState state;
            state.identity.run_id = "device-handoff";
            state.runtime.completed_epoch = 1;
            Check(cyxwiz::SaveTrainingCheckpoint(directory / cyxwiz::TrainingBestCheckpointName(1),
                                                 cyxwiz::CheckpointKind::Best, saving, optimizer, state,
                                                 checkpoint_error),
                  ("checkpoint save: " + checkpoint_error).c_str());
        }
        auto model = MakeModel(config.output_size);
        {
            cyxwiz::SequentialExecutableModel loading(model);
            const auto view = cyxwiz::OpenCheckpoint(directory / cyxwiz::TrainingBestCheckpointName(1), checkpoint_error);
            Check(view && view->LoadModel(loading, checkpoint_error), ("checkpoint load: " + checkpoint_error).c_str());
        }
        cyxwiz::TestExecutor reference(config, dataset, "", cyxwiz::TestDatasetScope::EntireProvidedDataset);
        reference.SetModel(model);
        reference.Test(2);
        const auto expected = reference.GetMetrics();
        Check(expected.is_complete && expected.total_target_values == 5, "reference scores five targets");

        cyxwiz::TestExecutor test(config, dataset, "", cyxwiz::TestDatasetScope::EntireProvidedDataset);
        test.SetModel(model); // Legacy API: called on the model-owning thread.
        std::exception_ptr error;
        std::thread evaluation([&] {
            try {
                Check(cyxwiz::Device(worker, 0).ActivateExact(true).success, "worker activation");
                test.Test(2);
                Check(cyxwiz::Device::GetCurrentDevice()->GetType() == owner, "testing activated model owner");
            } catch (...) { error = std::current_exception(); }
        });
        evaluation.join();
        if (error) std::rethrow_exception(error);
        const auto actual = test.GetMetrics();
        Check(actual.is_complete && !test.IsTesting(), "worker completion");
        Check(actual.total_target_values == expected.total_target_values, "same target count");
        Check(std::abs(actual.test_loss - expected.test_loss) < 1e-5f, "same loss");
        Check(std::abs(actual.test_accuracy - expected.test_accuracy) < 1e-6f, "same accuracy");

        // The UI thread may now select a different device from the stored model.
        // Explicit ownership must win over BOTH the caller and process selection.
        Check(cyxwiz::Device(worker, 0).ActivateExact(true).success, "alternate caller activation");
        cyxwiz::Device::RecordProcessDevice(worker, 0);
        const cyxwiz::ProcessDeviceSelection model_device{owner, 0};
        cyxwiz::TestExecutor explicit_owner(config, dataset, "", cyxwiz::TestDatasetScope::EntireProvidedDataset);
        explicit_owner.SetModel(model, model_device);
        explicit_owner.Test(2);
        Check(std::abs(explicit_owner.GetMetrics().test_loss - expected.test_loss) < 1e-5f,
              "explicit owner overrides caller default");
        Check(cyxwiz::Device::GetProcessDevice()->type == worker, "test does not change process selection");

        // An unavailable owner is an error before any scoring, never permission
        // to run these weights on a fallback backend. Reuse verifies stale metric cleanup.
        explicit_owner.SetModel(model, cyxwiz::ProcessDeviceSelection{owner, 1000000});
        bool rejected = false;
        try { explicit_owner.Test(2); }
        catch (const std::exception& failure) {
            const std::string message = failure.what();
            rejected = message.find("No fallback was attempted") != std::string::npos;
        }
        Check(rejected && !explicit_owner.IsTesting(), "unavailable owner rejected with cleanup");
        Check(!explicit_owner.GetMetrics().is_complete && explicit_owner.GetMetrics().total_target_values == 0,
              "failed activation cannot expose earlier success");
        explicit_owner.SetModel(model, model_device);
        explicit_owner.Test(1, [&](int, int, float) { explicit_owner.Stop(); });
        Check(!explicit_owner.GetMetrics().is_complete && !explicit_owner.IsTesting(), "cancel is not completion");

        // Exercise the same public manager admission used by Run Test in the GUI.
        Check(cyxwiz::Device(worker, 0).ActivateExact(true).success, "manager caller activation");
        auto& tasks = cyxwiz::AsyncTaskManager::Instance();
        tasks.Initialize(2);
        auto& manager = cyxwiz::TestManager::Instance();
        bool completed = false;
        const auto ui_thread = std::this_thread::get_id();
        Check(manager.StartTesting(config, cyxwiz::ArrowTestRole(dataset, "",
            cyxwiz::TestDatasetScope::EntireProvidedDataset), 2, std::make_shared<cyxwiz::SequentialExecutableModel>(model),
            [&](const cyxwiz::TestingMetrics& metrics) {
                Check(std::this_thread::get_id() == ui_thread, "manager callback belongs to UI thread");
                Check(metrics.is_complete && std::abs(metrics.test_loss - expected.test_loss) < 1e-5f,
                      "manager preserves checkpoint scores across devices");
                completed = true;
            }, model_device), "manager admission");
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
        while (manager.IsTestingActive() || !completed) {
            Check(std::chrono::steady_clock::now() < deadline, "manager timeout");
            tasks.ProcessCompletedCallbacks();
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        manager.WaitForTestingStop();
        const auto success = manager.GetLastResultsSnapshot();
        const auto serial = manager.LastResultsSerial();
        Check(success && success->is_complete && success.get() == &manager.GetLastResults(),
              "successful result has a single published owner");
        Check(manager.GetCurrentMetrics().total_target_values == expected.total_target_values,
              "explicit metrics read still returns the complete test");

        // Reject a later run before scoring. Its failure must reach the UI
        // without replacing the last successful test or its generation.
        bool failed = false;
        manager.SetOnTestingEnd([&](bool ok, const cyxwiz::TestingMetrics& metrics) {
            Check(!ok && !metrics.is_complete && !metrics.is_testing && &metrics != success.get() &&
                      metrics.status_message.find("No fallback was attempted") != std::string::npos,
                  "failed run published its own terminal status");
            failed = true;
        });
        Check(manager.StartTesting(config, cyxwiz::ArrowTestRole(dataset, "",
            cyxwiz::TestDatasetScope::EntireProvidedDataset), 2, std::make_shared<cyxwiz::SequentialExecutableModel>(model),
            nullptr, cyxwiz::ProcessDeviceSelection{owner, 1000000}), "manager failure admission");
        manager.WaitForTestingStop();
        tasks.ProcessCompletedCallbacks();
        manager.SetOnTestingEnd(nullptr);
        Check(failed && manager.GetLastResultsSnapshot() == success && manager.LastResultsSerial() == serial &&
                  !manager.GetCurrentMetrics().is_complete, "the last success survives a failed run");
        tasks.Shutdown();
        tasks.ProcessCompletedCallbacks();
        Check(cyxwiz::Device::GetProcessDevice()->type == worker, "manager preserves process selection");
        Check(cyxwiz::Device(owner, 0).ActivateExact(false).success, "restore owner for tensor teardown");
        std::cout << "PASS: checkpoint owner=" << argv[1] << " worker=" << argv[2]
                  << " targets=" << actual.total_target_values << " loss=" << actual.test_loss << '\n';
        // Keep the tiny unique fixture for inspection; never remove caller paths.
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
