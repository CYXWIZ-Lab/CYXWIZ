// Feature Importance feeds the model as Run Test does (TOFIX145 G48): on a
// network trained with Normalize "From the training rows", the permutation
// baseline on the test rows equals the test's accuracy on the same rows; the
// picked features are only the ones scored; a table without a model input,
// or a model that kept no measured values, is refused with words.

#include "../src/core/feature_importance_inputs.h"
#include "../src/core/metric_learning_sampling.h"
#include "../src/core/model_input_normalization.h"
#include "../src/core/model_row_prediction.h"
#include "../src/core/normalize_from_training.h"
#include "../src/core/test_executor.h"
#include "../src/core/training_batcher_setup.h"
#include "support/moons_mlp_fixture.h"

#include <cyxwiz/feature_importance.h>
#include <cyxwiz/sequential.h>
#include <nlohmann/json.hpp>

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

using namespace cyxwiz;

namespace {

void Check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << "\n";
        std::exit(1);
    }
}

std::string Text(double v) { return std::to_string(v); }

template <typename F>
void Refused(F run, const std::string& why) {
    try {
        run();
    } catch (const std::invalid_argument& e) {
        Check(std::string(e.what()).find(why) != std::string::npos, std::string("refusal: ") + e.what());
        return;
    }
    Check(false, "expected refusal: " + why);
}

void CheckRowContract() {
    auto trained = test::MoonsMlpConfig("moons");
    const float scores[] = {1.0f, -1.0f, 0.0f, 2.0f};
    Refused([&] { ClassesFromOutputs(trained, Tensor({2, 1, 2}, scores)); }, "shape");
    Refused([&] { ClassesFromOutputs(trained, Tensor({2, 1}, scores)); }, "width");
    const float bad[] = {0.1f, std::numeric_limits<float>::quiet_NaN()};
    Refused([&] { ClassesFromOutputs(trained, Tensor({1, 2}, bad)); }, "finite");
    Refused([&] { ScoredColumns({{1.0, 2.0}, {3.0}}, {0}); }, "width");
    Refused([&] { ScoredColumns({{1.0, 2.0}}, {2}); }, "column");
    Refused([&] { ScoredColumns({{1.0, 2.0}}, {0, 0}); }, "column");
    Check(ScoredColumns({{1.0, 2.0}, {3.0, 4.0}}, {1, 0}) ==
              std::vector<std::vector<double>>{{2.0, 1.0}, {4.0, 3.0}}, "order of picked columns");
    const float ambiguous[] = {0.2f, 0.8f, 0.8f, 0.2f};
    trained.decision.has_threshold = true;
    trained.decision.threshold = 0.7;
    const Tensor rows({2, 2}, ambiguous);
    const auto scored = ClassesFromOutputs(trained, rows);
    Check(scored.classes == std::vector<int>({0, 0}) &&
              std::abs(scored.probabilities[0][1] - 0.6456563f) < 1e-6f &&
              ClassIndicesFromOutputs(trained, rows) == scored.classes,
          "row logits that sum to one use the trained loss before thresholding");
    trained.layers.back().type = gui::NodeType::Softmax;
    const auto normalized = ClassesFromOutputs(trained, rows);
    Check(normalized.classes == std::vector<int>({1, 0}) && normalized.probabilities[0][1] == 0.8f,
          "a retained Softmax head passes its probabilities through");
    trained.decision = {};
    trained.layers.back().type = gui::NodeType::Dense;
    trained.loss_type = gui::NodeType::BCEWithLogits;
    trained.output_size = 1;
    Refused([&] { ClassesFromOutputs(trained, Tensor({2, 2}, scores)); }, "width");
    const auto binary = ClassesFromOutputs(trained, Tensor({4}, scores));
    Check(binary.classes == std::vector<int>({1, 0, 1, 1}) &&
              std::abs(binary.probabilities[0][1] - 0.73105858f) < 1e-6f, "one binary logit per row");
    trained.decision.has_threshold = true;
    trained.decision.threshold = 0.8;
    const auto kept = ClassesFromOutputs(trained, Tensor({4, 1}, scores));
    Check(kept.classes == std::vector<int>({0, 0, 0, 1}), "the saved threshold applies to each row");
}

void CheckRunTestScores() {
    auto dataset = test::MoonsDataset(8, 42);
    auto trained = test::MoonsMlpConfig("moons");
    trained.preprocessing = {};
    trained.layers.resize(1);
    trained.layers.front().units = 2;
    trained.shuffle = false;
    auto model = std::make_shared<SequentialModel>();
    model->Add<LinearModule>(2, 2, true);
    auto parameters = model->GetModule(0)->GetParameters();
    auto& weights = parameters.at("weight");
    std::fill_n(weights.MutableData<float>(), weights.NumElements(), 0.0f);
    float* bias = parameters.at("bias").MutableData<float>();
    bias[0] = 0.2f;
    bias[1] = 0.8f;
    model->GetModule(0)->SetParameters(parameters);

    for (bool threshold : {false, true}) {
        trained.decision.has_threshold = threshold;
        trained.decision.threshold = 0.7;
        TestExecutor run(trained, dataset, "label", TestDatasetScope::EntireProvidedDataset);
        run.SetModel(model);
        run.Test(3);  // include the partial final batch
        const auto metrics = run.GetMetrics();
        Check(metrics.is_complete && metrics.predictions.size() == 8 && metrics.confidences.size() == 8 &&
                  metrics.class_probabilities.size() == 16, "Run Test keeps each score row");
        for (size_t i = 0; i < 8; ++i) {
            const int predicted = threshold ? 0 : 1;
            Check(metrics.predictions[i] == predicted &&
                      std::abs(metrics.class_probabilities[2 * i + 1] - 0.6456563f) < 1e-6f &&
                      metrics.confidences[i] == metrics.class_probabilities[2 * i + predicted],
                  "Run Test curves, threshold and confidence share the PyTorch distribution");
        }
    }
}

void CheckTableOrder(const std::shared_ptr<ArrowDataset>& dataset, const test::TrainedMoons& moons) {
    // One pair of statistics for all values cannot detect a column permutation.
    const auto reversed = std::make_shared<ArrowDataset>(
        dataset->GetArrowTable()->SelectColumns({1, 0, 2}).ValueOrDie(), "reversed");
    auto saved = moons.trained;
    saved.fitted_steps = FittedStepsFromJson(FittedStepsToJson(saved.fitted_steps));
    TestExecutor run(saved, reversed, "label", TestDatasetScope::EntireProvidedDataset);
    run.SetModel(moons.model);
    Refused([&] { run.Test(31); }, "feature column 1");
    const auto* order = FindFittedStep(saved.fitted_steps, "table_feature_order");
    Check(order && order->text.at("columns") == std::vector<std::string>({"x1", "x2"}),
          "the checkpoint's fitted steps keep the ordered features without the label");
    const float raw[] = {50.0f, 49.0f};
    Refused([&] { ModelOutputsForRows(*moons.model, saved, Tensor({1, 2}, raw), {"x2", "x1"}); },
            "feature column 1");

    // The GUI supplies the trained run separately from the recompiled graph.
    auto current = saved;
    current.fitted_steps.clear();
    TestExecutor rebuilt(current, reversed, "label", TestDatasetScope::EntireProvidedDataset);
    rebuilt.SetTrainedRun({saved, {}});
    rebuilt.SetModel(moons.model);
    Refused([&] { rebuilt.Test(31); }, "feature column 1");

    // IBatcher may provide rows without column metadata. A named Train set
    // still binds any other role which can identify its columns.
    struct UnnamedRows final : IBatcher {
        explicit UnnamedRows(std::shared_ptr<IBatcher> rows) : inner(std::move(rows)) {}
        Batch GetNextBatch() override { return inner->GetNextBatch(); }
        void Reset() override { inner->Reset(); }
        bool IsEpochComplete() const override { return inner->IsEpochComplete(); }
        size_t GetNumBatches() const override { return inner->GetNumBatches(); }
        size_t GetNumSamples() const override { return inner->GetNumSamples(); }
        void SetRoleTransform(const RoleTransform& t) override { inner->SetRoleTransform(t); }
        void SetFlatten(bool on) override { inner->SetFlatten(on); }
        void SetDropLast(bool on) override { inner->SetDropLast(on); }
        void SetPhase(BatcherPhase phase) override { inner->SetPhase(phase); }
        std::shared_ptr<IBatcher> inner;
    };
    for (bool swapped : {false, true}) {
        auto config = test::MoonsMlpConfig("moons");
        config.preprocessing = {};
        auto roles = TakeRoleBatchers(BuildArrowTrainingBatchers(config, dataset, "label", 32));
        Check(roles.dev && roles.test, "both held-out splits are present");
        roles.dev = std::make_shared<UnnamedRows>(roles.dev);
        ArrowDatasetBatcher rows(reversed, "label", 32, false);
        if (swapped)
            roles.test = std::make_shared<MetricBatchSampler>(rows, MetricSampling::Pairs, MetricMining::Random, 1);
        else
            roles.test = std::make_shared<UnnamedRows>(roles.test);
        TrainingExecutor trainer(config, RunBatchers::Roles(std::move(roles)));
        trainer.Train(1, 32, nullptr, nullptr, nullptr);
        const auto status = trainer.GetMetrics();
        if (swapped) {
            Check(status.terminal_status == "failed" && status.optimizer_step_count == 0 &&
                      status.terminal_reason.find("Test feature column 1") != std::string::npos,
                  "a sampler preserves a named swap after unnamed validation: " + status.terminal_reason);
        } else {
            const auto& trained = trainer.GetConfig();
            const auto* kept = FindFittedStep(trained.fitted_steps, "table_feature_order");
            Check(status.has_test_metrics && status.has_validation_metrics && kept &&
                      kept->text.at("columns") == std::vector<std::string>({"x1", "x2"}),
                  "unnamed held-out roles score and preserve Train columns: " + status.terminal_reason);
        }
    }

    // A supplied validation or test table must fail before the first update,
    // even if a direct caller did not go through the graph's schema preflight.
    for (bool validation : {true, false}) {
        auto config = test::MoonsMlpConfig("moons");
        config.preprocessing = {};
        RoleBatchers roles;
        roles.train = std::make_shared<ArrowDatasetBatcher>(dataset, "label", 32, false);
        (validation ? roles.dev : roles.test) =
            std::make_shared<ArrowDatasetBatcher>(reversed, "label", 32, false);
        TrainingExecutor trainer(config, RunBatchers::Roles(std::move(roles)));
        trainer.Train(1, 32, nullptr, nullptr, nullptr);
        const auto status = trainer.GetMetrics();
        Check(status.terminal_status == "failed" && status.optimizer_step_count == 0 &&
                  status.terminal_reason.find("feature column 1") != std::string::npos &&
                  status.terminal_reason.find(validation ? "Validation" : "Test") != std::string::npos,
              "a swapped held-out feature order is refused before training: " + status.terminal_reason);
    }
}

void CheckBaselineIsTheTestAccuracy() {
    // Far from 0: unscaled rows are values the network never trained on.
    const auto dataset = test::MoonsDataset(400, 11, 50.0);
    const test::TrainedMoons moons = test::TrainMoonsMlp(dataset, 40);
    CheckTableOrder(dataset, moons);

    TestExecutor run(moons.trained, dataset, "label", TestDatasetScope::ConfiguredTestSplit);
    run.SetModel(moons.model);
    run.Test(32);
    const TestingMetrics metrics = run.GetMetrics();
    Check(metrics.is_complete && metrics.row_ids.size() == metrics.ground_truth.size() && !metrics.row_ids.empty(),
          "the test ran and kept its rows");
    Check(metrics.test_accuracy > 0.8f, "the network learned the moons: " + Text(metrics.test_accuracy));

    // The test rows as the table holds them (raw), in the model's order.
    const auto table = dataset->GetArrowTable();
    const auto x1 = std::static_pointer_cast<arrow::DoubleArray>(table->GetColumnByName("x1")->chunk(0));
    const auto x2 = std::static_pointer_cast<arrow::DoubleArray>(table->GetColumnByName("x2")->chunk(0));
    std::vector<std::vector<double>> inputs;
    std::vector<double> truth;
    for (size_t i = 0; i < metrics.row_ids.size(); ++i) {
        const int64_t row = metrics.row_ids[i];
        inputs.push_back({x1->Value(row), x2->Value(row)});
        truth.push_back(metrics.ground_truth[i]);
    }
    const std::vector<std::string> names = {"x1", "x2"};
    Check(ImportanceInputsRefusal(moons.trained, names, {"x2", "label", "x1"}).empty(), "the table has both inputs");

    const std::vector<size_t> both = {0, 1};
    for (const double bad : {1e300, 1e-60, std::numeric_limits<double>::infinity()}) {
        Refused([&] { ImportanceForward(moons.model, moons.trained, {{1.0, bad}}, {0}, true); }, "Float32");
    }
    Refused([&] { ImportanceForward(moons.model, moons.trained, {{1.0, 2.0}}, {1}, true, {"x1"}); }, "name");
    Refused([&] { ImportanceForward(moons.model, moons.trained, inputs, both, false); }, "MSE");
    auto scaled = moons.trained;
    scaled.loss_type = gui::NodeType::MSELoss;
    scaled.output_size = 1;
    scaled.regression_target_transform.enabled = true;
    Refused([&] { ImportanceForward(moons.model, scaled, inputs, both, false); }, "target units");
    const float values[] = {0.0f, 1.0f};
    Refused([&] { ModelOutputsForRows(*moons.model, moons.trained, Tensor({2, 1}, values)); }, "shape");
    Refused([&] { ModelOutputsForRows(*moons.model, scaled, Tensor({1, 2}, values)); }, "width");
    const auto reordered = FeatureImportanceAnalyzer::ComputePermutationImportance(
        ImportanceForward(moons.model, moons.trained, inputs, {1, 0}, true, names),
        ScoredColumns(inputs, {1, 0}), truth, {"x2", "x1"}, 1, "accuracy");
    Check(reordered.success && std::abs(reordered.baseline_score - metrics.test_accuracy) < 1e-6,
          "scoring all columns in reverse order keeps the baseline");
    const auto result = FeatureImportanceAnalyzer::ComputePermutationImportance(
        ImportanceForward(moons.model, moons.trained, inputs, both, true), ScoredColumns(inputs, both), truth, names, 3,
        "accuracy");
    Check(result.success, "permutation importance ran: " + result.error_message);
    Check(std::fabs(result.baseline_score - metrics.test_accuracy) < 1e-6,
          "the baseline is the test's accuracy on the same rows: " + Text(result.baseline_score) + " vs " +
              Text(metrics.test_accuracy));

    // One feature picked: only it is scored, the model still reads both.
    const std::vector<size_t> second = {1};
    const auto one = FeatureImportanceAnalyzer::ComputePermutationImportance(
        ImportanceForward(moons.model, moons.trained, inputs, second, true), ScoredColumns(inputs, second), truth,
        {"x2"}, 3, "accuracy");
    Check(one.success && one.importances.size() == 1 && one.feature_names == std::vector<std::string>({"x2"}) &&
              std::fabs(one.baseline_score - metrics.test_accuracy) < 1e-6,
          "one feature scored, the same baseline");

    // The values kept with the model (a checkpoint) give the same baseline.
    TrainingConfiguration kept = moons.trained;
    kept.preprocessing = GraphPreprocessingConfig{};
    kept.preprocessing.has_normalization = true;
    kept.preprocessing.norm_statistics = "training";
    std::string error;
    Check(RestoreNormalization(NormalizationJson(moons.trained.preprocessing), kept.preprocessing, &error),
          "kept values read back: " + error);
    const auto again = FeatureImportanceAnalyzer::ComputePermutationImportance(
        ImportanceForward(moons.model, kept, inputs, both, true), ScoredColumns(inputs, both), truth, names, 1,
        "accuracy");
    Check(std::fabs(again.baseline_score - metrics.test_accuracy) < 1e-6, "from the kept values, the same baseline");
}

void CheckRefusals() {
    TrainingConfiguration trained = test::MoonsMlpConfig("moons");
    const std::string unmeasured = ImportanceInputsRefusal(trained, {"x1", "x2"}, {"x1", "x2"});
    Check(unmeasured == ModelInputNormalizationRefusal(trained.preprocessing) && !unmeasured.empty(),
          "a model with no measured values is refused: " + unmeasured);
    trained.preprocessing.norm_measured = true;
    const std::string missing = ImportanceInputsRefusal(trained, {"x1", "x2"}, {"x1", "label"});
    Check(missing.find("no column x2") != std::string::npos && missing.find("trained on 2 columns") != std::string::npos,
          "a missing input is named: " + missing);
    Check(!ImportanceInputsRefusal(trained, {}, {"x1"}).empty(), "unknown inputs are refused");
    Check(!ImportanceInputsRefusal(trained, {"x1", "x2"}, {"x1", "x2", "x1"}).empty(),
          "duplicate feature names cannot silently select the first column");
    trained.fields.resize(1);
    Check(ImportanceInputsRefusal(trained, {"x1", "x2"}, {"x1", "x2"}).find("several pins") != std::string::npos,
          "a model of a Data Loader's pins is refused before it is run");
}

// Weight-Based reads every input; the picked ones are kept and ranked again.
void CheckScoredImportance() {
    FeatureImportanceResult all;
    all.success = true;
    all.feature_names = {"a", "b", "c"};
    all.importances = {0.9, 0.2, 0.5};
    all.ranking = {0, 2, 1};
    const auto kept = ScoredImportance(all, {1, 2});
    Check(kept.success && kept.feature_names == std::vector<std::string>({"b", "c"}) &&
              kept.importances == std::vector<double>({0.2, 0.5}) && kept.ranking == std::vector<int>({1, 0}) &&
              kept.importances_std.empty(),
          "the picked inputs, ranked again");
}

// The model inputs are worked out again for another model, even one at the
// same address (the serial), another table or the table loaded again, and
// while none are known (a checkpoint loaded before its Data Input was applied).
void CheckModelInputsCache() {
    int schema_a = 0, schema_b = 0;
    const ModelInputsSource known{3, "moons", &schema_a};
    Check(!ModelInputsOutOfDate(known, {3, "moons", &schema_a}, true), "the same model and table: kept");
    Check(ModelInputsOutOfDate(known, {3, "moons", &schema_a}, false), "none known yet: worked out again");
    Check(ModelInputsOutOfDate({3, "moons", nullptr}, {3, "moons", &schema_a}, false),
          "the Data Input applied after the checkpoint load: worked out again");
    Check(ModelInputsOutOfDate(known, {4, "moons", &schema_a}, true), "a retrain (a new serial): worked out again");
    Check(ModelInputsOutOfDate(known, {3, "moons", &schema_b}, true), "the table loaded again: worked out again");
    Check(ModelInputsOutOfDate(known, {3, "circles", &schema_a}, true), "another table: worked out again");
}

}  // namespace

int main() {
    try {
        if (!test::ActivateTestDevice(test::TrainingTestDevice())) return 1;
        test::PinTrainingDevice();
        CheckRowContract();
        CheckRefusals();
        CheckScoredImportance();
        CheckModelInputsCache();
        CheckRunTestScores();
        CheckBaselineIsTheTestAccuracy();
        const std::string device_error = test::TrainingDeviceProblem();
        Check(device_error.empty(), device_error);
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
    std::cout << "test_feature_importance_inputs: all checks passed\n";
    return 0;
}
