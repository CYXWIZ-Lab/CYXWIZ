// Feature Importance feeds the model as Run Test does (TOFIX145 G48): on a
// network trained with Normalize "From the training rows", the permutation
// baseline on the test rows equals the test's accuracy on the same rows; the
// picked features are only the ones scored; a table without a model input,
// or a model that kept no measured values, is refused with words.

#include "../src/core/feature_importance_inputs.h"
#include "../src/core/model_input_normalization.h"
#include "../src/core/normalize_from_training.h"
#include "../src/core/test_executor.h"
#include "support/moons_mlp_fixture.h"

#include <cyxwiz/feature_importance.h>

#include <cmath>
#include <cstdlib>
#include <iostream>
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

void CheckBaselineIsTheTestAccuracy() {
    // Far from 0: unscaled rows are values the network never trained on.
    const auto dataset = test::MoonsDataset(400, 11, 50.0);
    const test::TrainedMoons moons = test::TrainMoonsMlp(dataset, 40);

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
        CheckRefusals();
        CheckScoredImportance();
        CheckModelInputsCache();
        CheckBaselineIsTheTestAccuracy();
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
    std::cout << "test_feature_importance_inputs: all checks passed\n";
    return 0;
}
