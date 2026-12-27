#include "../src/core/node_executors/decision_tree_trainer.h"
#include "../src/core/node_executors/gradient_boosting_trainer.h"
#include "../src/core/node_executors/random_forest_trainer.h"
#include "../src/core/node_executors/tree_model_artifact.h"

#include <nlohmann/json.hpp>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void Check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << "\n";
        std::exit(1);
    }
}

std::vector<std::vector<double>> Features() {
    return {
        {0.00, 8.00},
        {0.10, 7.00},
        {0.20, 6.00},
        {0.30, 5.00},
        {0.70, 4.00},
        {0.80, 3.00},
        {0.90, 2.00},
        {1.00, 1.00},
    };
}

std::vector<int> Labels() {
    return {0, 0, 0, 0, 1, 1, 1, 1};
}

std::vector<std::string> FeatureNames() {
    return {"x", "z"};
}

std::vector<std::string> ClassLabels() {
    return {"0", "1"};
}

void TestDecisionTreeRoundTrip(const std::filesystem::path& root) {
    cyxwiz::DecisionTreeTrainingOptions options;
    options.max_depth = 2;
    cyxwiz::DecisionTreeTrainer trainer(options);
    const auto features = Features();
    auto model = trainer.Fit(
        features, Labels(), 2, FeatureNames(), ClassLabels(), true);

    const auto path = root / "decision_tree.cyx-tree.json";
    std::string error;
    Check(cyxwiz::SaveDecisionTreeModelArtifact(
              model, path.string(), &error),
          error);
    Check(cyxwiz::ReadTreeModelArtifactType(path.string(), &error) ==
              "DecisionTreeClassifier",
          "DecisionTree artifact type should be readable");

    cyxwiz::DecisionTreeModel loaded;
    Check(cyxwiz::LoadDecisionTreeModelArtifact(
              path.string(), loaded, &error),
          error);
    Check(loaded.PredictClasses(features) == model.PredictClasses(features),
          "DecisionTree predictions should survive artifact round-trip");
    Check(loaded.FeatureNames() == FeatureNames(),
          "DecisionTree feature names should survive artifact round-trip");
    Check(loaded.HasNumericLabels(), "DecisionTree numeric-label flag persists");
}

void TestRandomForestRoundTrip(const std::filesystem::path& root) {
    cyxwiz::RandomForestTrainingOptions options;
    options.n_estimators = 9;
    options.max_depth = 2;
    options.max_features = "all";
    options.seed = 7;
    cyxwiz::RandomForestTrainer trainer(options);
    const auto features = Features();
    auto model = trainer.Fit(
        features, Labels(), 2, FeatureNames(), ClassLabels(), true);

    const auto path = root / "random_forest.cyx-tree.json";
    std::string error;
    Check(cyxwiz::SaveRandomForestModelArtifact(
              model, path.string(), &error),
          error);

    cyxwiz::RandomForestModel loaded;
    Check(cyxwiz::LoadRandomForestModelArtifact(
              path.string(), loaded, &error),
          error);
    Check(loaded.PredictClasses(features) == model.PredictClasses(features),
          "RandomForest predictions should survive artifact round-trip");
    Check(loaded.Trees().size() == model.Trees().size(),
          "RandomForest tree count should survive artifact round-trip");
}

void TestGradientBoostingRoundTrip(const std::filesystem::path& root) {
    cyxwiz::GradientBoostingTrainingOptions options;
    options.n_estimators = 30;
    options.learning_rate = 0.4;
    options.max_depth = 2;
    cyxwiz::GradientBoostingTrainer trainer(options);
    const auto features = Features();
    auto model = trainer.Fit(
        features, Labels(), 2, FeatureNames(), ClassLabels(), true);

    const auto path = root / "gradient_boosting.cyx-tree.json";
    std::string error;
    Check(cyxwiz::SaveGradientBoostingModelArtifact(
              model, path.string(), &error),
          error);

    cyxwiz::GradientBoostingModel loaded;
    Check(cyxwiz::LoadGradientBoostingModelArtifact(
              path.string(), loaded, &error),
          error);
    Check(loaded.PredictClasses(features) == model.PredictClasses(features),
          "GradientBoosting predictions should survive artifact round-trip");
    Check(loaded.Trees().size() == model.Trees().size(),
          "GradientBoosting round count should survive artifact round-trip");
    Check(loaded.LearningRate() == model.LearningRate(),
          "GradientBoosting learning rate should survive artifact round-trip");
    Check(loaded.Objective() == cyxwiz::GradientBoostingObjective::Classes,
          "GradientBoosting classes objective should survive artifact round-trip");
}

nlohmann::json ReadJson(const std::filesystem::path& path) {
    std::ifstream in(path);
    Check(in.good(), "artifact readable: " + path.string());
    return nlohmann::json::parse(in);
}

void WriteJson(const std::filesystem::path& path, const nlohmann::json& document) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out << document.dump(2);
    Check(out.good(), "artifact writable: " + path.string());
}

// The objective numbers (TOFIX274 274.2b1): one tree a round and a number per
// row survive save and load; a file without "objective" is a classes model;
// an unknown objective is refused.
void TestGradientBoostingObjective(const std::filesystem::path& root) {
    cyxwiz::GradientBoostingTrainingOptions options;
    options.n_estimators = 12;
    options.learning_rate = 0.3;
    options.max_depth = 2;
    cyxwiz::GradientBoostingTrainer trainer(options);
    const auto features = Features();
    const std::vector<double> targets = {1.0, 2.0, 3.0, 4.5, 10.0, 11.0, 12.5, 13.0};
    const auto numbers = trainer.FitNumbers(features, targets, FeatureNames());
    Check(numbers.Objective() == cyxwiz::GradientBoostingObjective::Numbers &&
              numbers.Trees().size() == 12 && numbers.Trees().front().size() == 1 &&
              numbers.InitialScores().size() == 1 && numbers.ClassLabels().empty(),
          "a numbers model has one starting score, one tree a round and no classes");

    const auto numbers_path = root / "gradient_boosting_numbers.cyx-tree.json";
    std::string error;
    Check(cyxwiz::SaveGradientBoostingModelArtifact(numbers, numbers_path.string(), &error), error);
    Check(ReadJson(numbers_path).at("model").at("objective") == "numbers",
          "a numbers model saves its objective");
    cyxwiz::GradientBoostingModel loaded;
    Check(cyxwiz::LoadGradientBoostingModelArtifact(numbers_path.string(), loaded, &error), error);
    Check(loaded.Objective() == cyxwiz::GradientBoostingObjective::Numbers,
          "the numbers objective survives the round trip");
    Check(loaded.PredictNumbers(features) == numbers.PredictNumbers(features),
          "a numbers model's predictions survive the round trip");

    // Asking a model for what it does not predict is a programming error.
    bool refused = false;
    try {
        (void)loaded.PredictClasses(features);
    } catch (const std::logic_error&) {
        refused = true;
    }
    Check(refused, "a numbers model refuses to give a class");

    // A classes file saved without "objective" loads as classes.
    const auto classes = trainer.Fit(features, Labels(), 2, FeatureNames(), ClassLabels(), true);
    const auto classes_path = root / "gradient_boosting_no_objective.cyx-tree.json";
    Check(cyxwiz::SaveGradientBoostingModelArtifact(classes, classes_path.string(), &error), error);
    auto document = ReadJson(classes_path);
    Check(document.at("model").at("objective") == "classes", "a classes model saves its objective");
    document["model"].erase("objective");
    WriteJson(classes_path, document);
    cyxwiz::GradientBoostingModel old_file;
    Check(cyxwiz::LoadGradientBoostingModelArtifact(classes_path.string(), old_file, &error), error);
    Check(old_file.Objective() == cyxwiz::GradientBoostingObjective::Classes &&
              old_file.PredictClasses(features) == classes.PredictClasses(features),
          "a file without an objective is a classes model");
    refused = false;
    try {
        (void)old_file.PredictNumbers(features);
    } catch (const std::logic_error&) {
        refused = true;
    }
    Check(refused, "a classes model refuses to give a number");

    // An objective this Engine does not know is refused in words.
    document["model"]["objective"] = "ranks";
    WriteJson(classes_path, document);
    cyxwiz::GradientBoostingModel unknown;
    error.clear();
    Check(!cyxwiz::LoadGradientBoostingModelArtifact(classes_path.string(), unknown, &error),
          "an unknown objective is refused");
    Check(error.find("objective") != std::string::npos && error.find("ranks") != std::string::npos,
          "the refusal names the objective: " + error);
}

// The objective time to event (TOFIX274 274.2b2): one tree a round and a risk
// per row survive save and load, and a file whose rounds hold two trees is
// refused, as a numbers one is.
void TestGradientBoostingTimeToEvent(const std::filesystem::path& root) {
    cyxwiz::GradientBoostingTrainingOptions options;
    options.n_estimators = 12;
    options.learning_rate = 0.3;
    options.max_depth = 2;
    const auto features = Features();
    const std::vector<double> times = {9.0, 8.0, 7.0, 6.0, 4.0, 3.0, 2.0, 1.0};
    const std::vector<double> events = {0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0};
    const auto model = cyxwiz::GradientBoostingTrainer(options).FitTimeToEvent(features, times, events, FeatureNames());

    const auto path = root / "gradient_boosting_time_to_event.cyx-tree.json";
    std::string error;
    Check(cyxwiz::SaveGradientBoostingModelArtifact(model, path.string(), &error), error);
    auto document = ReadJson(path);
    Check(document.at("model").at("objective") == "time_to_event", "a time-to-event model saves its objective");
    cyxwiz::GradientBoostingModel loaded;
    Check(cyxwiz::LoadGradientBoostingModelArtifact(path.string(), loaded, &error), error);
    Check(loaded.Objective() == cyxwiz::GradientBoostingObjective::TimeToEvent && loaded.Trees().size() == 12 &&
              loaded.ClassLabels().empty(),
          "the time-to-event objective and its rounds survive the round trip");
    Check(loaded.PredictNumbers(features) == model.PredictNumbers(features),
          "a time-to-event model's risks survive the round trip");

    auto& first_round = document["model"]["trees"][0];
    first_round.push_back(nlohmann::json(first_round[0]));
    WriteJson(path, document);
    cyxwiz::GradientBoostingModel two_trees;
    error.clear();
    Check(!cyxwiz::LoadGradientBoostingModelArtifact(path.string(), two_trees, &error) &&
              error.find("time_to_event") != std::string::npos && error.find("one tree a round") != std::string::npos,
          "a time-to-event file with two trees a round is refused: " + error);
}

} // namespace

int main() {
    const auto root =
        std::filesystem::temp_directory_path() / "cyxwiz_tree_model_artifacts";
    std::filesystem::remove_all(root);
    std::filesystem::create_directories(root);

    TestDecisionTreeRoundTrip(root);
    TestRandomForestRoundTrip(root);
    TestGradientBoostingRoundTrip(root);
    TestGradientBoostingObjective(root);
    TestGradientBoostingTimeToEvent(root);

    std::filesystem::remove_all(root);
    std::cout << "Tree model artifact round-trip passed\n";
    return 0;
}
