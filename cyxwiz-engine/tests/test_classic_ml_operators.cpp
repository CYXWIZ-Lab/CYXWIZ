// Classic ML node operators (TOFIX145 Group C): text and numeric labels in
// scikit-learn's sorted class order, the prediction column, the saved
// cyxwiz_classic_model artifact, and the Classic Model Predictor reading it back.
// The Cox Model (TOFIX269 269.2): fitted on the Train rows only, every row's
// risk, the coefficients, the C-index of each part, the predictor's risk and
// its refusals in words. Its L1 share (TOFIX274 274.3): refused outside 0..1,
// the zeroed coefficients on the outcome line and as nulls in Coefficients,
// saved with the model, and a row with no value in a zeroed feature scored.
// Two steps in a row need two prediction column names (TOFIX274 274.2c).

#include "../src/core/node_executors/classic_model_predictor_operator.h"
#include "../src/core/node_executors/cox_model_operator.h"
#include "../src/core/split_partitioning.h"
#include "../src/core/node_executors/decision_tree_operator.h"
#include "../src/core/node_executors/feature_matrix_utils.h"
#include "../src/core/node_executors/gradient_boosting_operator.h"
#include "../src/core/node_executors/knn_operator.h"
#include "../src/core/node_executors/logistic_regression_operator.h"
#include "../src/core/node_executors/naive_bayes_operator.h"
#include "../src/core/node_executors/random_forest_operator.h"
#include "../src/core/node_executors/regression_model_predictor_operator.h"
#include "../src/core/node_executors/regression_operators.h"
#include "../src/core/node_executors/svm_operators.h"
#include "../src/core/node_executors/tree_model_predictor_operator.h"

#include <arrow/api.h>
#include <nlohmann/json.hpp>

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

void Check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << "\n";
        std::exit(1);
    }
}

std::shared_ptr<arrow::Array> Doubles(const std::vector<double>& values) {
    arrow::DoubleBuilder builder;
    Check(builder.AppendValues(values).ok(), "append doubles");
    std::shared_ptr<arrow::Array> array;
    Check(builder.Finish(&array).ok(), "finish doubles");
    return array;
}

std::shared_ptr<arrow::Array> Strings(const std::vector<std::string>& values) {
    arrow::StringBuilder builder;
    Check(builder.AppendValues(values).ok(), "append strings");
    std::shared_ptr<arrow::Array> array;
    Check(builder.Finish(&array).ok(), "finish strings");
    return array;
}

// "zebra" comes first in the rows; sorted order makes "apple" class 0.
std::shared_ptr<arrow::Table> TextLabelTable() {
    auto schema = arrow::schema({
        arrow::field("x", arrow::float64()),
        arrow::field("z", arrow::float64()),
        arrow::field("animal", arrow::utf8()),
    });
    return arrow::Table::Make(schema, {
        Doubles({0.9, 1.0, 0.8, 0.0, 0.1, 0.2}),
        Doubles({2.0, 1.0, 1.5, 8.0, 7.0, 7.5}),
        Strings({"zebra", "zebra", "zebra", "apple", "apple", "apple"}),
    });
}

// Numeric labels 10 and 2: numbers sort by value, so 2 is class 0.
std::shared_ptr<arrow::Table> NumericLabelTable() {
    auto schema = arrow::schema({
        arrow::field("x", arrow::float64()),
        arrow::field("label", arrow::float64()),
    });
    return arrow::Table::Make(schema, {
        Doubles({5.0, 5.2, 4.9, 0.0, 0.1, -0.1}),
        Doubles({10.0, 10.0, 10.0, 2.0, 2.0, 2.0}),
    });
}

nlohmann::json ReadJson(const fs::path& path) {
    std::ifstream in(path);
    Check(in.good(), "artifact readable: " + path.string());
    return nlohmann::json::parse(in);
}

std::shared_ptr<arrow::Table> CheckTextLabels(const fs::path& model_path) {
    cyxwiz::NaiveBayesClassifierOperator op;
    std::string error;
    Check(op.Configure({{"target_col", "animal"}, {"prediction_col", "guess"},
                        {"model_path", model_path.string()}},
                       error),
          "NB configures: " + error);
    auto result = op.Apply(TextLabelTable());
    Check(result.ok(), "NB applies on text labels: " + result.status().ToString());
    const auto table = *result;
    Check(table->num_columns() == 4 && table->num_rows() == 6, "NB appends one column");
    const auto guess = table->GetColumnByName("guess");
    Check(guess != nullptr && guess->type()->id() == arrow::Type::STRING,
          "text labels predict text");
    const auto chunk = std::static_pointer_cast<arrow::StringArray>(guess->chunk(0));
    Check(chunk->GetString(0) == "zebra" && chunk->GetString(3) == "apple",
          "NB predicts the separable rows");

    const auto doc = ReadJson(model_path);
    Check(doc["format"] == "cyxwiz_classic_model" &&
              doc["model_type"] == "NaiveBayesClassifier",
          "artifact envelope names the classic model");
    const auto& model = doc["model"];
    Check(model["class_labels"] == nlohmann::json::array({"apple", "zebra"}),
          "class labels in sorted order: " + model["class_labels"].dump());
    Check(model["feature_names"] == nlohmann::json::array({"x", "z"}) &&
              model["numeric_labels"] == false,
          "feature names auto-detected without the target");
    const auto& params = model["parameters"];
    Check(params["class_prior"].size() == 2 && params["theta"].size() == 2 &&
              params["var"].size() == 2,
          "fitted parameters per class");
    // apple (class 0) has small x.
    Check(params["theta"][0][0].get<double>() < 0.5 &&
              params["theta"][1][0].get<double>() > 0.5,
          "class 0 is apple after sorting");
    return table;
}

std::shared_ptr<arrow::Table> CheckNumericLabels(const fs::path& model_path) {
    cyxwiz::NaiveBayesClassifierOperator op;
    std::string error;
    Check(op.Configure({{"target_col", "label"}, {"model_path", model_path.string()}}, error),
          "NB configures: " + error);
    auto result = op.Apply(NumericLabelTable());
    Check(result.ok(), "NB applies on numeric labels: " + result.status().ToString());
    const auto prediction = (*result)->GetColumnByName("prediction");
    Check(prediction != nullptr && prediction->type()->id() == arrow::Type::DOUBLE,
          "numeric labels predict numbers");
    const auto chunk = std::static_pointer_cast<arrow::DoubleArray>(prediction->chunk(0));
    Check(chunk->Value(0) == 10.0 && chunk->Value(3) == 2.0, "NB predicts numeric labels");
    const auto doc = ReadJson(model_path);
    Check(std::stod(doc["model"]["class_labels"][0].get<std::string>()) == 2.0 &&
              doc["model"]["numeric_labels"] == true,
          "numeric classes sort by value: " + doc["model"]["class_labels"].dump());
    return *result;
}

std::shared_ptr<arrow::Table> CheckKNN(const fs::path& model_path) {
    cyxwiz::KNNClassifierOperator op;
    std::string error;
    Check(op.Configure({{"target_col", "animal"}, {"n_neighbors", "3"}, {"weights", "distance"},
                        {"metric", "manhattan"}, {"model_path", model_path.string()}},
                       error),
          "KNN configures: " + error);
    auto result = op.Apply(TextLabelTable());
    Check(result.ok(), "KNN applies on text labels: " + result.status().ToString());
    const auto chunk =
        std::static_pointer_cast<arrow::StringArray>((*result)->GetColumnByName("prediction")->chunk(0));
    Check(chunk->GetString(0) == "zebra" && chunk->GetString(5) == "apple", "KNN predicts the separable rows");
    const auto doc = ReadJson(model_path);
    const auto& model = doc["model"];
    Check(doc["model_type"] == "KNNClassifier" &&
              model["class_labels"] == nlohmann::json::array({"apple", "zebra"}),
          "KNN artifact in sorted class order");
    const auto& params = model["parameters"];
    Check(params["n_neighbors"] == 3 && params["weights"] == "distance" && params["metric"] == "manhattan" &&
              params["x"].size() == 6 && params["labels"][0] == 1,
          "KNN artifact keeps its training rows and settings: " + params.dump());

    cyxwiz::KNNClassifierOperator too_many;
    Check(too_many.Configure({{"target_col", "animal"}, {"n_neighbors", "7"}}, error), "KNN configures k=7");
    Check(!too_many.Apply(TextLabelTable()).ok(), "KNN refuses more neighbours than rows");
    return *result;
}

std::shared_ptr<arrow::Table> CheckLogistic(const fs::path& model_path) {
    cyxwiz::LogisticRegressionOperator op;
    std::string error;
    Check(op.Configure({{"target_col", "animal"}, {"C", "10"}, {"model_path", model_path.string()}}, error),
          "Logistic configures: " + error);
    auto result = op.Apply(TextLabelTable());
    Check(result.ok(), "Logistic applies on text labels: " + result.status().ToString());
    const auto chunk =
        std::static_pointer_cast<arrow::StringArray>((*result)->GetColumnByName("prediction")->chunk(0));
    Check(chunk->GetString(0) == "zebra" && chunk->GetString(5) == "apple", "Logistic predicts the separable rows");
    const auto doc = ReadJson(model_path);
    const auto& params = doc["model"]["parameters"];
    Check(doc["model_type"] == "LogisticRegressionNode" && params["coef"].size() == 1 &&
              params["coef"][0].size() == 2 && params["intercept"].size() == 1 && params["converged"] == true,
          "two classes save one coefficient row: " + params.dump());
    return *result;
}

std::shared_ptr<arrow::Table> CheckSVC(const fs::path& model_path) {
    cyxwiz::SVMClassifierOperator op;
    std::string error;
    Check(op.Configure({{"target_col", "animal"}, {"kernel", "rbf"}, {"gamma", "auto"},
                        {"model_path", model_path.string()}},
                       error),
          "SVC configures: " + error);
    auto result = op.Apply(TextLabelTable());
    Check(result.ok(), "SVC applies on text labels: " + result.status().ToString());
    const auto chunk =
        std::static_pointer_cast<arrow::StringArray>((*result)->GetColumnByName("prediction")->chunk(0));
    Check(chunk->GetString(0) == "zebra" && chunk->GetString(5) == "apple", "SVC predicts the separable rows");
    const auto doc = ReadJson(model_path);
    const auto& params = doc["model"]["parameters"];
    Check(doc["model_type"] == "SVMClassifier" && params["gamma"] == 0.5 && params["gamma_setting"] == "auto" &&
              params["pair_first"].size() == 1 && params["rho"].size() == 1 && params["converged"] == true &&
              !params["support_vectors"].empty(),
          "SVC artifact keeps the support vectors and resolved gamma: " + params.dump());
    return *result;
}

std::shared_ptr<arrow::Table> CheckSVR(const fs::path& model_path) {
    // y = 2 x + 1 on six rows; a linear SVR with a tight tube recovers it.
    auto schema = arrow::schema({arrow::field("x", arrow::float64()), arrow::field("y", arrow::float64())});
    const auto table = arrow::Table::Make(schema, {Doubles({0.0, 1.0, 2.0, 3.0, 4.0, 5.0}),
                                                   Doubles({1.0, 3.0, 5.0, 7.0, 9.0, 11.0})});
    cyxwiz::SVMRegressorOperator op;
    std::string error;
    Check(op.Configure({{"target_col", "y"}, {"kernel", "linear"}, {"C", "100"}, {"epsilon", "0.01"},
                        {"model_path", model_path.string()}},
                       error),
          "SVR configures: " + error);
    auto result = op.Apply(table);
    Check(result.ok(), "SVR applies: " + result.status().ToString());
    const auto chunk = std::static_pointer_cast<arrow::DoubleArray>((*result)->GetColumnByName("prediction")->chunk(0));
    for (int64_t r = 0; r < 6; ++r)
        Check(std::abs(chunk->Value(r) - (2.0 * static_cast<double>(r) + 1.0)) <= 0.011,
              "SVR follows y = 2x + 1 within epsilon at row " + std::to_string(r));
    const auto doc = ReadJson(model_path);
    Check(doc["model_type"] == "SVMRegressor" && doc["model"]["parameters"]["epsilon"] == 0.01 &&
              doc["model"]["target"] == "y",
          "SVR artifact names its target and epsilon");

    // A prediction column name already taken: refused before the fit, so the
    // model saved above stays.
    const auto saved_at = fs::last_write_time(model_path);
    cyxwiz::SVMRegressorOperator taken_name;
    Check(taken_name.Configure({{"target_col", "y"}, {"kernel", "linear"}, {"prediction_col", "y"},
                                {"model_path", model_path.string()}},
                               error),
          "SVR configures with a taken name: " + error);
    const auto taken = taken_name.Apply(table);
    Check(!taken.ok() && taken.status().message().find("'y' already exists") != std::string::npos,
          "SVR refuses a prediction column the table has: " + taken.status().ToString());
    Check(fs::last_write_time(model_path) == saved_at && ReadJson(model_path) == doc,
          "the refused SVR run leaves the saved model as it was");

    cyxwiz::SVMRegressorOperator text_target;
    Check(text_target.Configure({{"target_col", "animal"}}, error), "SVR configures on text");
    Check(!text_target.Apply(TextLabelTable()).ok(), "SVR refuses a text target");
    return *result;
}

// The trainer's input without its target and with the columns reversed: the
// predictor finds features by name.
std::shared_ptr<arrow::Table> ScoringTable(const std::shared_ptr<arrow::Table>& trained_on, const std::string& target) {
    std::vector<std::shared_ptr<arrow::Field>> fields;
    std::vector<std::shared_ptr<arrow::ChunkedArray>> columns;
    for (int c = trained_on->num_columns() - 1; c >= 0; --c) {
        if (trained_on->schema()->field(c)->name() == target) continue;
        fields.push_back(trained_on->schema()->field(c));
        columns.push_back(trained_on->column(c));
    }
    return arrow::Table::Make(arrow::schema(fields), columns);
}

// The saved model, read back by the Classic Model Predictor, predicts what the
// trainer predicted.
void CheckPredictor(const fs::path& model_path, const std::shared_ptr<arrow::Table>& trained,
                    const std::string& target, const std::string& trainer_prediction_col) {
    cyxwiz::ClassicModelPredictorOperator op;
    std::string error;
    Check(op.Configure({{"model_path", model_path.string()}, {"prediction_col", "scored"}}, error),
          "predictor configures: " + error);
    std::vector<cyxwiz::PipelineOperatorCacheDependency> dependencies;
    Check(op.CollectCacheDependencies(dependencies, error) && dependencies.size() == 1 &&
              dependencies[0].path == model_path.string(),
          "predictor depends on the model file: " + error);
    auto result = op.Apply(ScoringTable(trained, target));
    Check(result.ok(), "predictor applies " + model_path.filename().string() + ": " + result.status().ToString());
    const auto scored = (*result)->GetColumnByName("scored");
    const auto expected = trained->GetColumnByName(trainer_prediction_col);
    Check(scored != nullptr && expected != nullptr && scored->Equals(*expected),
          "predictor reproduces the trainer's predictions for " + model_path.filename().string());
}

// Probability columns: <prediction>_p_<class> in class order, rows summing to 1;
// the predictor writes the same ones from the saved model.
void CheckProbabilityColumns(const fs::path& dir) {
    std::string error;
    const fs::path nb_path = dir / "nb_proba.cyxclassic.json";
    cyxwiz::NaiveBayesClassifierOperator nb;
    Check(nb.Configure({{"target_col", "animal"}, {"probability_columns", "true"}, {"model_path", nb_path.string()}},
                       error),
          "NB configures with probability columns: " + error);
    auto nb_result = nb.Apply(TextLabelTable());
    Check(nb_result.ok(), "NB applies with probability columns: " + nb_result.status().ToString());
    const auto apple = (*nb_result)->GetColumnByName("prediction_p_apple");
    const auto zebra = (*nb_result)->GetColumnByName("prediction_p_zebra");
    Check(apple && zebra && apple->type()->id() == arrow::Type::DOUBLE, "NB writes one probability column per class");
    const auto a = std::static_pointer_cast<arrow::DoubleArray>(apple->chunk(0));
    const auto z = std::static_pointer_cast<arrow::DoubleArray>(zebra->chunk(0));
    for (int64_t r = 0; r < a->length(); ++r)
        Check(std::abs(a->Value(r) + z->Value(r) - 1.0) < 1e-9, "probabilities sum to 1 in row " + std::to_string(r));
    Check(z->Value(0) > 0.5 && a->Value(3) > 0.5, "the probabilities favour the predicted class");

    cyxwiz::NaiveBayesClassifierOperator bad;
    Check(!bad.Configure({{"target_col", "animal"}, {"probability_columns", "maybe"}}, error) &&
              error.find("probability_columns") != std::string::npos,
          "probability_columns must be true or false");

    // SVC: Platt calibration on 5 folds, saved with the model.
    const fs::path svc_path = dir / "svc_proba.cyxclassic.json";
    cyxwiz::SVMClassifierOperator svc;
    Check(svc.Configure({{"target_col", "animal"}, {"kernel", "linear"}, {"probability_columns", "true"},
                         {"random_state", "3"}, {"model_path", svc_path.string()}},
                        error),
          "SVC configures with probability columns: " + error);
    auto svc_result = svc.Apply(TextLabelTable());
    Check(svc_result.ok(), "SVC applies with probability columns: " + svc_result.status().ToString());
    Check((*svc_result)->GetColumnByName("prediction_p_apple") && (*svc_result)->GetColumnByName("prediction_p_zebra"),
          "SVC writes probability columns");
    const auto doc = ReadJson(svc_path);
    const auto& params = doc["model"]["parameters"];
    Check(params["prob_a"].size() == 1 && params["prob_b"].size() == 1 && params["random_state"] == 3,
          "SVC saves its Platt sigmoid and random_state: " + params.dump());

    cyxwiz::SVMClassifierOperator negative_seed;
    Check(!negative_seed.Configure({{"target_col", "animal"}, {"random_state", "-1"}}, error),
          "SVC refuses a negative random_state");

    // The predictor writes the trainer's probability columns from the saved models.
    for (const auto& [path, trained] : {std::pair{nb_path, *nb_result}, std::pair{svc_path, *svc_result}}) {
        cyxwiz::ClassicModelPredictorOperator predictor;
        Check(predictor.Configure({{"model_path", path.string()}, {"probability_columns", "true"}}, error),
              "predictor configures with probability columns: " + error);
        auto scored = predictor.Apply(ScoringTable(TextLabelTable(), "animal"));
        Check(scored.ok(), "predictor writes probability columns: " + scored.status().ToString());
        for (const char* column : {"prediction_p_apple", "prediction_p_zebra"}) {
            const auto got = (*scored)->GetColumnByName(column);
            const auto want = trained->GetColumnByName(column);
            Check(got && want && got->ApproxEquals(*want), std::string("predictor reproduces ") + column + " from " +
                                                               path.filename().string());
        }
    }

    // An SVC saved without probabilities: the predictor says how to get them.
    cyxwiz::ClassicModelPredictorOperator no_probabilities;
    Check(no_probabilities.Configure({{"model_path", (dir / "svc_text.cyxclassic.json").string()},
                                      {"probability_columns", "true"}},
                                     error),
          "predictor configures");
    auto refused = no_probabilities.Apply(ScoringTable(TextLabelTable(), "animal"));
    Check(!refused.ok() && refused.status().ToString().find("without probabilities") != std::string::npos,
          "predictor refuses SVC probabilities the model lacks: " + refused.status().ToString());
}

void CheckPredictorRefusals(const fs::path& dir) {
    std::string error;
    cyxwiz::ClassicModelPredictorOperator no_model;
    Check(!no_model.Configure({}, error) && error.find("Model output") != std::string::npos,
          "predictor asks for a model: " + error);

    const fs::path other = dir / "other_format.json";
    std::ofstream(other) << R"({"format":"cyxwiz_tree_model","version":1,"model_type":"DecisionTreeClassifier","model":{}})";
    cyxwiz::ClassicModelPredictorOperator wrong_format;
    Check(wrong_format.Configure({{"model_path", other.string()}}, error), "predictor configures on another format");
    auto result = wrong_format.Apply(TextLabelTable());
    Check(!result.ok() && result.status().ToString().find("cyxwiz_classic_model") != std::string::npos,
          "predictor refuses another artifact format: " + result.status().ToString());

    const fs::path unknown = dir / "unknown_type.json";
    std::ofstream(unknown) << R"({"format":"cyxwiz_classic_model","version":1,"model_type":"Perceptron","model":)"
                              R"({"feature_names":["x"],"class_labels":["a","b"],"parameters":{}}})";
    cyxwiz::ClassicModelPredictorOperator unknown_type;
    Check(unknown_type.Configure({{"model_path", unknown.string()}}, error), "predictor configures on unknown type");
    result = unknown_type.Apply(TextLabelTable());
    Check(!result.ok() && result.status().ToString().find("Perceptron") != std::string::npos,
          "predictor names an unknown model type: " + result.status().ToString());

    cyxwiz::ClassicModelPredictorOperator missing_feature;
    Check(missing_feature.Configure({{"model_path", (dir / "nb_text.cyxclassic.json").string()}}, error),
          "predictor configures");
    result = missing_feature.Apply(NumericLabelTable());
    Check(!result.ok() && result.status().ToString().find("no column z") != std::string::npos,
          "predictor names the missing feature column: " + result.status().ToString());
}

// A time-to-event table: x1 shortens the time, x2 lengthens it, x3 is noise;
// rows 0-29 Train, 30-39 Validation, 40-49 Test when `partition`.
std::shared_ptr<arrow::Table> TimeToEventTable(bool partition, double event_code = 1.0) {
    std::vector<double> x1, x2, x3, duration, event;
    uint32_t state = 269;
    auto uniform = [&state]() {
        state = state * 1664525u + 1013904223u;
        return (static_cast<double>(state) + 0.5) / 4294967296.0;
    };
    for (int i = 0; i < 50; ++i) {
        const double a = uniform() * 2.0 - 1.0, b = uniform() * 2.0 - 1.0, c = uniform() * 2.0 - 1.0;
        const double rate = 0.1 * std::exp(1.2 * a - 0.7 * b);
        const double t = -std::log(uniform()) / rate;
        const double follow_up = 5.0 + 20.0 * uniform();
        x1.push_back(a);
        x2.push_back(b);
        x3.push_back(c);
        duration.push_back(std::round(std::min(t, follow_up) * 10.0) / 10.0 + 0.1);
        event.push_back(t <= follow_up ? event_code : 0.0);
    }
    std::vector<std::shared_ptr<arrow::Field>> fields = {
        arrow::field("x1", arrow::float64()), arrow::field("x2", arrow::float64()), arrow::field("x3", arrow::float64()),
        arrow::field("duration", arrow::float64()), arrow::field("event", arrow::float64())};
    std::vector<std::shared_ptr<arrow::Array>> columns = {Doubles(x1), Doubles(x2), Doubles(x3), Doubles(duration),
                                                          Doubles(event)};
    if (partition) {
        arrow::Int8Builder parts;
        for (int i = 0; i < 50; ++i) Check(parts.Append(static_cast<int8_t>(i < 30 ? 0 : i < 40 ? 1 : 2)).ok(), "part");
        std::shared_ptr<arrow::Array> array;
        Check(parts.Finish(&array).ok(), "finish parts");
        fields.push_back(arrow::field(cyxwiz::kSplitPartitionColumn, arrow::int8()));
        columns.push_back(array);
    }
    return arrow::Table::Make(arrow::schema(fields), columns);
}

double At(const std::shared_ptr<arrow::Table>& table, const std::string& column, int64_t row) {
    const auto chunked = table->GetColumnByName(column);
    Check(chunked != nullptr, "column " + column);
    auto scalar = chunked->GetScalar(row);
    Check(scalar.ok(), "scalar " + column);
    return std::static_pointer_cast<arrow::DoubleScalar>(*scalar)->value;
}

void CheckCoxModel(const fs::path& dir) {
    const fs::path model_path = dir / "cox.cyxclassic.json";
    const auto table = TimeToEventTable(true);
    cyxwiz::CoxModelOperator op;
    std::string error;
    Check(op.Configure({{"target_col", "duration"}, {"event_column", "event"}, {"penalizer", "0.05"},
                        {"model_path", model_path.string()}},
                       error),
          "Cox configures: " + error);
    auto result = op.Apply(table);
    Check(result.ok(), "Cox fits: " + result.status().ToString());
    const auto out = *result;

    // The same fit as FitCoxModel on the Train rows alone (features x1, x2, x3:
    // the partition column is the run's own), the features read as 32-bit
    // numbers as every classic model node reads them (ReadFeatureMatrix).
    const auto f32 = [&](const char* column, int64_t i) { return static_cast<double>(static_cast<float>(At(table, column, i))); };
    std::vector<std::vector<double>> x;
    std::vector<double> t, e;
    for (int64_t i = 0; i < 30; ++i) {
        x.push_back({f32("x1", i), f32("x2", i), f32("x3", i)});
        t.push_back(At(table, "duration", i));
        e.push_back(At(table, "event", i));
    }
    cyxwiz::CoxFitOptions options;
    options.penalizer = 0.05;
    const cyxwiz::CoxFit fit = cyxwiz::FitCoxModel(x, t, e, options);
    Check(fit.success && fit.converged, "the Train rows fit alone: " + fit.error);
    Check(fit.coef[0] > 0.0 && fit.coef[1] < 0.0, "x1 raises the risk and x2 lowers it");
    for (int64_t i = 0; i < 50; ++i) {
        const double expected = (f32("x1", i) - fit.mean[0]) * fit.coef[0] + (f32("x2", i) - fit.mean[1]) * fit.coef[1] +
                                (f32("x3", i) - fit.mean[2]) * fit.coef[2];
        Check(std::abs(At(out, "risk", i) - expected) < 1e-12,
              "every row's risk is the Train fit's log partial hazard (row " + std::to_string(i) + ": " +
                  std::to_string(At(out, "risk", i)) + " vs " + std::to_string(expected) + ")");
    }
    const auto extra = op.ExtraOutputs();
    Check(extra.size() == 2 && !extra[0] && extra[1] && extra[1]->num_rows() == 3 &&
              std::abs(At(extra[1], "coefficient", 0) - fit.coef[0]) < 1e-12 &&
              std::abs(At(extra[1], "hazard_ratio", 1) - std::exp(fit.coef[1])) < 1e-12 &&
              std::abs(At(extra[1], "standard_error", 2) - fit.standard_error[2]) < 1e-12,
          "Coefficients: one row per feature, as fitted");
    const std::string outcome = op.OutcomeSummary();
    Check(outcome.find("Train C-index") != std::string::npos && outcome.find("validation") != std::string::npos &&
              outcome.find("test") != std::string::npos && outcome.find("(30 rows)") != std::string::npos,
          "the outcome gives the C-index of each part: " + outcome);
    const auto artifact = ReadJson(model_path);
    Check(artifact.value("model_type", "") == "CoxModel" &&
              artifact["model"]["parameters"]["c_index"].contains("train") &&
              artifact["model"]["feature_names"].size() == 3,
          "the saved Cox model has its features and the Train C-index");

    // The predictor gives the same risk from the saved model, with no time or event.
    cyxwiz::ClassicModelPredictorOperator predictor;
    Check(predictor.Configure({{"model_path", model_path.string()}, {"prediction_col", "scored"}}, error),
          "predictor configures for Cox: " + error);
    auto scored = predictor.Apply(arrow::Table::Make(
        arrow::schema({table->schema()->field(0), table->schema()->field(1), table->schema()->field(2)}),
        {table->column(0), table->column(1), table->column(2)}));
    Check(scored.ok(), "predictor applies the Cox model: " + scored.status().ToString());
    for (int64_t i = 0; i < 50; ++i)
        Check(std::abs(At(*scored, "scored", i) - At(out, "risk", i)) < 1e-12, "the predictor's risk is the node's");
    cyxwiz::ClassicModelPredictorOperator probabilities;
    Check(probabilities.Configure({{"model_path", model_path.string()}, {"probability_columns", "true"}}, error),
          "predictor configures with probability columns");
    auto refused = probabilities.Apply(table);
    Check(!refused.ok() && refused.status().ToString().find("gives a risk") != std::string::npos,
          "a Cox model has no class probabilities: " + refused.status().ToString());

    // The L1 share (TOFIX274 274.3): the part of the penalizer that is L1,
    // 0 to 1, refused otherwise in words.
    for (const char* bad : {"-0.1", "1.5", "x"}) {
        cyxwiz::CoxModelOperator cox;
        std::string bad_error;
        Check(!cox.Configure({{"target_col", "duration"}, {"event_column", "event"}, {"l1_ratio", bad}}, bad_error) &&
                  bad_error.find("l1_ratio") != std::string::npos,
              std::string("an L1 share of ") + bad + " is refused, naming l1_ratio; found " +
                  (bad_error.empty() ? std::string("it accepted") : "'" + bad_error + "'"));
    }
    // With an L1 share the weak features' coefficients are exactly 0: the
    // smallest penalizer of the list below that sets some, but not all, of
    // the Train rows' three to 0 (x3 has no effect on the times).
    {
        const char* penalizers[] = {"0.01", "0.015", "0.02", "0.03", "0.04", "0.05", "0.07", "0.1", "0.13", "0.17",
                                    "0.22", "0.3", "0.4", "0.5", "0.65", "0.8", "1", "1.3", "1.7", "2.2", "3"};
        std::string chosen;
        cyxwiz::CoxFit l1_fit;
        std::string tried;
        for (const char* p : penalizers) {
            cyxwiz::CoxFitOptions l1_options;
            l1_options.penalizer = std::stod(p);
            l1_options.l1_ratio = 1.0;
            l1_fit = cyxwiz::FitCoxModel(x, t, e, l1_options);
            tried += std::string(tried.empty() ? "" : ", ") + p + ": " +
                     (l1_fit.success ? std::to_string(l1_fit.zeroed.size()) + " zero" : "refused");
            if (l1_fit.success && !l1_fit.zeroed.empty() && l1_fit.zeroed.size() < 3) {
                chosen = p;
                break;
            }
        }
        Check(!chosen.empty(), "a penalizer with an L1 share 1 sets some but not all of the 3 coefficients to 0 (" +
                                   tried + ")");
        const fs::path l1_path = dir / "cox_l1.cyxclassic.json";
        cyxwiz::CoxModelOperator cox;
        Check(cox.Configure({{"target_col", "duration"}, {"event_column", "event"}, {"penalizer", chosen},
                             {"l1_ratio", "1"}, {"model_path", l1_path.string()}},
                            error),
              "Cox configures with an L1 share: " + error);
        auto l1_out = cox.Apply(table);
        Check(l1_out.ok(), "Cox fits with an L1 share: " + l1_out.status().ToString());
        const size_t zeros = l1_fit.zeroed.size();
        const std::string words = std::to_string(zeros) + " of 3 coefficients " + (zeros == 1 ? "is 0" : "are 0");
        Check(cox.OutcomeSummary().find(" \xC2\xB7 " + words) != std::string::npos &&
                  cyxwiz::CoxZeroedNote(l1_fit) == words,
              "the outcome line says '" + words + "' (penalizer " + chosen + "); found: " + cox.OutcomeSummary());
        const auto l1_coefficients = cox.ExtraOutputs().size() == 2 ? cox.ExtraOutputs()[1] : nullptr;
        Check(l1_coefficients && l1_coefficients->num_rows() == 3, "Coefficients: one row per feature with an L1 share");
        const auto is_null = [&](const char* column, int64_t row) {
            const auto scalar = l1_coefficients->GetColumnByName(column)->GetScalar(row);
            return scalar.ok() && !(*scalar)->is_valid;
        };
        for (int64_t k = 0; k < 3; ++k) {
            const bool zeroed = std::find(l1_fit.zeroed.begin(), l1_fit.zeroed.end(), static_cast<size_t>(k)) !=
                                l1_fit.zeroed.end();
            const double coefficient = At(l1_coefficients, "coefficient", k);
            Check(zeroed ? coefficient == 0.0 && At(l1_coefficients, "hazard_ratio", k) == 1.0 &&
                               is_null("standard_error", k) && is_null("z", k) && is_null("p_value", k)
                         : coefficient != 0.0 && !is_null("standard_error", k) && !is_null("p_value", k),
                  "Coefficients row " + std::to_string(k) + (zeroed ? " (set to 0)" : " (not 0)") +
                      ": expected " + (zeroed ? "coefficient 0, hazard ratio 1 and null figures" : "its figures") +
                      ", found coefficient " + std::to_string(coefficient));
        }
        const auto l1_artifact = ReadJson(l1_path);
        Check(l1_artifact["model"]["parameters"].contains("l1_ratio") &&
                  l1_artifact["model"]["parameters"]["l1_ratio"].get<double>() == 1.0,
              "the saved Cox model holds its L1 share 1");
        // A row with no value in a feature set to 0 keeps its risk: the
        // predictor reads the saved model on rows whose zeroed features are
        // all empty and gives the node's risk.
        std::vector<std::shared_ptr<arrow::Field>> fields;
        std::vector<std::shared_ptr<arrow::Array>> columns;
        for (int k = 0; k < 3; ++k) {
            const bool zeroed = std::find(l1_fit.zeroed.begin(), l1_fit.zeroed.end(), static_cast<size_t>(k)) !=
                                l1_fit.zeroed.end();
            fields.push_back(table->schema()->field(k));
            columns.push_back(zeroed ? Doubles(std::vector<double>(50, NAN)) : table->column(k)->chunk(0));
        }
        cyxwiz::ClassicModelPredictorOperator l1_predictor;
        Check(l1_predictor.Configure({{"model_path", l1_path.string()}, {"prediction_col", "scored"}}, error),
              "the predictor configures for the L1 model: " + error);
        auto l1_scored = l1_predictor.Apply(arrow::Table::Make(arrow::schema(fields), columns));
        Check(l1_scored.ok(), "the predictor scores rows with no value in a zeroed feature: " +
                                  l1_scored.status().ToString());
        int l1_misses = 0;
        for (int64_t i = 0; l1_scored.ok() && i < 50; ++i) {
            const double scored_risk = At(*l1_scored, "scored", i);
            l1_misses += !(std::isfinite(scored_risk) && std::abs(scored_risk - At(*l1_out, "risk", i)) < 1e-12);
        }
        Check(l1_misses == 0, "a row with no value in a zeroed feature keeps the node's risk (" +
                                  std::to_string(l1_misses) + " of 50 rows differ or have none)");
    }

    // Refusals, in words.
    auto apply = [](const std::map<std::string, std::string>& params, const std::shared_ptr<arrow::Table>& input) {
        cyxwiz::CoxModelOperator cox;
        std::string configure_error;
        Check(cox.Configure(params, configure_error), "Cox configures: " + configure_error);
        auto r = cox.Apply(input);
        return r.ok() ? std::string() : r.status().ToString();
    };
    const std::map<std::string, std::string> plain = {{"target_col", "duration"}, {"event_column", "event"}};
    std::string message = apply(plain, TimeToEventTable(false, 2.0));
    Check(message.find("other than 0 and 1") != std::string::npos, "an event coded 2 is refused: " + message);
    message = apply(plain, TimeToEventTable(false, 0.0));
    Check(message.find("holds no event") != std::string::npos, "rows without an event are refused: " + message);
    message = apply({{"target_col", "duration"}, {"event_column", "event"}, {"feature_cols", "x1,x2,x3,x1"}},
                    TimeToEventTable(false));
    Check(message.find("collinear") != std::string::npos, "a repeated feature is refused: " + message);
    // A feature with one value in every fitted row is left out of the fit
    // (coefficient 0, no standard error) and named in the outcome line; the
    // other coefficients and every row's risk are the fit without it.
    auto with_constant = TimeToEventTable(false);
    with_constant = *with_constant->AddColumn(0, arrow::field("one", arrow::float64()),
                                              std::make_shared<arrow::ChunkedArray>(Doubles(std::vector<double>(50, 1.0))));
    {
        cyxwiz::CoxModelOperator cox, without;
        Check(cox.Configure(plain, error) && without.Configure({{"target_col", "duration"}, {"event_column", "event"},
                                                                {"feature_cols", "x1,x2,x3"}},
                                                               error),
              "Cox configures: " + error);
        auto kept = cox.Apply(with_constant);
        auto plain_fit = without.Apply(TimeToEventTable(false));
        Check(kept.ok() && plain_fit.ok(), "a constant feature does not stop the fit: " + kept.status().ToString());
        if (kept.ok() && plain_fit.ok()) {
            bool same = true;
            for (int64_t i = 0; i < 50; ++i) same = same && std::abs(At(*kept, "risk", i) - At(*plain_fit, "risk", i)) < 1e-12;
            Check(same, "every row's risk is the fit without the constant feature");
            const auto coefficients = cox.ExtraOutputs().size() == 2 ? cox.ExtraOutputs()[1] : nullptr;
            const auto reference = without.ExtraOutputs().size() == 2 ? without.ExtraOutputs()[1] : nullptr;
            Check(coefficients && reference && coefficients->num_rows() == 4 && At(coefficients, "coefficient", 0) == 0.0 &&
                      At(coefficients, "hazard_ratio", 0) == 1.0 &&
                      coefficients->GetColumnByName("standard_error")->null_count() == 1 &&
                      std::abs(At(coefficients, "coefficient", 1) - At(reference, "coefficient", 0)) < 1e-12 &&
                      std::abs(At(coefficients, "standard_error", 3) - At(reference, "standard_error", 2)) < 1e-12,
                  "Coefficients: the constant feature's is 0 with no standard error, the others as without it");
            Check(cox.OutcomeSummary().find("left out of the fit, one value in every row: 'one' (coefficient 0)") !=
                      std::string::npos,
                  "the outcome names the feature left out: " + cox.OutcomeSummary());
        }
    }
    // A left-out feature never adds to the risk: a scored row (a Test row)
    // with no value in it keeps the risk of the fit without it, and so does
    // the saved model's, through the Classic Model Predictor.
    {
        std::vector<double> one(50, 1.0);
        for (int i = 45; i < 50; ++i) one[static_cast<size_t>(i)] = NAN;  // Test rows are 40 to 49
        auto split_constant = *TimeToEventTable(true)->AddColumn(0, arrow::field("one", arrow::float64()),
                                                                std::make_shared<arrow::ChunkedArray>(Doubles(one)));
        const fs::path left_out_path = dir / "cox_left_out.cyxclassic.json";
        cyxwiz::CoxModelOperator cox, without;
        Check(cox.Configure({{"target_col", "duration"}, {"event_column", "event"}, {"model_path", left_out_path.string()}},
                            error) &&
                  without.Configure({{"target_col", "duration"}, {"event_column", "event"}, {"feature_cols", "x1,x2,x3"}},
                                    error),
              "Cox configures: " + error);
        auto kept = cox.Apply(split_constant);
        auto plain_fit = without.Apply(TimeToEventTable(true));
        Check(kept.ok() && plain_fit.ok(), "the Train rows' constant feature is left out: " + kept.status().ToString());
        if (kept.ok() && plain_fit.ok()) {
            // (A NaN difference counts as a miss.)
            int misses = 0;
            for (int64_t i = 0; i < 50; ++i) misses += !(std::abs(At(*kept, "risk", i) - At(*plain_fit, "risk", i)) < 1e-12);
            Check(misses == 0, "a left-out feature with no value in a scored row leaves its risk as without it (" +
                                   std::to_string(misses) + " of 50 rows differ)");
            // The saved model loads and its left-out feature adds nothing,
            // whatever its value (none, here).
            cyxwiz::ClassicModelPredictorOperator saved_predictor;
            Check(saved_predictor.Configure({{"model_path", left_out_path.string()}, {"prediction_col", "scored"}}, error),
                  "the predictor configures for the saved model: " + error);
            const auto features_only = TimeToEventTable(false);
            auto saved_scored = saved_predictor.Apply(arrow::Table::Make(
                arrow::schema({arrow::field("one", arrow::float64()), features_only->schema()->field(0), features_only->schema()->field(1),
                               features_only->schema()->field(2)}),
                {Doubles(std::vector<double>(50, NAN)), features_only->column(0)->chunk(0), features_only->column(1)->chunk(0),
                 features_only->column(2)->chunk(0)}));
            Check(saved_scored.ok(), "the saved model with a left-out feature loads and scores: " + saved_scored.status().ToString());
            if (saved_scored.ok()) {
                int saved_misses = 0;
                for (int64_t i = 0; i < 50; ++i)
                    saved_misses += !(std::abs(At(*saved_scored, "scored", i) - At(*plain_fit, "risk", i)) < 1e-12);
                Check(saved_misses == 0, "the saved model's risk takes nothing from its left-out feature (" +
                                             std::to_string(saved_misses) + " of 50 rows differ)");
            }
        }
    }
    // Every feature constant: nothing is left to fit, refused in words.
    auto all_constant = TimeToEventTable(false);
    for (const char* name : {"x1", "x2", "x3"}) {
        const int at = all_constant->schema()->GetFieldIndex(name);
        all_constant = *all_constant->SetColumn(at, arrow::field(name, arrow::float64()),
                                                std::make_shared<arrow::ChunkedArray>(Doubles(std::vector<double>(50, 2.0))));
    }
    message = apply(plain, all_constant);
    Check(message.find("every feature ('x1', 'x2', 'x3') has the same value in every row, so nothing is left to fit") !=
              std::string::npos,
          "every feature constant is refused by name: " + message);
    message = apply({{"target_col", "duration"}, {"event_column", "event"}, {"prediction_col", "x3"}},
                    TimeToEventTable(false));
    Check(message.find("already in the table") != std::string::npos, "a risk column name in use is refused: " + message);
}

// A feature that separates the rows: at every event the row whose event
// happens has the largest value of those at risk, so the likelihood keeps
// rising as the coefficient grows and Newton-Raphson never settles. The fit
// is given, marked not converged, and says why in words.
void CheckCoxNotConverged() {
    std::vector<std::vector<double>> x;
    std::vector<double> times, events;
    for (int i = 1; i <= 20; ++i) {
        x.push_back({-static_cast<double>(i)});
        times.push_back(i);
        events.push_back(1.0);
    }
    cyxwiz::CoxFitOptions options;
    options.max_iter = 5;
    const auto few = cyxwiz::FitCoxModel(x, times, events, options, {"x"});
    Check(few.success && !few.converged && few.iterations == 5 &&
              few.not_converged.find("did not converge in 5 iterations") != std::string::npos &&
              few.not_converged.find("separates") != std::string::npos,
          "separated rows: not converged, in words: " + few.error + few.not_converged);
    // With the default 100 steps: still not converged (or refused, naming the
    // separation, if the Hessian vanishes first); never marked converged.
    const auto many = cyxwiz::FitCoxModel(x, times, events, cyxwiz::CoxFitOptions{}, {"x"});
    Check(many.success ? !many.converged && !many.not_converged.empty() : many.error.find("separates") != std::string::npos,
          "separated rows with 100 steps: never converged: " + many.error + many.not_converged);
    Check(cyxwiz::CoxIterations(1) == "1 iteration" && cyxwiz::CoxIterations(5) == "5 iterations", "iteration counts in words");
    cyxwiz::CoxFitOptions one;
    one.max_iter = 1;
    const auto single = cyxwiz::FitCoxModel(x, times, events, one, {"x"});
    Check(single.not_converged.find("in 1 iteration:") != std::string::npos, "one iteration, not '1 iterations': " + single.not_converged);
    // A fit that does converge says nothing.
    std::vector<double> mixed_events(events);
    for (size_t i = 0; i < mixed_events.size(); i += 3) mixed_events[i] = 0.0;
    std::vector<std::vector<double>> noisy = x;
    for (size_t i = 0; i < noisy.size(); ++i) noisy[i][0] = static_cast<double>((i * 7) % 11);
    const auto fine = cyxwiz::FitCoxModel(noisy, times, mixed_events, cyxwiz::CoxFitOptions{}, {"x"});
    Check(fine.success && fine.converged && fine.not_converged.empty(), "a fit that converges: " + fine.error);

    // The node's outcome line says it too.
    std::vector<double> feature;
    for (const auto& row : x) feature.push_back(row[0]);
    const auto schema = arrow::schema({arrow::field("x", arrow::float64()), arrow::field("duration", arrow::float64()),
                                       arrow::field("event", arrow::float64())});
    const auto table = arrow::Table::Make(schema, {Doubles(feature), Doubles(times), Doubles(events)});
    cyxwiz::CoxModelOperator op;
    std::string error;
    Check(op.Configure({{"target_col", "duration"}, {"event_column", "event"}, {"feature_cols", "x"}, {"max_iter", "5"}},
                       error),
          "Cox configures with max_iter 5: " + error);
    const auto out = op.Apply(table);
    Check(out.ok() && op.OutcomeSummary().find("did not converge in 5 iterations") != std::string::npos &&
              op.OutcomeSummary().find("5 iterations \xC2\xB7") == std::string::npos,
          "the outcome says the fit did not converge: " + (out.ok() ? op.OutcomeSummary() : out.status().ToString()));
}

void CheckRefusals() {
    cyxwiz::NaiveBayesClassifierOperator op;
    std::string error;
    Check(!op.Configure({}, error) && error.find("target_col") != std::string::npos,
          "NB requires target_col");
    Check(op.Configure({{"target_col", "missing"}}, error), "NB configures");
    auto result = op.Apply(NumericLabelTable());
    Check(!result.ok(), "NB refuses a missing target column");
}

// One model step's answers are not the next one's features unless named
// (TOFIX274 274.2a). Naive Bayes adds a prediction column; a Logistic
// Regression after it with an empty feature list fits on the original
// feature alone, the same fit as without Naive Bayes; naming the prediction
// column takes it. A column whose mark was lost (a step rebuilt the field)
// counts as a plain number column.
void CheckModelOutputsAreNotFeatures(const fs::path& dir) {
    std::string error;
    cyxwiz::NaiveBayesClassifierOperator first;
    Check(first.Configure({{"target_col", "label"}}, error), "NB configures: " + error);
    auto chained = first.Apply(NumericLabelTable());
    Check(chained.ok(), "NB applies: " + chained.status().ToString());
    const auto with_answers = *chained;
    Check(cyxwiz::IsModelOutputField(*with_answers->schema()->GetFieldByName("prediction")) &&
              !cyxwiz::IsModelOutputField(*with_answers->schema()->GetFieldByName("x")),
          "the prediction column carries the mark, the feature does not");

    std::vector<std::string> resolved;
    Check(cyxwiz::ResolveFeatureColumns(with_answers, {}, "label", "test", resolved).ok() &&
              resolved == std::vector<std::string>{"x"},
          "an empty feature list leaves the marked column out");

    const auto logistic = [&](const std::shared_ptr<arrow::Table>& input, const std::string& features,
                              const fs::path& model_path) {
        cyxwiz::LogisticRegressionOperator op;
        std::string configure_error;
        Check(op.Configure({{"target_col", "label"}, {"feature_cols", features}, {"prediction_col", "second"},
                            {"model_path", model_path.string()}},
                           configure_error),
              "Logistic configures: " + configure_error);
        auto result = op.Apply(input);
        Check(result.ok(), "Logistic applies: " + result.status().ToString());
        return *result;
    };
    const auto after_first = logistic(with_answers, "", dir / "chain_after.cyxclassic.json");
    const auto alone = logistic(NumericLabelTable(), "", dir / "chain_alone.cyxclassic.json");
    Check(ReadJson(dir / "chain_after.cyxclassic.json")["model"]["feature_names"] == nlohmann::json::array({"x"}),
          "the second model's features leave out the first one's prediction");
    Check(ReadJson(dir / "chain_after.cyxclassic.json")["model"]["parameters"] ==
                  ReadJson(dir / "chain_alone.cyxclassic.json")["model"]["parameters"] &&
              after_first->GetColumnByName("second")->Equals(*alone->GetColumnByName("second")),
          "the second model's fit is the fit on the original feature");
    logistic(with_answers, "x,prediction", dir / "chain_named.cyxclassic.json");
    Check(ReadJson(dir / "chain_named.cyxclassic.json")["model"]["feature_names"] ==
              nlohmann::json::array({"x", "prediction"}),
          "a named model-output column is taken");

    // The mark lost: the same column read as a plain number column.
    const int at = with_answers->schema()->GetFieldIndex("prediction");
    auto stripped = with_answers->SetColumn(at, arrow::field("prediction", arrow::float64()), with_answers->column(at));
    Check(stripped.ok(), "strip the mark: " + stripped.status().ToString());
    Check(cyxwiz::ResolveFeatureColumns(*stripped, {}, "label", "test", resolved).ok() &&
              resolved == std::vector<std::string>{"x", "prediction"},
          "a column without the mark is a plain number column");
}

// Every classic model node marks every column it adds (TOFIX274 274.2a).
void CheckEveryModelMarksItsColumns(const fs::path& dir) {
    const auto marks = [](const std::string& name, cyxwiz::IPipelineOperator& op,
                          const std::map<std::string, std::string>& params, const std::shared_ptr<arrow::Table>& input) {
        std::string error;
        Check(op.Configure(params, error), name + " configures: " + error);
        auto result = op.Apply(input);
        Check(result.ok(), name + " applies: " + result.status().ToString());
        int added = 0;
        for (const auto& field : (*result)->schema()->fields()) {
            if (input->schema()->GetFieldIndex(field->name()) >= 0) {
                Check(!cyxwiz::IsModelOutputField(*field), name + " leaves the input column '" + field->name() + "' unmarked");
                continue;
            }
            ++added;
            Check(cyxwiz::IsModelOutputField(*field), name + " marks the column it adds, '" + field->name() + "'");
        }
        Check(added > 0, name + " adds a column");
    };
    const auto text = TextLabelTable();
    const auto numbers = NumericLabelTable();
    const fs::path nb_path = dir / "marks_nb.cyxclassic.json";
    const fs::path tree_path = dir / "marks_tree.json";
    const fs::path linear_path = dir / "marks_linear.json";
    {
        cyxwiz::NaiveBayesClassifierOperator op;
        marks("Naive Bayes", op, {{"target_col", "animal"}, {"probability_columns", "true"}, {"model_path", nb_path.string()}},
              text);
    }
    {
        cyxwiz::KNNClassifierOperator op;
        marks("KNN", op, {{"target_col", "animal"}, {"n_neighbors", "3"}}, text);
    }
    {
        cyxwiz::LogisticRegressionOperator op;
        marks("Logistic Regression", op, {{"target_col", "animal"}}, text);
    }
    {
        cyxwiz::SVMClassifierOperator op;
        marks("SVM classifier", op,
              {{"target_col", "animal"}, {"kernel", "linear"}, {"probability_columns", "true"}, {"random_state", "3"}},
              text);
    }
    {
        cyxwiz::SVMRegressorOperator op;
        marks("SVM regressor", op, {{"target_col", "label"}, {"kernel", "linear"}}, numbers);
    }
    {
        cyxwiz::DecisionTreeClassifierOperator op;
        marks("Decision Tree", op, {{"target_col", "animal"}, {"model_path", tree_path.string()}}, text);
    }
    {
        cyxwiz::RandomForestClassifierOperator op;
        marks("Random Forest", op, {{"target_col", "animal"}, {"n_estimators", "5"}}, text);
    }
    {
        cyxwiz::GradientBoostingClassifierOperator op;
        marks("Gradient Boosting", op, {{"target_col", "animal"}, {"n_estimators", "5"}}, text);
    }
    {
        cyxwiz::LinearRegressionOperator op;
        marks("Linear Regression", op,
              {{"target_col", "label"}, {"feature_cols", "x"}, {"model_path", linear_path.string()}}, numbers);
    }
    {
        cyxwiz::PolynomialRegressionOperator op;
        marks("Polynomial Regression", op, {{"target_col", "label"}, {"feature_col", "x"}, {"degree", "2"}}, numbers);
    }
    {
        cyxwiz::CoxModelOperator op;
        marks("Cox Model", op, {{"target_col", "duration"}, {"event_column", "event"}}, TimeToEventTable(false));
    }
    {
        cyxwiz::ClassicModelPredictorOperator op;
        marks("Classic Model Predictor", op, {{"model_path", nb_path.string()}, {"probability_columns", "true"}},
              ScoringTable(text, "animal"));
    }
    {
        cyxwiz::TreeModelPredictorOperator op;
        marks("Tree Model Predictor", op, {{"model_path", tree_path.string()}}, ScoringTable(text, "animal"));
    }
    {
        cyxwiz::RegressionModelPredictorOperator op;
        marks("Regression Model Predictor", op, {{"model_path", linear_path.string()}}, ScoringTable(numbers, "label"));
    }
}

// Two model steps in a row need two names for their answers (TOFIX274
// 274.2c): each kind of step refuses a prediction column its input has, all in
// the same words (a risk in its own), and before it looks for its features or
// its target, so a taken name costs no fit. Under a name of its own it runs.
void CheckTwoStepsNeedTwoNames(const fs::path& dir) {
    const std::string taken_risk = "the risk column 'answer' is already in the table";
    const auto chain = [](const std::string& name, cyxwiz::IPipelineOperator& op, std::map<std::string, std::string> params,
                          const std::shared_ptr<arrow::Table>& input,
                          const std::string& words = "prediction column 'answer' already exists") {
        const auto run = [&](const std::string& column, const std::shared_ptr<arrow::Table>& rows) {
            params["prediction_col"] = column;
            std::string error;
            Check(op.Configure(params, error), name + " configures: " + error);
            return op.Apply(rows);
        };
        const auto first = run("answer", input);
        Check(first.ok(), name + " adds its answer: " + first.status().ToString());
        const std::shared_ptr<arrow::Table> once = *first;
        const auto again = run("answer", once);
        Check(!again.ok() && again.status().message().find(words) != std::string::npos,
              name + " refuses the same name a second time: " + again.status().ToString());
        const auto answer_alone = once->SelectColumns({once->schema()->GetFieldIndex("answer")});
        Check(answer_alone.ok(), name + ": the answer's column alone");
        const auto early = run("answer", *answer_alone);
        Check(!early.ok() && early.status().message().find(words) != std::string::npos,
              name + " says so before it misses its other columns: " + early.status().ToString());
        // Two columns of the name already: Arrow's own lookup finds neither.
        const int at = once->schema()->GetFieldIndex("answer");
        const auto twice = once->AddColumn(once->num_columns(), once->schema()->field(at), once->column(at));
        Check(twice.ok(), name + ": the answer's column twice");
        const auto third = run("answer", *twice);
        Check(!third.ok() && third.status().message().find("answer") != std::string::npos,
              name + " refuses a name the table has twice: " + third.status().ToString());
        const auto second = run("answer_2", once);
        Check(second.ok() && (*second)->GetColumnByName("answer") && (*second)->GetColumnByName("answer_2"),
              name + " runs a second time under a name of its own: " + second.status().ToString());
    };
    const auto text = TextLabelTable();
    const auto numbers = NumericLabelTable();
    const auto timed = TimeToEventTable(false);
    const fs::path nb_path = dir / "chain_nb.cyxclassic.json";
    const fs::path tree_path = dir / "chain_tree.json";
    const fs::path linear_path = dir / "chain_linear.json";
    {
        cyxwiz::NaiveBayesClassifierOperator op;
        chain("Naive Bayes", op, {{"target_col", "animal"}, {"model_path", nb_path.string()}}, text);
    }
    {
        cyxwiz::KNNClassifierOperator op;
        chain("KNN", op, {{"target_col", "animal"}, {"n_neighbors", "3"}}, text);
    }
    {
        cyxwiz::LogisticRegressionOperator op;
        chain("Logistic Regression", op, {{"target_col", "animal"}}, text);
    }
    {
        cyxwiz::SVMClassifierOperator op;
        chain("SVM classifier", op, {{"target_col", "animal"}, {"kernel", "linear"}}, text);
    }
    {
        cyxwiz::SVMRegressorOperator op;
        chain("SVM regressor", op, {{"target_col", "label"}, {"kernel", "linear"}}, numbers);
    }
    {
        cyxwiz::DecisionTreeClassifierOperator op;
        chain("Decision Tree", op, {{"target_col", "animal"}, {"model_path", tree_path.string()}}, text);
    }
    {
        cyxwiz::RandomForestClassifierOperator op;
        chain("Random Forest", op, {{"target_col", "animal"}, {"n_estimators", "5"}}, text);
    }
    {
        cyxwiz::GradientBoostingClassifierOperator op;
        chain("Gradient Boosting (classes)", op, {{"target_col", "animal"}, {"n_estimators", "5"}}, text);
        chain("Gradient Boosting (numbers)", op, {{"target_col", "label"}, {"objective", "numbers"}, {"n_estimators", "5"}},
              numbers);
        chain("Gradient Boosting (time to event)", op,
              {{"target_col", "duration"}, {"event_column", "event"}, {"objective", "time_to_event"}, {"n_estimators", "5"}},
              timed, taken_risk);
    }
    {
        cyxwiz::CoxModelOperator op;
        chain("Cox Model", op, {{"target_col", "duration"}, {"event_column", "event"}}, timed, taken_risk);
    }
    {
        cyxwiz::ClassicModelPredictorOperator op;
        chain("Classic Model Predictor", op, {{"model_path", nb_path.string()}}, ScoringTable(text, "animal"));
    }
    {
        cyxwiz::TreeModelPredictorOperator op;
        chain("Tree Model Predictor", op, {{"model_path", tree_path.string()}}, ScoringTable(text, "animal"));
    }
    {
        cyxwiz::LinearRegressionOperator fitted;
        std::string error;
        Check(fitted.Configure({{"target_col", "label"}, {"feature_cols", "x"}, {"model_path", linear_path.string()}}, error),
              "Linear Regression configures: " + error);
        const auto trained = fitted.Apply(numbers);
        Check(trained.ok(), "Linear Regression saves its model: " + trained.status().ToString());
        cyxwiz::RegressionModelPredictorOperator op;
        chain("Regression Model Predictor", op, {{"model_path", linear_path.string()}}, ScoringTable(numbers, "label"));
    }
}

}  // namespace

int main() {
    const fs::path dir = fs::temp_directory_path() / "cyxwiz_classic_ml_operators";
    fs::create_directories(dir);
    CheckPredictor(dir / "nb_text.cyxclassic.json", CheckTextLabels(dir / "nb_text.cyxclassic.json"), "animal", "guess");
    CheckPredictor(dir / "nb_numeric.cyxclassic.json", CheckNumericLabels(dir / "nb_numeric.cyxclassic.json"), "label",
                   "prediction");
    CheckPredictor(dir / "knn_text.cyxclassic.json", CheckKNN(dir / "knn_text.cyxclassic.json"), "animal", "prediction");
    CheckPredictor(dir / "logistic_text.cyxclassic.json", CheckLogistic(dir / "logistic_text.cyxclassic.json"), "animal",
                   "prediction");
    CheckPredictor(dir / "svc_text.cyxclassic.json", CheckSVC(dir / "svc_text.cyxclassic.json"), "animal", "prediction");
    const fs::path svr_path = dir / "run_folder_not_made_yet" / "svr_line.cyxclassic.json";  // the writer makes the folder
    CheckPredictor(svr_path, CheckSVR(svr_path), "y", "prediction");
    CheckPredictorRefusals(dir);
    CheckProbabilityColumns(dir);
    CheckRefusals();
    CheckCoxModel(dir);
    CheckCoxNotConverged();
    CheckModelOutputsAreNotFeatures(dir);
    CheckEveryModelMarksItsColumns(dir);
    CheckTwoStepsNeedTwoNames(dir);
    fs::remove_all(dir);
    std::cout << "classic ML operator tests passed\n";
    return 0;
}
