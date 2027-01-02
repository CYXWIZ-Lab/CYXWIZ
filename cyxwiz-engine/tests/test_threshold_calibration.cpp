// Results > Test > Threshold and Calibration (TOFIX129 D11) against
// scikit-learn / scipy (generate_threshold_calibration_fixtures.py, on the
// penguins predictions of fixtures/evaluation_sklearn.json): the threshold
// sweep, the recall target and lowest-cost thresholds, the confidence floor,
// reliability bins and ECE, temperature scaling, Platt's sigmoid and
// isotonic regression, and the Calibration section's words.
#include "../src/core/test_results_presentation.h"
#include "../src/core/threshold_calibration.h"
#include "../src/core/model_decision.h"
#include "../src/core/training_export_metadata.h"
#include "computation_truth/test_device_selection.h"

#include <cyxwiz/model_evaluation.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

using namespace cyxwiz;
using namespace cyxwiz::test_report;

namespace {

int failures = 0;
int checks = 0;

void Check(bool condition, const std::string& message) {
    ++checks;
    if (!condition) {
        ++failures;
        std::cerr << "FAIL: " << message << "\n";
    }
}

bool Near(double a, double b, double tolerance = 1e-9) {
    return std::abs(a - b) <= tolerance * std::max(1.0, std::max(std::abs(a), std::abs(b)));
}

std::string Num(double v) {
    char text[40];
    std::snprintf(text, sizeof(text), "%.10g", v);
    return text;
}

// The binary test as Test keeps it: P(FEMALE), P(MALE) per row, MALE = 1.
TestingMetrics BinaryRun(const nlohmann::json& source) {
    const auto& b = source.at("binary");
    TestingMetrics m;
    const auto truth = b.at("truth").get<std::vector<std::string>>();
    const auto scores = b.at("score_male").get<std::vector<double>>();
    m.probability_classes = 2;
    for (size_t i = 0; i < truth.size(); ++i) {
        const int t = truth[i] == "MALE" ? 1 : 0;
        m.ground_truth.push_back(t);
        m.predictions.push_back(scores[i] >= 0.5 ? 1 : 0);
        m.confidences.push_back(static_cast<float>(std::max(scores[i], 1.0 - scores[i])));
        m.class_probabilities.push_back(static_cast<float>(1.0 - scores[i]));
        m.class_probabilities.push_back(static_cast<float>(scores[i]));
    }
    return m;
}

TestingMetrics SpeciesRun(const nlohmann::json& truth_fixture) {
    TestingMetrics m;
    const auto probabilities = truth_fixture.at("multiclass_probabilities").get<std::vector<std::vector<double>>>();
    m.ground_truth = truth_fixture.at("multiclass_truth").get<std::vector<int>>();
    m.probability_classes = static_cast<int>(probabilities.front().size());
    for (const auto& row : probabilities) {
        const auto top = std::max_element(row.begin(), row.end());
        m.predictions.push_back(static_cast<int>(top - row.begin()));
        m.confidences.push_back(static_cast<float>(*top));
        for (double p : row) m.class_probabilities.push_back(static_cast<float>(p));
    }
    for (const auto& name : truth_fixture.at("classes")) {
        ClassMetrics c;
        c.class_name = name.get<std::string>();
        m.per_class_metrics.push_back(c);
    }
    return m;
}

void CheckThresholdBoundaries() {
    // Two positives scoring 0.9 and 0.1 and two negatives tied at 0.4.
    // Split the tied score over two points to check that the last wins.
    const double inf = std::numeric_limits<double>::infinity();
    ROCCurveData roc;
    roc.success = true;
    roc.thresholds = {inf, 0.9, 0.4, 0.4, 0.1};
    roc.tpr = {0, 0.5, 0.5, 0.5, 1};
    roc.fpr = {0, 0, 0.5, 1, 1};
    const auto sweep = SweepThresholds(roc, 2, 2);
    Check(sweep.thresholds == std::vector<double>{0.1, 0.4, 0.9}, "one ascending point per distinct score");
    Check(sweep.recall == std::vector<double>{1, 0.5, 0.5} &&
              sweep.precision == std::vector<double>{0.5, 1.0 / 3, 1}, "sweep includes both negatives tied at 0.4");
    Check(sweep.f1.size() == 3 && Near(sweep.f1[0], 2.0 / 3) && Near(sweep.f1[1], 0.4) &&
              Near(sweep.f1[2], 2.0 / 3), "tied best F1 at both ends");
    Check(BestF1Threshold(roc, 2, 2) == 0.1 && LowestCostThreshold(roc, 2, 2, 1, 2) == 0.1,
          "lowest threshold wins F1 and cost ties");
    Check(ThresholdForRecall(roc, 2, 2, 0.5) == 0.9 && ThresholdForRecall(roc, 2, 2, 1) == 0.1,
          "highest score meeting the recall target");
    for (double t : {-inf, 0.1, 0.2, 0.4, 0.6, 0.9, inf}) {
        const auto at = AtThreshold(roc, 2, 2, t);
        const int tp = (0.9 >= t) + (0.1 >= t);
        const int fp = 2 * (0.4 >= t);
        Check(at.ok && at.threshold == t && at.tp == tp && at.fp == fp && at.fn == 2 - tp && at.tn == 2 - fp,
              "threshold counts match direct score comparisons at " + Num(t));
    }

    ROCCurveData perfect;
    perfect.success = true;
    perfect.thresholds = {inf, 1, 0};
    perfect.tpr = {0, 1, 1};
    perfect.fpr = {0, 0, 1};
    const int many = (std::numeric_limits<int>::max)();
    const auto large = AtThreshold(perfect, many, many, 0.5);
    const double high = (std::numeric_limits<double>::max)();
    Check(LowestCostThreshold(perfect, 2, 2, 1e-14, 1e-14) == 1 &&
              LowestCostThreshold(roc, 2, 2, high, high) == 0.9 &&
              LowestCostThreshold(roc, 2, 2, 0, 0) == 0.1,
          "costs remain ordered at tiny and large scales, zero costs tie");
    Check(large.ok && large.tp == many && large.tn == many && large.accuracy == 1.0,
          "positive plus negative count can exceed INT_MAX");

    const auto reject = [](const ROCCurveData& bad) {
        Check(!AtThreshold(bad, 2, 2, 0.5).ok && SweepThresholds(bad, 2, 2).thresholds.empty() &&
                  std::isnan(BestF1Threshold(bad, 2, 2)) && std::isnan(ThresholdForRecall(bad, 2, 2, 0.5)) &&
                  std::isnan(LowestCostThreshold(bad, 2, 2, 1, 2)), "invalid ROC produces no threshold figures");
    };
    auto bad = roc;
    bad.tpr.back() = 0.5;
    reject(bad);
    bad = roc;
    bad.fpr.pop_back();
    reject(bad);
    bad = roc;
    bad.thresholds[2] = 0.99;
    reject(bad);
    bad = roc;
    bad.tpr[2] = std::numeric_limits<double>::quiet_NaN();
    reject(bad);
    bad = roc;
    bad.fpr[4] = 1.25;
    reject(bad);
    Check(!AtThreshold(roc, 2, 2, NAN).ok && std::isnan(ThresholdForRecall(roc, 2, 2, 1.1)) &&
              std::isnan(LowestCostThreshold(roc, 2, 2, -1, 0)), "invalid threshold, target and costs are refused");
}

void CheckThreshold(const nlohmann::json& source, const nlohmann::json& f) {
    const auto& b = source.at("binary");
    std::vector<int> truth;
    for (const auto& t : b.at("truth")) truth.push_back(t.get<std::string>() == "MALE" ? 1 : 0);
    const auto scores = b.at("score_male").get<std::vector<double>>();
    const int positives = static_cast<int>(std::count(truth.begin(), truth.end(), 1));
    const int negatives = static_cast<int>(truth.size()) - positives;
    const auto roc = ModelEvaluation::ComputeROC(truth, scores);
    const auto sweep = SweepThresholds(roc, positives, negatives);
    // The curve runs on the device: its thresholds are the scores in the device's
    // precision (float32 on a GPU without float64, one float32 step of a score).
    const double at_score = cyxwiz::test::DeviceTolerance(1e-12, 1e-7);
    Check(!sweep.thresholds.empty() && std::is_sorted(sweep.thresholds.begin(), sweep.thresholds.end()),
          "the sweep runs up the scores");
    int matched = 0;
    for (const auto& want : f.at("sweep")) {
        const double t = want.at("threshold").get<double>();
        for (size_t i = 0; i < sweep.thresholds.size(); ++i) {
            if (!Near(sweep.thresholds[i], t, at_score)) continue;
            ++matched;
            Check(Near(sweep.precision[i], want.at("precision").get<double>()) &&
                      Near(sweep.recall[i], want.at("recall").get<double>()) && Near(sweep.f1[i], want.at("f1").get<double>()),
                  "sweep figures at " + Num(t));
        }
    }
    Check(matched == static_cast<int>(sweep.thresholds.size()), "every sweep point is one of scikit-learn's: " +
                                                                   std::to_string(matched) + " of " +
                                                                   std::to_string(sweep.thresholds.size()));
    const double recall = ThresholdForRecall(roc, positives, negatives, 0.9);
    Check(Near(recall, f.at("recall_0_9").get<double>(), at_score), "recall >= 0.9 at " + Num(recall));
    const double cost = LowestCostThreshold(roc, positives, negatives, 1.0, 5.0);
    Check(Near(cost, f.at("cost_1_5").get<double>(), at_score), "lowest cost of 1 x FP + 5 x FN at " + Num(cost));
}

void CheckFloor(const nlohmann::json& f) {
    const TestingMetrics m = SpeciesRun(f);
    for (const auto& want : f.at("floor")) {
        const auto at = AtConfidenceFloor(m, want.at("floor").get<double>());
        Check(at.answered == want.at("answered").get<int>() && Near(at.accuracy, want.at("accuracy").get<double>(), 1e-9),
              "confidence floor " + Num(at.floor) + ": " + std::to_string(at.answered) + " answered");
    }
    Check(ConfidenceFloorCurve(m).size() == 100, "the floor curve, 0.00 to 0.99");

    // Missing or invalid confidence leaves that row unanswered at every floor.
    TestingMetrics edges;
    edges.confidences = {0.0f, 0.5f, 0.7f, std::nextafter(0.7f, 1.0f), 1.0f,
                         std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(), -0.1f, 1.1f};
    edges.ground_truth.assign(edges.confidences.size(), 1);
    edges.predictions = {0, 1, 1, 0, 1, 1, 1, 1, 1};
    const auto curve = ConfidenceFloorCurve(edges);
    Check(curve.size() == 100, "all hundred floors with invalid scores");
    for (size_t k = 0; k < curve.size(); ++k) {
        const double floor = static_cast<double>(k) / 100.0;
        int answered = 0, right = 0;
        for (size_t i = 0; i < edges.confidences.size(); ++i) {
            const double score = edges.confidences[i];
            if (score >= floor && score <= 1.0) {
                ++answered;
                right += edges.predictions[i] == edges.ground_truth[i];
            }
        }
        const auto at = AtConfidenceFloor(edges, floor);
        const auto& point = curve[k];
        Check(point.floor == floor && point.answered == answered && point.total == 9 &&
                  Near(point.answered_share, answered / 9.0) && Near(point.accuracy, static_cast<double>(right) / answered) &&
                  at.total == point.total && at.answered == point.answered && at.answered_share == point.answered_share &&
                  at.accuracy == point.accuracy, "direct and plotted coverage at " + Num(floor));
    }
    Check(AtConfidenceFloor(edges, 1.0).answered == 1 && AtConfidenceFloor(edges, NAN).answered == 0,
          "unit floor includes a perfect score and invalid floor accepts no rows");
}

void CheckReliability(const char* what, const Reliability& r, const nlohmann::json& want) {
    Check(Near(r.ece, want.at("ece").get<double>(), 1e-6), std::string(what) + ": ECE " + Num(r.ece));
    for (size_t k = 0; k < r.bins.size() && k < want.at("bins").size(); ++k) {
        const auto& w = want.at("bins").at(k);
        Check(r.bins[k].count == w.at("count").get<int>() && Near(r.bins[k].confidence, w.at("confidence").get<double>(), 1e-6) &&
                  Near(r.bins[k].accuracy, w.at("accuracy").get<double>(), 1e-9),
              std::string(what) + ": bin " + std::to_string(k));
    }
}

void CheckCalibration(const nlohmann::json& source, const nlohmann::json& f) {
    const TestingMetrics binary = BinaryRun(source);
    // Reliability of P(MALE) against "is MALE", all rows.
    std::vector<double> p;
    std::vector<int> male;
    for (size_t i = 0; i < binary.ground_truth.size(); ++i) {
        p.push_back(binary.class_probabilities[2 * i + 1]);
        male.push_back(binary.ground_truth[i]);
    }
    CheckReliability("yes / no reliability", ReliabilityOf(p, male), f.at("binary_reliability_all"));

    const auto binary_temperature = Calibrate(binary, CalibrationMethod::Temperature);
    Check(binary_temperature.ok && binary_temperature.headline.find("is right") != std::string::npos,
          "temperature calibration describes top-label accuracy even for binary predictions");
    const auto platt = Calibrate(binary, CalibrationMethod::Platt, 1);
    Check(platt.ok && platt.yes_no && platt.fit_rows == 34 && platt.check_rows == 33, "Platt on the even rows: " + platt.error);
    Check(Near(platt.platt.a, f.at("platt").at("a").get<double>(), 1e-5) && Near(platt.platt.b, f.at("platt").at("b").get<double>(), 1e-5),
          "Platt a = " + Num(platt.platt.a) + ", b = " + Num(platt.platt.b));
    const auto platt_check = f.at("platt").at("check").get<std::vector<double>>();
    for (size_t k = 0; k < platt_check.size(); ++k)
        Check(Near(ApplyPlatt(platt.platt, binary.class_probabilities[2 * (2 * k + 1) + 1]), platt_check[k], 1e-5),
              "Platt check row " + std::to_string(k));
    Check(Near(platt.before.ece, f.at("platt").at("ece_before").get<double>(), 1e-6) &&
              Near(platt.after.ece, f.at("platt").at("ece_after").get<double>(), 1e-4),
          "Platt ECE " + Num(platt.before.ece) + " -> " + Num(platt.after.ece));

    const auto iso = Calibrate(binary, CalibrationMethod::Isotonic, 1);
    const auto iso_check = f.at("isotonic").at("check").get<std::vector<double>>();
    for (size_t k = 0; k < iso_check.size(); ++k)
        Check(Near(ApplyIsotonic(iso.isotonic, binary.class_probabilities[2 * (2 * k + 1) + 1]), iso_check[k], 1e-6),
              "isotonic check row " + std::to_string(k));
    Check(Near(iso.after.ece, f.at("isotonic").at("ece_after").get<double>(), 1e-6), "isotonic ECE after " + Num(iso.after.ece));

    const TestingMetrics species = SpeciesRun(f);
    std::vector<double> top;
    std::vector<int> right;
    for (size_t i = 0; i < species.predictions.size(); ++i) {
        top.push_back(species.confidences[i]);
        right.push_back(species.predictions[i] == species.ground_truth[i]);
    }
    CheckReliability("several-class reliability", ReliabilityOf(top, right), f.at("multiclass_reliability_all"));
    const auto temperature = Calibrate(species, CalibrationMethod::Temperature);
    const auto& t = f.at("temperature");
    Check(temperature.ok && !temperature.yes_no && Near(temperature.temperature, t.at("T").get<double>(), 1e-5),
          "temperature " + Num(temperature.temperature) + ", scipy " + Num(t.at("T").get<double>()));
    Check(Near(temperature.before.ece, t.at("ece_before").get<double>(), 1e-6) &&
              Near(temperature.after.ece, t.at("ece_after").get<double>(), 1e-5),
          "temperature ECE " + Num(temperature.before.ece) + " -> " + Num(temperature.after.ece));
    std::vector<size_t> fit_rows;
    for (size_t i = 0; i < species.ground_truth.size(); i += 2) fit_rows.push_back(i);
    const auto nll = FitTemperature(species.class_probabilities, species.probability_classes, species.ground_truth, fit_rows);
    Check(Near(nll.nll_before, t.at("nll_before").get<double>(), 1e-6) && Near(nll.nll_after, t.at("nll_after").get<double>(), 1e-6),
          "NLL before and after the temperature");
    Check(temperature.detail.find("One temperature (") != std::string::npos &&
              temperature.detail.find("without changing a single prediction.") != std::string::npos,
          "temperature words: " + temperature.detail);
    // A test that already used the kept temperature: a new fit comes out at
    // about 1, and the words say no fix is needed.
    TestingMetrics kept = species;
    const size_t classes = static_cast<size_t>(species.probability_classes);
    for (size_t r = 0; r * classes < kept.class_probabilities.size(); ++r) {
        const auto q = WithTemperature(&species.class_probabilities[r * classes], species.probability_classes, temperature.temperature);
        for (size_t c = 0; c < classes; ++c) kept.class_probabilities[r * classes + c] = static_cast<float>(q[c]);
    }
    kept.decision_calibrated = true;
    const auto again = Calibrate(kept, CalibrationMethod::Temperature);
    Check(again.ok && Near(again.temperature, 1.0, 0.01) && again.detail.find("need no fix") != std::string::npos &&
              again.detail.find("already include the model's kept calibration") != std::string::npos,
          "a kept temperature fits again at " + Num(again.temperature) + ": " + again.detail);
    // Platt / isotonic on several classes fall back to the temperature.
    Check(Calibrate(species, CalibrationMethod::Isotonic).method == CalibrationMethod::Temperature,
          "several classes: temperature scaling");
    const auto multi = Calibrate(species, CalibrationMethod::Platt, -1);
    Check(multi.ok && multi.method == CalibrationMethod::Temperature && Near(multi.temperature, temperature.temperature),
          "multiclass temperature ignores the binary positive class");
    Check(Calibrate(binary, CalibrationMethod::Isotonic, 0).ok, "class zero is a valid binary positive");
    for (int positive : {-1, 2}) {
        const auto invalid = Calibrate(binary, CalibrationMethod::Platt, positive);
        Check(!invalid.ok && !invalid.error.empty() && !Calibrate(binary, CalibrationMethod::Isotonic, positive).ok,
              "binary calibration needs an existing probability column");
    }
    auto malformed = binary;
    malformed.ground_truth[0] = 2;
    Check(!Calibrate(malformed, CalibrationMethod::Temperature).ok, "reject invalid class before the temperature fit");
    malformed.ground_truth[0] = binary.ground_truth[0];
    malformed.class_probabilities[3] = std::numeric_limits<float>::quiet_NaN();
    Check(!Calibrate(malformed, CalibrationMethod::Platt).ok, "reject invalid confidence before reliability binning");
    malformed.class_probabilities[3] = binary.class_probabilities[3];
    malformed.class_probabilities.pop_back();
    Check(!Calibrate(malformed, CalibrationMethod::Temperature).ok, "reject a partial probability row");
    malformed.probability_classes = (std::numeric_limits<int>::max)();
    Check(!Calibrate(malformed, CalibrationMethod::Temperature).ok, "reject impossible class width before allocating");
    TestingMetrics bare;
    bare.predictions = {0, 1};
    bare.ground_truth = {0, 1};
    Check(!Calibrate(bare, CalibrationMethod::Temperature).ok, "no probabilities: no calibration, with a reason");
}

// The kept decision (TOFIX129 D11): what Test, a package and the server apply.
void CheckModelDecision() {
    ModelDecision d;
    Check(d.Empty() && DescribeModelDecision(d, {}).empty(), "an empty decision");
    d.has_threshold = true;
    d.positive = 1;
    d.threshold = 0.3;
    d.calibration = ModelDecision::Calibration::Temperature;
    d.temperature = 0.776;
    d.scores = "softmax";
    ModelDecision back;
    Check(ModelDecisionFromJson(ModelDecisionToJson(d), back) && back.has_threshold && back.threshold == 0.3 &&
              back.positive == 1 && back.calibration == ModelDecision::Calibration::Temperature && back.temperature == 0.776,
          "threshold + temperature round-trip through JSON");
    Check(DescribeModelDecision(d, {"FEMALE", "MALE"}) == "threshold 0.3 for MALE; temperature 0.776",
          "words: " + DescribeModelDecision(d, {"FEMALE", "MALE"}));
    Check(!ModelDecisionFromJson(R"({"calibration": {"method": "magic"}})", back) && !ModelDecisionFromJson("nope", back),
          "an unknown calibration or bad JSON is refused");

    // Applying: the same numbers as the fits Results shows.
    const float raw[2] = {0.7f, 0.3f};
    std::vector<float> p(raw, raw + 2);
    ModelDecision temperature;
    temperature.calibration = ModelDecision::Calibration::Temperature;
    temperature.temperature = 2.0;
    const int top = ApplyModelDecision(temperature, p);
    const auto expected = WithTemperature(raw, 2, 2.0);
    Check(top == 0 && Near(p[0], expected[0], 1e-6) && Near(p[1], expected[1], 1e-6), "temperature as WithTemperature");
    ModelDecision platt;
    platt.calibration = ModelDecision::Calibration::Platt;
    platt.positive = 1;
    platt.platt_a = -7.9;
    platt.platt_b = 2.96;
    p.assign(raw, raw + 2);
    ApplyModelDecision(platt, p);
    Check(Near(p[1], ApplyPlatt({-7.9, 2.96}, 0.3f), 1e-6) && Near(p[0] + p[1], 1.0, 1e-6), "Platt as ApplyPlatt");
    ModelDecision iso;
    iso.calibration = ModelDecision::Calibration::Isotonic;
    iso.positive = 1;
    iso.isotonic_x = {0.1, 0.5, 0.9};
    iso.isotonic_y = {0.0, 0.4, 1.0};
    p.assign(raw, raw + 2);
    ApplyModelDecision(iso, p);
    Check(Near(p[1], ApplyIsotonic({{0.1, 0.5, 0.9}, {0.0, 0.4, 1.0}}, 0.3f), 1e-6), "isotonic as ApplyIsotonic");
    ModelDecision threshold;
    threshold.has_threshold = true;
    threshold.positive = 1;
    threshold.threshold = 0.25;
    p.assign(raw, raw + 2);
    Check(ApplyModelDecision(threshold, p) == 1, "a low threshold calls the positive class at 30 %");
    threshold.threshold = 0.35;
    p.assign(raw, raw + 2);
    Check(ApplyModelDecision(threshold, p) == 0, "and not at 35 %");

    // Raw outputs to probabilities, by the model's loss.
    ModelDecision scores;
    const float logits[3] = {2.0f, 0.0f, -1.0f};
    const auto soft = DecisionProbabilities(scores, logits, 3);
    Check(soft.size() == 3 && soft[0] > soft[1] && Near(soft[0] + soft[1] + soft[2], 1.0, 1e-6), "softmax of logits");
    const float distribution[3] = {0.2f, 0.5f, 0.3f};
    Check(DecisionProbabilities(scores, distribution, 3) == std::vector<float>({0.2f, 0.5f, 0.3f}),
          "a distribution is used as it is");
    // PyTorch softmax([0.2, 0.8]) crosses 0.6, but not 0.7. The same
    // pair from a retained Softmax is already a distribution.
    const float ambiguous[] = {0.2f, 0.8f};
    scores.scores = "logits";
    scores.has_threshold = true;
    scores.threshold = 0.7;
    auto raw_scores = DecisionProbabilities(scores, ambiguous, 2);
    Check(Near(raw_scores.at(1), 0.6456563, 1e-6) && ApplyModelDecision(scores, raw_scores) == 0,
          "unit-sum logits still need softmax before the threshold");
    scores.scores = "probabilities";
    auto ready = DecisionProbabilities(scores, ambiguous, 2);
    Check(ready == std::vector<float>({0.2f, 0.8f}) && ApplyModelDecision(scores, ready) == 1,
          "a retained Softmax is applied once");
    scores.scores = "sigmoid";
    const float logit = 0.0f;
    Check(DecisionProbabilities(scores, &logit, 1) == std::vector<float>({0.5f, 0.5f}), "one logit: {1 - p, p}");
    Check(DecisionScoresForLoss(gui::NodeType::BCEWithLogits) == "sigmoid" &&
              DecisionScoresForLoss(gui::NodeType::BCELoss) == "probabilities" &&
              DecisionScoresForLoss(gui::NodeType::CrossEntropyLoss) == "logits" &&
              DecisionScoresForLoss(gui::NodeType::FocalLoss) == "logits" &&
              DecisionScoresForLoss(gui::NodeType::NLLLoss) == "log_probabilities",
          "the scores word follows the loss");

    // An export carries it; a package without one carries nothing.
    TrainingConfiguration config;
    config.decision = d;
    config.loss_type = gui::NodeType::CrossEntropyLoss;
    config.layers.emplace_back().type = gui::NodeType::Dense;
    const auto metadata = TrainingExportMetadata(config).custom_metadata;
    ModelDecision exported;
    Check(metadata.count("decision") && ModelDecisionFromJson(metadata.at("decision"), exported) && exported.threshold == 0.3,
          "an export's manifest carries the kept decision");
    Check(exported.scores == "logits" &&
              Near(DecisionProbabilities(exported, ambiguous, 2)[1], 0.6456563, 1e-6),
          "export refreshes a legacy decision from the trained head");
    config.layers.emplace_back().type = gui::NodeType::Softmax;
    config.layers.emplace_back().type = gui::NodeType::Identity;
    Check(DecisionScoresForModel(config) == "probabilities", "retained Softmax under Identity");

    // The first prediction pin is authoritative for a graph with several heads.
    auto& plan = config.graph_plan;
    plan.available = true;
    plan.heads.push_back({3, 30});
    plan.nodes.push_back({gui::NodeType::Dense, 1, "Logits"});
    plan.nodes.push_back({gui::NodeType::Softmax, 2, "Probabilities"});
    plan.edges.push_back({1, 10, 3, 30});
    Check(DecisionScoresForModel(config) == "logits", "an unrelated Softmax cannot change a Dense head");
    plan.edges.front().from_node_id = 2;
    Check(DecisionScoresForModel(config) == "probabilities", "graph retains a real Softmax");
    config.output_activation_left_out_node_id = 2;
    Check(DecisionScoresForModel(config) == "logits", "compiled-out Softmax gives logits");
    ModelDecision legacy;
    Check(ModelDecisionFromJson(R"({"threshold":{"positive":1,"value":0.7}})", legacy) &&
              DecisionProbabilities(legacy, ambiguous, 2) == ready,
          "old packages without a score marker retain the distribution heuristic");
    scores.scores = "log_probabilities";
    const float logp[] = {std::log(0.2f), std::log(0.8f)};
    Check(Near(DecisionProbabilities(scores, logp, 2)[1], 0.8, 1e-6), "NLL recovers log probabilities");
    Check(TrainingExportMetadata(TrainingConfiguration{}).custom_metadata.count("decision") == 0, "no decision: no entry");
}

}  // namespace

int main() {
    std::ifstream source_in(CYXWIZ_EVALUATION_FIXTURE), truth_in(CYXWIZ_THRESHOLD_CALIBRATION_FIXTURE);
    Check(source_in.good() && truth_in.good(), "the fixtures open");
    if (!source_in.good() || !truth_in.good()) return 1;
    const auto source = nlohmann::json::parse(source_in);
    const auto truth = nlohmann::json::parse(truth_in);
    CheckThresholdBoundaries();
    CheckThreshold(source, truth);
    CheckFloor(truth);
    CheckCalibration(source, truth);
    CheckModelDecision();
    if (failures > 0) {
        std::cerr << failures << " of " << checks << " checks failed\n";
        return 1;
    }
    std::cout << "threshold and calibration: " << checks << " checks passed against scikit-learn / scipy\n";
    return 0;
}
