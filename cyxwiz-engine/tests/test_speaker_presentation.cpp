// The words of a graph that tells people apart (TOFIX251 251.21e): the lines
// under the settings of Data Split, Cosine Dense, Angular Margin Loss and Pair
// Metrics in Properties and their "What it does" rows (speaker_presentation.h),
// over recordings and over a table; the counts of whole classes; the equal
// error rate as a run's measure, its tiles and its picture in Run Test; and
// pair_scores.json, written and read back. No model runs here.

#include "../src/core/class_part_counts.h"
#include "../src/core/graph_compiler.h"
#include "../src/core/graph_node_factory.h"
#include "../src/core/metric_learning_evaluation.h"
#include "../src/core/pair_scores.h"
#include "../src/core/run_measure.h"
#include "../src/core/speaker_layers.h"
#include "../src/core/speaker_presentation.h"
#include "../src/core/test_executor.h"
#include "../src/core/test_results_export.h"
#include "../src/core/test_results_presentation.h"

#include <nlohmann/json.hpp>

#include <cmath>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <string>
#include <vector>

using namespace cyxwiz;
using T = ::gui::NodeType;

namespace {

int failures = 0;

void Check(bool condition, const std::string& what) {
    if (condition) return;
    ++failures;
    std::cout << "FAIL: " << what << "\n";
}

void Same(const std::string& actual, const std::string& expected, const std::string& what) {
    Check(actual == expected, what + ": '" + actual + "', not '" + expected + "'");
}

::gui::MLNode NodeOf(T type, int id, const std::map<std::string, std::string>& set = {}) {
    int node = id, pin = id * 100;
    ::gui::MLNode made = ::gui::CreateGraphNode(type, "Node", node, pin);
    for (const auto& [key, value] : set) made.parameters[key] = value;
    return made;
}

// "after | text" of each line.
std::vector<std::string> Notes(const ::gui::MLNode& node, const TrainingConfiguration* compiled) {
    std::vector<std::string> lines;
    for (const auto& note : speaker_view::SettingsNotes(node, compiled)) lines.push_back(note.after + " | " + note.text);
    return lines;
}

std::string Joined(const std::vector<std::string>& lines) {
    std::string text;
    for (const auto& line : lines) text += (text.empty() ? "" : " // ") + line;
    return text;
}

std::string RowOf(const ::gui::MLNode& node, const TrainingConfiguration* compiled, const std::string& label) {
    for (const auto& row : speaker_view::WhatItDoes(node, compiled))
        if (row.label == label) return row.value;
    return "no row " + label;
}

ClassPartCounts People() {
    ClassPartCounts counts;
    counts.known = counts.recordings = counts.whole_classes = true;
    counts.classes = 28;
    counts.classes_in = {22, 3, 3};
    counts.rows = {880, 120, 120};
    return counts;
}

// A speaker graph as compiled: Data Split 3, Attentive Pool 5, "Dense 192" 6,
// Cosine Dense 7, Pair Metrics 9 on the Dense.
TrainingConfiguration SpeakerCompile() {
    TrainingConfiguration config;
    config.data_split_node_id = 3;
    config.class_parts = People();
    config.dataset_roles.policy.whole_classes = true;
    CompiledLayer pool, embedding, cosine;
    pool.type = T::AttentivePool;
    pool.node_id = 5;
    pool.input_shape = {101, 512};
    pool.output_shape = {1024};
    embedding.type = T::Dense;
    embedding.node_id = 6;
    embedding.name = "Dense 192";
    embedding.input_shape = {1024};
    embedding.output_shape = {192};
    cosine.type = T::CosineDense;
    cosine.node_id = 7;
    cosine.units = 22;
    cosine.input_shape = {192};
    cosine.output_shape = {22};
    config.layers = {pool, embedding, cosine};
    config.pair_metrics = config.pair_every_pair = config.pair_cosine = true;
    config.pair_metrics_node_id = 9;
    config.embedding_node_id = 6;
    config.embedding_layer = "Dense 192";
    config.embedding_size = 192;
    return config;
}

TrainingConfiguration TableCompile() {
    auto config = SpeakerCompile();
    config.class_parts->recordings = false;
    return config;
}

void CheckDataSplit() {
    const auto speaker = SpeakerCompile();
    const auto table = TableCompile();
    const auto whole = NodeOf(T::DataSplit, 3, {{kSplitPartsOfParameter, kSplitPartsOfClasses}});
    Same(Joined(Notes(whole, &speaker)),
         "parts_of | 28 people: 22 in Train, 3 in Validation, 3 in Test. No one is in two parts, so the scores are about "
         "people the model never heard. // parts_of | Loss and accuracy need the Train classes, so Validation and Test "
         "are judged by the equal error rate of a Pair Metrics node.",
         "Data Split, whole classes of recordings");
    Same(Notes(whole, &table).front(),
         "parts_of | 28 classes: 22 in Train, 3 in Validation, 3 in Test. No class is in two parts, so the scores are "
         "about classes the model never saw.",
         "Data Split, whole classes of a table");
    auto one = People();
    one.classes = 1;
    Check(WholeClassPartsText(one).rfind("1 person: ", 0) == 0, "one person: " + WholeClassPartsText(one));
    Check(Notes(NodeOf(T::DataSplit, 3), &speaker).empty(), "Data Split of rows has no line");
    auto unknown = SpeakerCompile();
    unknown.class_parts->known = false;
    unknown.class_parts->reason = "'voices' is not loaded";
    Same(Notes(whole, &unknown).front(), "parts_of | The classes of each part are not known yet: 'voices' is not loaded.",
         "Data Split, no counts");
    // Another Data Split's counts are not this one's, and before a compile there are none.
    Check(Notes(NodeOf(T::DataSplit, 4, {{kSplitPartsOfParameter, kSplitPartsOfClasses}}), &speaker).size() == 1 &&
              Notes(whole, nullptr).size() == 1,
          "a Data Split without its own counts keeps the line on what judges the parts");
}

void CheckLayers() {
    const auto speaker = SpeakerCompile();
    const auto table = TableCompile();
    const auto cosine = NodeOf(T::CosineDense, 7);
    Same(Joined(Notes(cosine, &speaker)), "classes | 22 now, from the Data Split.", "Cosine Dense, counted");
    auto unknown = SpeakerCompile();
    unknown.layers.back().units = 0;
    unknown.class_parts->known = false;
    unknown.class_parts->reason = "no label column is set";
    Same(Joined(Notes(cosine, &unknown)), "classes | Not counted yet: no label column is set.", "Cosine Dense, not counted");
    Check(Notes(NodeOf(T::CosineDense, 7, {{kCosineClassesParameter, kCosineClassesTyped}}), &speaker).empty() &&
              Notes(cosine, nullptr).empty(),
          "a typed Cosine Dense and one before the first compile have no line");
    Same(RowOf(cosine, &speaker, "Computes"),
         "How well the direction of the 192 numbers fits each class, from -1 to 1, times the scale. How loud or long the "
         "voice is does not count.",
         "Cosine Dense computes");
    Same(RowOf(cosine, &table, "Used"), "In training. Comparing rows uses the numbers before it.", "Cosine Dense is used");
    Same(RowOf(cosine, nullptr, "Computes"),
         "How well the direction of the numbers before it fits each class, from -1 to 1, times the scale. How large the "
         "numbers are does not count.",
         "Cosine Dense computes, before a compile");

    const auto pool = NodeOf(T::AttentivePool, 5);
    Same(RowOf(pool, &speaker, "Computes"),
         "The mean and the spread of each channel over time, where the model learns which moments count: a clear vowel more "
         "than a breath.",
         "Attentive Pool computes");
    Same(RowOf(pool, &table, "Length"), "Only a row's own steps, not its padding.", "Attentive Pool, a table's rows");
    Same(RowOf(pool, &speaker, "Gives"), "Twice the channels: 512 in, 1024 out.", "Attentive Pool gives");
    Same(RowOf(pool, nullptr, "Gives"), "Twice the channels.", "Attentive Pool gives, before a compile");
}

void CheckMargin() {
    const auto speaker = SpeakerCompile();
    const auto table = TableCompile();
    const auto loss = NodeOf(T::AngularMarginLoss, 8);
    Same(Joined(Notes(loss, &speaker)),
         "grow_epochs | The right class must win by 0.2 (11 degrees), not just win. This pulls one person's recordings "
         "together and pushes people apart.",
         "Angular Margin Loss");
    Same(Joined(Notes(NodeOf(T::AngularMarginLoss, 8, {{kMarginParameter, "0.5"}}), &table)),
         "grow_epochs | The right class must win by 0.5 (29 degrees), not just win. This pulls the rows of one class "
         "together and pushes the classes apart.",
         "Angular Margin Loss on a table");
    Same(Joined(Notes(NodeOf(T::AngularMarginLoss, 8, {{kMarginParameter, "0"}}), &speaker)),
         "grow_epochs | No margin: this is Cross Entropy on the cosines.", "no margin");
    Check(Notes(NodeOf(T::AngularMarginLoss, 8, {{kMarginParameter, "2"}}), &speaker).empty(),
          "a margin out of range has its message at the setting, no line");
    Same(RowOf(loss, &speaker, "Before it"), "A Cosine Dense, which also gives the scale.", "before the loss");
    Same(RowOf(loss, &speaker, "Growing"),
         "A new model learns the people first, then the margin. Validation always uses the full margin.", "growing");

    // The margin of each epoch, from 1: none, then straight up, whole from the
    // epoch it has grown by. A resumed run asks for its own epoch.
    const AngularMarginSettings grown = ResolveAngularMargin({{kMarginParameter, "0.3"}, {kMarginGrowParameter, "4"}});
    const float expected[] = {0.0f, 0.1f, 0.2f, 0.3f, 0.3f};
    for (int epoch = 1; epoch <= 5; ++epoch)
        Check(std::abs(AngularMarginInEpoch(grown, epoch) - expected[epoch - 1]) < 1e-6f,
              "the margin of epoch " + std::to_string(epoch) + " is " + std::to_string(AngularMarginInEpoch(grown, epoch)));
    for (const char* epochs : {"0", "1"})
        Check(AngularMarginInEpoch(ResolveAngularMargin({{kMarginParameter, "0.3"}, {kMarginGrowParameter, epochs}}), 1) == 0.3f,
              std::string("grown over ") + epochs + " epochs: whole from the start");
}

void CheckPairMetrics() {
    const auto speaker = SpeakerCompile();
    const auto table = TableCompile();
    const auto pairs = NodeOf(T::PairMetrics, 9);  // as added now: every pair, by cosine
    Same(Joined(Notes(pairs, &speaker)),
         "compare_by | Gives the equal error rate: the threshold where the model mistakes two people for one as often as it "
         "takes one person for two. No threshold to type. // compare_by | Up to 4096 recordings, about 8 million pairs.",
         "Pair Metrics over every pair");
    Same(RowOf(pairs, &speaker, "Embeddings"), "Dense 192, a layer in the middle of the graph.", "the layer it reads");
    Same(RowOf(pairs, &speaker, "Reports"), "Equal error rate, its threshold, detection cost (P 0.01).", "what it reports");
    auto output = SpeakerCompile();
    output.embedding_node_id = -1;
    output.embedding_layer = "Encoder";
    Same(RowOf(pairs, &output, "Embeddings"), "Encoder 192, the model's output.", "the model's output");
    output.embedding_size = 0;
    Same(speaker_view::EmbeddingLayerText(output), "Encoder", "a layer whose size is not known");
    // Saved before the two settings: the pairs of each batch, by distance.
    auto saved = NodeOf(T::PairMetrics, 9);
    saved.parameters.erase(kPairsParameter);
    saved.parameters.erase(kCompareParameter);
    Same(Joined(Notes(saved, &table)),
         "threshold | Needs a threshold typed by hand, and compares only rows that fall in one batch.", "the pairs of a batch");
    Same(RowOf(saved, &table, "Reports"),
         "Pair accuracy at the typed threshold, and the mean distance of the same-class and of the other pairs.",
         "what the pairs of a batch report");
    saved.parameters[kCompareParameter] = kCompareCosine;
    Check(RowOf(saved, &table, "Reports").find("the mean cosine of") != std::string::npos, "by cosine: the mean cosine");
}

// 8 rows of 3 people: 7 pairs of one person, 21 of two.
MetricEvaluation Evaluated() {
    MetricEvaluation evaluation;
    evaluation.rows = 8;
    evaluation.classes = 3;
    PairVerificationResult result;
    result.same_pairs = 7;
    result.other_pairs = 21;
    result.equal_error_rate = 0.0976;
    result.threshold = 0.4149;
    result.min_detection_cost = 0.4467;
    result.scores.from = -1.0;
    result.scores.to = 1.0;
    result.scores.same = {0, 1, 2, 4};
    result.scores.other = {5, 10, 6, 0};
    evaluation.verification = result;
    return evaluation;
}

void CheckMeasure() {
    const auto speaker = SpeakerCompile();
    const auto measure = RunMeasureOf(speaker);
    Check(measure && measure->key == kEqualErrorRateKey && measure->task == "verification" && measure->judges_run &&
              !measure->higher_is_better && measure->held_out_classes && measure->instead_of_accuracy,
          "every pair: the equal error rate judges the run, the lower the better; held-out people have no accuracy");
    if (!measure) return;
    Same(measure->chart_title, "Equal error rate (%), lower is better", "its chart");
    Same(measure->val_curve, "Validation: people not in Train", "its validation curve");
    auto rows = SpeakerCompile();
    rows.dataset_roles.policy.whole_classes = false;
    const auto beside = RunMeasureOf(rows);
    Check(beside && beside->judges_run && !beside->held_out_classes && !beside->instead_of_accuracy,
          "parts made of rows: the equal error rate judges the run, beside the loss and the accuracy");
    rows.pair_every_pair = false;
    Check(!RunMeasureOf(rows), "the pairs of each batch are no run's measure");

    const RunMeasureValue value = MeasureValueOf(Evaluated(), speaker);
    Check(value.value && std::abs(*value.value - 0.0976) < 1e-12, "the measure's value is the rate");
    Same(value.text, "9.8 % (threshold 0.41, 28 pairs)", "the value in words");
    Same(value.detail, "3 people not in Train, 28 pairs", "the tile's last line");
    const RunMeasureFigure* threshold = value.Figure("threshold");
    const RunMeasureFigure* cost = value.Figure("min_detection_cost");
    Check(threshold && threshold->text == "0.41" && threshold->detail == "cosine; at or above: the same person",
          "the threshold's tile");
    Check(cost && cost->name == "Detection cost" && cost->text == "0.45" && cost->detail == "P 0.01, as papers report it",
          "the detection cost's tile");
    // A distance's score is minus the distance; on screen it is the distance.
    auto distance = TableCompile();
    distance.pair_cosine = false;
    auto evaluated = Evaluated();
    evaluated.verification->threshold = -1.25;
    evaluated.truncated = true;
    const RunMeasureValue far = MeasureValueOf(evaluated, distance);
    Check(far.Figure("threshold") && far.Figure("threshold")->value == 1.25 &&
              far.Figure("threshold")->detail == "distance; at or below: the same class",
          "a distance is read from above");
    Same(far.note, "The part has more rows than the pairs are made of: 8 of them, spread evenly over it, were compared.",
         "more rows than are compared");
    MetricEvaluation none;
    none.verification_note = "all rows are of one class";
    const RunMeasureValue nothing = MeasureValueOf(none, speaker);
    Check(!nothing.value && nothing.note == "all rows are of one class", "no rate: the reason");
}

void CheckRunTest() {
    const auto speaker = SpeakerCompile();
    TestingMetrics m;
    m.is_complete = true;
    m.total_samples = 8;
    m.test_loss = std::nanf("");
    m.measure = RunMeasureOf(speaker);
    m.test_measure = MeasureValueOf(Evaluated(), speaker);
    m.pair_scores = PairScoresOf(Evaluated(), speaker);
    Check(m.pair_scores && m.pair_scores->people && m.pair_scores->Pairs() == 28, "the pairs' scores of the evaluation");
    if (!m.pair_scores) return;
    const auto view = test_report::BuildView(m, nullptr);
    Same(view.headline, "Test equal error rate 9.8 %", "Run Test's headline");
    Check(!view.classification && view.chips.empty(), "held-out people: no loss, no accuracy, no matrix");
    Check(view.measure_tiles.size() == 3 && view.measure_tiles[0].name == "Equal error rate" &&
              view.measure_tiles[0].value == "9.8 %" && view.measure_tiles[1].name == "Threshold" &&
              view.measure_tiles[2].name == "Detection cost",
          "Run Test's three tiles");
    Check(view.note.find("0 % is perfect") != std::string::npos && view.note_tone == test_report::Tone::Neutral,
          "Run Test says what the rate means, not as a warning: " + view.note);
    {
        TestingMetrics quick = m;
        quick.partial = true;
        Check(test_report::BuildView(quick, nullptr).note_tone == test_report::Tone::Warning,
              "a quick test's note is a warning");
    }
    const auto& chart = view.pair_scores;
    Same(chart.title, "Scores of the Test pairs", "the picture's title");
    Check(chart.same_name == "the same person" && chart.other_name == "different people" && chart.axis == "cosine",
          "the picture's names: " + chart.same_name + ", " + chart.other_name + ", " + chart.axis);
    Check(chart.at == std::vector<double>({-0.75, -0.25, 0.25, 0.75}) &&
              chart.same == std::vector<double>({0.0, 0.25, 0.5, 1.0}) &&
              chart.other == std::vector<double>({0.5, 1.0, 0.6, 0.0}) && chart.threshold == m.pair_scores->threshold,
          "each kind of pair is drawn to its own height, at the middle of its step");
    Check(chart.help.rfind("7 pairs of the same person and 21 of different people", 0) == 0, "its hover: " + chart.help);
    Same(chart.note, "Early stopping and the best checkpoint follow the equal error rate.", "what the picture's rate does");
}

// Run Test keeps its threshold with the checkpoint only when the graph still
// measures the pairs the model was trained on.
void CheckThresholdsModel() {
    const auto trained = SpeakerCompile();
    Check(GivesTheModelsThreshold(trained, trained), "the graph the model trained with gives its threshold");
    const auto refused = [&](const char* what, const std::function<void(TrainingConfiguration&)>& change) {
        auto now = trained;
        change(now);
        Check(!GivesTheModelsThreshold(trained, now) && !GivesTheModelsThreshold(now, trained), what);
    };
    refused("not one that compares by the distance", [](auto& c) { c.pair_cosine = !c.pair_cosine; });
    refused("not one of the pairs within batches", [](auto& c) { c.pair_every_pair = false; });
    refused("not one of another layer's rows", [](auto& c) { c.embedding_node_id += 1; });
    refused("not one without Pair Metrics", [](auto& c) { c.pair_metrics = false; });
}

void CheckSidecar() {
    const auto scores = PairScoresOf(Evaluated(), SpeakerCompile());
    Check(scores.has_value(), "the scores");
    if (!scores) return;
    std::string error;
    const auto read = PairScoresFromJson(PairScoresToJson(*scores), error);
    Check(read && read->cosine && read->people && read->rows == 8 && read->classes == 3 && read->same_pairs == 7 &&
              read->other_pairs == 21 && read->equal_error_rate == scores->equal_error_rate &&
              read->threshold == scores->threshold && read->min_detection_cost == scores->min_detection_cost &&
              read->from == -1.0 && read->to == 1.0 && read->same == scores->same && read->other == scores->other,
          "pair_scores.json gives the same scores back: " + error);
    Check(scores->TakesForOne(0.42) && !scores->TakesForOne(0.41), "a cosine at or above the threshold: one person");
    PairScores distance;
    distance.cosine = false;
    distance.threshold = 1.25;
    Check(distance.TakesForOne(1.25) && !distance.TakesForOne(1.26), "a distance at or below the threshold: one class");
    auto newer = nlohmann::json::parse(PairScoresToJson(*scores));
    newer["schema"] = 99;
    Check(!PairScoresFromJson(newer.dump(), error) && error.find("schema 99 is not known here") != std::string::npos,
          "a newer file is refused: " + error);
    auto uneven = nlohmann::json::parse(PairScoresToJson(*scores));
    uneven["scores"]["same"].push_back(1);
    Check(!PairScoresFromJson(uneven.dump(), error) && error.find("differ in length") != std::string::npos,
          "two counts of different lengths are refused: " + error);
    Check(!PairScoresFromJson("{", error) && !error.empty(), "a broken file is refused");
}

}  // namespace

int main() {
    CheckDataSplit();
    CheckLayers();
    CheckMargin();
    CheckPairMetrics();
    CheckMeasure();
    CheckRunTest();
    CheckThresholdsModel();
    CheckSidecar();
    if (failures) {
        std::cout << failures << " checks failed\n";
        return 1;
    }
    std::cout << "speaker presentation: all checks passed\n";
    return 0;
}
