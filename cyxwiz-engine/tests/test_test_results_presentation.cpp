// Test Results wording and exports (TOFIX129 B5), on the sentiment LSTM's
// real test (1 epoch, 5,311 samples, 61.04%): headline, classes with names,
// best and worst classes, the largest confusion, mistakes, sorting, the
// comparison (a failed run never compared against), and the CSV / JSON
// exports of the shown results. The <id>,prediction export of any model
// (TOFIX269 269.4): a time-to-event model's risk, a regression's value, a
// classifier's class or probabilities, the ID column picked, and the refusals.

#include "../src/core/data_studio_results.h"
#include "../src/core/test_evaluation_tables.h"
#include <cyxwiz/model_evaluation.h>
#include "../src/core/test_predictions_metrics.h"
#include "../src/gui/data_studio/explore_tab.h"
#include "../src/gui/data_studio/test_table_selection.h"
#include "../src/core/test_results_export.h"
#include "../src/core/test_regression_rows.h"
#include "../src/core/test_results_presentation.h"
#include "../src/core/model_export_presentation.h"
#include "../src/core/model_open_presentation.h"
#include "../src/gui/panels/artifact_parameter_count.h"
#include "computation_truth/test_device_selection.h"

#include <arrow/api.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>

namespace {

using namespace cyxwiz;
using namespace cyxwiz::test_report;

void Check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << "\n";
        std::exit(1);
    }
}

bool Contains(const std::string& text, const std::string& part) {
    return text.find(part) != std::string::npos;
}

// The 7-class matrix of the run (rows actual, columns predicted).
const std::vector<std::vector<int64_t>> kMatrix = {
    {173, 60, 143, 6, 0, 8, 0},   {7, 1532, 91, 6, 0, 0, 0},   {15, 79, 801, 641, 0, 5, 0},
    {2, 39, 299, 726, 0, 0, 0},   {44, 28, 184, 6, 0, 6, 0},   {91, 18, 168, 2, 0, 10, 0},
    {9, 15, 90, 5, 0, 2, 0}};
const std::vector<std::string> kNames = {"Anxiety", "Normal", "Depression", "Suicidal", "Stress", "Bipolar",
                                         "Personality disorder"};

TestingMetrics SentimentRun(bool with_names) {
    TestingMetrics m;
    m.is_complete = true;
    m.total_samples = 5311;
    m.test_loss = 1.0698f;
    m.test_accuracy = 0.6104f;
    m.macro_precision = 0.3811f;
    m.macro_recall = 0.3736f;
    m.macro_f1 = 0.3584f;
    m.weighted_f1 = 0.5739f;
    m.total_time_seconds = 1.5f;
    m.samples_per_second = 3552.0f;
    m.confusion_matrix.num_classes = 7;
    m.confusion_matrix.matrix = kMatrix;
    for (int c = 0; c < 7; ++c) {
        ClassMetrics cm;
        cm.class_id = c;
        if (with_names) cm.class_name = kNames[static_cast<size_t>(c)];
        int64_t column = 0, row = 0;
        for (int i = 0; i < 7; ++i) column += kMatrix[static_cast<size_t>(i)][static_cast<size_t>(c)];
        for (int j = 0; j < 7; ++j) row += kMatrix[static_cast<size_t>(c)][static_cast<size_t>(j)];
        cm.true_positives = kMatrix[static_cast<size_t>(c)][static_cast<size_t>(c)];
        cm.false_positives = column - cm.true_positives;
        cm.false_negatives = row - cm.true_positives;
        cm.support = row;
        cm.precision = column ? static_cast<float>(cm.true_positives) / column : 0.0f;
        cm.recall = row ? static_cast<float>(cm.true_positives) / row : 0.0f;
        cm.f1_score = cm.precision + cm.recall > 0 ? 2 * cm.precision * cm.recall / (cm.precision + cm.recall) : 0.0f;
        m.per_class_metrics.push_back(cm);
    }
    // Four predictions: two right, two wrong.
    m.predictions = {1, 2, 0, 1};
    m.ground_truth = {0, 0, 0, 1};
    m.confidences = {0.93f, 0.38f, 0.34f, 0.9f};
    return m;
}

void CheckOverview() {
    const View v = BuildView(SentimentRun(true), nullptr);
    Check(v.headline == "Accuracy 61.04%" && v.headline_tone == Tone::Warning, "headline: " + v.headline);
    Check(v.subtitle == "5,311 test samples, 1.50 s", "subtitle: " + v.subtitle);
    TestingMetrics known = SentimentRun(true);
    known.tested_model = "the best validation checkpoint, epoch 26";
    known.tested_dataset = "reviews";
    const std::string whose = BuildView(known, nullptr).subtitle;
    Check(whose == "The best validation checkpoint, epoch 26, on 5,311 test samples of reviews, 1.50 s",
          "whose weights, on which data: " + whose);
    Check(v.chips.size() == 4 && v.chips[0].text == "loss 1.0698" && v.chips[3].text == "3,552 samples/s", "chips");
    Check(v.tiles.size() == 4 && v.tiles[2].value == "0.3584", "tiles");
    Check(v.facts[0].first == "Best class" && v.facts[0].second == "Normal, F1 0.8993 (1,532 of 1,636 found)",
          "best class: " + v.facts[0].second);
    Check(v.facts[1].first == "Worst classes" &&
              v.facts[1].second == "Stress, Personality disorder, F1 0.0000: never predicted",
          "worst classes: " + v.facts[1].second);
    Check(v.matrix.largest_confusion == "The largest confusion: true Depression predicted as Suicidal (641).",
          "largest confusion: " + v.matrix.largest_confusion);
    Check(v.matrix.row_totals[1] == 1636 && v.matrix.row_totals[6] == 121, "row totals are the supports");
    Check(v.classes[4].never_predicted && !v.classes[1].never_predicted, "never predicted");
    Check(v.correct == 2 && v.mistakes == std::vector<int>({0, 1}), "mistakes are the wrong predictions");
    Check(v.comparison.empty(), "no comparison for one run");

    const View unnamed = BuildView(SentimentRun(false), nullptr);
    Check(unnamed.classes[1].name == "Class 1" && Contains(unnamed.facts[0].second, "Class 1"),
          "without names the classes are numbered");

    // The most confident mistake first (TOFIX157).
    TestingMetrics swapped = SentimentRun(true);
    swapped.confidences = {0.40f, 0.95f, 0.34f, 0.9f};
    Check(BuildView(swapped, nullptr).mistakes == std::vector<int>({1, 0}), "mistakes: most confident first");
    swapped.confidences[0] = std::numeric_limits<float>::quiet_NaN();
    Check(BuildView(swapped, nullptr).mistakes == std::vector<int>({1, 0}), "finite confidence precedes missing scores");
    swapped.confidences[1] = -1.0f;
    Check(BuildView(swapped, nullptr).mistakes == std::vector<int>({0, 1}), "invalid confidences keep test order");
}

// The Test Evaluation node's tables (TOFIX157): the panel's figures and order.
// A time-to-event test (Cox Loss): the headline is the C-index, the chips
// the Cox loss; no accuracy.
void CheckTimeToEvent() {
    TestingMetrics m;
    m.is_complete = true;
    m.time_to_event_mode = true;
    m.total_samples = 300;
    m.test_loss = 4.4761f;
    m.measure = std::make_shared<const RunMeasure>(CIndexMeasure());
    m.test_measure.value = 0.718;
    m.test_measure.text = "0.718 (A 0.733, B 0.703)";
    const View v = BuildView(m, nullptr);
    bool accuracy = v.headline.find("ccuracy") != std::string::npos;
    for (const auto& chip : v.chips) accuracy = accuracy || chip.text.find("ccuracy") != std::string::npos;
    Check(v.headline == "Test C-index 0.718 (A 0.733, B 0.703)" && !accuracy,
          "time to event: the headline is the test C-index, no accuracy: " + v.headline);
    m.test_measure = {};
    Check(BuildView(m, nullptr).headline == "Test C-index no comparable pairs",
          "time to event without a comparable pair: " + BuildView(m, nullptr).headline);
}

void CheckEvaluationTables() {
    TestingMetrics m = SentimentRun(true);
    m.row_ids = {106, 319, 410, 6};
    TestEvaluationTables tables;
    std::string error;
    Check(BuildTestEvaluationTables(m, 20, tables, error), "tables: " + error);
    const auto text = [](const std::shared_ptr<arrow::Table>& table, const char* column, int row) {
        const auto scalar = table->GetColumnByName(column)->GetScalar(row);
        return scalar.ok() && (*scalar)->is_valid ? (*scalar)->ToString() : std::string("(null)");
    };
    Check(tables.metrics->num_rows() == 7 && text(tables.metrics, "metric", 0) == "accuracy" &&
              Contains(text(tables.metrics, "value", 0), "0.6104") && text(tables.metrics, "metric", 6) == "rows",
          "metrics: accuracy first, rows last");
    Check(text(tables.confusion, "true", 0) == "Anxiety" && text(tables.confusion, "predicted", 0) == "Anxiety" &&
              text(tables.confusion, "count", 0) == "173",
          "confusion pairs by name, empty cells left out");
    Check(tables.per_class->num_rows() == 7 && text(tables.per_class, "class", 1) == "Normal" &&
              text(tables.per_class, "rows", 1) == "1636",
          "per class");
    Check(tables.worst_rows->num_rows() == 2 && text(tables.worst_rows, "dataset_row", 0) == "107" &&
              text(tables.worst_rows, "predicted", 0) == "Normal" && text(tables.worst_rows, "dataset_row", 1) == "320",
          "worst rows: the most confident mistake first, by dataset row");
    Check(BuildTestEvaluationTables(m, 1, tables, error) && tables.worst_rows->num_rows() == 1, "worst_rows caps the rows");
    m.row_ids.clear();
    Check(BuildTestEvaluationTables(m, 20, tables, error) && text(tables.worst_rows, "dataset_row", 0) == "(null)",
          "rows not recorded: no dataset row");

    TestingMetrics r;
    r.is_complete = true;
    r.regression_mode = true;
    r.test_mae = 1.0f;
    r.regression_width = 1;
    r.regression_truth = {1.0f, 2.0f, 3.0f};
    r.regression_predictions = {1.5f, 5.0f, 3.0f};
    r.row_ids = {4, 9, 2};
    Check(BuildTestEvaluationTables(r, 20, tables, error), "regression tables: " + error);
    Check(text(tables.metrics, "metric", 0) == "mae" && text(tables.metrics, "metric", 2) == "bias",
          "regression metrics: mae, rmse, bias");
    Check(tables.confusion->num_rows() == 0 && tables.per_class->num_rows() == 0, "regression: no class tables");
    Check(text(tables.worst_rows, "dataset_row", 0) == "10" && Contains(text(tables.worst_rows, "error", 0), "3"),
          "regression worst rows: the largest error first");

    // Mean absolute errors 1, 2, 4, missing, 2. Seven measured pairs
    // contribute a total signed error of 14, including the second targets.
    const float missing = std::numeric_limits<float>::quiet_NaN();
    r.regression_width = 2;
    r.regression_truth = {0, 0, 1, 1, 2, 2, 3, 3, 4, 4};
    r.regression_predictions = {1, 1, 2, 4, missing, 6, missing, missing, 6, 6};
    r.row_ids = {8, 4, 93, -1, 22};
    const std::vector<std::string> expected{"94", "5", "23", "9", "(null)"};
    Check(BuildView(r, nullptr).largest_errors == std::vector<int>({2, 1, 4, 0, 3}), "full row order breaks ties by test order");
    for (size_t limit = 0; limit <= 6; ++limit) {
        Check(BuildTestEvaluationTables(r, limit, tables, error), "bounded ranking " + error);
        Check(text(tables.metrics, "metric", 2) == "bias" && std::stod(text(tables.metrics, "value", 2)) == 2.0,
              "bias includes every measured pair regardless of the worst-row limit");
        const size_t count = std::min(limit, expected.size());
        Check(tables.worst_rows->num_rows() == static_cast<int64_t>(count), "bounded regression row count");
        for (size_t i = 0; i < count; ++i)
            Check(text(tables.worst_rows, "dataset_row", static_cast<int>(i)) == expected[i],
                  "bounded ranking agrees with the full order even at a tie");
    }
    Check(text(tables.worst_rows, "predicted", 0) == "(null)" && text(tables.worst_rows, "error", 0) == "(null)",
          "missing first target stays null even when the second target ranks the row first");
    r.row_ids[0] = (std::numeric_limits<int64_t>::max)();
    Check(BuildTestEvaluationTables(r, 3, tables, error), "unselected rows need no one-based conversion");
    Check(!BuildTestEvaluationTables(r, 4, tables, error) && Contains(error, "Int64"),
          "the one-based row must fit the signed Arrow field");
    --r.row_ids[0];
    Check(BuildTestEvaluationTables(r, 4, tables, error) && text(tables.worst_rows, "dataset_row", 3) == "9223372036854775807",
          "largest signed one-based row is representable");
    r.regression_truth.pop_back();
    r.regression_predictions.pop_back();
    Check(!BuildTestEvaluationTables(r, 3, tables, error) && !error.empty() && !tables.worst_rows,
          "a partial final regression row cannot enter the evaluation table");
}

void CheckResultJobCompletion() {
    struct Answer {
        std::string error;
        bool ok() const { return error.empty(); }
    };
    auto& tasks = AsyncTaskManager::Instance();
    tasks.Initialize(1);
    ExploreJob<Answer> job;
    const auto drain = [&] {
        const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (job.Running() && std::chrono::steady_clock::now() < end) {
            tasks.ProcessCompletedCallbacks();
            if (job.Running()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        Check(!job.Running(), "result worker completion timed out");
    };
    job.Ask("Failed read", "table", [](LambdaTask&) -> Answer { throw std::runtime_error("read failed"); });
    drain();
    Check(!job.Answer("table") && job.Error() == "read failed", "a failed task must not publish a default answer");
    job.Reset();
    job.Ask("Cancelled read", "table", [](LambdaTask& task) {
        task.MarkCancelled();
        return Answer{};
    });
    drain();
    Check(!job.Answer("table"), "a cancelled read must not replace a real table");
    job.Reset();
    job.Ask("Successful read", "table", [](LambdaTask&) { return Answer{}; });
    drain();
    Check(job.TakeAnswer("table") && !job.Answer("table"), "a completed answer can be consumed once");
    tasks.Shutdown();
}

void CheckDeferredRegressionOrder() {
    TestingMetrics m;
    m.is_complete = m.regression_mode = true;
    m.regression_width = 2;
    m.total_samples = 5;
    const float missing = std::numeric_limits<float>::quiet_NaN();
    m.regression_truth.assign(10, 0.0f);
    m.regression_predictions = {1, 0, 1, 1e-8f, missing, missing, missing, -2, -1, 0};
    const auto rows = KeptRegressionRows(m);
    const View ready = BuildView(m, nullptr);
    const View overview = BuildUnrankedView(m, nullptr);
    Check(overview.largest_errors.empty() && overview.facts == ready.facts && !overview.facts.empty(),
          "the overview reports the same bias without allocating the full regression order");
    // Two scores differ by less than one float ULP. Scores 0 and 4 tie.
    const std::vector<int> expected{3, 1, 0, 4, 2};
    Check(ready.largest_errors == expected, "ranking keeps double precision, test order and missing rows last");
    std::vector<int> order{99};
    const double bias = RankRegressionRows(m, rows, 0, order);
    Check(order.empty() && std::abs(bias - (-1.0 + static_cast<double>(1e-8f)) / 7.0) < 1e-15,
          "zero rows requested still reports the signed mean of the seven valid pairs");
    for (size_t k = 1; k <= expected.size() + 1; ++k) {
        Check(RankRegressionRows(m, rows, k, order) == bias &&
                  order.size() == std::min(k, expected.size()) && std::equal(order.begin(), order.end(), expected.begin()),
              "every top-k prefix agrees with full ranking and bias");
    }
    Check(std::isnan(RankRegressionRows(m, {1, 10}, 10, order)) && order.empty(),
          "a stale width cannot reinterpret a new run with the same value count");
    Check(std::isnan(RankRegressionRows(m, {rows.width, rows.count + 1}, 1, order)) && order.empty(),
          "a stale row count cannot read past retained predictions");
    m.regression_predictions = {-3, 3, 2, 2, 2, missing, 0, 0, missing, missing};
    Check(RankRegressionRows(m, rows, rows.count, order, [] { return false; }) == 6.0 / 7.0 &&
              order == std::vector<int>({0, 1, 2, 3, 4}), "already ordered rows preserve ties and missing rows");
    Check(std::isnan(RankRegressionRows(m, rows, rows.count, order, [] { return true; })) && order.empty(),
          "a cancelled job cannot return a previous order");
    m.regression_truth.assign(20000, 0);
    m.regression_predictions.assign(20000, 1);
    m.total_samples = 10000;
    int polls = 0;
    Check(std::isnan(RankRegressionRows(m, KeptRegressionRows(m), 10000, order, [&] { return ++polls == 2; })) &&
              order.empty(), "a cancellation during the scan discards the partial rank");
    for (size_t i = 0; i < m.regression_predictions.size(); ++i)
        m.regression_predictions[i] = static_cast<float>((i * 7919) % 10007);
    // Stop after materialization, just before sorting the small input.
    Check(std::isnan(RankRegressionRows(m, KeptRegressionRows(m), 10000, order,
                                        [&] { return order.size() == 10000; })) &&
              order.empty(), "a cancelled sort cannot publish a partly sorted order");
    m.regression_width = 20000;
    m.total_samples = 1;
    polls = 0;
    Check(std::isnan(RankRegressionRows(m, KeptRegressionRows(m), 1, order, [&] { return ++polls == 3; })) &&
              order.empty(), "a single wide row is cancellable during the scan");
    m.regression_width = 2;
    m.regression_truth.resize(2);
    m.regression_predictions.resize(2);
    polls = 0;
    Check(std::isnan(RankRegressionRows(m, KeptRegressionRows(m), 0, order, [&] { return ++polls == 2; })) &&
              order.empty(), "a cancelled bias scan cannot publish a partial mean");

    // Exercise the large-run scatter, including missing-only rows, a huge
    // outlier, and many different scores in one range.
    m.regression_width = 1;
    m.total_samples = 32768;
    m.regression_truth.assign(32768, 0);
    m.regression_predictions.resize(32768);
    std::vector<int> reference;
    for (int i = 0; i < 32768; ++i) {
        m.regression_predictions[i] = i % 257 == 0 ? missing : static_cast<float>((i * 7919) % 101);
        reference.push_back(i);
    }
    const auto score = [&](int i) {
        const float value = m.regression_predictions[i];
        return std::isfinite(value) ? value : -1.0f;
    };
    const auto stable_reference = [&] {
        for (size_t i = 0; i < reference.size(); ++i) reference[i] = static_cast<int>(i);
        std::stable_sort(reference.begin(), reference.end(), [&](int a, int b) { return score(a) > score(b); });
    };
    stable_reference();
    const auto full_bias = RankRegressionRows(m, KeptRegressionRows(m), reference.size(), order);
    Check(std::isfinite(full_bias) && order == reference,
          "descending score ranges agree with stable reference across ties");
    // More than 20 rows share the worst score. Their original indices break
    // the cut-off tie and the mean still includes every finite pair.
    const auto large_rows = KeptRegressionRows(m);
    const std::vector<int> top(reference.begin(), reference.begin() + 20);
    Check(RankRegressionRows(m, large_rows, 20, order) == full_bias && order == top,
          "synchronous top 20 agrees with full bias and stable reference");
    Check(RankRegressionRows(m, large_rows, 20, order, {}) == full_bias && order == top,
          "an empty cancellation callback selects the synchronous path");
    Check(RankRegressionRows(m, large_rows, 20, order, [] { return false; }) == full_bias && order == top,
          "cancellable top 20 agrees with the synchronous result");
    polls = 0;
    Check(std::isnan(RankRegressionRows(m, large_rows, 20, order, [&] { return ++polls == 2; })) &&
              order.empty(), "cancelling the heap scan discards the previous top 20");
    m.regression_predictions[42] = (std::numeric_limits<float>::max)();
    stable_reference();
    RankRegressionRows(m, KeptRegressionRows(m), reference.size(), order, [] { return false; });
    Check(order == reference, "large skewed ranking agrees with stable reference including missing rows");
    // The outlier leaves nearly every row in one range. Give the scatter
    // and both range starts time to finish before cancelling the sort.
    polls = 0;
    Check(std::isnan(RankRegressionRows(m, KeptRegressionRows(m), reference.size(), order, [&] {
              return order.size() == reference.size() && ++polls >= 5;
          })) && order.empty(), "a cancelled large range discards all indices");
    std::fill(m.regression_predictions.begin(), m.regression_predictions.end(), 0.0f);
    m.regression_predictions.front() = missing;
    RankRegressionRows(m, KeptRegressionRows(m), reference.size(), order);
    Check(order.size() == reference.size() && order.front() == 1 && order.back() == 0,
          "all-zero finite scores rank before missing rows without division by zero");
}

// A regression run's kept rows: bias and the largest errors (TOFIX157).
void CheckRegressionRows() {
    TestingMetrics m;
    m.is_complete = true;
    m.regression_mode = true;
    m.total_samples = 3;
    m.test_mae = 1.0f;
    m.regression_width = 2;
    m.regression_truth = {1.0f, 1.0f, 2.0f, 2.0f, 3.0f, 3.0f};
    m.regression_predictions = {1.5f, 1.5f, 5.0f, 2.0f, 2.0f, 3.0f};  // row errors 0.5, 1.5, 0.5
    const View v = BuildView(m, nullptr);
    Check(v.largest_errors == std::vector<int>({1, 0, 2}), "largest mean |error| first, ties in test order");
    Check(!v.facts.empty() && v.facts.back().first == "Bias" && v.facts.back().second == "+0.5000 (predicts high)",
          "bias: " + (v.facts.empty() ? std::string() : v.facts.back().second));
    const float missing = std::numeric_limits<float>::quiet_NaN();
    m.regression_predictions = {missing, missing, 4, 4, missing, 8};
    const View partial = BuildView(m, nullptr);
    Check(partial.largest_errors == std::vector<int>({2, 1, 0}), "rank available targets and keep unmeasured rows last");
    Check(!partial.facts.empty() && partial.facts.back().second == "+3.0000 (predicts high)",
          "bias uses the three measured targets");
    m.regression_predictions.assign(6, missing);
    const View empty = BuildView(m, nullptr);
    Check(empty.largest_errors == std::vector<int>({0, 1, 2}) &&
              (empty.facts.empty() || empty.facts.back().first != "Bias"), "no bias without measurements");
    m.regression_truth.pop_back();
    m.regression_predictions.assign(m.regression_truth.size(), 0.0f);
    Check(BuildView(m, nullptr).largest_errors.empty() && std::isnan(RegressionRSquared(m)),
          "incomplete regression samples cannot report partial figures");
    m.regression_truth.clear();
    m.regression_predictions.clear();
    Check(BuildView(m, nullptr).largest_errors.empty(), "no kept rows: no largest errors");

    m.regression_truth = {0, 1, 2, 2, 4, 3};
    m.regression_predictions = {0, 1, missing, 2, 4, 2};
    Check(RegressionRSquared(m) == 0.75, "average the two measured target scores 1 and 0.5");
    m.regression_predictions[0] = missing;
    Check(std::isnan(RegressionRSquared(m)), "one observed pair cannot define a target's R-squared");
    m.regression_width = (std::numeric_limits<int>::max)();
    Check(!KeptRegressionRows(m).count && KeptRegressionRows(m).problem, "width larger than the kept arrays is rejected");
    const size_t sentinel = static_cast<size_t>((std::numeric_limits<int>::max)());
    Check(RegressionRows{1, sentinel - 1}.FitsView() && !RegressionRows{1, sentinel}.FitsView() &&
              !RegressionRows{1, sentinel + 1}.FitsView(), "avoid narrowing an oversized table or using the clipper sentinel");

    const float high = (std::numeric_limits<float>::max)();
    m.regression_width = 1;
    m.total_samples = 2;
    m.regression_truth = {0, 1};
    m.regression_predictions = {high, high};
    const auto extreme = BuildView(m, nullptr);
    const auto score = std::find_if(extreme.chips.begin(), extreme.chips.end(), [](const auto& chip) {
        return chip.text.rfind("R\xC2\xB2 ", 0) == 0;
    });
    Check(score != extreme.chips.end() &&
              std::abs(std::strtod(score->text.c_str() + 4, nullptr) / RegressionRSquared(m) - 1.0) < 1e-4,
          "a finite R-squared with over 64 digits retains its sign and magnitude");
}

// Run Test on a graph with two losses (TOFIX251 251.15): the loss chip is the
// total, each loss is a fact with its weight, and the note says what the
// single figures are.
void CheckSeveralLosses() {
    TestingMetrics m;
    m.is_complete = true;
    m.regression_mode = true;
    m.total_samples = 3;
    m.test_mae = 1.0f;
    m.test_loss = 0.2f;
    m.loss_parts = {{"MSE", 1.0f, 0.1f}, {"L1", 0.5f, 0.2f}};
    m.loss_parts_note = "The loss is the total of the graph's 2 losses.";
    const View v = BuildView(m, nullptr);
    const auto has_fact = [&v](const std::string& label, const std::string& value) {
        return std::find(v.facts.begin(), v.facts.end(), std::make_pair(label, value)) != v.facts.end();
    };
    Check(has_fact("Loss 'MSE'", "0.1000") && has_fact("Loss 'L1' x 0.5", "0.2000"),
          "each loss is a fact, with its weight when not 1");
    Check(v.note.find(m.loss_parts_note) != std::string::npos, "the note says what the single figures are");
    Check(std::any_of(v.chips.begin(), v.chips.end(), [](const auto& chip) { return chip.text == "loss 0.2000"; }),
          "the loss chip is the total");
    m.loss_parts.clear();
    m.loss_parts_note.clear();
    const View one = BuildView(m, nullptr);
    Check(std::none_of(one.facts.begin(), one.facts.end(),
                       [](const auto& fact) { return fact.first.rfind("Loss '", 0) == 0; }) &&
              one.note.empty(),
          "one loss adds no loss facts and no note");
}

// A test set past 2^31 rows: its counts are 64-bit, as training's are
// (TOFIX242 2.2e, TRN-23); an int wrapped them negative.
void CheckLargeCounts() {
    TestingMetrics m;
    m.is_complete = true;
    m.total_samples = 3000000000LL;
    m.correct_predictions = 2400000000LL;
    m.test_accuracy = 0.8f;
    m.total_time_seconds = 1.5f;
    const View v = BuildView(m, nullptr);
    Check(v.subtitle.rfind("3,000,000,000 test samples", 0) == 0, "3 billion test samples counted: " + v.subtitle);
    cyxwiz::ConfusionMatrix confusion;
    confusion.Resize(2);
    confusion.matrix[0][0] = 3000000000LL;
    confusion.matrix[1][0] = 5;
    Check(confusion.GetTotal() == 3000000005LL, "a confusion matrix counts past 2^31: " + std::to_string(confusion.GetTotal()));

    TestingMetrics previous = m;
    m.total_samples = (std::numeric_limits<int64_t>::max)();
    previous.total_samples = m.total_samples - 1;
    const auto samples = [](const Comparison& comparison) {
        for (const auto& row : comparison.rows)
            if (row.metric == "Samples") return row;
        return ComparisonRow{};
    };
    const auto up = samples(CompareRuns(previous, m));
    const auto down = samples(CompareRuns(m, previous));
    Check(up.previous == "9,223,372,036,854,775,806" && up.latest == "9,223,372,036,854,775,807" &&
              up.change == "+1" && down.change == "-1" && up.change_tone == Tone::Ok && down.change_tone == Tone::Warning,
          "a one-sample difference at INT64_MAX is exact in both directions");
}

// ---- Results > Test (TOFIX129 D4), against scikit-learn (generate_evaluation_fixtures.py) ----

nlohmann::json EvaluationFixture() {
    std::ifstream in(CYXWIZ_EVALUATION_FIXTURE);
    Check(in.good(), std::string("cannot open ") + CYXWIZ_EVALUATION_FIXTURE);
    return nlohmann::json::parse(in);
}

std::shared_ptr<arrow::Array> TextArray(const nlohmann::json& values) {
    arrow::StringBuilder b;
    for (const auto& v : values) Check(b.Append(v.get<std::string>()).ok(), "append text");
    std::shared_ptr<arrow::Array> out;
    Check(b.Finish(&out).ok(), "finish text");
    return out;
}

std::shared_ptr<arrow::Array> NumberArray(const nlohmann::json& values) {
    arrow::DoubleBuilder b;
    for (const auto& v : values) Check(b.Append(v.get<double>()).ok(), "append number");
    std::shared_ptr<arrow::Array> out;
    Check(b.Finish(&out).ok(), "finish number");
    return out;
}

bool Near(double a, double b, double tolerance) { return std::abs(a - b) <= tolerance; }

// The curves (ROC, PR, their thresholds and areas) are worked out on the device, in
// float32 on a GPU without float64: there they agree to float32 precision.
double Curve(double float64_tolerance) {
    return cyxwiz::test::DeviceTolerance(float64_tolerance, std::max(float64_tolerance, 5e-5));
}

std::string Num(double v) {
    char text[40];
    std::snprintf(text, sizeof(text), "%.9g", v);
    return text;
}

// Two classes read from a table (text labels, one score): the curves for each
// positive class, the figures at a threshold and the best-F1 threshold.
void CheckThresholds() {
    const auto j = EvaluationFixture()["binary"];
    const auto table = arrow::Table::Make(
        arrow::schema({arrow::field("actual", arrow::utf8()), arrow::field("predicted", arrow::utf8()),
                       arrow::field("p_male", arrow::float64())}),
        {TextArray(j["truth"]), TextArray(j["predicted"]), NumberArray(j["score_male"])});
    PredictionColumns columns;
    columns.truth = "actual";
    columns.predicted = "predicted";
    columns.scores = {"p_male"};
    columns.positive = "MALE";
    TestingMetrics m;
    int64_t left_out = -1;
    std::string error;
    Check(MetricsFromColumns(*table, columns, m, left_out, error), "two classes read as a test: " + error);
    Check(left_out == 0 && m.total_samples == static_cast<int>(j["truth"].size()), "every row read");
    Check(Near(m.test_accuracy, j["accuracy"].get<double>(), 1e-6), "accuracy " + Num(m.test_accuracy));
    Check(ClassName(m, 0) == "FEMALE" && ClassName(m, 1) == "MALE", "classes in the label encoder's order");

    ClassCurves male;
    Check(CurvesForClass(m, 1, male, error), "MALE curves: " + error);
    Check(Near(male.roc.auc, j["auc_male"].get<double>(), Curve(1e-9)), "AUC (MALE) " + Num(male.roc.auc));
    Check(Near(male.pr.average_precision, j["ap_male"].get<double>(), Curve(1e-9)), "AP (MALE) " + Num(male.pr.average_precision));
    for (const auto& at : j["at"]) {
        const double t = at["threshold"].get<double>();
        const ThresholdFigures f = AtThreshold(male.roc, male.positives, male.negatives, t);
        const std::string where = " at " + Num(t);
        Check(f.ok && f.tp == at["tp"].get<int>() && f.fp == at["fp"].get<int>() && f.tn == at["tn"].get<int>() &&
                  f.fn == at["fn"].get<int>(),
              "counts" + where + ": " + std::to_string(f.tp) + " " + std::to_string(f.fp) + " " + std::to_string(f.tn) + " " +
                  std::to_string(f.fn));
        const double tol = Curve(1e-9);
        Check(Near(f.precision, at["precision"].get<double>(), tol) && Near(f.recall, at["recall"].get<double>(), tol) &&
                  Near(f.specificity, at["specificity"].get<double>(), tol) && Near(f.f1, at["f1"].get<double>(), tol) &&
                  Near(f.balanced_accuracy, at["balanced"].get<double>(), tol) && Near(f.mcc, at["mcc"].get<double>(), tol),
              "figures" + where);
    }
    const double best = BestF1Threshold(male.roc, male.positives, male.negatives);
    Check(Near(best, j["best_threshold"].get<double>(), Curve(1e-6)), "best-F1 threshold " + Num(best));
    Check(Near(AtThreshold(male.roc, male.positives, male.negatives, best).f1, j["best_f1"].get<double>(), Curve(1e-9)), "best F1");

    ClassCurves female;  // class 0 of two: worked out on the device
    Check(CurvesForClass(m, 0, female, error), "FEMALE curves: " + error);
    Check(Near(female.roc.auc, j["auc_female"].get<double>(), Curve(1e-6)), "AUC (FEMALE) " + Num(female.roc.auc));
    Check(female.positives == male.negatives && female.negatives == male.positives, "FEMALE counts");
    Check(!AtThreshold(male.roc, 0, 10, 0.5).ok, "no positives: no figures");
    auto partial_curves = m;
    partial_curves.class_probabilities.pop_back();
    Check(!CurvesForClass(partial_curves, 0, female, error), "opposite class needs complete score rows");
    partial_curves.roc->tpr.pop_back();
    Check(!CurvesForClass(partial_curves, 1, male, error), "misaligned binary plot coordinates refused");
}

// The classification fixtures' binary and threshold cases (scikit-learn,
// PyTorch's logit >= 0 decision), which ModelEvaluation's threshold functions
// answered before Results > Test read the figures off the ROC: tied scores,
// a score of exactly the threshold (0.0 and -0.0 against 0), and the best-F1
// threshold's lowest-score tie. One-class cases have no ROC and are skipped.
void CheckEstablishedThresholdCases() {
    std::ifstream in(CYXWIZ_CLASSIFICATION_METRICS_FIXTURE);
    Check(in.good(), std::string("cannot open ") + CYXWIZ_CLASSIFICATION_METRICS_FIXTURE);
    const auto fixture = nlohmann::json::parse(in);
    const double tolerance = fixture.at("tolerance").get<double>();
    int checked = 0;
    for (const auto& c : fixture.at("binary_cases")) {
        const auto truth = c.at("y_true").get<std::vector<int>>();
        const auto positives = static_cast<int>(std::count(truth.begin(), truth.end(), 1));
        const auto negatives = static_cast<int>(truth.size()) - positives;
        if (positives == 0 || negatives == 0) continue;
        const auto roc = ModelEvaluation::ComputeROC(truth, c.at("y_scores").get<std::vector<double>>());
        const auto& want = c.at("expected");
        const ThresholdFigures f = AtThreshold(roc, positives, negatives, c.at("threshold").get<double>());
        const std::string name = c.at("name").get<std::string>();
        Check(f.ok && f.tp == want.at("tp").get<int>() && f.fp == want.at("fp").get<int>() && f.tn == want.at("tn").get<int>() &&
                  f.fn == want.at("fn").get<int>(),
              name + ": counts");
        Check(Near(f.precision, want.at("precision").get<double>(), tolerance) &&
                  Near(f.recall, want.at("recall").get<double>(), tolerance) &&
                  Near(f.specificity, want.at("specificity").get<double>(), tolerance) &&
                  Near(f.f1, want.at("f1").get<double>(), tolerance) &&
                  Near(f.balanced_accuracy, want.at("balanced_accuracy").get<double>(), tolerance) &&
                  Near(f.mcc, want.at("mcc").get<double>(), tolerance),
              name + ": figures");
        ++checked;
    }
    for (const auto& c : fixture.at("threshold_cases")) {
        const auto truth = c.at("y_true").get<std::vector<int>>();
        const auto positives = static_cast<int>(std::count(truth.begin(), truth.end(), 1));
        const auto roc = ModelEvaluation::ComputeROC(truth, c.at("y_scores").get<std::vector<double>>());
        const double best = BestF1Threshold(roc, positives, static_cast<int>(truth.size()) - positives);
        Check(Near(best, c.at("expected").at("f1").get<double>(), tolerance), c.at("name").get<std::string>() + ": best F1 " + Num(best));
        ++checked;
    }
    Check(checked == 3, "two two-class binary cases and one threshold case: " + std::to_string(checked));
}

// Three classes and a regression read from tables: the same figures as
// scikit-learn, score_<class> columns taken in class order whatever their
// order in the table, and the first guess at the columns.
void CheckTableAsTest() {
    const auto fixture = EvaluationFixture();
    const auto& j = fixture["multiclass"];
    std::vector<std::shared_ptr<arrow::Field>> fields = {arrow::field("label", arrow::utf8()),
                                                         arrow::field("prediction", arrow::utf8())};
    std::vector<std::shared_ptr<arrow::Array>> arrays = {TextArray(j["truth"]), TextArray(j["predicted"])};
    std::vector<std::string> classes = j["classes"].get<std::vector<std::string>>();
    for (auto c = classes.rbegin(); c != classes.rend(); ++c) {  // reversed on purpose
        fields.push_back(arrow::field("score_" + *c, arrow::float64()));
        arrays.push_back(NumberArray(j["scores"][*c]));
    }
    const auto table = arrow::Table::Make(arrow::schema(fields), arrays);
    TestTableSelection selection;
    using Action = TestTableSelection::Action;
    auto& selected = selection.Select("scores", table);
    Check(selection.Update() == Action::Read && selected.dataset == "scores", "initial table read");
    selection.Select("scores", table);
    Check(selection.Update() == Action::Keep, "unchanged table preserves the answer");
    selection.ForgetRead();
    selection.Select("scores", table);
    Check(selection.Update() == Action::Read && selection.Update() == Action::Keep &&
              selected.truth == "label" && selected.predicted == "prediction" && selected.scores.size() == 3,
          "returning to the table reads once with the same mapping");
    selected.truth.clear();
    Check(selection.Update() == Action::Clear, "clearing a required column hides the old results");
    selected.truth = "label";
    Check(selection.Update() == Action::Read, "restoring the mapping reads again");
    selected.scores = {"a,b", "c"};
    Check(selection.Update() == Action::Read, "new score mapping");
    selected.scores = {"a", "b,c"};
    Check(selection.Update() == Action::Read, "commas in column names do not alias another mapping");
    auto replacement = table->Slice(0);
    selection.Select("scores", replacement);
    Check(selection.Update() == Action::Read && selected.scores.size() == 3,
          "same-name replacement refreshes the mapping");
    replacement.reset();
    selection.Select("scores", nullptr);
    Check(selection.Update() == Action::Clear && selection.Update() == Action::Keep,
          "removing a table retires the old results once");
    const PredictionColumns guess = GuessPredictionColumns(*table);
    Check(guess.truth == "label" && guess.predicted == "prediction" && guess.scores.size() == 3 && !guess.numbers,
          "guess: " + guess.truth + " / " + guess.predicted);
    TestingMetrics m;
    int64_t left_out = 0;
    std::string error;
    Check(MetricsFromColumns(*table, guess, m, left_out, error), "three classes read as a test: " + error);
    Check(Near(m.test_accuracy, j["accuracy"].get<double>(), 1e-6) && Near(m.macro_f1, j["macro_f1"].get<double>(), 1e-6) &&
              Near(m.weighted_f1, j["weighted_f1"].get<double>(), 1e-6),
          "accuracy / F1 " + Num(m.test_accuracy) + " " + Num(m.macro_f1));
    for (int c = 0; c < 3; ++c) {
        ClassCurves curves;
        Check(CurvesForClass(m, c, curves, error), "curves " + classes[static_cast<size_t>(c)] + ": " + error);
        Check(ClassName(m, c) == classes[static_cast<size_t>(c)] &&
                  Near(curves.roc.auc, j["auc"][classes[static_cast<size_t>(c)]].get<double>(), Curve(1e-6)),
              "AUC " + classes[static_cast<size_t>(c)] + " " + Num(curves.roc.auc));
    }
    auto incomplete = m;
    incomplete.pr->class_ap.clear();
    ClassCurves missing_curve;
    Check(!CurvesForClass(incomplete, 1, missing_curve, error), "missing per-class AP refused");
    // The prefix is case-insensitive, the class name following it is not.
    // The table is still in reverse class order.
    auto mixed_fields = fields;
    for (size_t i = 2; i < fields.size(); ++i)
        mixed_fields[i] = arrow::field("ScOrE_" + fields[i]->name().substr(6), arrow::float64());
    mixed_fields.push_back(arrow::field("score_notes", arrow::utf8()));
    auto mixed_arrays = arrays;
    mixed_arrays.push_back(arrays.front());
    const auto mixed = arrow::Table::Make(arrow::schema(mixed_fields), mixed_arrays);
    const auto mixed_guess = GuessPredictionColumns(*mixed);
    TestingMetrics reordered;
    Check(mixed_guess.scores.size() == classes.size() &&
              MetricsFromColumns(*mixed, mixed_guess, reordered, left_out, error) &&
              reordered.class_probabilities == m.class_probabilities && reordered.confidences == m.confidences,
          "mixed-case score prefixes preserve per-class probability order and confidence");
    auto held_out = mixed_guess;
    held_out.rows = {1, 3};
    TestingMetrics subset;
    Check(MetricsFromColumns(*mixed, held_out, subset, left_out, error) && left_out == 0 &&
              subset.row_ids == held_out.rows && subset.total_samples == 2 && subset.per_class_metrics.size() == 3 &&
              subset.confidences == std::vector<float>({m.confidences[1], m.confidences[3]}) &&
              subset.class_probabilities.size() == 6 &&
              std::equal(subset.class_probabilities.begin(), subset.class_probabilities.begin() + 3,
                         m.class_probabilities.begin() + 3) &&
              std::equal(subset.class_probabilities.begin() + 3, subset.class_probabilities.end(),
                         m.class_probabilities.begin() + 9),
          "held-out rows keep original IDs, all three classes and matching score vectors");
    PredictionColumns one = guess;
    one.scores = {"score_Gentoo"};
    Check(!MetricsFromColumns(*table, one, m, left_out, error) && error.find("one score column fits two classes") == 0,
          "one score for three classes is refused: " + error);

    const auto& r = fixture["regression"];
    const auto numbers = arrow::Table::Make(
        arrow::schema({arrow::field("body_mass_g", arrow::float64()), arrow::field("predicted_body_mass_g", arrow::float64())}),
        {NumberArray(r["truth"]), NumberArray(r["predicted"])});
    const PredictionColumns n = GuessPredictionColumns(*numbers);
    Check(n.predicted == "predicted_body_mass_g" && n.truth.empty(), "no true-looking name: the user picks it");
    PredictionColumns regression;
    regression.truth = "body_mass_g";
    regression.predicted = "predicted_body_mass_g";
    regression.numbers = true;
    Check(MetricsFromColumns(*numbers, regression, m, left_out, error), "regression read as a test: " + error);
    Check(m.regression_mode && Near(m.test_mae, r["mae"].get<double>(), 1e-3) && Near(m.test_rmse, r["rmse"].get<double>(), 1e-3),
          "MAE / RMSE " + Num(m.test_mae) + " " + Num(m.test_rmse));
    Check(Near(RegressionRSquared(m), r["r2"].get<double>(), 1e-6), "R-squared " + Num(RegressionRSquared(m)));
    const View v = BuildView(m, nullptr);
    Check(v.chips.size() > 1 && v.chips[1].text.rfind("R\xC2\xB2 0.70", 0) == 0, "R-squared chip: " + v.chips[1].text);
    for (const auto& chip : v.chips) Check(chip.text.rfind("loss", 0) != 0, "a table has no loss to show: " + chip.text);
    Check(v.subtitle == "67 test samples", "nor a duration: " + v.subtitle);
}

void CheckMappedRows() {
    const auto chunks = [](arrow::ArrayVector parts) { return std::make_shared<arrow::ChunkedArray>(std::move(parts)); };
    const auto labels = arrow::Table::Make(
        arrow::schema({arrow::field("truth", arrow::utf8()), arrow::field("prediction", arrow::utf8()),
                       arrow::field("score", arrow::float64())}),
        {chunks({TextArray({"B", ""}), TextArray({"A", "B"})}), chunks({TextArray({"B", "A", "B", "A"})}),
         chunks({NumberArray({0.25}), NumberArray({}), NumberArray({0.5, NAN, 0.75})})});
    PredictionColumns c;
    c.truth = "truth";
    c.predicted = "prediction";
    c.dataset = "sample";
    c.scores = {"score"};
    c.positive = "A";
    TestingMetrics m;
    int64_t skipped = 0;
    std::string error;
    Check(MetricsFromColumns(*labels, c, m, skipped, error), "binary scores with skipped labels");
    Check(skipped == 2 && m.row_ids == std::vector<int64_t>({0, 3}) && m.source_dataset == c.dataset &&
              m.class_probabilities == std::vector<float>({0.25f, 0.75f, 0.75f, 0.25f}) &&
              m.confidences == std::vector<float>({0.75f, 0.75f}),
          "reversed positive class and score cursor stay aligned across missing labels, NaN and empty chunks");

    // A label is data. An embedded newline cannot create an extra class.
    const auto multiline = arrow::Table::Make(
        arrow::schema({arrow::field("truth", arrow::utf8()), arrow::field("prediction", arrow::utf8())}),
        {TextArray({"A\nB", "C", "C"}), TextArray({"A\nB", "C", "A\nB"})});
    auto plain = c;
    plain.scores.clear();
    plain.positive.clear();
    Check(MetricsFromColumns(*multiline, plain, m, skipped, error) && skipped == 0 &&
              m.per_class_metrics.size() == 2 && ClassName(m, 0) == "A\nB" && ClassName(m, 1) == "C" &&
              m.correct_predictions == 2 && m.total_samples == 3 && m.is_complete &&
              m.row_ids == std::vector<int64_t>({0, 1, 2}) && m.class_probabilities.empty() &&
              m.confidences == std::vector<float>({1, 1, 1}), "mapped labels stay intact without scores");

    arrow::Int64Builder truth;
    arrow::UInt64Builder predicted;
    Check(truth.AppendValues({-9007199254740993LL, 9007199254740992LL, 9007199254740993LL}).ok() &&
              predicted.AppendValues({9007199254740993ULL, 9007199254740992ULL, 18446744073709551615ULL}).ok(),
          "build integer labels");
    const auto ids = arrow::Table::Make(
        arrow::schema({arrow::field("truth", arrow::int64()), arrow::field("prediction", arrow::uint64())}),
        {truth.Finish().ValueOrDie(), predicted.Finish().ValueOrDie()});
    c.scores.clear();
    c.positive.clear();
    Check(MetricsFromColumns(*ids, c, m, skipped, error) && skipped == 0 &&
              m.ground_truth == std::vector<int>({0, 1, 2}) && m.predictions == std::vector<int>({2, 1, 3}) &&
              ClassName(m, 2) == "9007199254740993" && ClassName(m, 3) == "18446744073709551615",
          "signed and unsigned labels retain integer identity and numeric order");

    arrow::UInt64Builder adjacent;
    for (uint64_t i = 0; i < 21; ++i)
        Check(adjacent.Append(9007199254740992ULL + i).ok(), "build adjacent IDs past double precision");
    const auto exact = adjacent.Finish().ValueOrDie();
    const auto guess_table = arrow::Table::Make(
        arrow::schema({arrow::field("actual", arrow::uint64()), arrow::field("prediction", arrow::uint64())}),
        arrow::ArrayVector{exact, exact});
    Check(!GuessPredictionColumns(*guess_table->Slice(0, 20)).numbers && GuessPredictionColumns(*guess_table).numbers,
          "infer the 21st distinct UInt64 target without rounding away neighboring IDs");

    const auto numbers = arrow::Table::Make(
        arrow::schema({arrow::field("truth", arrow::float64()), arrow::field("prediction", arrow::float64())}),
        {chunks({NumberArray({16777216, NAN, 1}), NumberArray({3})}),
         chunks({NumberArray({16777217}), NumberArray({}), NumberArray({1, INFINITY, 5})})});
    c.numbers = true;
    Check(MetricsFromColumns(*numbers, c, m, skipped, error) && skipped == 2 && m.is_complete &&
              m.source_dataset == c.dataset && m.row_ids == std::vector<int64_t>({0, 3}) &&
              m.total_samples == 2 && m.total_target_values == 2 && m.regression_width == 1 &&
              m.regression_predictions == std::vector<float>({16777216.0f, 5.0f}) &&
              m.test_mae == 1.0f && Near(m.test_rmse, std::sqrt(2.0), 1e-6) && std::isnan(m.test_loss),
          "mapped values round to float before reduction and keep original row numbers");
    Check(!MetricsFromColumns(*numbers->Slice(1, 2), c, m, skipped, error) && skipped == 2 &&
              error == "no row has both a true and a predicted value" && m.row_ids.empty() && !m.is_complete,
          "all missing regression rows return a diagnostic without stale results");
}

void CheckSorting() {
    const View v = BuildView(SentimentRun(true), nullptr);
    const auto by_f1 = SortClasses(v.classes, ClassSort::F1, false, "");
    Check(by_f1.front().name == "Normal" && by_f1[1].name == "Suicidal", "sorted by F1, highest first");
    const auto by_support = SortClasses(v.classes, ClassSort::Support, true, "");
    Check(by_support.front().name == "Personality disorder", "sorted by support, smallest first");
    const auto filtered = SortClasses(v.classes, ClassSort::Name, true, "DIS");
    Check(filtered.size() == 1 && filtered[0].name == "Personality disorder", "filter ignores case");
}

void CheckComparison() {
    TestingMetrics before = SentimentRun(true);
    before.test_accuracy = 0.55f;
    before.partial = true;
    const View v = BuildView(SentimentRun(true), &before);
    Check(v.comparison.size() == 8 && v.comparison[1].metric == "Accuracy" && v.comparison[1].previous == "55.00%" &&
              v.comparison[1].latest == "61.04%" && v.comparison[1].change == "+6.04 points" &&
              v.comparison[1].change_tone == Tone::Ok,
          "accuracy compared");
    Check(v.comparison_note == "The previous run was a quick test (first batches only).", "quick-test note");
    TestingMetrics regression;
    regression.is_complete = true;
    regression.regression_mode = true;
    const auto mixed = CompareRuns(before, regression);
    Check(mixed.rows.empty() && !mixed.note.empty(), "do not compare a previous classifier's default MAE to regression");
    Check(BuildView(before, &regression).comparison.empty(), "do not compare regression to classifier accuracy");
    TestingMetrics failed;
    failed.status_message = "Model has no layers";
    Check(IsFailedRun(failed) && BuildView(SentimentRun(true), &failed).comparison.empty(),
          "a failed run is never compared against");
}

void CheckExports() {
    const TestingMetrics m = SentimentRun(true);
    const auto dir = std::filesystem::temp_directory_path() / "cyxwiz_test_results_export";
    std::filesystem::create_directories(dir);
    std::string error;
    Check(WriteTestResultsCsv(m, (dir / "r.csv").string(), &error), "csv: " + error);
    std::stringstream csv;
    {
        std::ifstream csv_in(dir / "r.csv");
        csv << csv_in.rdbuf();
    }
    Check(Contains(csv.str(), "Normal,0.86") && Contains(csv.str(), "Found (TP),False alarms (FP),Missed (FN)") &&
              Contains(csv.str(), ",Anxiety,Normal,Depression") && Contains(csv.str(), "0,Normal,Anxiety,no,0.93"),
          "csv has names, found / false alarms / missed, matrix and predictions");
    Check(WriteTestResultsJson(m, (dir / "r.json").string(), &error), "json: " + error);
    nlohmann::json j;
    {
        std::ifstream json_in(dir / "r.json");
        j = nlohmann::json::parse(json_in);
    }
    Check(j["objective"] == "classification" && j["quick_test"] == false && j["predictions"].size() == 4 &&
              j["confusion_matrix"]["class_names"][2] == "Depression" &&
              j["per_class_metrics"][1]["class_name"] == "Normal",
          "json has the shown run");
    Check(!WriteTestResultsCsv(m, (dir / "missing" / "r.csv").string(), &error) && !error.empty(),
          "a path that cannot be written says why");

    // With the rows of the tested table (TOFIX157): each prediction names its
    // dataset row (1-based); a regression writes its rows.
    TestingMetrics rows = SentimentRun(true);
    rows.row_ids = {106, (std::numeric_limits<int64_t>::max)(), 410, 6};
    rows.source_dataset = "blobs";
    Check(WriteTestResultsCsv(rows, (dir / "rows.csv").string(), &error), "csv with rows: " + error);
    std::stringstream rows_csv;
    {
        std::ifstream in(dir / "rows.csv");
        rows_csv << in.rdbuf();
    }
    Check(Contains(rows_csv.str(), "Tested table,blobs") && Contains(rows_csv.str(), "Index,Dataset row,Predicted") &&
              Contains(rows_csv.str(), "0,107,Normal,Anxiety,no,0.93") &&
              Contains(rows_csv.str(), "1,9223372036854775808,"),
          "csv predictions carry the dataset row");
    Check(WriteTestResultsJson(rows, (dir / "rows.json").string(), &error), "json with rows: " + error);
    {
        std::ifstream in(dir / "rows.json");
        const auto rj = nlohmann::json::parse(in);
        Check(rj["tested_table"] == "blobs" && rj["predictions"][3]["dataset_row"] == 7 &&
                  rj["predictions"][1]["dataset_row"] == 9223372036854775808ULL,
              "json predictions carry the dataset row without signed overflow");
    }
    TestingMetrics regression;
    regression.is_complete = true;
    regression.regression_mode = true;
    regression.regression_width = 1;
    regression.regression_truth = {1.0f, 2.0f};
    regression.regression_predictions = {1.5f, 1.0f};
    regression.row_ids = {4, 9};
    Check(WriteTestResultsCsv(regression, (dir / "reg.csv").string(), &error), "regression csv: " + error);
    std::stringstream reg_csv;
    {
        std::ifstream in(dir / "reg.csv");
        reg_csv << in.rdbuf();
    }
    Check(Contains(reg_csv.str(), "Index,Dataset row,True,Predicted,Error") && Contains(reg_csv.str(), "1,10,2,1,-1"),
          "regression csv rows");

    const float high = (std::numeric_limits<float>::max)();
    regression.regression_truth = {-high};
    regression.regression_predictions = {high};
    regression.row_ids = {0};
    const auto csv_path = (dir / "reg.csv").string();
    const auto json_path = (dir / "reg.json").string();
    Check(WriteTestResultsCsv(regression, csv_path, &error), "large finite regression residual");
    {
        std::ifstream in(csv_path);
        std::string line, row;
        while (std::getline(in, line)) if (line.rfind("0,1,", 0) == 0) row = line;
        Check(!row.empty() && std::stod(row.substr(row.rfind(',') + 1)) == 2.0 * high,
              "CSV subtracts in double when two finite Float32 values differ by more than FLT_MAX");
    }
    regression.regression_width = 2;
    regression.regression_truth = {1, 2, 3, 4};
    regression.regression_predictions = {2, 1, std::numeric_limits<float>::quiet_NaN(), 4};
    regression.row_ids = {(std::numeric_limits<int64_t>::max)(), -1};
    Check(WriteTestResultsJson(regression, json_path, &error), "multi-target regression JSON");
    {
        std::ifstream in(json_path);
        const auto json = nlohmann::json::parse(in);
        const auto& data = json.at("rows");
        Check(data.size() == 2 && data[0]["dataset_row"] == 9223372036854775808ULL &&
                  data[0]["true"] == nlohmann::json::array({1, 2}) && data[0]["predicted"] == nlohmann::json::array({2, 1}) &&
                  data[1]["true"] == nlohmann::json::array({3, 4}) && data[1]["predicted"][0].is_null() &&
                  data[1]["predicted"][1] == 4 && !data[1].contains("dataset_row"),
              "JSON keeps row and target order without wrapping a missing dataset ID");
    }
    regression.regression_truth.pop_back();
    regression.regression_predictions.pop_back();
    regression.row_ids = {0};
    Check(RowPredictionRows(regression, RowPrediction::Value) == 0 &&
              !RowPredictionsProblem(regression, RowPrediction::Value).empty() &&
              RowPredictionsCsv(regression, RowPrediction::Value, "row", {"1"}).empty(),
          "a partial final row must not be truncated in a prediction export");
    Check(!WriteTestResultsCsv(regression, csv_path, &error) && !error.empty() &&
              !WriteTestResultsJson(regression, json_path, &error) && !error.empty(),
          "a partial final row is refused by both report formats");
    regression.regression_truth.pop_back();
    Check(!WriteTestResultsCsv(regression, csv_path, &error) && !WriteTestResultsJson(regression, json_path, &error),
          "truth and prediction lengths must match");
    std::filesystem::remove_all(dir);
}

std::string Slurp(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    std::stringstream text;
    text << in.rdbuf();
    return text.str();
}

// One "<id>,prediction" line per test row, for any model.
void CheckRowPredictions() {
    // A time-to-event model: the risk, in the C-index's row order.
    TestingMetrics tte;
    tte.is_complete = true;
    tte.time_to_event_mode = true;
    tte.risks = {0.5, -1.25, 2.0, 0.1};
    tte.row_ids = {4, 0, 9, 2};
    tte.measure = std::make_shared<const RunMeasure>(CIndexMeasure());
    tte.test_measure.value = 0.75;
    tte.test_measure.text = "0.750";
    const std::vector<std::string> ids = {"r0005", "r0001", "r0010", "r0003"};
    Check(RowPredictionChoices(tte) == std::vector<RowPrediction>({RowPrediction::Value}) &&
              std::string(RowPredictionLabel(tte, RowPrediction::Value)) == "Risk",
          "time to event: the risk is the one choice");
    Check(RowPredictionsProblem(tte, RowPrediction::Value).empty() && RowPredictionRows(tte, RowPrediction::Value) == 4,
          "time to event: four rows to write");
    Check(RowPredictionsCsv(tte, RowPrediction::Value, "id", ids) == "id,prediction\nr0005,0.5\nr0001,-1.25\nr0010,2\nr0003,0.1\n",
          "time to event: id,prediction with the risk: " + RowPredictionsCsv(tte, RowPrediction::Value, "id", ids));
    Check(RowPredictionsCsv(tte, RowPrediction::Value, "id", ids, 2) == "id,prediction\nr0005,0.5\nr0001,-1.25\n",
          "the preview keeps the first lines");
    Check(RowPredictionsCsv(tte, RowPrediction::Value, "id", {"a", "b"}).empty(), "an ID per row, or nothing");
    {
        // The risk is a 32-bit number: its shortest float text, not the double's.
        TestingMetrics noisy = tte;
        noisy.risks = {static_cast<double>(0.29340887f), 0.5, 2.0, 0.1};
        Check(RowPredictionsCsv(noisy, RowPrediction::Value, "id", ids, 1) == "id,prediction\nr0005,0.29340887\n",
              "a float risk as float text: " + RowPredictionsCsv(noisy, RowPrediction::Value, "id", ids, 1));
    }
    Check(RowPredictionsCsv(tte, RowPrediction::Value, "row", {"5", "1"}, 2) == "row,prediction\n5,0.5\n1,-1.25\n" &&
              RowPredictionsCsv(tte, RowPrediction::Value, "row", {"5"}, 2).empty(),
          "a preview needs only its shown rows' IDs");
    Check(!RowPredictionsProblem(tte, RowPrediction::Class).empty(), "a time-to-event model has no class");
    const auto dir = std::filesystem::temp_directory_path() / "cyxwiz_row_predictions";
    std::filesystem::create_directories(dir);
    std::string error;
    Check(WriteRowPredictionsCsv(tte, RowPrediction::Value, "id", ids, (dir / "p.csv").string(), &error) &&
              Slurp(dir / "p.csv") == RowPredictionsCsv(tte, RowPrediction::Value, "id", ids),
          "the file is the text: " + error);
    Check(!WriteRowPredictionsCsv(tte, RowPrediction::Value, "id", {"a"}, (dir / "q.csv").string(), &error) &&
              Contains(error, "1 values for 4 test rows"),
          "too few IDs are refused in words: " + error);
    TestingMetrics no_rows = tte;
    no_rows.row_ids.clear();
    Check(Contains(RowPredictionsProblem(no_rows, RowPrediction::Value), "table row"), "rows not known: no ID");
    TestingMetrics not_kept = tte;
    not_kept.risks.clear();
    not_kept.row_ids.clear();
    Check(Contains(RowPredictionsProblem(not_kept, RowPrediction::Value), "test again"), "risks not kept: test again");
    // The full results export names the objective, the C-index and each risk.
    Check(WriteTestResultsCsv(tte, (dir / "tte.csv").string(), &error), "time-to-event csv: " + error);
    const std::string tte_csv = Slurp(dir / "tte.csv");
    Check(Contains(tte_csv, "Objective,time_to_event") && Contains(tte_csv, "C-index,0.75") &&
              Contains(tte_csv, "Index,Dataset row,Risk") && Contains(tte_csv, "1,1,-1.25") && !Contains(tte_csv, "Accuracy"),
          "time-to-event results csv: objective, C-index and risks, no accuracy");
    Check(WriteTestResultsJson(tte, (dir / "tte.json").string(), &error), "time-to-event json: " + error);
    {
        std::ifstream in(dir / "tte.json");
        const auto j = nlohmann::json::parse(in);
        Check(j["objective"] == "time_to_event" && j["rows"].size() == 4 && j["rows"][2]["risk"] == 2.0 &&
                  j["rows"][2]["dataset_row"] == 10 && !j.contains("accuracy"),
              "time-to-event results json");
        TestingMetrics noisy = tte;
        noisy.risks[0] = static_cast<double>(0.29340887f);
        Check(WriteTestResultsCsv(noisy, (dir / "noisy.csv").string(), &error) &&
                  WriteTestResultsJson(noisy, (dir / "noisy.json").string(), &error),
              "float risks export: " + error);
        Check(Contains(Slurp(dir / "noisy.csv"), "0,5,0.29340887\n") && Contains(Slurp(dir / "noisy.json"), "0.29340887") &&
                  !Contains(Slurp(dir / "noisy.json"), "0.2934088706970215"),
              "results csv and json write a float risk as float text");
    }

    // A regression: the value; several targets, one column each.
    TestingMetrics regression;
    regression.is_complete = true;
    regression.regression_mode = true;
    regression.regression_width = 1;
    regression.regression_truth = {1.0f, 2.0f};
    regression.regression_predictions = {1.5f, 0.25f};
    regression.row_ids = {7, 3};
    Check(RowPredictionsCsv(regression, RowPrediction::Value, "key", {"7", "3"}) == "key,prediction\n7,1.5\n3,0.25\n",
          "regression: the value");
    regression.regression_width = 2;
    regression.regression_truth = {1.0f, 2.0f, 3.0f, 4.0f};
    regression.regression_predictions = {1.5f, 2.5f, 3.5f, 4.5f};
    Check(RowPredictionsCsv(regression, RowPrediction::Value, "key", {"7", "3"}) ==
              "key,prediction_1,prediction_2\n7,1.5,2.5\n3,3.5,4.5\n",
          "regression with two targets: a column each");

    const auto path = dir / "finite_predictions.csv";
    const std::vector<std::string> keys{"7", "3"};
    Check(WriteRowPredictionsCsv(regression, RowPrediction::Value, "key", keys, path.string(), &error),
          "write valid regression predictions before a rejected export");
    const std::string original = Slurp(path);
    for (float invalid : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(),
                          -std::numeric_limits<float>::infinity()}) {
        regression.regression_predictions.back() = invalid;
        Check(RowPredictionsCsv(regression, RowPrediction::Value, "key", keys, 1) ==
                  "key,prediction_1,prediction_2\n7,1.5,2.5\n" &&
                  RowPredictionsCsv(regression, RowPrediction::Value, "key", keys).empty(),
              "a preview reads only the requested rows and a complete CSV requires finite predictions");
        Check(!WriteRowPredictionsCsv(regression, RowPrediction::Value, "key", keys, path.string(), &error) &&
                  Contains(error, "test row 2, target 2 is not finite") && Slurp(path) == original,
              "identify the invalid target without overwriting the previous predictions");
    }

    // A classifier: the class by name (by number without names), or the probabilities.
    TestingMetrics classes = SentimentRun(true);
    classes.row_ids = {0, 1, 2, 3};
    const std::vector<std::string> four = {"a", "b", "c", "d,e"};
    Check(RowPredictionChoices(classes) == std::vector<RowPrediction>({RowPrediction::Class, RowPrediction::Probability}),
          "classifier: class or probability");
    Check(RowPredictionsCsv(classes, RowPrediction::Class, "id", four) ==
              "id,prediction\na,Normal\nb,Depression\nc,Anxiety\n\"d,e\",Normal\n",
          "classifier: the class name, IDs quoted when needed: " + RowPredictionsCsv(classes, RowPrediction::Class, "id", four));
    TestingMetrics unnamed = SentimentRun(false);
    unnamed.row_ids = {0, 1, 2, 3};
    Check(RowPredictionsCsv(unnamed, RowPrediction::Class, "id", four).find("\na,1\n") != std::string::npos,
          "classifier without names: the class number, not 'Class 1'");
    Check(Contains(RowPredictionsProblem(classes, RowPrediction::Probability), "probabilities"),
          "probabilities not kept: said so");
    TestingMetrics binary;
    binary.is_complete = true;
    binary.predictions = {1, 0};
    binary.ground_truth = {1, 1};
    binary.probability_classes = 2;
    binary.class_probabilities = {0.25f, 0.75f, 0.875f, 0.125f};
    binary.row_ids = {10, 11};
    Check(RowPredictionsCsv(binary, RowPrediction::Probability, "id", {"x", "y"}) == "id,prediction\nx,0.75\ny,0.125\n",
          "two classes: P(class 1)");
    binary.probability_classes = 4;
    binary.class_probabilities = {0.25f, 0.25f, 0.25f, 0.25f, 0.5f, 0.5f, 0.0f, 0.0f};
    Check(RowPredictionsCsv(binary, RowPrediction::Probability, "id", {"x", "y"}) ==
              "id,0,1,2,3\nx,0.25,0.25,0.25,0.25\ny,0.5,0.5,0,0\n",
          "more classes: one column per class");

    // A graph that reads several inputs keeps no per-row results, but a
    // time-to-event model's risks come from its C-index pass: still exported.
    {
        TestingMetrics several = tte;
        several.rows_note = kTestRowsNotKept;
        Check(RowPredictionsProblem(several, RowPrediction::Value).empty(), "time to event with several inputs: exported");
        TestingMetrics regression_several;
        regression_several.is_complete = true;
        regression_several.regression_mode = true;
        regression_several.regression_width = 1;
        regression_several.regression_predictions = {1.0f};
        regression_several.row_ids = {0};
        regression_several.rows_note = kTestRowsNotKept;
        Check(RowPredictionsProblem(regression_several, RowPrediction::Value) == kTestRowsNotKept,
              "a regression with several inputs: refused with the note");
    }

    // A missing ID is counted and refused: its line could not be matched.
    {
        const std::vector<std::string> gappy = {"r0005", "", "r0010", ""};
        Check(MissingRowIds(gappy) == 2 && MissingRowIds(ids) == 0, "missing IDs counted");
        Check(MissingRowIdsText(2, "id") == MissingRowIdsProblem(gappy, "id") && MissingRowIdsText(0, "id").empty(),
              "the refusal from a count kept with the read IDs");
        Check(Contains(MissingRowIdsProblem(gappy, "id"), "2 test rows have no value in 'id'") &&
                  MissingRowIdsProblem(ids, "id").empty(),
              "missing IDs in words: " + MissingRowIdsProblem(gappy, "id"));
        Check(!WriteRowPredictionsCsv(tte, RowPrediction::Value, "id", gappy, (dir / "gappy.csv").string(), &error) &&
                  Contains(error, "no value in 'id'") && !std::filesystem::exists(dir / "gappy.csv"),
              "an export with missing IDs is refused: " + error);
    }

    // The ID column to start with: the ID role, else a name like an ID.
    const std::vector<std::string> columns = {"x1", "row_key", "customer_id", "id"};
    Check(DefaultRowIdColumn(columns, {}) == "customer_id", "a name ending in _id");
    Check(DefaultRowIdColumn(columns, {{"row_key", ColumnRole::Id}}) == "row_key", "the ID role first");
    Check(DefaultRowIdColumn({"x1", "x2"}, {}).empty(), "none: the dataset row");
    // The one picked for an earlier test stays for that table, while it has the
    // column; another table with the same columns starts on its own.
    const std::map<std::string, std::string> picked = {{"customers", "id"}, {"orders", ""}};
    Check(DefaultRowIdColumn(columns, {{"row_key", ColumnRole::Id}}, "customers", picked) == "id",
          "the picked column stays for the table's next test");
    Check(DefaultRowIdColumn(columns, {}, "orders", picked).empty(), "the dataset row, picked, stays too");
    Check(DefaultRowIdColumn(columns, {}, "visits", picked) == "customer_id", "another table starts on its own ID column");
    Check(DefaultRowIdColumn({"x1", "customer_id"}, {}, "customers", picked) == "customer_id",
          "the table without the picked column starts on its own");
    // Not loaded, it has no column; the pick is back with its columns.
    Check(DefaultRowIdColumn({}, {}, "customers", picked).empty() && DefaultRowIdColumn(columns, {}, "customers", picked) == "id",
          "a table that is loaded again keeps its picked column");

    // IDs read from the table as text.
    studio::GatheredColumn numbers;
    numbers.numeric = true;
    numbers.numbers = {1042.0, 1.5, 0.0, -7.0};
    numbers.valid = {1, 1, 0, 1};
    Check(studio::GatheredTexts(numbers) == std::vector<std::string>({"1042", "1.5", "", "-7"}), "numeric IDs as text");
    studio::GatheredColumn labels;
    labels.labels = {"r1", "r2"};
    labels.valid = {1, 1};
    Check(studio::GatheredTexts(labels) == std::vector<std::string>({"r1", "r2"}), "text IDs as they are");
    std::filesystem::remove_all(dir);
}

// Export Model: the formats of this build, the default file and its renaming.
void CheckExportModel() {
    using namespace cyxwiz::model_export;
    const auto without_onnx = AvailableFormats(false);
    Check(without_onnx.size() == 2 && without_onnx[0].format == cyxwiz::ModelFormat::CyxModel &&
              without_onnx[1].format == cyxwiz::ModelFormat::Safetensors,
          "without the ONNX exporter: package and safetensors");
    Check(AvailableFormats(true).size() == 3 && !IsAvailable(cyxwiz::ModelFormat::GGUF, true),
          "ONNX when built; GGUF never offered");
    Check(UnavailableReason(cyxwiz::ModelFormat::ONNX, false, true).find("build") != std::string::npos &&
              UnavailableReason(cyxwiz::ModelFormat::ONNX, true, false).find("prediction") != std::string::npos &&
              UnavailableReason(cyxwiz::ModelFormat::ONNX, true, true).empty(),
          "an unavailable ONNX request explains the build or model constraint");
    Check(!IsAvailable(cyxwiz::ModelFormat::ONNX, true, false) &&
              IsAvailable(cyxwiz::ModelFormat::Safetensors, true, false),
          "weights remain available independently of ONNX eligibility");
    const std::string path = DefaultPath("D:/tmp/project", "D:/tmp/project/cyxgraph/sentiment_lstm.cyxgraph",
                                         cyxwiz::ModelFormat::CyxModel);
    Check(path == (std::filesystem::path("D:/tmp/project") / "exports" / "sentiment_lstm.cyxmodel").string(),
          "default file in the project's exports folder: " + path);
    Check(DefaultPath("", "x.cyxgraph", cyxwiz::ModelFormat::CyxModel).empty(), "no project: no default file");
    Check(std::filesystem::path(WithExtension(path, cyxwiz::ModelFormat::Safetensors)).filename() ==
              "sentiment_lstm.safetensors",
          "switching format renames the extension");
    Check(DefaultName("", "D:/p/cyxgraph/sentiment_lstm.cyxgraph") == "sentiment_lstm" &&
              DefaultName("trained name", "x.cyxgraph") == "trained name",
          "the name: the trained one, else the graph's");
    cyxwiz::ExportResult result;
    result.output_path = "D:/x.cyxmodel";
    result.file_size_bytes = 2 * 1024 * 1024;
    result.num_parameters = 519719;
    result.num_layers = 6;
    result.export_time_ms = 120;
    const auto rows = ResultRows(result);
    Check(rows.size() == 4 && rows[1].second == "2.00 MB" && rows[2].second == "519,719 in 6 layers",
          "result rows");

    // Metadata-only examples. Adjacent counts beyond 2^53 must remain
    // distinguishable even when a debugger trace is saved and reopened.
    cyxwiz::ProbeResult probe;
    probe.valid = true;
    probe.format = cyxwiz::ModelFormat::CyxModel;
    probe.num_layers = result.num_layers = 1;
    const std::pair<uint64_t, std::string> counts[] = {
        {0, "0"}, {2147483648ULL, "2,147,483,648"},
        {9007199254740992ULL, "9,007,199,254,740,992"}, {9007199254740993ULL, "9,007,199,254,740,993"},
        {(std::numeric_limits<uint64_t>::max)(), "18,446,744,073,709,551,615"}};
    for (const auto& [count, text] : counts) {
        result.num_parameters = probe.num_parameters = count;
        const auto exported = ResultRows(result);
        const auto opened = model_open::BuildView(probe);
        const auto trace = nlohmann::json::parse(nlohmann::json{{"observed_parameter_count", count}}.dump());
        Check(exported.at(2).second == text + " in 1 layer" && opened.rows.at(1).second == exported.at(2).second &&
                  ArtifactParameterCount(trace, "observed_parameter_count") == text,
              "export, open and debugger preserve " + text + " parameters");
    }
    const nlohmann::json invalid = {{"fraction", 1.5}, {"negative", -1}, {"string", "3"}};
    for (const char* key : {"missing", "fraction", "negative", "string"})
        Check(ArtifactParameterCount(invalid, key) == "unavailable", "bad trace counts stay unavailable");
}


// Open Model File: the exported sentiment package, a weights-only file and an
// unreadable file.
void CheckOpenModel() {
    cyxwiz::ProbeResult probe;
    probe.valid = true;
    probe.format = cyxwiz::ModelFormat::CyxModel;
    probe.format_version = "CYXW v3";
    probe.model_name = "sentiment_analysis_lstm_word_vectors";
    probe.num_parameters = 519719;
    probe.num_layers = 6;
    probe.file_size = 2174719;
    probe.epochs_trained = 1;
    probe.final_accuracy = 0.6104f;
    probe.has_graph = true;
    probe.has_training_history = true;
    probe.has_optimizer_state = true;
    probe.layer_names = {"embedding.weight", "dense.bias"};
    probe.layer_shapes["embedding.weight"] = {5000, 100};
    const model_open::View v = model_open::BuildView(probe);
    Check(v.readable && v.format_line == "CyxWiz package (CYXW v3)", "format line: " + v.format_line);
    Check(v.rows.size() == 5 && v.rows[1].second == "519,719 in 6 layers" &&
              v.rows[2].second == "1 epoch, accuracy 61.04%" &&
              v.rows[3].second == "graph, weights, training history and optimizer state" &&
              v.rows[4].second == "2.07 MB",
          "rows: name, parameters, trained, contains, size");
    Check(v.layers == "embedding.weight [5000, 100], dense.bias", "layers: " + v.layers);
    Check(v.can_open_graph && Contains(v.note, "without its weights"), "a package opens its graph");
    Check(model_open::LayersLine(probe, 1) == "embedding.weight [5000, 100], and 1 more", "layers are capped");

    cyxwiz::ProbeResult weights;
    weights.valid = true;
    weights.format = cyxwiz::ModelFormat::Safetensors;
    weights.format_version = "safetensors";
    const model_open::View w = model_open::BuildView(weights);
    Check(w.format_line == "Weights only (safetensors)" && w.rows[0].second == "Not named" && !w.can_open_graph &&
              w.open_disabled_reason == "This file has no graph",
          "weights only: nothing to open");

    cyxwiz::ProbeResult bad;
    bad.error_message = "Not a model file";
    const model_open::View b = model_open::BuildView(bad);
    Check(!b.readable && b.error == "Not a model file" && !b.can_open_graph, "an unreadable file says why");

    // A trained PPO policy (TOFIX195 S5)
    cyxwiz::ProbeResult policy;
    policy.valid = true;
    policy.format = cyxwiz::ModelFormat::CyxModel;
    policy.format_version = "CYXW v3";
    policy.model_name = "ppo_cartpole";
    policy.num_parameters = 9283;
    policy.num_layers = 6;
    policy.file_size = 120000;
    policy.has_graph = true;
    policy.has_optimizer_state = true;
    policy.has_rl_policy = true;
    policy.custom_metadata["rl_environment"] = "CartPole-v1";
    policy.custom_metadata["rl_steps"] = "88320";
    policy.custom_metadata["rl_mean_return"] = "475.1";
    policy.epochs_trained = 0;  // the package's supervised fields are empty for a policy
    const model_open::View p = model_open::BuildView(policy);
    bool policy_row = false;
    for (const auto& [k, value] : p.rows) policy_row = policy_row || (k == "Policy" && value == "PPO on CartPole-v1");
    Check(p.can_play_policy && p.can_open_graph && policy_row && Contains(p.note, "Play policy loads it"),
          "an RL policy offers Play policy and names its environment");
    bool contains = false;
    for (const auto& [k, value] : p.rows)
        contains = contains || (k == "Contains" && value == "graph, weights, optimizer state and RL policy settings");
    Check(contains, "it says it holds the RL policy settings");
    bool trained = false;
    for (const auto& [k, value] : p.rows)
        trained = trained || (k == "Trained" && value == "88,320 environment steps, mean return 475.1");
    Check(trained, "a policy's training is in environment steps, not epochs");
    // A SAC policy names its learner (TOFIX216 S4)
    cyxwiz::ProbeResult sac_policy = policy;
    sac_policy.custom_metadata["rl_algorithm"] = "SAC";
    sac_policy.custom_metadata["rl_environment"] = "HalfCheetah-v5";
    const model_open::View s = model_open::BuildView(sac_policy);
    bool sac_row = false;
    for (const auto& [k, value] : s.rows) sac_row = sac_row || (k == "Policy" && value == "SAC on HalfCheetah-v5");
    Check(s.can_play_policy && sac_row && Contains(s.note, "A trained SAC policy"),
          "a SAC policy is named as SAC's");
    Check(!v.can_play_policy, "a supervised model has no Play policy");
}

}  // namespace

// Results > Test > Errors (TOFIX129 D11): mistakes by pair and the sentence.
void CheckErrors() {
    TestingMetrics m = SentimentRun(true);
    m.predictions = {1, 2, 0, 1, 2, 2, 3};
    m.ground_truth = {0, 0, 0, 1, 0, 0, 2};
    m.confidences = {0.93f, 0.38f, 0.34f, 0.9f, 0.7f, 0.6f, 0.99f};
    const auto pairs = MistakePairs(m);
    Check(pairs.size() == 3 && pairs[0].truth == 0 && pairs[0].predicted == 2 && pairs[0].count == 3 &&
              pairs[1].count == 1 && pairs[2].count == 1,
          "mistake pairs, the commonest first");
    const View v = BuildView(m, nullptr);
    Check(ErrorsHeadline(m, v) == "5 of the 7 test rows are wrong (28.57 % right). The commonest mistake is an Anxiety read "
                                  "as Depression (3 rows). Most confident first: these are the ones the model is sure of "
                                  "and wrong about.",
          "errors headline: " + ErrorsHeadline(m, v));
    m.predictions = m.ground_truth;
    Check(ErrorsHeadline(m, BuildView(m, nullptr)) == "None of the 7 test rows is wrong.", "no mistakes");
    Check(WithArticle("7") == "a 7" && WithArticle("8") == "an 8" && WithArticle("11") == "an 11" &&
              WithArticle("18") == "an 18" && WithArticle("110") == "a 110" && WithArticle("Anxiety") == "an Anxiety" &&
              WithArticle("cat") == "a cat" && WithArticle("one") == "a one" && WithArticle("unit") == "a unit",
          "a / an before a class name");
}

int main() {
    CheckTimeToEvent();
    CheckErrors();
    CheckExportModel();
    CheckOpenModel();
    CheckOverview();
    CheckSorting();
    CheckResultJobCompletion();
    CheckDeferredRegressionOrder();
    CheckRegressionRows();
    CheckSeveralLosses();
    CheckLargeCounts();
    CheckThresholds();
    CheckEstablishedThresholdCases();
    CheckTableAsTest();
    CheckMappedRows();
    CheckEvaluationTables();
    CheckComparison();
    CheckExports();
    CheckRowPredictions();
    std::cout << "test results presentation: overview, classes, sorting, regression rows, thresholds and tables against scikit-learn, evaluation tables, comparison, exports, export model, open "
                 "model. OK\n";
    return 0;
}
