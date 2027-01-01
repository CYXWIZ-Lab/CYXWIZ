#pragma once

// Results > Test (TOFIX129 B5, D4): the headline, figures, classes, confusion
// matrix, mistakes and the comparison with the run before, from a test's
// TestingMetrics. Pure data in and out (no ImGui), so the panel and its tests
// say the same words.

#include "class_words.h"
#include "pair_scores_chart.h"
#include "test_executor.h"

#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace cyxwiz::test_report {

enum class Tone { Ok, Warning, Error, Info, Neutral };

struct Chip {
    std::string text;
    Tone tone = Tone::Neutral;
};

struct Tile {
    std::string value;
    std::string label;
    std::string help{};  // hover text; empty: none
};

// A tile of the model's own measure (run_measure.h): its name above the value,
// the detail under it ("SI-SDR gain", "+8.2 dB", "mean of 1200 clips").
struct MeasureTile {
    std::string name;
    std::string value;
    std::string detail;
};

struct ClassRow {
    int index = 0;
    std::string name;
    float precision = 0.0f, recall = 0.0f, f1 = 0.0f;
    int64_t found = 0;          // true positives (64-bit counts, as TestingMetrics')
    int64_t false_alarms = 0;   // false positives
    int64_t support = 0;
    bool never_predicted = false;
};

enum class ClassSort { Name, Precision, Recall, F1, Found, FalseAlarms, Support };

struct MatrixView {
    std::vector<std::string> names;
    std::vector<std::vector<int64_t>> counts;   // [actual][predicted]
    std::vector<int64_t> row_totals;            // support of each actual class
    int64_t max_count = 0;
    std::string largest_confusion;          // "true Depression predicted as Suicidal (641)"
};

struct ComparisonRow {
    std::string metric;
    std::string previous, latest, change;
    Tone change_tone = Tone::Neutral;
};

// Retain the comparison without retaining the previous test's per-row data.
struct Comparison {
    std::vector<ComparisonRow> rows;
    std::string note;
};
Comparison CompareRuns(const TestingMetrics& previous, const TestingMetrics& latest);

struct View {
    std::string kind;              // "classification", "regression", "causal_lm", "metric_learning"; RunMeasure::task
    bool classification = false;   // the class tabs apply
    std::string headline;          // "Accuracy 61.04%", "MAE 0.1234", "Token accuracy 41.20%"
    Tone headline_tone = Tone::Neutral;
    // "The best validation checkpoint, epoch 26, on 36 test samples of
    // tiny_speech, 0.04 s"; without what is not known "5,311 test samples, 1.50 s"
    std::string subtitle;
    std::string note;              // quick test, 1-NN explanation
    Tone note_tone = Tone::Neutral;  // Warning: a part was tested, or a figure is missing
    std::vector<Chip> chips;
    std::shared_ptr<const RunMeasureTable> measure_table;  // the measure's figures that read best as a table; null: none
    std::vector<MeasureTile> measure_tiles;  // the model's own measure (without a table) and its other figures
    PairScoresChart pair_scores;             // Pair Metrics over every pair of the test rows
    std::vector<Tile> tiles;
    std::vector<std::pair<std::string, std::string>> facts;  // best / worst classes, pair and retrieval metrics, regression bias
    std::vector<ClassRow> classes;
    MatrixView matrix;
    size_t correct = 0;
    std::vector<int> mistakes;     // indices of misclassified test samples, most confident first
    std::vector<int> largest_errors;  // regression: every kept row, largest row error first (TestingMetrics::row_errors, else the mean |error|)
    std::vector<ComparisonRow> comparison;
    std::string comparison_note;
};

// The name of class `index`: the run's own name, else "Class N".
std::string ClassName(const TestingMetrics& m, int index);

// The rows a regression test kept the values of, `regression_width` each; 0 when
// it kept none (TestingMetrics::regression_note).
size_t RowsWithValues(const TestingMetrics& m);

View BuildView(const TestingMetrics& latest, const TestingMetrics* previous);

// Classes filtered by name (case-insensitive, empty = all) and sorted.
std::vector<ClassRow> SortClasses(std::vector<ClassRow> rows, ClassSort by, bool ascending,
                                  const std::string& filter);

// A failed test shows only its message; it never becomes the run Comparison
// compares against.
bool IsFailedRun(const TestingMetrics& m);

// Two classes, or one class against the rest (TOFIX129 D4): the figures at a
// threshold (the class is predicted when its score is at least the threshold),
// read off that class's ROC curve, which holds the true and false positives at
// every distinct score (TP = TPR x positives, FP = FPR x negatives). Moving the
// threshold does no new pass over the rows.
struct ThresholdFigures {
    bool ok = false;
    double threshold = 0.5;
    int tp = 0, fp = 0, tn = 0, fn = 0;
    double precision = 0.0, recall = 0.0, specificity = 0.0, f1 = 0.0, balanced_accuracy = 0.0, mcc = 0.0,
           accuracy = 0.0;
};
ThresholdFigures AtThreshold(const ROCCurveData& roc, int positives, int negatives, double threshold);
// The score with the highest F1 (the lowest such score on a tie, the
// classification fixtures' threshold contract); NaN when the curve has no
// point.
double BestF1Threshold(const ROCCurveData& roc, int positives, int negatives);

// Results > Test > Errors (TOFIX129 D11): the mistakes by (true, predicted)
// pair, the commonest first, and the sentence over them ("51 of the 2,000
// test rows are wrong (97.45 % right). The commonest mistake is a 7 read as
// 2 (7 rows).").
struct MistakePair {
    int truth = -1, predicted = -1;
    int count = 0;
};
std::vector<MistakePair> MistakePairs(const TestingMetrics& m);
std::string ErrorsHeadline(const TestingMetrics& m, const View& v);

}  // namespace cyxwiz::test_report
