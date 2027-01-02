// A test's classifier figures (TOFIX157): the confusion matrix and
// FinishClassifierMetrics, apart from TestExecutor so the pipeline executor
// (Test Evaluation node) and the views share them without the test runner.
#include "test_executor.h"
#include "one_vs_rest_curves.h"
#include "test_regression_rows.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace cyxwiz {

// ============================================================================
// ConfusionMatrix Implementation
// ============================================================================

void ConfusionMatrix::Resize(int n) {
    num_classes = n;
    matrix.clear();
    matrix.resize(n, std::vector<int64_t>(n, 0));
}

void ConfusionMatrix::Add(int actual, int predicted) {
    if (actual >= 0 && actual < num_classes && predicted >= 0 && predicted < num_classes) {
        matrix[actual][predicted]++;
    }
}

float ConfusionMatrix::GetAccuracy() const {
    if (num_classes == 0) return 0.0f;

    int64_t correct = 0;
    int64_t total = 0;
    for (int i = 0; i < num_classes; ++i) {
        for (int j = 0; j < num_classes; ++j) {
            total += matrix[i][j];
            if (i == j) correct += matrix[i][j];
        }
    }
    return total > 0 ? static_cast<float>(static_cast<double>(correct) / static_cast<double>(total)) : 0.0f;
}

int64_t ConfusionMatrix::GetTotal() const {
    int64_t total = 0;
    for (int i = 0; i < num_classes; ++i) {
        for (int j = 0; j < num_classes; ++j) {
            total += matrix[i][j];
        }
    }
    return total;
}

void FinishClassifierMetrics(TestingMetrics& m) {
    // Per class, from the confusion matrix [actual][predicted].
    const int num_classes = m.confusion_matrix.num_classes;
    m.per_class_metrics.resize(static_cast<size_t>(std::max(num_classes, 0)));
    for (int c = 0; c < num_classes; ++c) {
        ClassMetrics& cm = m.per_class_metrics[static_cast<size_t>(c)];
        const auto& matrix = m.confusion_matrix.matrix;
        cm.class_id = c;
        if (cm.class_name.empty()) {
            cm.class_name = static_cast<size_t>(c) < m.confusion_matrix.class_names.size()
                                ? m.confusion_matrix.class_names[static_cast<size_t>(c)]
                                : "Class " + std::to_string(c);
        }
        cm.true_positives = matrix[c][c];
        cm.false_positives = 0;  // column c without the diagonal
        cm.false_negatives = 0;  // row c without the diagonal
        cm.support = 0;          // row c: the actual samples of the class
        for (int i = 0; i < num_classes; ++i) {
            if (i != c) {
                cm.false_positives += matrix[i][c];
                cm.false_negatives += matrix[c][i];
            }
            cm.support += matrix[c][i];
        }
        const int64_t pred_positives = cm.true_positives + cm.false_positives;
        cm.precision = pred_positives > 0 ? static_cast<float>(static_cast<double>(cm.true_positives) /
                                                               static_cast<double>(pred_positives))
                                          : 0.0f;
        const int64_t actual_positives = cm.true_positives + cm.false_negatives;
        cm.recall = actual_positives > 0 ? static_cast<float>(static_cast<double>(cm.true_positives) /
                                                              static_cast<double>(actual_positives))
                                         : 0.0f;
        const float pr_sum = cm.precision + cm.recall;
        cm.f1_score = pr_sum > 0 ? 2.0f * cm.precision * cm.recall / pr_sum : 0.0f;
    }

    // Macro (unweighted mean over classes) and support-weighted averages.
    if (num_classes > 0) {
        float sum_precision = 0.0f, sum_recall = 0.0f, sum_f1 = 0.0f;
        double weighted_f1 = 0.0;
        int64_t total_support = 0;
        for (const auto& cm : m.per_class_metrics) {
            sum_precision += cm.precision;
            sum_recall += cm.recall;
            sum_f1 += cm.f1_score;
            weighted_f1 += static_cast<double>(cm.f1_score) * static_cast<double>(cm.support);
            total_support += cm.support;
        }
        m.macro_precision = sum_precision / num_classes;
        m.macro_recall = sum_recall / num_classes;
        m.macro_f1 = sum_f1 / num_classes;
        m.weighted_f1 = total_support > 0 ? static_cast<float>(weighted_f1 / static_cast<double>(total_support)) : 0.0f;
        m.test_accuracy = m.confusion_matrix.GetAccuracy();
    }

    // ROC / precision-recall from the kept class probabilities.
    if (m.metric_learning_mode || !m.curves_note.empty()) return;
    const size_t classes = static_cast<size_t>(std::max(m.probability_classes, 0));
    const size_t samples = m.ground_truth.size();
    if (classes < 2 || samples == 0 || m.class_probabilities.size() % classes != 0 ||
        m.class_probabilities.size() / classes != samples) {
        m.curves_note = "ROC / PR need class scores for every test sample";
        return;
    }
    if (classes == 2) {
        // Binary: the positive class's probability against truth == 1.
        std::vector<double> positive(samples);
        for (size_t i = 0; i < samples; ++i) positive[i] = m.class_probabilities[i * 2 + 1];
        m.roc = ModelEvaluation::ComputeROC(m.ground_truth, positive);
        m.pr = ModelEvaluation::ComputePRCurve(m.ground_truth, positive);
    } else {
        // One-vs-rest; a class the test set has no sample of is skipped, not fatal.
        std::vector<std::string> names;
        for (const auto& c : m.per_class_metrics) names.push_back(c.class_name);
        OneVsRestCurves curves = ComputeOneVsRestCurves(m.ground_truth, m.class_probabilities, classes, names);
        m.roc = std::move(curves.roc);
        m.pr = std::move(curves.pr);
        m.curves_note = std::move(curves.note);
    }
    // Say which curves failed unless the message already does ("ROC / PR
    // need ...", "Precision-recall requires ..."); a successful multi-class
    // run may carry a note on skipped classes.
    const auto why = [](const std::string& error) {
        return error.rfind("ROC", 0) == 0 || error.rfind("Precision", 0) == 0 ? error : "ROC / PR: " + error;
    };
    if (!m.roc->success) m.curves_note = why(m.roc->error_message);
    else if (!m.pr->success) m.curves_note = why(m.pr->error_message);
}

bool CurvesForClass(const TestingMetrics& m, int positive, ClassCurves& out, std::string& error) {
    out = ClassCurves{};
    if (!m.roc || !m.roc->success || !m.pr || !m.pr->success) {
        error = m.curves_note.empty() ? "this run has no curves" : m.curves_note;
        return false;
    }
    const int classes = m.probability_classes;
    if (positive < 0 || positive >= classes) {
        error = "no class " + std::to_string(positive);
        return false;
    }
    const auto max_points = static_cast<size_t>((std::numeric_limits<int>::max)());
    if (m.ground_truth.size() > max_points) {
        error = "Too many samples for the class curve counters";
        return false;
    }
    for (const int truth : m.ground_truth) {
        if (truth < 0 || truth >= classes) {
            error = "Test label is outside the score columns";
            return false;
        }
        (truth == positive ? out.positives : out.negatives)++;
    }
    if (classes == 2) {
        if (positive == 1) {
            out.roc = *m.roc;
            out.pr = *m.pr;
        } else {
            const size_t samples = m.ground_truth.size();
            if (m.class_probabilities.size() % 2 != 0 || m.class_probabilities.size() / 2 != samples) {
                error = "The opposite class needs both scores for each test sample";
                return false;
            }
            std::vector<int> truth(samples);
            std::vector<double> score(samples);
            for (size_t i = 0; i < samples; ++i) {
                truth[i] = m.ground_truth[i] == 0 ? 1 : 0;
                score[i] = m.class_probabilities[i * 2];
            }
            out.roc = ModelEvaluation::ComputeROC(truth, score);
            out.pr = ModelEvaluation::ComputePRCurve(truth, score);
        }
    } else {
        const size_t c = static_cast<size_t>(positive);
        if (c >= m.roc->class_fpr.size() || m.roc->class_fpr[c].empty() || c >= m.pr->class_recall.size() ||
            m.pr->class_recall[c].empty()) {
            error = "the test has no sample of this class, so it has no curve";
            return false;
        }
        if (c >= m.roc->class_tpr.size() || c >= m.roc->class_thresholds.size() ||
            c >= m.roc->class_auc.size() || c >= m.pr->class_precision.size() ||
            c >= m.pr->class_thresholds.size() || c >= m.pr->class_ap.size()) {
            error = "The test kept incomplete per-class curves";
            return false;
        }
        out.roc.fpr = m.roc->class_fpr[c];
        out.roc.tpr = m.roc->class_tpr[c];
        out.roc.thresholds = m.roc->class_thresholds[c];
        out.roc.auc = m.roc->class_auc[c];
        out.roc.success = true;
        out.pr.precision = m.pr->class_precision[c];
        out.pr.recall = m.pr->class_recall[c];
        out.pr.thresholds = m.pr->class_thresholds[c];
        out.pr.average_precision = m.pr->class_ap[c];
        out.pr.success = true;
    }
    if (!out.roc.success || !out.pr.success) {
        error = !out.roc.success ? out.roc.error_message : out.pr.error_message;
        return false;
    }
    // The plot reads each coordinate pair with a single signed count.
    const size_t roc_points = out.roc.fpr.size(), pr_points = out.pr.recall.size();
    if (roc_points < 2 || roc_points > max_points || out.roc.tpr.size() != roc_points ||
        out.roc.thresholds.size() != roc_points || pr_points < 2 || pr_points > max_points ||
        out.pr.precision.size() != pr_points || out.pr.thresholds.size() != pr_points - 1) {
        error = "Test curve coordinates have inconsistent or unsupported lengths";
        return false;
    }
    return true;
}

double RegressionRSquared(const TestingMetrics& m) {
    const auto rows = test_report::KeptRegressionRows(m);
    if (rows.count < 2) return NAN;
    double total = 0.0;
    for (size_t t = 0; t < rows.width; ++t) {
        double mean = 0.0;
        double sse = 0.0;
        size_t measured = 0;
        for (size_t i = t; i < m.regression_truth.size(); i += rows.width) {
            const double y = m.regression_truth[i], prediction = m.regression_predictions[i];
            if (!std::isfinite(y) || !std::isfinite(prediction)) continue;
            mean += y;
            ++measured;
            const double e = y - prediction;
            sse += e * e;
        }
        if (measured < 2) return NAN;
        mean /= static_cast<double>(measured);
        double sst = 0.0;
        for (size_t i = t; i < m.regression_truth.size(); i += rows.width) {
            const double y = m.regression_truth[i];
            if (!std::isfinite(y) || !std::isfinite(m.regression_predictions[i])) continue;
            sst += (y - mean) * (y - mean);
        }
        if (!(sst > 0.0)) return NAN;
        total += 1.0 - sse / sst;
    }
    return total / static_cast<double>(rows.width);
}

}  // namespace cyxwiz
