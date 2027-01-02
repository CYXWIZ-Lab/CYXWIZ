#include "threshold_calibration.h"

#include "class_words.h"
#include "roc_threshold_points.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <limits>

namespace cyxwiz::test_report {

namespace {

std::string Fixed(double v, int digits) {
    char text[32];
    std::snprintf(text, sizeof(text), "%.*f", digits, v);
    return text;
}

bool IsProbability(double value) {
    return value >= 0.0 && value <= 1.0;
}

int FloorRows(const TestingMetrics& m) {
    const size_t n = std::min({m.predictions.size(), m.ground_truth.size(), m.confidences.size()});
    return n <= static_cast<size_t>((std::numeric_limits<int>::max)()) ? static_cast<int>(n) : 0;
}

FloorFigures FloorResult(double floor, int total, int answered, int right) {
    return {floor, answered, total, total ? static_cast<double>(answered) / total : 0.0,
            answered ? static_cast<double>(right) / answered : 0.0};
}

}  // namespace

// ---- Threshold ------------------------------------------------------------------

ThresholdSweep SweepThresholds(const ROCCurveData& roc, int positives, int negatives) {
    ThresholdSweep sweep;
    const size_t points = threshold_detail::PointCount(roc, positives, negatives);
    if (!points) return sweep;
    sweep.thresholds.reserve(points - 1);
    sweep.precision.reserve(points - 1);
    sweep.recall.reserve(points - 1);
    sweep.f1.reserve(points - 1);
    threshold_detail::ForEachScore(roc, points, [&](size_t i) {
        const ThresholdFigures f = threshold_detail::AtPoint(roc, positives, negatives, i);
        sweep.thresholds.push_back(roc.thresholds[i]);
        sweep.precision.push_back(f.precision);
        sweep.recall.push_back(f.recall);
        sweep.f1.push_back(f.f1);
    });
    return sweep;
}

double ThresholdForRecall(const ROCCurveData& roc, int positives, int negatives, double target) {
    if (!(target >= 0.0 && target <= 1.0)) return NAN;
    const size_t points = threshold_detail::PointCount(roc, positives, negatives);
    // The last qualifying point in ascending score order is the highest.
    double best = NAN;
    threshold_detail::ForEachScore(roc, points, [&](size_t i) {
        const double tp = threshold_detail::Count(roc.tpr[i], positives);
        if (tp / positives >= target - 1e-12) best = roc.thresholds[i];
    });
    return best;
}

double LowestCostThreshold(const ROCCurveData& roc, int positives, int negatives, double cost_fp, double cost_fn) {
    if (!std::isfinite(cost_fp) || !std::isfinite(cost_fn) || cost_fp < 0.0 || cost_fn < 0.0) return NAN;
    const size_t points = threshold_detail::PointCount(roc, positives, negatives);
    // As the threshold rises, false positives can only fall and misses
    // can only rise. Compare their changes with a common power-of-two
    // scale to avoid overflow and absolute tolerances in the user's units.
    int exponent = 0;
    std::frexp(std::max(cost_fp, cost_fn), &exponent);
    const double fp_unit = std::ldexp(cost_fp, -exponent);
    const double fn_unit = std::ldexp(cost_fn, -exponent);
    double best = NAN;
    int best_fp = 0, best_fn = 0;
    threshold_detail::ForEachScore(roc, points, [&](size_t i) {
        const int fp = threshold_detail::Count(roc.fpr[i], negatives);
        const int fn = positives - threshold_detail::Count(roc.tpr[i], positives);
        if (std::isnan(best) ||
            (fp < best_fp && (fn == best_fn ? cost_fp > 0.0
                                            : fp_unit * (best_fp - fp) > fn_unit * (fn - best_fn)))) {
            best_fp = fp;
            best_fn = fn;
            best = roc.thresholds[i];
        }
    });
    return best;
}

FloorFigures AtConfidenceFloor(const TestingMetrics& m, double floor) {
    const int total = FloorRows(m);
    if (!IsProbability(floor)) return FloorResult(floor, total, 0, 0);
    int answered = 0, right = 0;
    for (int i = 0; i < total; ++i) {
        const double score = m.confidences[i];
        if (!IsProbability(score) || score < floor) continue;
        ++answered;
        right += m.predictions[i] == m.ground_truth[i];
    }
    return FloorResult(floor, total, answered, right);
}

std::vector<FloorFigures> ConfidenceFloorCurve(const TestingMetrics& m) {
    // Count each row once at the highest floor it clears. Promote the
    // Float32 score before multiplying so e.g. 0.7f stays below 0.70.
    const int total = FloorRows(m);
    std::array<int, 100> counts{}, correct{};
    for (int i = 0; i < total; ++i) {
        const double score = m.confidences[i];
        if (!IsProbability(score)) continue;
        const int bin = std::min(99, static_cast<int>(score * 100.0));
        ++counts[bin];
        correct[bin] += m.predictions[i] == m.ground_truth[i];
    }
    std::vector<FloorFigures> curve(counts.size());
    int answered = 0, right = 0;
    for (int k = 99; k >= 0; --k) {
        answered += counts[k];
        right += correct[k];
        curve[k] = FloorResult(k / 100.0, total, answered, right);
    }
    return curve;
}

// ---- Calibration ----------------------------------------------------------------

CalibrationReport Calibrate(const TestingMetrics& m, CalibrationMethod method, int positive) {
    CalibrationReport report;
    const int classes = m.probability_classes;
    if (classes < 2 || m.class_probabilities.empty()) {
        report.error = "This test kept no class probabilities (a test of a table of predictions keeps only its columns).";
        return report;
    }
    const size_t n = m.ground_truth.size();
    const size_t width = static_cast<size_t>(classes);
    const size_t values = m.class_probabilities.size();
    if (m.predictions.size() != n || values % width != 0 || values / width != n) {
        report.error = "Calibration needs one prediction and one complete row of class probabilities per label.";
        return report;
    }
    if (n < 20) {
        report.error = "Calibration needs at least 20 test rows.";
        return report;
    }
    if (classes == 2 && (positive < 0 || positive >= classes)) {
        report.error = "Binary calibration needs a positive class of 0 or 1.";
        return report;
    }
    const size_t check_count = n / 2, fit_count = n - check_count;
    if (fit_count > static_cast<size_t>((std::numeric_limits<int>::max)())) {
        report.error = "Too many rows for the calibration report.";
        return report;
    }
    if (!std::all_of(m.ground_truth.begin(), m.ground_truth.end(), [classes](int t) { return t >= 0 && t < classes; })) {
        report.error = "A true class is outside the calibration probability columns.";
        return report;
    }
    if (!std::all_of(m.class_probabilities.begin(), m.class_probabilities.end(), IsProbability)) {
        report.error = "Calibration needs finite class probabilities between 0 and 1.";
        return report;
    }
    report.fit_rows = static_cast<int>(fit_count);
    report.check_rows = static_cast<int>(check_count);
    report.yes_no = classes == 2;
    report.method = report.yes_no ? method : CalibrationMethod::Temperature;
    std::string fixed_by;

    if (report.method == CalibrationMethod::Temperature) {
        std::vector<size_t> fit_rows;
        fit_rows.reserve(fit_count);
        for (size_t r = 0; r < n; r += 2) fit_rows.push_back(r);
        const auto fit = FitTemperature(m.class_probabilities, classes, m.ground_truth, fit_rows);
        report.temperature = fit.temperature;
        std::vector<double> before_conf, after_conf;
        std::vector<int> right;
        before_conf.reserve(check_count);
        after_conf.reserve(check_count);
        right.reserve(check_count);
        for (size_t r = 1; r < n; r += 2) {
            const float* p = &m.class_probabilities[r * width];
            const auto top = std::max_element(p, p + classes);
            before_conf.push_back(*top);
            const auto q = WithTemperature(p, classes, fit.temperature);
            after_conf.push_back(*std::max_element(q.begin(), q.end()));
            right.push_back(static_cast<int>(top - p) == m.ground_truth[r]);
        }
        report.before = ReliabilityOf(before_conf, right);
        report.after = ReliabilityOf(after_conf, right);
        fixed_by = "One temperature (" + Fixed(fit.temperature, 3) + ")";
    } else {
        const size_t column = static_cast<size_t>(positive);
        const auto score_of = [&](size_t r) { return static_cast<double>(m.class_probabilities[r * width + column]); };
        const auto label_of = [&](size_t r) { return m.ground_truth[r] == positive ? 1 : 0; };
        std::vector<double> fit_scores;
        std::vector<int> fit_labels;
        fit_scores.reserve(fit_count);
        fit_labels.reserve(fit_count);
        for (size_t r = 0; r < n; r += 2) {
            fit_scores.push_back(score_of(r));
            fit_labels.push_back(label_of(r));
        }
        std::vector<double> before_p, after_p;
        std::vector<int> labels;
        if (report.method == CalibrationMethod::Platt) report.platt = FitPlatt(fit_scores, fit_labels);
        else report.isotonic = FitIsotonic(fit_scores, fit_labels);
        before_p.reserve(check_count);
        after_p.reserve(check_count);
        labels.reserve(check_count);
        for (size_t r = 1; r < n; r += 2) {
            const double score = score_of(r);
            before_p.push_back(score);
            after_p.push_back(report.method == CalibrationMethod::Platt ? ApplyPlatt(report.platt, score)
                                                                        : ApplyIsotonic(report.isotonic, score));
            labels.push_back(label_of(r));
        }
        report.before = ReliabilityOf(before_p, labels);
        report.after = ReliabilityOf(after_p, labels);
        fixed_by = report.method == CalibrationMethod::Platt ? "Platt's sigmoid" : "Isotonic regression";
    }

    // The band that is furthest off, among those with enough rows.
    const ReliabilityBin* worst = nullptr;
    const int enough = std::max(5, report.before.rows / 20);
    for (const auto& bin : report.before.bins)
        if (bin.count >= enough && (!worst || std::fabs(bin.accuracy - bin.confidence) > std::fabs(worst->accuracy - worst->confidence)))
            worst = &bin;
    const std::string what = report.method == CalibrationMethod::Temperature
                                 ? "is right" : "is a " + ClassName(m, positive);
    if (worst) {
        report.headline = "When the model says " + Fixed(worst->confidence * 100.0, 0) + " %, it " + what + " " +
                          Fixed(worst->accuracy * 100.0, 0) + " % of the time" +
                          (std::fabs(worst->accuracy - worst->confidence) < 0.02
                               ? ": close to its word."
                               : worst->accuracy > worst->confidence ? ": it undersells itself." : ": it oversells itself.");
    }
    const std::string already = m.decision_calibrated ? "These probabilities already include the model's kept calibration. " : "";
    if (report.method == CalibrationMethod::Temperature && std::fabs(report.temperature - 1.0) < 0.02) {
        report.detail = already + "Calibration error " + Fixed(report.before.ece, 4) + ". A temperature fitted on half the test rows (" +
                        std::to_string(report.fit_rows) + ") comes out at " + Fixed(report.temperature, 3) +
                        ": the probabilities need no fix.";
        report.ok = true;
        return report;
    }
    report.detail = already + "Calibration error " + Fixed(report.before.ece, 4) + ". " + fixed_by + ", fitted on half the test rows (" +
                    std::to_string(report.fit_rows) + "), brings it to " + Fixed(report.after.ece, 4) +
                    " on the other half (" + std::to_string(report.check_rows) + ")" +
                    (report.method == CalibrationMethod::Temperature ? " without changing a single prediction."
                     : report.method == CalibrationMethod::Platt     ? "; the rows keep their order."
                                                                     : "; tied scores can share a value.");
    report.ok = true;
    return report;
}

}  // namespace cyxwiz::test_report
