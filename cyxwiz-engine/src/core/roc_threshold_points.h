#pragma once

#include "test_results_presentation.h"

#include <cmath>
#include <limits>

namespace cyxwiz::test_report::threshold_detail {

// ComputeROC starts with the no-predictions endpoint, then cumulative
// counts at descending scores. Validate once per traversal before converting
// any rate back to an integer count.
inline size_t PointCount(const ROCCurveData& roc, int positives, int negatives) {
    const size_t n = roc.thresholds.size();
    if (!roc.success || positives <= 0 || negatives <= 0 || n < 2 ||
        roc.fpr.size() != n || roc.tpr.size() != n ||
        roc.thresholds[0] != std::numeric_limits<double>::infinity() ||
        roc.fpr[0] != 0.0 || roc.tpr[0] != 0.0 ||
        roc.fpr.back() != 1.0 || roc.tpr.back() != 1.0)
        return 0;
    for (size_t i = 1; i < n; ++i) {
        if (!std::isfinite(roc.thresholds[i]) || roc.thresholds[i] > roc.thresholds[i - 1] ||
            !(roc.fpr[i] >= roc.fpr[i - 1] && roc.fpr[i] <= 1.0) ||
            !(roc.tpr[i] >= roc.tpr[i - 1] && roc.tpr[i] <= 1.0))
            return 0;
    }
    return n;
}

inline int Count(double rate, int total) {
    return static_cast<int>(std::lround(rate * total));
}

ThresholdFigures AtPoint(const ROCCurveData& roc, int positives, int negatives, size_t at);

// Walk the validated points from lowest score to highest. When equal
// thresholds occur, the last point includes all scores >= that threshold.
template <typename Visit>
void ForEachScore(const ROCCurveData& roc, size_t points, Visit visit) {
    while (points > 1) {
        const size_t last = --points;
        visit(last);
        while (points > 1 && roc.thresholds[points - 1] == roc.thresholds[last]) --points;
    }
}

}  // namespace cyxwiz::test_report::threshold_detail
