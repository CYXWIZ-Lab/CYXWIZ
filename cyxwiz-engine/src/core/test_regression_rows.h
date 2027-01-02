#pragma once

#include "test_executor.h"

#include <functional>
#include <limits>

namespace cyxwiz::test_report {

// Kept values are paired [sample, target] arrays. Empty arrays are normal
// when the test retained aggregate metrics only.
struct RegressionRows {
    size_t width = 0;
    size_t count = 0;
    const char* problem = nullptr;

    // ImGuiListClipper reserves INT_MAX for an unknown number of rows.
    bool FitsView() const { return count < static_cast<size_t>((std::numeric_limits<int>::max)()); }
};

inline RegressionRows KeptRegressionRows(const TestingMetrics& m) {
    if (!m.regression_mode || (m.regression_truth.empty() && m.regression_predictions.empty())) return {};
    if (m.regression_width <= 0 || m.regression_truth.size() != m.regression_predictions.size() ||
        m.regression_truth.size() % static_cast<size_t>(m.regression_width) != 0)
        return {0, 0, "Regression requires a complete true and predicted value for every target in each row."};
    const size_t width = static_cast<size_t>(m.regression_width);
    return {width, m.regression_truth.size() / width};
}

// The overview includes bias but leaves the full regression order for
// the Predictions tab to request on demand.
struct View;
View BuildUnrankedView(const TestingMetrics& m, const TestingMetrics* previous);

// Return bias across finite pairs and the requested prefix of the panel's
// ranking: by each row's own error where the test has one (row_errors, also of
// rows whose values were not kept), else by its mean absolute error. A row with
// neither comes last.
// Cancellation or a shape mismatch clears the order and returns NaN.
double RankRegressionRows(const TestingMetrics& m, RegressionRows rows, size_t limit, std::vector<int>& order);
double RankRegressionRows(const TestingMetrics& m, RegressionRows rows, size_t limit, std::vector<int>& order,
                          const std::function<bool()>& cancelled);

}  // namespace cyxwiz::test_report
