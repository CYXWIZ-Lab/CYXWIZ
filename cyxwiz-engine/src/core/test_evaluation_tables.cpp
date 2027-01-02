#include "test_evaluation_tables.h"

#include "test_results_presentation.h"
#include "test_regression_rows.h"

#include <arrow/api.h>

#include <algorithm>
#include <cmath>
#include <limits>

namespace cyxwiz {

namespace {

template <typename Builder>
std::shared_ptr<arrow::Array> Finish(Builder& builder) {
    std::shared_ptr<arrow::Array> array;
    return builder.Finish(&array).ok() ? array : nullptr;
}

std::shared_ptr<arrow::Table> Make(std::vector<std::shared_ptr<arrow::Field>> fields,
                                   const std::vector<std::shared_ptr<arrow::Array>>& columns, std::string& error) {
    for (const auto& column : columns)
        if (!column) {
            error = "a result column could not be built";
            return nullptr;
        }
    return arrow::Table::Make(arrow::schema(std::move(fields)), columns);
}

// One test row's dataset row, counted from 1 as the Table Viewer counts.
bool AppendDatasetRow(arrow::Int64Builder& rows, const TestingMetrics& m, size_t i, size_t samples, std::string& error) {
    const int64_t id = m.row_ids.size() == samples ? m.row_ids[i] : -1;
    if (id == (std::numeric_limits<int64_t>::max)()) {
        error = "The one-based dataset row exceeds the Int64 range of the evaluation table.";
        return false;
    }
    const auto status = id < 0 ? rows.AppendNull() : rows.Append(id + 1);
    if (!status.ok()) error = status.ToString();
    return status.ok();
}

}  // namespace

bool BuildTestEvaluationTables(const TestingMetrics& m, size_t worst_rows, TestEvaluationTables& out, std::string& error) {
    out = {};
    const auto regression = test_report::KeptRegressionRows(m);
    if (regression.problem || !regression.FitsView()) {
        error = regression.problem ? regression.problem : "Too many regression rows for the test results ranking.";
        return false;
    }
    std::vector<int> worst;

    arrow::StringBuilder metric;
    arrow::DoubleBuilder value;
    const auto add = [&](const char* name, double v) {
        (void)metric.Append(name);
        (void)value.Append(v);
    };
    if (m.regression_mode) {
        add("mae", m.test_mae);
        add("rmse", m.test_rmse);
        const double bias = test_report::RankRegressionRows(m, regression, worst_rows, worst);
        if (std::isfinite(bias)) add("bias", bias);
    } else {
        add("accuracy", m.test_accuracy);
        add("macro_precision", m.macro_precision);
        add("macro_recall", m.macro_recall);
        add("macro_f1", m.macro_f1);
        add("weighted_f1", m.weighted_f1);
        if (m.roc && m.roc->success) add("auc", m.roc->auc);
    }
    add("loss", m.test_loss);
    add("rows", static_cast<double>(m.total_samples));
    out.metrics = Make({arrow::field("metric", arrow::utf8()), arrow::field("value", arrow::float64())},
                       {Finish(metric), Finish(value)}, error);
    if (!out.metrics) return false;

    // Confusion and per class: a classifier's; regression gets empty tables.
    arrow::StringBuilder truth_names, predicted_names, class_names;
    arrow::Int64Builder counts, class_rows;
    arrow::DoubleBuilder precision, recall, f1;
    if (!m.regression_mode) {
        const auto& matrix = m.confusion_matrix.matrix;
        for (size_t a = 0; a < matrix.size(); ++a)
            for (size_t b = 0; b < matrix[a].size(); ++b) {
                if (matrix[a][b] == 0) continue;
                (void)truth_names.Append(test_report::ClassName(m, static_cast<int>(a)));
                (void)predicted_names.Append(test_report::ClassName(m, static_cast<int>(b)));
                (void)counts.Append(matrix[a][b]);
            }
        for (size_t c = 0; c < m.per_class_metrics.size(); ++c) {
            const ClassMetrics& cm = m.per_class_metrics[c];
            (void)class_names.Append(test_report::ClassName(m, static_cast<int>(c)));
            (void)class_rows.Append(cm.support);
            (void)precision.Append(cm.precision);
            (void)recall.Append(cm.recall);
            (void)f1.Append(cm.f1_score);
        }
    }
    out.confusion = Make({arrow::field("true", arrow::utf8()), arrow::field("predicted", arrow::utf8()),
                          arrow::field("count", arrow::int64())},
                         {Finish(truth_names), Finish(predicted_names), Finish(counts)}, error);
    out.per_class = Make({arrow::field("class", arrow::utf8()), arrow::field("rows", arrow::int64()),
                          arrow::field("precision", arrow::float64()), arrow::field("recall", arrow::float64()),
                          arrow::field("f1", arrow::float64())},
                         {Finish(class_names), Finish(class_rows), Finish(precision), Finish(recall), Finish(f1)}, error);
    if (!out.confusion || !out.per_class) return false;

    // Worst rows, in the panel's order.
    arrow::Int64Builder dataset_rows;
    if (m.regression_mode) {
        arrow::DoubleBuilder truth, predicted, errors;
        for (int row : worst) {
            const size_t i = static_cast<size_t>(row);
            const size_t offset = i * regression.width;
            const double y = m.regression_truth[offset], p = m.regression_predictions[offset];
            if (!AppendDatasetRow(dataset_rows, m, i, regression.count, error)) return false;
            if (!(std::isfinite(y) ? truth.Append(y) : truth.AppendNull()).ok() ||
                !(std::isfinite(p) ? predicted.Append(p) : predicted.AppendNull()).ok() ||
                !(std::isfinite(y) && std::isfinite(p) ? errors.Append(p - y) : errors.AppendNull()).ok()) {
                error = "A regression result column could not be built.";
                return false;
            }
        }
        out.worst_rows = Make({arrow::field("dataset_row", arrow::int64()), arrow::field("true", arrow::float64()),
                               arrow::field("predicted", arrow::float64()), arrow::field("error", arrow::float64())},
                              {Finish(dataset_rows), Finish(truth), Finish(predicted), Finish(errors)}, error);
    } else {
        const auto view = test_report::BuildView(m, nullptr);
        arrow::StringBuilder truth, predicted;
        arrow::DoubleBuilder confidence;
        const size_t samples = std::min(m.predictions.size(), m.ground_truth.size());
        for (size_t r = 0; r < view.mistakes.size() && r < worst_rows; ++r) {
            const size_t i = static_cast<size_t>(view.mistakes[r]);
            if (!AppendDatasetRow(dataset_rows, m, i, samples, error)) return false;
            (void)truth.Append(test_report::ClassName(m, m.ground_truth[i]));
            (void)predicted.Append(test_report::ClassName(m, m.predictions[i]));
            (void)confidence.Append(i < m.confidences.size() ? m.confidences[i] : std::nan(""));
        }
        out.worst_rows = Make({arrow::field("dataset_row", arrow::int64()), arrow::field("true", arrow::utf8()),
                               arrow::field("predicted", arrow::utf8()), arrow::field("confidence", arrow::float64())},
                              {Finish(dataset_rows), Finish(truth), Finish(predicted), Finish(confidence)}, error);
    }
    return out.worst_rows != nullptr;
}

}  // namespace cyxwiz
