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
        // A model whose answer is a row of numbers has an error a row, and may not
        // have kept the values.
        const bool own = !m.row_errors.empty();
        const size_t samples = own ? m.row_errors.size() : regression.count;
        const bool values = regression.count == samples;
        arrow::DoubleBuilder row_errors, truth, predicted, errors;
        const auto add_number = [](arrow::DoubleBuilder& to, double number) {
            return (std::isfinite(number) ? to.Append(number) : to.AppendNull()).ok();
        };
        for (int row : worst) {
            const size_t i = static_cast<size_t>(row);
            if (!AppendDatasetRow(dataset_rows, m, i, samples, error)) return false;
            bool built = !own || add_number(row_errors, m.row_errors[i]);
            if (values) {
                const double y = m.regression_truth[i * regression.width], p = m.regression_predictions[i * regression.width];
                built = built && add_number(truth, y) && add_number(predicted, p) && add_number(errors, p - y);
            }
            if (!built) {
                error = "A regression result column could not be built.";
                return false;
            }
        }
        std::vector<std::shared_ptr<arrow::Field>> fields{arrow::field("dataset_row", arrow::int64())};
        std::vector<std::shared_ptr<arrow::Array>> columns{Finish(dataset_rows)};
        const auto column = [&](const char* name, arrow::DoubleBuilder& of) {
            fields.push_back(arrow::field(name, arrow::float64()));
            columns.push_back(Finish(of));
        };
        if (own) column("row_error", row_errors);
        if (values) {
            column("true", truth);
            column("predicted", predicted);
            column("error", errors);
        }
        out.worst_rows = Make(std::move(fields), std::move(columns), error);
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
