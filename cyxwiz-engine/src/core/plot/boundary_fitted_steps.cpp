#include "boundary_fitted_steps.h"

#include "../node_executors/pipeline_operator.h"
#include "../node_executors/pipeline_operator_factory.h"

#include <arrow/api.h>
#include <arrow/compute/api.h>

#include <limits>

namespace cyxwiz::plot {

bool StepKeepsRealUnits(gui::NodeType type) {
    switch (type) {
        case gui::NodeType::StandardScaler:
        case gui::NodeType::MinMaxScaler:
        case gui::NodeType::MaxAbsScaler:
        case gui::NodeType::RobustScaler:
        case gui::NodeType::FillMissingValues:
            return true;
        default:
            return false;
    }
}

bool ApplyBoundarySteps(const std::vector<BoundaryStep>& steps, const std::vector<std::string>& features,
                        const BoundaryMatrix& rows, BoundaryMatrix& out, std::string& error) {
    out = rows;
    if (steps.empty() || rows.empty()) return true;
    // The rows as a table of the model's columns.
    std::vector<std::shared_ptr<arrow::Field>> fields;
    std::vector<std::shared_ptr<arrow::Array>> columns;
    for (size_t f = 0; f < features.size(); ++f) {
        arrow::DoubleBuilder builder;
        if (!builder.Reserve(static_cast<int64_t>(rows.size())).ok()) {
            error = "out of memory";
            return false;
        }
        for (const auto& row : rows) builder.UnsafeAppend(f < row.size() ? row[f] : 0.0);
        std::shared_ptr<arrow::Array> array;
        if (!builder.Finish(&array).ok()) {
            error = "out of memory";
            return false;
        }
        fields.push_back(arrow::field(features[f], arrow::float64()));
        columns.push_back(std::move(array));
    }
    std::shared_ptr<arrow::Table> table = arrow::Table::Make(arrow::schema(fields), columns);
    for (const auto& step : steps) {
        auto op = PipelineOperatorFactory::Instance().Create(step.type);
        if (!op) {
            error = step.name + " cannot run here";
            return false;
        }
        auto params = step.parameters;
        params["operation_mode"] = "transform_only";
        params["state_path"] = step.state_path;
        std::string problem;
        if (!op->Configure(params, problem)) {
            error = step.name + ": " + problem;
            return false;
        }
        auto applied = op->Apply(table);
        if (!applied.ok()) {
            error = step.name + ": " + applied.status().message();
            return false;
        }
        table = *applied;
    }
    // Back in the model's order.
    for (size_t f = 0; f < features.size(); ++f) {
        const auto column = table->GetColumnByName(features[f]);
        if (!column) {
            error = "the steps before the model give no column '" + features[f] + "'";
            return false;
        }
        auto cast = arrow::compute::Cast(column, arrow::float64());
        if (!cast.ok()) {
            error = "column '" + features[f] + "' is not numbers after the steps";
            return false;
        }
        size_t r = 0;
        for (const auto& chunk : cast->chunked_array()->chunks()) {
            const auto& numbers = static_cast<const arrow::DoubleArray&>(*chunk);
            for (int64_t i = 0; i < numbers.length() && r < out.size(); ++i, ++r)
                out[r][f] = numbers.IsNull(i) ? std::numeric_limits<double>::quiet_NaN() : numbers.Value(i);
        }
    }
    return true;
}

std::string BoundaryStepsWords(const std::vector<BoundaryStep>& steps) {
    std::string words;
    for (const auto& step : steps) words += (words.empty() ? "" : ", then ") + step.name;
    return words.empty() ? words : words + ", fitted on the training rows";
}

}  // namespace cyxwiz::plot
