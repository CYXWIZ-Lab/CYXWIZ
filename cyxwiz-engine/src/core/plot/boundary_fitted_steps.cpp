#include "boundary_fitted_steps.h"

#include "../node_executors/pipeline_operator_factory.h"
#include "../node_executors/preprocessing_operators.h"
#include "../preprocessing_state.h"

#include <arrow/api.h>
#include <arrow/compute/api.h>

#include <algorithm>
#include <cmath>
#include <limits>

namespace cyxwiz::plot {

namespace {

// The median of a column (numpy's: the middle two averaged), missing values
// and NaN left out. False when it has no numbers.
bool ColumnMedian(const arrow::Table& table, const std::string& name, double& median) {
    const auto column = table.GetColumnByName(name);
    if (!column) return false;
    auto cast = arrow::compute::Cast(column, arrow::float64());
    if (!cast.ok()) return false;
    std::vector<double> values;
    for (const auto& chunk : cast->chunked_array()->chunks()) {
        const auto& numbers = static_cast<const arrow::DoubleArray&>(*chunk);
        for (int64_t i = 0; i < numbers.length(); ++i)
            if (!numbers.IsNull(i) && std::isfinite(numbers.Value(i))) values.push_back(numbers.Value(i));
    }
    if (values.empty()) return false;
    median = MedianOf(values);
    return true;
}

std::shared_ptr<arrow::Schema> NumberSchema(const std::vector<std::string>& names) {
    std::vector<std::shared_ptr<arrow::Field>> fields;
    for (const auto& name : names) fields.push_back(arrow::field(name, arrow::float64()));
    return arrow::schema(fields);
}

}  // namespace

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

BoundaryStepRunner::BoundaryStepRunner() = default;
BoundaryStepRunner::~BoundaryStepRunner() = default;

bool BoundaryStepRunner::Prepare(const std::vector<BoundaryStep>& steps, const std::vector<std::string>& features,
                                 const arrow::Table& raw_rows, std::string& error) {
    features_ = features;
    held_.clear();
    ops_.clear();
    names_.clear();
    std::vector<std::string> columns = features;
    for (const auto& step : steps) {
        // Missing Value fills gaps only: a grid point has none, so it passes as it is.
        if (step.type == gui::NodeType::FillMissingValues) continue;
        auto created = PipelineOperatorFactory::Instance().Create(step.type);
        auto* column_step = dynamic_cast<ColumnTransformOperator*>(created.get());
        if (!column_step) {
            error = step.name + " cannot run on grid points";
            return false;
        }
        std::unique_ptr<ColumnTransformOperator> op(column_step);
        created.release();
        auto params = step.parameters;
        params["operation_mode"] = "transform_only";
        params["state_path"] = step.state_path;
        std::string problem;
        if (!op->Configure(params, problem)) {
            error = step.name + ": " + problem;
            return false;
        }
        // The columns its saved values cover; those the model does not read
        // are held at their median over the rows before the steps.
        FittedPreprocessingState state;
        if (!LoadFittedPreprocessingState(step.state_path, op->GetName(), state, problem)) {
            error = step.name + ": " + problem;
            return false;
        }
        for (const auto& feature : state.features) {
            if (std::find(columns.begin(), columns.end(), feature.name) != columns.end()) continue;
            double median = 0.0;
            if (!ColumnMedian(raw_rows, feature.name, median)) {
                error = step.name + " also scales '" + feature.name + "', which the rows before it give no numbers for";
                return false;
            }
            columns.push_back(feature.name);
            held_.push_back({feature.name, median});
        }
        names_.push_back(step.name);
        ops_.push_back(std::move(op));
    }
    // Each step reads its saved values once, here.
    const auto schema = NumberSchema(columns);
    for (size_t i = 0; i < ops_.size(); ++i) {
        const auto begun = ops_[i]->BeginStream(schema);
        if (!begun.ok()) {
            error = names_[i] + ": " + begun.message();
            return false;
        }
    }
    return true;
}

bool BoundaryStepRunner::Apply(const BoundaryMatrix& rows, BoundaryMatrix& out, std::string& error) {
    out = rows;
    if (ops_.empty() || rows.empty()) return true;
    // The rows as a table of the model's columns, then the held ones.
    std::vector<std::string> names = features_;
    std::vector<std::shared_ptr<arrow::Array>> arrays;
    const auto add = [&](auto value_of) {
        arrow::DoubleBuilder builder;
        if (!builder.Reserve(static_cast<int64_t>(rows.size())).ok()) return false;
        for (size_t r = 0; r < rows.size(); ++r) builder.UnsafeAppend(value_of(r));
        std::shared_ptr<arrow::Array> array;
        if (!builder.Finish(&array).ok()) return false;
        arrays.push_back(std::move(array));
        return true;
    };
    for (size_t f = 0; f < features_.size(); ++f)
        if (!add([&](size_t r) { return f < rows[r].size() ? rows[r][f] : 0.0; })) {
            error = "out of memory";
            return false;
        }
    for (const auto& [name, value] : held_) {
        names.push_back(name);
        if (!add([value = value](size_t) { return value; })) {
            error = "out of memory";
            return false;
        }
    }
    std::shared_ptr<arrow::Table> table = arrow::Table::Make(NumberSchema(names), arrays);
    for (size_t i = 0; i < ops_.size(); ++i) {
        auto applied = ops_[i]->ApplyBatch(table);
        if (!applied.ok()) {
            error = names_[i] + ": " + applied.status().message();
            return false;
        }
        table = *applied;
    }
    // Back in the model's order.
    for (size_t f = 0; f < features_.size(); ++f) {
        const auto column = table->GetColumnByName(features_[f]);
        if (!column) {
            error = "the steps before the model give no column '" + features_[f] + "'";
            return false;
        }
        auto cast = arrow::compute::Cast(column, arrow::float64());
        if (!cast.ok()) {
            error = "column '" + features_[f] + "' is not numbers after the steps";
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
