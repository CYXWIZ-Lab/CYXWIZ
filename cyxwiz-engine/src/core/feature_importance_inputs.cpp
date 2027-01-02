#include "feature_importance_inputs.h"

#include "class_label_range.h"
#include "classification_decision.h"
#include "model_input_normalization.h"
#include "model_row_prediction.h"

#include <algorithm>
#include <stdexcept>
#include <string_view>
#include <unordered_set>

namespace cyxwiz {
namespace {

size_t ValidateSelection(const std::vector<std::vector<double>>& inputs, const std::vector<size_t>& scored) {
    if (inputs.empty() || inputs.front().empty() || scored.empty())
        throw std::invalid_argument("Feature Importance needs input rows and selected columns");
    const size_t width = inputs.front().size();
    if (inputs.size() > std::vector<float>().max_size() / width)
        throw std::overflow_error("Feature Importance inputs exceed the tensor size limit");
    for (const auto& row : inputs)
        if (row.size() != width)
            throw std::invalid_argument("Feature Importance needs the same width for every input row");
    std::vector<bool> used(width);
    for (size_t i : scored) {
        if (i >= width || used[i])
            throw std::invalid_argument("Feature Importance needs distinct in-range column indices");
        used[i] = true;
    }
    return width;
}

}  // namespace

std::string ImportanceInputsRefusal(const TrainingConfiguration& trained, const std::vector<std::string>& model_inputs,
                                    const std::vector<std::string>& table_columns) {
    if (trained.HasFields())
        return "The model reads several pins of its Data Loader, and importance is measured of a model that reads one row of number columns";
    if (model_inputs.empty()) return "The model's input columns are not known: load its training data, then try again";
    std::unordered_set<std::string_view> columns, duplicates, expected;
    for (const auto& name : table_columns)
        if (!columns.insert(name).second) duplicates.insert(name);
    std::string missing;
    size_t count = 0;
    for (const auto& name : model_inputs) {
        if (duplicates.contains(name) || !expected.insert(name).second)
            return "Feature Importance cannot distinguish duplicate input column '" + name + "'";
        if (!columns.contains(name)) {
            missing += (missing.empty() ? "" : ", ") + name;
            ++count;
        }
    }
    if (count > 0)
        return "The table has no column " + missing + ", which the model reads (it was trained on " +
               std::to_string(model_inputs.size()) + " columns): pick a table with the columns it was trained on";
    return ModelInputNormalizationRefusal(trained.preprocessing);
}

bool ModelInputsOutOfDate(const ModelInputsSource& known, const ModelInputsSource& now, bool inputs_known) {
    return !inputs_known || known.serial != now.serial || known.dataset != now.dataset || known.schema != now.schema;
}

std::vector<std::vector<double>> ScoredColumns(const std::vector<std::vector<double>>& inputs,
                                               const std::vector<size_t>& scored) {
    ValidateSelection(inputs, scored);
    std::vector<std::vector<double>> out(inputs.size(), std::vector<double>(scored.size(), 0.0));
    for (size_t r = 0; r < inputs.size(); ++r)
        for (size_t j = 0; j < scored.size(); ++j) out[r][j] = inputs[r][scored[j]];
    return out;
}

FeatureImportanceResult ScoredImportance(FeatureImportanceResult all, const std::vector<size_t>& scored) {
    if (!all.success) return all;
    FeatureImportanceResult out = all;
    out.feature_names.clear();
    out.importances.clear();
    out.importances_std.clear();
    out.ranking.clear();
    for (const size_t i : scored) {
        if (i >= all.importances.size()) continue;
        out.feature_names.push_back(i < all.feature_names.size() ? all.feature_names[i] : std::string());
        out.importances.push_back(all.importances[i]);
        if (i < all.importances_std.size()) out.importances_std.push_back(all.importances_std[i]);
    }
    if (out.importances_std.size() != out.importances.size()) out.importances_std.clear();
    for (size_t i = 0; i < out.importances.size(); ++i) out.ranking.push_back(static_cast<int>(i));
    std::stable_sort(out.ranking.begin(), out.ranking.end(),
                     [&out](int a, int b) { return out.importances[a] > out.importances[b]; });
    return out;
}

FeatureImportanceAnalyzer::ModelForward ImportanceForward(std::shared_ptr<IExecutableModel> model,
                                                          const TrainingConfiguration& trained,
                                                          const std::vector<std::vector<double>>& inputs,
                                                          std::vector<size_t> scored, bool classes,
                                                          std::vector<std::string> names) {
    if (!model) throw std::invalid_argument("Feature Importance needs a trained model");
    if (classes && (UsesValueTargets(trained) || trained.metric_learning_graph.detected))
        throw std::invalid_argument("Accuracy needs a model that predicts a class for each row");
    if (!classes && (!UsesContinuousTargetMetrics(trained) || trained.output_size > 1))
        throw std::invalid_argument("MSE needs a single continuous model output and a numeric target column");
    if (!classes && trained.regression_target_transform.enabled)
        throw std::invalid_argument("MSE cannot verify the selected table's target units for a scaled target. "
                                    "Use Run Test for errors in the original units.");
    const size_t width = ValidateSelection(inputs, scored);
    if (!names.empty() && names.size() != width)
        throw std::invalid_argument("Feature Importance needs one name per model input");
    bool direct = scored.size() == width;
    for (size_t i = 0; direct && i < width; ++i) direct = scored[i] == i;
    // All inputs in model order: the analyzer has already built the exact
    // tensor we need. Keep no second copy of the original table in this case.
    std::vector<float> base;
    if (!direct) base.reserve(inputs.size() * width);
    for (const auto& row : inputs) {
        for (double value : row) {
            const float narrowed = ModelInputFloat(value);
            if (!direct) base.push_back(narrowed);
        }
    }
    return [model = std::move(model), trained, base = std::move(base), rows = inputs.size(), width,
            scored = std::move(scored), classes, names = std::move(names)](const Tensor& picked) {
        if (picked.Shape().size() != 2 || picked.Shape()[0] != rows || picked.Shape()[1] != scored.size() ||
            picked.GetDataType() != DataType::Float32)
            throw std::invalid_argument("Feature Importance gave rows that do not match the table");
        Tensor full;
        if (!base.empty()) {
            full = Tensor({rows, width}, base.data());
            float* cells = full.MutableData<float>();
            const float* values = picked.ReadData<float>();
            for (size_t r = 0; r < rows; ++r)
                for (size_t j = 0; j < scored.size(); ++j)
                    cells[r * width + scored[j]] = values[r * scored.size() + j];
        }
        const Tensor outputs = ModelOutputsForRows(*model, trained, base.empty() ? picked : full, names);
        if (!classes) {
            if (outputs.NumElements() != rows)
                throw std::invalid_argument("MSE needs one prediction per row");
            return outputs;
        }
        const auto predicted = ClassIndicesFromOutputs(trained, outputs);
        const size_t k = UsesScalarBinaryTargets(trained.loss_type) ? 2 : outputs.NumElements() / rows;
        OneHotElements("Feature Importance", rows, k);
        Tensor indicators({rows, k});  // zero-filled, including the inactive classes
        float* one_hot = indicators.MutableData<float>();
        for (size_t r = 0; r < rows; ++r) one_hot[r * k + static_cast<size_t>(predicted[r])] = 1.0f;
        return indicators;
    };
}

}  // namespace cyxwiz
