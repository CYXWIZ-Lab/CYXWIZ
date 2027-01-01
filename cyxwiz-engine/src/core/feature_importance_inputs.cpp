#include "feature_importance_inputs.h"

#include "model_input_normalization.h"
#include "model_row_prediction.h"

#include <algorithm>
#include <stdexcept>

namespace cyxwiz {

std::string ImportanceInputsRefusal(const TrainingConfiguration& trained, const std::vector<std::string>& model_inputs,
                                    const std::vector<std::string>& table_columns) {
    if (trained.HasFields())
        return "The model reads several pins of its Data Loader, and importance is measured of a model that reads one row of number columns";
    if (model_inputs.empty()) return "The model's input columns are not known: load its training data, then try again";
    std::string missing;
    size_t count = 0;
    for (const auto& name : model_inputs)
        if (std::find(table_columns.begin(), table_columns.end(), name) == table_columns.end()) {
            missing += (missing.empty() ? "" : ", ") + name;
            ++count;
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
                                                          std::vector<std::vector<double>> inputs,
                                                          std::vector<size_t> scored, bool classes,
                                                          std::vector<std::string> names) {
    const size_t width = inputs.empty() ? 0 : inputs.front().size();
    std::vector<float> base(inputs.size() * width, 0.0f);
    for (size_t r = 0; r < inputs.size(); ++r)
        for (size_t f = 0; f < width; ++f) base[r * width + f] = static_cast<float>(inputs[r][f]);
    return [model = std::move(model), trained, base = std::move(base), rows = inputs.size(), width,
            scored = std::move(scored), classes, names = std::move(names)](const Tensor& picked) {
        if (picked.Shape().size() != 2 || picked.Shape()[0] != rows || picked.Shape()[1] != scored.size())
            throw std::invalid_argument("Feature Importance gave rows that do not match the table");
        // The scored columns put back among every model input.
        std::vector<float> full = base;
        const float* values = picked.ReadData<float>();
        for (size_t r = 0; r < rows; ++r)
            for (size_t j = 0; j < scored.size(); ++j) full[r * width + scored[j]] = values[r * scored.size() + j];
        const Tensor outputs = ModelOutputsForRows(*model, trained, Tensor({rows, width}, full.data()), names);
        if (!classes) return outputs;
        const RowPredictions predicted = ClassesFromOutputs(trained, outputs);
        size_t k = 1;
        for (const auto& p : predicted.probabilities) k = std::max(k, p.size());
        for (const int c : predicted.classes) k = std::max(k, static_cast<size_t>(c) + 1);
        std::vector<float> one_hot(rows * k, 0.0f);
        for (size_t r = 0; r < rows; ++r) one_hot[r * k + static_cast<size_t>(predicted.classes[r])] = 1.0f;
        return Tensor({rows, k}, one_hot.data());
    };
}

}  // namespace cyxwiz
