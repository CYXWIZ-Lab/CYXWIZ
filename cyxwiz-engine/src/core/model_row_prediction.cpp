#include "model_row_prediction.h"

#include "classification_decision.h"
#include "model_decision.h"
#include "model_input_normalization.h"
#include "table_feature_order.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace cyxwiz {
namespace {

size_t OutputWidth(const TrainingConfiguration& trained, const Tensor& outputs, size_t rows) {
    const auto& shape = outputs.Shape();
    if (shape.empty() || shape.size() > 2 || shape[0] != rows || outputs.GetDataType() != DataType::Float32)
        throw std::invalid_argument("Row prediction needs Float32 outputs of shape [rows] or [rows, outputs]");
    const size_t width = shape.size() == 1 ? 1 : shape[1];
    if (!width || (trained.output_size && width != trained.output_size) ||
        (UsesScalarBinaryTargets(trained.loss_type) && width != 1))
        throw std::invalid_argument("Row prediction output width differs from the trained model or loss");
    return width;
}

}  // namespace

float ModelInputFloat(double value) {
    if (!(std::abs(value) <= (std::numeric_limits<float>::max)()))
        throw std::invalid_argument("Model input must be finite and in the Float32 range");
    const float narrowed = static_cast<float>(value);
    if (value != 0.0 && narrowed == 0.0f)
        throw std::invalid_argument("A nonzero model input is too small for Float32");
    return narrowed;
}

Tensor ModelOutputsForRows(IExecutableModel& model, const TrainingConfiguration& trained, const Tensor& raw,
                           const std::vector<std::string>& feature_names) {
    const auto& shape = raw.Shape();
    if (shape.size() != 2 || !shape[0] || !shape[1] || raw.GetDataType() != DataType::Float32 ||
        (trained.input_size && trained.input_size != shape[1]))
        throw std::invalid_argument("Row prediction needs Float32 inputs of shape [rows, model features]");
    if (!feature_names.empty() && feature_names.size() != shape[1])
        throw std::invalid_argument("Row prediction needs one name per feature");
    if (!feature_names.empty())
        CheckTableFeatureOrder(TrainedFeatureNames(trained), feature_names, "Row prediction");
    model.SetTraining(false);
    Tensor outputs = trained.preprocessing.has_normalization
        ? model.Forward(NormalizeModelInput(raw, trained.preprocessing, trained.input_shape, feature_names))
        : model.Forward(raw);
    OutputWidth(trained, outputs, shape[0]);
    return outputs;
}

static RowPredictions ReadClasses(const TrainingConfiguration& trained, const Tensor& outputs, bool keep_probabilities) {
    RowPredictions out;
    const auto& shape = outputs.Shape();
    const size_t rows = shape.empty() ? 0 : shape.front();
    if (rows == 0) return out;
    const size_t width = OutputWidth(trained, outputs, rows);
    if (width > static_cast<size_t>((std::numeric_limits<int>::max)()))
        throw std::invalid_argument("Row prediction class width exceeds the class index limit");
    const float* values = outputs.ReadData<float>();
    const auto mode = ClassificationDecisionModeForLoss(trained.loss_type);
    const bool need_probabilities = keep_probabilities || !trained.decision.Empty();
    const auto form = need_probabilities ? ModelPredictionForm(trained) : PredictionForm::Unknown;
    out.classes.reserve(rows);
    if (keep_probabilities) out.probabilities.reserve(rows);
    std::vector<float> probabilities;
    for (size_t r = 0; r < rows; ++r) {
        const float* row = values + r * width;
        if (!std::all_of(row, row + width, [](float x) { return std::isfinite(x); }))
            throw std::invalid_argument("Row prediction needs finite class scores");
        int predicted = ClassificationPredictedClass(row, width, mode);
        if (need_probabilities) {
            probabilities.clear();
            probabilities.reserve(UsesScalarBinaryTargets(trained.loss_type) ? 2 : width);
            const size_t classes = ClassificationClassProbabilities(row, width, mode, probabilities, form);
            if (!trained.decision.Empty() && classes >= 2)
                predicted = ApplyModelDecision(trained.decision, probabilities);
            if (keep_probabilities) out.probabilities.push_back(std::move(probabilities));
        }
        out.classes.push_back(predicted);
    }
    return out;
}

RowPredictions ClassesFromOutputs(const TrainingConfiguration& trained, const Tensor& outputs) {
    return ReadClasses(trained, outputs, true);
}

std::vector<int> ClassIndicesFromOutputs(const TrainingConfiguration& trained, const Tensor& outputs) {
    return ReadClasses(trained, outputs, false).classes;
}

}  // namespace cyxwiz
