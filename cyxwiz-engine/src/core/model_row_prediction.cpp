#include "model_row_prediction.h"

#include "classification_decision.h"
#include "model_decision.h"
#include "model_input_normalization.h"

namespace cyxwiz {

Tensor ModelOutputsForRows(IExecutableModel& model, const TrainingConfiguration& trained, const Tensor& raw,
                           const std::vector<std::string>& feature_names) {
    const Tensor scaled = NormalizeModelInput(raw, trained.preprocessing, trained.input_shape, feature_names);
    model.SetTraining(false);
    return model.Forward(scaled);
}

RowPredictions ClassesFromOutputs(const TrainingConfiguration& trained, const Tensor& outputs) {
    RowPredictions out;
    const auto& shape = outputs.Shape();
    const size_t rows = shape.empty() ? 0 : shape.front();
    if (rows == 0) return out;
    const size_t width = outputs.NumElements() / rows;
    const float* values = outputs.ReadData<float>();
    const auto mode = ClassificationDecisionModeForLoss(trained.loss_type);
    out.classes.reserve(rows);
    out.probabilities.reserve(rows);
    for (size_t r = 0; r < rows; ++r) {
        const float* row = values + r * width;
        int predicted = ClassificationPredictedClass(row, width, mode);
        std::vector<float> probabilities;
        const size_t classes = ClassificationClassProbabilities(row, width, mode, probabilities);
        // The model's kept threshold and calibration (Results > Test).
        if (!trained.decision.Empty() && classes >= 2) predicted = ApplyModelDecision(trained.decision, probabilities);
        out.classes.push_back(predicted);
        out.probabilities.push_back(std::move(probabilities));
    }
    return out;
}

}  // namespace cyxwiz
