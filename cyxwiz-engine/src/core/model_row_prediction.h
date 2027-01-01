#pragma once

// The trained model's classes for raw table rows outside a test run (TOFIX134
// decision boundary slice S2, TOFIX145 G48): the model's Normalize
// (model_input_normalization.h), its forward pass in evaluation mode, then the
// class as Run Test reads it (by the loss, then the kept threshold and
// calibration). A decision boundary's grid and Feature Importance's rows go
// through here, so they get the class Test would give the same row.

#include "executable_model.h"
#include "graph_compiler.h"

#include <cyxwiz/tensor.h>

#include <vector>

namespace cyxwiz {

struct RowPredictions {
    std::vector<int> classes;                       // one per row
    std::vector<std::vector<float>> probabilities;  // [rows][classes], each class's probability
};

// Table and boundary values are doubles. Conversion must not quietly turn a
// nonzero feature into zero or feed a nonfinite number to the model.
float ModelInputFloat(double value);

// The model's outputs for `raw` rows [N, features] (the model's feature
// order; `feature_names` the table columns they were read from, empty when
// the caller built them): Normalize, then Forward in evaluation mode.
// Blocking: call it on the model's device. Throws std::invalid_argument when
// the rows cannot be scaled as the model's were (NormalizeModelInput).
Tensor ModelOutputsForRows(IExecutableModel& model, const TrainingConfiguration& trained, const Tensor& raw,
                           const std::vector<std::string>& feature_names = {});

// Each row's class and class probabilities from the model's outputs
// [N, outputs], as TestExecutor reads them.
RowPredictions ClassesFromOutputs(const TrainingConfiguration& trained, const Tensor& outputs);
// When only decisions are needed, reuse one probability buffer for calibration.
std::vector<int> ClassIndicesFromOutputs(const TrainingConfiguration& trained, const Tensor& outputs);

}  // namespace cyxwiz
