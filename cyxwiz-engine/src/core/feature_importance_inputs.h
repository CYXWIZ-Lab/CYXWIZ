#pragma once

// Feature Importance on the active model (TOFIX145 G48): the model is fed
// every input it was trained on, by name and in training order, scaled by its
// own Normalize (model_input_normalization.h), as Run Test feeds it. The
// features picked in the panel are only the ones scored: the analyzer
// shuffles (or zeroes) those, the others keep each row's own values.

#include "executable_model.h"
#include "graph_compiler.h"

#include <cyxwiz/feature_importance.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace cyxwiz {

// Why the table cannot be measured with this model: a model input it lacks
// ("The table has no column x2, which the model reads"), rows the model's
// Normalize cannot scale, or a model that reads several pins. "" when ready.
// `model_inputs` in training order.
std::string ImportanceInputsRefusal(const TrainingConfiguration& trained, const std::vector<std::string>& model_inputs,
                                    const std::vector<std::string>& table_columns);

// The analyzer's forward pass: its rows hold the `scored` model inputs (in
// that order, raw); each row's other inputs come from `inputs` (raw rows,
// [rows][model inputs], the same rows in the same order); then the model's
// Normalize and the model (`names`: the table columns of `inputs`, in order,
// so Each column's values are checked against them). With `classes` (Accuracy
// scoring) each row's output
// is the class Run Test would give it, one-hot, so the analyzer's argmax is
// that class; else the model's outputs. Blocking; call it on the model's
// device.
FeatureImportanceAnalyzer::ModelForward ImportanceForward(std::shared_ptr<IExecutableModel> model,
                                                          const TrainingConfiguration& trained,
                                                          const std::vector<std::vector<double>>& inputs,
                                                          std::vector<size_t> scored, bool classes,
                                                          std::vector<std::string> names = {});

// What the panel's model inputs were worked out for: the active model
// (ActiveModelInfo::serial, new at each training run and checkpoint load), its
// training table and that table's columns (its schema object, new at each load).
struct ModelInputsSource {
    uint64_t serial = 0;
    std::string dataset;
    const void* schema = nullptr;
};

// Whether the model inputs are worked out again: another model (a model at the
// same address included), another table, the table loaded again, or none known
// yet (a checkpoint loaded before its Data Input was applied).
bool ModelInputsOutOfDate(const ModelInputsSource& known, const ModelInputsSource& now, bool inputs_known);

// The `scored` columns of `inputs`, the rows the analyzer takes.
std::vector<std::vector<double>> ScoredColumns(const std::vector<std::vector<double>>& inputs,
                                               const std::vector<size_t>& scored);

// A result over every model input (Weight-Based reads the whole first layer)
// kept to the `scored` inputs, ranked again.
FeatureImportanceResult ScoredImportance(FeatureImportanceResult all, const std::vector<size_t>& scored);

}  // namespace cyxwiz
