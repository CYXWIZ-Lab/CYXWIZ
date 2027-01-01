#pragma once

// The graph's Normalize applied to raw rows outside training (TOFIX134
// decision boundary slice S2, TOFIX145 G48): the one place rows the model
// never saw in a batch (a decision boundary's grid, Feature Importance's
// table, Explain's baseline) are scaled as the batchers scale a batch.
// Always the trained model's own preprocessing (its evaluation config): the
// values typed into Normalize, or the ones it measured on the training rows
// and keeps with the model (normalize_from_training.h). The batchers keep
// their own per-batch loop; test_model_input_normalization ties the two.
//
// The batchers' rules: no Normalize leaves the rows as they are; a std it
// cannot divide by (0 or below) divides by 1, the mean still subtracted
// (NormalizeDivisor, normalize_divisor.h); one pair per feature column when
// the model measured Each column (a table's), one value per channel only with
// channel values and an image-shaped input ([H, W, C], the channel last),
// else one pair for every value.

#include "graph_compiler.h"

#include <cyxwiz/tensor.h>

#include <cstddef>
#include <string>
#include <vector>

namespace cyxwiz {

// Why the rows cannot be scaled as the model's were: Normalize measures from
// the training rows and the model kept no measured values. "" when ready.
std::string ModelInputNormalizationRefusal(const GraphPreprocessingConfig& trained);

// `raw` Float32 rows [N, features] (row-major, the model's feature order) scaled by
// the model's Normalize, on the device. `feature_names`: the columns the
// rows were read from, in order, when the caller read them from a table
// (empty: rows the caller built in the model's own order). Throws
// std::invalid_argument with the refusal when ModelInputNormalizationRefusal
// is not empty, for an incompatible table or channel layout, nonfinite means,
// or when the model keeps a pair per column for another number
// of features or for other columns (ColumnNamesChange, normalize_divisor.h).
Tensor NormalizeModelInput(const Tensor& raw, const GraphPreprocessingConfig& trained,
                           const std::vector<size_t>& input_shape, const std::vector<std::string>& feature_names = {});

}  // namespace cyxwiz
