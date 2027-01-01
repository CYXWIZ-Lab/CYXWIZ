#pragma once

// Where a runtime that runs a plan gets the model's weights: one source for a
// built model, one for a package file. The runtime knows neither.

#include "core/text_runtime/text_plan.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace cyxwiz {

class SequentialModel;

// Takes one weight: `count` numbers row after row, the last dimension of
// `shape` changing fastest. They are good until the call returns.
using TakeTextWeight = std::function<void(const std::string& name, const std::vector<size_t>& shape,
                                          const float* numbers, size_t count)>;

// Gives the weights the plan names, one at a time, in any order; a weight the
// source does not have is not given. Throws with words for a user.
using TextWeights = std::function<void(const TextPlan& plan, const TakeTextWeight& take)>;

// What the layers hold now. Uses `model` and does not own it.
TextWeights WeightsOfModel(SequentialModel& model);

// What a .cyxmodel file holds, each weight checked by its SHA-256, without
// ArrayFire. `package` is the path as the package readers take it.
TextWeights WeightsOfPackage(std::string package);

// The memory the model's own weights take, from its layers' settings: none is
// read or copied, and one that two layers share counts once. 0: not known (the
// model has no plan, or asking its layers failed). Never throws.
uint64_t WeightBytesOf(const SequentialModel& model);

}  // namespace cyxwiz
