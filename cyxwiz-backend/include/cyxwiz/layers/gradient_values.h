// SPDX-License-Identifier: Apache-2.0
// Part of the CyxWiz plugin SDK (see cmake/sdk/NOTICE).
#pragma once

#include "../api_export.h"
#include "../tensor.h"

#include <initializer_list>
#include <vector>

namespace cyxwiz {

// Float32 zeros that take no memory until something reads their values: what a
// layer's gradients are before its first backward pass, and after a release.
CYXWIZ_API Tensor ZerosOnDemand(const std::vector<size_t>& shape);

// Puts such zeros in each tensor's place. A tensor without a shape stays as it is.
CYXWIZ_API void ReleaseGradientValues(std::initializer_list<Tensor*> gradients);
CYXWIZ_API void ReleaseGradientValues(std::vector<Tensor>& gradients);

// While one lives, the layers this thread makes start from ZerosOnDemand
// instead of random weights: a file gives them every weight, or only their
// shapes are read. A layer that gets no weights afterwards stays at zero.
class CYXWIZ_API WeightsFromFileScope {
public:
    WeightsFromFileScope();
    ~WeightsFromFileScope();
    WeightsFromFileScope(const WeightsFromFileScope&) = delete;
    WeightsFromFileScope& operator=(const WeightsFromFileScope&) = delete;
    static bool Active();
};

}  // namespace cyxwiz
