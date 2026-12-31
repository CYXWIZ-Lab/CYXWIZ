#pragma once

#include <cyxwiz/optimizer.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <map>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace pycyxwiz_bindings {

// pybind11 converts a map& to a temporary. Calling Step on that map advances
// the moments but discards every new weight. Keep the original Python Tensor
// objects, including references a caller holds outside the mapping.
template <class Optimizer>
void StepOptimizer(Optimizer& optimizer, pybind11::dict parameters,
                   const std::map<std::string, cyxwiz::Tensor>& gradients) {
    using cyxwiz::Tensor;
    std::map<std::string, Tensor> weights;
    std::vector<std::pair<Tensor*, Tensor*>> slots;
    std::unordered_set<Tensor*> seen;
    slots.reserve(parameters.size());
    for (const auto& item : parameters) {
        if (!pybind11::isinstance<pybind11::str>(item.first) || !pybind11::isinstance<Tensor>(item.second))
            throw pybind11::type_error("optimizer parameters must map strings to Tensor objects");
        auto* tensor = item.second.cast<Tensor*>();
        if (!seen.emplace(tensor).second)
            throw pybind11::value_error("one Tensor has multiple parameter names; combine its gradients first");
        const auto name = item.first.cast<std::string>();
        if (gradients.count(name)) slots.emplace_back(tensor, &weights[name]);
    }

    // The GIL stays held. Finish validation and allocations before borrowing
    // the buffers. Tensor moves never throw, including on the error path.
    const auto exchange = [&]() noexcept {
        for (const auto& [original, slot] : slots) std::swap(*original, *slot);
    };
    exchange();
    try {
        optimizer.Step(weights, gradients);
    } catch (...) {
        exchange();
        throw;
    }
    exchange();
}

}  // namespace pycyxwiz_bindings
