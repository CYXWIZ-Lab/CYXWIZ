#pragma once

#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

namespace cyxwiz {

// Declares the fitted transform used by a continuous training target. The
// materializer applies the forward transform; training and Test use this
// contract to report regression metrics in the original target units.
struct RegressionTargetTransform {
    bool enabled = false;
    bool resolved = false;
    int node_id = -1;
    std::string node_name;
    std::string operator_name;
    std::string state_path;
    std::vector<std::string> target_columns;
    std::vector<double> offsets;
    std::vector<double> scales;

    bool IsResolvedForWidth(size_t width) const {
        return !enabled ||
               (resolved && width > 0 && target_columns.size() == width &&
                offsets.size() == width && scales.size() == width);
    }

    double InverseValue(double value, size_t horizon) const {
        if (!enabled || !resolved || horizon >= scales.size()) {
            return value;
        }
        return value * scales[horizon] + offsets[horizon];
    }
};

// Loads and validates the fitted preprocessing state named by the compiled
// contract. Disabled contracts are accepted without I/O.
bool ResolveRegressionTargetTransform(
    RegressionTargetTransform& transform,
    std::string& error);

}  // namespace cyxwiz
