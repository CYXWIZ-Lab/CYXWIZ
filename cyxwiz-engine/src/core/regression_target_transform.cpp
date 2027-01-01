#include "regression_target_transform.h"

#include "preprocessing_state.h"

#include <cmath>
#include <utility>

namespace cyxwiz {
namespace {

bool ValidTargetScale(double mean, double scale) {
    return std::isfinite(mean) && std::isfinite(scale) && scale > 0.0;
}

}  // namespace

bool ResolveRegressionTargetTransform(
    RegressionTargetTransform& transform,
    std::string& error) {
    error.clear();
    transform.resolved = false;
    transform.offsets.clear();
    transform.scales.clear();

    if (!transform.enabled) {
        return true;
    }
    if (transform.operator_name != "StandardScaler") {
        error = "unsupported regression target transform operator '" +
                transform.operator_name + "'";
        return false;
    }
    if (transform.target_columns.empty()) {
        error = "regression target transform has no target columns";
        return false;
    }

    FittedPreprocessingState state;
    if (!LoadFittedPreprocessingState(
            transform.state_path, transform.operator_name, state, error)) {
        return false;
    }
    if (state.features.size() != transform.target_columns.size()) {
        error = "regression target state contains " +
                std::to_string(state.features.size()) +
                " column(s), but the compiled target width is " +
                std::to_string(transform.target_columns.size());
        return false;
    }

    // Publish only a complete set. A later column may be out of order or
    // invalid, even when the first columns matched the compiled targets.
    std::vector<double> offsets, scales;
    offsets.reserve(state.features.size());
    scales.reserve(state.features.size());
    for (size_t i = 0; i < state.features.size(); ++i) {
        const auto& feature = state.features[i];
        const auto& expected = transform.target_columns[i];
        if (feature.name != expected) {
            error = "regression target state column " + std::to_string(i) +
                    " is '" + feature.name + "', expected '" + expected +
                    "'. Refit the artifact with the exact ordered target columns.";
            return false;
        }
        const auto mean = feature.numeric_values.find("mean");
        const auto scale = feature.numeric_values.find("scale");
        if (mean == feature.numeric_values.end() ||
            scale == feature.numeric_values.end() ||
            !ValidTargetScale(mean->second, scale->second)) {
            error = "regression target state for column '" + feature.name +
                    "' has invalid mean/scale values";
            return false;
        }
        offsets.push_back(mean->second);
        scales.push_back(scale->second);
    }

    transform.offsets = std::move(offsets);
    transform.scales = std::move(scales);
    transform.resolved = true;
    return true;
}

bool ResolveRunTargetTransform(RegressionTargetTransform& transform, size_t width, std::string& error) {
    error.clear();
    if (!transform.resolved) {
        if (!ResolveRegressionTargetTransform(transform, error)) return false;
    } else if (transform.enabled) {
        // Supplied roles may already have resolved the artifact. Validate
        // that in-memory contract without reading a possibly changed file.
        if (!transform.IsResolvedForWidth(transform.target_columns.size())) {
            transform.resolved = false;
            error = "resolved target transform needs one mean and scale per target column";
            return false;
        }
        for (size_t i = 0; i < transform.scales.size(); ++i) {
            if (!ValidTargetScale(transform.offsets[i], transform.scales[i])) {
                transform.resolved = false;
                error = "regression target state for column '" + transform.target_columns[i] +
                        "' has invalid mean/scale values";
                return false;
            }
        }
    }
    if (!transform.IsResolvedForWidth(width)) {
        error = "resolved target transform width does not match model output";
        return false;
    }
    return true;
}

}  // namespace cyxwiz
