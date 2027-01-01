#pragma once

// Raw table rows at /v1/predict are the model's feature columns before
// Normalize. Their order comes from the training batcher, never a live
// dataset or the order in which JSON properties happen to arrive.
#include "graph_compiler.h"
#include "model_row_prediction.h"
#include "normalize_from_training.h"
#include "table_feature_order.h"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace cyxwiz {

struct TableInputContract {
    size_t width = 0;
    std::vector<std::string> feature_names;  // empty when only positional input is known
    GraphPreprocessingConfig preprocessing;
};

// Old packages recorded only measured statistics. Each-column statistics
// identify a table and its width. A shared mean alone could also be an image.
// A malformed declaration must never silently turn into unscaled raw input.
inline std::optional<TableInputContract> TableInputContractFromMetadata(
    const std::map<std::string, std::string>& metadata) {
    const auto table = metadata.find("table_input");
    const auto measured = metadata.find("normalization");
    const bool legacy = table == metadata.end();
    if (legacy && measured == metadata.end()) return std::nullopt;

    TableInputContract result;
    auto& pre = result.preprocessing;
    std::string mode = "training";
    try {
        if (!legacy) {
            const auto j = nlohmann::json::parse(table->second);
            const auto& version = j.at("version");
            if (!version.is_number_unsigned() || version.get<uint64_t>() != 1)
                throw std::invalid_argument("Unsupported table_input version");
            const auto& width = j.at("width");
            if (!width.is_number_unsigned() || !width.get<uint64_t>() ||
                width.get<uint64_t>() > (std::numeric_limits<size_t>::max)() / sizeof(float))
                throw std::invalid_argument("Invalid table_input width");
            result.width = width.get<size_t>();
            result.feature_names = j.at("feature_names").get<std::vector<std::string>>();
            mode = j.at("normalization").get<std::string>();
            if (mode == "same") {
                const auto scalar = [&](const char* key) {
                    const auto& field = j.at(key);
                    if (!field.is_number()) throw std::invalid_argument("Expected a numeric table_input Normalize value");
                    return ModelInputFloat(field.get<double>());
                };
                pre.has_normalization = true;
                pre.norm_mean = scalar("mean");
                pre.norm_std = scalar("std");
                if (pre.norm_std <= 0.0f) throw std::invalid_argument("table_input std must be above zero");
            } else if ((mode != "none" && mode != "training") || j.contains("mean") || j.contains("std")) {
                throw std::invalid_argument("Invalid table_input normalization");
            }
        }
    } catch (const nlohmann::json::exception& e) {
        throw std::invalid_argument(std::string("Invalid table_input metadata: ") + e.what());
    }
    if ((mode == "training") != (measured != metadata.end()))
        throw std::invalid_argument("table_input normalization disagrees with the saved training statistics");
    if (mode == "training") {
        std::string error;
        if (!RestoreNormalization(measured->second, pre, &error))
            throw std::invalid_argument("Invalid saved table normalization: " + error);
        if (legacy && !pre.norm_per_column) return std::nullopt;
        if (pre.norm_per_channel) throw std::invalid_argument("table_input cannot use image channel statistics");
        if (pre.norm_per_column) {
            if (legacy) result.width = pre.norm_channel_mean.size();
            if (result.width != pre.norm_channel_mean.size())
                throw std::invalid_argument("table_input width differs from the saved Normalize columns");
            if (result.feature_names.empty()) result.feature_names = pre.norm_channel_names;
            CheckTableFeatureOrder(pre.norm_channel_names, result.feature_names, "table_input");
        }
    }
    if (!result.feature_names.empty()) {
        if (result.feature_names.size() != result.width)
            throw std::invalid_argument("table_input needs one name per feature");
        std::unordered_set<std::string_view> names;
        for (const auto& name : result.feature_names)
            if (name.empty() || !names.insert(name).second)
                throw std::invalid_argument("table_input feature names must be nonempty and unique");
    }
    return result;
}

}  // namespace cyxwiz
