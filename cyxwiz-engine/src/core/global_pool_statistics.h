#pragma once

// What a Global Avg / Max Pool gives per feature (TOFIX251 251.10a): Global
// Max Pool the maximum; Global Avg Pool its "statistics" parameter, "mean"
// (absent: mean, as every graph saved before it) or "mean_std" (statistics
// pooling: the means, then the standard deviations, twice the features).

#include "graph_model.h"

#include <cyxwiz/layers/pooling.h>

#include <map>
#include <stdexcept>
#include <string>

namespace cyxwiz {

// The standard deviation's epsilon of the mean + std statistics: inside the
// root, sqrt(variance + 1e-5), as BatchNorm and LayerNorm. The layer, the
// PyTorch export and the node's hover say the same number.
inline constexpr float kSequencePoolStdEpsilon = 1e-5f;
inline constexpr const char* kSequencePoolStdEpsilonText = "1e-5";

// Throws std::invalid_argument naming a value it does not know.
inline SequencePoolStatistic GlobalPoolStatistic(gui::NodeType type,
                                                 const std::map<std::string, std::string>& parameters) {
    if (type == gui::NodeType::GlobalMaxPool) return SequencePoolStatistic::Max;
    const auto it = parameters.find("statistics");
    if (it == parameters.end() || it->second.empty() || it->second == "mean") return SequencePoolStatistic::Mean;
    if (it->second == "mean_std") return SequencePoolStatistic::MeanStd;
    throw std::invalid_argument("statistics must be mean or mean_std, not '" + it->second + "'");
}

// The statistic, or Mean when the value is not known (the compiler reports it).
inline SequencePoolStatistic GlobalPoolStatisticOr(gui::NodeType type,
                                                   const std::map<std::string, std::string>& parameters) {
    try {
        return GlobalPoolStatistic(type, parameters);
    } catch (const std::invalid_argument&) {
        return SequencePoolStatistic::Mean;
    }
}

// A Global Avg Pool set to mean + std: it gives twice its input's features.
inline bool GivesMeanAndStd(gui::NodeType type, const std::map<std::string, std::string>& parameters) {
    return type == gui::NodeType::GlobalAvgPool &&
           GlobalPoolStatisticOr(type, parameters) == SequencePoolStatistic::MeanStd;
}

}  // namespace cyxwiz
