#pragma once

#include "debug_trace_record.h"
#include "model_builder.h"
#include "graph_model.h"

#include <cstddef>
#include <string>
#include <vector>

namespace cyxwiz {

class DebugLossMetricExplainer {
public:
    static constexpr const char* kSchema =
        "cyxwiz.debug.loss_metric_explanation.v1";
    static constexpr size_t kMaxRows = 64;
    static constexpr size_t kMaxParametersPerRow = 16;
    static constexpr size_t kMaxClassWeights = 32;

    // `labels`: the label policy the Local Debug step's loss used (its
    // sample's data; TOFIX242 2.4e): Cross Entropy's balanced class weights
    // are shown from it, as the step used them; null: the compiled settings'
    // (balanced has none without a Train part to count).
    DebugTraceRecord BuildTrace(
        const std::string& run_id,
        const TrainingConfiguration& config,
        const std::vector<gui::MLNode>& nodes,
        const std::vector<DebugTraceRecord>& traces,
        const LabelPolicy* labels = nullptr) const;

    // A loss row's class weights in words for the Loss & metrics view: each
    // weight with its class name when the row has the names ("class
    // weights: delta 0.825, east 0.825"), else by class number ("class
    // weights: 0.6, 3"), ", ..." past the shown ones; "class weights: none"
    // when the loss uses none.
    static std::string DescribeClassWeights(const nlohmann::json& row);
};

} // namespace cyxwiz
