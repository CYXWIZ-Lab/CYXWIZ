#pragma once

#include "debug_trace_record.h"
#include "graph_model.h"

#include <cyxwiz/tensor.h>

#include <cstddef>
#include <string>
#include <vector>

namespace cyxwiz {

inline constexpr const char* kDebugNumericsSchema =
    "cyxwiz.debug.numerics.v1";
inline constexpr double kDebugExplodingAbsoluteThreshold = 1.0e6;
inline constexpr double kDebugDeadReluZeroRatioThreshold = 0.99;
inline constexpr double kDebugActivationSaturationRatioThreshold = 0.95;
inline constexpr double kDebugSoftmaxProbabilityThreshold = 0.999;

struct DebugTensorNumericSummary {
    bool available = false;
    size_t element_count = 0;
    size_t finite_count = 0;
    size_t nan_count = 0;
    size_t inf_count = 0;
    size_t zero_count = 0;
    size_t exploding_count = 0;
    double minimum = 0.0;
    double maximum = 0.0;
    double mean = 0.0;
    double maximum_absolute = 0.0;
    double l2_norm = 0.0;

    bool saturation_summary_available = false;
    std::string saturation_definition;
    size_t saturation_candidate_count = 0;
    size_t saturation_observation_count = 0;
    double saturation_candidate_ratio = 0.0;
    bool saturation_candidate = false;
    bool dead_relu_candidate = false;
    bool softmax_saturation_candidate = false;
};

// Evidence for a row-comparing loss on the actual Local or Smoke batch.
// No source rows or target values are retained.
struct DebugLossBatch {
    static std::string CoxIssue(size_t rows, size_t events, size_t largest_risk_set) {
        if (rows == 1) return "One row cannot test a loss that compares rows.";
        if (!events) return "This batch has no observed events.";
        if (largest_risk_set < 2) return "No other row was at risk at an observed event.";
        return {};
    }
    size_t rows = 0;
    size_t events = 0;
    std::string unavailable;
    void Attach(DebugTraceRecord& record) const;
};

DebugLossBatch InspectDebugLossBatch(gui::NodeType loss_type, const Tensor& targets);

struct DebugPredictionTargetCompatibility {
    bool available = false;
    bool compatible = false;
    std::string reason;
};

DebugTensorNumericSummary ScanDebugTensorNumerics(
    const Tensor& tensor,
    gui::NodeType producer_type);

void MergeDebugTensorNumerics(DebugTensorNumericSummary& aggregate,
                              const DebugTensorNumericSummary& sample);

void AttachDebugNumericsPayload(DebugTraceRecord& trace,
                                const DebugTensorNumericSummary& summary,
                                const std::string& subject);

DebugPredictionTargetCompatibility CheckDebugPredictionTargetShapes(
    const std::vector<size_t>& prediction_shape,
    const std::vector<size_t>& target_shape,
    gui::NodeType loss_type);

} // namespace cyxwiz
