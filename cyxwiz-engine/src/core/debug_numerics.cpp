#include "debug_numerics.h"
#include "loss_node_types.h"

#include "algorithms/arrayfire_eval.h"
#include "algorithms/arrayfire_host_values.h"  // DeviceHasDouble, MaterializeArrayFireToHost

#include <arrayfire.h>

#include <algorithm>
#include <cmath>
#include <limits>

namespace cyxwiz {

namespace {

bool PrefixMatches(const std::vector<size_t>& prediction,
                   const std::vector<size_t>& target,
                   size_t target_rank) {
    if (prediction.size() < target_rank || target.size() < target_rank) {
        return false;
    }
    return std::equal(target.begin(), target.begin() + target_rank,
                      prediction.begin());
}

bool IsClassIndexLoss(gui::NodeType loss_type) {
    return loss_type == gui::NodeType::CrossEntropyLoss ||
           loss_type == gui::NodeType::FocalLoss ||
           loss_type == gui::NodeType::NLLLoss ||
           loss_type == gui::NodeType::AngularMarginLoss ||
           loss_type == gui::NodeType::PreferencePairLoss;
}

} // namespace

DebugTensorNumericSummary ScanDebugTensorNumerics(
    const Tensor& tensor,
    gui::NodeType producer_type) {
    DebugTensorNumericSummary summary;
    if (tensor.GetDataType() != DataType::Float32) {
        return summary;
    }

    summary.available = true;
    summary.element_count = tensor.NumElements();

    const bool element_saturation =
        producer_type == gui::NodeType::Sigmoid ||
        producer_type == gui::NodeType::Tanh ||
        producer_type == gui::NodeType::ReLU;
    if (producer_type == gui::NodeType::Sigmoid) {
        summary.saturation_summary_available = true;
        summary.saturation_definition =
            "output <= 0.01 or output >= 0.99";
    } else if (producer_type == gui::NodeType::Tanh) {
        summary.saturation_summary_available = true;
        summary.saturation_definition = "abs(output) >= 0.99";
    } else if (producer_type == gui::NodeType::ReLU) {
        summary.saturation_summary_available = true;
        summary.saturation_definition = "output <= 0.0";
    } else if (producer_type == gui::NodeType::Softmax) {
        summary.saturation_summary_available = true;
        summary.saturation_definition =
            "row maximum probability >= 0.999";
    }
    size_t softmax_rows = 0;
    size_t class_count = 0;
    if (producer_type == gui::NodeType::Softmax && !tensor.Shape().empty()) {
        class_count = tensor.Shape().back();
        if (class_count > 0 && summary.element_count % class_count == 0) {
            softmax_rows = summary.element_count / class_count;
        } else {
            summary.saturation_summary_available = false;
            summary.saturation_definition.clear();
        }
    }
    if (summary.element_count == 0) {
        return summary;
    }

    const af::array values = af::flat(tensor.GetArray());
    const float infinity = std::numeric_limits<float>::infinity();
    const af::array finite = !(af::isNaN(values) || af::isInf(values));

    // Let ArrayFire compile the four masks together on first use. Bound
    // simultaneous b8 temporaries to 4 MiB for large weights and gradients.
    af::array masks[] = {
        af::isNaN(values),
        af::isInf(values),
        values == 0.0f,
        finite && af::abs(values) >= static_cast<float>(kDebugExplodingAbsoluteThreshold),
    };
    if (summary.element_count <= 1024 * 1024) EvalArrays(masks[0], masks[1], masks[2], masks[3]);
    // Release each full mask as soon as its scalar count is available.
    for (auto& mask : masks) mask = af::count(mask);
    af::array joined_counts = af::join(0, masks[0], masks[1], masks[2], masks[3]);
    if (element_saturation) {
        const af::array candidate =
            producer_type == gui::NodeType::Sigmoid ? (values <= 0.01f || values >= 0.99f)
            : producer_type == gui::NodeType::Tanh  ? af::abs(values) >= 0.99f
                                                    : values <= 0.0f;
        joined_counts = af::join(0, joined_counts, af::count(finite && candidate));
    } else if (softmax_rows > 0) {
        // Rows are the row-major leading axes, the classes the last.
        const af::array rows = af::moddims(tensor.GetRowMajorFlatArray(), static_cast<dim_t>(class_count),
                                           static_cast<dim_t>(softmax_rows));
        const af::array row_maximum =
            af::max(af::select(af::isNaN(rows) || af::isInf(rows), -infinity, rows), 0);
        joined_counts = af::join(0, joined_counts,
                                 af::count(row_maximum >= static_cast<float>(kDebugSoftmaxProbabilityThreshold)));
    }
    std::vector<unsigned> count_values(joined_counts.elements());
    MaterializeArrayFireToHost(joined_counts.as(u32), count_values.data(), ArrayFireHostSyncCategory::DebugSampleDump,
                               "ScanDebugTensorNumerics", "arrayfire_aggregate_vector", "bounded_debug_readback",
                               "numeric counts");
    summary.nan_count = count_values[0];
    summary.inf_count = count_values[1];
    summary.finite_count = summary.element_count - summary.nan_count - summary.inf_count;
    summary.zero_count = count_values[2];
    summary.exploding_count = count_values[3];
    if (count_values.size() > 4) {
        summary.saturation_candidate_count = count_values[4];
        summary.saturation_observation_count = element_saturation ? summary.finite_count : softmax_rows;
    }

    if (summary.finite_count > 0) {
        // The counts are already available. Avoid compiling three masking
        // operations for the usual all-finite sample. Invalids contribute
        // zero to sums, but must never introduce a zero into the range.
        const bool all_finite = summary.finite_count == summary.element_count;
        const af::dtype precision = DeviceHasDouble() ? f64 : f32;
        const af::array kept = (all_finite ? values : af::select(finite, values, 0.0f)).as(precision);
        const af::array low = af::min(all_finite ? values : af::select(finite, values, infinity));
        const af::array high = af::max(all_finite ? values : af::select(finite, values, -infinity));
        const af::array aggregates = af::join(0, af::sum(kept), af::sum(kept * kept),
                                              low.as(precision), high.as(precision));
        std::vector<double> host(4);
        if (precision == f64) {
            MaterializeArrayFireToHost(aggregates, host.data(), ArrayFireHostSyncCategory::DebugSampleDump,
                                       "ScanDebugTensorNumerics", "arrayfire_aggregate_vector",
                                       "bounded_debug_readback", "numeric sums and range");
        } else {
            std::vector<float> narrow(host.size());
            MaterializeArrayFireToHost(aggregates, narrow.data(), ArrayFireHostSyncCategory::DebugSampleDump,
                                       "ScanDebugTensorNumerics", "arrayfire_aggregate_vector",
                                       "bounded_debug_readback", "numeric sums and range");
            std::copy(narrow.begin(), narrow.end(), host.begin());
        }
        summary.mean = host[0] / static_cast<double>(summary.finite_count);
        summary.l2_norm = std::sqrt(host[1]);
        summary.minimum = host[2];
        summary.maximum = host[3];
        summary.maximum_absolute = std::max(std::abs(summary.minimum), std::abs(summary.maximum));
    }

    if (summary.saturation_observation_count > 0) {
        summary.saturation_candidate_ratio =
            static_cast<double>(summary.saturation_candidate_count) /
            static_cast<double>(summary.saturation_observation_count);
        summary.saturation_candidate =
            summary.saturation_candidate_ratio >=
            kDebugActivationSaturationRatioThreshold;
    }
    summary.dead_relu_candidate =
        producer_type == gui::NodeType::ReLU && summary.finite_count > 0 &&
        static_cast<double>(summary.zero_count) /
                static_cast<double>(summary.finite_count) >=
            kDebugDeadReluZeroRatioThreshold;
    summary.softmax_saturation_candidate =
        producer_type == gui::NodeType::Softmax &&
        summary.saturation_candidate;
    return summary;
}

void MergeDebugTensorNumerics(DebugTensorNumericSummary& aggregate,
                              const DebugTensorNumericSummary& sample) {
    if (!sample.available) {
        return;
    }
    if (!aggregate.available) {
        aggregate = sample;
        aggregate.saturation_summary_available = false;
        aggregate.saturation_definition.clear();
        aggregate.saturation_candidate_count = 0;
        aggregate.saturation_observation_count = 0;
        aggregate.saturation_candidate_ratio = 0.0;
        aggregate.saturation_candidate = false;
        aggregate.dead_relu_candidate = false;
        aggregate.softmax_saturation_candidate = false;
        return;
    }

    const size_t old_finite_count = aggregate.finite_count;
    const long double combined_sum =
        static_cast<long double>(aggregate.mean) * old_finite_count +
        static_cast<long double>(sample.mean) * sample.finite_count;
    const long double combined_squares =
        static_cast<long double>(aggregate.l2_norm) * aggregate.l2_norm +
        static_cast<long double>(sample.l2_norm) * sample.l2_norm;
    aggregate.element_count += sample.element_count;
    aggregate.finite_count += sample.finite_count;
    aggregate.nan_count += sample.nan_count;
    aggregate.inf_count += sample.inf_count;
    aggregate.zero_count += sample.zero_count;
    aggregate.exploding_count += sample.exploding_count;
    if (sample.finite_count > 0) {
        if (old_finite_count == 0) {
            aggregate.minimum = sample.minimum;
            aggregate.maximum = sample.maximum;
        } else {
            aggregate.minimum = std::min(aggregate.minimum, sample.minimum);
            aggregate.maximum = std::max(aggregate.maximum, sample.maximum);
        }
        aggregate.maximum_absolute = std::max(
            aggregate.maximum_absolute, sample.maximum_absolute);
    }
    if (aggregate.finite_count > 0) {
        aggregate.mean = static_cast<double>(
            combined_sum /
            static_cast<long double>(aggregate.finite_count));
        aggregate.l2_norm = std::sqrt(
            static_cast<double>(combined_squares));
    }
}

void AttachDebugNumericsPayload(DebugTraceRecord& trace,
                                const DebugTensorNumericSummary& summary,
                                const std::string& subject) {
    auto& payload = trace.payload;
    payload["numerics_schema"] = kDebugNumericsSchema;
    payload["numeric_summary_available"] = summary.available;
    payload["numeric_subject"] = subject;
    payload["numeric_host_read_performed"] = summary.available;
    payload["numeric_values_included"] = false;
    payload["numeric_summary_scope"] = "device_reduction_bounded_readback";
    if (!summary.available) {
        payload["numeric_summary_reason"] =
            "The tensor is not Float32 or was unavailable.";
        return;
    }
    payload["numeric_element_count"] = summary.element_count;
    payload["numeric_finite_count"] = summary.finite_count;
    payload["numeric_nan_count"] = summary.nan_count;
    payload["numeric_inf_count"] = summary.inf_count;
    payload["numeric_zero_count"] = summary.zero_count;
    payload["numeric_zero_ratio"] = summary.finite_count > 0
        ? static_cast<double>(summary.zero_count) /
            static_cast<double>(summary.finite_count)
        : 0.0;
    payload["numeric_exploding_count"] = summary.exploding_count;
    payload["numeric_exploding_abs_threshold"] =
        kDebugExplodingAbsoluteThreshold;
    payload["numeric_exploding_values"] = summary.exploding_count > 0;
    if (summary.finite_count > 0) {
        payload["numeric_min"] = summary.minimum;
        payload["numeric_max"] = summary.maximum;
        payload["numeric_mean"] = summary.mean;
        payload["numeric_max_abs"] = summary.maximum_absolute;
        payload["numeric_l2_norm"] = summary.l2_norm;
    }
    payload["saturation_summary_available"] =
        summary.saturation_summary_available;
    if (summary.saturation_summary_available) {
        payload["saturation_definition"] =
            summary.saturation_definition;
        payload["saturation_candidate_count"] =
            summary.saturation_candidate_count;
        payload["saturation_observation_count"] =
            summary.saturation_observation_count;
        payload["saturation_candidate_ratio"] =
            summary.saturation_candidate_ratio;
        payload["saturation_ratio_threshold"] =
            kDebugActivationSaturationRatioThreshold;
        payload["saturation_candidate"] =
            summary.saturation_candidate;
        payload["dead_relu_candidate"] =
            summary.dead_relu_candidate;
        payload["dead_relu_zero_ratio_threshold"] =
            kDebugDeadReluZeroRatioThreshold;
        payload["softmax_saturation_candidate"] =
            summary.softmax_saturation_candidate;
        payload["softmax_probability_threshold"] =
            kDebugSoftmaxProbabilityThreshold;
    }
}

void DebugLossBatch::Attach(DebugTraceRecord& record) const {
    if (!rows) return;
    record.payload["comparison_rows"] = rows;
    record.payload["event_count"] = events;
    record.payload["gradient_check_available"] = unavailable.empty();
    if (!unavailable.empty()) record.payload["gradient_check_reason"] = unavailable;
}

DebugLossBatch InspectDebugLossBatch(gui::NodeType loss_type, const Tensor& targets) {
    DebugLossBatch batch;
    if (!IsTimeToEventLossType(loss_type)) return batch;
    const auto& shape = targets.Shape();
    if (shape.size() != 2 || shape[1] != 2 || !shape[0] || targets.GetDataType() != DataType::Float32)
        return batch;  // The loss reports the invalid input.
    batch.rows = shape[0];
    // The earliest event has the largest risk set. Breslow includes tied
    // times. Only these two aggregate counts cross the device boundary.
    const auto pairs = af::moddims(targets.GetRowMajorFlatArray(), 2, static_cast<dim_t>(batch.rows));
    const auto times = af::flat(pairs.row(0));
    const auto events = af::flat(pairs.row(1)) == 1.0f;
    const auto first = af::min(af::select(events, times, std::numeric_limits<float>::infinity()), 0);
    const auto counts = af::join(0, af::count(events, 0),
                                 af::count(times >= af::tile(first, static_cast<unsigned>(batch.rows)), 0));
    unsigned host[2]{};
    MaterializeArrayFireToHost(counts.as(u32), host, ArrayFireHostSyncCategory::DebugSampleDump,
                               "InspectDebugLossBatch", "arrayfire_aggregate_vector", "bounded_debug_readback",
                               "event and risk set counts");
    batch.events = host[0];
    if (batch.rows == 1) batch.unavailable = "One row cannot test a loss that compares rows.";
    else if (!batch.events) batch.unavailable = "This batch has no observed events.";
    else if (host[1] < 2) batch.unavailable = "No other row was at risk at an observed event.";
    return batch;
}

DebugPredictionTargetCompatibility CheckDebugPredictionTargetShapes(
    const std::vector<size_t>& prediction_shape,
    const std::vector<size_t>& target_shape,
    gui::NodeType loss_type) {
    DebugPredictionTargetCompatibility result;
    if (prediction_shape.empty() || target_shape.empty()) {
        result.reason = "Prediction or target shape is unavailable.";
        return result;
    }
    result.available = true;
    if (IsTimeToEventLossType(loss_type)) {
        result.compatible = prediction_shape.front() > 0 &&
            (prediction_shape.size() == 1 || (prediction_shape.size() == 2 && prediction_shape[1] == 1)) &&
            target_shape.size() == 2 && target_shape[0] == prediction_shape[0] && target_shape[1] == 2;
        result.reason = result.compatible ? "One log risk and a duration and event for each row."
                                         : "Expected one score [B] or [B, 1] and targets [B, 2] with the same B.";
        return result;
    }
    if (prediction_shape == target_shape) {
        result.compatible = true;
        result.reason = "Prediction and target shapes match exactly.";
        return result;
    }

    if (IsClassIndexLoss(loss_type) && prediction_shape.size() >= 2) {
        const size_t expected_target_rank = prediction_shape.size() - 1;
        if (target_shape.size() == expected_target_rank &&
            PrefixMatches(prediction_shape, target_shape,
                          expected_target_rank)) {
            result.compatible = true;
            result.reason =
                "Class-index target shape matches the logits prefix.";
            return result;
        }
        if (target_shape.size() == prediction_shape.size() &&
            target_shape.back() == 1 &&
            PrefixMatches(prediction_shape, target_shape,
                          expected_target_rank)) {
            result.compatible = true;
            result.reason =
                "Singleton class-index target shape matches the logits prefix.";
            return result;
        }
    }

    if ((loss_type == gui::NodeType::BCELoss ||
         loss_type == gui::NodeType::BCEWithLogits) &&
        prediction_shape.size() == target_shape.size() + 1 &&
        prediction_shape.back() == 1 &&
        PrefixMatches(prediction_shape, target_shape, target_shape.size())) {
        result.compatible = true;
        result.reason =
            "Scalar binary targets match a singleton prediction width.";
        return result;
    }

    result.reason =
        "Prediction and target shapes are incompatible for the configured loss.";
    return result;
}

} // namespace cyxwiz
