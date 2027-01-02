#include "metric_accumulator.h"

#include "algorithms/arrayfire_host_materialization.h"
#include "algorithms/arrayfire_host_values.h"  // DeviceHasDouble, HostValuesToDevice, DeviceError

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace cyxwiz {

namespace {

af::dtype ComputeType() { return DeviceHasDouble() ? f64 : f32; }

constexpr uint64_t kExactFloatCount = uint64_t{1} << std::numeric_limits<float>::digits;

uint64_t CheckedCount(uint64_t current, uint64_t added) {
    if (added > (std::numeric_limits<uint64_t>::max)() - current) {
        throw std::overflow_error("MetricAccumulator: decision count exceeds the pass limit");
    }
    return current + added;
}

af::array Scalar(const Tensor& value, const char* what, af::dtype type) {
    if (value.NumElements() != 1) {
        throw std::invalid_argument(std::string("MetricAccumulator: the ") + what + " is not one value (" +
                                    std::to_string(value.NumElements()) + ")");
    }
    return value.GetSemanticArray().as(type);
}

// Sums and decision counts both store a prefix of one, two or four
// values. A scalar must never broadcast into a later slot.
af::array AddPrefixes(const af::array& prior, const af::array& values) {
    if (prior.elements() == values.elements()) return prior + values;
    const bool growing = values.elements() > prior.elements();
    const af::array& prefix = growing ? prior : values;
    const af::array& full = growing ? values : prior;
    const af::array padded = af::join(0, prefix, af::constant(0, full.elements() - prefix.elements(), full.type()));
    return growing ? padded + values : prior + padded;
}

}  // namespace

double MetricTotals::Loss(Reduction reduction) const {
    if (reduction == Reduction::Sum) return loss_sum;
    // Device weights can overflow in Float32 before the weighted loss does.
    if (!std::isfinite(weight_sum)) return std::numeric_limits<double>::quiet_NaN();
    return weight_sum > 0.0 ? loss_sum / weight_sum : 0.0;
}

double MetricTotals::Rmse() const {
    return regression_values > 0 ? std::sqrt(squared_error_sum / static_cast<double>(regression_values)) : 0.0;
}

void MetricAccumulator::AddSums(const af::array& values) {
    af::array next = has_sums_ ? AddPrefixes(sums_, values) : values;
    next.eval();
    sums_ = next;
    has_sums_ = true;
}

void MetricAccumulator::AddLoss(const Tensor& loss, const Tensor* device_weight, float host_weight) {
    try {
        const af::dtype type = ComputeType();
        const af::array value = Scalar(loss, "loss", type);
        if (!device_weight) {
            if (!std::isfinite(host_weight) || host_weight < 0.0f) {
                throw std::invalid_argument("MetricAccumulator: a loss weight must be finite and not negative");
            }
            // Only the numerator lives on the device. Sum needs no scaling.
            AddSums(host_weight == 1.f ? value : value * static_cast<double>(host_weight));
            host_weight_sum_ += host_weight;
        } else {
            const af::array weight = Scalar(*device_weight, "loss weight", type);
            // Ignore 0/0 from an empty mean. Infinities and invalid losses
            // with positive mass must still reach the pass's finite check.
            const af::array weighted = af::select((weight == 0.0) && af::isNaN(value), 0.0, value * weight);
            if (has_sums_ && sums_.elements() == 4) {
                AddSums(af::join(0, weighted, weight, af::constant(0.0, 2, type)));
            } else {
                AddSums(af::join(0, weighted, weight));
            }
        }
    } catch (const af::exception& e) {
        throw std::runtime_error(DeviceError("MetricAccumulator::AddLoss", e));
    }
    ++batches_;
}

void MetricAccumulator::AddCounts(const af::array& counts) {
    if (counts.elements() != 2 && counts.elements() != 4) {
        throw std::invalid_argument("MetricAccumulator: counts are [correct, total] or [correct, total, outside, "
                                    "non-finite], not " + std::to_string(counts.elements()) + " values");
    }
    AccumulateCounts(counts, 0);
}

void MetricAccumulator::AccumulateCounts(const af::array& counts, uint64_t known_total) {
    const uint64_t total = CheckedCount(host_total_, known_total);
    try {
        // CountRows already reduced a bounded number of 0/1 decisions.
        // Their sum stays exact through 2^24. Avoid compiling a scalar
        // cast on first use. Promote BEFORE a larger or mixed addition.
        const bool exact = counts.elements() == 1 && counts.type() == f32 && total <= kExactFloatCount &&
                           (!has_counts_ || counts_.type() == f32);
        const auto type = exact ? f32 : s64;
        const af::array values = af::flat(counts).as(type);
        af::array next = has_counts_ ? AddPrefixes(counts_.as(type), values) : values;
        next.eval();
        counts_ = next;
        has_counts_ = true;
        host_total_ = total;
    } catch (const af::exception& e) {
        throw std::runtime_error(DeviceError("MetricAccumulator::AddCounts", e));
    }
}

void MetricAccumulator::AddHostCounts(uint64_t correct, uint64_t total) {
    const uint64_t next_correct = CheckedCount(host_correct_, correct);
    host_total_ = CheckedCount(host_total_, total);
    host_correct_ = next_correct;
}

void MetricAccumulator::AddRegression(const Tensor& predictions, const Tensor& targets, size_t rows, size_t width,
                                      const RegressionTargetTransform& transform) {
    if (rows == 0 || width == 0) return;
    if (rows > (std::numeric_limits<size_t>::max)() / width) {
        throw std::overflow_error("MetricAccumulator: regression shape exceeds the element limit");
    }
    const size_t elements = rows * width;
    if (elements > static_cast<size_t>((std::numeric_limits<dim_t>::max)()) ||
        elements > (std::numeric_limits<uint64_t>::max)() - regression_values_) {
        throw std::overflow_error("MetricAccumulator: regression value count exceeds the device or pass limit");
    }
    const bool scaled = transform.enabled && transform.resolved && transform.scales.size() == width;
    if (scaled && rows > (std::numeric_limits<unsigned>::max)()) {
        throw std::overflow_error("MetricAccumulator: regression scale repeats exceed the ArrayFire tile limit");
    }
    const auto as_rows = [rows, width, elements](const Tensor& values, const char* what) {
        if (values.NumElements() != elements) {
            throw std::invalid_argument(std::string("MetricAccumulator: regression ") + what + " hold " +
                                        std::to_string(values.NumElements()) + " values, expected " +
                                        std::to_string(rows) + " x " + std::to_string(width));
        }
        const auto& shape = values.Shape();
        if (shape.size() == 2 && shape[0] == rows && shape[1] == width) {
            return values.GetArrayRowMajor2D().as(ComputeType());
        }
        return values.Reshape({rows, width}).GetArrayRowMajor2D().as(ComputeType());
    };
    // Pictures against pictures: value by value as they lie, whichever axis is
    // the rows'.
    const bool as_they_lie = !scaled && predictions.Shape().size() > 2 && predictions.Shape() == targets.Shape() &&
                             predictions.NumElements() == elements;
    try {
        af::array error = as_they_lie ? predictions.GetSemanticArray().as(ComputeType()) - targets.GetSemanticArray().as(ComputeType())
                                      : as_rows(predictions, "predictions") - as_rows(targets, "targets");
        // In the target's original units when a scaler was resolved for it
        if (scaled) {
            const af::array scale_row = af::moddims(HostValuesToDevice(transform.scales), 1, static_cast<dim_t>(width));
            error = error * af::tile(scale_row, static_cast<unsigned>(rows), 1U);
        }
        const af::array zero = af::constant(0.0, 1, ComputeType());
        AddSums(af::join(0, zero, zero, af::sum(af::flat(af::abs(error))), af::sum(af::flat(error * error))));
    } catch (const af::exception& e) {
        throw std::runtime_error(DeviceError("MetricAccumulator::AddRegression", e));
    }
    regression_values_ += elements;
}

void MetricAccumulator::AddMaskedRegression(const Tensor& predictions, const Tensor& targets,
                                            const SequenceLengths& lengths) {
    const auto& shape = predictions.Shape();
    if (shape.size() < 2 || shape.size() > 4 || shape[0] != lengths.Batch() || shape[1] != lengths.MaxLength() ||
        targets.NumElements() != predictions.NumElements()) {
        throw std::invalid_argument("MetricAccumulator: a masked regression batch needs [batch, steps, ...] "
                                    "predictions of the lengths' " + std::to_string(lengths.Batch()) + " rows and " +
                                    std::to_string(lengths.MaxLength()) + " steps, and targets of as many values (" +
                                    std::to_string(predictions.NumElements()) + " and " +
                                    std::to_string(targets.NumElements()) + ")");
    }
    try {
        const af::array p = predictions.GetSemanticArray().as(ComputeType());
        const af::array t =
            (targets.Shape() == shape ? targets.GetSemanticArray() : targets.Reshape(shape).GetSemanticArray())
                .as(ComputeType());
        if (p.dims(2) > (std::numeric_limits<unsigned>::max)() ||
            p.dims(3) > (std::numeric_limits<unsigned>::max)()) {
            throw std::overflow_error("MetricAccumulator: regression feature dimension exceeds the ArrayFire tile limit");
        }
        const af::array valid = lengths.Valid().GetSemanticArray();
        const af::array mask =
            af::tile(valid > 0.5f, 1, 1, static_cast<unsigned>(p.dims(2)), static_cast<unsigned>(p.dims(3)));
        // Multiplying a padded NaN or infinity by zero still produces NaN.
        const af::array error = af::select(mask, p - t, 0.0);
        const af::array zero = af::constant(0.0, 1, ComputeType());
        AddSums(af::join(0, zero, zero, af::sum(af::flat(af::abs(error))), af::sum(af::flat(error * error))));
        const long long values_per_step = static_cast<long long>(p.dims(2) * p.dims(3));
        const af::array count = af::count(af::flat(valid) > 0.5f).as(s64) * values_per_step;
        af::array next = has_regression_count_ ? regression_count_ + count : count;
        next.eval();
        regression_count_ = next;
        has_regression_count_ = true;
    } catch (const af::exception& e) {
        throw std::runtime_error(DeviceError("MetricAccumulator::AddMaskedRegression", e));
    }
}

void MetricAccumulator::Restore(const Totals& totals) {
    const uint64_t correct = CheckedCount(host_correct_, totals.correct);
    const uint64_t total = CheckedCount(host_total_, totals.total);
    // The saved sums seed the device's (TOFIX242 2.6e): the batches after
    // them add in the order the uninterrupted pass added them, so its sums
    // come out bit for bit (kept apart, (a + b) + (c + d) is not
    // ((a + b) + c) + d). They were read from the device in its own
    // precision. A host count can exceed the exact integer range of
    // Float32. Keep a weight that cannot round-trip on the host. A pure
    // device sum from this precision always fits and keeps its add order.
    try {
        const double weight = totals.weight_sum;
        const bool keep_host = !DeviceHasDouble() &&
            (std::abs(weight) > (std::numeric_limits<float>::max)() ||
             static_cast<double>(static_cast<float>(weight)) != weight);
        const double device_weight = keep_host ? 0.0 : weight;
        if ((has_sums_ && sums_.elements() == 4) || totals.regression_values != 0 ||
            totals.absolute_error_sum != 0.0 || totals.squared_error_sum != 0.0) {
            AddSums(HostValuesToDevice(
                {totals.loss_sum, device_weight, totals.absolute_error_sum, totals.squared_error_sum}));
        } else {
            AddSums(HostValuesToDevice({totals.loss_sum, device_weight}));
        }
        if (keep_host) host_weight_sum_ += weight;
    } catch (const af::exception& e) {
        throw std::runtime_error(DeviceError("MetricAccumulator::Restore", e));
    }
    host_correct_ = correct;
    host_total_ = total;
    regression_values_ += totals.regression_values;
    batches_ += totals.batches;
}

MetricAccumulator::Totals MetricAccumulator::Read(std::string_view sums_operation,
                                                  std::string_view counts_operation) {
    Totals out;
    out.weight_sum = host_weight_sum_;
    out.correct = host_correct_;
    out.total = host_total_;
    out.regression_values = regression_values_;
    out.batches = batches_;
    try {
        if (has_sums_) {
            double sums[4] = {0.0, 0.0, 0.0, 0.0};
            af::array data = sums_;
            data.eval();
            if (data.type() == f64) {
                MaterializeArrayFireToHost(data, sums, ArrayFireHostSyncCategory::LossScalarReadback,
                                           std::string(sums_operation), "arrayfire_column_major");
            } else {
                float narrow[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                MaterializeArrayFireToHost(data, narrow, ArrayFireHostSyncCategory::LossScalarReadback,
                                           std::string(sums_operation), "arrayfire_column_major");
                for (int i = 0; i < 4; ++i) sums[i] = narrow[i];
            }
            out.loss_sum = sums[0];
            out.weight_sum += sums[1];
            out.absolute_error_sum = sums[2];
            out.squared_error_sum = sums[3];
        }
        if (has_counts_) {
            // Shorter reads leave any missing counters at zero.
            int64_t counts[4] = {0, 0, 0, 0};
            af::array data = counts_;
            data.eval();
            if (data.type() == f32) {
                float correct = 0.f;
                MaterializeArrayFireToHost(data, &correct, ArrayFireHostSyncCategory::MetricScalarReadback,
                                           std::string(counts_operation), "arrayfire_column_major");
                if (!(correct >= 0.f && correct <= kExactFloatCount) || std::trunc(correct) != correct) {
                    throw std::overflow_error("MetricAccumulator: invalid Float32 decision count");
                }
                counts[0] = static_cast<int64_t>(correct);
            } else {
                MaterializeArrayFireToHost(data, counts, ArrayFireHostSyncCategory::MetricScalarReadback,
                                           std::string(counts_operation), "arrayfire_column_major");
            }
            if (counts[2] != 0) throw std::runtime_error("a target is outside the classes the model predicts");
            if (counts[3] != 0) throw std::runtime_error("the model's outputs hold NaN or infinite values");
            if (counts[0] < 0 || counts[1] < 0) {
                throw std::overflow_error("MetricAccumulator: negative or overflowing device decision count");
            }
            out.correct = CheckedCount(out.correct, static_cast<uint64_t>(counts[0]));
            out.total = CheckedCount(out.total, static_cast<uint64_t>(counts[1]));
        }
        if (has_regression_count_) {
            int64_t count = 0;
            af::array data = regression_count_;
            data.eval();
            MaterializeArrayFireToHost(data, &count, ArrayFireHostSyncCategory::MetricScalarReadback,
                                       std::string(counts_operation), "arrayfire_column_major");
            out.regression_values += static_cast<uint64_t>(count);
        }
    } catch (const af::exception& e) {
        throw std::runtime_error(DeviceError("MetricAccumulator::Read", e));
    }
    out.finite = std::isfinite(out.loss_sum) && std::isfinite(out.weight_sum);
    return out;
}

}  // namespace cyxwiz
