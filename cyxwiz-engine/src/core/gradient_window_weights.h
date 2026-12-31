#pragma once

#include "algorithms/arrayfire_eval.h"
#include <cyxwiz/tensor.h>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace cyxwiz::training_detail {

inline af::array FiniteGradientMean(const af::array& old, const af::array& value, const af::array& mean) {
    // Rounded shares of two finite values near Float32's limit can
    // overflow by one ulp. A true convex combination stays in range.
    // Preserve nonfinite inputs and NaN instead of concealing them.
    constexpr float limit = (std::numeric_limits<float>::max)();
    return af::select(af::isInf(mean) && !af::isInf(old) && !af::isInf(value),
                      af::clamp(mean, -limit, limit), mean);
}

struct HostGradientWeights {
    float current;
    float previous;
    double total;

    af::array Combine(const af::array& old, const af::array& value) const {
        return old * previous + value * current;
    }
};

inline HostGradientWeights NextHostGradientWeights(float weight, double previous) {
    const double total = previous + static_cast<double>(weight);
    if (!(weight >= 0.f && previous >= 0.0 && std::isfinite(total))) {
        throw std::invalid_argument("Gradient accumulation requires finite non-negative counts");
    }
    if (total == 0.0) return {0.f, 0.f, 0.0};
    // Divide the smaller count directly to keep tiny shares. Derive
    // the larger share from it instead of rounding two ratios up.
    if (weight <= previous) {
        const float smaller_share = static_cast<float>(weight / total);
        return {smaller_share, 1.f - smaller_share, total};
    }
    const float smaller_share = static_cast<float>(previous / total);
    return {1.f - smaller_share, smaller_share, total};
}

struct DeviceGradientWeights {
    af::array current;
    af::array previous;  // empty on the first batch
    Tensor total;        // count, or [peak, sum / peak] for weighted CE
    af::array current_scale;
    af::array previous_scale;

    af::array ScaleCurrent(const af::array& value) const {
        return current_scale.isempty() ? value * current : (value * current_scale) * current;
    }

    af::array ScalePrevious(const af::array& value) const {
        if (previous.isempty()) return value;
        return previous_scale.isempty() ? value * previous : (value * previous_scale) * previous;
    }

    af::array Combine(const af::array& old, const af::array& value) const {
        const af::array mean = ScalePrevious(old) + ScaleCurrent(value);
        // Only weighted CE uses independently rounded, split shares.
        return current_scale.isempty() ? mean : FiniteGradientMean(old, value, mean);
    }
};

// Keep a running mean. A finite gradient can overflow if multiplied by
// even a small row count before normalizing. For weighted CE even two
// finite batch masses can overflow their sum. Divide both masses by
// their largest observed batch weight before adding them.
// Only their ratio matters, and the scaled total is bounded by the number
// of microbatches. No weight or gradient leaves the device.
inline DeviceGradientWeights NextGradientWeights(const Tensor& weight, const Tensor* previous, bool weighted_ce) {
    const af::array current = af::flat(weight.GetSemanticArray());
    if (!previous) {
        const af::array counted = (current > 0.f).as(f32);
        if (!weighted_ce) {
            EvalArrays(current, counted);
            return {counted, {}, Tensor::FromSemanticArray(current, {1}), {}, {}};
        }
        return {counted, {}, Tensor::FromSemanticArray(af::join(0, current, counted), {2}), {}, {}};
    }
    const af::array state = previous->GetSemanticArray();
    if (!weighted_ce) {
        const af::array total = state + current;
        const af::array divisor = af::select(total == 0.f, 1.0, total);
        // Compute complementary shares once for the whole batch, not
        // an overflow check on every element of every gradient.
        const af::array smaller_share = (af::min)(current, state) / divisor;
        const af::array larger_share = (total > 0.f).as(f32) - smaller_share;
        const af::array now = af::select(current <= state, smaller_share, larger_share);
        const af::array before = af::select(current <= state, larger_share, smaller_share);
        EvalArrays(total, now, before);
        return {now, before, Tensor::FromSemanticArray(total, {1}), {}, {}};
    }
    const af::array old_peak = state(0);
    const af::array old_total = state(1);
    const af::array peak = (af::max)(old_peak, current);
    const af::array divisor = af::select(peak > 0.f, peak, 1.0);
    const af::array kept = old_total * (old_peak / divisor);
    const af::array added = current / divisor;
    const af::array total = kept + added;
    const af::array safe_total = af::select(total > 0.f, total, 1.0);
    // A tiny share can round to zero even when its product with a gradient
    // is representable. Split mass / peak into two factors before scaling
    // gradients. An underflow in the normalized count above is harmless
    // because at least one positive contribution there is >= 1.
    const af::array root = af::sqrt(divisor);
    const af::array now_scale = af::sqrt(current) / root;
    const af::array before_scale = af::sqrt(old_peak) / root;
    const af::array now = now_scale / safe_total;
    const af::array before = before_scale * (old_total / safe_total);
    EvalArrays(peak, total, now, before, now_scale, before_scale);
    return {now, before, Tensor::FromSemanticArray(af::join(0, peak, total), {2}), now_scale, before_scale};
}

}  // namespace cyxwiz::training_detail
