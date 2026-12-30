#pragma once

#include "algorithms/arrayfire_eval.h"
#include <cyxwiz/tensor.h>

namespace cyxwiz::training_detail {

struct DeviceGradientWeights {
    af::array current;
    af::array previous;  // empty for an ordinary running sum
    Tensor total;        // count, or [peak, sum / peak] for weighted CE
    af::array current_scale;
    af::array previous_scale;

    af::array ScaleCurrent(const af::array& value) const {
        return current_scale.isempty() ? value * current : (value * current_scale) * current;
    }

    af::array ScalePrevious(const af::array& value) const {
        return previous.isempty() ? value : (value * previous_scale) * previous;
    }
};

// Counts fit Float32, but even two finite class-weight denominators can
// overflow their sum. For weighted CE keep the running mean directly. Divide
// both masses by their largest observed batch weight before adding them.
// Only their ratio matters, and the scaled total is bounded by the number
// of microbatches. No weight or gradient leaves the device.
inline DeviceGradientWeights NextGradientWeights(const Tensor& weight, const Tensor* previous, bool weighted_ce) {
    const af::array current = af::flat(weight.GetSemanticArray());
    if (!weighted_ce) {
        af::array total = previous ? previous->GetSemanticArray() + current : current;
        total.eval();
        return {current, {}, Tensor::FromSemanticArray(total, {1}), {}, {}};
    }
    if (!previous) {
        const af::array counted = (current > 0.f).as(f32);
        return {counted, {}, Tensor::FromSemanticArray(af::join(0, current, counted), {2}), {}, {}};
    }
    const af::array state = previous->GetSemanticArray();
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
