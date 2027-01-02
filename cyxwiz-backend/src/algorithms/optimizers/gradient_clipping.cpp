#include "gradient_clipping_internal.h"
#include "../arrayfire_backend_utils.h"
#include "../arrayfire_host_materialization.h"

#include <arrayfire.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace cyxwiz {

namespace {
// Keep the Float32 norm factored until after calculating the coefficient.
// A finite set of gradients can have a norm larger than FLT_MAX.
struct ReducedNorm {
    af::array value;
    af::array divisor;  // only needed on Float32 devices
};

// The sum of the squares of `values` (a vector) in Float64, in pieces of 16 MiB:
// widened at once, a large layer would hold twice its own size beside the step.
af::array WideSumOfSquares(const af::array& values) {
    constexpr dim_t piece = dim_t{1} << 21;
    const auto sum = [](const af::array& part) {
        const af::array g = part.as(f64);
        return af::sum(g * g);
    };
    const dim_t count = values.elements();
    if (count <= piece) return sum(values);
    af::array total = af::constant(0.0, 1, f64);
    for (dim_t at = 0; at < count; at += piece)
        total = total + sum(values(af::seq(static_cast<double>(at), static_cast<double>((std::min)(at + piece, count) - 1))));
    return total;
}

ReducedNorm GlobalNorm(const std::map<std::string, Tensor>& gradients, bool wide) {
    // Refuse the entire set before constructing a wider reduction or scaling.
    for (const auto& [name, grad] : gradients) {
        if (grad.GetDataType() != DataType::Float32)
            throw std::invalid_argument("Gradient clipping requires Float32 for '" + name + "'");
    }
    // Reuse the same widened reductions as training health. With Float32
    // inputs even the sum of all finite squares fits in Float64.
    af::array total = af::constant(0.0, 1, wide ? f64 : f32);
    if (wide) {
        for (const auto& [name, grad] : gradients)
            total = total + WideSumOfSquares(af::flat(grad.GetSemanticArray()));
        return {af::sqrt(total), {}};
    }

    // On Float32-only devices, scale every tensor by the same peak.
    // For infinite input keep the divisor finite so Inf stays Inf and
    // a NaN elsewhere still propagates through the sum.
    af::array peak = af::constant(0.0f, 1);
    for (const auto& [name, grad] : gradients) {
        const af::array g = af::flat(grad.GetSemanticArray());
        peak = (af::max)(peak, (af::max)(af::abs(g), 0));
    }
    // Bound epsilon / divisor even for a subnormal peak.
    constexpr float smallest_normal = (std::numeric_limits<float>::min)();
    const af::array safe_peak = af::select(peak < smallest_normal, smallest_normal, peak);
    af::array divisor = af::select((peak > 0.0f) && !af::isInf(peak), safe_peak, 1.0);
    divisor.eval();
    for (const auto& [name, grad] : gradients) {
        const af::array g = af::flat(grad.GetSemanticArray());
        const af::array unit = g / af::tile(divisor, g.dims());
        total = total + af::sum(unit * unit);
    }
    return {af::sqrt(total), divisor};
}
}  // namespace

float ClipGradientsByGlobalNorm(std::map<std::string, Tensor>& gradients, float max_norm) {
    return optimizer_detail::ClipGlobalNorm(gradients, max_norm, true);
}

float optimizer_detail::ClipGlobalNorm(std::map<std::string, Tensor>& gradients, float max_norm, bool allow_wide) {
    if (!std::isfinite(max_norm) || max_norm <= 0.0f) {
        throw std::invalid_argument("Gradient clipping max_norm must be finite and positive");
    }
    if (gradients.empty()) return 0.0f;
    double measured = 0.0;
    try {
        const bool wide = allow_wide && af::isDoubleAvailable(af::getDevice());
        const auto reduced = GlobalNorm(gradients, wide);
        // One eight-byte transfer on either path. Restore the actual norm
        // in double, even when it will be reported as Float32 infinity.
        float factors[2]{};
        void* destination = wide ? static_cast<void*>(&measured) : static_cast<void*>(factors);
        const af::array value = wide ? reduced.value : af::join(0, reduced.value, reduced.divisor);
        MaterializeArrayFireToHost(value, destination, ArrayFireHostSyncCategory::OutputMaterialization,
                                   "ClipGradientsByGlobalNorm::Norm", wide ? "scalar" : "norm_factors",
                                   "gradient_norm_readback");
        if (!wide) measured = static_cast<double>(factors[0]) * factors[1];
    } catch (const af::exception& e) {
        throw std::runtime_error(std::string("ClipGradientsByGlobalNorm failed on the ArrayFire device: ") +
                                 e.what());
    }
    const float norm = measured > (std::numeric_limits<float>::max)()
                           ? std::numeric_limits<float>::infinity()
                           : static_cast<float>(measured);
    // As torch: coef clamped at 1, a NaN kept (so a NaN norm scales by NaN)
    const double ratio = max_norm / (measured + 1e-6);
    if (ratio >= 1.0) return norm;
    // Two normal factors preserve a tiny coefficient even on devices
    // that flush subnormals to zero. Infinity still gives an exact zero.
    const bool split = ratio > 0.0 && ratio < (std::numeric_limits<float>::min)();
    const float coef = static_cast<float>(split ? std::sqrt(ratio) : ratio);
    try {
        // Left unevaluated: the optimizer's step works out the scaled gradient
        // in its own kernels, so a second copy of every gradient is never held
        for (auto& [name, grad] : gradients) {
            const af::array scaled = grad.GetSemanticArray() * coef;
            grad = Tensor::FromSemanticArray(split ? scaled * coef : scaled, grad.Shape());
        }
    } catch (const af::exception& e) {
        throw std::runtime_error(std::string("ClipGradientsByGlobalNorm failed on the ArrayFire device: ") +
                                 e.what());
    }
    return norm;
}

Tensor ClipGradientsByGlobalNormOnDevice(std::map<std::string, Tensor>& gradients, float max_norm) {
    return optimizer_detail::ClipGlobalNormOnDevice(gradients, max_norm, true);
}

Tensor optimizer_detail::ClipGlobalNormOnDevice(std::map<std::string, Tensor>& gradients, float max_norm, bool allow_wide) {
    if (!std::isfinite(max_norm) || max_norm <= 0.0f) {
        throw std::invalid_argument("Gradient clipping max_norm must be finite and positive");
    }
    try {
        const bool wide = allow_wide && af::isDoubleAvailable(af::getDevice());
        auto reduced = GlobalNorm(gradients, wide);
        reduced.value.eval();
        // On Float32, compute sqrt(limit / (norm + epsilon)) without
        // forming either the overflowing norm or a subnormal ratio.
        // Both factors are <= 1, so neither product can overflow.
        const af::array coef = wide
            ? max_norm / (reduced.value + 1e-6f)
            : std::sqrt(max_norm) / (af::sqrt(reduced.divisor) *
                                     af::sqrt(reduced.value + 1e-6f / reduced.divisor));
        // As torch: coef clamped at 1, a NaN kept (af::min would turn NaN into 1)
        af::array scale = af::select(coef >= 1.0f, 1.0, coef);
        scale.eval();
        // Left unevaluated: the optimizer's step evaluates the scaled
        // gradient in its own kernel
        for (auto& [name, grad] : gradients) {
            const af::array g = grad.GetSemanticArray();
            const af::array factor = af::tile(scale, g.dims());
            const af::array scaled = wide ? (g.as(f64) * factor).as(f32) : (g * factor) * factor;
            grad = Tensor::FromSemanticArray(scaled, grad.Shape());
        }
        // Match the host's explicit overflow rule even when rounding the
        // double to nearest would leave the largest finite Float32.
        const af::array norm = wide
            ? af::select(reduced.value > (std::numeric_limits<float>::max)(),
                         std::numeric_limits<float>::infinity(), reduced.value).as(f32)
            : reduced.divisor * reduced.value;
        return Tensor::FromSemanticArray(norm, {1});
    } catch (const af::exception& e) {
        throw std::runtime_error(std::string("ClipGradientsByGlobalNormOnDevice failed on the ArrayFire device: ") +
                                 e.what());
    }
}

} // namespace cyxwiz
