#include "cyxwiz/optimizers/gradient_clipping.h"
#include "../arrayfire_backend_utils.h"
#include "../arrayfire_host_materialization.h"

#include <arrayfire.h>

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace cyxwiz {

namespace {
// Keep the norm in the reduction type through coefficient calculation.
af::array GlobalNorm(const std::map<std::string, Tensor>& gradients) {
    // Refuse the entire set before constructing a wider reduction or scaling.
    for (const auto& [name, grad] : gradients) {
        if (grad.GetDataType() != DataType::Float32)
            throw std::invalid_argument("Gradient clipping requires Float32 for '" + name + "'");
    }
    // Reuse the same widened reductions as training health. With Float32
    // inputs even the sum of all finite squares fits in Float64.
    const bool wide = af::isDoubleAvailable(af::getDevice());
    af::array total = af::constant(0.0, 1, wide ? f64 : f32);
    if (wide) {
        for (const auto& [name, grad] : gradients) {
            const af::array g = af::flat(grad.GetSemanticArray()).as(f64);
            total = total + af::sum(g * g);
        }
        return af::sqrt(total);
    }

    // On Float32-only devices, scale every tensor by the same peak.
    // For infinite input keep the divisor finite so Inf stays Inf and
    // a NaN elsewhere still propagates through the sum.
    af::array peak = af::constant(0.0f, 1);
    for (const auto& [name, grad] : gradients) {
        const af::array g = af::flat(grad.GetSemanticArray());
        peak = (af::max)(peak, (af::max)(af::abs(g), 0));
    }
    af::array divisor = af::select((peak > 0.0f) && !af::isInf(peak), peak, 1.0);
    divisor.eval();
    for (const auto& [name, grad] : gradients) {
        const af::array g = af::flat(grad.GetSemanticArray());
        const af::array unit = g / af::tile(divisor, g.dims());
        total = total + af::sum(unit * unit);
    }
    return divisor * af::sqrt(total);
}
}  // namespace

float ClipGradientsByGlobalNorm(std::map<std::string, Tensor>& gradients, float max_norm) {
    if (!std::isfinite(max_norm) || max_norm <= 0.0f) {
        throw std::invalid_argument("Gradient clipping max_norm must be finite and positive");
    }
    if (gradients.empty()) return 0.0f;
    double measured = 0.0;
    try {
        const af::array value = GlobalNorm(gradients);
        float narrow = 0.0f;
        const bool wide = value.type() == f64;
        void* destination = wide ? static_cast<void*>(&measured) : static_cast<void*>(&narrow);
        MaterializeArrayFireToHost(value, destination, ArrayFireHostSyncCategory::OutputMaterialization,
                                   "ClipGradientsByGlobalNorm::Norm", "scalar", "gradient_norm_readback");
        if (!wide) measured = narrow;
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
    const float coef = static_cast<float>(ratio);
    try {
        // Left unevaluated: the optimizer's step works out the scaled gradient
        // in its own kernels, so a second copy of every gradient is never held
        for (auto& [name, grad] : gradients)
            grad = Tensor::FromSemanticArray(grad.GetSemanticArray() * coef, grad.Shape());
    } catch (const af::exception& e) {
        throw std::runtime_error(std::string("ClipGradientsByGlobalNorm failed on the ArrayFire device: ") +
                                 e.what());
    }
    return norm;
}

Tensor ClipGradientsByGlobalNormOnDevice(std::map<std::string, Tensor>& gradients, float max_norm) {
    if (!std::isfinite(max_norm) || max_norm <= 0.0f) {
        throw std::invalid_argument("Gradient clipping max_norm must be finite and positive");
    }
    try {
        af::array norm = GlobalNorm(gradients);
        norm.eval();
        // As torch: coef clamped at 1, a NaN kept (af::min would turn NaN into 1)
        const af::array coef = max_norm / (norm + 1e-6f);
        af::array scale = af::select(coef >= 1.0f, 1.0, coef).as(f32);
        scale.eval();
        // Left unevaluated: the optimizer's step evaluates the scaled
        // gradient in its own kernel
        for (auto& [name, grad] : gradients) {
            const af::array g = grad.GetSemanticArray();
            grad = Tensor::FromSemanticArray(g * af::tile(scale, g.dims()), grad.Shape());
        }
        return Tensor::FromSemanticArray(norm.as(f32), {1});
    } catch (const af::exception& e) {
        throw std::runtime_error(std::string("ClipGradientsByGlobalNormOnDevice failed on the ArrayFire device: ") +
                                 e.what());
    }
}

} // namespace cyxwiz
