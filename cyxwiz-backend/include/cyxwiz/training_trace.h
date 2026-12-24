#pragma once

#include "api_export.h"

namespace af { class array; }
namespace cyxwiz {
class Loss;
namespace image {
struct ImageShape;
struct ImageOp;
struct ImageOpDraws;
struct BatchMixDraw;
}

// Synchronous debug taps. Borrowed views expire when the callback returns.
// Install on the thread doing the operation, including the prefetch worker.
struct LossTrace {
    virtual void OnCrossEntropy(const Loss* owner, const af::array& terms,
        const af::array& mass, const af::array& valid, const af::array* denominator,
        const af::array& reduced, float smoothing) noexcept = 0;
    virtual void OnRowReduction(const Loss*, const char*, const af::array&, const af::array&,
        const af::array&, const af::array*, const af::array&) noexcept {}
};
struct ImageTrace {
    virtual void OnOperation(const image::ImageOp&, const image::ImageOpDraws&,
        const image::ImageShape&, const image::ImageShape&) noexcept = 0;
    virtual void OnMix(const image::BatchMixDraw&, const image::ImageShape&) noexcept = 0;
};
CYXWIZ_API LossTrace* ExchangeLossTrace(LossTrace*) noexcept;
CYXWIZ_API ImageTrace* ExchangeImageTrace(ImageTrace*) noexcept;
} // namespace cyxwiz
