#pragma once

namespace cyxwiz::studio_canvas {

enum class Detail { Overview, Preview, Full };

struct Thresholds {
    static constexpr int kMinPreview = 55, kMaxPreview = 150, kGap = 10, kMaxFull = 200;
    int preview = 65;
    int full = 95;
    bool operator==(const Thresholds&) const = default;

    constexpr bool Valid() const {
        return preview >= kMinPreview && preview <= kMaxPreview &&
               full >= preview + kGap && full <= kMaxFull;
    }
};

// Allow for rounding after repeated wheel steps without rounding fractional zoom to a whole percent.
constexpr Detail AtZoom(float zoom, Thresholds thresholds = {}) {
    const float percent = zoom * 100.f + .0001f;
    return percent < thresholds.preview ? Detail::Overview :
           percent < thresholds.full ? Detail::Preview : Detail::Full;
}
}  // namespace cyxwiz::studio_canvas
