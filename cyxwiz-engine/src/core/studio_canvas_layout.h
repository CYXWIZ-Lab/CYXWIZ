#pragma once

#include "studio_canvas_detail.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>

namespace cyxwiz::studio_canvas {

// Screen pixels relative to the canvas. Ordinary nodes keep the center of their
// original 64-unit square. Row editors keep their own bounds.
struct Box {
    float cx, cy, width, height;
    bool fixed;
    float Left() const { return cx - width * .5f; }
    float Top() const { return cy - height * .5f; }
};

inline float ActionHeight(Detail level) { return level == Detail::Overview ? 22.f : 30.f; }

// Use one mode for the whole graph. A dense saved layout may leave less
// than three usable targets even above the usual preview threshold.
inline bool CompactActions(const std::vector<Box>& boxes, Detail level) {
    return level == Detail::Overview ||
           std::any_of(boxes.begin(), boxes.end(), [](const Box& b) {
               return b.width < 72.f || b.height < 50.f;
           });
}

inline float FooterHeight(const Box& b, Detail level) {
    return b.fixed ? ActionHeight(level) : std::min(ActionHeight(level), b.height * .45f);
}

inline Box Card(float x, float y, float zoom, Detail level) {
    const float h = level == Detail::Overview ? 128.f : level == Detail::Preview ? 155.f : 148.f;
    return {x + 32 * zoom, y + 32 * zoom, 180 * zoom, h * zoom + ActionHeight(level), false};
}

// The part of a card between its title and its setting, as shares of its height
inline constexpr float kSymbolTop = .30f, kSymbolBottom = .78f;

// The text size of the names of a card's output pins, a name to a row of `pitch`,
// the first row `offset` below its top: 0 (no names) where they could not be read,
// would leave the symbol no room, or would reach the title. `widest`: the longest
// name's width at `font` size.
inline float PinNameSize(float pitch, float offset, float font, float widest, float width, float height) {
    const float size = std::min(pitch, font * .8f);
    return size >= 8.f && widest * size <= width * .4f * font && offset >= height * kSymbolTop ? size : 0.f;
}

inline float Gutter(float zoom) { return std::max(16.f, 44 * zoom); }

// A sweep over the proposed bounds avoids scanning unrelated columns. Shrink
// along just one axis. Never enlarge the footprint of an existing collision.
inline void FitCards(std::vector<Box>& boxes, float zoom) {
    const float gap = Gutter(zoom);
    const auto proposed = boxes;
    std::vector<size_t> order(boxes.size());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return proposed[a].Left() < proposed[b].Left(); });
    for (size_t i = 0; i < order.size(); ++i) {
        const auto& a = proposed[order[i]];
        for (size_t j = i + 1; j < order.size(); ++j) {
            const auto& b = proposed[order[j]];
            if (b.Left() >= a.Left() + a.width + gap) break;
            if (a.fixed && b.fixed) continue;
            const float dx = std::abs(a.cx - b.cx), dy = std::abs(a.cy - b.cy);
            if (dy >= (a.height + b.height) * .5f + gap) continue;
            const auto room = [&](float d, float first, float second) {
                const float free = d - (a.fixed ? first * .5f : b.fixed ? second * .5f : 0.f);
                return (free - std::min(gap, free * .39f)) * (a.fixed || b.fixed ? 2.f : 1.f);
            };
            const float w = room(dx, a.width, b.width), h = room(dy, a.height, b.height);
            const bool horizontal = w > h;
            for (const size_t index : {order[i], order[j]}) {
                Box& box = boxes[index];
                if (box.fixed) continue;
                float& size = horizontal ? box.width : box.height;
                // Very close saved positions can require a smaller compact tile.
                // Keep a target for selecting and moving coincident nodes apart.
                size = std::min(size, std::max(16.f * zoom, horizontal ? w : h));
            }
        }
    }
}

// Keep the same grid point at the center of a resized manual view.
inline float RestoredPan(float pan, float previous, float current) {
    return pan + .5f * (current - previous);
}

inline float FitZoom(float width, float height, float graph_width, float graph_height) {
    const auto scale = [](float pixels, float extent) {
        const float inset = std::min(48.f, pixels * .05f);
        return (pixels - 2 * inset) / std::max(1.f, extent);
    };
    return std::clamp(std::min(scale(width, graph_width), scale(height, graph_height)), .08f, 1.f);
}
} // namespace cyxwiz::studio_canvas
