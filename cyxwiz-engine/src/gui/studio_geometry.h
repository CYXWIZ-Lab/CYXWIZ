#pragma once

#include <algorithm>

namespace gui::studio {

// Budget the same shares as BuildInitialDockLayout, leaving at least the
// normal Studio share. Keep smaller user-selected panels at their own sizes.
inline void FitSplit(float width, float height, float& left, float& right, float& data, float& bottom) {
    if (width > 0 && width - left - right - data < width * 0.40f) {
        left = std::min(left, width * 0.18f);
        right = std::min(right, width * 0.82f * 0.25f);
        data = std::min(data, (width - left - right) * 0.32f);
    }
    if (height > 0) bottom = std::min(bottom, height * 0.50f);
}

struct Rect {
    float left, top, right, bottom;
};

// Keep the readout under its node unless the visible map covers it.
// Prefer above the node name, then beside the map on a short canvas.
inline void AvoidMinimap(float& cx, float& top, float w, float h, float above,
                         Rect canvas, Rect map) {
    if (map.right <= map.left || map.bottom <= map.top ||
        cx + w / 2 <= map.left || cx - w / 2 >= map.right ||
        top + h <= map.top || top >= map.bottom) return;
    constexpr float gap = 5.0f;
    if (w <= canvas.right - canvas.left)
        cx = std::clamp(cx, canvas.left + w / 2, canvas.right - w / 2);
    if (above - h >= canvas.top && above + gap <= map.top) {
        top = above - h;
    } else if (map.left - gap - w >= canvas.left) {
        cx = map.left - gap - w / 2;
    } else if (map.right + gap + w <= canvas.right) {
        cx = map.right + gap + w / 2;
    } else if (map.top - gap - h >= canvas.top) {
        top = map.top - gap - h;
    } else if (map.bottom + gap + h <= canvas.bottom) {
        top = map.bottom + gap;
    }
}

}  // namespace gui::studio
