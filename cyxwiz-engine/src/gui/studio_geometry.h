#pragma once

#include <algorithm>
#include <vector>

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

// The canvas absorbs dock resizes. Keep at least a third of the usable
// width available even when the default browser tabs need more space.
inline float BrowserWidth(float current, float required, float available, float other_panels) {
    const float limit = std::min(available * 0.30f, available * 0.66f - other_panels);
    return std::max(current, std::min(required, limit));
}

struct Rect {
    float left, top, right, bottom;
};

// Keep the label wire's entire tag inside the graph, above the footer.
// Leave the wire itself at its real position as the camera moves.
inline bool FitWireLabel(float& cx, float& top, float w, float h, Rect canvas) {
    constexpr float gap = 6.f;
    if (canvas.right - canvas.left < w || canvas.bottom - canvas.top < h) return false;
    cx = canvas.right - canvas.left <= w + 2 * gap ? (canvas.left + canvas.right) * .5f :
         std::clamp(cx, canvas.left + w * .5f + gap, canvas.right - w * .5f - gap);
    top = canvas.bottom - canvas.top <= h + 2 * gap ? (canvas.top + canvas.bottom - h) * .5f :
          std::clamp(top, canvas.top + gap, canvas.bottom - h - gap);
    return true;
}

// All dimensions are screen pixels. Prefer a position above the caption,
// then try the other sides and canvas edges before obscuring live readouts.
inline Rect PanelOverlay(Rect canvas, Rect node, Rect map, const std::vector<Rect>& metrics,
                         float width, float height, Rect search = {}) {
    const float cx = (node.left + node.right - width) * .5f;
    const float cy = (node.top + node.bottom - height) * .5f;
    auto place = [&](float x, float y) {
        x = std::max(canvas.left, std::min(x, canvas.right - width));
        y = std::max(canvas.top, std::min(y, canvas.bottom - height));
        return Rect{x, y, x + width, y + height};
    };
    const Rect above = place(cx, node.top - height - 32);
    for (const Rect r : {above, place(cx, node.top - height - 68),
                         place(cx, node.top - height - 108), place(cx, node.bottom + 8),
                         place(node.right + 8, cy),
                         place(node.left - width - 8, cy), place(cx, canvas.top),
                         place(cx, canvas.bottom), place(search.left - width - 8, canvas.top),
                         place(map.left - width - 8, canvas.bottom), place(canvas.left, canvas.top),
                         place(canvas.right, canvas.top), place(canvas.left, canvas.bottom),
                         place(canvas.right, canvas.bottom)}) {
        auto overlaps = [r](Rect b) {
            return b.left < b.right && b.top < b.bottom &&
                   b.left < r.right + 4 && b.right > r.left - 4 &&
                   b.top < r.bottom + 4 && b.bottom > r.top - 4;
        };
        if (!overlaps(node) && !overlaps(map) && !overlaps(search) &&
            std::none_of(metrics.begin(), metrics.end(), overlaps))
            return r;
    }
    return above;
}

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

// The canvas here ends at the top of the footer. On short canvases use
// the strip beside the map if there isn't a full row above or below it.
inline Rect SearchBox(Rect canvas, Rect map, float height) {
    constexpr float gap = 5.0f;
    float right = canvas.right - 10.0f;
    float left = std::max(canvas.left + 10.0f, right - 250.0f);
    // Leave room for a result row when the user starts a search.
    float top = std::clamp(canvas.bottom - 3.0f * height, canvas.top, canvas.top + 10.0f);
    if (top + height > canvas.bottom) return {};
    if (map.right > map.left && left < map.right + gap && right > map.left - gap &&
        top < map.bottom + gap && top + height > map.top - gap) {
        if (map.top - gap - height >= canvas.top) {
            top = map.top - gap - height;
        } else if (map.left - gap - canvas.left >= 150.0f) {
            right = map.left - gap;
            left = std::max(canvas.left + 10.0f, right - 250.0f);
        } else if (right - map.right - gap >= 140.0f) {
            left = map.right + gap;
        } else if (map.bottom + gap + height <= canvas.bottom) {
            top = map.bottom + gap;
        } else {
            return {};
        }
    }
    if (right - left < 140.0f) return {};
    return {left, top, right, top + height};
}

// The minimap can occupy a corner of the fitted graph even if it has
// faded. Keep the fitted bounds on the side with the most room. Fit may
// leave a margin wider than the entire minimap on a wide canvas.
inline float MinimapWidth(float width) {
    return std::clamp(width * .34f, 112.f, 180.f);
}

inline Rect GraphArea(Rect canvas, Rect map, Rect search, float graph_width, float graph_height) {
    Rect full = canvas;
    if (search.right > search.left)
        full.top = std::min(search.bottom, canvas.top + (canvas.bottom - canvas.top) * .4f);
    if (map.right <= map.left || map.bottom <= full.top || map.top >= full.bottom) return full;
    const float w = std::max(1.f, graph_width), h = std::max(1.f, graph_height);
    const auto scale = [&](Rect r) { return std::min((r.right - r.left) / w, (r.bottom - r.top) / h); };
    const float z = scale(full);
    const float x = (full.left + full.right) * .5f, y = (full.top + full.bottom) * .5f;
    constexpr float gap = 4.f;
    if (x + w*z*.5f <= map.left-gap || x - w*z*.5f >= map.right+gap ||
        y + h*z*.5f <= map.top-gap || y - h*z*.5f >= map.bottom+gap)
        return full;
    Rect side = full, band = full;
    if (map.left - full.left > full.right - map.right) side.right = map.left - gap;
    else side.left = map.right + gap;
    if (map.top - full.top > full.bottom - map.bottom) band.bottom = map.top - gap;
    else band.top = map.bottom + gap;
    const auto best = scale(side) >= scale(band) ? side : band;
    return best.right > best.left && best.bottom > best.top ? best : full;
}

// Place the empty graph actions and their heading together. The search
// box and minimap use the same screen coordinates as the canvas footer.
inline Rect StartOverlay(Rect canvas, Rect map, Rect search, float width, float height) {
    constexpr float gap = 5.f;
    const float left = canvas.left + gap, right = canvas.right - gap;
    const float top = std::max(canvas.top, search.bottom) + gap, bottom = canvas.bottom - gap;
    if (width > right - left || height > bottom - top) return {};
    float x = (left + right - width) * .5f;
    float y = (top + bottom - height) * .5f;
    if (map.right > map.left && x < map.right + gap && x + width > map.left - gap &&
        y < map.bottom + gap && y + height > map.top - gap) {
        if (top + height <= map.top - gap) y = map.top - gap - height;
        else if (bottom - height >= map.bottom + gap) y = map.bottom + gap;
        else if (left + width <= map.left - gap) x = map.left - gap - width;
        else if (right - width >= map.right + gap) x = map.right + gap;
        else return {};
    }
    return {x, y, x + width, y + height};
}

}  // namespace gui::studio
