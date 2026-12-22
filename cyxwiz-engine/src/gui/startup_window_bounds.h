#pragma once

#include <algorithm>

namespace cyxwiz::gui {

// Outer bounds in desktop coordinates, including the title bar and borders.
// Leave room for resizing even when the desktop is smaller than 1280 by 720.
struct StartupWindowBounds {
    int x, y, width, height;
};

constexpr StartupWindowBounds RestoreBounds(int left, int top, int width, int height) {
    const int w = std::min(1280, width - width / 10);
    const int h = std::min(720, height - height / 10);
    return {left + (width - w) / 2, top + (height - h) / 2, w, h};
}

}  // namespace cyxwiz::gui
