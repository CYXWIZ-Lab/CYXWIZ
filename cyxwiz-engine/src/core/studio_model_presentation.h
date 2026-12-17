#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace cyxwiz::studio_model {

struct Layer {
    int node;
    std::size_t units;
};

struct Point {
    float x, y, depth;
    std::size_t layer;
};

struct Scene {
    std::vector<Point> points;
    std::vector<std::size_t> offsets;
    float extent_x = 1, extent_y = 1;
};

// A sampled projection of the compiled dense path. Counts are never inferred
// from layout coordinates. A large layer affects the label, not frame cost.
inline Scene Project(const std::vector<Layer>& layers, float yaw, float pitch) {
    Scene scene;
    const float a = std::cos(yaw), b = std::sin(yaw), c = std::cos(pitch), s = std::sin(pitch);
    for (std::size_t i = 0; i < layers.size(); ++i) {
        scene.offsets.push_back(scene.points.size());
        const int n = static_cast<int>(std::min<std::size_t>(layers[i].units, 144));
        if (n == 0) continue;
        const int cols = static_cast<int>(std::ceil(std::sqrt(static_cast<float>(n))));
        const int rows = (n + cols - 1) / cols;
        const float x = (static_cast<float>(i) - (static_cast<float>(layers.size()) - 1) * .5f) * 204;
        for (int k = 0; k < n; ++k) {
            const float y = (k / cols - (rows - 1) * .5f) * 19;
            const float z = (k % cols - (cols - 1) * .5f) * 19;
            const float depth = z * a + x * b;
            Point p{x * a - z * b, y * c - depth * s, depth * c + y * s, i};
            scene.extent_x = std::max(scene.extent_x, std::abs(p.x));
            scene.extent_y = std::max(scene.extent_y, std::abs(p.y));
            scene.points.push_back(p);
        }
    }
    scene.offsets.push_back(scene.points.size());
    return scene;
}
} // namespace cyxwiz::studio_model
