#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>
#include <map>
#include <memory>
#include "graph_model.h"
#include <set>
#include <string>
#include <utility>

namespace cyxwiz::studio_model {

// The compiler starts the shape product at one, even before dimensions
// are known. Only a resolved shape can supply a real feature count.
inline std::size_t InputWidth(const std::vector<std::size_t>& shape, std::size_t width) {
    return shape.empty() ? 0 : width;
}

struct Layer {
    int node;
    std::size_t units;
    float x = 0, y = 0;
};

struct Point {
    float x, y, depth;
    std::size_t layer;
};


// Geometry is deliberately independent of the names, positions and widths
// of any particular example. Each index is local to one diagram.
enum class Glyph { Input, Dense, Activation, Convolution, Pooling, Transformer, Operation, Block };
struct Diagram;
struct Stage {
    int id;
    Glyph glyph;
    std::string name;
    std::string shape{};
    std::size_t units = 0;
    gui::NodeType type = gui::NodeType::Unknown;
    std::map<std::string, std::string> params{};
    std::shared_ptr<const Diagram> inside{};
    std::string help{};
    int step = 0;
    bool setup = false;
};
struct Edge {
    int from, to;
    bool folded = false;
};
struct Diagram {
    std::vector<Stage> stages;
    std::vector<Edge> edges;
    bool explanation = false;
    std::string description;
    int second_row = 0;
};

// Walk the real upstream links to the nearest visible producer on each
// branch. A filtered activation or input pipeline is a folded route,
// never evidence for a direct learned weight. Cycles terminate at seen IDs.
inline Diagram Arrange(std::vector<Stage> stages, const std::vector<Edge>& graph, bool dense_only) {
    std::map<int, int> visible;
    Diagram result;
    for (auto& s : stages) {
        if (dense_only && s.glyph != Glyph::Input && s.glyph != Glyph::Dense) continue;
        if (!visible.emplace(s.id, static_cast<int>(result.stages.size())).second) continue;
        result.stages.push_back(std::move(s));
    }
    std::map<int, std::vector<int>> parents;
    for (auto e : graph) parents[e.to].push_back(e.from);
    std::vector<std::vector<int>> next(visible.size());
    std::vector<int> degree(visible.size());
    for (auto [id, index] : visible) {
        std::set<int> visited{id};
        std::vector<int> work{id};
        for (std::size_t k = 0; k < work.size(); ++k) {
            for (int parent : parents[work[k]]) {
                if (!visited.insert(parent).second) continue;
                if (const auto found = visible.find(parent); found != visible.end()) {
                    result.edges.push_back({found->second, index, k != 0});
                    next[found->second].push_back(index);
                    ++degree[index];
                } else work.push_back(parent);
            }
        }
    }
    // Respect the compiler's order among independent stages. Template files
    // and the raw graph are allowed to list consumers before their inputs.
    std::set<int> ready;
    for (int i = 0; i < static_cast<int>(degree.size()); ++i) if (!degree[i]) ready.insert(i);
    std::vector<int> order;
    while (!ready.empty()) {
        const int i = *ready.begin();
        ready.erase(ready.begin());
        order.push_back(i);
        for (int j : next[i]) if (!--degree[j]) ready.insert(j);
    }
    if (order.size() == result.stages.size()) {
        auto original = std::move(result.stages);
        result.stages.resize(original.size());
        for (std::size_t i = 0; i < order.size(); ++i) {
            result.stages[i] = std::move(original[order[i]]);
            degree[order[i]] = static_cast<int>(i);
        }
        for (auto& e : result.edges) {
            e.from = degree[e.from];
            e.to = degree[e.to];
        }
    }
    return result;
}

constexpr std::size_t SectionStart(std::size_t count, std::size_t focus, std::size_t limit) {
    if (count <= limit || focus <= limit / 2) return 0;
    return std::min(focus - limit / 2, count - limit);
}

struct Camera {
    float a, b, c, s;
    Camera(float yaw, float pitch)
        : a(std::cos(yaw)), b(std::sin(yaw)), c(std::cos(pitch)), s(std::sin(pitch)) {}
    Point ProjectPoint(float x, float y, float z, std::size_t layer) const {
        const float depth = z * a + x * b;
        return {x * a - z * b, y * c - depth * s, depth * c + y * s, layer};
    }
};

struct Scene {
    std::vector<Point> points;
    std::vector<std::size_t> offsets;
    float extent_x = 1, extent_y = 1;
};

// A sampled projection of the compiled dense path. Counts are never inferred
// from layout coordinates. A large layer affects the label, not frame cost.
inline Scene Project(const std::vector<Layer>& layers, float yaw, float pitch, bool placed = false) {
    Scene scene;
    const Camera camera(yaw, pitch);
    for (std::size_t i = 0; i < layers.size(); ++i) {
        scene.offsets.push_back(scene.points.size());
        const int n = static_cast<int>(std::min<std::size_t>(layers[i].units, 144));
        if (n == 0) continue;
        const int cols = static_cast<int>(std::ceil(std::sqrt(static_cast<float>(n))));
        const int rows = (n + cols - 1) / cols;
        const float x = placed ? layers[i].x : (static_cast<float>(i) - (static_cast<float>(layers.size()) - 1) * .5f) * 204;
        for (int k = 0; k < n; ++k) {
            const float y = (k / cols - (rows - 1) * .5f) * 19;
            const float z = (k % cols - (cols - 1) * .5f) * 19;
            Point p = camera.ProjectPoint(x, y + layers[i].y, z, i);
            scene.extent_x = std::max(scene.extent_x, std::abs(p.x));
            scene.extent_y = std::max(scene.extent_y, std::abs(p.y));
            scene.points.push_back(p);
        }
    }
    scene.offsets.push_back(scene.points.size());
    return scene;
}
} // namespace cyxwiz::studio_model
