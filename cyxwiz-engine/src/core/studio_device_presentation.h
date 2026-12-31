#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <string>
#include <vector>

namespace cyxwiz::device_compare {
enum class Route { CPU, CUDA, OpenCL, Mapped, Fused, Outputs };
struct Target {
    Route route = Route::CPU;
    int index = 0;
    bool Export() const { return route >= Route::Mapped; }
};
struct Measurement {
    std::string name, artifact;
    std::array<double, 3> ms{};
    size_t uploaded = 0, read = 0, reads = 0, exchange_bytes = 0;
    double spread = 0;
};
struct Point {
    size_t call = 0, offset = 0;
    bool operator==(const Point&) const = default;
};
struct Boundary {
    int node = -1, pin = -1, parent = -1, group = -1;
    size_t rows = 0, cols = 0;
    std::string name, operation, target;
    bool relu = false, terminal = true;
    std::vector<float> a, b, isolated;
    bool Visible() const { return !b.empty(); }
    bool Fused() const { return group >= 0; }
};
struct Result {
    std::vector<Boundary> calls;
    std::string error;
    Measurement reference, target;
    double baseline = 0, elapsed_ms = 0;
    size_t snapshot_bytes = 0;
    bool single = false;
    size_t ValueBytes() const;
    bool Related(size_t from, size_t to) const;
};
struct Tolerance {
    double absolute = 1e-6, relative = 1e-5;
    double Limit(float a) const;
};
struct Stats {
    size_t count = 0, first = 0, largest = 0;
    double peak = 0;
};
struct Report {
    std::vector<Stats> stats, replay;
    size_t total = 0, different = 0, visible = 0;
    double peak = 0;
    Point jump;
    bool Partial() const { return visible < stats.size(); }
};
double Delta(float a, float b);
Report Compare(const Result&, Tolerance);
Point Next(const Result&, const Report&, Tolerance, Point, bool reverse);
std::string Coordinate(const Boundary&, size_t offset);
const char* RouteName(Route);
} // namespace cyxwiz::device_compare
