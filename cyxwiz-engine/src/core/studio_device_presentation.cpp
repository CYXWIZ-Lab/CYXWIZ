#include "studio_device_presentation.h"
#include <algorithm>
#include <cmath>
#include <limits>

namespace cyxwiz::device_compare {
const char* RouteName(Route r) {
    switch (r) {
    case Route::CPU:
        return "ArrayFire CPU";
    case Route::CUDA:
        return "CUDA";
    case Route::OpenCL:
        return "OpenCL";
    case Route::Mapped:
        return "ONNX mapped";
    case Route::Fused:
        return "ONNX fused";
    case Route::Outputs:
        return "ONNX outputs only";
    }
    return "Unknown";
}
size_t Result::ValueBytes() const {
    size_t n = 0;
    for (const auto& c : calls)
        n += c.a.size() + c.b.size() + c.isolated.size();
    return n * sizeof(float);
}
bool Result::Related(size_t from, size_t to) const {
    if (from >= calls.size() || to >= calls.size())
        return false;
    const auto& x = calls[from];
    const auto& y = calls[to];
    return x.Visible() && y.Visible() && x.rows == y.rows && x.cols == y.cols &&
           ((y.relu && y.parent == int(from)) || (x.relu && x.parent == int(to)));
}
std::string Coordinate(const Boundary& c, size_t i) {
    return "[" + std::to_string(i / c.cols) + ", " + std::to_string(i % c.cols) + "]";
}
double Delta(float a, float b) {
    const double d = std::abs(double(a) - double(b));
    return std::isfinite(d) ? d : std::numeric_limits<double>::infinity();
}
double Tolerance::Limit(float a) const { return absolute + relative * std::abs(double(a)); }
static Stats Scan(const Boundary& c, const std::vector<float>& values, Tolerance t) {
    Stats s;
    for (size_t i = 0; i < values.size(); ++i) {
        const double d = Delta(c.a[i], values[i]);
        if (d > s.peak) {
            s.largest = i;
            s.peak = d;
        }
        if (d > t.Limit(c.a[i]) && s.count++ == 0)
            s.first = i;
    }
    return s;
}
Report Compare(const Result& r, Tolerance t) {
    Report out;
    for (size_t i = 0; i < r.calls.size(); ++i) {
        const auto& c = r.calls[i];
        const auto s = Scan(c, c.b, t);
        out.stats.push_back(s);
        out.replay.push_back(Scan(c, c.isolated, t));
        if (!c.Visible())
            continue;
        if (!out.different) {
            if (s.count)
                out.jump = {i, s.first};
            else if (!out.visible || s.peak > out.peak)
                out.jump = {i, s.largest};
        }
        ++out.visible;
        out.peak = std::max(out.peak, s.peak);
        out.total += c.b.size();
        out.different += s.count;
    }
    return out;
}
Point Next(const Result& r, const Report& report, Tolerance t, Point p, bool reverse) {
    if (!report.different)
        return p;
    for (size_t n = 0; n <= r.calls.size(); ++n) {
        const size_t k = (p.call + (reverse ? r.calls.size() - n : n)) % r.calls.size();
        if (!report.stats[k].count)
            continue;
        const auto& c = r.calls[k];
        if (reverse) {
            size_t end = n ? c.b.size() : p.offset;
            while (end > 0) {
                --end;
                if (Delta(c.a[end], c.b[end]) > t.Limit(c.a[end]))
                    return {k, end};
            }
        } else {
            if (n)
                return {k, report.stats[k].first};
            for (size_t i = p.offset + 1; i < c.b.size(); ++i)
                if (Delta(c.a[i], c.b[i]) > t.Limit(c.a[i]))
                    return {k, i};
        }
    }
    return p;
}
} // namespace cyxwiz::device_compare
