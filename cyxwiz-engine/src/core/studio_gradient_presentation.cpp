#include "studio_gradient_check.h"
#include <algorithm>
#include <cmath>

namespace cyxwiz::gradient {
Probe Compare(double step, double minus, double base, double plus, double backward, double tolerance,
              bool boundary) {
    Probe q{step, minus, plus, (plus - minus) / (2 * step)};
    if (!std::isfinite(q.slope) || !std::isfinite(base) || !std::isfinite(backward))
        return q;
    q.absolute = std::abs(q.slope - backward);
    q.relative = q.absolute / std::max(.05, std::abs(q.slope) + std::abs(backward));
    if (boundary)
        q.status = Status::Boundary;
    else if (plus == minus)
        q.status = backward == 0 ? Status::Flat : Status::Rounding;
    else
        q.status = q.relative <= tolerance ? Status::Agree : Status::Different;
    return q;
}
std::pair<std::string, std::string> Describe(Status flag) {
    switch (flag) {
    case Status::Agree:
        return {"Slopes agree", "Backward predicts the loss change along this "
                                "direction. Other coordinates remain unchecked."};
    case Status::Different:
        return {"Slopes differ", "Compare nearby steps. A persistent difference "
                                 "can indicate a faulty backward calculation."};
    case Status::Boundary:
        return {"Inconclusive at a ReLU boundary",
                "A downstream ReLU changed region. Try a smaller step or a "
                "different coordinate."};
    case Status::Flat:
        return {"Inconclusive in a flat direction",
                "Both probes gave the same loss and the backward slope is zero. "
                "Try another direction."};
    case Status::Rounding:
        return {"Inconclusive at this precision",
                "The two losses are identical. Try a larger step or higher precision."};
    default:
        return {"Invalid numerical result", "A backward value or loss is not finite. Check the saved inputs "
                                            "and weights."};
    }
}
size_t Result::ValueBytes() const {
    return sizeof(probes) + (saved.size() + gradient.size()) * sizeof(float) + risk.size() * sizeof(Risk) +
           heads.size() * 3 * sizeof(double);
}
double Direction(const Settings& s, size_t index) {
    if (!s.vector)
        return s.offset == index ? 1.0 : 0.0;
    // Advance the seed-125 sign sequence directly to this row-major offset.
    uint32_t x = 125, a = 1664525, b = 1013904223;
    for (size_t n = index + 1; n; n >>= 1) {
        if (n & 1)
            x = a * x + b;
        b *= a + 1;
        a *= a;
    }
    return (x >= 0x80000000u ? 1.0 : -1.0) / std::sqrt(double(s.target.rows * s.target.cols));
}
} // namespace cyxwiz::gradient
