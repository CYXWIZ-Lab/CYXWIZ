#pragma once

#include "debug_preparation.h"
#include <algorithm>
#include <array>
#include <cmath>

namespace cyxwiz::sample_trace {

// Independent arithmetic on retained values. Agreement is a consistency
// check, never evidence that a particular set of row IDs was used to fit.
struct FitMoments {
    size_t count = 0;
    double mean = 0, m2 = 0;
    void Add(double x) {
        const auto delta = x - mean;
        mean += delta / static_cast<double>(++count);
        m2 += delta * (x - mean);
    }
    double Spread() const { return count ? std::sqrt(m2 / count) : 0.; }
};
enum class FitResult { Unknown, Consistent, Different };

struct FitAudit {
    bool complete = false;
    std::array<size_t, 3> assigned{};
    FitMoments observed, pooled, prepared;
    FitResult fill = FitResult::Unknown, scale = FitResult::Unknown;
};

inline FitAudit CheckFit(const debug_prep::History& h, size_t j) {
    FitAudit f;
    if (!h.mapped || j >= h.columns.size() || h.rows.empty() ||
        h.rows.size() > debug_prep::kRows || h.columns.size() > debug_prep::kColumns)
        return f;
    const auto& c = h.columns[j];
    const auto near = [](double x, double y) {
        return std::isfinite(x) && std::isfinite(y) &&
               std::abs(x - y) <= 1.e-6 + 1.e-5 * std::max(std::abs(x), std::abs(y));
    };
    bool same = true;
    size_t filled = 0;
    for (const auto& row : h.rows) {
        if (j >= row.values.size() || j >= row.missing.size() ||
            !std::isfinite(row.values[j]) || row.part < -1 || row.part > 2) return {};
        if (row.part < 0) continue;
        ++f.assigned[row.part];
        const auto x = row.values[j];
        // The normalization pass measures loader tensors in float. Mean
        // imputation still operates on the original source values.
        if (row.part == 0) f.prepared.Add(static_cast<float>(x));
        if (row.missing[j]) {
            ++filled;
            same &= near(x, c.fill);
        } else {
            f.pooled.Add(x);
            if (row.part == 0) f.observed.Add(x);
        }
    }
    f.complete = h.whole && !h.first && h.rows.size() == h.total &&
                 f.assigned == std::array<size_t, 3>{h.train, h.validation, h.test} && h.train > 0;
    if (!f.complete) return f;
    if (h.fill >= 0 && h.strategy == "mean" && c.observed_fill && filled && f.observed.count &&
        c.contributors == f.observed.count && std::isfinite(f.observed.mean))
        f.fill = same && near(c.fill, f.observed.mean) ? FitResult::Consistent : FitResult::Different;
    if ((h.column_measured || h.width == 1) && h.normalize >= 0 && c.normalized && h.fitted && f.prepared.Spread() > 0 &&
        std::isfinite(f.prepared.Spread()))
        f.scale = h.fitted == h.train && near(c.mean, f.prepared.mean) && near(c.deviation, f.prepared.Spread())
                    ? FitResult::Consistent : FitResult::Different;
    return f;
}

} // namespace cyxwiz::sample_trace
