#pragma once

// Metadata only. Call identity includes graph-only operations and repeated modules.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace cyxwiz::layer_capture {
constexpr int kMaxKiB = 256 * 1024;

struct Key {
    size_t module = 0;
    int node = -1;
    size_t call = 0;
    int pin = -1;
    std::string role, name;
    bool operator==(const Key&) const = default;
};
struct Request {
    Key key;
    std::string layer;
    std::vector<size_t> shape; // per sample on ports, complete shape on model tensors
    size_t width = sizeof(float);
    bool activation() const { return key.role == "input" || key.role == "output"; }
    std::optional<size_t> Bytes(size_t count) const {
        if (!width || shape.empty() || !count) return {};
        size_t bytes = width;
        for (size_t dim : shape) {
            if (!dim || bytes > std::numeric_limits<size_t>::max() / dim) return {};
            bytes *= dim;
        }
        if (!activation()) return bytes;
        if (bytes > std::numeric_limits<size_t>::max() / count) return {};
        return bytes * count;
    }
};
struct Priority {
    Key key;
    size_t bytes = 0;
    bool per_sample = false;
};
struct Selection {
    std::string project;
    uint64_t revision = 0;
    std::vector<Priority> stars;
};
enum class Fit { Kept, Pending, Omitted };
struct Plan {
    size_t used = 0, kept = 0, pending = 0, missed = 0, confirmed_stars = 0;
    std::vector<Fit> fit;
    std::vector<Priority> priorities;
};
// Admit whole tensors. A known oversized request cannot block smaller ones.
// An unresolved earlier shape prevents promises about later requests.
inline Plan Preview(const std::vector<Request>& rows, size_t samples, size_t limit,
                    const std::vector<Key>& stars) {
    Plan plan;
    plan.fit.resize(rows.size());
    for (bool first : {true, false}) {
        for (size_t i = 0; i < rows.size(); ++i) {
            const auto& row = rows[i];
            if (first != (std::find(stars.begin(), stars.end(), row.key) != stars.end())) continue;
            const auto bytes = row.Bytes(samples);
            if (first) plan.priorities.push_back({row.key, row.Bytes(1).value_or(0), row.activation()});
            if (bytes && *bytes > limit - plan.used) {
                plan.fit[i] = Fit::Omitted;
                if (first) ++plan.missed;
            } else if (!bytes || plan.pending) {
                plan.fit[i] = Fit::Pending;
                ++plan.pending;
            } else {
                plan.fit[i] = Fit::Kept;
                plan.used += *bytes;
                ++plan.kept;
                if (first) ++plan.confirmed_stars;
            }
        }
    }
    return plan;
}
}  // namespace cyxwiz::layer_capture
