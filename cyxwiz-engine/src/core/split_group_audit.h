#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace cyxwiz::sample_trace {

// A group is local to a single, prepared source. Only anonymous role counts
// leave the reader. A missing key (including a singleton assigned by the
// splitter) cannot establish that the underlying entity is independent.
struct GroupAudit {
    static constexpr size_t kExamples = 24;
    static constexpr size_t kGroups = 16384;
    static constexpr int64_t kRows = 4000000;
    std::string basis;
    int64_t assigned = 0, checked = 0, distinct = 0, shared = 0;
    std::vector<int64_t> crossings;  // Train/Validation, Train/Test, Validation/Test
    std::vector<double> requested;
    std::vector<std::vector<int64_t>> examples;  // [Train, Validation, Test], conflicts first

    bool Complete() const { return assigned > 0 && checked == assigned && Valid(); }

    bool Valid() const {
        if ((basis != "Manifest groups" && basis != "Whole classes") || assigned <= 0 || assigned > kRows ||
            checked < 0 || checked > assigned || distinct < 0 || distinct > checked ||
            distinct > static_cast<int64_t>(kGroups) || (checked == 0) != (distinct == 0) ||
            shared < 0 || shared > distinct || crossings.size() != 3 ||
            examples.size() != std::min(kExamples, static_cast<size_t>(distinct))) return false;
        if (!requested.empty()) {
            if (requested.size() != 3) return false;
            double sum = 0;
            for (double share : requested) {
                if (!std::isfinite(share) || share < 0 || share > 1) return false;
                sum += share;
            }
            if (std::abs(sum - 1.) > 1e-5) return false;
        }
        int64_t pairs = 0;
        for (auto count : crossings) {
            if (count < 0 || count > shared) return false;
            pairs += count;
        }
        // Each shared group contributes one pair, or three if in all roles.
        if (pairs < shared || (pairs - shared) % 2) return false;
        const int64_t triples = (pairs - shared) / 2;
        if (distinct + shared + triples > checked ||
            triples > *std::min_element(crossings.begin(), crossings.end())) return false;
        std::array<int64_t, 3> shown{};
        int64_t rows = 0, groups = 0;
        for (const auto& counts : examples) {
            if (counts.size() != 3) return false;
            int roles = 0;
            for (auto count : counts) {
                if (count < 0 || count > checked) return false;
                rows += count;
                if (count) ++roles;
            }
            if (!roles || (roles > 1) != (groups < shared)) return false;
            ++groups;
            shown[0] += counts[0] && counts[1];
            shown[1] += counts[0] && counts[2];
            shown[2] += counts[1] && counts[2];
        }
        for (size_t i = 0; i < 3; ++i)
            if (shown[i] > crossings[i] || crossings[i] - shown[i] > distinct - groups) return false;
        return rows + distinct - groups <= checked && (groups < distinct || rows == checked);
    }
};

// One debug-only pass over the reader's existing host indices, before
// resampling. Keep checking tracked keys after the distinct-group cap.
// Unknown or untracked rows remain in assigned and make coverage partial.
class GroupCounter {
public:
    void Add(int64_t key, int part) {
        if (part < 0 || part >= 3 || key < 0) return;
        auto it = index_.find(key);
        if (it == index_.end()) {
            if (counts_.size() >= GroupAudit::kGroups) return;
            it = index_.emplace(key, counts_.size()).first;
            counts_.emplace_back();
        }
        ++counts_[it->second][part];
    }

    GroupAudit Finish(std::string basis, int64_t assigned, std::vector<double> requested) const {
        GroupAudit out;
        out.basis = std::move(basis);
        out.assigned = assigned;
        out.requested = std::move(requested);
        out.distinct = static_cast<int64_t>(counts_.size());
        out.crossings.assign(3, 0);
        const auto keep = [&](const auto& counts) {
            if (out.examples.size() < GroupAudit::kExamples)
                out.examples.emplace_back(counts.begin(), counts.end());
        };
        for (const auto& counts : counts_) {
            const auto [train, val, test] = counts;
            out.checked += train + val + test;
            if ((train > 0) + (val > 0) + (test > 0) < 2) continue;
            ++out.shared;
            out.crossings[0] += train && val;
            out.crossings[1] += train && test;
            out.crossings[2] += val && test;
            keep(counts);
        }
        for (const auto& counts : counts_) {
            if (out.examples.size() == GroupAudit::kExamples) break;
            if ((counts[0] > 0) + (counts[1] > 0) + (counts[2] > 0) == 1) keep(counts);
        }
        return out;
    }

private:
    std::unordered_map<int64_t, size_t> index_;
    std::vector<std::array<int64_t, 3>> counts_;
};
}  // namespace cyxwiz::sample_trace
