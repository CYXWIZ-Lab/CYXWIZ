#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace cyxwiz::sample_trace {

// Row numbers are local to the prepared table. The target interval is inclusive
// and counts rows in the input of TimeSeriesWindow, never clock timestamps.
inline constexpr size_t kWindowLimit = 128;
struct WindowSpan {
    int64_t row = -1, first = -1, last = -1;
    int part = -2;  // -1 excluded, 0 Train, 1 Validation, 2 Test
};

struct WindowAudit {
    int64_t total = 0, width = 0, shift = 0, purged = 0;
    std::vector<WindowSpan> spans;

    bool Valid() const {
        if (total < 0 || total > 4000000 || purged < 0 || purged > total ||
            width < 0 || shift < 0 || (width == 0) != (shift == 0) ||
            spans.size() > kWindowLimit) return false;
        int64_t previous = -1, excluded = 0;
        for (const auto& w : spans) {
            if (w.row <= previous || w.row >= total || w.first < 0 || w.last < w.first ||
                w.last == INT64_MAX || w.part < -1 || w.part > 2) return false;
            previous = w.row;
            if (w.part == -1) ++excluded;
        }
        return excluded <= purged && static_cast<int64_t>(spans.size()) - excluded <= total - purged;
    }
    bool Complete() const {
        return total > 0 && static_cast<int64_t>(spans.size()) == total && Valid();
    }
};

inline int64_t HistoryEnd(const WindowAudit& audit, const WindowSpan& w) {
    if (audit.shift <= 0 || audit.width <= 0 || w.first < audit.shift) return -1;
    const int64_t end = w.first - audit.shift;
    return end >= audit.width - 1 ? end : -1;
}
inline int64_t HistoryStart(const WindowAudit& audit, const WindowSpan& w) {
    const auto end = HistoryEnd(audit, w);
    return end < 0 ? -1 : end - (audit.width - 1);
}

struct WindowPair {
    size_t a, b;  // indices into spans, not source positions
    int64_t first, last;
};

// Compare only retained labels in different roles. Input context is not a label.
// Work is bounded by the number of witnesses, independent of interval lengths.
inline std::vector<WindowPair> WindowPairs(const WindowAudit& audit) {
    std::vector<WindowPair> pairs;
    if (!audit.Valid()) return pairs;
    for (size_t i = 0; i < audit.spans.size(); ++i) {
        const auto& a = audit.spans[i];
        if (a.part < 0) continue;
        for (size_t j = i + 1; j < audit.spans.size(); ++j) {
            const auto& b = audit.spans[j];
            if (b.part < 0 || a.part == b.part) continue;
            const auto first = (std::max)(a.first, b.first);
            const auto last = (std::min)(a.last, b.last);
            if (first <= last) pairs.push_back({i, j, first, last});
        }
    }
    return pairs;
}

// The host already has the ordered split roles. Keep the edges on both sides of
// role changes first, then spread the remaining budget across the entire table.
// A partial sample can prove a collision, but cannot prove a clean split.
template<class ReadSpan>
WindowAudit CaptureWindows(const std::vector<int8_t>& parts, ReadSpan read) {
    WindowAudit audit;
    if (parts.empty() || parts.size() > 4000000) return audit;
    audit.total = static_cast<int64_t>(parts.size());
    std::vector<size_t> rows;
    rows.reserve(kWindowLimit);
    for (size_t i = 0; i < parts.size(); ++i) {
        if (parts[i] == -1) ++audit.purged;
        if (parts.size() <= kWindowLimit) rows.push_back(i);
        else if (i && parts[i] != parts[i - 1] && rows.size() < kWindowLimit / 2) {
            if (rows.empty() || rows.back() != i - 1) rows.push_back(i - 1);
            rows.push_back(i);
        }
    }
    if (parts.size() > kWindowLimit) {
        const size_t count = kWindowLimit - rows.size();
        for (size_t i = 0; i < count; ++i)
            rows.push_back(i * (parts.size() - 1) / (count - 1));
        std::sort(rows.begin(), rows.end());
        rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
    }
    audit.spans.reserve(rows.size());
    for (const auto i : rows) {
        WindowSpan w;
        w.row = static_cast<int64_t>(i);
        w.part = parts[i];
        if (w.part < -1 || w.part > 2 || !read(w.row, w.first, w.last) ||
            w.first < 0 || w.last < w.first || w.last == INT64_MAX) continue;
        audit.spans.push_back(w);
    }
    return audit;
}
}  // namespace cyxwiz::sample_trace
