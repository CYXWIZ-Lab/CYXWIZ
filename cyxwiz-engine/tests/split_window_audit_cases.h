#pragma once

#include "core/split_window_audit.h"
#include <stdexcept>

inline void TestSplitWindowAudit() {
    using namespace cyxwiz::sample_trace;
    const auto check = [](bool ok, const char* why) {
        if (!ok) throw std::runtime_error(why);
    };
    const auto bounds = [](int64_t i, int64_t& first, int64_t& last) {
        first = i + 4;
        last = i + 6;
        return true;
    };
    // Same 15 source positions as the target-contained split operator test.
    auto contained = CaptureWindows({0,-1,-1,1,1,-1,-1,2,2}, bounds);
    check(contained.Complete() && contained.purged == 4 && WindowPairs(contained).empty(),
          "excluded targets and repeated same-role labels must not create overlaps");
    check(HistoryStart(contained, contained.spans[3]) < 0, "unknown geometry");
    contained.width = 4;
    contained.shift = 1;
    check(HistoryStart(contained, contained.spans[3]) == 3 &&
          HistoryEnd(contained, contained.spans[3]) == 6,
          "past inputs must be separate from labels");
    contained.shift = 3;
    check(HistoryStart(contained, contained.spans[3]) == 1 &&
          HistoryStart(contained, contained.spans[0]) == -1, "non-unit forecast shift");

    auto sequential = CaptureWindows({0,0,0,0,1,1,2,2,2}, bounds);
    const auto pairs = WindowPairs(sequential);
    check(sequential.Complete() && pairs.size() == 6, "all cross-role pairs");
    check(pairs[3].a == 4 && pairs[3].b == 6 && pairs[3].first == 10 && pairs[3].last == 10,
          "W4 and W6 share only target 10");
    check(pairs[4].a == 5 && pairs[4].b == 6 && pairs[4].first == 10 && pairs[4].last == 11,
          "W5 and W6 share targets 10 and 11");
    const auto partial = CaptureWindows({0,0,1,2,3}, [](int64_t i, int64_t& first, int64_t& last) {
        first = i;
        last = i == 3 ? 2 : 5;
        return i != 1;
    });
    check(partial.Valid() && !partial.Complete() && partial.spans.size() == 2 &&
          partial.spans[1].row == 2 && WindowPairs(partial).size() == 1,
          "invalid, missing and unassigned evidence must never imply complete coverage");
    sequential.spans[2].row = sequential.spans[1].row;
    check(!sequential.Valid() && WindowPairs(sequential).empty(), "reject duplicate window rows");
    contained.purged = 3;
    check(!contained.Valid(), "reject inconsistent excluded count");
    const WindowAudit wide{2, 0, 0, 0, {{0, 1, INT64_MAX - 1, 2}, {1, 0, INT64_MAX - 2, 0}}};
    const auto huge = WindowPairs(wide);
    check(huge.size() == 1 && huge[0].first == 1 && huge[0].last == INT64_MAX - 2,
          "intersection cannot enumerate or expand a source interval");

    std::vector<int8_t> many(100000, 0);
    std::fill(many.begin() + 50001, many.end(), int8_t{1});
    size_t reads = 0;
    const auto sampled = CaptureWindows(many, [&](int64_t i, int64_t& first, int64_t& last) {
        ++reads;
        return bounds(i, first, last);
    });
    check(sampled.Valid() && !sampled.Complete() && reads <= kWindowLimit &&
          sampled.spans.front().row == 0 && sampled.spans.back().row == 99999 &&
          !WindowPairs(sampled).empty(), "bounded evidence still includes the adjacent split rows");
}
