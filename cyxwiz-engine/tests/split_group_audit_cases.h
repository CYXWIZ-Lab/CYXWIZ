#pragma once

#include "core/split_group_audit.h"

inline void CheckSplitGroupAudit(void (*check)(bool, const char*)) {
    using cyxwiz::sample_trace::GroupAudit;
    using cyxwiz::sample_trace::GroupCounter;
    GroupCounter ordered;
    for (int i = 0; i < 400; ++i) ordered.Add(i / 100, i < 200 ? 0 : i < 300 ? 1 : 2);
    auto a = ordered.Finish("Manifest groups", 400, {.8, .1, .1});
    check(a.Complete() && a.distinct == 4 && a.shared == 0 && a.examples[2][1] == 100,
          "whole speakers stay separate despite a ratio difference");
    ordered.Add(2, 0);
    ordered.Add(2, 2);
    ordered.Add(3, 1);
    ordered.Add(-1, 0);
    a = ordered.Finish("Manifest groups", 404, {.8, .1, .1});
    check(a.Valid() && !a.Complete() && a.checked == 403 && a.shared == 2 &&
              a.crossings == std::vector<int64_t>{1, 1, 2} &&
              a.examples[0] == std::vector<int64_t>{1, 100, 1},
          "partial evidence retains a three-way conflict and pair counts");
    a.crossings[1] = 0;
    check(!a.Valid(), "inconsistent pair evidence cannot be a clean audit");
    GroupCounter many;
    for (size_t i = 0; i <= GroupAudit::kGroups; ++i) many.Add(static_cast<int64_t>(i), 0);
    many.Add(70, 2);
    a = many.Finish("Whole classes", GroupAudit::kGroups + 2, {});
    check(a.Valid() && !a.Complete() && a.examples.size() == GroupAudit::kExamples &&
              a.shared == 1 && a.examples.front()[2] == 1, "cap keeps tracked conflicts first");
    a.examples.front().pop_back();
    check(!a.Valid(), "damaged examples are rejected");
    a = GroupCounter{}.Finish("Manifest groups", 6, {});
    check(a.Valid() && !a.Complete() && !GroupAudit{}.Complete(), "missing group keys are inconclusive");
}
