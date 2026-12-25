#pragma once
#include "studio_block_presentation.h"

namespace cyxwiz::studio_model {

// Only collapse compatible unbranched chains. The first node remains the
// overview anchor. Opening the group exposes every original node identity.
inline Diagram GroupFeatures(const Diagram& graph) {
    const int count = static_cast<int>(graph.stages.size());
    std::vector<int> incoming(count), outgoing(count), next(count,-1), group(count,-1);
    for (auto e : graph.edges) {
        ++incoming[e.to];
        ++outgoing[e.from];
        if (!e.folded && e.to > e.from) next[e.from] = e.to;
    }
    Diagram result;
    for (int i=0; i<count; ++i) {
        if (group[i] >= 0) continue;
        const auto& first = graph.stages[i];
        group[i] = static_cast<int>(result.stages.size());
        auto& s = result.stages.emplace_back(first);
        if (s.glyph != Glyph::Convolution || s.step || s.inside) continue;
        int last = i;
        auto inner = std::make_shared<Diagram>();
        inner->stages.push_back(first);
        int convolutions = 1;
        std::string activation;
        while (outgoing[last] == 1 && inner->stages.size() < 5) {
            int j = next[last];
            if (j < 0 || incoming[j] != 1 || group[j] >= 0) break;
            const auto& candidate = graph.stages[j];
            if (candidate.step || candidate.inside) break;
            if (candidate.glyph == Glyph::Activation) {
                if (!activation.empty() && activation != candidate.name) break;
                activation = candidate.name;
            } else if (candidate.type == first.type && candidate.units == first.units &&
                       Setting(candidate,"kernel_size") == Setting(first,"kernel_size")) ++convolutions;
            else break;
            int index = static_cast<int>(inner->stages.size());
            inner->edges.push_back({index-1,index});
            inner->stages.push_back(candidate);
            group[j] = group[i];
            last = j;
        }
        if (last == i) continue;
        s.inside = inner;
        s.name = std::to_string(convolutions)+" x Conv";
        if (!activation.empty()) s.name += " + "+activation;
        s.help = "Expand this stage to see its original layers and routes.";
    }
    for (auto e : graph.edges) if (group[e.from] != group[e.to])
        result.edges.push_back({group[e.from],group[e.to],e.folded});
    return result;
}

inline bool Contains(const Stage& s, int id) {
    if (s.id == id) return true;
    if (!s.inside || s.inside->explanation) return false;
    for (const auto& child : s.inside->stages) if (child.id == id) return true;
    return false;
}

struct Slot { int rank = 0, level = 0; float x = 0, y = 0; };
inline std::vector<Slot> PlaceStages(const Diagram& d, bool linear = false) {
    const int n = static_cast<int>(d.stages.size());
    std::vector<std::vector<int>> parents(n);
    for (auto e : d.edges) parents[e.to].push_back(e.from);
    std::vector<Slot> slots(n);
    const bool fold = std::any_of(d.stages.begin(),d.stages.end(),[](const Stage& s){return s.step < 0;});
    std::map<int,std::vector<int>> columns;
    for (int i=0; i<n; ++i) {
        auto& a = slots[i];
        for (int p : parents[i]) {
            if (p >= i || slots[p].rank < a.rank) continue;
            a.rank = slots[p].rank + 1;
            a.level = slots[p].level;
        }
        a.level += d.stages[i].step;
        if (linear) a.rank = i;
        a.x = a.rank * 190.f;
        if (fold && !linear) a.y = (a.level - d.stages[i].step * .5f) * 230.f;
        columns[a.rank].push_back(i);
    }
    for (auto& [rank, ids] : columns) {
        std::stable_sort(ids.begin(),ids.end(),[&](int a,int b){return slots[a].y < slots[b].y;});
        const float center = (slots[ids.front()].y + slots[ids.back()].y) / 2;
        for (size_t i=1; i<ids.size(); ++i)
            slots[ids[i]].y = std::max(slots[ids[i]].y,slots[ids[i-1]].y+133.f);
        const float shift = center - (slots[ids.front()].y + slots[ids.back()].y) / 2;
        for (int id : ids) slots[id].y += shift;
    }
    return slots;
}
} // namespace cyxwiz::studio_model
