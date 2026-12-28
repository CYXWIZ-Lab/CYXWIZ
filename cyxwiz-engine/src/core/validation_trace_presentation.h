#pragma once

#include "backward_history.h"
#include <algorithm>
#include <cmath>

namespace cyxwiz::validation_trace {
namespace bh=backward_history;
struct Cursor {
    int node=-1, pin=-1;
    int64_t row=-1;
    size_t occurrence=0;
    bool filtered=false, first_batch=false;
    float threshold=10.f;
};
struct Item {
    const bh::ValidationBatch* batch;
    size_t slot, occurrence;
    bool Same(const Cursor& c) const {
        return batch->rows[slot]==c.row && occurrence==c.occurrence;
    }
    void Select(Cursor& c) const {
        c.row=batch->rows[slot];
        c.occurrence=occurrence;
    }
};
inline bool Known(const bh::ValidationBatch::Input& input,size_t i) {
    return i<input.targets.size() && i<input.predictions.size() && i<input.reduction.valid.size() &&
           input.reduction.valid[i]>0 && std::isfinite(input.targets[i]) && std::isfinite(input.predictions[i]);
}
inline bool Flagged(const bh::ValidationBatch::Input& input,size_t i,bool regression,float threshold) {
    if (!Known(input,i)) return false;
    const auto difference=std::abs(input.predictions[i]-input.targets[i]);
    return regression ? difference>=threshold : difference!=0;
}
inline size_t HeadIndex(const bh::Validation& v,const Cursor& cursor) {
    for (size_t i=0;i<v.heads.size();++i)
        if (v.heads[i].node==cursor.node && v.heads[i].pin==cursor.pin) return i;
    return SIZE_MAX;
}
struct List {
    std::vector<Item> items;
    std::vector<size_t> flags;
    size_t selected=SIZE_MAX, known=0;
    double sum=0;
    bool complete=false;
    List(const bh::Validation& v,size_t head,const Cursor& cursor) {
        if (head>=v.heads.size()) return;
        const auto& h=v.heads[head];
        complete=true;
        items.reserve(v.Retained());
        for (const auto& b:v.prefix) {
            if (b.batch>1 && cursor.first_batch) break;
            const auto& in=b.inputs[head];
            for (size_t i=0;i<b.rows.size();++i) {
                const auto index=items.size();
                size_t occurrence=0;
                for (const auto& prior:items)
                    if (prior.batch->rows[prior.slot]==b.rows[i]) ++occurrence;
                items.push_back({&b,i,occurrence});
                if (items.back().Same(cursor)) selected=index;
                if (Known(in,i)) ++known;
                if (Flagged(in,i,h.regression,cursor.threshold)) flags.push_back(index);
                if (auto share=bh::EpochShare(h,in,i)) sum+=*share;
                else complete=false;
            }
        }
        complete=complete && items.size()==v.processed;
    }
    bool Visible(const Cursor& cursor) const {
        return selected!=SIZE_MAX && (!cursor.filtered || std::binary_search(flags.begin(),flags.end(),selected));
    }
    size_t Next() const {
        if (flags.empty() || (flags.size()==1 && flags.front()==selected)) return SIZE_MAX;
        const auto it=std::upper_bound(flags.begin(),flags.end(),selected);
        return it==flags.end()?flags.front():*it;
    }
};
} // namespace cyxwiz::validation_trace
