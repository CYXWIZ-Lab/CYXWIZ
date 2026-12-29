#pragma once
#include "sample_transform_history.h"
#include <algorithm>
#include <limits>

namespace cyxwiz::sample_trace {
struct OriginView {
    std::string reader, local_index, draw, coverage, restart, position;
    size_t occurrence=0, repeats=0;
    bool omitted=false, available=false;
};

// Local to this reader. Never substitute it for a row upstream of a transform.
inline OriginView DescribeOrigin(const backward_history::BatchOrigin& origin, const std::vector<int64_t>& rows,
                                 size_t slot, size_t retained, bool has_decision) {
    using K=backward_history::ReaderKind;
    OriginView out;
    if (slot>=rows.size() || rows[slot]<0) return out;
    out.available=true;
    const auto row=rows[slot];
    out.occurrence=1+std::count(rows.begin(),rows.begin()+slot,row);
    out.repeats=std::count(rows.begin(),rows.end(),row);
    out.local_index=std::to_string(row);
    out.draw="Unavailable";
    if (origin.reader!=K::Unknown && origin.first_draw<(std::numeric_limits<uint64_t>::max)()-slot)
        out.draw=std::to_string(origin.first_draw+slot+1);
    switch (origin.reader) {
        case K::Table: out.reader="Prepared table row"; break;
        case K::Parquet: out.reader="Parquet file row"; break;
        case K::Image: out.reader="Prepared image index"; break;
        case K::Audio: out.reader="Manifest clip"; break;
        case K::Sequence: out.reader="Window";
            out.position=std::to_string(static_cast<uint64_t>(row)+1); break;
        case K::Sparse: out.reader="Sparse row";
            out.position=std::to_string(static_cast<uint64_t>(row)+1); break;
        default: out.reader="Reader row"; break;
    }
    if (!has_decision || !retained) out.coverage="No decisions retained for this slot";
    else if (origin.reader==K::Unknown) out.coverage=std::to_string(retained)+" saved, total unknown";
    else {
        out.coverage=std::to_string(retained)+" of "+std::to_string(origin.stages)+
                     (origin.stages==1?" stage":" stages");
        if (origin.stages>retained) {
            out.omitted=true;
            out.coverage+="   Omitted "+std::to_string(retained+1)+" to "+std::to_string(origin.stages);
        }
    }
    switch (origin.reader) {
        case K::Parquet: out.restart="Check source and stream bytes, row groups, schema and shuffle budget."; break;
        case K::Table: out.restart="Check source bytes, prepared rows and schema for every bound role."; break;
        case K::Image: out.restart="Check image contents, order, labels and preparation settings."; break;
        case K::Audio: out.restart="Check clip contents, manifest, groups and decode settings."; break;
        case K::Sequence: out.restart="Check windows, targets, masks, vocabulary and any Parquet layout."; break;
        case K::Sparse: out.restart="Check CSR values, column order, vocabulary, labels and split."; break;
        default: out.restart="Reader details unavailable. Check checkpoint eligibility separately."; break;
    }
    return out;
}
} // namespace cyxwiz::sample_trace
