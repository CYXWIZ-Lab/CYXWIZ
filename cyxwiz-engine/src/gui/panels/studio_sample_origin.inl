// Included in studio_debugger_sample_trace.cpp alongside the validation inspector.
void DrawChooser(const std::vector<int64_t>& rows,size_t& slot) {
    ImGui::PushID("batchNavigator");
    Pager(slot,rows.size());
    ImGui::TextWrapped("Slot %zu of %zu    Reader index %lld",slot+1,rows.size(),static_cast<long long>(rows[slot]));
    const auto row=rows[slot];
    if (std::count(rows.begin(),rows.end(),row)>1) {
        Note("Same row, different draws");
        size_t shown=0;
        for (size_t i=0;i<rows.size();++i) {
            if (rows[i]!=row) continue;
            if (shown==16) { Note("Use the grid for further draws."); break; }
            const auto label="Slot "+std::to_string(i+1);
            if (shown++) SameLineIfFits(ImGui::CalcTextSize(label.c_str()).x+32.f);
            if (ui::GhostButton(label.c_str(),true,nullptr,slot==i)) slot=i;
            Tip("Show the saved transformations for this occurrence in the batch.");
        }
    }
    ImGui::PopID();
}

template<class Batch>
st::OriginView OriginFor(const Batch& batch,size_t slot) {
    return st::DescribeOrigin(batch.origin,batch.rows,slot,batch.transforms.size(),
        !batch.transforms.empty() && slot<batch.transforms.front().decisions.size());
}

template<class Batch>
void DrawOrigin(const Batch& batch,size_t slot) {
    const auto detail=OriginFor(batch,slot);
    CardHeading("Sample origin");
    if (!detail.available) { Note("No reader index for this slot."); return; }
    if (!detail.position.empty()) Fact(detail.reader.c_str(),detail.position);
    Fact(detail.position.empty() ? detail.reader.c_str() : "Reader index",detail.local_index);
    Tip("Zero-based index in this reader. Earlier preparation may have changed the row order.");
    Fact("Draw in pass",detail.draw);
    Tip("Position in the recorded reader order, starting at one. The same row can be drawn more than once.");
    if (detail.repeats>1)
        Fact("In this batch",std::to_string(detail.occurrence)+" of "+std::to_string(detail.repeats)+" draws of this row");
    Note(detail.coverage,detail.omitted?DebuggerWarning():DebuggerInfo());
}

struct SelectedDraw {
    int source=-1, part=-1;
    int64_t row=-1;
    std::string key, title;
    st::OriginView detail;
};
SelectedDraw CurrentDraw(const auto& view,const st::Facts& trace,size_t fixed) {
    SelectedDraw out;
    if (view.last_pass==1) {
        if (fixed>=trace.evaluation_rows.size()) return out;
        out.source=trace.evaluation_source;
        if (fixed<trace.evaluation_parts.size()) out.part=trace.evaluation_parts[fixed];
        out.row=trace.evaluation_rows[fixed];
        out.title="Fixed evaluation   Item "+std::to_string(fixed+1);
        out.key="fixed/"+std::to_string(fixed);
    } else if (view.last_pass==0 && view.batch && view.slot<view.batch->rows.size()) {
        out.part=0;
        out.row=view.batch->rows[view.slot];
        out.title="Training   Slot "+std::to_string(view.slot+1);
        out.key="train/"+std::to_string(view.slot)+"/"+std::to_string(view.head);
        out.detail=OriginFor(*view.batch,view.slot);
    } else if (view.last_pass==2 && view.validation) {
        const auto h=vt::HeadIndex(*view.validation,view.selection);
        if (h==SIZE_MAX) return out;
        const vt::List list(*view.validation,h,view.selection);
        if (!list.Visible(view.selection)) return out;
        const auto& item=list.items[list.selected];
        out.part=1;
        out.row=item.batch->rows[item.slot];
        out.title="Validation   Batch "+std::to_string(item.batch->batch)+"   Slot "+std::to_string(item.slot+1);
        out.key="validation/"+std::to_string(list.selected)+"/"+std::to_string(h);
        out.detail=OriginFor(*item.batch,item.slot);
    }
    if (view.last_pass!=1 && trace.source_nodes.size()==3 && out.part>=0) out.source=trace.source_nodes[out.part];
    return out;
}
