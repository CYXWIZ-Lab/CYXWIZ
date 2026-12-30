// Included in studio_debugger_sample_trace.cpp alongside the shared fact and stage widgets.
// Both plots share a loss scale. Gaps stay open when an epoch or input was not saved.
int ValidationCurve(const ValidationTrend& trend,const bh::ValidationHead& head,int epoch) {
    if (trend.size()<2) return 0;
    float low=0,high=0;
    for (const auto& row:trend) for (const auto& h:row) {
        low=std::min(low,h.loss);
        high=std::max(high,h.loss);
    }
    const auto origin=ImGui::GetCursorScreenPos();
    const float width=std::max(24.f,ImGui::GetContentRegionAvail().x);
    const float height=ImGui::GetTextLineHeight()*2.6f;
    const bool clicked=ImGui::InvisibleButton("##headTrend",ImVec2(width,height));
    const auto color=ImGui::GetColorU32(DebuggerAccentText());
    const float stride=(width-16.f)/static_cast<float>(trend.size()-1);
    auto* draw=ImGui::GetWindowDrawList();
    draw->AddRectFilled(origin,ImVec2(origin.x+width,origin.y+height),ImGui::GetColorU32(ImGuiCol_Text,.04f),3.f);
    ImVec2 prior{};
    bool linked=false;
    for (size_t i=0;i<trend.size();++i) {
        const auto& row=trend[i];
        const auto h=std::find_if(row.begin(),row.end(),[&](const auto& item) {
            return item.node==head.node && item.pin==head.pin;
        });
        if (h==row.end()) { linked=false; continue; }
        const float fraction=high>low?(high-h->loss)/(high-low):.5f;
        const ImVec2 point(origin.x+8.f+stride*static_cast<float>(i),origin.y+7.f+(height-14.f)*fraction);
        if (linked) draw->AddLine(prior,point,color,1.5f);
        const int e=static_cast<int>(i)+1;
        const bool hover=ImGui::IsItemHovered() && std::abs(ImGui::GetMousePos().x-point.x)<=std::max(8.f,stride*.5f);
        draw->AddCircleFilled(point,hover || e==epoch?4.5f:2.5f,color);
        if (hover) {
            ImGui::SetTooltip("Epoch %d    Loss %s\n%s %s\nClick to inspect this head",e,Number(h->loss).c_str(),
                              h->regression?"MAE":"Accuracy",(h->regression?Number(h->metric):Percent(h->metric)).c_str());
            if (clicked) return e;
        }
        prior=point;
        linked=true;
    }
    return 0;
}

void ValidationSamples(const bh::Validation& v,const std::optional<bh::Validation>& previous,
                       vt::Cursor& cursor,PinCursor& pin,bool inspector,const ValidationTrend& trend,int& seek) {
    ImGui::PushID("validationSamples");
    struct Pop { ~Pop() { ImGui::PopID(); } } pop;
    auto h=vt::HeadIndex(v,cursor);
    if (h==SIZE_MAX && cursor.node<0) {
        h=0;
        cursor.node=v.heads[0].node;
        cursor.pin=v.heads[0].pin;
    }
    if (!inspector) {
        CardHeading("Validation");
        Fact(v.heads.size()>1?"Weighted epoch loss":"Epoch loss",Number(v.total));
        Fact("Captured rows",std::to_string(v.Retained())+" of "+std::to_string(v.processed));
        if (v.Retained()<v.processed) Note("Partial capture. The epoch summary covers all processed rows.",DebuggerWarning());
        if (v.heads.size()>1) {
            const int columns=ImGui::GetContentRegionAvail().x>395.f ? 2 : 1;
            ImGui::PushStyleVar(ImGuiStyleVar_CellPadding,ImVec2(9.f,4.f));
            if (ImGui::BeginTable("##headChoices",columns,ImGuiTableFlags_SizingStretchSame|ImGuiTableFlags_BordersInnerV)) {
                for (size_t i=0;i<v.heads.size();++i) {
                    ImGui::TableNextColumn();
                    const auto& choice=v.heads[i];
                    ImGui::PushID(static_cast<int>(i));
                    if (ImGui::Selectable(("Head "+std::to_string(i+1)).c_str(),i==h)) {
                        h=i;
                        cursor.node=choice.node;
                        cursor.pin=choice.pin;
                    }
                    ImGui::SetItemTooltip("Follow this loss input at node %d, pin %d. Keep the same reader row.",choice.node,choice.pin);
                    Note(choice.name,i==h?DebuggerBright():DebuggerMuted());
                    if (const int e=ValidationCurve(trend,choice,v.epoch)) {
                        cursor.node=choice.node;
                        cursor.pin=choice.pin;
                        seek=e;
                    }
                    Fact("Head loss",Number(choice.loss));
                    Fact("Weight",Number(choice.weight));
                    Fact(choice.regression?"MAE":"Accuracy",choice.regression?Number(choice.metric):Percent(choice.metric));
                    ImGui::PopID();
                }
                ImGui::EndTable();
            }
            ImGui::PopStyleVar();
            if (trend.size()>1) Note("Select a point to inspect that head's validation loss. The main loss curve includes all heads.");
        }
    }
    if (h==SIZE_MAX) { Note("The selected loss input was not recorded in this epoch."); return; }
    const auto& head=v.heads[h];
    const auto flag=head.regression?"Large errors":"Mismatches";
    if (!inspector) {
        if (v.heads.size()==1) Fact(head.regression?"MAE":"Accuracy",head.regression?Number(head.metric):Percent(head.metric));
        if (v.prefix.size()>1) {
            ImGui::Checkbox("First batch only",&cursor.first_batch);
            Tip("Limit this list to the first validation batch. Saved rows and epoch totals stay unchanged.");
        } else cursor.first_batch=false;
        if (head.regression) {
            ImGui::SetNextItemWidth(-1.f);
            ImGui::DragFloat("##absoluteError",&cursor.threshold,.1f,.00001f,1.e9f,"Absolute error >= %.5g",ImGuiSliderFlags_AlwaysClamp);
            Tip("Flag scalar predictions whose absolute error reaches this threshold in loss input units.");
        }
    }
    vt::List list(v,h,cursor);
    if (!cursor.occurrence && cursor.row<0 && !list.items.empty()) {
        list.items.front().Select(cursor);
        list.selected=0;
    }
    if (!inspector) {
        ImGui::SeparatorText("Individual samples");
        const char* filters[]={"All",flag};
        int filter=cursor.filtered?1:0;
        SubViewSelector("##validationFilter",filters,2,&filter);
        const bool changed=cursor.filtered!=(filter==1);
        cursor.filtered=filter==1;
        if (changed && cursor.filtered && list.selected!=SIZE_MAX && !list.Visible(cursor) && !list.flags.empty()) {
            list.selected=list.flags.front();
            list.items[list.selected].Select(cursor);
        }
        const size_t next=list.Next();
        const bool advance=ui::SecondaryButton(head.regression?"Next large error":"Next mismatch",next!=SIZE_MAX);
        if (advance) {
            list.selected=next;
            list.items[next].Select(cursor);
        }
        Tip("Follow the next flagged sample in saved batch order.");
        SameLineIfFits(160.f);
        Note(std::to_string(list.flags.size())+" flagged of "+std::to_string(list.known)+" comparable");
        if (next==SIZE_MAX)
            Note(list.flags.empty()?"No flagged samples in this view.":"Only one flagged sample in this view.");
        if (!list.Visible(cursor)) {
            Note("Reader "+std::to_string(cursor.row)+(list.selected==SIZE_MAX?
                (cursor.first_batch?" is outside this batch.":" is missing from this capture."):" is outside this filter."),DebuggerWarning());
            if ((cursor.first_batch || cursor.filtered) && ui::SecondaryButton("Show all captured rows")) {
                cursor.first_batch=false;
                cursor.filtered=false;
            }
        }
        const bool wide=ImGui::GetContentRegionAvail().x>=338.f;
        const float height=std::min(8.f,static_cast<float>(cursor.filtered?list.flags.size():list.items.size())+1.5f);
        if ((!cursor.filtered || !list.flags.empty()) &&
            ImGui::BeginTable("##validationRows",wide?4:2,ImGuiTableFlags_RowBg|ImGuiTableFlags_ScrollY|
                              ImGuiTableFlags_SizingStretchSame,ImVec2(0,ImGui::GetTextLineHeightWithSpacing()*height))) {
            ImGui::TableSetupScrollFreeze(0,1);
            ImGui::TableSetupColumn("Reader");
            if (wide) {
                ImGui::TableSetupColumn("Target");
                ImGui::TableSetupColumn("Predicted");
            }
            ImGui::TableSetupColumn("Term");
            ImGui::TableHeadersRow();
            for (size_t i=0;i<list.items.size();++i) {
                const auto& item=list.items[i];
                const auto& input=item.batch->inputs[h];
                const auto j=item.slot;
                const bool bad=vt::Flagged(input,j,head.regression,cursor.threshold);
                if (cursor.filtered && !bad) continue;
                ImGui::TableNextColumn();
                ImGui::PushID(static_cast<int>(i));
                const auto label=std::to_string(item.batch->rows[j])+(bad?" !":"");
                if (ImGui::Selectable(label.c_str(),i==list.selected,ImGuiSelectableFlags_SpanAllColumns)) item.Select(cursor);
                ImGui::SetItemTooltip("Validation batch %d, slot %zu, occurrence %zu",item.batch->batch,j+1,item.occurrence+1);
                if (i==list.selected && (advance || changed || ImGui::IsWindowAppearing())) ImGui::SetScrollHereY(.5f);
                ImGui::PopID();
                const bool known=vt::Known(input,j);
                if (wide) {
                    ImGui::TableNextColumn();
                    Note(known?Number(input.targets[j]):"-");
                    ImGui::TableNextColumn();
                    Note(known?Number(input.predictions[j]):"-",bad?DebuggerWarning():DebuggerBright());
                }
                ImGui::TableNextColumn();
                Note(j<input.reduction.terms.size()?Number(input.reduction.terms[j]):"-",DebuggerBright());
            }
            ImGui::EndTable();
        }
        if (ImGui::TreeNode("Check the epoch reduction")) {
            Fact("Epoch divisor",Number(head.divisor));
            Fact("Weighted head",Number(double(head.loss)*head.weight));
            if (list.complete) {
                Fact("Sum of row shares",Number(list.sum));
                const double expected=double(head.loss)*head.weight;
                const bool ok=std::abs(list.sum-expected)<=1.e-6+1.e-5*std::abs(expected);
                Note(ok?"Within tolerance":"Outside tolerance",ok?DebuggerSuccess():DebuggerWarning());
            } else Note("Incomplete evidence. A partial sum cannot verify the epoch.");
            ImGui::TreePop();
        }
        return;
    }
    CardHeading("Validation sample");
    Note(head.name,DebuggerBright());
    Fact("Reader row",std::to_string(cursor.row));
    if (!list.Visible(cursor)) {
        Note(list.selected==SIZE_MAX?"This occurrence is outside the retained rows or batch selection.":"The selected row is outside this filter.");
        return;
    }
    const auto& item=list.items[list.selected];
    const auto& batch=*item.batch;
    const auto& input=batch.inputs[h];
    const auto& loss=input.reduction;
    const auto j=item.slot;
    Fact("Batch",std::to_string(batch.batch));
    Fact("Slot",std::to_string(j+1));
    DrawOrigin(batch,j);
    if (item.occurrence) Fact("Occurrence",std::to_string(item.occurrence+1));
    if (vt::Known(input,j)) {
        Fact("Target",Number(input.targets[j]));
        Fact("Prediction",Number(input.predictions[j]));
        if (head.regression) {
            Fact("Signed error",Number(input.predictions[j]-input.targets[j]));
            Tip("In the units passed to the loss. The epoch MAE can use the original target scale.");
        } else if (j<input.probabilities.size()) Fact("Target probability",Percent(input.probabilities[j]));
    } else Note(j<loss.valid.size() && !loss.valid[j]?"Ignored by this head.":"No scalar prediction retained for this row.");
    if (j<loss.terms.size()) {
        Fact("Objective",loss.kind);
        Fact("Row term",Number(loss.terms[j]));
        Fact("Batch divisor",Number(loss.denominator));
        if (auto value=bh::Contribution(loss,j,head.weight)) Fact("Weighted batch share",Number(*value));
        Fact("Batch weight in pass",Number(input.pass_weight));
        Fact("Epoch divisor",Number(head.divisor));
        if (auto value=bh::EpochShare(head,input,j)) Fact("Weighted epoch share",Number(*value));
        if (v.heads.size()>1) {
            double total=0;
            bool complete=true;
            for (size_t i=0;i<v.heads.size();++i) {
                auto part=bh::EpochShare(v.heads[i],batch.inputs[i],j);
                if (!part) { complete=false; break; }
                total+=*part;
            }
            if (complete) Fact("All heads",Number(total));
        }
        if (previous) {
            const size_t ph=vt::HeadIndex(*previous,cursor);
            vt::Cursor full=cursor;
            full.first_batch=false;
            const vt::List prior(*previous,ph,full);
            if (prior.selected!=SIZE_MAX) {
                const auto& prev=prior.items[prior.selected];
                const auto& old=prev.batch->inputs[ph];
                if (prev.slot<old.reduction.terms.size() && old.reduction.kind==loss.kind) {
                    if (vt::Known(old,prev.slot)) Fact("Previous prediction",Number(old.predictions[prev.slot]));
                    Fact("Previous term",Number(old.reduction.terms[prev.slot]));
                    Fact("Change in term",Number(loss.terms[j]-old.reduction.terms[prev.slot]));
                }
            } else Note("Same occurrence unavailable in the previous epoch.");
        }
    } else Note("This head has no recorded row reduction.");
    if (ImGui::CollapsingHeader("Transform history")) TransformDetail(batch.transforms,j,pin);
    Note("Forward pass only. Fixed evaluation uses a separate sample set.");
}
