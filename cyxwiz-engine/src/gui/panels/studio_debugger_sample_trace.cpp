#include "studio_debugger_panel.h"
#include "studio_debugger_widgets.h"
#include "../../core/backward_history.h"
#include "../../core/layer_tensor_reader.h"
#include "../../core/project_manager.h"
#include "../../core/studio_recording.h"

#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>

namespace cyxwiz {
namespace st = sample_trace;
namespace bh = backward_history;

struct StudioDebuggerPanel::SampleTraceView {
    std::string project, run, error;
    int epoch = 0;
    size_t slot = 0, head = 0;
    bool loading = false;
    std::optional<bh::Pass> batch;
    st::Facts active;
    std::shared_ptr<st::Reference> reference;
    std::string scope;
    int section = 0;
    int audit_source = -1;
    uint64_t capture = 0;
    std::vector<st::Prediction> items;
    std::vector<float> output;
    size_t columns = 0;
};

namespace {
constexpr const char* roles[] = {"Training", "Validation", "Test"};
void Tip(const char* text) {
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal)) ImGui::SetTooltip("%s", text);
}
void Note(const std::string& text, ImVec4 color = DebuggerMuted()) {
    ImGui::PushStyleColor(ImGuiCol_Text, color);
    ImGui::TextWrapped("%s", text.c_str());
    ImGui::PopStyleColor();
}
std::string Number(double n) {
    char s[48];
    std::snprintf(s, sizeof s, "%.5g", n);
    return s;
}
std::string Percent(double n) {
    char s[48];
    std::snprintf(s, sizeof s, "%.2f%%", n*100.);
    return s;
}
std::string Class(const TrainingRunRecord& r, int index) {
    return index < 0 ? "Unknown" : layer_view::ClassName(index, r.class_names);
}
void Fact(const char* name, const std::string& value) {
    ImGui::PushStyleColor(ImGuiCol_Text, DebuggerMuted());
    ImGui::TextWrapped("%s", name);
    ImGui::PopStyleColor();
    const float value_width = ImGui::CalcTextSize(value.c_str()).x;
    if (value_width + ImGui::CalcTextSize(name).x + 12.f < ImGui::GetContentRegionAvail().x)
        RightAlignOnLine(value_width);
    ImGui::TextWrapped("%s", value.c_str());
}
void Pager(size_t& index, size_t count) {
    if (ui::SecondaryButton("Previous", index > 0)) --index;
    Tip("Select the previous item in recorded order.");
    SameLineIfFits(82.f);
    if (ui::SecondaryButton("Next", index+1 < count)) ++index;
    Tip("Select the next item in recorded order.");
}
void Score(const std::string& name, double ratio, const std::string& value, ImVec4 color) {
    Fact(name.c_str(), value);
    if (!std::isfinite(ratio)) return;
    ImGui::PushStyleColor(ImGuiCol_PlotHistogram, color);
    ImGui::ProgressBar(static_cast<float>(std::clamp(ratio, 0., 1.)), ImVec2(-1, 4), "");
    ImGui::PopStyleColor();
}
void Result(const TrainingRunRecord& r, const st::Prediction& pred, bool show_scores) {
    if (pred.best < 0) {
        Note("No supported class scores were saved for this item.");
        return;
    }
    Fact("Saved target", Class(r, pred.target));
    Fact("Predicted", Class(r, pred.best));
    if (pred.target >= 0) {
        Fact("Target probability", Percent(pred.probabilities[pred.target]));
        Fact("Derived cross-entropy", Number(pred.surprise));
        Tip("Negative log probability of the target. Excludes class weights, regularization and batch reduction.");
        Note("Computed from recorded scores. The optimized training loss can differ.");
    }
    if (show_scores && ImGui::CollapsingHeader("Class probabilities",
            pred.probabilities.size() <= 10 ? ImGuiTreeNodeFlags_DefaultOpen : 0)) {
        for (int i=0; i<static_cast<int>(pred.probabilities.size()); ++i) {
            const double p = pred.probabilities[i];
            Score(Class(r, i), p, Percent(p), i==pred.best ? (pred.target<0 ? DebuggerAccentText() :
                  pred.target==pred.best ? DebuggerSuccess() : DebuggerWarning()) : DebuggerMuted());
        }
    }
}

void Policy(const st::Facts& f) {
    if (!f.available) { Note("Split evidence was not saved with this run."); return; }
    Fact("Requested", f.stratified ? "Stratified" : "Unstratified");
    Fact("Applied policy", f.policy.empty() ? "Unverified" : f.policy);
    if (f.stratified && (f.policy=="Shuffled" || f.policy=="Ordered"))
        Note("Stratification skipped. Check the source label column before preparation.", DebuggerWarning());
}
void Totals(const std::vector<int64_t>& counts) {
    if (counts.size()!=3) { Note("Split sizes unavailable."); return; }
    for (size_t i=0; i<3; ++i) Fact(roles[i], std::to_string(counts[i]));
}
std::string ShortId(const std::string& run) {
    return "#" + run.substr(run.size() > 6 ? run.size()-6 : 0);
}
std::string Sizes(const std::vector<int64_t>& counts) {
    if (counts.size()!=3) return "Unavailable";
    return std::to_string(counts[0])+" / "+std::to_string(counts[1])+" / "+std::to_string(counts[2]);
}
void SplitComparison(const st::Facts& active, const std::string& run, const st::Reference& ref) {
    if (ref.loading) { Note("Reading reference..."); return; }
    if (ref.failed) { Note("Reference unavailable. Choose another recording.",DebuggerWarning()); return; }
    const auto& other=ref.facts;
    const auto verdict=st::Compare(active,other);
    Note(verdict.title,verdict.matches ? DebuggerSuccess() : DebuggerWarning());
    Note(verdict.explanation);
    if (!other.available) return;
    const bool wide=ImGui::GetContentRegionAvail().x>=440.f;
    if (ImGui::BeginTable("##compareSplit",wide?3:2,ImGuiTableFlags_SizingStretchSame)) {
        const auto row=[&](const char* name,const std::string& a,const std::string& b) {
            if (wide) { ImGui::TableNextColumn(); Note(name); }
            else if (*name) { ImGui::TableNextColumn(); Note(name); ImGui::TableNextColumn(); }
            ImGui::TableNextColumn(); ImGui::TextWrapped("%s",a.c_str());
            ImGui::TableNextColumn(); ImGui::TextWrapped("%s",b.c_str());
        };
        const auto method=[](const auto& f){return f.policy.empty()?std::string("Unverified"):f.policy;};
        const auto key=[](const auto& s){return s.empty()?std::string("Missing"):s.substr(0,10);};
        row("", "Active "+ShortId(run), "Reference "+ShortId(ref.run));
        row("Applied method",method(active),method(other));
        row("Split seed",std::to_string(active.seed),std::to_string(other.seed));
        row("Loader counts",Sizes(active.counts),Sizes(other.counts));
        row("Fixed roles saved",st::Coverage(active),st::Coverage(other));
        row("Dataset key",key(active.dataset),key(other.dataset));
        row("Assignment key",key(active.membership),key(other.membership));
        ImGui::EndTable();
    }
    if (ImGui::TreeNode("Full recording keys")) {
        const auto keys=[](const std::string& id,const st::Facts& f) {
            Note(id,DebuggerBright());
            Fact("Dataset",f.dataset.empty()?"Missing":f.dataset);
            Fact("Ordered roles",f.membership.empty()?"Missing":f.membership);
        };
        keys(run,active); keys(ref.run,other);
        Note("Matching roles cannot establish identical transforms, model weights or sampler order.");
        ImGui::TreePop();
    }
}
void Exclusions(const st::Facts& f) {
    if (f.indexed<0) { Fact("Exclusions","Unknown"); return; }
    Fact("Indexed items",std::to_string(f.indexed));
    const auto group=[](const char* label,int64_t count,const std::vector<int64_t>& ids,const char* why) {
        Fact(label,std::to_string(count));
        if (ids.empty()) return;
        ImGui::PushID(label);
        if (ImGui::TreeNode("Excluded source indices")) {
            Note(why);
            std::string text;
            for (size_t i=0; i<std::min<size_t>(64,ids.size()); ++i) {
                if (i) text+=", ";
                text+=std::to_string(ids[i]);
            }
            Note(text,DebuggerBright());
            if (count>static_cast<int64_t>(ids.size())) Note("Only the first 64 indices were saved.");
            ImGui::TreePop();
        }
        ImGui::PopID();
    };
    group("Before assignment",f.before_split,f.excluded_before,"Excluded by source checks before splitting.");
    group("After assignment",f.after_split,f.excluded_after,"Decoding failed after assignment. Other items kept their roles.");
}
void Audit(const TrainingRunRecord& r) {
    const auto& f=r.trace;
    if (!f.available) {
        Note("No split capture. Enable Record backward history in Layer capture before a supported run.",DebuggerWarning());
        return;
    }
    Note(f.policy.empty()?"Split method unverified":f.policy=="By class"?"Rows were split by class":
         f.policy=="Grouped"?"Groups stayed together":f.policy=="Separate sources"?"Roles use separate sources":"Split audit",
         f.policy.empty()?DebuggerWarning():DebuggerBright());
    Policy(f);
    Fact("Split seed",std::to_string(f.seed));
    if (f.counts.size()==3) {
        const auto total=static_cast<double>(f.counts[0])+f.counts[1]+f.counts[2];
        CardHeading("Loader items");
        if (total>0) {
            const ImVec4 colors[]={DebuggerSuccess(),DebuggerAccentText(),DebuggerInfo()};
            const auto origin=ImGui::GetCursorScreenPos();
            const float width=ImGui::GetContentRegionAvail().x;
            float x=origin.x;
            for (size_t i=0;i<3;++i) {
                const auto next=x+width*static_cast<float>(f.counts[i]/total);
                if (next>x) ImGui::GetWindowDrawList()->AddRectFilled({x,origin.y},{next,origin.y+6},DebuggerU32(colors[i]));
                x=next;
            }
            ImGui::Dummy({0,6});
            for (size_t i=0;i<3;++i) Fact(roles[i],std::to_string(f.counts[i])+"    "+Percent(f.counts[i]/total));
        } else Totals(f.counts);
    }
    if (f.assigned.size()==3 && f.assigned!=f.counts) {
        CardHeading("Assigned before resampling");
        Totals(f.assigned);
    }
    Fact("Fixed roles saved",st::Coverage(f));
    if (f.membership.empty()) Note("No ordered assignment key. Counts alone cannot establish membership.",DebuggerWarning());
    else Note("Ordered assignment key recorded.",DebuggerSuccess());
    if (ImGui::TreeNode("What was recorded?")) {
        if (!f.membership.empty()) Fact("Assignment digest",f.membership);
        Exclusions(f);
        Note("The key summarizes the split. Only individually captured rows have a lookup.");
        ImGui::TreePop();
    }
    if (f.classes.size()!=3 || f.assigned.size()!=3 || f.classes[0].empty() ||
        f.classes[0].size()!=f.classes[1].size() || f.classes[0].size()!=f.classes[2].size() || f.classes[0].size()>128) {
        Note("Class counts unavailable. Totals cannot establish class balance.");
        return;
    }
    if (!ImGui::CollapsingHeader("Prepared class counts",f.classes[0].size()<=4?ImGuiTreeNodeFlags_DefaultOpen:0)) return;
    Note("Share within each split before resampling.");
    const bool wide=ImGui::GetContentRegionAvail().x>500.f;
    if (ImGui::BeginTable("##classCounts",wide?4:1,ImGuiTableFlags_SizingStretchSame)) {
        for (size_t c=0;c<f.classes[0].size();++c) {
            ImGui::TableNextColumn();
            Note(Class(r,static_cast<int>(c)),DebuggerAccentText());
            for (size_t part=0;part<3;++part) {
                if (wide) ImGui::TableNextColumn();
                const auto count=f.classes[part][c];
                if (f.assigned[part]<=0) { Fact(roles[part],std::to_string(count)); continue; }
                const double share=static_cast<double>(count)/static_cast<double>(f.assigned[part]);
                Score(roles[part],share,std::to_string(count)+"   "+Percent(share),
                      part==0?DebuggerSuccess():part==1?DebuggerAccentText():DebuggerInfo());
            }
        }
        ImGui::EndTable();
    }
}
void AuditPath(const StudioRecording& graph,const st::Facts& f,const bh::Pass* pass,size_t head) {
    CardHeading("Saved graph");
    const auto name=[&](int id) {
        const auto* n=graph.Find(id);
        return (n?n->name:"Node")+" #"+std::to_string(id);
    };
    if (f.source_nodes.size()==3) {
        for (size_t i=0;i<3;++i) if (f.source_nodes[i]>=0) Fact(roles[i],name(f.source_nodes[i]));
    }
    if (!pass) { Note("No saved loss call at this epoch."); return; }
    const bh::Event* loss=nullptr;
    size_t index=0;
    for (const auto& e:pass->events)
        if (e.input && e.op=="Loss" && index++==head) { loss=&e; break; }
    if (!loss || !graph.Find(loss->node)) { Note("Loss route unavailable."); return; }
    Note(name(loss->node),DebuggerBright());
    Fact("Prediction pin",std::to_string(loss->pin));
    for (bool prediction : {false,true}) {
        if (!ImGui::TreeNodeEx(prediction?"Prediction route":"Other loss inputs",
                               prediction?0:ImGuiTreeNodeFlags_DefaultOpen)) continue;
        std::vector<int> visited;
        size_t links=0;
        const auto visit=[&](auto&& self,int id)->void {
            if (visited.size()>=128 || std::find(visited.begin(),visited.end(),id)!=visited.end()) return;
            visited.push_back(id);
            for (const auto& edge:graph.edges) {
                if (links>=128) return;
                if (edge[2]!=id || (id==loss->node && (edge[3]==loss->pin)!=prediction)) continue;
                self(self,edge[0]);
                if (links>=128) return;
                ++links;
                Note(name(edge[0])+"  pin "+std::to_string(edge[1])+" -> "+name(id)+"  pin "+std::to_string(edge[3]));
            }
        };
        visit(visit,loss->node);
        if (!links) Note("No saved connection.");
        if (links>=128) Note("Showing up to 128 links.");
        ImGui::TreePop();
    }
    Note("Saved wiring only. Per-item transform parameters are unavailable.");
}
void GridCell(const std::string& label, int key, size_t& index, float intensity, int gap, ImVec4 base = DebuggerSuccess()) {
    ImGui::PushID(key);
    const bool selected = static_cast<size_t>(key)==index;
    const auto color = gap==1 ? DebuggerWarning() : gap==2 ? DebuggerMuted() : base;
    const float available = ImGui::GetContentRegionAvail().x;
    ImGui::PushStyleColor(ImGuiCol_Button, DebuggerWithAlpha(color, gap ? .12f : .10f + .36f*intensity));
    const std::string caption=label+(gap==1?" ~":gap==2?" x":"");
    const bool clicked = ImGui::Button(caption.c_str(), ImVec2(available,0));
    ImGui::PopStyleColor();
    const auto a = ImGui::GetItemRectMin(), b = ImGui::GetItemRectMax();
    auto* dl = ImGui::GetWindowDrawList();
    if (gap) {
        const float h=b.y-a.y;
        for (float x=0; x<b.x-a.x+h; x+=7.f)
            dl->AddLine({a.x+std::max(0.f,x-h),a.y+std::max(0.f,h-x)},
                        {a.x+std::min(x,b.x-a.x),b.y-std::max(0.f,x-(b.x-a.x))},DebuggerU32(color,.30f));
    }
    if (selected) dl->AddRect(a,b,DebuggerU32(DebuggerAccentText()),4.f,0,2.f);
    if (clicked) index=static_cast<size_t>(key);
    ImGui::PopID();
}
void Training(const TrainingRunRecord& run, const bh::Pass& pass, size_t& slot, size_t& head, bool inspector) {
    const auto rows=pass.rows.size();
    if (!rows) { Note("This batch has no ordered row IDs."); return; }
    if (slot>=rows) slot=0;
    std::vector<const bh::Event*> losses;
    for (const auto& ev : pass.events) if (ev.input && ev.op=="Loss") losses.push_back(&ev);
    if (losses.empty()) { Note("No loss return was retained for this batch."); return; }
    if (head>=losses.size()) head=0;
    if (!inspector && losses.size()>1) {
        ImGui::SetNextItemWidth(-1.f);
        if (ImGui::BeginCombo("##lossHead", losses[head]->name.c_str())) {
            for (size_t h=0; h<losses.size(); ++h) {
                ImGui::PushID(static_cast<int>(h));
                if (ImGui::Selectable(losses[h]->name.c_str(),h==head)) head=h;
                ImGui::PopID();
            }
            ImGui::EndCombo();
        }
        Tip("Inspect this loss head's own gradient at the prediction pin.");
    }
    const auto& ev=*losses[head];
    const float scale=st::Scale(ev.values);
    if (!inspector) {
        ImGui::TextWrapped("Batch %d    %zu rows    Update %d",pass.batch,rows,pass.update);
        Note("First recorded batch only. Each cell shows a zero-based row ID in batch order.");
        const int columns=std::clamp(static_cast<int>(ImGui::GetContentRegionAvail().x/85.f),1,8);
        const size_t start=(slot/64)*64;
        if (rows>64) {
            if (ui::SecondaryButton("Previous 64",start>0)) slot=start-64;
            SameLineIfFits(112.f);
            if (ui::SecondaryButton("Next 64",start+64<rows)) slot=start+64;
        }
        if (ImGui::BeginTable("##batchRows",columns,ImGuiTableFlags_SizingStretchSame)) {
            for (size_t i=start; i<std::min(rows,start+64); ++i) {
                ImGui::TableNextColumn();
                const auto s=st::Gradient(ev.values,ev.shape,rows,i);
                GridCell(std::to_string(pass.rows[i]),static_cast<int>(i),slot,scale>0 ? s.peak/scale : 0.f,
                         s.complete()?0:s.values.empty()?2:1);
                if (ImGui::IsItemHovered()) {
                    ImGui::SetTooltip("Slot %zu   Row %lld\n%zu of %zu gradient values\n%s",i+1,
                        static_cast<long long>(pass.rows[i]),s.values.size(),s.width,
                        s.values.empty()?"No values for this slot":("Peak magnitude  "+Number(s.peak)).c_str());
                }
            }
            ImGui::EndTable();
        }
        Note("Peak gradient magnitude   0 to "+Number(scale));
        if (ev.count>ev.values.size()) Note("~ partial gradient     x no values recorded",DebuggerWarning());
        if (ImGui::TreeNode("Recording identity")) {
            Note("Dataset"); Note(pass.dataset.empty()?"Unknown":pass.dataset);
            Note("Partition"); Note(pass.partition.empty()?"Unverified":pass.partition);
            Note(pass.device);
            ImGui::TreePop();
        }
        return;
    }
    Pager(slot,rows);
    const auto s=st::Gradient(ev.values,ev.shape,rows,slot);
    ImGui::TextWrapped("Row %lld    Slot %zu of %zu",static_cast<long long>(pass.rows[slot]),slot+1,rows);
    const auto repeats=std::count(pass.rows.begin(),pass.rows.end(),pass.rows[slot]);
    if (repeats>1) {
        std::string order;
        size_t shown=0;
        for (size_t j=0;j<rows && shown<16;++j) if (pass.rows[j]==pass.rows[slot]) {
            if (shown++) order+=", ";
            order+=std::to_string(j+1);
        }
        Fact("Slots in this batch",order+(repeats>16?" ...":""));
    }
    Note(s.complete()?"Gradients complete":s.values.empty()?"No gradients saved":"Partial gradients",
         s.complete()?DebuggerSuccess():DebuggerWarning());
    const bool scores=pass.columns && losses.size()==1;
    if (scores) {
        const auto first=pass.scores.begin()+slot*pass.columns;
        Result(run,st::Predict({first,first+pass.columns},"softmax",st::Target(pass.targets,rows,slot,pass.columns)),false);
    } else Note("Training target, prediction and individual loss unavailable.");
    ImGui::Separator();
    CardHeading("Loss input gradient");
    ImGui::TextWrapped("Node %d   Pin %d   %zu / %zu",ev.node,ev.pin,s.values.size(),s.width);
    if (!s.width) { Note("The gradient shape cannot be mapped to batch rows."); return; }
    if (s.values.empty()) { Note("Capture ended before this slot. Missing entries are unknown."); return; }
    Note("Batch scale   0 to "+Number(scale)+". Bars show magnitude. Numbers retain their signs.");
    const size_t end=std::min<size_t>(s.width,128);
    for (size_t i=0; i<end; ++i) {
        const auto name=run.class_names.size()==s.width ? Class(run,static_cast<int>(i)) : "Index "+std::to_string(i);
        if (i>=s.values.size()) { Fact(name.c_str(),"Missing"); continue; }
        const auto v=s.values[i];
        Score(name,scale>0 ? std::abs(v)/scale : 0.,Number(v),DebuggerInfo());
    }
    if (end<s.width) Note("Only the first 128 positions can be displayed.");
}
} // namespace

void StudioDebuggerPanel::RenderSampleTrace(bool inspector) {
    const auto& record=ShownTrainingRecord();
    auto& cursor=replay_;
    if (!record || !cursor.epoch || record->run_id!=shown_training_run_) { Note("Reading epoch..."); return; }
    const auto& r=*record;
    const auto& project=ProjectManager::Instance().GetProjectRoot();
    if (!cursor.trace || cursor.trace->project!=project || cursor.trace->run!=r.run_id ||
        cursor.trace->epoch!=cursor.epoch) {
        auto view=std::make_shared<SampleTraceView>();
        if (cursor.trace && cursor.trace->run==r.run_id && cursor.trace->project==project) {
            view->audit_source=cursor.trace->audit_source;
            view->section=cursor.trace->section;
        }
        cursor.trace=view;
        view->epoch=cursor.epoch;
        view->run=r.run_id;
        view->project=project;
        view->active=r.trace;
        if (view->epoch<=bh::kEpochs) {
            view->loading=true;
            auto data=std::make_shared<std::optional<bh::Pass>>();
            AsyncTaskManager::Instance().RunAsync("Studio Debugger: read training batch",
                [data,id=view->run,epoch=view->epoch](LambdaTask&) { *data=bh::Load(id,epoch); },nullptr,
                [data,weak=std::weak_ptr<SampleTraceView>(view)](bool ok,const std::string&) {
                    if (auto v=weak.lock()) {
                        v->loading=false;
                        if (ok) {
                            v->batch=std::move(*data);
                            if (v->batch && v->active.dataset.empty()) v->active.dataset=v->batch->dataset;
                        }
                        else v->error="Could not read this batch. Check the recording.";
                    }
                });
        }
    }
    auto& view=*cursor.trace;
    int& tab=cursor.trace_tab;
    if (!inspector) {
        const char* const tabs[]={"Training batch","Fixed evaluation","Validation","Split audit"};
        SubViewSelector("##sampleTabs",tabs,4,&tab);
    } else {
        ImGui::TextWrapped("Epoch %d    %s",view.epoch,tab==0?"Training":tab==1?"Fixed evaluation":tab==2?"Validation":"Split audit");
        ImGui::Spacing();
    }
    auto compare=[&]() {
        CardHeading("Compare splits");
        if (!r.trace.available) { Note("Split evidence unavailable for this recording."); return; }
        const auto scope=RunScope();
        if (history_scope_!=scope || !history_loaded_) {
            if (!RecordingBusy() && !history_refresh_in_progress_) RequestRunHistoryRefresh();
            Note("Waiting for saved runs...");
            return;
        }
        if (history_refresh_in_progress_) { Note("Reading saved runs..."); return; }
        if (history_failed_) { Note("Could not read saved runs.",DebuggerWarning()); return; }
        const auto eligible=[&](const auto& row) {
            return row.run_id!=r.run_id && (scope.empty() || row.project==scope);
        };
        auto& id=cursor.audit_reference;
        const auto first=std::find_if(training_run_rows_.begin(),training_run_rows_.end(),eligible);
        if (first==training_run_rows_.end()) {
            Note("Save another training run in this scope to compare splits.");
            return;
        }
        if (id.empty()) id=first->run_id;
        const auto selected=[&](const auto& row){return eligible(row) && row.run_id==id;};
        const auto current=std::find_if(first,training_run_rows_.end(),selected);
        const auto label=[](const auto& row){return ShortId(row.run_id)+"    "+row.when;};
        ImGui::SetNextItemWidth(-1.f);
        if (ImGui::BeginCombo("##auditReference",current==training_run_rows_.end()?"Select reference":label(*current).c_str())) {
            for (const auto& row:training_run_rows_) {
                if (!eligible(row)) continue;
                ImGui::PushID(row.run_id.c_str());
                if (ImGui::Selectable(label(row).c_str(),selected(row))) {
                    id=row.run_id;
                    view.reference.reset();
                }
                ImGui::SetItemTooltip("%s\n%s",row.title.c_str(),row.detail.c_str());
                ImGui::PopID();
            }
            ImGui::EndCombo();
        }
        Tip("Choose a saved training run. The active epoch and sample stay selected.");
        if (std::none_of(first,training_run_rows_.end(),selected)) { view.reference.reset(); return; }
        if (!view.reference || view.reference->run!=id || view.scope!=scope) {
            view.scope=scope;
            view.reference=std::make_shared<st::Reference>();
            view.reference->run=id;
            auto data=std::make_shared<st::Facts>();
            AsyncTaskManager::Instance().RunAsync("Studio Debugger: compare splits",
                [data,id,scope,epoch=view.epoch](LambdaTask&) {
                    const auto other=LoadTrainingRunRecord(id);
                    if (!other || other->run_id!=id ||
                        (!scope.empty() && StudioRecording::Decode(other->studio_graph).project!=scope))
                        throw std::runtime_error("Recording unavailable");
                    *data=other->trace;
                    if (data->available && data->dataset.empty() && epoch<=bh::kEpochs) {
                        try {
                            if (auto pass=bh::Load(id,epoch)) data->dataset=pass->dataset;
                        } catch (const std::exception&) { /* Keep saved roles even without a readable batch. */ }
                    }
                },nullptr,[data,weak=std::weak_ptr<st::Reference>(view.reference)](bool ok,const std::string&) {
                    if (auto result=weak.lock()) {
                        result->loading=false;
                        result->failed=!ok;
                        if (ok) result->facts=std::move(*data);
                    }
                });
        }
        if (view.loading && r.trace.dataset.empty()) { Note("Reading active dataset key..."); return; }
        SplitComparison(view.active,r.run_id,*view.reference);
    };
    const bool compact=tab==3 && !inspector && !inspector_beside_workspace_;
    if (compact) {
        const char* const groups[]={"Audit","Compare","Inspector","Graph"};
        SubViewSelector("##auditSections",groups,4,&view.section);
    }
    auto content=[&]() {
        if (tab==3) {
            if (!inspector) {
                if (!compact || view.section==0) Audit(r);
                if (!compact || view.section==1) compare();
                return;
            }
            CardHeading("Sample inspector");
            const char* const modes[]={"Fixed evaluation","Training batch"};
            int mode=cursor.audit_batch?1:0;
            SubViewSelector("##auditMode",modes,2,&mode);
            cursor.audit_batch=mode==1;
            if (ui::SecondaryButton("Return to batch")) { tab=0; return; }
            Tip("Open the full training batch for this epoch.");
        }
        if (tab==2) {
            if (inspector) {
                CardHeading("Inspect individual predictions");
                Note("Use a fixed evaluation item to follow one prediction across epochs. Its split can differ from validation.");
                if (ui::SecondaryButton("Fixed evaluation")) tab=1;
                return;
            }
            CardHeading("Validation summary");
            for (const auto& row:r.epochs) if (row.epoch==view.epoch) {
                Fact("Loss",row.val_loss ? Number(*row.val_loss) : "Not captured");
                Fact(r.regression?"Mean absolute error":"Accuracy",
                     row.val_metric ? (r.regression?Number(*row.val_metric):Percent(*row.val_metric)):"Not captured");
            }
            Note("Epoch aggregate only. The recording has no individual validation predictions here.");
            return;
        }
        if (tab==0 || (tab==3 && cursor.audit_batch)) {
            if (view.loading) { Note("Reading saved batch..."); return; }
            if (!view.error.empty()) { Note(view.error,DebuggerWarning()); return; }
            if (view.batch) {
                if (tab==3) Training(r,*view.batch,view.slot,view.head,false);
                Training(r,*view.batch,view.slot,view.head,inspector);
            }
            else {
                Note(view.epoch>bh::kEpochs ? "Backward history covers only the first eight epochs." :
                                             "No training batch saved for this epoch.",DebuggerWarning());
                Note("Enable Record backward history in Layer capture before a supported run.");
            }
            if (tab==0 && inspector && ui::SecondaryButton("See fixed evaluation")) tab=1;
            return;
        }
        auto& item=cursor.trace_item;
        const auto& facts=r.trace;
        const auto* parts=&facts.evaluation_parts;
        int node=facts.evaluation_source;
        if (tab==3 && node>=0 && facts.source_nodes.size()==3 && facts.source_parts.size()==3 &&
            !facts.evaluation_rows.empty()) {
            CardHeading("Source file");
            for (size_t i=0; i<3; ++i) {
                const auto id=facts.source_nodes[i];
                const bool evaluated=id==facts.evaluation_source;
                if (id<0 || (!evaluated && facts.source_parts[i].size()!=facts.evaluation_rows.size())) continue;
                if (evaluated && std::find(facts.source_nodes.begin(),facts.source_nodes.begin()+i,id)
                    !=facts.source_nodes.begin()+i) continue;
                const auto* source=Recording().Find(id);
                const std::string title=(source?source->name:"Node")+" #"+std::to_string(id)
                    +(evaluated?"   (evaluated)":"");
                if (ImGui::Selectable(title.c_str(),view.audit_source==id || (view.audit_source<0 && evaluated)))
                    view.audit_source=id;
                Tip("Check the same local row numbers in this source. Each file has its own row numbering.");
                if (view.audit_source==id && !evaluated) {
                    node=id;
                    parts=&facts.source_parts[i];
                }
            }
        }
        const auto item_role=[&](size_t i) {
            const int role=i<parts->size()?(*parts)[i]:-1;
            return role>=0 && role<3?roles[role]:"Unknown";
        };
        if (tab==3 && !facts.evaluation_rows.empty()) {
            const size_t count=std::min<size_t>(facts.evaluation_rows.size(),64);
            if (item>=count) item=0;
            const int columns=std::clamp(static_cast<int>(ImGui::GetContentRegionAvail().x/104.f),1,4);
            if (ImGui::BeginTable("##auditRoles",columns,ImGuiTableFlags_SizingStretchSame)) {
                for (size_t j=0;j<count;++j) {
                    ImGui::TableNextColumn();
                    GridCell("#"+std::to_string(j+1)+"\n"+item_role(j),static_cast<int>(j),item,.4f,0,DebuggerInfo());
                    ImGui::SetItemTooltip("Fixed item %zu   Source index %lld\n%s",j+1,
                        static_cast<long long>(facts.evaluation_rows[j]),item_role(j));
                }
                ImGui::EndTable();
            }
            Pager(item,count);
            Fact("Source index",std::to_string(facts.evaluation_rows[item]));
            if (node>=0) Fact("Source node","#"+std::to_string(node));
            Fact("Split",item_role(item));
            if (node!=facts.evaluation_source) {
                Note("Only membership was checked here. Select the evaluated file to see predictions.");
                return;
            }
            Note("The role belongs to this saved item. Evaluation runs separately after the epoch.");
        }
        const auto capture=layer_capture_;
        if (!capture || layer_capture_label_!=EpochCaptureLabel(view.epoch) || capture->Layers().empty()) {
            Note(layer_capture_loading_?"Reading the saved evaluation...":"No fixed evaluation at this epoch.");
            return;
        }
        const auto& layers=capture->Layers();
        if (view.capture!=layer_capture_id_) {
            view.capture=layer_capture_id_;
            view.items.clear();
            view.output.clear();
            const auto* final=layers.back().Find(CapturedTensorRole::Output);
            if (final && final->tensor.Shape().size()==2 && final->tensor.NumElements()<=65536) {
                const auto dims=final->tensor.Shape();
                if (dims[0] && dims[0]<=256 && dims[1]>=2 && dims[1]<=4096) {
                    try {
                        view.output=layer_view::ReadValues(final->tensor);
                        view.columns=dims[1];
                        if (view.output.size()==dims[0]*view.columns) for (size_t i=0; i<dims[0]; ++i) {
                            const auto begin=view.output.begin()+i*view.columns;
                            view.items.push_back(st::Predict({begin,begin+view.columns}, r.output_rule,
                                st::Target(r.label_values,dims[0],i,view.columns)));
                        }
                    } catch (const std::exception&) { view.items.clear(); }
                }
            }
        }
        if (view.items.empty() || view.items.front().best<0) {
            Note("Class probabilities unavailable for this output. Use Node replay to inspect the saved tensors.");
            return;
        }
        const size_t n=view.items.size();
        if (tab==3 && !facts.evaluation_rows.empty() && n!=facts.evaluation_rows.size()) {
            Note("The saved output count differs from the fixed item count."); return;
        }
        if (item>=n) item=0;
        if (inspector) {
            if (tab!=3 || facts.evaluation_rows.empty()) Pager(item,n);
            ImGui::TextWrapped("Item %zu of %zu",item+1,n);
            Result(r,view.items[item],true);
            if (tab!=3 && item<facts.evaluation_rows.size()) {
                Fact("Source index",std::to_string(facts.evaluation_rows[item]));
                Fact("Split",item_role(item));
            } else if (facts.evaluation_rows.empty() || item>=facts.evaluation_rows.size()) Note("Source row and split unknown.");
            if (ImGui::TreeNode("Saved output")) {
                for (size_t j=0; j<view.columns; ++j)
                    Fact(Class(r,static_cast<int>(j)).c_str(),Number(view.output[item*view.columns+j]));
                ImGui::TreePop();
            }
        } else {
            CardHeading("Fixed evaluation");
            Note("Post-epoch capture. Follow the same item across epochs, independently of training and validation.");
            size_t wrong=0, known=0;
            for (const auto& pred:view.items) if (pred.best>=0 && pred.target>=0) {
                ++known;
                if (pred.best!=pred.target) ++wrong;
            }
            ImGui::TextWrapped("%zu mismatches among %zu labeled items",wrong,known);
            if (ui::SecondaryButton("Next mismatch",wrong>0)) {
                for (size_t k=1; k<=n; ++k) {
                    const size_t i=(item+k)%n;
                    const auto& pred=view.items[i];
                    if (pred.best>=0 && pred.target>=0 && pred.target!=pred.best) {item=i; break;}
                }
            }
            Tip("Move to the next incorrect prediction in this fixed capture.");
            const int cols=std::clamp(static_cast<int>(ImGui::GetContentRegionAvail().x/78.f),1,8);
            if (ImGui::BeginTable("##fixedItems",cols,ImGuiTableFlags_SizingStretchSame)) {
                for (size_t i=0; i<n; ++i) {
                    ImGui::TableNextColumn();
                    const auto& pred=view.items[i];
                    const bool unknown=pred.target<0 || pred.best<0;
                    const bool miss=!unknown && pred.target!=pred.best;
                    GridCell("#"+std::to_string(i+1)+(unknown?" ?":miss?" x":" +"),static_cast<int>(i),item,
                             unknown?0.f:.65f,0,unknown?DebuggerMuted():miss?DebuggerWarning():DebuggerSuccess());
                    if (ImGui::IsItemHovered()) ImGui::SetTooltip("Target   %s\nPredicted   %s",
                         Class(r,pred.target).c_str(),Class(r,pred.best).c_str());
                }
                ImGui::EndTable();
            }
            Note("+ correct     x mismatch     ? unavailable");
            if (ImGui::TreeNode("Recorded model path")) {
                for (const auto& layer:layers) Note(layer.node_name);
                ImGui::TreePop();
            }
        }
        selected_layer_sample_=item;
    };
    auto path=[&]() {
        if (tab==3) {
            AuditPath(Recording(),r.trace,view.batch?&*view.batch:nullptr,view.head);
            if (r.trace.available) {
                Fact("Batch order",r.trace.shuffled?"Shuffled":"Ordered");
                Fact("Loss",r.trace.objective);
            }
            return;
        }
        CardHeading("Data path");
        Note("Saved graph settings. Individual transforms may differ.");
        const auto& graph=Recording();
        if (graph.nodes.empty()) Note("No saved graph.");
        else {
            // Follow inbound graph links, independent of current canvas IDs or creation order.
            std::vector<int> seen;
            const auto visit=[&](auto&& self,int id)->void {
                if (seen.size()>=128 || std::find(seen.begin(),seen.end(),id)!=seen.end()) return;
                const auto* node=graph.Find(id);
                if (!node) return;
                seen.push_back(id);
                for (const auto& edge:graph.edges) if (edge[2]==id) self(self,edge[0]);
                Note(node->name,DebuggerBright());
            };
            for (int id:r.module_nodes) if (id>=0 && graph.Find(id)) {
                for (const auto& edge:graph.edges) if (edge[2]==id) visit(visit,edge[0]);
                break;
            }
            if (seen.empty()) Note("No recorded input path.");
        }
        if (r.trace.available) {
            Fact("Batch order",r.trace.shuffled?"Shuffled":"Ordered");
            Fact("Loss",r.trace.objective);
        }
        Policy(r.trace);
        Totals(r.trace.counts);
        if (ui::SecondaryButton("Review split")) tab=3;
    };
    if (inspector) { content(); return; }
    if (compact) {
        if (view.section==3) path();
        else {
            inspector=view.section==2;
            content();
        }
        return;
    }
    if (ImGui::GetContentRegionAvail().x>720.f &&
        ImGui::BeginTable("##sampleLayout",2,ImGuiTableFlags_SizingStretchProp)) {
        ImGui::TableSetupColumn("Path",ImGuiTableColumnFlags_WidthFixed,222.f);
        ImGui::TableSetupColumn("Selection",ImGuiTableColumnFlags_WidthStretch);
        ImGui::TableNextColumn();
        if (BeginCard("##tracePath")) path();
        EndCard();
        ImGui::TableNextColumn();
        if (BeginCard("##traceBody")) content();
        EndCard();
        ImGui::EndTable();
    } else {
        if (ImGui::CollapsingHeader("Data path and split")) path();
        content();
    }
    if (!inspector_beside_workspace_ && ImGui::CollapsingHeader("Sample inspector", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::PushID("inlineTrace");
        inspector=true;
        content();
        ImGui::PopID();
    }
}
} // namespace cyxwiz
