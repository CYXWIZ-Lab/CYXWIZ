#include "studio_debugger_panel.h"
#include "studio_debugger_widgets.h"
#include "../../core/backward_history.h"
#include "../../core/layer_tensor_reader.h"
#include "../../core/project_manager.h"
#include "../../core/studio_recording.h"

#include <cmath>
#include <cstdio>
#include <limits>

namespace cyxwiz {
namespace st = sample_trace;
namespace bh = backward_history;

struct StudioDebuggerPanel::SampleTraceView {
    std::string project, run, error;
    int epoch = 0;
    size_t slot = 0, head = 0;
    bool loading = false;
    std::optional<bh::Pass> batch;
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
void Audit(const TrainingRunRecord& r, bool inspector) {
    const auto& f = r.trace;
    if (inspector) {
        CardHeading("Split evidence");
        if (f.available) Fact("Split seed", std::to_string(f.seed));
        if (f.membership.empty()) Note("No ordered partition key. Counts alone cannot establish row membership.", DebuggerWarning());
        else {
            Note("Prepared row assignments recorded.", DebuggerSuccess());
            if (ImGui::TreeNode("Assignment digest")) { Note(f.membership); ImGui::TreePop(); }
        }
        Note("Compare the source, split settings and assignment key before comparing batches.");
        return;
    }
    CardHeading("Split audit");
    Policy(f);
    if (f.counts.size()==3) {
        CardHeading("Examples used by the loaders");
        Totals(f.counts);
    }
    if (f.assigned.size()==3 && f.assigned!=f.counts) {
        CardHeading("Assigned before resampling");
        Totals(f.assigned);
    }
    if (f.classes.size()!=3 || f.classes[0].empty() || f.classes[0].size()!=f.classes[1].size() ||
        f.classes[0].size()!=f.classes[2].size() || f.classes[0].size()>128) {
        Note("Class counts unavailable. Split totals do not establish class balance.");
        return;
    }
    CardHeading("Prepared class counts");
    Note("Counts precede any class balancing or batch shuffling.");
    for (size_t c=0; c<f.classes[0].size(); ++c) {
        ImGui::Spacing();
        Note(Class(r, static_cast<int>(c)), DebuggerAccentText());
        for (size_t part=0; part<3; ++part) {
            const auto count = f.classes[part][c];
            const double share = f.assigned.size()==3 && f.assigned[part]>0 ?
                static_cast<double>(count)/static_cast<double>(f.assigned[part]) : 0;
            Score(roles[part], share, std::to_string(count)+"   "+Percent(share),
                  part==0 ? DebuggerSuccess() : part==1 ? DebuggerAccentText() : DebuggerInfo());
        }
    }
}
void GridCell(const std::string& label, int key, size_t& index, float intensity, int gap, ImVec4 base = DebuggerSuccess()) {
    ImGui::PushID(key);
    const bool selected = static_cast<size_t>(key)==index;
    const auto color = gap==1 ? DebuggerWarning() : gap==2 ? DebuggerMuted() : base;
    const float available = ImGui::GetContentRegionAvail().x;
    ImGui::PushStyleColor(ImGuiCol_Button, DebuggerWithAlpha(color, gap ? .12f : .10f + .36f*intensity));
    const bool clicked = ImGui::Button(label.c_str(), ImVec2(available,0));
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
        if (ev.count>ev.values.size()) Note("Amber stripes indicate partial gradients. Gray stripes indicate none.",DebuggerWarning());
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
        cursor.trace=view;
        view->epoch=cursor.epoch;
        view->run=r.run_id;
        view->project=project;
        if (view->epoch<=bh::kEpochs) {
            view->loading=true;
            auto data=std::make_shared<std::optional<bh::Pass>>();
            AsyncTaskManager::Instance().RunAsync("Studio Debugger: read training batch",
                [data,id=view->run,epoch=view->epoch](LambdaTask&) { *data=bh::Load(id,epoch); },nullptr,
                [data,weak=std::weak_ptr<SampleTraceView>(view)](bool ok,const std::string&) {
                    if (auto v=weak.lock()) {
                        v->loading=false;
                        if (ok) v->batch=std::move(*data);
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
    auto content=[&]() {
        if (tab==3) {
            Audit(r,inspector);
            if (inspector && ui::SecondaryButton("Return to batch")) tab=0;
            return;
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
        if (tab==0) {
            if (view.loading) { Note("Reading saved batch..."); return; }
            if (!view.error.empty()) { Note(view.error,DebuggerWarning()); return; }
            if (view.batch) Training(r,*view.batch,view.slot,view.head,inspector);
            else {
                Note(view.epoch>bh::kEpochs ? "Backward history covers only the first eight epochs." :
                                             "No training batch saved for this epoch.",DebuggerWarning());
                Note("Enable Record backward history in Layer capture before a supported run.");
            }
            if (inspector && ui::SecondaryButton("See fixed evaluation")) tab=1;
            return;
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
        auto& item=cursor.trace_item;
        const size_t n=view.items.size();
        if (item>=n) item=0;
        if (inspector) {
            Pager(item,n);
            ImGui::TextWrapped("Item %zu of %zu",item+1,n);
            Result(r,view.items[item],true);
            if (item<r.trace.evaluation_rows.size()) {
                Fact("Source index",std::to_string(r.trace.evaluation_rows[item]));
                const int role=item<r.trace.evaluation_parts.size()?r.trace.evaluation_parts[item]:-1;
                Fact("Split",role>=0 && role<3 ? roles[role] : "Unknown");
            } else Note("Source row and split unknown.");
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
        if (tab!=3) {
            Policy(r.trace);
            Totals(r.trace.counts);
            if (ui::SecondaryButton("Review split")) tab=3;
        }
    };
    if (inspector) { content(); return; }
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
