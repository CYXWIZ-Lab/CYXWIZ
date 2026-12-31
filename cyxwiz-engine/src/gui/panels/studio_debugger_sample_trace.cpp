#include "studio_debugger_panel.h"
#include "studio_debugger_widgets.h"
#include "studio_debugger_visuals.h"
#include "studio_debugger_trace.h"
#include "../../core/backward_history.h"
#include "../../core/sample_origin_presentation.h"
#include "../../core/debug_preparation.h"
#include "../../core/split_fit_audit.h"
#include "../../core/validation_trace_presentation.h"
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
namespace vt = validation_trace;

struct PinCursor {
    int section = 0;
    size_t event = SIZE_MAX, element = 0, stage = 0, resolved = SIZE_MAX;
};

using ValidationTrend=std::vector<std::vector<bh::ValidationHead>>;

struct SplitSelection {
    int page = 0, transform = 0;
    size_t pair = 0, window = SIZE_MAX, row = SIZE_MAX, column = 0, checked = SIZE_MAX;
    std::optional<std::vector<st::WindowPair>> pairs;
    st::FitAudit fit;
};

struct StudioDebuggerPanel::SampleTraceView {
    SplitSelection split;
    bool preview_reference = false;
    std::unique_ptr<result_trace::State> result;
    std::shared_ptr<studio_visuals::State> visuals;
    ValidationTrend trend;
    PinCursor pin{3}, validation_pin;
    int last_pass = 0;
    vt::Cursor selection;
    std::optional<bh::Validation> validation, prior;
    std::string validation_error;
    std::string project, run, error;
    int epoch = 0;
    size_t slot = 0, head = 0;
    bool loading = false;
    std::optional<bh::Pass> batch;
    st::Facts active;
    struct Reference : st::Reference { std::vector<std::string> class_names; };
    std::shared_ptr<Reference> reference;
    std::string scope;
    int section = 0;
    int audit_source = -1;
    uint64_t capture = 0;
    int fixed_loss = -1, fixed_pin = -1;
    std::vector<size_t> filtered;
    size_t fixed_layer = result_trace::none;
    std::string fixed_rule;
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

std::string AuditMethod(const st::Facts& f) {
    if (!f.windows.spans.empty()) return "Forecast windows";
    return f.policy.empty() ? "Unverified" : f.policy;
}
void Policy(const st::Facts& f) {
    if (!f.available) { Note("Split evidence was not saved with this run."); return; }
    if (!f.windows.spans.empty()) {
        Fact("Recorded split",AuditMethod(f));
        Fact("Excluded windows",std::to_string(f.windows.purged));
        Tip("These windows have no assigned role. The exact configured boundary rule was not saved.");
        return;
    }
    Fact("Requested", f.stratified ? "Stratified" : "Unstratified");
    Fact("Applied policy", AuditMethod(f));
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
        const auto seed=[](const auto& f){return f.windows.spans.empty()?std::to_string(f.seed):std::string("Not used");};
        const auto key=[](const auto& s){return s.empty()?std::string("Missing"):s.substr(0,10);};
        row("", "Active "+ShortId(run), "Reference "+ShortId(ref.run));
        row("Recorded split",AuditMethod(active),AuditMethod(other));
        row("Split seed",seed(active),seed(other));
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
void Audit(const st::Facts& f, const std::vector<std::string>& class_names) {
    if (!f.available) {
        Note("No split capture. Enable Record backward history in Layer capture before a supported run.",DebuggerWarning());
        return;
    }
    if (!f.windows.spans.empty()) CardHeading("Forecast boundaries");
    else Note(f.policy.empty()?"Split method unverified":f.policy=="By class"?"Rows were split by class":
         f.policy=="Grouped"?"Grouped split policy":f.policy=="Separate sources"?"Roles use separate sources":"Split audit",
         f.policy.empty()?DebuggerWarning():DebuggerBright());
    Policy(f);
    if (f.windows.spans.empty()) Fact("Split seed",std::to_string(f.seed));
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
    if (!f.windows.spans.empty()) return;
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
            Note(layer_view::ClassName(static_cast<int>(c),class_names),DebuggerAccentText());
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
std::string PinLabel(const bh::Event& e, size_t index) {
    return std::to_string(index+1)+"   "+e.name+" #"+std::to_string(e.node)+
        (e.input?"   In ":"   Out ")+(e.pin<0?"?":std::to_string(e.pin))+
        (e.call>1?"   Call "+std::to_string(e.call):"");
}

void SelectPin(PinCursor& pin,const bh::Pass& pass,size_t slot,size_t next) {
    size_t element=0;
    if (pin.event<pass.events.size()) {
        const auto& a=pass.events[pin.event];
        const auto& b=pass.events[next];
        const auto width=st::Gradient(a.values,a.shape,pass.rows.size(),slot).width;
        const auto other=st::Gradient(b.values,b.shape,pass.rows.size(),slot).width;
        if (other && pin.element<width) {
            const auto mapped=bh::MapIndex(pass,pin.event,next,slot*width+pin.element);
            if (mapped && *mapped/other==slot) element=*mapped%other;
        }
    }
    pin.event=next;
    pin.element=element;
    pin.section=0;
}

// Follow only the prediction route. A shared pin keeps the current head.
void FollowHead(const StudioRecording& graph, const std::vector<const bh::Event*>& losses,
                const bh::Event& selected, size_t& head) {
    if (losses.size()<2) return;
    std::optional<size_t> owner;
    for (size_t h=0;h<losses.size();++h) {
        const auto& loss=*losses[h];
        if (&selected==&loss) { head=h; return; }
        std::vector<int> seen;
        auto reaches=[&](auto&& self,int id)->bool {
            if (seen.size()>=512 || std::find(seen.begin(),seen.end(),id)!=seen.end()) return false;
            seen.push_back(id);
            for (const auto& edge:graph.edges) {
                if (edge[2]!=id || (id==loss.node && edge[3]!=loss.pin)) continue;
                if (selected.input ? (id==selected.node && edge[3]==selected.pin) :
                                     (edge[0]==selected.node && edge[1]==selected.pin)) return true;
                if (self(self,edge[0])) return true;
            }
            return false;
        };
        if (!reaches(reaches,loss.node)) continue;
        if (owner) return;
        owner=h;
    }
    if (owner) head=*owner;
}

void PinLinks(const bh::Pass& pass,PinCursor& pin,size_t slot,size_t width) {
    const auto current=pin.event;
    const auto& ev=pass.events[current];
    const size_t index=slot*width+pin.element;
    std::vector<size_t> branches;
    size_t outputs=0;
    for (size_t i=0;i<pass.events.size();++i) {
        const auto& e=pass.events[i];
        if (!e.input && e.node==ev.node && e.pin==ev.pin) ++outputs;
        if (ev.pin>=0 && !ev.input && e.input && e.source==ev.node && e.output==ev.pin)
            branches.push_back(i);
    }
    const bool split=branches.size()>1;
    const bool multiple_sources=ev.input && std::count_if(pass.events.begin(),pass.events.end(),
        [&](const auto& e){return !e.input && ev.source==e.node && ev.output==e.pin;})>1;
    if (multiple_sources || outputs>1)
        Note("Several calls share this pin. Select the call in the event list.",DebuggerWarning());
    if (split) {
        CardHeading("Branch sum");
        const auto check=outputs==1 && width ? bh::CheckBranch(pass,current,index,branches) : std::nullopt;
        if (check) {
            Fact("Sum of returns",Number(check->sum));
            Fact("Saved output",Number(ev.values[index]));
            Note(check->matches?"Within tolerance":"Outside tolerance",
                 check->matches?DebuggerSuccess():DebuggerWarning());
            if (ImGui::TreeNode("Precision and residual")) {
                ImGui::TextWrapped("Sum %.14g\nOutput %.14g\nResidual %.9g\nLimit %.9g",
                    check->sum,ev.values[index],check->residual,check->tolerance);
                Note("Sum minus output, checked before display rounding. Limit is 1e-6 + 1e-5 times the absolute output.");
                ImGui::TreePop();
            }
        } else Note("Incomplete or ambiguous branch evidence. No sum verdict.",DebuggerWarning());
    }
    for (size_t i=0;i<pass.events.size();++i) {
        const auto& e=pass.events[i];
        const bool same=e.node==ev.node && e.module==ev.module && e.call==ev.call && e.input!=ev.input;
        const bool upstream=ev.input && ev.source>=0 && ev.output>=0 && !e.input &&
                            e.node==ev.source && e.pin==ev.output;
        const bool branch=std::find(branches.begin(),branches.end(),i)!=branches.end();
        if (!same && !(upstream && !multiple_sources) && !(branch && outputs==1)) continue;
        ImGui::PushID(static_cast<int>(i));
        std::string label=upstream?"Source":same?(ev.input?"Inspect output":"Inspect input"):"Return";
        label+=" "+std::to_string(e.pin);
        if (ui::SecondaryButton(label.c_str())) SelectPin(pin,pass,slot,i);
        Tip("Inspect this recorded event. Keep the element when a direct mapping exists.");
        SameLineIfFits(120.f);
        Note(PinLabel(e,i));
        if (branch && split) Fact("Contribution",width && e.shape==ev.shape && index<e.values.size()
                                   ? Number(e.values[index]) : "Unavailable");
        ImGui::PopID();
    }
}

const bh::RowLoss* RowTerms(const bh::Pass& pass,const bh::Event& ev) {
    const bh::RowLoss* match=nullptr;
    for (const auto& item:pass.losses) if (item.node==ev.node && item.pin==ev.pin) {
        if (match) return nullptr;
        match=&item;
    }
    return match;
}

void AllHeads(const bh::Pass& pass,size_t slot) {
    if (pass.weights.size()<2) return;
    double row=0,batch=0;
    for (size_t i=0;i<pass.weights.size();++i) {
        const auto it=std::find_if(pass.events.begin(),pass.events.end(),[&](const bh::Event& e){
            return e.input && e.op=="Loss" && -2LL-e.module==static_cast<long long>(i);
        });
        const auto* term=it==pass.events.end()?nullptr:RowTerms(pass,*it);
        const auto v=term?bh::Contribution(*term,slot,pass.weights[i]):std::nullopt;
        if (!v) { Note("Combined total unavailable. A head is missing exact terms."); return; }
        row+=*v;
        batch+=double(term->reduced)*pass.weights[i];
    }
    Fact("Row across all heads",Number(row));
    Fact("Batch across all heads",Number(batch));
    Tip("Sum of weighted head losses before any separate regularization.");
}

void LossDetail(const bh::Pass& pass,const bh::Event& ev,size_t& slot) {
    Note(ev.name+" #"+std::to_string(ev.node),DebuggerBright());
    const auto h=static_cast<size_t>(-2LL-ev.module);
    const auto* loss=RowTerms(pass,ev);
    if (!loss || h>=pass.weights.size()) {
        Note("No exact reduction was recorded for this head. A prediction or gradient alone cannot recover it.");
        return;
    }
    const auto weight=pass.weights[h];
    const auto value=bh::Contribution(*loss,slot,weight);
    if (!value) { Note("Reduction is undefined or non-finite.",DebuggerWarning()); return; }
    Note(!loss->valid[slot]?"Ignored by this head":loss->mass[slot]==0?"Zero target weight":"Included",
         !loss->valid[slot]?DebuggerMuted():DebuggerSuccess());
    Fact("Objective",loss->kind);
    if (loss->kind=="Smooth L1" || loss->kind=="Huber") Fact("Transition",Number(loss->parameter));
    if (loss->kind=="BCE with logits") Fact("Positive weight",Number(loss->parameter));
    Fact("Row term",Number(loss->terms[slot]));
    Tip("Sum of this slot's included terms before the batch reduction and head weight.");
    if (loss->mean) {
        Fact("Row share of divisor",Number(loss->mass[slot]));
        Tip("Amount this row adds to the mean divisor before smoothing. A zero weight can still leave a smoothed term.");
    }
    if (loss->class_weight_count && ImGui::TreeNode("Class weights")) {
        for (size_t j=0;j<loss->class_weights.size();++j)
            Fact(("Class "+std::to_string(j)).c_str(),Number(loss->class_weights[j]));
        if (loss->class_weight_count>loss->class_weights.size()) Note("Showing the first 128 class weights.");
        ImGui::TreePop();
    }
    if (loss->kind=="Cross-entropy") Fact("Label smoothing",Percent(loss->smoothing));
    Fact(loss->mean?"Mean divisor":"Sum divisor",Number(loss->denominator));
    Fact("Head weight",Number(weight));
    Fact("Row contribution",Number(*value));
    Note("Row term divided by the divisor, then multiplied by the head weight.");
    double total=0,peak=0;
    size_t largest=0;
    for (size_t i=0;i<pass.rows.size();++i) {
        const auto v=bh::Contribution(*loss,i,weight);
        if (!v) { Note("Batch total unavailable."); return; }
        total+=*v;
        if (std::abs(*v)>peak) { peak=std::abs(*v); largest=i; }
    }
    const double saved=double(loss->reduced)*weight;
    ImGui::Separator();
    Fact("Sum of row contributions",Number(total));
    Fact("Recorded weighted head",Number(saved));
    const bool ok=std::abs(total-saved)<=1e-6+1e-5*std::abs(saved);
    Note(ok?"Within tolerance":"Outside tolerance",ok?DebuggerSuccess():DebuggerWarning());
    Tip("The head total excludes other losses and regularization. Limit is 1e-6 + 1e-5 times its magnitude.");
    AllHeads(pass,slot);
    const auto ratio=peak?std::abs(*value)/peak:0;
    Score("Relative to largest row",ratio,Percent(ratio),DebuggerInfo());
    if (ui::SecondaryButton("Largest magnitude",peak>0)) slot=largest;
    Tip("Select the slot with the largest absolute contribution in this head.");
}

void TransformDetail(const std::vector<bh::TransformStep>& transforms,size_t slot,PinCursor& pin) {
    CardHeading("Recorded transformations");
    if (transforms.empty() || slot>=transforms.front().decisions.size()) {
        Note("No per-draw history for this slot. Saved connections show only the graph route.");
        return;
    }
    if (pin.stage>=transforms.size()) pin.stage=0;
    ImGui::PushID("stages");
    if (transforms.size()>1) {
        if (ui::SecondaryButton("Previous stage",pin.stage>0)) --pin.stage;
        Tip("Read the preceding transformation for this same slot.");
        SameLineIfFits(110.f);
        if (ui::SecondaryButton("Next stage",pin.stage+1<transforms.size())) ++pin.stage;
        Tip("Read the next transformation saved for this slot.");
    }
    ImGui::PopID();
    constexpr size_t page=6;
    if (transforms.size()>page) {
        if (ui::SecondaryButton("First",pin.stage>0)) pin.stage=0;
        Tip("Jump to the first recorded stage.");
        SameLineIfFits(65.f);
        if (ui::SecondaryButton("Last",pin.stage+1<transforms.size())) pin.stage=transforms.size()-1;
        Tip("Jump to the last recorded stage. Further stages may have been omitted.");
        ImGui::TextWrapped("Stage %zu of %zu saved",pin.stage+1,transforms.size());
    }
    const auto first=pin.stage/page*page;
    for (size_t i=first;i<std::min(first+page,transforms.size());++i) {
        const auto& step=transforms[i];
        ImGui::PushID(static_cast<int>(i));
        if (ImGui::Selectable((std::to_string(i+1)+"   "+step.name).c_str(),i==pin.stage)) pin.stage=i;
        Tip(step.name.c_str());
        ImGui::PopID();
    }
    const auto& selected=transforms[pin.stage];
    Fact("Before",selected.before);
    Fact("After",selected.after);
    Note(selected.decisions[slot],DebuggerBright());
    Note("Recorded during batch assembly. Earlier dataset preparation may be outside this history.");
}

void AuditPath(const StudioRecording& graph,const st::Facts& f,const bh::Pass* pass,size_t head,PinCursor* pin=nullptr,size_t slot=0) {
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
                if (pin) {
                    size_t match=0,count=0;
                    for (const auto& e:pass->events) {
                        if (e.input && e.node==id && e.pin==edge[3] && e.source==edge[0] && e.output==edge[1]) {
                            ++count;
                            match=&e-pass->events.data();
                        }
                    }
                    if (count==1) {
                        ImGui::PushID(static_cast<int>(links));
                        const auto label="Inspect event "+std::to_string(match+1);
                        if (ui::SecondaryButton(label.c_str())) SelectPin(*pin,*pass,slot,match);
                        Tip("Follow this connection to its recorded backward event.");
                        ImGui::PopID();
                    } else Note(count?"Several backward calls. Choose a pin event.":"No recorded backward event.");
                }
            }
        };
        visit(visit,loss->node);
        if (!links) Note("No saved connection.");
        if (links>=128) Note("Showing up to 128 links.");
        ImGui::TreePop();
    }
    Note("Saved wiring describes connections. Only recorded transformations establish what ran for this slot.");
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
#include "studio_sample_origin.inl"
void Training(const TrainingRunRecord& run, const bh::Pass& pass, size_t& slot, size_t& head,
              const StudioRecording& graph, PinCursor& pin, bool inspector) {
    const auto rows=pass.rows.size();
    if (!rows) { Note("This batch has no ordered row IDs."); return; }
    if (slot>=rows) slot=0;
    std::vector<const bh::Event*> losses;
    for (const auto& ev : pass.events) if (ev.input && ev.op=="Loss") losses.push_back(&ev);
    if (losses.empty()) {
        if (!inspector) {
            DrawChooser(pass.rows,slot);
            DrawOrigin(pass,slot);
            TransformDetail(pass.transforms,slot,pin);
        } else Note("Reader history only. No loss or pin gradient was retained for this batch.");
        return;
    }
    if (head>=losses.size()) head=0;
    if (!inspector && losses.size()>1) {
        ImGui::SetNextItemWidth(-1.f);
        if (ImGui::BeginCombo("##lossHead", losses[head]->name.c_str())) {
            for (size_t h=0; h<losses.size(); ++h) {
                ImGui::PushID(static_cast<int>(h));
                if (ImGui::Selectable(losses[h]->name.c_str(),h==head)) {
                    head=h;
                    pin.event=losses[h]-pass.events.data();
                    pin.element=0;
                }
                ImGui::PopID();
            }
            ImGui::EndCombo();
        }
        Tip("Inspect this loss head's own gradient at the prediction pin.");
    }
    if (pin.event>=pass.events.size()) pin.event=static_cast<size_t>(losses[head]-pass.events.data());
    if (!inspector) {
        const char* const sections[]={"Selected pin","Transform history","Loss contribution","Origin"};
        SubViewSelector("##batchDetails",sections,4,&pin.section);
        if (pin.section==0) {
            ImGui::SetNextItemWidth(-1.f);
            if (ImGui::BeginCombo("##backwardEvent",PinLabel(pass.events[pin.event],pin.event).c_str())) {
                for (size_t i=0;i<pass.events.size();++i) {
                    ImGui::PushID(static_cast<int>(i));
                    if (ImGui::Selectable(PinLabel(pass.events[i],i).c_str(),i==pin.event))
                        SelectPin(pin,pass,slot,i);
                    if (i==pin.event) ImGui::SetItemDefaultFocus();
                    ImGui::PopID();
                }
                ImGui::EndCombo();
            }
            Tip("Recorded pin events in backward execution order. In and Out refer to the forward graph.");
            if (ui::SecondaryButton("Earlier",pin.event>0)) SelectPin(pin,pass,slot,pin.event-1);
            SameLineIfFits(75.f);
            if (ui::SecondaryButton("Later",pin.event+1<pass.events.size())) SelectPin(pin,pass,slot,pin.event+1);
            SameLineIfFits(110.f);
            if (ui::SecondaryButton("Loss input")) SelectPin(pin,pass,slot,losses[head]-pass.events.data());
            if (pin.resolved!=pin.event) {
                FollowHead(graph,losses,pass.events[pin.event],head);
                pin.resolved=pin.event;
            }
        }
    }
    const auto& ev=pin.section==0?pass.events[pin.event]:*losses[head];
    const bool gradient=pin.section==0 && !ev.Structural();

    const float scale=st::Scale(ev.values);
    if (!inspector) {
        ImGui::TextWrapped("Batch %d    %zu rows    %d updates before this batch",pass.batch,rows,pass.update);
        if (pin.section==3) DrawChooser(pass.rows,slot);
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
                GridCell(std::to_string(pass.rows[i]),static_cast<int>(i),slot,gradient && scale>0 ? s.peak/scale : 0.f,
                         !gradient || s.complete()?0:s.values.empty()?2:1);
                if (ImGui::IsItemHovered()) {
                    if (!gradient) ImGui::SetTooltip("Slot %zu   Row %lld",i+1,static_cast<long long>(pass.rows[i]));
                    else ImGui::SetTooltip("Slot %zu   Row %lld\n%zu of %zu gradient values\n%s",i+1,
                        static_cast<long long>(pass.rows[i]),s.values.size(),s.width,
                        s.values.empty()?"No values for this slot":("Peak magnitude  "+Number(s.peak)).c_str());
                }
            }
            ImGui::EndTable();
        }
        if (gradient && scale>0) Note("Peak gradient magnitude   0 to "+Number(scale));
        if (pin.section==3) {
            DrawOrigin(pass,slot);
            TransformDetail(pass.transforms,slot,pin);
        }
        if (gradient && ev.count>ev.values.size()) Note("~ partial gradient     x no values recorded",DebuggerWarning());
        if (ImGui::TreeNode("Recording identity")) {
            Note("Dataset"); Note(pass.dataset.empty()?"Unknown":pass.dataset);
            Note("Partition"); Note(pass.partition.empty()?"Unverified":pass.partition);
            Note(pass.device);
            ImGui::TreePop();
        }
        return;
    }
    if (pin.section!=3) Pager(slot,rows);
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
    if (pin.section==1) {
        DrawOrigin(pass,slot);
        TransformDetail(pass.transforms,slot,pin);
        AuditPath(graph,run.trace,&pass,head,&pin,slot);
        return;
    }
    if (pin.section==2) {
        CardHeading("Loss contribution");
        LossDetail(pass,ev,slot);
    }
    else if (pin.section==0) {
        Note(PinLabel(ev,pin.event),DebuggerBright());
        if (const auto* n=graph.Find(ev.node);n && n->name!=ev.name)
            Fact("Saved graph",n->name+" #"+std::to_string(ev.node));
        if (ev.Structural()) {
            Note(ev.note,DebuggerInfo());
            if (ev.op=="Embedding" && ev.input)
                Note("Token IDs are discrete indices. Embedding weights can learn, but IDs have no derivative.");
            PinLinks(pass,pin,slot,0);
            return;
        }
        if (s.width) Fact("Values saved",std::to_string(s.values.size())+" of "+std::to_string(s.width));
        Note(s.complete()?"Gradients complete":s.values.empty()?"No gradients saved":"Partial gradients",
             s.complete()?DebuggerSuccess():DebuggerWarning());
        if (pin.element>=s.width) pin.element=0;
        if (s.width>1) {
            int element=static_cast<int>(pin.element);
            ImGui::SetNextItemWidth(-1.f);
            if (ImGui::SliderInt("##element",&element,0,static_cast<int>(std::min<size_t>(s.width-1,INT_MAX/2)),
                                 "Element %d",ImGuiSliderFlags_AlwaysClamp)) pin.element=element;
            Tip("Zero-based position in this slot. Ctrl-click to enter a position.");
        }
        if (s.width) Fact("Signed gradient",pin.element<s.values.size()?Number(s.values[pin.element]):"Unavailable");
        PinLinks(pass,pin,slot,s.width);
    }
    ImGui::Separator();
    const bool scores=pass.columns && losses.size()==1;
    if (scores) {
        const auto first=pass.scores.begin()+slot*pass.columns;
        Result(run,st::Predict({first,first+pass.columns},"softmax",st::Target(pass.targets,rows,slot,pass.columns)),false);
    } else Note("Separate prediction scores unavailable.");
    if (pin.section==2) return;
    if (pin.section==3) {
        if (ImGui::CollapsingHeader("Loss contribution")) {
            const size_t original=slot;
            ImGui::PushID("originLoss");
            LossDetail(pass,ev,slot);
            ImGui::PopID();
            if (slot!=original) return;
        }
        if (!ImGui::CollapsingHeader("Loss input gradient")) return;
    }
    ImGui::Separator();
    if (pin.section!=3) CardHeading(ev.op=="Loss"?"Loss input gradient":"Pin gradient");
    ImGui::TextWrapped("Node %d   Pin %d   %zu / %zu",ev.node,ev.pin,s.values.size(),s.width);
    if (!s.width) { Note("The gradient shape cannot be mapped to batch rows."); return; }
    if (s.values.empty()) { Note("Capture ended before this slot. Missing entries are unknown."); return; }
    Note("Batch scale   0 to "+Number(scale)+". Bars show magnitude. Numbers retain their signs.");
    const size_t end=std::min<size_t>(s.width,128);
    for (size_t i=0; i<end; ++i) {
        const auto name=ev.op=="Loss" && run.class_names.size()==s.width ? Class(run,static_cast<int>(i)) : "Index "+std::to_string(i);
        if (i>=s.values.size()) { Fact(name.c_str(),"Missing"); continue; }
        const auto v=s.values[i];
        Score(name,scale>0 ? std::abs(v)/scale : 0.,Number(v),DebuggerInfo());
    }
    if (end<s.width) Note("Only the first 128 positions can be displayed.");
}
#include "studio_debugger_split_audit.inl"
#include "studio_validation_trace.inl"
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
            view->visuals=cursor.trace->visuals;
            view->section=cursor.trace->section;
            view->split=std::move(cursor.trace->split);
            view->pin.section=cursor.trace->pin.section;
            view->last_pass=cursor.trace->last_pass;
            view->head=cursor.trace->head;
            view->selection=cursor.trace->selection;
            view->trend=cursor.trace->trend;
        }
        cursor.trace=view;
        view->epoch=cursor.epoch;
        view->run=r.run_id;
        view->project=project;
        view->active=r.trace;
        if (view->epoch<=bh::kEpochs) {
            view->loading=true;
            auto data=std::make_shared<SampleTraceView>();
            data->trend=view->trend;
            AsyncTaskManager::Instance().RunAsync("Studio Debugger: read sample history",
                [data,id=view->run,epoch=view->epoch](LambdaTask&) {
                    try { data->batch=bh::Load(id,epoch); }
                    catch (...) { data->error="Could not read the training batch."; }
                    try { data->validation=bh::LoadValidation(id,epoch); }
                    catch (...) { data->validation_error="Could not read validation history."; }
                    if (epoch>1 && data->validation) try { data->prior=bh::LoadValidation(id,epoch-1); }
                    catch (...) { data->prior.reset(); }
                    // Cache only the head summaries. Never retain extra sample pages for plotting.
                    if (data->validation && data->validation->heads.size()>1 && data->trend.empty()) {
                        data->trend.resize(bh::kEpochs);
                        for (int i=1;i<=bh::kEpochs;++i) try {
                            if (i==epoch) data->trend[i-1]=data->validation->heads;
                            else if (i==epoch-1 && data->prior) data->trend[i-1]=data->prior->heads;
                            else if (auto page=bh::LoadValidation(id,i)) data->trend[i-1]=std::move(page->heads);
                        } catch (...) { /* Leave a gap for an unreadable epoch. */ }
                        while (!data->trend.empty() && data->trend.back().empty()) data->trend.pop_back();
                    }
                },nullptr,
                [data,weak=std::weak_ptr<SampleTraceView>(view)](bool ok,const std::string&) {
                    if (auto v=weak.lock()) {
                        v->loading=false;
                        if (!ok) { v->error=v->validation_error="Could not read sample history."; return; }
                        v->batch=std::move(data->batch);
                        v->validation=std::move(data->validation);
                        v->prior=std::move(data->prior);
                        v->trend=std::move(data->trend);
                        v->error=std::move(data->error);
                        v->validation_error=std::move(data->validation_error);
                        if (v->batch && v->active.dataset.empty()) v->active.dataset=v->batch->dataset;
                    }
                });
        }
    }
    auto& view=*cursor.trace;
    int& tab=cursor.trace_tab;
    if (tab==6) {
        cursor.playing=false;
        auto& state=view.result;
        const bool valid=state && (state->trace.backward?
            view.batch && view.batch->epoch==view.epoch && view.batch->run==view.run :
            layer_capture_ && layer_capture_id_==state->capture &&
            layer_capture_label_==EpochCaptureLabel(view.epoch) && !layer_capture_loading_);
        if (!valid) {
            state.reset();
            tab=view.last_pass;
            Note("This recording changed. Select the result again.");
            return;
        }
        const auto& t=state->trace;
        result_trace::Context context{r,view.epoch,Recording(),t.backward?&*view.batch:nullptr,
            t.backward?nullptr:layer_capture_.get(),!t.backward && t.slot<view.items.size()?&view.items[t.slot]:nullptr,
            current_graph,focus_node_callback_,view.fixed_rule};
        if (result_trace::Draw(*state,context,inspector,inspector_beside_workspace_)) {
            tab=view.last_pass;
            state.reset();
        }
        return;
    }
    if (tab>=0 && tab<3) view.last_pass=tab;
    if (!inspector) {
        const char* const modes[]={"Sample origin","Split audit","Replay checks","Visuals"};
        int mode=tab>=3?tab-2:0;
        SubViewSelector("##sampleMode",modes,4,&mode);
        tab=mode?mode+2:view.last_pass;
        if (!mode) {
            const char* const tabs[]={"Training batch","Fixed evaluation","Validation"};
            SubViewSelector("##sampleTabs",tabs,3,&tab);
            view.last_pass=tab;
            if (tab==0 || tab==1) {
                const bool batch=tab==0;
                size_t event=view.pin.event;
                const bool selected=view.pin.section==0;
                if (batch && view.batch && !selected) {
                    event=SIZE_MAX;
                    size_t head=0;
                    for (size_t i=0;i<view.batch->events.size();++i) {
                        const auto& e=view.batch->events[i];
                        if (e.input && e.op=="Loss" && head++==view.head) { event=i; break; }
                    }
                }
                const bool enabled=batch?
                    view.batch && view.batch->run==view.run && view.batch->epoch==view.epoch &&
                    view.slot<view.batch->rows.size() && event<view.batch->events.size() :
                    layer_capture_ && !layer_capture_loading_ && view.capture==layer_capture_id_ &&
                    layer_capture_label_==EpochCaptureLabel(view.epoch) && cursor.trace_item<view.items.size() &&
                    view.items[cursor.trace_item].best>=0 &&
                    (!view.visuals || !view.visuals->Selected() ||
                     (view.fixed_loss==view.visuals->Selected()->loss && view.fixed_pin>=0 &&
                      view.fixed_layer!=result_trace::none));
                if (ui::PrimaryButton("Trace this result",enabled,batch?"Select a retained training event and slot.":
                                      "Select a recorded fixed prediction.")) {
                    auto state=std::make_unique<result_trace::State>();
                    if (batch) {
                        state->trace=result_trace::Training(Recording(),*view.batch,view.slot,event,
                                                          selected?view.pin.element:0);
                    } else {
                        const auto& pred=view.items[cursor.trace_item];
                        state->capture=layer_capture_id_;
                        state->trace=result_trace::Fixed(Recording(),*layer_capture_,view.items.size(),
                            cursor.trace_item,size_t(std::max(0,pred.target>=0?pred.target:pred.best)),
                            view.fixed_layer,view.fixed_pin);
                    }
                    state->selected=state->trace.start;
                    view.result=std::move(state);
                    cursor.playing=false;
                    tab=6;
                    ImGui::SetScrollY(0);
                    return;
                }
                Tip(batch?(selected?"Trace this saved pin, slot and element.":"Start at the selected loss head's first gradient element."):
                    "Trace the target class or, when unlabeled, the predicted class through the recorded evaluation.");
            }
        }
    } else {
        ImGui::TextWrapped("Epoch %d    %s",view.epoch,tab==0?"Training":tab==1?"Fixed evaluation":tab==2?"Validation":tab==3?"Split audit":tab==4?"Replay checks":"Visuals");
        ImGui::Spacing();
    }
    auto rowLink=[&](const SelectedDraw& draw) {
        if (draw.source>=0) Fact("Source node","#"+std::to_string(draw.source));
        if (draw.row<0 || draw.source<0 || draw.part<0 || !training_preparation_ ||
            !training_preparation_->mapped || training_preparation_->source!=draw.source) return;
        const auto* row=training_preparation_->At(static_cast<size_t>(draw.row));
        if (!row || row->part!=draw.part) return;
        if (ui::LinkButton("Open row history")) {
            SelectSection(StudioDebuggerSection::Runtime);
            section_view_[int(StudioDebuggerSection::Runtime)]=2;
            preparation_run_=view.run+"/ready";
            preparation_filter_=-1;
            preparation_row_=static_cast<size_t>(draw.row);
            preparation_step_=preparation_column_=0;
        }
        Tip("Open the matching source row in Runtime, Data preparation.");
    };
    if (tab==5) {
        // Keep one set of visual cursors per run. Only explicit inspector actions change Sample origin.
        if (!view.visuals) view.visuals=std::make_shared<studio_visuals::State>();
        auto& state=*view.visuals;
        const auto jump=studio_visuals::Draw(state,r,view.epoch,shown_training_captures_,Recording(),
            view.batch ? &*view.batch : nullptr,view.loading,inspector,inspector_beside_workspace_);
        if (jump==studio_visuals::Jump::Epoch) {
            cursor.playing=false;
            SeekReplayEpoch(state.seek);
            return;
        }
        if (jump==studio_visuals::Jump::Fixed) {
            cursor.playing=false;
            ImGui::SetScrollY(0);
            cursor.trace_item=state.item;
            view.filtered=state.filter ? studio_visuals::Filter(state.predictions->result,state.filter)
                                      : std::vector<size_t>{};
            tab=view.last_pass=1;
        } else if (jump!=studio_visuals::Jump::None && view.batch) {
            const bool cell=jump==studio_visuals::Jump::Gradient;
            const auto event=cell?state.gradient.index:state.event.index;
            if (event<view.batch->events.size()) {
                view.slot=cell?state.slot:0;
                view.pin.event=event;
                view.pin.element=cell?state.element:0;
                view.pin.resolved=SIZE_MAX;
                view.pin.section=0;
                tab=view.last_pass=0;
            }
        }
        return;
    }
    if (tab==4) {
        if (view.loading) { Note("Reading saved sample evidence..."); return; }
        const auto draw=CurrentDraw(view,r.trace,cursor.trace_item);
        if (draw.row<0) { Note("Select a retained sample in Sample origin to review its evidence."); return; }
        auto verify=[&]() {
            if (inspector || !shown_training_record_ || shown_training_record_->run_id!=view.run) return;
            ImGui::Separator();
            ImGui::PushID("sampleOptimizer");
            RenderOptimizer(view.run+"/"+std::to_string(view.epoch)+"/"+draw.key);
            ImGui::PopID();
        };
        if (!inspector && inspector_beside_workspace_) {
            CardHeading("Verify a checkpoint");
            Note("Check the recorded sample in the inspector. Choose a retained checkpoint to verify the whole training step.");
            verify();
            return;
        }
        CardHeading("Recorded sample");
        Note(draw.title,DebuggerBright());
        if (!draw.detail.position.empty()) {
            Fact(draw.detail.reader.c_str(),draw.detail.position);
            Fact("Reader index",draw.detail.local_index);
            Tip("The reader counts from zero. A window can span several source tokens.");
        } else Fact(draw.detail.available?draw.detail.reader.c_str():"Source index",std::to_string(draw.row));
        rowLink(draw);
        if (draw.detail.available) {
            Fact("Draw in pass",draw.detail.draw);
            Note(draw.detail.coverage,draw.detail.omitted?DebuggerWarning():DebuggerInfo());
            Note(draw.detail.restart);
        } else Note("Fixed evaluation is independent of training draws.");
        CardHeading("Replay coverage");
        Fact("Saved evidence","Read only");
        Fact("Split membership",draw.part>=0 && draw.part<3?roles[draw.part]:"Unknown");
        Note("A split match alone cannot verify sample order or transformations.");
        Fact("Model re-evaluation","Requires a matching graph and loaded inputs.");
        Note("Optimizer verification compares checkpoints using a private copy. It does not reconstruct an individual draw.");
        verify();
        return;
    }
    auto compare=[&]() {
        CardHeading("Compare splits");
        if (!r.trace.available) Note("The active run has no saved assignments. You can still inspect another recording.");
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
                    view.preview_reference=false;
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
            view.preview_reference=false;
            view.reference=std::make_shared<SampleTraceView::Reference>();
            view.reference->run=id;
            auto data=std::make_shared<SampleTraceView::Reference>();
            AsyncTaskManager::Instance().RunAsync("Studio Debugger: compare splits",
                [data,id,scope,epoch=view.epoch](LambdaTask&) {
                    const auto other=LoadTrainingRunRecord(id);
                    if (!other || other->run_id!=id ||
                        (!scope.empty() && StudioRecording::Decode(other->studio_graph).project!=scope))
                        throw std::runtime_error("Recording unavailable");
                    data->facts=other->trace;
                    data->class_names=other->class_names;
                    if (data->facts.available && data->facts.dataset.empty() && epoch<=bh::kEpochs) {
                        try {
                            if (auto pass=bh::Load(id,epoch)) data->facts.dataset=pass->dataset;
                        } catch (const std::exception&) { /* Keep saved roles even without a readable batch. */ }
                    }
                },nullptr,[data,weak=std::weak_ptr<SampleTraceView::Reference>(view.reference)](bool ok,const std::string&) {
                    if (auto result=weak.lock()) {
                        result->loading=false;
                        result->failed=!ok;
                        if (ok) {
                            result->facts=std::move(data->facts);
                            result->class_names=std::move(data->class_names);
                        }
                    }
                });
        }
        if (view.loading && r.trace.dataset.empty()) { Note("Reading active dataset key..."); return; }
        const auto& ref=*view.reference;
        if (view.preview_reference && !ref.failed && !ref.loading && ref.facts.available) {
            if (ui::LinkButton(("Back to comparison "+ShortId(r.run_id)).c_str())) view.preview_reference=false;
            CardHeading(("Reference "+ShortId(id)).c_str());
            Note("Preview only. The sample inspector still follows the active recording.");
            ImGui::PushID("referenceSummary");
            Audit(ref.facts,ref.class_names);
            ImGui::PopID();
            return;
        }
        SplitComparison(view.active,r.run_id,ref);
        if (!ref.failed && !ref.loading && ref.facts.available &&
            ui::LinkButton(("Review split "+ShortId(id)).c_str())) view.preview_reference=true;
    };
    const bool compact=tab==3 && !inspector && !inspector_beside_workspace_;
    if (tab==3 && !inspector) {
        const char* const groups[]={"Audit","Compare","Inspector","Graph"};
        if (!compact && view.section>1) view.section=0;
        SubViewSelector("##auditSections",groups,compact?4:2,&view.section);
        Fact("Active recording",ShortId(r.run_id));
    }
    auto content=[&]() {
        if (tab==3) {
            if (!inspector) {
                if (view.section==1) { compare(); return; }
                auto& s=view.split;
                const char* const topics[]={"Overview","Leakage","Time","Groups","Fit history"};
                SubViewSelector("##auditTopic",topics,5,&s.page);
                const auto* h=training_preparation_.get();
                ImGui::PushID(r.run_id.c_str());
                ImGui::PushID(s.page);
                if (s.page==0) {
                    const auto& f=r.trace;
                    if (f.available) {
                        CardHeading("Evidence");
                        if (f.pairs.Available()) {
                            Fact("Train / Validation",st::PairTitle(f.pairs.validation));
                            Fact("Train / Test",st::PairTitle(f.pairs.test));
                        } else Fact("Source checks","Unavailable");
                        const bool compare_roles=std::count_if(f.assigned.begin(),f.assigned.end(),
                            [](auto n){return n>0;})>1;
                        if (split_view::HasWindowPair(f.windows)) {
                            if (!s.pairs) s.pairs=st::WindowPairs(f.windows);
                            if (s.pairs->empty()) Fact("Shared target pairs",f.windows.Complete()?"0":"0 in retained windows");
                            else {
                                Note(std::to_string(s.pairs->size())+" overlapping forecast pairs"+
                                     (f.windows.Complete()?"":" in retained windows"),DebuggerWarning());
                                if (ui::LinkButton("Inspect shared targets")) s.page=2;
                                Tip("Highlight the exact shared source positions in Time.");
                            }
                        }
                        if (compare_roles && f.groups.checked && f.groups.Valid()) Fact("Shared groups",std::to_string(f.groups.shared)+
                            (f.groups.Complete()?"":" in checked subset"));
                        Fact("Fit evidence",h && h->vocabulary.Available()?"Vocabulary counts":
                             h && h->mapped && !h->rows.empty()?"Row history":"Unavailable");
                        ImGui::Separator();
                    }
                    Audit(f,r.class_names);
                    if (ui::LinkButton("Compare saved runs")) view.section=1;
                } else if (s.page==1) split_view::SourceChecks(r.trace,view.batch?&*view.batch:nullptr);
                else if (s.page==2) split_view::Timeline(s,r.trace.windows);
                else if (s.page==3) split_view::GroupMatrix(r.trace);
                else if (split_view::FitHistory(s,h,r.trace) && h) {
                    SelectSection(StudioDebuggerSection::Runtime);
                    section_view_[int(StudioDebuggerSection::Runtime)]=2;
                    preparation_run_=view.run+"/ready";
                    preparation_filter_=-1;
                    preparation_row_=h->first+s.row;
                    preparation_column_=int(s.column);
                    preparation_step_=s.transform?4:h->fill>=0?2:0;
                }
                ImGui::PopID();
                ImGui::PopID();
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
            if (view.loading) { Note("Reading validation samples..."); return; }
            if (!view.validation_error.empty()) Note(view.validation_error,DebuggerWarning());
            if (view.validation) {
                int seek=0;
                ValidationSamples(*view.validation,view.prior,view.selection,view.validation_pin,inspector,view.trend,seek);
                if (inspector && !seek) rowLink(CurrentDraw(view,r.trace,cursor.trace_item));
                if (seek) {
                    cursor.playing=false;
                    SeekReplayEpoch(seek);
                    return;
                }
                if (inspector && ui::SecondaryButton("Fixed evaluation")) tab=1;
                return;
            }
            if (inspector) {
                CardHeading("Inspect individual predictions");
                Note("Use a fixed evaluation item to follow one prediction across epochs. Its split can differ from validation.");
                if (ui::SecondaryButton("Fixed evaluation")) tab=1;
                return;
            }
            CardHeading("Validation summary");
            for (const auto& row:r.epochs) if (row.epoch==view.epoch) {
                Fact("Loss",row.val_loss ? Number(*row.val_loss) : "Not captured");
                Fact(RunMetricName(r.Metric()), row.val_metric
                     ? (ScoreIsPercent(r.Metric()) ? Percent(*row.val_metric) : Number(*row.val_metric))
                     : row.val_no_pairs ? "No comparable pairs" : "Not captured");
            }
            Note("No individual validation samples saved for this epoch. Record backward history before a supported run.");
            return;
        }
        if (tab==0 || (tab==3 && cursor.audit_batch)) {
            if (view.loading) { Note("Reading saved batch..."); return; }
            if (!view.error.empty()) { Note(view.error,DebuggerWarning()); return; }
            if (view.batch) {
                if (tab==3) Training(r,*view.batch,view.slot,view.head,Recording(),view.pin,false);
                Training(r,*view.batch,view.slot,view.head,Recording(),view.pin,inspector);
                if (tab==0 && inspector) rowLink(CurrentDraw(view,r.trace,cursor.trace_item));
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
        if (!view.visuals) view.visuals=std::make_shared<studio_visuals::State>();
        auto& visual=*view.visuals;
        const auto previous=visual.selected;
        const auto* frame=studio_visuals::FixedFrame(visual,r,Recording(),view.epoch,!inspector);
        if (visual.selected!=previous || tab!=1) view.filtered.clear();
        const int loss=visual.Selected()?visual.Selected()->loss:-1;
        if (visual.Selected() && (!frame || !frame->reason.empty())) {
            view.items.clear();
            view.capture=0;
            Note(frame?frame->reason:"Reading fixed output...");
            return;
        }
        if (view.capture!=layer_capture_id_ || view.fixed_loss!=loss) {
            view.fixed_loss=loss;
            view.fixed_layer=result_trace::none;
            view.fixed_pin=-1;
            view.fixed_rule=frame?frame->rule:r.output_rule;
            view.capture=layer_capture_id_;
            view.items.clear();
            view.output.clear();
            const CapturedTensor* final=nullptr;
            if (frame) {
                const auto& out=frame->output;
                const auto& origin=capture->Options().selection;
                if (origin.project==out.project && origin.revision==out.revision)
                    for (size_t i=0; i<layers.size(); ++i) {
                        const auto& layer=layers[i];
                        if (layer.node_id!=out.node || layer.module_index!=out.module || layer.invocation!=out.call)
                            continue;
                        for (const auto& p:layer.ports) {
                            if (!p.output || p.pin_id!=frame->pin || p.tensor_name!=out.port ||
                                !p.unavailable.empty()) continue;
                            view.fixed_pin=p.pin_id;
                            view.fixed_layer=i;
                            final=layer.Find(CapturedTensorRole::Output,p.tensor_name);
                        }
                    }
            } else final=layers.back().Find(CapturedTensorRole::Output);
            if (final && final->tensor.Shape().size()==2 && final->tensor.NumElements()<=65536) {
                const auto dims=final->tensor.Shape();
                if (dims[0] && dims[0]<=256 && dims[1]>=2 && dims[1]<=4096) {
                    try {
                        view.output=frame?frame->output.scores:layer_view::ReadValues(final->tensor);
                        view.columns=dims[1];
                        if (view.output.size()==dims[0]*view.columns) for (size_t i=0; i<dims[0]; ++i) {
                            const auto begin=view.output.begin()+i*view.columns;
                            view.items.push_back(st::Predict({begin,begin+view.columns}, view.fixed_rule,
                                st::Target(r.label_values,dims[0],i,view.columns)));
                        }
                    } catch (const std::exception&) { view.items.clear(); }
                }
            }
        }
        if (view.items.empty() || std::none_of(view.items.begin(),view.items.end(),[](const auto& v){return v.best>=0;})) {
            Note("Class probabilities unavailable for this output. Use Node replay to inspect the saved tensors.");
            return;
        }
        const size_t n=view.items.size();
        if (tab==3 && !facts.evaluation_rows.empty() && n!=facts.evaluation_rows.size()) {
            Note("The saved output count differs from the fixed item count."); return;
        }
        if (item>=n) item=0;
        auto& matching=view.filtered;
        auto at=std::find(matching.begin(),matching.end(),item);
        if (at==matching.end() || matching.back()>=n) matching.clear();
        if (inspector) {
            if (visual.Selected()) Note(visual.Selected()->name,DebuggerBright());
            if (!matching.empty()) {
                size_t pos=static_cast<size_t>(at-matching.begin());
                Pager(pos,matching.size());
                item=matching[pos];
            } else if (tab!=3 || facts.evaluation_rows.empty()) Pager(item,n);
            ImGui::TextWrapped("Item %zu of %zu",item+1,n);
            Result(r,view.items[item],true);
            if (tab!=3 && item<facts.evaluation_rows.size()) {
                Fact("Source index",std::to_string(facts.evaluation_rows[item]));
                Fact("Split",item_role(item));
                rowLink(CurrentDraw(view,r.trace,item));
            } else if (facts.evaluation_rows.empty() || item>=facts.evaluation_rows.size()) Note("Source row and split unknown.");
            if (ImGui::TreeNode("Saved output")) {
                for (size_t j=0; j<view.columns; ++j)
                    Fact(Class(r,static_cast<int>(j)).c_str(),Number(view.output[item*view.columns+j]));
                ImGui::TreePop();
            }
        } else {
            CardHeading("Fixed evaluation");
            if (!matching.empty()) {
                Note(visual.filter==1?"Class changed":"Target fell");
                if (ui::LinkButton("Show all items")) {
                    matching.clear();
                    visual.filter=0;
                }
            }
            Note("Post-epoch capture. Follow the same item across epochs, independently of training and validation.");
            size_t wrong=0, known=0;
            const size_t visible=matching.empty()?n:matching.size();
            const auto row=[&](size_t k) {return matching.empty()?k:matching[k];};
            for (size_t k=0;k<visible;++k) {
                const auto& pred=view.items[row(k)];
                if (pred.best<0 || pred.target<0) continue;
                ++known;
                if (pred.best!=pred.target) ++wrong;
            }
            ImGui::TextWrapped("%zu mismatches among %zu labeled items",wrong,known);
            if (ui::SecondaryButton("Next mismatch",wrong>0)) {
                const size_t current=matching.empty()?item:static_cast<size_t>(at-matching.begin());
                for (size_t k=1; k<=visible; ++k) {
                    const size_t i=row((current+k)%visible);
                    const auto& pred=view.items[i];
                    if (pred.best>=0 && pred.target>=0 && pred.target!=pred.best) {item=i; break;}
                }
            }
            Tip("Move to the next incorrect prediction in this fixed capture.");
            const int cols=std::clamp(static_cast<int>(ImGui::GetContentRegionAvail().x/78.f),1,8);
            if (ImGui::BeginTable("##fixedItems",cols,ImGuiTableFlags_SizingStretchSame)) {
                for (size_t k=0; k<visible; ++k) {
                    const size_t i=row(k);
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
        if (tab==1) visual.item=item;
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
