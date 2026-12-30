#include "studio_debugger_update.h"
#include "studio_debugger_widgets.h"
#include "../icons.h"
#include "studio_tensor_page.h"
#include "../../core/async_task_manager.h"
#include "../../core/backward_history.h"
#include "../../core/layer_capture_store.h"
#include "../../core/studio_recording.h"
#include "../../core/studio_update_presentation.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>

namespace cyxwiz::studio_update {
namespace bh = backward_history;
struct RecordingData {
    std::optional<Step> step;
    std::optional<bh::Pass> pass;
};
struct View {
    std::shared_ptr<RecordingData> data;
    std::string run, error, notice;
    int epoch = 0, pane = 1, tab = 0, quantity = 0, head = 0, other = 1, slot = 1;
    Selection selected;
    std::map<std::string, int> offsets;
    std::optional<Scan> scan;
};

namespace {
bool capture = true;
using std::to_string;

void Note(const std::string& text, ImVec4 tone = DebuggerMuted()) {
    if (text.empty()) return;
    ImGui::PushStyleColor(ImGuiCol_Text, tone);
    ImGui::TextWrapped("%s", text.c_str());
    ImGui::PopStyleColor();
}

std::string Number(double value, bool exact, bool sign = false) {
    char buf[56];
    std::snprintf(buf, sizeof buf, exact ? (sign ? "%+.17g" : "%.17g") : (sign ? "%+.7g" : "%.7g"), value);
    return buf;
}
Value At(const std::vector<float>& values, size_t i) {
    return i < values.size() ? Value(values[i]) : std::nullopt;
}
void Fact(const char* label, Value value, bool exact, bool signed_value = false) {
    ImGui::TextColored(DebuggerMuted(), "%s", label);
    const std::string text = value ? Number(*value, exact, signed_value) : "Unavailable";
    RightAlignOnLine(ImGui::CalcTextSize(text.c_str()).x);
    Note(text, value ? DebuggerBright() : DebuggerWarning());
}

void LoadView(std::shared_ptr<View>& view, const std::string& id, int epoch, Selection preferred) {
    auto next = std::make_shared<View>();
    next->run = id;
    next->epoch = epoch;
    next->selected = std::move(preferred);
    if (view) {
        next->tab = view->tab;
        next->pane = view->pane;
    }
    view = next;
    if (epoch <= 0 || epoch > kEpochs || id.empty()) {
        next->error = "Choose a recorded training epoch from 1 to 8.";
        return;
    }
    auto result = std::make_shared<RecordingData>();
    AsyncTaskManager::Instance().RunAsync("Studio Debugger: read optimizer update",
        [id, epoch, result](LambdaTask&) {
            result->step = update_history::Load(id, epoch);
            if (result->step && !result->step->branches.empty()) {
                try { result->pass = bh::Load(id, epoch); }
                catch (const std::exception&) { result->pass.reset(); }
            }
        }, nullptr, [weak = std::weak_ptr<View>(next), result](bool ok, const std::string& why) {
            if (auto target = weak.lock()) {
                if (ok) target->data = result;
                else target->error = why.empty() ? "Cannot read the saved step." : why;
            }
        });
}

ImVec4 Sign(double v) { return v < 0 ? DebuggerWarning() : DebuggerSuccess(); }

float Peak(const std::vector<float>& values) {
    float peak = 0;
    for (float v : values) if (std::isfinite(v)) peak = std::max(peak, std::abs(v));
    return peak;
}

// Keep tensor rows intact. For a wide tensor pan to the selected column window.
void Map(const char* id, const Parameter& p, const std::vector<float>& values, int& offset, float peak) {
    if (values.empty() || size_t(offset) >= values.size()) {
        Note("Value outside this capture.", DebuggerWarning());
        return;
    }
    const int width = p.shape.size() == 1 ? 8 : int(std::min<size_t>(p.shape.back(), kValues));
    const float space = std::max(1.f, ImGui::GetContentRegionAvail().x);
    const int cols = std::clamp(int(space / 17.f), 1, std::min(16, width));
    const int first = (offset / width) / 8 * 8 * width + (offset % width) / cols * cols;
    const int rows = std::min(8, 1 + (int(values.size()) - first - 1) / width);
    const int shown = std::min(cols, width - first % width);
    const float cell = std::min(space / float(shown), 32.f);
    const auto pos = ImGui::GetCursorScreenPos();
    const bool clicked = ImGui::InvisibleButton(id, {cell*shown, cell*rows});
    const auto mouse = ImGui::GetMousePos();
    auto* draw = ImGui::GetWindowDrawList();
    for (int row=0; row<rows; ++row) for (int col=0; col<shown; ++col) {
        int i = first + row*width + col;
        if (i >= int(values.size())) continue;
        const float v = values[i];
        const ImVec2 a(pos.x+cell*col, pos.y+cell*row), b(a.x+cell-2, a.y+cell-2);
        bool hover = ImGui::IsItemHovered() && mouse.x>=a.x && mouse.x<=b.x && mouse.y>=a.y && mouse.y<=b.y;
        if (hover) {
            ImGui::SetTooltip("%s    Offset %d    %+.9g", studio_page::Coordinates(p.shape, i).c_str(), i, v);
            if (clicked) offset = i;
        }
        const bool finite = std::isfinite(v);
        const float strength = finite && peak > 0 ? std::abs(v)/peak : 0;
        draw->AddRectFilled(a, b, DebuggerU32(finite ? Sign(v) : DebuggerDanger(), .14f + strength*.65f), 3.f);
        if (i == offset || hover) draw->AddRect(a,b,DebuggerU32(DebuggerBright()),3.f,0,2.f);
        if (cell > 15) {
            const char* mark = !finite ? "!" : v > 0 ? "+" : v < 0 ? "-" : "0";
            const auto m = ImGui::CalcTextSize(mark);
            draw->AddText({(a.x+b.x-m.x)*.5f,(a.y+b.y-m.y)*.5f},DebuggerU32(DebuggerBright()),mark);
        }
    }
    if (shown < width || rows*width < int(values.size()))
        ImGui::TextWrapped("Window from %s", studio_page::Coordinates(p.shape,first).c_str());
}

void Parameters(View& v, const Step& s, const StudioRecording& graph,
                const std::vector<const Parameter*>& all, const Parameter*& p, bool& exact) {
    CardHeading(ICON_FA_CUBE "  Parameter");
    ImGui::SetNextItemWidth(-1);
    if (ImGui::BeginCombo("##parameter", p->name.c_str())) {
        for (const auto* q : all) {
            if (ImGui::Selectable(q->name.c_str(), p == q) && p != q) {
                v.offsets[p->name] = v.selected.offset;
                p = q;
                v.selected = {p->name, p->shape, v.offsets[p->name]};
                v.notice.clear();
                v.scan.reset();
                v.head = 0;
                v.other = 1;
                v.slot = 1;
            }
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("Recorded node #%d, call %d", q->node, q->call);
        }
        ImGui::EndCombo();
    }
    const auto* node = graph.Find(p->node);
    ImGui::TextWrapped("%s #%d", node ? node->name.c_str() : "Node", p->node);
    std::string shape;
    for (auto d : p->shape) shape += (shape.empty() ? "" : " x ") + to_string(d);
    Note(shape + "    " + to_string(p->before.size()) + " of " + to_string(Elements(*p)) + " saved");
    const char* labels[] = {"Before", "After", "Gradient", "Applied", s.optimizer=="SGD" ? "Velocity" : "First moment", "Second moment"};
    const std::vector<float>* fields[] = {&p->before, &p->after, &p->gradient, &p->applied, &p->first, &p->second};
    if (v.quantity >= 5 && s.optimizer == "SGD") v.quantity = 0;
    SubViewSelector("##quantity", labels, s.optimizer == "SGD" ? 5 : 6, &v.quantity);
    auto& offset = v.selected.offset;
    studio_page::Navigate(offset, int(p->before.size()));
    const auto& values = *fields[v.quantity];
    Map("##map", *p, values, offset, Peak(values));
    Fact(studio_page::Coordinates(p->shape,offset).c_str(),At(values,offset),exact);
    ImGui::Checkbox("Full precision", &exact);
    if (s.omitted) Note(to_string(s.omitted)+" parameters outside the capture budget.");

}

// Signed waterfall, including each intermediate sum on the same zero-centred scale.
void Contributions(View& v, const Step& s, const Parameter& p, const Explanation& e, bool exact) {
    const size_t i = v.selected.offset;
    const auto* heads = Heads(s,p);
    CardHeading("Gradient contributions");
    if (heads) Note("Full batch, recomputed from weighted returns. Select a head to inspect it.");
    else if (s.last_batch > s.batch) Note(s.mean ? "Weighted by each batch's share of the window." : "Summed across the update window.");
    Note(e.coverage);
    double peak = 0, running = 0;
    for (const auto& term : e.terms) {
        running += term.value;
        peak = std::max(peak,std::abs(running));
    }
    running = 0;
    for (int j=0; j<int(e.terms.size()); ++j) {
        const auto& t = e.terms[j];
        ImGui::PushID(j);
        if (heads) {
            const auto name = ImGui::CalcTextSize(t.title.c_str()).x + 30.f > ImGui::GetContentRegionAvail().x
                ? t.detail : t.title;
            if (ui::GhostButton(name.c_str(),true,nullptr,v.head==j)) {
                if (v.other == j) v.other = v.head;
                v.head = j;
            }
            ImGui::SetItemTooltip("Inspect loss #%d. Its weight of %.7g is already applied.",
                                  heads->heads[j].loss, heads->heads[j].weight);
        } else Note(t.title, DebuggerBright());
        const auto text = Number(t.value,exact,true);
        RightAlignOnLine(ImGui::CalcTextSize(text.c_str()).x);
        Note(text, Sign(t.value));
        const float w = ImGui::GetContentRegionAvail().x;
        const ImVec2 pos = ImGui::GetCursorScreenPos();
        auto* draw = ImGui::GetWindowDrawList();
        const float mid = pos.x+w*.5f;
        const float scale = peak>0 && std::isfinite(peak) ? float(.49*w/peak) : 0;
        draw->AddRectFilled(pos,{pos.x+w,pos.y+16},DebuggerU32(DebuggerInputBg()),3.f);
        draw->AddLine({mid,pos.y},{mid,pos.y+16},DebuggerU32(DebuggerMuted()));
        if (scale>0 && std::isfinite(running+t.value) && t.value!=0) {
            float x=mid+float(running)*scale, y=mid+float(running+t.value)*scale;
            draw->AddRectFilled({std::min(x,y),pos.y+2},{std::max(x,y),pos.y+14},DebuggerU32(Sign(t.value)),2.f);
            draw->AddLine({y,pos.y},{y,pos.y+16},DebuggerU32(DebuggerBright()));
        }
        ImGui::Dummy({w,16});
        ImGui::SetItemTooltip("Centre is zero. %s\n%.9g  to  %.9g",t.detail.c_str(),running,running+t.value);
        running += t.value;
        ImGui::PopID();
    }
    ImGui::Separator();
    if (e.sum) {
        Fact("Reconstructed sum",e.sum,exact,true);
        if (auto data=At(p.gradient,i)) {
            auto diff=*e.sum-*data;
            Fact("Recorded gradient",data,exact,true);
            const bool ok=std::abs(diff)<=1.e-6+1.e-5*std::abs(*data);
            Note(std::string(ok ? "Sum agrees" : "Sum differs")+"    Residual "+Number(diff,exact,true),
                 ok ? DebuggerSuccess() : DebuggerDanger());
        }
    }
    if (e.cancellation) {
        ImGui::TextWrapped("%.1f%% cancels at %s",100.* *e.cancellation,studio_page::Coordinates(p.shape,i).c_str());
        ImGui::SetItemTooltip("One minus the magnitude of the sum divided by the sum of magnitudes.");
    }
    if (!p.frozen) Fact("Applied gradient", At(p.applied,i),exact,true);
    if (ui::LinkButton("Optimizer math")) v.tab = 1;
    if (heads) {
        SameLineIfFits(128.f);
        if (ui::LinkButton("Inspect pins")) v.tab = 3;
    }
}

void Optimizer(View& v, const Step& s, const Parameter& p, const Explanation& e, bool exact) {
    const size_t i = v.selected.offset;
    CardHeading(s.optimizer.c_str());
    Fact("Learning rate",s.lr,exact);
    if (!p.frozen) {
        Fact("Data gradient", At(p.gradient,i),exact,true);
        if (s.l1!=0 || s.l2!=0) {
            Fact("L1 coefficient",s.l1,exact);
            Fact("L2 coefficient",s.l2,exact);
            Fact("Penalty gradient",e.penalty,exact,true);
            ImGui::SetItemTooltip("L1 times sign plus twice L2 times the weight, before clipping.");
        }
        if (s.clip>0) {
            Fact("Clip limit",s.clip,exact);
            if (s.norm>=0) Fact("Norm before clipping",s.norm,exact);
        }
        Fact("Applied gradient", At(p.applied,i),exact,true);
        if (s.weight_decay) Fact("Weight decay", p.no_decay ? 0 : s.weight_decay,exact);
        if (s.optimizer=="SGD" && s.momentum) {
            Fact("Previous velocity",At(p.first,i),exact,true);
            Fact("Momentum",s.momentum,exact);
            Fact("New velocity",e.moment,exact,true);
            if (s.nesterov) Note("Nesterov lookahead");
        } else if (s.optimizer=="Adam" || s.optimizer=="AdamW") {
            if (p.step>0) ImGui::Text("Parameter step %d",p.step);
            Fact("Previous first moment",At(p.first,i),exact,true);
            Fact("Previous second moment",At(p.second,i),exact);
            Fact("New first moment",e.moment,exact,true);
            Fact("New second moment",e.variance,exact);
            Fact("Corrected first moment",e.corrected,exact,true);
            Fact("Corrected second moment",e.corrected_variance,exact);
            if (ImGui::TreeNode("Bias correction")) {
                Fact("Beta 1",s.beta1,exact);
                Fact("Beta 2",s.beta2,exact);
                Fact("Epsilon",s.epsilon,exact);
                Note("Divide each moment by one minus its beta raised to the parameter step.");
                ImGui::TreePop();
            }
        }
    }
    ImGui::Separator();
    if (e.predicted) {
        Fact("Reconstructed after",e.predicted,exact);
        Fact("Observed minus predicted",e.residual,exact,true);
        Fact("Tolerance",e.tolerance,exact);
        Note(e.matches ? "Within tolerance" : "Endpoint differs", e.matches ? DebuggerSuccess() : DebuggerDanger());
    }
    if (ui::SecondaryButton(ICON_FA_MAGNIFYING_GLASS "  Find discrepancy",!p.frozen,"Frozen parameters have no optimizer step.")) {
        v.scan = Compare(s,p);
        if (v.scan->mismatch) v.selected.offset = int(*v.scan->mismatch);
    }
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal))
        ImGui::SetTooltip("Jump to the first saved offset where the absolute residual exceeds 1e-6 + 1e-5 times the observed magnitude.");
    if (v.scan) {
        const auto& result = *v.scan;
        if (result.mismatch)
            Note("First difference at "+studio_page::Coordinates(p.shape,*result.mismatch),DebuggerDanger());
        else Note(result.checked ? "No differences among the checked values." : "No comparable values.",DebuggerMuted());
        ImGui::TextWrapped("Checked %zu of %zu values.",result.checked,Elements(p));
    }
}

void Agreement(View& v, const Parameter& p, const Attribution& a, bool exact) {
    CardHeading("Gradient agreement");
    const int n = int(a.heads.size());
    const float cell = std::min(74.f,ImGui::GetContentRegionAvail().x / float(n));
    for (int row=0;row<n;++row) {
        for (int col=0;col<n;++col) {
            const auto& x=a.heads[row];
            const auto& y=a.heads[col];
            auto score=Cosine(x,y,Elements(p));
            char text[24];
            if (!score) std::snprintf(text,sizeof text,"?");
            else std::snprintf(text,sizeof text,cell>48 ? "%+.2f" : "%+.0f",cell>48 ? *score : *score*100);
            ImGui::PushID(row*n+col);
            if (col) ImGui::SameLine(0,0);
            const ImVec2 pos=ImGui::GetCursorScreenPos();
            const bool clicked=ImGui::InvisibleButton("##pair",{cell,32});
            const bool on=v.head==row && v.other==col;
            auto* draw=ImGui::GetWindowDrawList();
            const ImVec2 end(pos.x+cell-2,pos.y+30);
            draw->AddRectFilled(pos,end,DebuggerU32(score ? Sign(*score) : DebuggerMuted(),
                                score ? float(.14+.42*std::abs(*score)) : .18f),3);
            if (on || ImGui::IsItemHovered()) draw->AddRect(pos,end,DebuggerU32(DebuggerBright()),3);
            if (ImGui::CalcTextSize(text).x+3<cell)
                draw->AddText({pos.x+(cell-ImGui::CalcTextSize(text).x)*.5f,pos.y+6},DebuggerU32(DebuggerBright()),text);
            ImGui::SetItemTooltip("%s / %s\n%s",x.label.c_str(),y.label.c_str(),
                                  score ? Number(*score,exact,true).c_str() : "No complete nonzero pair");
            if (clicked) { v.head=row; v.other=col; }
            ImGui::PopID();
        }
    }
    const auto& x=a.heads[v.head];
    const auto& y=a.heads[v.other];
    Note(cell>48 ? "Cosine, in loss order" : "Cosine x 100, in loss order");
    ImGui::TextWrapped("%s  /  %s",x.label.c_str(),y.label.c_str());
    if (const auto score=Cosine(x,y,Elements(p))) {
        Fact("Cosine",score,exact,true);
        ImGui::TextWrapped("%.1f degrees over %zu values",std::acos(*score)*57.295779513,Elements(p));
        Note(v.head==v.other ? "Self comparison" :
             "Near 0 degrees, the gradients align. At 90 they are orthogonal. At 180 they oppose each other.");
    } else Note("Angle unavailable. Both full gradients must be finite and nonzero.",DebuggerWarning());
    const float peak=std::max(Peak(x.gradient),Peak(y.gradient));
    Note("Shared scale    +/- "+Number(peak,exact));
    const bool side=v.head!=v.other && ImGui::GetContentRegionAvail().x>=390 &&
                    ImGui::BeginTable("##maps",2,ImGuiTableFlags_SizingStretchSame);
    for (int j=0;j<(v.head==v.other?1:2);++j) {
        if (side) ImGui::TableNextColumn();
        const auto& h=j==0 ? x : y;
        Note(h.label,DebuggerBright());
        Map(j ? "##y" : "##x",p,h.gradient,v.selected.offset,peak);
        Fact(studio_page::Coordinates(p.shape,v.selected.offset).c_str(),At(h.gradient,v.selected.offset),exact,true);
    }
    if (side) ImGui::EndTable();
}

void PinReturns(View& v, const Step& s, const Parameter& p, const Attribution& a, bool exact) {
    CardHeading("Pin returns");
    const auto& pass = v.data->pass;
    if (!pass || pass->run!=s.run || pass->epoch!=s.epoch || pass->batch!=s.batch ||
        pass->update!=s.before_step || pass->rows.empty()) {
        Note("No backward pass matches this run, batch and step.",DebuggerWarning());
        return;
    }
    const auto& branch=a.heads.front();
    const size_t width=p.shape.front();
    const size_t unit=size_t(v.selected.offset)/(Elements(p)/width);
    size_t out=pass->events.size();
    for (size_t j=0;j<pass->events.size();++j) {
        const auto& item=pass->events[j];
        if (!item.input && item.node==branch.source && item.pin==branch.output && item.call==1 &&
            item.shape==std::vector<size_t>{pass->rows.size(),width}) {
            out=j;
            break;
        }
    }
    if (out==pass->events.size()) {
        Note("No matching shared output was captured.",DebuggerWarning());
        return;
    }
    Note("One activation in one batch row. The weight gradient uses the whole batch.");
    ImGui::TextUnformatted("Batch slot");
    SameLineIfFits(120.f);
    ui::NumberField("##slot",&v.slot,1,int(pass->rows.size()),1,112.f,"One-based position in this batch");
    v.slot=std::clamp(v.slot,1,int(pass->rows.size()));
    ImGui::TextWrapped("Row %lld    Unit %zu    Output pin #%d",static_cast<long long>(pass->rows[v.slot-1]),unit,branch.output);
    const size_t i=(v.slot-1)*width+unit;
    std::vector<size_t> inputs;
    for (const auto& h : a.heads) {
        auto it=std::find_if(pass->events.begin(),pass->events.end(),[&](const auto& item){
            return item.input && item.node==h.node && item.pin==h.pin && item.call==1 &&
                   item.source==branch.source && item.output==branch.output && item.shape==pass->events[out].shape;
        });
        if (it!=pass->events.end()) inputs.push_back(size_t(it-pass->events.begin()));
        Note(h.label+"    Input #"+to_string(h.pin),DebuggerBright());
        Fact("Return",it==pass->events.end()?Value{}:At(it->values,i),exact,true);
    }
    Fact("Shared output",At(pass->events[out].values,i),exact,true);
    auto result=bh::CheckBranch(*pass,out,i,inputs);
    if (inputs.size()!=a.heads.size() || !result)
        Note("A unique complete set of returns was not saved for this slot.",DebuggerWarning());
    else {
        Fact("Sum of returns",result->sum,exact,true);
        Fact("Residual",result->residual,exact,true);
        Note(result->matches?"Returns agree":"Returns differ",result->matches ? DebuggerSuccess() : DebuggerDanger());
    }
}

void Inspector(View& v, const Step& s, const Parameter& p, bool exact) {
    CardHeading(ICON_FA_MAGNIFYING_GLASS "  Inspector");
    const auto i=v.selected.offset;
    ImGui::TextWrapped("%s %s",p.name.c_str(),studio_page::Coordinates(p.shape,i).c_str());
    Note("Offset "+to_string(i)+"    Node #"+to_string(p.node)+"    Call "+to_string(p.call));
    if (const auto* a=Heads(s,p)) {
        const auto& h=a->heads[v.head];
        ImGui::Separator();
        Note(h.label,DebuggerBright());
        ImGui::TextWrapped("Loss #%d    Branch #%d    Shared #%d", h.loss,h.node,h.source);
        Fact("Loss weight",h.weight,exact);
        if (h.has_reduced) {
            Fact(h.mean ? "Mean loss" : "Summed loss",h.reduced,exact);
            Fact("Weighted loss",h.reduced*h.weight,exact);
        }
        Fact("Contribution",At(h.gradient,i),exact,true);
        Note("The loss weight is already included. The contribution uses the recorded branch return and the Dense input during backward.");
        if (ImGui::TreeNode("Combined loss")) {
            double sum=0;
            bool complete=true;
            for (const auto& term:a->heads) {
                if (!term.has_reduced) complete=false;
                sum+=term.reduced*term.weight;
                Note(term.label);
                Fact("Weighted loss",term.has_reduced?Value(term.reduced*term.weight):Value{},exact);
            }
            Fact("Total",complete?Value(sum):Value{},exact);
            ImGui::TreePop();
        }
    } else if (s.optimizer=="SGD" && s.momentum>0 && At(p.first,i)) {
        Fact("Previous velocity",p.first[i],exact,true);
        Fact("Carried momentum",p.first[i]*s.momentum,exact,true);
    }
    ImGui::Separator();
    CardHeading("Evidence");
    Note("Both endpoints were recorded during training. Reconstruction uses the applied gradient.");
    Note(s.note);
    Note(p.note);
    ImGui::TextWrapped("%zu bytes of values    %.3f ms capture",s.bytes,s.capture_ms);
    ImGui::SetItemTooltip("Saved scalar payload and measured capture work. Excludes serialization and disk writes.");

}

void Details(View& v, const Step& s, const Parameter& p, bool exact) {
    const auto i=v.selected.offset;
    const auto* heads=Heads(s,p);
    Note(p.name+" "+studio_page::Coordinates(p.shape,i),DebuggerAccentText());
    const auto after=At(p.after,i);
    const bool wide=ImGui::GetContentRegionAvail().x>=(exact?680.f:420.f) &&
                    ImGui::BeginTable("##summary",3,ImGuiTableFlags_SizingStretchSame);
    const char* titles[]={"Before","After","Measured change"};
    const Value values[]={p.before[i],after,after?Value(*after-p.before[i]):Value{}};
    for (int j=0;j<3;++j) {
        if (wide) {
            ImGui::TableNextColumn();
            Note(titles[j]);
            Note(values[j]?Number(*values[j],exact,j==2):"Unavailable",j==2&&values[j]?Sign(*values[j]):DebuggerBright());
        } else Fact(titles[j],values[j],exact,j==2);
    }
    if (wide) ImGui::EndTable();
    ImGui::Separator();
    const char* tabs[]={ICON_FA_CODE_BRANCH "  Contributions",ICON_FA_CALCULATOR "  Optimizer",
                        ICON_FA_ARROWS_LEFT_RIGHT "  Agreement",ICON_FA_CHART_LINE "  Pin returns"};
    SubViewSelector("##explain",tabs,4,&v.tab);
    const auto e=Explain(s,p,i);
    Note(e.reason,DebuggerWarning());
    if (v.tab==0) Contributions(v,s,p,e,exact);
    else if (v.tab==1) Optimizer(v,s,p,e,exact);
    else if (!heads) {
        Note("This parameter has no verified per-head decomposition.",DebuggerWarning());
        Note(s.branch_note.empty() ? "Choose the shared Dense weight or bias on a supported multi-head graph." : s.branch_note);
    } else if (v.tab==2) Agreement(v,p,*heads,exact);
    else PinReturns(v,s,p,*heads,exact);
}
} // namespace

bool CaptureEnabled() { return capture; }
void CaptureOption() {
    if (!StudioLiveDebug::record_next_runs) return;
    ImGui::Checkbox("Capture optimizer updates",&capture);
    ImGui::SetItemTooltip("Explain the first completed update of epochs 1 to 8 in future runs.\n"
        "Up to 16 parameters and 128 values each. Device reads can slow training.");
}

bool Draw(std::shared_ptr<View>& view, const TrainingRunRecord& run, const StudioRecording& graph,
          int epoch, Selection& selection, bool& exact) {
    if (!view) {
        const bool open=ui::SecondaryButton(ICON_FA_CHART_LINE "  Explain update");
        ImGui::SetItemTooltip("Inspect one recorded optimizer step for the selected epoch, including weight changes and gradients.");
        if (!open) return false;
        LoadView(view,run.run_id,epoch,selection);
    }
    if (view->run!=run.run_id || view->epoch!=epoch)
        LoadView(view,run.run_id,epoch,view->run==run.run_id ? view->selected : Selection{});
    auto& v=*view;
    if (ui::GhostButton(ICON_FA_CHEVRON_LEFT " Optimizer state")) {
        if (!v.selected.name.empty()) selection=v.selected;
        view.reset();
        return false;
    }
    ImGui::SetItemTooltip("Return to the retained checkpoint and preserve the selected coordinate when the shape matches.");
    SameLineIfFits(148.f);
    CardHeading("Explain update");
    if (!v.error.empty()) { Note(v.error,DebuggerWarning()); return true; }
    if (!v.data) { Note("Reading recorded update..."); return true; }
    if (!v.data->step) {
        Note("No single update saved for epoch "+to_string(epoch)+". A checkpoint interval can span several steps.",DebuggerWarning());
        Note("For the next run enable Record backward history and Capture optimizer updates in Layer capture.");
        return true;
    }
    const auto& s=*v.data->step;
    std::vector<const Parameter*> all;
    if (s.revision==graph.revision) for (const auto& p:s.parameters)
        if (Matches(s,p,run.run_id,epoch,run.module_nodes) && graph.Find(p.node)) all.push_back(&p);
    if (all.empty()) {
        Note("No parameter matches this run, recorded graph and optimizer step.",DebuggerWarning());
        Note(s.note);
        return true;
    }
    auto found=std::find_if(all.begin(),all.end(),[&](auto* p){
        return p->name==v.selected.name && p->shape==v.selected.shape;
    });
    const Parameter* p;
    if (found==all.end()) {
        auto shared=std::find_if(all.begin(),all.end(),[&](auto* q){return q->shape.size()==2 && Heads(s,*q);});
        p=shared==all.end()?all.front():*shared;
        if (!v.selected.name.empty()) v.notice = "That checkpoint tensor was not captured. Showing "+p->name+".";
        v.selected={p->name,p->shape,0};
    } else p=*found;
    if (v.selected.offset<0 || size_t(v.selected.offset)>=p->before.size()) {
        Note("The checkpoint offset is outside this capture. Select a retained value in Parameter.",DebuggerWarning());
        if (ui::SecondaryButton("Select first saved value")) v.selected.offset=0;
        return true;
    }
    Note(v.notice,DebuggerWarning());
    std::string batches=to_string(s.batch);
    if (s.last_batch!=s.batch) batches+=" to "+to_string(s.last_batch);
    ImGui::TextWrapped("Epoch %d    Batch %s    %s",epoch,batches.c_str(),s.optimizer.c_str());
    SameLineIfFits(194.f);
    Note("Measured step "+to_string(s.before_step)+" to "+to_string(s.after_step),DebuggerSuccess());
    const bool wide=ImGui::GetContentRegionAvail().x>ImGui::GetFontSize()*61 &&
                    ImGui::BeginTable("##layout",3,ImGuiTableFlags_SizingStretchProp);
    if (wide) {
        ImGui::TableSetupColumn("Parameter",ImGuiTableColumnFlags_WidthStretch, .25f);
        ImGui::TableSetupColumn("Update",ImGuiTableColumnFlags_WidthStretch,.48f);
        ImGui::TableSetupColumn("Inspector",ImGuiTableColumnFlags_WidthStretch,.27f);
    } else {
        const char* panes[]={"Parameter","Update","Inspector"};
        SubViewSelector("##pane",panes,3,&v.pane);
    }
    const int pane=v.pane;
    for (int j=0;j<3;++j) {
        if (!wide && pane!=j) continue;
        if (wide) ImGui::TableNextColumn();
        ImGui::PushID(j);
        if (BeginCard("##update")) {
            if (!j) Parameters(v,s,graph,all,p,exact);
            else if (j==1) Details(v,s,*p,exact);
            else Inspector(v,s,*p,exact);
            if (!wide && j!=1 && ui::SecondaryButton(j==0?"Show update":"Back to update")) v.pane=1;
        }
        EndCard();
        ImGui::PopID();
    }
    if (wide) ImGui::EndTable();
    selection=v.selected;
    return true;
}
} // namespace cyxwiz::studio_update
