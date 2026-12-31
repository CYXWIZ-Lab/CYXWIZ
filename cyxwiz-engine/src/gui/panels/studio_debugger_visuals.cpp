#include "studio_debugger_widgets.h"
#include "studio_debugger_visuals.h"
#include "../../core/async_task_manager.h"
#include "../../core/layer_view_presentation.h"
#include <imgui_internal.h>
#include <cmath>
#include <cstdio>

namespace cyxwiz::studio_visuals {
namespace {
namespace bh = backward_history;
using std::to_string;

void Text(const std::string& text, ImVec4 ink = DebuggerMuted()) {
    ImGui::PushStyleColor(ImGuiCol_Text, ink);
    ImGui::TextWrapped("%s", text.c_str());
    ImGui::PopStyleColor();
}
void Fact(const char* label, const std::string& value) {
    const float w = ImGui::CalcTextSize(value.c_str()).x;
    const bool fits = w + ImGui::CalcTextSize(label).x + 15 < ImGui::GetContentRegionAvail().x;
    Text(label);
    if (fits) RightAlignOnLine(w);
    Text(value, DebuggerBright());
}
std::string Value(float x) {
    char s[48];
    std::snprintf(s, sizeof s, "%.7g", x);
    return s;
}
std::string Label(const TrainingRunRecord& run, int i) {
    return i < 0 ? "Unknown" : layer_view::ClassName(i, run.class_names);
}
std::string Epoch(int i) { return "Epoch " + to_string(i); }
std::string Pin(const bh::Event& e) {
    return std::string(e.input ? "Input " : "Output ") + (e.pin < 0 ? "?" : to_string(e.pin));
}
void Marker(const std::string& name, ImVec4 ink, bool open = false) {
    const float r = ImGui::GetFontSize() * .35f;
    const auto pos = ImGui::GetCursorScreenPos();
    const ImVec2 c(pos.x + r, pos.y + ImGui::GetTextLineHeight() * .5f);
    auto* d = ImGui::GetWindowDrawList();
    if (open) d->AddCircle(c, r, DebuggerU32(ink), 16, 1.8f);
    else d->AddCircleFilled(c, r*.7f, DebuggerU32(ink));
    ImGui::Dummy({r*2, r*2});
    ImGui::SameLine();
    Text(name, DebuggerText());
}

int Peer(int& choice, const std::vector<int>& options, int current) {
    if (options.empty()) return 0;
    if (std::find(options.begin(), options.end(), choice) == options.end()) {
        auto it = std::lower_bound(options.begin(), options.end(), current);
        choice = it == options.begin() ? *it : *std::prev(it);
    }
    ImGui::SetNextItemWidth(-1);
    if (ImGui::BeginCombo("##peer", ("Compare with " + Epoch(choice)).c_str())) {
        for (int i : options) if (ImGui::Selectable(Epoch(i).c_str(), choice == i)) choice = i;
        ImGui::EndCombo();
    }
    ImGui::SetItemTooltip("Keep the replay epoch selected and choose a second epoch in this run.");
    return choice;
}

void LoadPair(State& s, const TrainingRunRecord& run, int a, int b) {
    if (s.predictions && s.predictions->first == a && s.predictions->last == b) return;
    s.predictions = std::make_shared<PairRead>();
    s.predictions->first = a;
    s.predictions->last = b;
    auto result = std::make_shared<Comparison>();
    AsyncTaskManager::Instance().RunAsync("Studio Debugger: compare fixed outputs",
        [result, id=run.run_id, a, b, labels=run.label_values, rule=run.output_rule,
         n=run.trace.evaluation_rows.size()](LambdaTask&) {
            const auto x = ReadOutput(id, a), y = ReadOutput(id, b);
            if (x && y) *result = Compare(*x, *y, labels, rule, n);
            else result->reason = "Both epochs need one retained final output with class scores.";
        }, nullptr, [result, weak=std::weak_ptr<PairRead>(s.predictions)](bool ok, const std::string&) {
            if (auto target = weak.lock()) {
                target->ready = true;
                target->result = std::move(*result);
                if (!ok) target->result.reason = "The saved class scores could not be read.";
            }
        });
}

void Strips(State& s, const PairRead& pair) {
    const auto& data = pair.result;
    const float em = ImGui::GetFontSize();
    const float row = 2.f * em;
    const float w = ImGui::GetContentRegionAvail().x;
    const float label = ImGui::CalcTextSize("Item 256").x + 12;
    const bool end = w > label + 11*em;
    const float left = label + 6, right = w - (end ? 5.3f*em : 10.f);
    auto* d = ImGui::GetWindowDrawList();
    const auto center = [&](float x, float y, const char* name) {
        d->AddText({x - ImGui::CalcTextSize(name).x*.5f,y}, DebuggerU32(DebuggerMuted()), name);
    };
    if (right > left + 6*em) {
        const auto p = ImGui::GetCursorScreenPos();
        center(p.x + left,p.y,"0%");
        center(p.x + (left+right)/2,p.y,"50%");
        center(p.x + right - (end ? 0 : em),p.y,"100%");
        ImGui::Dummy({w,em});
    }
    for (size_t i=0; i<data.items.size(); ++i) {
        const auto& item = data.items[i];
        const auto p = ImGui::GetCursorScreenPos();
        ImGui::PushID(static_cast<int>(i));
        if (ImGui::InvisibleButton("##item", {std::max(w,1.f),row})) s.item=i;
        const bool hover = ImGui::IsItemHovered();
        ImGui::PopID();
        if (!ImGui::IsItemVisible()) continue;
        const auto ink = item.to >= item.from ? DebuggerSuccess() : DebuggerWarning();
        d->AddRectFilled(p, {p.x+w,p.y+row}, i==s.item ? DebuggerU32(DebuggerAccent(),.22f)
            : hover ? DebuggerU32(DebuggerMuted(),.18f) : DebuggerU32(DebuggerInputBg()), 4);
        const float y = p.y + row/2;
        d->AddText({p.x+6,y-em/2},DebuggerU32(DebuggerText()),("Item "+to_string(i+1)).c_str());
        if (item.target<0) {
            if (right>left) d->AddText({p.x+left,y-em/2},DebuggerU32(DebuggerMuted()),"N/A");
            continue;
        }
        if (hover) ImGui::SetTooltip("Item %zu   %s to %s\n%s",i+1,Probability(item.from).c_str(),
            Probability(item.to).c_str(), Points(item.Points()).c_str());
        if (right<=left+em) continue;
        const float a = p.x + left + (right-left)*static_cast<float>(item.from);
        const float b = p.x + left + (right-left)*static_cast<float>(item.to);
        d->AddLine({p.x+left,y},{p.x+right,y},DebuggerU32(DebuggerMuted(),.35f));
        if (data.classes==2) {
            const float mid = p.x+(left+right)*.5f;
            for (int k=-2;k<=2;++k)
                d->AddLine({mid,y+k*5.f-1},{mid,y+k*5.f+1},DebuggerU32(DebuggerMuted()));
        }
        d->AddLine({a,y},{b,y},DebuggerU32(ink),3);
        d->AddCircleFilled({a,y},6,DebuggerU32(DebuggerInputBg()));
        d->AddCircle({a,y},6,DebuggerU32(DebuggerInfo()),16,2);
        d->AddCircleFilled({b,y},3.8f,DebuggerU32(ink));
        if (end) {
            char score[32];
            std::snprintf(score,sizeof score,"%.1f%%",100*item.to);
            const char* brief = item.to>.9995 && item.to<1 ? ">99.9%" :
                                item.to>0 && item.to<.0005 ? "<0.1%" : score;
            d->AddText({p.x+w-ImGui::CalcTextSize(brief).x-5,y-em/2},DebuggerU32(ink),brief);
        }
    }
}

Jump Prediction(State& s, const TrainingRunRecord& run, int epoch,
                const std::vector<LayerCaptureInfo>& captures, bool inspector) {
    if (!inspector) {
        CardHeading("Which predictions changed?");
        std::vector<int> other;
        bool saved=false;
        for (const auto& c:captures) {
            if (c.epoch==epoch) saved=true;
            else if (c.epoch>0) other.push_back(c.epoch);
        }
        if (!saved || other.empty()) {
            s.predictions.reset();
            Text("Choose a saved epoch in a run with at least two fixed evaluations.");
            return Jump::None;
        }
        std::sort(other.begin(),other.end());
        const int peer=Peer(s.prediction_peer,other,epoch);
        LoadPair(s,run,std::min(epoch,peer),std::max(epoch,peer));
    }
    if (!s.predictions || (s.predictions->first!=epoch && s.predictions->last!=epoch))
        return Jump::None;
    const auto& pair=*s.predictions;
    if (!pair.ready) { Text("Reading fixed outputs..."); return Jump::None; }
    const auto& data=pair.result;
    if (!data.reason.empty()) { Text(data.reason,DebuggerWarning()); return Jump::None; }
    if (s.item>=data.items.size()) s.item=0;
    if (!inspector) {
        Text(data.classes==2 ? "Select an item to compare its target probability. The dashed line marks 50%."
            : "Select a fixed item to compare its target probability. The highest score determines the prediction.");
        Marker(Epoch(pair.first),DebuggerInfo(),true);
        SameLineIfFits(205);
        Marker(Epoch(pair.last)+" higher or equal",DebuggerSuccess());
        SameLineIfFits(148);
        Marker(Epoch(pair.last)+" lower",DebuggerWarning());
        ImGui::TextWrapped("%zu predictions changed    %zu of %zu target classes shown",
            data.flips,data.represented,data.classes);
        if (data.items.size()>10) {
            if (ImGui::BeginChild("##scores",{0,ImGui::GetFontSize()*20})) Strips(s,pair);
            ImGui::EndChild();
        } else Strips(s,pair);
        return Jump::None;
    }
    const auto& item=data.items[s.item];
    CardHeading(("Item "+to_string(s.item+1)).c_str());
    if (item.target>=0) {
        Text(Points(item.Points()),item.to>=item.from?DebuggerSuccess():DebuggerWarning());
        Text("Change in target probability in percentage points");
        Fact("Target",Label(run,item.target));
        Fact(Epoch(pair.first).c_str(),Probability(item.from));
        Fact(Epoch(pair.last).c_str(),Probability(item.to));
        Fact((Epoch(pair.first)+" prediction").c_str(),Label(run,item.before));
        Fact((Epoch(pair.last)+" prediction").c_str(),Label(run,item.after));
    } else Text("Target or score unavailable for this item.");
    const auto& trace=run.trace;
    if (s.item<trace.evaluation_rows.size()) Fact("Source index",to_string(trace.evaluation_rows[s.item]));
    const int role=s.item<trace.evaluation_parts.size()?trace.evaluation_parts[s.item]:-1;
    Fact("Split",role==0?"Training":role==1?"Validation":role==2?"Test":"Unknown");
    if (data.represented<data.classes)
        Text("Some classes have no paired targets here. Check the full validation split before judging performance.",DebuggerWarning());
    if (ui::SecondaryButton("Inspect fixed item")) return Jump::Fixed;
    ImGui::SetItemTooltip("Open this item at the active replay epoch, including its scores and saved output.");
    if (ImGui::TreeNode("Evidence")) {
        Text("Fixed items keep their order across epochs. Changes use unrounded scores from the same saved output call.");
        Fact("Output rule",run.output_rule);
        ImGui::TreePop();
    }
    return Jump::None;
}

void Choose(Selection& cursor,const bh::Pass& pass,size_t index) {
    cursor.index=index;
    cursor.epoch=pass.epoch;
    cursor.key=pass.events[index];
    cursor.fallback=false;
}
void Restore(Selection& cursor,const bh::Pass& pass,bool gradient) {
    if (cursor.epoch==pass.epoch && cursor.index<pass.events.size()) return;
    const auto match=FindEvent(pass,cursor.key);
    const bool lost=cursor.epoch!=0 && !match;
    size_t initial=0;
    if (gradient && !match) for (size_t i=0;i<pass.events.size();++i) {
        const auto& e=pass.events[i];
        if (e.op=="Loss" && e.input) { initial=i; break; }
    }
    Choose(cursor,pass,match.value_or(initial));
    cursor.fallback=lost;
}

void SelectEvent(Selection& cursor,const bh::Pass& pass) {
    const auto title=[&](size_t i) {
        const auto& e=pass.events[i];
        return to_string(i+1)+"   "+e.name+"   "+Pin(e)+"   Call "+to_string(e.call);
    };
    ImGui::SetNextItemWidth(-1);
    if (ImGui::BeginCombo("##event",title(cursor.index).c_str())) {
        for (size_t i=0;i<pass.events.size();++i) {
            ImGui::PushID(static_cast<int>(i));
            if (ImGui::Selectable(title(i).c_str(),i==cursor.index)) Choose(cursor,pass,i);
            if (cursor.index==i) ImGui::SetItemDefaultFocus();
            ImGui::PopID();
        }
        ImGui::EndCombo();
    }
    ImGui::SetItemTooltip("%s\nSelect a saved return by event, node, pin and call.",title(cursor.index).c_str());
    if (cursor.fallback) Text("That pin and call are missing here. Showing the first available return.",DebuggerWarning());
}

void LoadHistory(State& s, const bh::Pass& pass) {
    if (pass.epoch>bh::kEpochs) return;
    if (!s.history || s.history->epoch!=pass.epoch) {
        s.history=std::make_shared<HistoryRead>();
        s.history->epoch=pass.epoch;
        auto read=std::make_shared<HistoryRead>();
        AsyncTaskManager::Instance().RunAsync("Studio Debugger: read gradient reference",
            [read,run=pass.run,current=pass.epoch](LambdaTask&) {
                auto epochs=bh::Epochs(run);
                for (int i:epochs) {
                    if (i==current) continue;
                    if (i>current && read->epoch) break;
                    read->epoch=i;
                    if (i>current) break;
                }
                if (read->epoch) read->peer=bh::Load(run,read->epoch);
                if (read->peer) {
                    // Only the slot identities, targets and bounded pin values enter the shared scale.
                    read->peer->transforms.clear();
                    read->peer->losses.clear();
                    read->peer->origin={};
                    read->peer->scores.clear();
                }
            },nullptr,[weak=std::weak_ptr<HistoryRead>(s.history),read](bool ok,const std::string&) {
                if (auto target=weak.lock()) {
                    target->ready=true;
                    if (ok) target->peer=std::move(read->peer);
                }
            });
    }
}

void Page(const char* unit,size_t& pos,size_t total,size_t count,size_t base) {
    if (count>=total) return;
    ImGui::PushID(unit);
    const size_t first=(pos/count)*count;
    if (ui::SecondaryButton("<",first>0)) pos=first-count;
    ImGui::SetItemTooltip("Previous page of %s",unit);
    SameLineIfFits(38);
    if (ui::SecondaryButton(">",first+count<total)) pos=first+count;
    ImGui::SetItemTooltip("Next page of %s",unit);
    SameLineIfFits(160);
    ImGui::TextWrapped("%s %zu-%zu of %zu",unit,first+base,first+std::min(count,total-first)-1+base,total);
    ImGui::PopID();
}

std::string Signed(float x) { return (x>0?"+":"")+Value(x); }
void Matrix(State& s,const bh::Pass& pass,const Coverage& c,float peak) {
    const auto& e=pass.events[s.gradient.index];
    const float em=ImGui::GetFontSize();
    const float w=ImGui::GetContentRegionAvail().x;
    const bool showRow=w>=32*em;
    const float label=std::min((showRow?10.f:4.7f)*em,w*.35f);
    const float digits=ImGui::CalcTextSize(to_string(c.width-1).c_str()).x;
    const size_t cols=std::min(c.width,static_cast<size_t>(std::clamp((w-label)/std::max(1.55f*em,digits+8),1.f,24.f)));
    const float cell=std::min((w-label)/cols,6.5f*em);
    if (cell<1) return;
    Page("Slots",s.slot,pass.rows.size(),16,1);
    Page("Indices",s.element,c.width,cols,0);
    const size_t row=s.slot/16*16, first=s.element/cols*cols;
    const float h=1.48f*em;
    const auto top=ImGui::GetCursorScreenPos();
    auto* d=ImGui::GetWindowDrawList();
    const auto caption=[&](float x,float y,const std::string& name,bool active) {
        d->AddText({x-ImGui::CalcTextSize(name.c_str()).x*.5f,y},
            DebuggerU32(active?DebuggerBright():DebuggerMuted()),name.c_str());
    };
    const float slotX=label*(showRow?.2f:.5f);
    caption(top.x+slotX,top.y,"Slot",false);
    if (showRow) caption(top.x+label*.69f,top.y,"Row ID",false);
    for (size_t j=0;j<cols && j<c.width-first;++j)
        caption(top.x+label+cell*(j+.5f),top.y,to_string(first+j),first+j==s.element);
    ImGui::Dummy({w,em});
    for (size_t i=row;i<std::min(row+16,pass.rows.size());++i) {
        const auto start=ImGui::GetCursorScreenPos();
        caption(start.x+slotX,start.y+(h-em)/2,to_string(i+1),i==s.slot);
        if (showRow) {
            const auto id=to_string(pass.rows[i]);
            caption(start.x+label*.69f,start.y+(h-em)/2,
                ImGui::CalcTextSize(id.c_str()).x<label*.55f?id:"...",i==s.slot);
        }
        ImGui::PushID(static_cast<int>(i));
        for (size_t j=0;j<cols && j<c.width-first;++j) {
            const size_t col=first+j, offset=i*c.width+col;
            const bool saved=offset<e.values.size();
            const float x=saved?e.values[offset]:0;
            const bool finite=std::isfinite(x);
            const float intensity=peak>0 && finite ? std::min(std::abs(x)/peak,1.f) : 0;
            const ImVec2 p(start.x+label+cell*j,start.y), q(p.x+cell-2,p.y+h-2);
            ImGui::SetCursorScreenPos(p);
            ImGui::PushID(static_cast<int>(j));
            if (ImGui::InvisibleButton("##cell",{std::max(1.f,cell-2),h-2})) {
                s.slot=i;
                s.element=col;
            }
            ImGui::PopID();
            if (!ImGui::IsItemVisible()) continue;
            const auto hue=!finite?DebuggerDanger():x<0?DebuggerWarning():DebuggerInfo();
            d->AddRectFilled(p,q,saved?DebuggerU32(hue,.12f+.7f*intensity):DebuggerU32(DebuggerInputBg()),3);
            if (!saved) for (float z=p.x;z<q.x;z+=6)
                d->AddLine({z,p.y},{std::min(z+6,q.x),p.y+std::min(6.f,q.x-z)},DebuggerU32(DebuggerMuted(),.5f));
            const char* mark=!saved?"x":!finite?"!":x>0?"+":x<0?"-":"0";
            const auto fg=intensity>.7f ? DebuggerInputBg() : saved?DebuggerBright():DebuggerMuted();
            d->AddText({(p.x+q.x-ImGui::CalcTextSize(mark).x)/2,(p.y+q.y-em)/2},DebuggerU32(fg),mark);
            const bool hover=ImGui::IsItemHovered();
            if ((s.slot==i && s.element==col) || hover)
                d->AddRect(p,q,DebuggerU32(DebuggerBright(),hover?.7f:1.f),3,0,2);
            if (hover) ImGui::SetTooltip("Slot %zu   Row %lld   Index %zu\n%s",i+1,
                static_cast<long long>(pass.rows[i]),col,saved?Signed(x).c_str():"Not captured");
        }
        ImGui::PopID();
    }
}

Jump Gradient(State& s,const TrainingRunRecord& run,const bh::Pass& pass,bool inspector) {
    if (pass.rows.empty()) { Text("No ordered training rows were recorded."); return Jump::None; }
    Restore(s.gradient,pass,true);
    if (!inspector) {
        CardHeading("Which gradients were saved?");
        SelectEvent(s.gradient,pass);
    }
    LoadHistory(s,pass);
    const auto* peer=s.history && s.history->peer ? &*s.history->peer : nullptr;
    if (s.slot>=pass.rows.size()) s.slot=0;
    const auto& e=pass.events[s.gradient.index];
    const auto c=Measure(pass,s.gradient.index,s.slot,peer);
    if (!c.width) {
        Text(e.Structural()?e.note:"This pin has no gradient shape aligned to batch rows.");
        return Jump::None;
    }
    if (s.element>=c.width) s.element=0;
    const auto row=[&](const bh::Pass& p,int target) {
        return "Row "+to_string(p.rows[s.slot])+(target>=0?"   Target "+Label(run,target):"");
    };
    const bool classes=e.op=="Loss" && pass.columns==c.width;
    if (!inspector) {
        if (c.paired) {
            const char* scales[]={"Both epochs","This epoch"};
            SubViewSelector("##scale",scales,2,&s.scale);
            Text(Epoch(pass.epoch)+" and "+Epoch(peer->epoch)+"   "+Pin(e));
        } else Text(!s.history->ready?"Checking the other epoch...":"No matching pin and shape. Using this epoch.");
        const float peak=c.paired && s.scale==0 ? c.shared : c.peak;
        if (peak>0) {
            Marker("-"+Value(peak),DebuggerWarning());
            SameLineIfFits(127);
            Marker("+"+Value(peak),DebuggerInfo());
        } else Text("No nonzero finite values in this range.");
        Text(classes?"Columns are class indices. Select a cell for the saved gradient.":"Columns are zero-based positions within each training slot.");
        Text("0  zero     x  missing     !  non-finite");
        Matrix(s,pass,c,peak);
        return Jump::None;
    }
    const size_t offset=s.slot*c.width+s.element;
    const bool saved=offset<e.values.size();
    const float value=saved?e.values[offset]:0;
    CardHeading(("Slot "+to_string(s.slot+1)+"   "+(classes?Label(run,static_cast<int>(s.element)):
        "Index "+to_string(s.element))).c_str());
    Text(saved?Signed(value):"Not captured",!saved?DebuggerMuted():!std::isfinite(value)?DebuggerDanger():
        value<0?DebuggerWarning():DebuggerInfo());
    Text(e.name+"   "+Pin(e)+"   Call "+to_string(e.call));
    Fact(Epoch(pass.epoch).c_str(),row(pass,c.target));
    if (c.paired) {
        Fact(Epoch(peer->epoch).c_str(),row(*peer,c.peer_target));
        if (c.changed) Text("This slot holds different samples. Follow the row ID when comparing epochs.",DebuggerWarning());
    }
    Fact("Saved in slot",to_string(c.saved)+" / "+to_string(c.width));
    Fact("Saved in batch",to_string(e.values.size())+" / "+to_string(pass.rows.size()*c.width));
    Fact("Epoch peak",Value(c.peak));
    if (ui::SecondaryButton("Inspect pin")) return Jump::Gradient;
    ImGui::SetItemTooltip("Open the selected slot and index in the training batch, with branch links.");
    if (ImGui::TreeNode("Evidence")) {
        Text("Each row is a slot in the first recorded batch. Only a prefix may be retained. Missing cells have no numeric value.");
        Text(c.paired && !s.scale?"Both epochs use the same peak magnitude.":"Colour intensity uses the peak magnitude in this epoch.");
        ImGui::TreePop();
    }
    return Jump::None;
}

void Scrub(Selection& cursor,const bh::Pass& pass) {
    const size_t n=pass.events.size();
    const float w=std::max(2.f,ImGui::GetContentRegionAvail().x);
    const float h=ImGui::GetFrameHeight();
    const auto start=ImGui::GetCursorScreenPos();
    ImGui::InvisibleButton("##returnPosition",{w,h},ImGuiButtonFlags_EnableNav);
    const bool active=ImGui::IsItemActive(), focused=ImGui::IsItemFocused();
    if (active && ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
        const float t=std::clamp((ImGui::GetMousePos().x-start.x-7)/std::max(1.f,w-14),0.f,1.f);
        Choose(cursor,pass,static_cast<size_t>(std::round(t*(n-1))));
    }
    if (focused && ImGui::IsWindowFocused() && !ImGui::GetIO().WantTextInput) {
        const auto owner=ImGui::GetItemID();
        for (auto key:{ImGuiKey_LeftArrow,ImGuiKey_RightArrow})
            ImGui::SetKeyOwner(key,owner,ImGuiInputFlags_LockThisFrame);
        if (ImGui::IsKeyPressed(ImGuiKey_LeftArrow,ImGuiInputFlags_Repeat,owner) && cursor.index)
            Choose(cursor,pass,cursor.index-1);
        if (ImGui::IsKeyPressed(ImGuiKey_RightArrow,ImGuiInputFlags_Repeat,owner) && cursor.index+1<n)
            Choose(cursor,pass,cursor.index+1);
    }
    ImGui::SetItemTooltip("Drag to a recorded event or use the left and right arrow keys.");
    auto* d=ImGui::GetWindowDrawList();
    const float y=start.y+h/2;
    const float x=start.x+7+(w-14)*static_cast<float>(cursor.index)/std::max<size_t>(1,n-1);
    d->AddRectFilled({start.x,y-3},{start.x+w,y+3},DebuggerU32(DebuggerMuted(),.33f),3);
    d->AddCircleFilled({x,y},5,DebuggerU32(DebuggerText()));
    if (focused || active) d->AddCircle({x,y},8,DebuggerU32(DebuggerAccent()),16,2);
}
std::string Shape(const bh::Event& e) {
    std::string shape;
    for (auto n:e.shape) shape+=(shape.empty()?"":" x ")+to_string(n);
    return shape.empty()?"Unavailable":shape;
}
void Map(State& s,const bh::Pass& pass) {
    const auto& path=s.path;
    const auto& e=pass.events[s.event.index];
    const auto& nodes=path.layout.nodes;
    if (nodes.empty()) { Text("No matching nodes in the saved graph. Use the recorded event list."); return; }
    const float font=ImGui::GetFontSize();
    const float width=ImGui::GetContentRegionAvail().x;
    const float normalWidth=std::max(142.f,10.2f*font);
    const float fitX=(width-4)/(path.layout.width*(normalWidth+3.3f*font)+font);
    const float fitY=20.f/(path.layout.height*5.4f+3.f);
    const float ratio=s.fit?std::clamp(std::min(fitX,fitY),.005f,1.f):1.f;
    // A deep graph can be narrow and just two rows tall. Use the available
    // vertical space for readable event numbers without widening the map.
    const float em=font*ratio, bw=normalWidth*ratio;
    const float vertical=s.fit?font*std::min(fitY,std::max(.46f,ratio)):font;
    const float bhgt=4.4f*vertical;
    const float dx=bw+3.3f*em, dy=bhgt+vertical, top=2.f*vertical;
    const float fullWidth=path.layout.width*dx+em;
    const float fullHeight=path.layout.height*dy+top+vertical;
    const float height=std::min(22*em,fullHeight+ImGui::GetStyle().ScrollbarSize+6);
    const bool reveal=s.revealed!=s.event.index || s.viewport_width!=width;
    if (ImGui::BeginChild(s.fit?"##overview":"##path",{0,s.fit?std::max(4*font,fullHeight+6):height},
                          ImGuiChildFlags_None,ImGuiWindowFlags_HorizontalScrollbar)) {
        auto* d=ImGui::GetWindowDrawList();
        const auto base=ImGui::GetCursorScreenPos();
        const auto at=[&](const DebuggerGraphNodeBox& n) {
            return ImVec2(base.x+em+n.x*dx,base.y+top+n.y*dy);
        };
        const auto box=[&](int id)->const DebuggerGraphNodeBox& { return nodes[path.boxes.at(id)]; };
        const auto selected=path.boxes.find(e.node);
        if (!s.fit && selected!=path.boxes.end() && (reveal || ImGui::IsWindowAppearing())) {
            const auto& node=nodes[selected->second];
            const float left=em+node.x*dx, y=top+node.y*dy;
            const float avail=width-ImGui::GetStyle().ScrollbarSize;
            if (left<ImGui::GetScrollX() || left+bw>ImGui::GetScrollX()+avail)
                ImGui::SetScrollX(std::max(0.f,left+(bw-avail)/2));
            if (y<ImGui::GetScrollY() || y+bhgt>ImGui::GetScrollY()+height-20)
                ImGui::SetScrollY(std::max(0.f,y+(bhgt-height)/2));
            s.viewport_width=width;
            s.revealed=s.event.index;
        }
        ImGui::Dummy({fullWidth,fullHeight});
        if (!s.fit && ImGui::IsWindowHovered() && ImGui::IsMouseDragging(ImGuiMouseButton_Middle)) {
            const auto motion=ImGui::GetIO().MouseDelta;
            ImGui::SetScrollX(ImGui::GetScrollX()-motion.x);
            ImGui::SetScrollY(ImGui::GetScrollY()-motion.y);
        }
        for (bool active:{false,true}) for (const auto& w:path.wires) {
            if (Highlights(w,e)!=active) continue;
            const auto src=at(box(w[0])), dst=at(box(w[2]));
            const float arrow=std::min(8.f,1.2f*em);
            const ImVec2 a(src.x+bw,src.y+bhgt/2), b(dst.x-arrow,dst.y+bhgt/2);
            const auto color=active?DebuggerU32(DebuggerSuccess()):DebuggerU32(DebuggerMuted(),.69f);
            const float weight=active?3.5f:1.5f;
            if (box(w[2]).x==box(w[0]).x+1) {
                d->AddBezierCubic(a,{a.x+em*1.7f,a.y},{b.x-em*1.7f,b.y},b,color,weight);
            } else {
                const float lane=base.y+vertical*(.42f+.21f*(path.boxes.at(w[0])%6));
                const ImVec2 points[]={a,{a.x+em,a.y},{a.x+em,lane},{b.x-em,lane},{b.x-em,b.y},b};
                d->AddPolyline(points,6,color,0,weight);
            }
            d->AddTriangleFilled({b.x+arrow,b.y},{b.x,b.y-arrow*.5f},{b.x,b.y+arrow*.5f},color);
        }
        std::optional<size_t> jump;
        for (const auto& n:nodes) {
            const auto p=at(n);
            const auto first=path.first.at(n.id);
            const auto& id=pass.events[first];
            const bool active=e.node==n.id;
            ImGui::SetCursorScreenPos(p);
            ImGui::PushID(n.id);
            if (ImGui::InvisibleButton("##box",{bw,bhgt})) jump=first;
            ImGui::PopID();
            if (!ImGui::IsItemVisible()) continue;
            const bool hover=ImGui::IsItemHovered();
            d->AddRectFilled(p,{p.x+bw,p.y+bhgt},DebuggerU32(DebuggerInputBg()),6);
            if (active || hover) d->AddRectFilled(p,{p.x+bw,p.y+bhgt},
                active?DebuggerU32(DebuggerAccent(),.34f):DebuggerU32(DebuggerMuted(),.22f),6);
            const auto name=n.name.empty()?id.name:n.name;
            if (ratio<.99f) {
                const auto number=to_string((active?s.event.index:first)+1);
                const auto size=ImGui::CalcTextSize(number.c_str());
                if (bw>size.x+2 && bhgt>size.y)
                    d->AddText({p.x+(bw-size.x)*.5f,p.y+(bhgt-size.y)*.5f},DebuggerU32(DebuggerBright()),number.c_str());
                if (hover) ImGui::SetTooltip("%s   Node %d\nFirst return %zu",name.c_str(),n.id,first+1);
                continue;
            }
            d->PushClipRect({p.x+5,p.y},{p.x+bw-5,p.y+bhgt},true);
            d->AddText({p.x+7,p.y+.38f*em},DebuggerU32(DebuggerBright()),name.c_str());
            const auto detail=active?"#"+to_string(s.event.index+1)+"   "+Pin(e):"First return "+to_string(first+1);
            d->AddText({p.x+7,p.y+1.65f*em},DebuggerU32(active?DebuggerSuccess():DebuggerMuted()),detail.c_str());
            if (active) d->AddText({p.x+7,p.y+2.88f*em},DebuggerU32(DebuggerText()),
                ("First return "+to_string(first+1)).c_str());
            d->PopClipRect();
            if (hover) ImGui::SetTooltip("%s   Node %d\n%s\nJump to first return %zu",name.c_str(),n.id,detail.c_str(),first+1);
        }
        if (jump) {
            Choose(s.event,pass,*jump);
            s.fit=false;
            s.revealed=SIZE_MAX;
        }
    }
    ImGui::EndChild();
}

Jump Backward(State& s,const StudioRecording& graph,const bh::Pass& pass,bool inspector) {
    Restore(s.event,pass,false);
    if (s.path_epoch!=pass.epoch) {
        s.path=MakePath(graph,pass);
        s.path_epoch=pass.epoch;
        s.revealed=SIZE_MAX;
    }
    const auto n=pass.events.size();
    if (!inspector) {
        CardHeading("Where did the gradient return?");
        Text("Arrows show forward wiring. Event numbers follow the recorded backward order.");
        SelectEvent(s.event,pass);
        if (ui::SecondaryButton("Previous",s.event.index>0)) Choose(s.event,pass,s.event.index-1);
        ImGui::SetItemTooltip("Step back one recorded event.");
        SameLineIfFits(70);
        if (ui::SecondaryButton("Next",s.event.index+1<n)) Choose(s.event,pass,s.event.index+1);
        ImGui::SetItemTooltip("Step forward one recorded event.");
        SameLineIfFits(149);
        ImGui::TextWrapped("Event %zu / %zu",s.event.index+1,n);
        SameLineIfFits(116);
        if (ui::SecondaryButton(s.fit?"Show labels":"Fit graph")) {
            s.fit=!s.fit;
            s.revealed=SIZE_MAX;
        }
        ImGui::SetItemTooltip("Fit the recorded path or return to readable node labels.");
        Scrub(s.event,pass);
        Map(s,pass);
        Marker("Selected pin connection",DebuggerSuccess());
        Text(s.fit?"Numbers mark the current event or each node's first return where space allows. Hover for details. Select a node to see its first return.":
            "Select a node to jump to its first return. Drag with the middle mouse button to pan.");
        return Jump::None;
    }
    const auto& e=pass.events[s.event.index];
    Text(e.name,DebuggerBright());
    Text(Pin(e),DebuggerSuccess());
    Fact("Backward event",to_string(s.event.index+1)+" / "+to_string(n));
    const auto first=s.path.first.find(e.node);
    if (first!=s.path.first.end()) Fact("First return",to_string(first->second+1));
    Fact("Call",to_string(e.call));
    Fact("Shape",Shape(e));
    Fact("Captured values",to_string(e.values.size())+" / "+to_string(e.count));
    Fact("First value",e.values.empty()?"Unavailable":Value(e.values.front()));
    if (!e.note.empty()) Text(e.note);
    size_t count=0;
    for (const auto& w:s.path.wires) if (Highlights(w,e)) {
        ++count;
        Text(s.path.layout.nodes[s.path.boxes.at(w[0])].name+" output "+to_string(w[1])+
            " to "+s.path.layout.nodes[s.path.boxes.at(w[2])].name+" input "+to_string(w[3]),DebuggerSuccess());
    }
    if (!count) Text("No unambiguous connection between recorded nodes for this pin.");
    if (!pass.rows.empty() && ui::SecondaryButton("Inspect event")) return Jump::Event;
    if (!pass.rows.empty()) ImGui::SetItemTooltip("Inspect the first batch slot at this return. Follow a pin or check a branch sum.");
    if (ImGui::TreeNode("Evidence")) {
        Text(Epoch(pass.epoch)+"   Batch "+to_string(pass.batch));
        Text("Only nodes with recorded events appear. Wires identify saved connections. They do not measure the effect on loss.");
        ImGui::TreePop();
    }
    return Jump::None;
}
} // namespace

Jump Draw(State& state,const TrainingRunRecord& run,int epoch,
          const std::vector<LayerCaptureInfo>& captures,const StudioRecording& graph,
          const backward_history::Pass* pass,bool loading,bool inspector,bool beside) {
    if (!inspector) {
        const char* names[]={"Prediction changes","Gradient coverage","Backward path"};
        SubViewSelector("##visualKind",names,3,&state.mode);
    }
    ImGui::PushID("##traceVisual");
    ImGui::PushID(state.mode);
    const auto section=[&](bool detail) {
        if (state.mode==0) return Prediction(state,run,epoch,captures,detail);
        if (!pass || pass->events.empty()) {
            if (!detail) Text(loading?"Reading training history...":
                "No backward events for this epoch. Choose a retained epoch or enable Record backward history before training.");
            return Jump::None;
        }
        if (!detail && pass->truncated) Text("This event sequence is incomplete.",DebuggerWarning());
        return state.mode==1 ? Gradient(state,run,*pass,detail) : Backward(state,graph,*pass,detail);
    };
    auto jump=section(inspector);
    if (!inspector && !beside && ImGui::CollapsingHeader("Visual inspector",ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::PushID("##details");
        jump=section(true);
        ImGui::PopID();
    }
    ImGui::PopID();
    ImGui::PopID();
    return jump;
}
} // namespace cyxwiz::studio_visuals
