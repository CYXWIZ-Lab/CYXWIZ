#include "studio_debugger_trace.h"
#include "studio_debugger_widgets.h"
#include "../ui_widgets.h"
#include "../../core/backward_history.h"
#include "../../core/layer_tensor_reader.h"
#include "../../core/studio_visuals_presentation.h"

#include <cmath>
#include <cstdio>
#include <set>

namespace cyxwiz::result_trace {
namespace bh = backward_history;
using std::to_string;

void State::Go(Point next, bool remember) {
    if (next==selected && remember) return;
    if (remember) {
        if (history.size()>=128) history.erase(history.begin());
        history.push_back(selected);
    }
    selected=next;
    dirty=reveal=true;
    tensor=false;
}

namespace {
void Text(const std::string& text, ImVec4 ink=DebuggerMuted()) {
    ImGui::PushStyleColor(ImGuiCol_Text,ink);
    ImGui::TextWrapped("%s",text.c_str());
    ImGui::PopStyleColor();
}
void Tip(const char* msg) {
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal)) ImGui::SetTooltip("%s",msg);
}
void Fact(const char* key,const std::string& value) {
    Text(key);
    const float w=ImGui::CalcTextSize(value.c_str()).x;
    if (w+ImGui::CalcTextSize(key).x+15<ImGui::GetContentRegionAvail().x) RightAlignOnLine(w);
    Text(value,DebuggerBright());
}
std::string Value(double v,int digits=7) {
    if (std::isnan(v)) return "NaN";
    if (std::isinf(v)) return v<0?"-Inf":"+Inf";
    char out[64];
    std::snprintf(out,sizeof out,"%.*g",digits,v);
    return out;
}
std::string Pin(const Port& p) {
    return std::string(p.input?"Input ":"Output ")+(p.pin>=0?to_string(p.pin):"(no pin ID)");
}
std::string Name(const Context& ctx,int id) {
    const auto* n=ctx.graph.Find(id);
    return n?n->name:"Node "+to_string(id);
}
std::string Label(const Trace& t,Point point) {
    const auto& p=t.ports[point.port];
    return p.name+"  /  Call "+to_string(p.call)+"  /  "+Pin(p)+" ["+to_string(point.element)+"]";
}
std::vector<float> ReadPage(const Trace& t,const Context& ctx,Point v,size_t base) {
    const auto& p=t.ports.at(v.port);
    if (base>=p.saved) return {};
    if (t.backward) {
        const auto& data=ctx.pass->events.at(p.event).values;
        const auto first=data.begin()+t.slot*p.width+base;
        return {first,first+std::min<size_t>(64,p.saved-base)};
    }
    const auto& tensor=ctx.capture->Layers().at(p.layer).tensors.at(p.tensor).tensor;
    return layer_view::ReadPage(tensor,base,true,t.slot);
}
void Refresh(State& s,const Context& ctx) {
    if (!s.dirty) return;
    s.dirty=false;
    const auto& t=s.trace;
    const auto at=s.selected;
    s.steps=Steps(t,ctx.pass,at);
    s.marks=Path(t,ctx.pass,at);
    s.page.clear(); s.error.clear(); s.value.reset(); s.faults.clear();
    if (at.port>=t.ports.size()) return;
    const auto& p=t.ports[at.port];
    if (at.element>=p.saved) {
        s.error=p.reason.empty()?"This element was not saved.":p.reason;
        return;
    }
    try {
        s.base=at.element/64*64;
        s.page=ReadPage(t,ctx,at,s.base);
        s.value=s.page.at(at.element-s.base);
        if (std::isfinite(*s.value)) return;
        // Only follow non-finite coordinates. Limit secondary page reads even on a very wide fan-in.
        std::map<std::pair<size_t,size_t>,float> seen;
        seen[{at.port,at.element}]=*s.value;
        auto read=[&](Point v)->std::optional<float>{
            const auto key=std::make_pair(v.port,v.element);
            if (auto it=seen.find(key);it!=seen.end()) return it->second;
            if (seen.size()>=32) return {};
            auto page=ReadPage(t,ctx,v,v.element);
            if (page.empty()) return {};
            seen[key]=page.front();
            return page.front();
        };
        std::vector<Point> todo{at};
        std::set<std::pair<size_t,size_t>> checked;
        while (!todo.empty()) {
            const auto v=todo.back(); todo.pop_back();
            if (!checked.emplace(v.port,v.element).second) continue;
            if (auto fault=Observe(t,ctx.pass,v,read)) s.faults.push_back(std::move(*fault));
            for (const auto& step:Steps(t,ctx.pass,v)) {
                if (step.previous==t.backward || !step.reason.empty()) continue;
                const auto remote=read(step.target);
                if (remote && !std::isfinite(*remote)) todo.push_back(step.target);
            }
        }
        if (seen.size()>=32) s.error="Inspection limited to 32 recorded coordinates.";
    } catch (const std::exception&) {
        s.error="A tensor page could not be read. Its values are unknown.";
    }
}
void Summary(State& s,const Context& ctx) {
    const auto& t=s.trace;
    CardHeading("Selected result");
    Fact("Run",ctx.run.run_id);
    Fact("Epoch",to_string(ctx.epoch));
    if (t.backward) {
        const auto& p=t.ports[t.start.port];
        const auto& pass=*ctx.pass;
        Text("Training batch",DebuggerInfo());
        Fact("Row ID",to_string(pass.rows[t.slot]));
        Fact("Slot",to_string(t.slot+1));
        Fact("Batch",to_string(pass.batch));
        Fact("Update",to_string(pass.update));
        Fact("Backward event",to_string(p.event+1));
        Text(Label(t,t.start),DebuggerBright());
        if (t.start.element<p.saved)
            Fact("Pin gradient",Value(pass.events[p.event].values[t.slot*p.width+t.start.element]));
        if (pass.truncated) Text("Incomplete pass. Cross-node steps are disabled.",DebuggerWarning());
    } else {
        const auto& f=ctx.run.trace;
        Text("Fixed evaluation",DebuggerInfo());
        Fact("Item",to_string(t.slot+1));
        if (t.slot<f.evaluation_rows.size()) Fact("Source index",to_string(f.evaluation_rows[t.slot]));
        if (t.slot<f.evaluation_parts.size()) {
            const int role=f.evaluation_parts[t.slot];
            if (role>=0 && role<3) Fact("Split",role==0?"Training":role==1?"Validation":"Test");
        }
        if (ctx.prediction) {
            const auto& pred=*ctx.prediction;
            const auto show=[&](const char* key,int i) {
                if (i>=0 && size_t(i)<pred.probabilities.size())
                    Fact(key,layer_view::ClassName(i,ctx.run.class_names)+"  "+studio_visuals::Probability(pred.probabilities[i]));
            };
            show("Target",pred.target); show("Predicted",pred.best);
        }
        Text("Evaluated after the epoch. No training update belongs to this item.");
    }
    if (!t.reason.empty()) Text(t.reason,DebuggerWarning());
}
void Branches(const State& s,const Context& ctx) {
    const auto& t=s.trace;
    if (!t.backward || !s.value) return;
    const auto& p=t.ports[s.selected.port];
    if (p.input) return;
    std::vector<size_t> terms;
    size_t gaps=0;
    for (const auto& step:s.steps) {
        if (step.previous || t.wires[step.wire].edge[1]!=p.pin) continue;
        if (!step.reason.empty()) { ++gaps; continue; }
        terms.push_back(t.ports[step.target.port].event);
    }
    if (terms.size()+gaps<2) return;
    CardHeading("Returning gradients");
    const size_t offset=t.slot*p.width+s.selected.element;
    auto sum=bh::CheckBranch(*ctx.pass,p.event,offset,terms);
    if (gaps || !sum) { Text("Incomplete sum. A branch could not be verified.",DebuggerWarning()); return; }
    for (auto i:terms) {
        const auto& e=ctx.pass->events[i];
        Fact((e.name+"  /  Input "+to_string(e.pin)).c_str(),Value(e.values[offset]));
    }
    Fact("Sum",Value(sum->sum));
    Fact("Recorded",Value(*s.value));
    Fact("Residual",Value(sum->residual));
    Text(sum->matches?"Within tolerance":"Difference detected",sum->matches?DebuggerSuccess():DebuggerWarning());
    Text("Pin gradients only. This does not attribute a weight update.");
}
void Navigate(State& s,bool up) {
    const auto label=up?"Previous input":"Next consumer";
    const auto popup=up?"Choose an input":"Choose a consumer";
    const Step* first=nullptr;
    int total=0;
    for (const auto& step:s.steps) if (step.previous==up && step.reason.empty()) { ++total; first=&step; }
    const auto title=std::string(label)+(total>1?" ("+to_string(total)+")":"");
    if (ui::SecondaryButton(title.c_str(),total>0,"No unambiguous recorded value in this direction.")) {
        if (total==1) s.Go(first->target);
        else ImGui::OpenPopup(popup);
    }
    Tip(up?"Follow a saved input towards its producer.":"Follow this coordinate to a saved consumer.");
    if (ImGui::BeginPopup(popup)) {
        CardHeading(popup);
        for (const auto& step:s.steps) if (step.previous==up && step.reason.empty()) {
            ImGui::PushID(int(step.wire));
            if (ImGui::Selectable(Label(s.trace,step.target).c_str())) s.Go(step.target);
            ImGui::PopID();
        }
        ImGui::EndPopup();
    }
}
void Graph(State& s,const Context& ctx) {
    auto& t=s.trace;
    if (ui::SecondaryButton("Back",!s.history.empty(),"No earlier selection.")) {
        s.Go(s.history.back(),false);
        s.history.pop_back();
    }
    Tip("Restore the previous call, pin and element.");
    SameLineIfFits(119.f);
    if (ui::SecondaryButton(s.fit?"Closer view":"Fit graph")) { s.fit=!s.fit; s.reveal=true; }
    Tip("Switch between the full recording and a closer view of this node.");
    Refresh(s,ctx);
    Navigate(s,true);
    SameLineIfFits(155.f);
    if (!s.dirty) Navigate(s,false);
    Refresh(s,ctx);
    Text(s.selected.port<t.ports.size()?Label(t,s.selected):Name(ctx,s.selected.node)+" / Reference only",DebuggerAccentText());
    const auto& layout=t.layout;
    if (layout.nodes.empty()) return;
    const float em=ImGui::GetFontSize();
    const float width=ImGui::GetContentRegionAvail().x;
    const float height=std::clamp(ImGui::GetContentRegionAvail().y-em*3,em*14,em*40);
    if (ImGui::BeginChild("##recordedTrace",{0,height},ImGuiChildFlags_None,ImGuiWindowFlags_HorizontalScrollbar)) {
        auto* draw=ImGui::GetWindowDrawList();
        const auto origin=ImGui::GetCursorScreenPos();
        const float area=std::max(1.f,width-ImGui::GetStyle().ScrollbarSize-8);
        const float pitch=.55f*em, margin=t.lanes*pitch;
        const float dx=s.fit?std::clamp((area-2*margin)/layout.height,5.8f*em,15.f*em):15.f*em;
        const float dy=s.fit?std::clamp((height-20)/layout.width,2.2f*em,5.4f*em):6.f*em;
        const float bw=dx-.7f*em, bhgt=std::max(1.3f*em,dy-1.1f*em);
        const float w=std::max(area,dx*layout.height+2*margin);
        const float h=std::max(height-20,dy*layout.width);
        std::map<int,int> counts;
        for (const auto& box:layout.nodes) ++counts[int(box.x)];
        std::map<int,ImVec2> points;
        for (const auto& box:layout.nodes) {
            const float x=w/2+(box.y-.5f*(counts[int(box.x)]-1))*dx;
            const float y=(h-layout.width*dy)/2+dy*(box.x+.5f);
            points[box.id]={origin.x+x,origin.y+y};
            if (s.reveal && box.id==s.selected.node) {
                ImGui::SetScrollX(std::max(0.f,x-area/2));
                ImGui::SetScrollY(std::max(0.f,y-height/2));
            }
        }
        s.reveal=false;
        ImGui::Dummy({w,h});
        draw->AddRectFilled(origin,{origin.x+w,origin.y+h},DebuggerU32(DebuggerInputBg()),5);
        const float spacing=em*1.6f;
        const auto lo=draw->GetClipRectMin(),hi=draw->GetClipRectMax();
        const auto dots=DebuggerU32(DebuggerMuted(),.17f);
        for (float y=origin.y+std::ceil((lo.y-origin.y)/spacing)*spacing;y<std::min(hi.y,origin.y+h);y+=spacing)
            for (float x=origin.x+std::ceil((lo.x-origin.x)/spacing)*spacing;x<std::min(hi.x,origin.x+w);x+=spacing)
                draw->AddRectFilled({x,y},{x+1.3f,y+1.3f},dots);
        for (bool active:{false,true}) for (size_t i=0;i<t.wires.size();++i) {
            if (s.marks[i]!=active) continue;
            const auto& wire=t.wires[i];
            const auto& edge=wire.edge;
            auto a=points.at(edge[0]),b=points.at(edge[2]);
            a.y+=bhgt/2; b.y-=bhgt/2;
            const auto ink=active?DebuggerU32(DebuggerSuccess()):wire.reason.empty()?
                DebuggerU32(DebuggerInfo(),.78f):DebuggerU32(DebuggerMuted(),.48f);
            const float thick=active?2.7f:1.3f;
            if (wire.lane) {
                const float inset=3+(std::abs(wire.lane)-1)*pitch;
                const float x=origin.x+(wire.lane<0?inset:w-inset);
                a.x+=bw*(wire.lane<0?-.27f:.27f);
                b.x+=bw*(wire.lane<0?-.27f:.27f);
                const ImVec2 line[]={a,{a.x,a.y+6},{x,a.y+6},{x,b.y-6},{b.x,b.y-6},b};
                draw->AddPolyline(line,6,DebuggerU32(DebuggerInputBg()),0,thick+3);
                draw->AddPolyline(line,6,ink,0,thick);
            } else {
                const auto y=(a.y+b.y)*.5f;
                draw->AddBezierCubic(a,{a.x,y},{b.x,y},b,ink,thick);
            }
            draw->AddCircleFilled(a,3,ink);
            draw->AddTriangleFilled(b,{b.x-4,b.y-5},{b.x+4,b.y-5},ink);
        }
        for (const auto& box:layout.nodes) {
            const auto c=points.at(box.id);
            const ImVec2 left(c.x-bw/2,c.y-bhgt/2),right(c.x+bw/2,c.y+bhgt/2);
            const bool selected=s.selected.node==box.id;
            ImGui::SetCursorScreenPos(left);
            ImGui::PushID(box.id);
            const bool clicked=ImGui::InvisibleButton("##node",{bw,bhgt});
            ImGui::PopID();
            if (!ImGui::IsItemVisible()) continue;
            const bool hover=ImGui::IsItemHovered();
            draw->AddRectFilled(left,right,DebuggerU32(DebuggerPanelBg()),5);
            if (hover||selected) draw->AddRectFilled(left,right,DebuggerU32(selected?DebuggerAccent():DebuggerMuted(),.42f),5);
            const auto title=box.name.empty()?"Node "+to_string(box.id):box.name;
            const auto label=ImGui::CalcTextSize(title.c_str()).x>bw-7?"#"+to_string(box.id):title;
            const bool detail=selected && bhgt>em*2.6f && s.selected.port<t.ports.size();
            draw->PushClipRect(left,right,true);
            draw->AddText({c.x-ImGui::CalcTextSize(label.c_str()).x/2,c.y-(detail?1.1f:.5f)*em},
                          DebuggerU32(DebuggerBright()),label.c_str());
            if (detail) {
                const auto line=Pin(t.ports[s.selected.port]);
                draw->AddText({c.x-ImGui::CalcTextSize(line.c_str()).x/2,c.y+.1f*em},
                              DebuggerU32(DebuggerBright()),line.c_str());
            }
            draw->PopClipRect();
            if (hover) ImGui::SetTooltip("%s  /  Node %d\nInspect this node separately.",title.c_str(),box.id);
            if (clicked && !selected) {
                Point target{none,0,box.id};
                for (size_t i=0;i<t.ports.size();++i) if (t.ports[i].node==box.id && t.ports[i].saved) {
                    if (target.port!=none && t.ports[target.port].call!=t.ports[i].call) { target.port=none; break; }
                    if (target.port==none || t.ports[target.port].input) target.port=i;
                }
                s.Go(target);
            }
        }
    }
    ImGui::EndChild();
    Text("Green follows the selection. Blue pairs saved pins. Grey shows wiring only.");
}

void TensorPage(State& s,const Port& p) {
    if (!s.tensor && ui::SecondaryButton("Open recorded tensor",s.value.has_value(),"No recorded value at this index."))
        s.tensor=true;
    if (!s.tensor) return;
    if (ui::SecondaryButton("Close tensor")) { s.tensor=false; return; }
    Text("Recorded row  /  Zero-based index");
    if (s.value) Fact("Selected",Value(*s.value,9));
    const int cols=std::clamp(int(ImGui::GetContentRegionAvail().x/140),1,4);
    if (ImGui::BeginTable("##values",cols,ImGuiTableFlags_SizingStretchSame)) {
        for (size_t k=0;k<s.page.size();++k) {
            const auto index=s.base+k;
            ImGui::TableNextColumn();
            const auto label=to_string(index)+"   "+Value(s.page[k]);
            if (ImGui::Selectable(label.c_str(),index==s.selected.element)) {
                s.Go({s.selected.port,index,p.node});
                s.tensor=false;
            }
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("[%zu]  %.9g",index,s.page[k]);
        }
        ImGui::EndTable();
    }
    if (p.saved>64) Text("Enter another index to open its 64-value page.");
}
void Inspector(State& s,const Context& ctx,bool embedded) {
    Refresh(s,ctx);
    const auto& t=s.trace;
    const auto at=s.selected;
    const auto* p=at.port<t.ports.size()?&t.ports[at.port]:nullptr;
    if (embedded) CardHeading("Inspector");
    Text(p?p->name:Name(ctx,at.node),DebuggerBright());
    const auto pinTitle=[](const Port& port) {
        return "Call "+to_string(port.call)+"   "+Pin(port)+
            (port.event==none?"":"   Event "+to_string(port.event+1));
    };
    const bool hasPorts=std::any_of(t.ports.begin(),t.ports.end(),[&](auto& v){return v.node==at.node;});
    if (hasPorts) {
        ImGui::SetNextItemWidth(-1);
        if (ImGui::BeginCombo("##pin",p?pinTitle(*p).c_str():"Select a recorded call")) {
            for (size_t i=0;i<t.ports.size();++i) {
                const auto& port=t.ports[i];
                if (port.node!=at.node) continue;
                ImGui::PushID(int(i));
                if (ImGui::Selectable(pinTitle(port).c_str(),at.port==i) && at.port!=i)
                    s.Go({i,0,port.node});
                ImGui::PopID();
            }
            ImGui::EndCombo();
        }
        Tip("Inspect a saved call independently. Changing the pin starts at index zero.");
        if (s.dirty) return;
    }
    if (!p) Text(hasPorts?"Choose a call. Matching numbers cannot identify a producer.":
                 "Graph reference only. No saved call establishes whether this node ran.",DebuggerWarning());
    else {
        if (p->width>1) {
            int k=int(std::min<size_t>(at.element,INT_MAX));
            Text("Index");
            SameLineIfFits(120.f);
            if (ui::NumberField("##element",&k,0,int(std::min<size_t>(p->width-1,INT_MAX)),1,116.f,
                               "Zero-based element in this sample. Enter commits the value.")) {
                s.Go({at.port,size_t(k),at.node}); return;
            }
        }
        const bool final=!t.backward && at.port==t.start.port;
        const char* role=t.backward?"Pin gradient":!final?"Activation":ctx.run.output_rule=="softmax"?"Logit":"Class score";
        if (s.value) Fact(role,Value(*s.value));
        if (final && ctx.prediction && at.element<ctx.prediction->probabilities.size())
            Fact("Probability",studio_visuals::Probability(ctx.prediction->probabilities[at.element]));
        if (!s.error.empty()) Text(s.error,DebuggerWarning());
        std::string shape;
        for (size_t dim:p->shape) shape+=(shape.empty()?"":" x ")+to_string(dim);
        if (!shape.empty()) Fact("Shape",shape);
        Fact("Values in row",to_string(p->saved)+" / "+to_string(p->width));
        if (t.backward) {
            const auto& e=ctx.pass->events[p->event];
            Fact("Saved in batch",to_string(e.values.size())+" / "+to_string(e.count));
        }
        if (s.value && !std::isfinite(*s.value)) {
            Text("Non-finite value at index "+to_string(at.element),DebuggerDanger());
            if (s.faults.empty()) Text("The first failure is unknown at this boundary.");
            for (auto& r:s.faults) {
                ImGui::PushID(int(r.output.port));
                Text(r.upstream?"Already non-finite upstream":r.complete?"First observed on this branch":
                     "Incomplete input capture. The first failure is unknown.",DebuggerWarning());
                Text(Label(t,r.output),DebuggerBright());
                for (const auto& [point,value]:r.inputs)
                    Fact((Pin(t.ports[point.port])+" ["+to_string(point.element)+"]").c_str(),Value(value));
                if (r.output!=at && ui::LinkButton("Inspect observation")) s.Go(r.output);
                ImGui::PopID();
            }
            if (s.dirty) return;
        }
        bool ambiguous=false;
        for (const auto& step:s.steps) if (step.reason=="Ambiguous call") ambiguous=true;
        if (ambiguous) Text("Several calls share a pin. The producer invocation is unknown.",DebuggerWarning());
        else if (p->op=="Dense") Text("Dense mixes values. Inspect the other pin separately.");
        else if (p->op=="Add") Text("Residual merge. Choose an input at the same coordinate.",DebuggerSuccess());
        else if (p->op=="Concatenate" || p->op=="Split") {
            for (const auto& step:s.steps) if (step.reason.empty()) {
                const auto& w=t.wires[step.wire];
                const size_t local=step.previous?w.input:w.output;
                if (local!=at.port)
                    Text("Exact slice   "+Pin(t.ports[local])+" ["+to_string(step.target.element)+"]",DebuggerSuccess());
            }
        }
        TensorPage(s,*p);
        if (s.dirty) return;
        Branches(s,ctx);
    }
    for (bool up:{true,false}) {
        bool first=true;
        for (auto& step:s.steps) if (step.previous==up) {
            if (first) CardHeading(up?"Inputs from":"Consumers");
            first=false;
            ImGui::PushID(int(step.wire));
            const auto name=Name(ctx,step.target.node);
            if (step.reason.empty()) {
                if (ui::LinkButton(name.c_str())) s.Go(step.target);
                const auto dest=Pin(t.ports[step.target.port])+" ["+to_string(step.target.element)+"]";
                SameLineIfFits(ImGui::CalcTextSize(dest.c_str()).x+5);
                Text(dest);
            } else Fact(name.c_str(),step.reason);
            ImGui::PopID();
        }
    }
    if (ImGui::TreeNode(p?"Node Debug - saved call":"Node Debug - reference")) {
        Fact("Node ID",to_string(at.node));
        Fact("Pass",t.backward?"Backward":"Fixed evaluation");
        if (p) {
            Fact("Call",to_string(p->call)); Fact("Pin",Pin(*p));
            if (p->event!=none) Fact("Event",to_string(p->event+1));
            if (at.element<p->saved) {
                const auto offset=!t.backward && p->shape.size()==4?at.element*p->shape.back()+t.slot:
                    t.slot*p->width+at.element;
                Fact("Tensor offset",to_string(offset));
            }
        }
        ImGui::TreePop();
    }
    const auto match=[&]() {
        if (!ctx.current || !ctx.focus || !t.reason.empty() || !ctx.graph.revision)
            return StudioMatch{"Canvas identity unavailable",false,false,{}};
        return MatchStudioGraph(ctx.graph,ctx.current(),at.node);
    };
    const auto status=match();
    Text(status.reason,status.allowed?DebuggerSuccess():DebuggerWarning());
    if (ui::SecondaryButton("Focus in Studio",status.allowed,status.reason.c_str()) && match().allowed)
        ctx.focus(at.node);
    Tip("Focus this node only when the current project, graph and connections match.");
}
} // namespace

bool Draw(State& s,const Context& ctx,bool inspector,bool beside) {
    if (inspector) { Inspector(s,ctx,false); return false; }
    if (ui::SecondaryButton("Return to result")) return true;
    Tip("Return to the original sample and epoch without changing the recorded run.");
    SameLineIfFits(160);
    Text("Trace this result",DebuggerBright());
    const float width=ImGui::GetContentRegionAvail().x;
    const bool inlineInspector=!beside && width>=990;
    const bool wide=width>=(beside?620.f:990.f);
    if (wide && ImGui::BeginTable("##trace",inlineInspector?3:2,ImGuiTableFlags_SizingStretchProp)) {
        ImGui::TableSetupColumn("Result",ImGuiTableColumnFlags_WidthFixed,210);
        ImGui::TableSetupColumn("Recorded graph",ImGuiTableColumnFlags_WidthStretch);
        if (inlineInspector) ImGui::TableSetupColumn("Inspector",ImGuiTableColumnFlags_WidthFixed,290);
        ImGui::TableNextColumn();
        if (BeginCard("##summary")) Summary(s,ctx);
        EndCard();
        ImGui::TableNextColumn();
        Graph(s,ctx);
        if (inlineInspector) {
            ImGui::TableNextColumn();
            if (BeginCard("##inspector")) Inspector(s,ctx,true);
            EndCard();
        }
        ImGui::EndTable();
    } else {
        if (ImGui::CollapsingHeader("Selected result")) Summary(s,ctx);
        Graph(s,ctx);
        if (!beside) Inspector(s,ctx,true);
    }
    return false;
}
} // namespace cyxwiz::result_trace
