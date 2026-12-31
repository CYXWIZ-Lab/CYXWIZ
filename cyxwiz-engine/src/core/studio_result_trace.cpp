#include "studio_result_trace.h"
#include "backward_history.h"
#include "graph_model.h"
#include "layer_capture.h"
#include "sample_trace_presentation.h"
#include <algorithm>
#include <cmath>
#include <set>
#include <tuple>

namespace cyxwiz::result_trace {
namespace bh = backward_history;
namespace {
std::string Operation(int type) {
    using T = gui::NodeType;
    switch (static_cast<T>(type)) {
    case T::ReLU: return "ReLU";
    case T::Tanh: return "Tanh";
    case T::Dropout: return "Dropout";
    case T::Add: return "Add";
    case T::Dense: return "Dense";
    default: return {};
    }
}

// Reuse a side lane only when the new edge starts below the previous endpoint.
void RouteLongLinks(Trace& t) {
    std::map<int,DebuggerGraphNodeBox> boxes;
    std::map<float,int> columns;
    for (const auto& box:t.layout.nodes) {
        boxes.emplace(box.id,box);
        ++columns[box.x];
    }
    std::vector<Wire*> links;
    for (auto& wire:t.wires)
        if (boxes.at(wire.edge[2]).x > boxes.at(wire.edge[0]).x+1) links.push_back(&wire);
    std::stable_sort(links.begin(),links.end(),[&](auto a,auto b) {
        return boxes.at(a->edge[0]).x < boxes.at(b->edge[0]).x;
    });
    std::vector<float> left,right;
    for (auto* wire:links) {
        const auto& start=boxes.at(wire->edge[0]);
        const float offset=start.y*2+1-columns.at(start.x);
        const bool useLeft=offset<0 || (offset==0 && left.size()<right.size());
        auto& ends=useLeft?left:right;
        const auto free=std::find_if(ends.begin(),ends.end(),[&](float end){return end<start.x;});
        const int slot=int(free-ends.begin());
        if (free==ends.end()) ends.emplace_back();
        ends[slot]=boxes.at(wire->edge[2]).x;
        wire->lane=useLeft?-(slot+1):slot+1;
        t.lanes=std::max(t.lanes,slot+1);
    }
}

void Connect(Trace& t, const StudioRecording& graph, const bh::Pass* pass) {
    using Key = std::tuple<int, int, bool>;
    std::map<Key, size_t> ports;
    std::set<Key> directed;
    std::map<std::pair<int,int>, int> arrivals;
    std::vector<DebuggerGraphNodeInput> nodes;
    std::vector<DebuggerGraphLinkInput> links;
    std::set<int> ids;
    for (const auto& n : graph.nodes) {
        if (!ids.insert(n.id).second) { t.reason="Duplicate node identity in this recording."; return; }
        nodes.push_back({n.id,n.name});
        for (auto pin : n.pins)
            if (!directed.emplace(n.id,pin[1],pin[0]==0).second) {
                t.reason="Duplicate pin identity in this recording."; return;
            }
    }
    for (size_t i=0; i<t.ports.size(); ++i) {
        const auto& p=t.ports[i];
        if (p.pin<0) continue;
        auto [it,unique]=ports.emplace(Key{p.node,p.pin,p.input},i);
        if (!unique) it->second=none;
    }
    for (const auto& w:graph.edges) ++arrivals[{w[2],w[3]}];
    for (const auto& w:graph.edges) {
        const Key src{w[0],w[1],false}, dst{w[2],w[3],true};
        if (!ids.contains(w[0]) || !ids.contains(w[2])) continue;
        links.push_back({w[0],w[2]});
        auto& link=t.wires.emplace_back();
        link.edge=w;
        auto a=ports.find(src), b=ports.find(dst);
        if (a!=ports.end()) link.output=a->second;
        if (b!=ports.end()) link.input=b->second;
        if (!directed.contains(src) || !directed.contains(dst)) link.reason="Unverified pin";
        else if (arrivals[{w[2],w[3]}]!=1) link.reason="Ambiguous connection";
        else if ((a!=ports.end() && link.output==none) || (b!=ports.end() && link.input==none))
            link.reason="Ambiguous call";
        else if (link.output==none || link.input==none) link.reason="Wiring only";
        else {
            const auto& x=t.ports[link.output];
            const auto& y=t.ports[link.input];
            if (!x.saved || !y.saved) link.reason="No recorded values";
            else if (x.shape!=y.shape) link.reason="Different shapes";
            else if (pass) {
                const auto& e=pass->events[y.event];
                if (pass->truncated) link.reason="Incomplete pass";
                else if (e.source!=x.node || e.output!=x.pin || y.event>=x.event)
                    link.reason="Unverified backward order";
            } else if (x.layer>=y.layer) link.reason="Unverified call order";
        }
    }
    t.layout=LayoutDebuggerGraph(nodes,links,1.f,1.f,0.f,0.f);
    RouteLongLinks(t);
    if (nodes.empty()) t.reason="No saved graph. Only captured values can be inspected.";
}

std::optional<size_t> Local(const Trace& t, const bh::Pass* pass, Point at, size_t to) {
    if (at.port>=t.ports.size() || to>=t.ports.size()) return {};
    const auto& a=t.ports[at.port];
    const auto& b=t.ports[to];
    if (at.element>=a.saved || a.node!=at.node || a.node!=b.node || a.call!=b.call) return {};
    if (at.port==to) return at.element;
    if (a.input==b.input || !b.width || a.op!=b.op) return {};
    if (t.backward) {
        if (!pass || pass->truncated || a.event>=pass->events.size() || b.event>=pass->events.size()) return {};
        if ((a.input?a.event:b.event)<=(a.input?b.event:a.event)) return {};
        auto mapped=bh::MapIndex(*pass,a.event,b.event,t.slot*a.width+at.element);
        if (!mapped || *mapped/b.width!=t.slot) return {};
        return *mapped%b.width;
    }
    if (a.layer==b.layer && a.shape==b.shape &&
        (a.op=="ReLU" || a.op=="Tanh" || a.op=="Dropout" || a.op=="Add")) return at.element;
    return {};
}
} // namespace

Trace Training(const StudioRecording& graph, const bh::Pass& pass, size_t slot, size_t event, size_t element) {
    Trace t;
    t.backward=true;
    t.slot=slot;
    if (slot>=pass.rows.size() || event>=pass.events.size()) {
        t.reason="This slot or event is outside the saved batch."; return t;
    }
    for (size_t i=0;i<pass.events.size();++i) {
        const auto& e=pass.events[i];
        auto& p=t.ports.emplace_back();
        p.node=e.node; p.name=e.name; p.op=e.op; p.input=e.input; p.pin=e.pin;
        p.call=e.call; p.event=i; p.shape=e.shape;
        auto row=sample_trace::Gradient(e.values,e.shape,pass.rows.size(),slot);
        if (e.Structural()) p.reason=e.note;
        else if (!row.width || row.width*pass.rows.size()!=e.count) p.reason="Unknown sample layout";
        else {
            p.width=row.width;
            p.saved=row.values.size();
            if (!p.saved) p.reason="No values retained for this slot";
        }
    }
    t.start={event,element,t.ports[event].node};
    Connect(t,graph,&pass);
    return t;
}

Trace Fixed(const StudioRecording& graph, const LayerCapture& capture, size_t rows, size_t item, size_t element,
            size_t layer, int pin) {
    Trace t;
    t.slot=item;
    const auto& layers=capture.Layers();
    if (item>=rows || layers.empty()) { t.reason="No matching fixed item."; return t; }
    if (layer==none) layer=layers.size()-1;
    if (layer>=layers.size()) { t.reason="The selected output is missing."; return t; }
    const auto* final=layers[layer].Find(CapturedTensorRole::Output);
    for (size_t i=0;i<layers.size();++i) {
        const auto& l=layers[i];
        const auto* node=graph.Find(l.node_id);
        for (const auto& port:l.ports) {
            auto& p=t.ports.emplace_back();
            p.node=l.node_id; p.pin=port.pin_id; p.call=l.invocation+1;
            p.name=l.node_name; p.input=!port.output; p.layer=i;
            if (node) p.op=Operation(node->type);
            const auto role=p.input?CapturedTensorRole::Input:CapturedTensorRole::Output;
            const auto* value=l.Find(role,port.tensor_name);
            if (!port.unavailable.empty() || !value || port.tensor_name.empty()) {
                p.reason=port.unavailable.empty()?"No saved tensor":port.unavailable; continue;
            }
            p.tensor=static_cast<size_t>(value-l.tensors.data());
            p.shape=value->tensor.Shape();
            const size_t batch=p.shape.size()==4?p.shape.back():p.shape.size()>1?p.shape.front():0;
            if (batch==rows) p.saved=p.width=value->tensor.NumElements()/rows;
            else p.reason="Unknown sample layout";
            if (i==layer && port.output && (pin>=0 ? port.pin_id==pin : value==final))
                t.start={t.ports.size()-1,element,p.node};
        }
    }
    if (t.start.port==none) {
        t.start.node=layers[layer].node_id;
        t.reason="Trace stops at the scores. This recording has no directed output for the result.";
    }
    const auto& selection=capture.Options().selection;
    if (selection.project.empty() || !selection.revision || selection.project!=graph.project ||
        selection.revision!=graph.revision) {
        t.reason="Capture and graph identity could not be matched. Only recorded values are available.";
        return t;
    }
    Connect(t,graph,nullptr);
    return t;
}

std::vector<Step> Steps(const Trace& t,const bh::Pass* pass,Point at) {
    std::vector<Step> result;
    for (size_t i=0;i<t.wires.size();++i) {
        const auto& w=t.wires[i];
        const bool up=w.edge[2]==at.node;
        if (!up && w.edge[0]!=at.node) continue;
        const size_t local=up?w.input:w.output,remote=up?w.output:w.input;
        Step step{i,up,{remote,0,up?w.edge[0]:w.edge[2]},w.reason};
        if (step.reason.empty()) {
            auto k=Local(t,pass,at,local);
            if (!k) step.reason="Select the local pin";
            else if (*k>=t.ports[local].saved || *k>=t.ports[remote].saved) step.reason="Index not saved";
            else step.target.element=*k;
        }
        result.push_back(std::move(step));
    }
    return result;
}

std::vector<bool> Path(const Trace& t,const bh::Pass* pass,Point at) {
    auto queue=Steps(t,pass,at);
    std::vector<bool> marked(t.wires.size());
    std::set<std::tuple<size_t,size_t,bool>> visited;
    while (!queue.empty() && visited.size()<=4096) {
        auto step=std::move(queue.back()); queue.pop_back();
        if (!step.reason.empty()) continue;
        marked[step.wire]=true;
        if (!visited.emplace(step.target.port,step.target.element,step.previous).second) continue;
        for (auto& next:Steps(t,pass,step.target))
            if (next.previous==step.previous && next.reason.empty()) queue.push_back(std::move(next));
    }
    return marked;
}

std::optional<Observation> Observe(const Trace& t,const bh::Pass* pass,Point at,const Read& read) {
    if (at.port>=t.ports.size()) return {};
    const auto& a=t.ports[at.port];
    if (a.input!=t.backward || at.element>=a.saved) return {};
    const auto value=read(at);
    if (!value || std::isfinite(*value)) return {};
    Observation r;
    r.output=at;
    bool gap=false;
    for (size_t i=0;i<t.ports.size();++i) {
        const auto& b=t.ports[i];
        if (a.node!=b.node || a.call!=b.call || a.input==b.input || a.layer!=b.layer) continue;
        const auto k=Local(t,pass,at,i);
        if (!k || *k>=b.saved) { gap=true; continue; }
        const Point point{i,*k,b.node};
        auto v=read(point);
        if (!v) { gap=true; continue; }
        r.inputs.emplace_back(point,*v);
        if (!std::isfinite(*v)) r.upstream=true;
    }
    // A missing input port may have been omitted altogether by the recorder.
    // A lone finite term cannot establish the first failure of a merge.
    if (!t.backward) {
        if (a.op=="Add" && r.inputs.size()<2) gap=true;
        for (const auto& w:t.wires) if (w.edge[2]==a.node &&
            std::none_of(r.inputs.begin(),r.inputs.end(),[&](const auto& input) {
                return t.ports[input.first.port].pin==w.edge[3];
            })) gap=true;
    }
    r.complete=!gap && !r.inputs.empty();
    return r;
}
} // namespace cyxwiz::result_trace
