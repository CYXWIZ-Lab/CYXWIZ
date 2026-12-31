// Checks fixed prediction comparisons, per-pin gradient coverage, backward graph
// connections, keyboard stepping and fitted event labels in a 320 px dock.
#include "core/studio_visuals_presentation.h"
#include "core/debug_run_paths.h"
#include "core/graph_compiler.h"
#include <chrono>
#include "core/backward_history.h"
#include "gui/panels/studio_debugger_visuals.h"
#include <imgui_internal.h>
#include <cstring>
#include <iostream>
#include <limits>
using namespace cyxwiz;
namespace sv = studio_visuals;

int main() {
    int failures = 0;
    auto check = [&](bool ok, const char* message) {
        if (!ok) { std::cerr << message << '\n'; ++failures; }
    };
    sv::Output a;
    a.rows = 2; a.classes = 2; a.scores = {9.1395f, 0.f, 10.f, 0.f};
    auto b = a;
    b.scores = {17.7f, 0.f, -5.f, 0.f};
    auto pairs = sv::Compare(a, b, {0, 0}, "softmax", 2);
    check(pairs.items.size() == 2 && pairs.flips == 1 && pairs.represented == 1 &&
          pairs.items[0].Points() > .0107 && pairs.items[1].Points() < -99, "fixed item alignment");
    check(sv::Probability(.99999999999) == ">99.999999%" &&
          sv::Points(.010732) == "+0.01073 pp", "small changes");
    b.call = 1;
    check(!sv::Compare(a, b, {0, 0}, "softmax", 2).reason.empty(), "different calls");
    b.call = 0;
    check(!sv::Compare(a, b, {0, 0}, "softmax", 3).reason.empty(), "source mismatch");
    b.scores[0] = std::numeric_limits<float>::quiet_NaN();
    check(sv::Compare(a, b, {1,0,1,0}, "softmax", 2).items[0].target < 0, "invalid score");
    namespace fs = std::filesystem;
    using T = gui::NodeType;
    const auto root=fs::temp_directory_path()/("cyxwiz-heads-"+std::to_string(
        std::chrono::steady_clock::now().time_since_epoch().count()));
    {
        ScopedDebugRunRootOverrideForTesting temp(root);
        StudioRecording g;
        g.project="fixture"; g.revision=91;
        g.nodes={{1,int(T::DataLoader),"Source",{{1,9,1}}},
                 {2,int(T::Dense),"Branch",{{1,20,0},{1,21,0}}},
                 {3,int(T::CrossEntropyLoss),"First",{{0,30,0},{0,31,1}}},
                 {4,int(T::CrossEntropyLoss),"Other",{{0,40,0},{0,41,1}}}};
        g.edges={{2,20,3,30,0},{2,21,4,40,0},{1,9,3,31,1},{1,9,4,41,1}};
        TrainingRunRecord run;
        run.run_id="heads"; run.studio_graph=g.Encode();
        run.trace.evaluation_source=1;
        run.trace.evaluation_rows={12,4};
        run.trace.evaluation_parts={1,1};
        TrainingConfiguration config;
        auto& plan=config.graph_plan;
        plan.available=true;
        for (int loss:{3,4}) {
            auto& l=config.losses.emplace_back();
            l.node_id=loss; l.prediction_pin_id=loss*10; l.output_size=2;
            plan.heads.push_back({loss,loss*10,loss*10+1,-1});
        }
        for (const auto& edge:g.edges) {
            auto& e=plan.edges.emplace_back();
            e.from_node_id=edge[0]; e.from_pin_id=edge[1]; e.to_node_id=edge[2]; e.to_pin_id=edge[3];
        }
        LayerCaptureOptions opts;
        opts.samples=2; opts.selection.project=g.project; opts.selection.revision=g.revision;
        CapturedLayer layer;
        layer.node_id=2; layer.module_index=7;
        layer.ports={{true,20,"output",{}},{true,21,"output 2",{}}};
        float raw[]={0,3,2,1}, later[]={1,0,0,1};
        layer.tensors={{CapturedTensorRole::Output,"output",Tensor({2,2},raw,DataType::Float32)},
                       {CapturedTensorRole::Output,"output 2",Tensor({2,2},later,DataType::Float32)}};
        const auto heads=sv::Heads(g);
        if (heads.size()!=2) return 1;
        sv::Evaluation fixed{g.project,"",g.revision,1,{12,4},{1,1},{1,0},{2}};
        auto save=[&](int epoch) {
            LayerCapture capture(opts,{layer},0,0);
            check(sv::SaveFixedCapture(capture,run,config,run.run_id,EpochCaptureLabel(epoch),nullptr),"save scores");
        };
        auto read=[&](int epoch, size_t i) {
            auto f=sv::ReadFrame(run.run_id,epoch,&heads[i]);
            sv::Verify(f,fixed,&heads[i]);
            return f;
        };
        save(1);
        layer.tensors[1].tensor=layer.tensors[0].tensor;
        save(2);
        auto main=read(1,0), aux=read(1,1), end=read(2,1);
        auto diff=sv::CompareFrames(aux,end,fixed);
        check(diff.paired==2 && diff.flips==2 && sv::CompareFrames(main,read(2,0),fixed).flips==0,
              "two outputs of one layer use different pins");
        check(sv::Filter(diff,1).size()==2 && sv::Filter(diff,2).empty(),"filtered navigation");
        check(!sv::CompareFrames(main,aux,fixed).reason.empty(),"different pins cannot pair");
        auto reordered=end;
        std::swap(reordered.rows[0],reordered.rows[1]);
        sv::Verify(reordered,fixed,&heads[1]);
        check(!reordered.reason.empty() && sv::SameItem(reordered,0,main)==1,"match by source, never by slot");
        reordered.rows[0]=reordered.rows[1];
        check(!sv::SameItem(reordered,0,main),"ambiguous identity");
        auto partial=fixed;
        partial.labels={1,-1};
        check(sv::CompareFrames(aux,end,partial).paired==1,"missing target excluded");
        config.losses[1].target_part="other";
        save(3);
        check(!read(3,1).reason.empty() && read(3,0).reason.empty(),"unrelated target isolated");
        config.losses[1].continuous=true;
        save(4);
        check(read(4,1).rule=="value" && !read(4,1).reason.empty(),"continuous head");
        layer.invocation=1;
        save(5);
        check(!sv::CompareFrames(main,read(5,0),fixed).reason.empty(),"mismatched invocation");
        opts.selection.revision++;
        save(6);
        check(!read(6,0).reason.empty(),"mismatched recording");
        --opts.selection.revision;
        layer.ports[1].unavailable="Capture budget reached";
        save(7);
        check(read(7,1).output.scores.empty() && !read(7,0).output.scores.empty(),"partial capture");
        check(read(8,1).output.scores.empty(),"missing epoch");
        LayerCapture legacy(opts,{layer},0,0);
        check(SaveLayerCapture(legacy,run.run_id,EpochCaptureLabel(9)),"save legacy");
        auto old=read(9,0);
        check(old.legacy && !old.reason.empty() && !old.output.scores.empty(),"legacy raw only");
    }
    fs::remove_all(root);
    backward_history::Pass p;
    p.run = "run"; p.epoch = 1; p.rows.resize(16); p.rows[12] = 391;
    auto& e = p.events.emplace_back();
    e.node = 4; e.pin = 31; e.input = true; e.shape = {16,10};
    e.values.resize(128); e.values[127] = -.0616574f;
    auto q = p;
    q.epoch = 2; q.rows[12] = 150; q.events[0].values[127] = .0623053f;
    auto c = sv::Measure(p, 0, 12, &q);
    check(c.width == 10 && c.saved == 8 && c.changed && c.paired &&
          c.shared > c.peak && sv::Measure(p, 0, 13, &q).saved == 0, "partial slots and scale");
    q.events[0].call = 2;
    check(!sv::Measure(p, 0, 12, &q).paired, "wrong call");
    q.events[0] = e;
    q.events.push_back(e);
    check(!sv::Measure(p, 0, 12, &q).paired, "duplicate call");

    StudioRecording graph;
    graph.nodes = {{4,0,"Join",{{0,31,0},{0,32,0}}},{2,0,"Input",{{1,7,0}}},
                   {6,0,"Other",{{0,9,0}}},{9,0,"No return",{{0,10,0}}}};
    graph.edges = {{2,7,4,31,0},{2,7,4,32,0},{2,7,6,9,0},{2,7,9,10,0}};
    p.events.resize(4);
    p.events[1].node = 6; p.events[2].node = 2; p.events[2].pin = 7; p.events[3].node = 4;
    auto path = sv::MakePath(graph, p);
    check(path.wires.size() == 3 && path.first.at(4) == 0 && path.layout.nodes.size() == 3 &&
          path.layout.nodes[path.boxes.at(2)].x < path.layout.nodes[path.boxes.at(4)].x, "recorded nodes and order");
    for (size_t i = 0; i < path.wires.size(); ++i) {
        check(sv::Highlights(path.wires[i], p.events[2]), "fan out");
        check(sv::Highlights(path.wires[i], p.events[0]) == (i == 0), "input specificity");
    }
    graph.edges.push_back({6,7,4,31,0});
    check(sv::MakePath(graph, p).wires.size() == 2, "ambiguous link");

    // Exercise the actual timeline with keyboard navigation enabled. It must
    // retain focus across repaints and leave the gradient selection alone.
    ImGui::CreateContext();
    auto& io = ImGui::GetIO();
    io.IniFilename = nullptr;
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    io.DisplaySize = {1400, 980};
    // Keep strokes untextured so the overview's only textured quads are its digits.
    io.Fonts->Flags |= ImFontAtlasFlags_NoBakedLines;
    unsigned char* pixels = nullptr;
    int width = 0, height = 0;
    io.Fonts->GetTexDataAsRGBA32(&pixels, &width, &height);
    sv::State state;
    state.mode = 2;
    state.slot = 12;
    const auto draw = [&](float dock, bool focus = false) {
        ImGui::NewFrame();
        ImGui::SetNextWindowPos({0,0});
        ImGui::SetNextWindowSize({dock,930});
        ImGui::Begin("Sample trace");
        const auto white = ImGui::GetFontTexUvWhitePixel();
        if (focus) {
            ImGui::PushID("##traceVisual");
            ImGui::PushID(state.mode);
            ImGui::SetFocusID(ImGui::GetID("##returnPosition"), ImGui::GetCurrentWindow());
            ImGui::PopID();
            ImGui::PopID();
        }
        sv::Draw(state, {}, p.epoch, {}, graph, &p, false, false, false);
        ImGui::End();
        ImGui::Render();
        int glyphVertices = 0;
        for (const auto* window : ImGui::GetCurrentContext()->Windows) {
            if (!window->Active || !std::strstr(window->Name, "##overview")) continue;
            for (const auto& v : window->DrawList->VtxBuffer)
                if (v.uv.x != white.x || v.uv.y != white.y) ++glyphVertices;
        }
        return glyphVertices;
    };
    draw(320);
    draw(320, true);
    const auto tap = [&](ImGuiKey key) {
        io.AddKeyEvent(key, true);
        io.AddKeyEvent(key, false);
        draw(320);
        draw(320);
    };
    tap(ImGuiKey_RightArrow);
    check(state.event.index==1, "first right arrow");
    tap(ImGuiKey_RightArrow);
    check(state.event.index==2, "second right arrow");
    tap(ImGuiKey_LeftArrow);
    check(state.event.index==1 && state.slot==12, "reverse step preserves gradient slot");
    state.fit=true;
    draw(320);
    draw(1180);
    // Ten successive nodes force a shallow, wide graph. Uniform scaling
    // used to collapse the boxes below one line and drop all the numbers.
    graph.nodes.clear();
    graph.edges.clear();
    p.events.clear();
    ++p.epoch;
    for (int i=1; i<=10; ++i) {
        graph.nodes.push_back({i,0,"Layer",{{0,2*i,0},{1,2*i+1,0}}});
        if (i>1) graph.edges.push_back({i-1,2*i-1,i,2*i,0});
        p.events.emplace_back().node = i;
    }
    state.event = {};
    draw(320);
    check(draw(320) >= 11*4, "fitted 320 px overview draws event numbers 1 through 10");
    sv::State visual;
    TrainingRunRecord record;
    record.run_id=visual.bound_run="paired";
    visual.heads={{13,2,7,1,3,1,4,"Main loss"},{14,5,8,6,7,1,4,"Auxiliary loss"}};
    for (size_t i=0; i<2; ++i) {
        auto ptr=std::make_shared<sv::PairRead>();
        ptr->first=1; ptr->last=2; ptr->ready=true;
        ptr->loss=visual.heads[i].loss;
        ptr->run=record.run_id;
        ptr->early.output=ptr->late.output=a;
        ptr->early.rule=ptr->late.rule="softmax";
        ptr->late.output.scores={17.7f,0.f,-5.f,0.f};
        ptr->result=sv::Compare(a,ptr->late.output,{0,0},"softmax",2);
        (i==0?visual.predictions:visual.sibling)=std::move(ptr);
    }
    float previous_width=0;
    const auto show=[&](float dock) {
        ImGui::NewFrame();
        ImGui::SetNextWindowPos({0,0});
        ImGui::SetNextWindowSize({dock,965});
        ImGui::Begin("Changes");
        sv::Draw(visual,record,2,{{"one",1,1},{"two",2,1}},graph,nullptr,false,false,false);
        ImGui::End();
        ImGui::Render();
        const auto* window=ImGui::FindWindowByName("Changes");
        // ImGui computes ScrollMax at Begin using the previous frame's content.
        // Check today's actual extent even on the first frame of a resize.
        check(window->DC.CursorMaxPos.x<=window->WorkRect.Max.x+1,"live prediction content width");
        if (previous_width==dock) check(window->ScrollMax.x==0,"settled prediction dock width");
        previous_width=dock;
    };
    visual.filter=1;
    show(320); show(320);
    check(visual.item==1,"only changed item in narrow inspector");
    show(1060); show(1060);
    show(320); show(320);
    visual.predictions->late.output={};
    visual.predictions->result.reason=visual.predictions->late.reason="Not retained";
    show(320); show(320);
    ImGui::DestroyContext();
    std::cout << failures << " visual study failures\n";
    return failures ? 1 : 0;
}
