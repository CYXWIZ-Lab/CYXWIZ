// Checks fixed prediction comparisons, per-pin gradient coverage, backward graph
// connections, keyboard stepping and fitted event labels in a 320 px dock.
#include "core/studio_visuals_presentation.h"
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
    ImGui::DestroyContext();
    std::cout << failures << " visual study failures\n";
    return failures ? 1 : 0;
}
