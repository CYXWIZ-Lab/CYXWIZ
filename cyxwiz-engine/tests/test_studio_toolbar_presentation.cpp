// The Studio window's words, rules and folding (core/studio_toolbar_presentation).
#include "../src/core/studio_toolbar_presentation.h"
#include "../src/core/studio_inspector_presentation.h"
#include "../src/core/studio_canvas_layout.h"
#include "../src/core/studio_model_presentation.h"
#include "../src/core/studio_architecture_presentation.h"
#include "../src/gui/studio_geometry.h"
#include "../src/gui/node_editor.h"
#include "../src/gui/studio_canvas_cards.h"
#include <imgui_internal.h>
#include <filesystem>

#include <cmath>
#include <cstdlib>
#include <initializer_list>
#include <iostream>
#include <string>

namespace {

int g_checks = 0;

void Check(bool condition, const std::string& message) {
    ++g_checks;
    if (!condition) {
        std::cerr << "FAIL: " << message << "\n";
        std::exit(1);
    }
}

bool Has(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

// Use the shipped fonts and the engine's actual glyph ranges. A nonempty
// string alone would miss private codepoints rendered with the wrong font.
void CheckCanvasCatalog() {
    namespace canvas = cyxwiz::studio_canvas;
    using namespace gui;
    const auto fonts = std::filesystem::path(__FILE__).parent_path().parent_path() / "resources" / "fonts";
    int draws = 0;
    for (int p = 0; p <= static_cast<int>(IconPack::Phosphor); ++p) {
        const auto pack = static_cast<IconPack>(p);
        const auto ranges = NodeIconGlyphRanges(pack);
        const auto file = fonts / (pack == IconPack::FontAwesome ? "fa-solid-900.ttf" : NodeIconFontFile(pack));
        Check(std::filesystem::is_regular_file(file), "Missing node font " + file.string());
        ImGui::CreateContext();
        auto& io = ImGui::GetIO();
        io.IniFilename = nullptr;
        io.DisplaySize = {640, 480};
        io.Fonts->AddFontDefault();
        auto* icons = io.Fonts->AddFontFromFileTTF(file.string().c_str(), 16.f, nullptr, ranges.data());
        Check(icons && io.Fonts->Build(), "Build node font atlas");
        for (int i = 0; i < static_cast<int>(NodeType::Unknown); ++i) {
            MLNode node{};
            node.id = i + 1;
            node.type = static_cast<NodeType>(i);
            node.name = "Long multi-byte node name \xCE\x94";
            node.inputs.resize(i % 4);
            node.outputs.resize(i % 7);
            const auto* glyph = NodeIconFor(pack, node.type);
            unsigned int codepoint = 0;
            ImTextCharFromUtf8(&codepoint, glyph, nullptr);
            Check(codepoint && icons->FindGlyphNoFallback(static_cast<ImWchar>(codepoint)),
                  file.filename().string() + " missing glyph for type " + std::to_string(i));
            ImGui::NewFrame();
            auto* draw = ImGui::GetForegroundDrawList();
            for (float zoom : {.60f, .65f, .95f}) {
                const auto level = canvas::AtZoom(zoom);
                const auto box = canvas::Card(0, 0, zoom, level);
                const auto footer = canvas::FooterHeight(box, level);
                const auto before = draw->VtxBuffer.Size;
                studio_cards::Draw(*draw, node, {50, 50}, {50 + box.width, 50 + box.height - footer},
                                   zoom, level, IM_COL32(70, 150, 210, 255), icons, glyph, false, true, 0, {}, footer);
                Check(draw->VtxBuffer.Size > before, "Card produced draw geometry");
                ++draws;
                if (i == 0 && level == canvas::Detail::Overview) {
                    const int start = draw->VtxBuffer.Size;
                    studio_cards::Draw(*draw, node, {50, 50}, {85, 75}, .2f, level,
                                       IM_COL32(70, 150, 210, 255), icons, glyph, true, true, 0, {}, 16, false);
                    for (int v = start; v < draw->VtxBuffer.Size; ++v)
                        Check(draw->VtxBuffer[v].pos.y >= 45.f, "Grouped selection covers the row above");
                }
            }
            ImGui::Render();
        }
        ImGui::DestroyContext();
    }
    std::cout << "Canvas catalog: " << draws << " card draws across six icon packs\n";
}

}  // namespace

int main() {
    CheckCanvasCatalog();
    {
        using namespace gui::studio;
        for (const float width : {320.f, 365.f, 1280.f, 1920.f}) {
            const Rect dock{0, 0, width, 410};
            const float mw = MinimapWidth(width);
            for (float x : {10.f, width - mw - 10}) for (float y : {10.f, 318.f}) {
                const Rect map{x, y, x + mw, y + 82};
                const auto search = SearchBox(dock, map, 28);
                const auto area = GraphArea(dock, map, search, 2200, 3400);
                const float w = area.right - area.left, h = area.bottom - area.top;
                const float z = std::min(w / 2200.f, h / 3400.f);
                const float cx = area.left + w * .5f, cy = area.top + h * .5f;
                Check(z > 0 && area.top >= search.bottom, "Fit clears Search");
                Check(cx + 1100*z <= map.left || cx - 1100*z >= map.right ||
                      cy + 1700*z <= map.top || cy - 1700*z >= map.bottom,
                      "Fitted six-group graph avoids every minimap corner");
            }
            const auto no_map = GraphArea(dock, {}, SearchBox(dock, {}, 28), 2200, 3400);
            Check(no_map.left == 0 && no_map.right == width && no_map.bottom == dock.bottom,
                  "Hidden minimap releases the fitted space");
        }
        const Rect short_canvas{231, 174, 950, 353};
        for (const float x : {241.f, 760.f}) {
            for (const float y : {184.f, 287.f}) {
                const Rect map{x, y, x + 180, y + 56};
                const auto search = SearchBox(short_canvas, map, 28);
                const auto start = StartOverlay(short_canvas, map, search, 512, 104);
                Check(start.right - start.left == 512 && start.top > search.bottom &&
                      start.bottom < short_canvas.bottom && start.left >= short_canvas.left &&
                      start.right <= short_canvas.right, "Keep all start actions inside the short canvas");
                Check(start.right < map.left || start.left > map.right ||
                      start.bottom < map.top || start.top > map.bottom, "Avoid all four minimap corners");
            }
        }
        const auto centered = StartOverlay(short_canvas, {}, SearchBox(short_canvas, {}, 28), 512, 104);
        Check(centered.left + centered.right == 1181, "Center the start actions when the map is hidden");
        Check(StartOverlay(short_canvas, {}, {}, 800, 104).right == 0, "Never draw a clipped start action");
        const Rect graph{204, 166, 1474, 591};
        float x = 840, y = 581;
        Check(FitWireLabel(x, y, 80, 20, graph) && x == 840 && y + 20 == 585,
              "Bottom wire label clears the footer at full detail");
        y = 400;
        Check(FitWireLabel(x, y, 80, 20, graph) && x == 840 && y == 400,
              "Interior wire label stays on the curve");
        x = 200;
        y = 160;
        Check(FitWireLabel(x, y, 80, 20, graph) && x == 250 && y == 172,
              "Top and left edges use the same safe inset");
        x = 1470;
        y = 590;
        Check(FitWireLabel(x, y, 80, 20, graph), "Label fits near bottom right");
        AvoidMinimap(x, y, 80, 20, 491, graph, {1284, 496, 1464, 581});
        Check(y + 20 <= 491 && y >= graph.top, "Keep the adjusted label clear of the minimap");
        Check(FitWireLabel(x, y, 80, 20, {10, 30, 90, 50}) && x == 50 && y == 30,
              "Exact-size dock needs no padding");
        Check(!FitWireLabel(x, y, 80, 20, {10, 30, 89, 50}) &&
              !FitWireLabel(x, y, 80, 20, {10, 30, 90, 49}), "Never draw a partial label");
    }
    namespace inspector = cyxwiz::studio_inspector;
    {
        gui::MLNode first{};
        first.id = 1;
        first.type = gui::NodeType::Dense;
        first.name = "Dense";
        first.category = gui::NodeCategory::Layers;
        auto second = first;
        second.id = 10;
        auto activation = first;
        activation.id = 6;
        activation.name = "ReLU";
        activation.type = gui::NodeType::ReLU;
        activation.category = gui::NodeCategory::Activation;
        const std::vector<gui::MLNode> nodes{first, activation, second};
        const auto label = inspector::InstanceName(nodes, second);
        Check(label == "Dense 2" && inspector::InstanceName(nodes, activation) == "ReLU 1",
              "Number repeated layer types independently");
        Check(inspector::Matches("dEnSe 2", second, label) && inspector::Matches("#10", second, label) &&
              !inspector::Matches("#1", second, label), "Outline search supports exact instance IDs");
        Check(inspector::Stage(second) == inspector::Group::Network, "Group layers in Network");
        second.name = "Classifier";
        Check(inspector::InstanceName(nodes, second) == "Classifier", "Preserve custom node labels");
        second.type = gui::NodeType::DataLoader;
        second.name = "DataLoader";
        Check(inspector::Stage(second) == inspector::Group::Pipeline &&
              inspector::DisplayName(second, 0) == "Loader", "Group loader in Data pipeline");
        second.type = gui::NodeType::Output;
        Check(inspector::Stage(second) == inspector::Group::Training, "Output belongs with training");
        second.type = gui::NodeType::Dense;
        second.category = gui::NodeCategory::Workflow;
        Check(inspector::Stage(second) == inspector::Group::Other, "Keep uncategorized nodes visible");
        Check(!inspector::FoldCanvasTools(290, 200, 24, 6) &&
               inspector::FoldCanvasTools(289, 200, 24, 6) &&
               inspector::FoldCanvasTools(290, 200, 25, 6),
              "Keep both panel toggles and fold zoom and minimap only when needed");
    }
    namespace model = cyxwiz::studio_model;
    Check(model::InputWidth({}, 1) == 0, "An unresolved shape must not become one feature");
    Check(model::InputWidth({1}, 1) == 1, "A scalar feature remains visible");
    Check(model::InputWidth({8, 32}, 32) == 32, "Keep the compiled per-token width");
    {
        using G = model::Glyph;
        using T = gui::NodeType;
        model::Stage block{17,G::Transformer,"custom",{},0,T::CyxTransformerDecoder};
        block.params = {{"d_model","96"},{"num_heads","6"},{"dim_feedforward","384"},
                        {"repeat","3"},{"step_signal","step_embedding"}};
        model::ExplainBlock(block);
        auto has = [&](const std::string& name,const std::string& detail="") {
            if (!block.inside) return false;
            for (const auto& s : block.inside->stages)
                if (s.name == name && (detail.empty() || s.shape == detail)) return true;
            return false;
        };
        Check(has("Causal mask") && has("Query","6 x 16") && has("Step signal"), "Cyx decoder uses actual configuration");
        Check(!model::Contains(block,0), "Conceptual operation is never a Studio target");
        block = {17,G::Transformer,"custom",{},0,T::MultiHeadAttention};
        block.params = {{"embed_dim","96"},{"num_heads","6"}};
        model::ExplainBlock(block);
        Check(has("Query","6 x 16") && !has("Causal mask") && !has("Add"), "Standalone attention excludes decoder operations");
        block.params["causal"] = "true";
        model::ExplainBlock(block);
        Check(has("Causal mask"), "Attention reads causal flag");
        block.params["position_encoding"]="rope";
        block.params["qk_norm"]="true";
        model::ExplainBlock(block);
        Check(has("Normalize K") && has("Rotate Q") && has("Causal mask"), "Cyx Attention preset options");
        block.params["num_heads"]="5";
        model::ExplainBlock(block);
        Check(!block.inside && !block.help.empty(),"Invalid head count clears previous explanation");
        block = {17,G::Transformer,"custom",{},0,T::TransformerDecoder};
        model::ExplainBlock(block);
        Check(block.inside && block.inside->second_row>0 &&
              block.inside->second_row < static_cast<int>(block.inside->stages.size()) &&
              has("Add","residual") && has("Dropout"),"Draw decoder feed-forward path after the attention residual");
        block = {17,G::Transformer,"custom",{},0,T::LSTM};
        model::ExplainBlock(block);
        Check(has("Previous c") && has("Output gate") && has("Retain"), "LSTM state paths");
        for (auto type : {T::RNN,T::GRU,T::TransformerEncoder,T::SqueezeExcitation}) {
            block = {17,G::Transformer,"custom",{},0,type};
            model::ExplainBlock(block);
            Check(has("Output") && !has("Causal mask"), "Noncausal block explanation");
            auto slots = model::PlaceStages(*block.inside);
            for (auto e : block.inside->edges) Check(slots[e.from].rank < slots[e.to].rank, "Forward routes");
        }
        model::Stage conv{50,G::Convolution,"renamed",{},64,T::Conv2D};
        model::Stage act{23,G::Activation,"activation",{},0,T::ReLU};
        model::Stage pool{42,G::Pooling,"down"}, up{64,G::Convolution,"up"};
        pool.step=1; up.step=-1;
        model::Stage head{12,G::Convolution,"output",{},2,T::Conv2D};
        auto d=model::Arrange({head,up,pool,act,conv,{8,G::Operation,"merge"}},
            {{50,23},{23,42},{42,64},{64,8},{23,8},{8,12}},false);
        auto grouped=model::GroupFeatures(d);
        Check(grouped.stages.size()==5 && grouped.edges.size()==5 && model::Contains(grouped.stages.front(),23),
              "Follow graph endpoints across visual groups");
        auto slots=model::PlaceStages(grouped);
        Check(slots[1].y>slots[0].y && slots[3].y==slots[0].y, "Scale changes drive the diagram");
        for (auto slot:model::PlaceStages(grouped,true)) Check(slot.y==0,"Linear remains flat");
    }
    const std::vector<model::Layer> dense{{1,64}, {5,128}, {7,64}, {9,10}};
    const auto start = model::Project(dense, .53f, .29f);
    Check(start.offsets == std::vector<std::size_t>{0,64,192,256,266}, "Digits projection preserves layer widths");
    const auto moved = model::Project(dense, -.8f, 1.35f);
    Check(start.points.front().x != moved.points.front().x, "Orbit changes the projection");
    for (std::size_t i = 0; i < moved.points.size(); ++i) {
        const auto& dot = moved.points[i];
        Check(dot.layer == start.points[i].layer && std::abs(dot.x) <= moved.extent_x &&
              std::abs(dot.y) <= moved.extent_y && std::isfinite(dot.depth), "Orbit retains layer and extents");
    }
    Check(model::Project({}, 0, 0).points.empty(), "Empty model");
    {
        using G = model::Glyph;
        // Intentionally out of order, repeated labels and a folded preprocessing route.
        const std::vector<model::Stage> stages{
            {77, G::Dense, "Dense", "10"}, {31, G::Activation, "ReLU", "128"},
            {94, G::Input, "Data", "64"}, {12, G::Dense, "Dense", "128"}};
        const std::vector<model::Edge> graph{{94, 11}, {11, 12}, {12, 31}, {31, 77}};
        const auto all = model::Arrange(stages, graph, false);
        Check(all.stages.size() == 4 && all.stages[0].id == 94 && all.stages[1].id == 12 &&
              all.stages[2].id == 31 && all.stages[3].id == 77, "Actual routes order repeated layer names");
        const auto filtered = model::Arrange(stages, graph, true);
        Check(filtered.stages.size() == 3 && filtered.stages[2].id == 77 && filtered.edges.size() == 2 &&
              filtered.edges.front().folded && filtered.edges.back().folded, "Filter retains exact endpoints");
        const auto branched = model::Arrange(stages, {{94,12},{94,31},{12,77},{31,77}}, false);
        Check(branched.edges.size() == 4 && std::none_of(branched.edges.begin(), branched.edges.end(),
            [&](auto e) { return branched.stages[e.from].id == 12 && branched.stages[e.to].id == 31; }),
            "A branch is never joined to its sibling by display order");
        const auto skip = model::Arrange(stages, {{94,12},{12,31},{31,77},{12,77}}, false);
        Check(std::any_of(skip.edges.begin(), skip.edges.end(),
            [](auto e) { return e.from == 1 && e.to == 3; }), "Residual bypass stays visible");
        const auto cycle = model::Arrange(stages, {{94,11},{11,13},{13,11},{13,12}}, false);
        Check(cycle.edges.size() == 1 && cycle.edges.front().folded, "Hidden cycle terminates");
        Check(model::Arrange({}, {}, false).stages.empty(), "Empty model remains empty");
        Check(model::SectionStart(78, 77, 16) == 62 && model::SectionStart(78, 39, 16) == 31 &&
              model::SectionStart(4, 0, 16) == 0, "Bounded orbit section follows the selected layer");
    }
    Check(model::Project({{2,0}, {3,100000000}}, 0, 0).points.size() == 144, "Bound large layer samples");
    using namespace cyxwiz::studio_toolbar;
    namespace canvas = cyxwiz::studio_canvas;
    using canvas::Detail;
    Check(canvas::Thresholds{} == canvas::Thresholds{65, 95}, "Default thresholds");
    for (const auto pair : {canvas::Thresholds{}, canvas::Thresholds{55, 85}, canvas::Thresholds{70, 105},
                            canvas::Thresholds{150, 200}, canvas::Thresholds{55, 65}}) {
        Check(pair.Valid(), "Valid preference pair");
        for (int offset : {-1, 0, 1, 0, -1}) {
            Check(canvas::AtZoom((pair.preview + offset) / 100.f, pair) ==
                      (offset < 0 ? Detail::Overview : Detail::Preview), "Enter and leave preview");
            Check(canvas::AtZoom((pair.full + offset) / 100.f, pair) ==
                      (offset < 0 ? Detail::Preview : Detail::Full), "Enter and leave full detail");
        }
    }
    Check(canvas::AtZoom(.6499f) == Detail::Overview && canvas::AtZoom(.9499f) == Detail::Preview,
          "Do not round a fractional zoom up to the threshold");
    float wheel = 1.95f;
    for (int i = 0; i < 10; ++i) wheel -= .1f;
    Check(canvas::AtZoom(wheel) == Detail::Full, "Repeated steps reach the full boundary");
    Check(!canvas::Thresholds{54, 95}.Valid() && !canvas::Thresholds{151, 170}.Valid() &&
          !canvas::Thresholds{65, 74}.Valid() && !canvas::Thresholds{90, 85}.Valid() &&
          !canvas::Thresholds{65, 201}.Valid(), "Reject invalid ranges and gaps");
    const int origins[] = {0, 260, 520, 780, 1040, 1240, 1420, 1620, 1800, 2000, 2200, 2400};
    for (int step = 8; step <= 200; ++step) {
        const float z = step / 100.f;
        const auto level = canvas::AtZoom(z);
        std::vector<canvas::Box> boxes;
        for (int x : origins) boxes.push_back(canvas::Card(x * z, x >= 2000 ? 60 * z : 0.f, z, level));
        canvas::FitCards(boxes, z);
        Check(canvas::CompactActions(boxes, level) == (z < .65f), "Digits switches all controls together");
        for (const auto& b : boxes) {
            Check(canvas::FooterHeight(b, level) <= b.height * .45f, "Leave the body draggable");
        }
        for (size_t i = 1; i < boxes.size(); ++i) {
            const auto& a = boxes[i-1];
            const auto& b = boxes[i];
            Check(b.Left() - a.Left() - a.width > 3.f, "Digits graph leaves visible port gaps");
            Check(std::abs(b.cx - (origins[i] + 32) * z) < .001f, "Preserve saved centers");
        }
    }
    Check(canvas::RestoredPan(-42, 800, 800) == -42, "Back preserves pan at the same size");
    const float smaller = canvas::RestoredPan(70, 900, 300);
    Check(150 - smaller == 450 - 70, "Back after a shrink preserves the grid center");
    Check(canvas::RestoredPan(smaller, 300, 900) == 70, "Restoring the old size recovers the pan");
    const float small_fit = canvas::FitZoom(420, 220, 2580, 215);
    Check(small_fit < .25f && small_fit * 2580 < 420, "Fit shows the entire graph in a small dock");
    std::vector<canvas::Box> vertical{canvas::Card(0, 150, 1, Detail::Full), canvas::Card(0, 0, 1, Detail::Full),
                                    {265, 32, 300, 150, true}};
    canvas::FitCards(vertical, 1);
    Check(vertical[0].Top() > vertical[1].Top() + vertical[1].height, "Vertical neighbors");
    Check(vertical[2].width == 300 && vertical[1].Left() + vertical[1].width < vertical[2].Left(),
          "Task body and named pin bounds are fixed");
    std::vector<canvas::Box> tight{canvas::Card(0, 0, 1, Detail::Full), canvas::Card(48, 0, 1, Detail::Full), canvas::Card(0, 52, 1, Detail::Full)};
    canvas::FitCards(tight, 1);
    Check(canvas::CompactActions(tight, Detail::Full), "Tight cards trigger the shared compact fallback");
    Check(canvas::FooterHeight({0, 0, 60, 40, true}, Detail::Overview) == 22, "Fixed task rows retain their height");
    const auto corner = gui::studio::PanelOverlay({250,110,1420,610}, {1020,185,1300,510},
                                                 {1234,515,1415,603}, {{660,185,930,510}},
                                                 246, 54, {1164,122,1414,150});
    Check(corner.right <= 1160 && corner.right > 1020, "Keep a 200% tooltip near its card beside Search");
    const auto tooltip = gui::studio::PanelOverlay({0,0,640,400}, {390,150,510,270}, {}, {},
                                                  180, 60, {380,0,630,90});
    Check(tooltip.top > 90 || tooltip.right < 380, "The tooltip leaves the node search field visible");
    const auto overlay = gui::studio::PanelOverlay({0,0,640,400}, {250,150,350,210}, {200,230,400,360},
                                                  {{215,30,390,120}}, 180, 78);
    Check(overlay.left >= 0 && overlay.right <= 640 && overlay.top >= 0 && overlay.bottom <= 400 &&
          (overlay.right < 200 || overlay.left > 400 || (overlay.top > 120 && overlay.bottom < 230)),
          "Panel overlay avoids metric above, minimap below and canvas edges");
    Check(tight[0].Left() + tight[0].width < tight[1].Left() &&
          tight[0].Top() + tight[0].height < tight[2].Top(), "Tight rows and columns compact further");
    const std::string dot = " \xC2\xB7 ";

    // Compile: the live compile's latest result.
    CompileInputs c;
    c.nodes = 11;
    c.state = CompileState::Compiled;
    auto chip = CompileChip(c);
    Check(chip.label == "Ready" && chip.headline == "Ready to train" && chip.tone == Tone::Ok, "a clean compile is Ready");
    c.warnings = 2;
    Check(CompileChip(c).headline == "Ready to train, 2 warnings" && CompileChip(c).tone == Tone::Ok,
          "warnings stay Ready and are named");
    c.errors = 2;
    chip = CompileChip(c);
    Check(chip.label == "2 errors" && chip.headline == "Not ready to train: 2 errors" && chip.tone == Tone::Error,
          "errors are counted");
    c.errors = 1;
    Check(CompileChip(c).label == "1 error", "one error is singular");
    c.stale = true;
    Check(CompileChip(c).label == "Checking..." && CompileChip(c).tone == Tone::Busy,
          "an edit since the last compile is Checking");
    c = {};
    Check(CompileChip(c).label == "Empty", "an empty canvas is Empty, not Checking");
    c.nodes = 3;
    c.state = CompileState::Failed;
    Check(CompileChip(c).tone == Tone::Error && CompileChip(c).label == "Failed", "a compile that threw is Failed");
    c.errors = 3;
    Check(CompileChip(c).label == "3 errors", "an invalid graph counts its errors, not Failed");
    c.live_check_off = true;
    Check(CompileChip(c).label == "Not checked" && CompileChip(c).tone == Tone::Neutral,
          "Data Pipeline mode is not checked as you edit");

    // Local Debug: the last run against the graph now, and never two at once.
    DebugInputs d;
    Check(LocalDebugChip(d).label == "Not run" && LocalDebugChip(d).tone == Tone::Neutral, "no run yet");
    d.outcome = DebugOutcome::Passed;
    d.at = "19:12";
    chip = LocalDebugChip(d);
    Check(chip.label == "Passed 19:12" && chip.tone == Tone::Ok && LocalDebugCurrent(d), "a pass on this graph");
    d.graph_changed = true;
    chip = LocalDebugChip(d);
    Check(chip.label == "Graph changed" && chip.headline == "Passed at 19:12; the graph changed since" &&
              chip.tone == Tone::Warning && !LocalDebugCurrent(d),
          "a pass on an older graph is stale");
    d = {};
    d.outcome = DebugOutcome::Failed;
    d.at = "18:40";
    d.failure = "Failed at loss: shape [32,4] vs [32]";
    Check(LocalDebugChip(d).headline == d.failure && LocalDebugChip(d).tone == Tone::Error, "a failure says where");
    Check(LocalDebugStart(d, 12).enabled, "Local Debug can start on a graph with nodes");
    Check(!LocalDebugStart(d, 0).enabled && Has(LocalDebugStart(d, 0).reason, "canvas is empty"),
          "not on an empty canvas");
    d.running = true;
    chip = LocalDebugChip(d);
    Check(chip.tone == Tone::Busy && chip.label == "Busy" && chip.headline == "Studio Debugger is busy",
          "a busy debugger need not be running the Local step");
    Check(!LocalDebugStart(d, 12).enabled && Has(LocalDebugStart(d, 12).reason, "current Studio Debugger run"),
          "a second Local Debug cannot start while one runs");

    // Train: enabled with the debug state in its tooltip, or disabled with the reason.
    TrainInputs t;
    Check(!TrainState(t).enabled && Has(TrainState(t).disabled_reason, "not available"), "no launcher");
    t.train_available = true;
    Check(!TrainState(t).enabled && Has(TrainState(t).disabled_reason, "not ready to train"), "an invalid graph");
    t.graph_valid = true;
    auto train = TrainState(t);
    Check(train.enabled && Has(train.tooltip, "No Local Debug (F6) on this graph yet"),
          "no debug yet: Train runs, the tooltip says so");
    t.debug.running = true;
    Check(Has(TrainState(t).tooltip, "Studio Debugger is busy"), "other checks do not imply Local Debug");
    t.debug.running = false;
    t.busy = "a Data Input is loading its data";
    train = TrainState(t);
    Check(!train.enabled && train.disabled_reason == "Train waits while a Data Input is loading its data. It can start when that ends.",
          "Train waits while the graph's data loads: " + train.disabled_reason);
    t.busy.clear();
    t.debug.outcome = DebugOutcome::Passed;
    t.debug.at = "18:40";
    t.debug.graph_changed = true;
    train = TrainState(t);
    Check(train.enabled &&
              train.tooltip ==
                  "Train (F5)\nLocal Debug passed at 18:40; the graph changed since. Train runs anyway; F6 checks the "
                  "new graph first.",
          "a stale pass: " + train.tooltip);
    t.require_debug = true;
    train = TrainState(t);
    Check(!train.enabled && train.disabled_reason == "This project requires a passing Local Debug (F6) on this graph",
          "a project that requires Local Debug disables Train on a stale pass");
    t.debug.graph_changed = false;
    Check(TrainState(t).enabled && TrainState(t).tooltip == "Train (F5)", "a current pass: plain tooltip");
    TrainInputs rl;
    rl.train_available = rl.graph_valid = rl.rl_graph = true;
    rl.rl_learner = "PPO";
    train = TrainState(rl);
    Check(train.enabled && !Has(train.tooltip, "Local Debug") && Has(train.tooltip, "PPO trains the policy"),
          "an RL graph's Train tooltip says PPO trains it: " + train.tooltip);
    rl.rl_learner = "SAC";
    Check(Has(TrainState(rl).tooltip, "SAC trains the policy"), "a SAC graph's tooltip names SAC");
    rl.rl_learner.clear();
    Check(Has(TrainState(rl).tooltip, "The learner node trains the policy"),
          "a graph without its learner yet names none");

    // The run's line, full and shortened.
    Check(TrainingRunText(0, 4, false, false, false) == "Epoch 1 / 4" &&
              TrainingRunText(0, 4, true, false, true) == "Paused 1 / 4" &&
              TrainingRunText(0, 0, false, false, true) == "Epoch 1",
          "before the first metrics update the toolbar agrees with the dashboard");
    Check(TrainingRunText(3, 10, false, false, false) == "Epoch 3 / 10" &&
              TrainingRunText(3, 10, false, false, true) == "Epoch 3 / 10",
          "a running epoch");
    Check(TrainingRunText(3, 10, true, false, false) == "Paused at epoch 3 / 10" &&
              TrainingRunText(3, 10, true, false, true) == "Paused 3 / 10",
          "a paused run says so");
    Check(TrainingRunText(0, 10, false, true, false) == "Waiting for the GPU" &&
              TrainingRunText(0, 10, false, true, true) == "Waiting",
          "a run waiting for the GPU");
    // The button beside Stop
    Check(RunControlFor(false, false) == RunControl::Pause, "a running run offers Pause");
    Check(RunControlFor(true, false) == RunControl::Resume, "a paused run offers Resume");
    Check(RunControlFor(false, true) == RunControl::None, "a run waiting for the GPU offers only Stop");
    Check(RunControlFor(true, true) == RunControl::Resume, "a run paused before its wait keeps Resume");
    Check(CompactRunText("PPO update 196" + dot + "50,176 steps" + dot + "CUDA") == "Update 196" &&
              CompactRunText("PPO waiting for the GPU") == "Waiting" && CompactRunText("Epoch 3 / 5") == "Epoch 3 / 5",
          "a PPO line shortened to its state");
    Check(CompactRunText("SAC 212,000 steps" + dot + "CUDA") == "212,000 steps" &&
              CompactRunText("SAC waiting for the GPU") == "Waiting" && CompactRunText("SAC starting") == "Starting",
          "a SAC line shortened to its state");
    Check(CompactRunText("TD3 waiting for the GPU") == "Waiting" && CompactRunText("TD3 starting") == "Starting" &&
              CompactRunText("DQN 21,000 steps" + dot + "CUDA") == "21,000 steps" &&
              CompactRunText("DQN waiting for the GPU") == "Waiting",
          "TD3 and DQN lines shortened to their state");

    // The Code menu: the framework on the bar only in Code Gen; elsewhere the
    // menu names it.
    CodeInputs code;
    code.framework = "PyTorch";
    code.graph = "mnist_mlp";
    CodeMenu menu = CodeMenuFor(code);
    Check(menu.framework_on_bar && menu.generate_label == "Generate into Script Editor" &&
              menu.save_label == "Save as .py..." && menu.available.enabled,
          "Code Gen mode: the framework is on the bar");
    Check(menu.file_name == "mnist_mlp_pytorch.py" && menu.generate_hint == "Opens a new Script Editor tab mnist_mlp_pytorch.py" &&
              menu.save_hint == "Asks where, then writes mnist_mlp_pytorch.py",
          "the file is named after the graph and the framework");
    code.mode = Mode::DataPipeline;
    menu = CodeMenuFor(code);
    Check(!menu.framework_on_bar && menu.generate_label == "Generate PyTorch Code into Script Editor" &&
              menu.save_label == "Save PyTorch Code as .py...",
          "another mode: the menu names the framework it uses");
    code.graph.clear();
    code.problem = "The canvas is empty. Add a node first.";
    menu = CodeMenuFor(code);
    Check(!menu.available.enabled && menu.available.reason == code.problem && menu.file_name == "graph_pytorch.py",
          "a graph that cannot be turned into code: both items say why");
    CodeResult result{true, false, "PyTorch", 118, "mnist_mlp_pytorch.py", "14:32", ""};
    Check(CodeResultText(result) == "Generated 118 lines of PyTorch code into Script Editor tab mnist_mlp_pytorch.py" + dot + "14:32",
          "the result line says what went where and when: " + CodeResultText(result));
    result.to_file = true;
    result.where = "D:/Projects/mnist/scripts/mnist_mlp_pytorch.py";
    Check(CodeResultText(result) == "Saved 118 lines of PyTorch code to D:/Projects/mnist/scripts/mnist_mlp_pytorch.py" + dot + "14:32",
          "a saved file names its path");
    result = {false, false, "Keras", 0, "", "", "the graph has a cycle"};
    Check(CodeResultText(result) == "Could not generate Keras code: the graph has a cycle", "a failure says why");
    Check(std::string(ModeName(Mode::DataPipeline)) == "Data Pipeline" && std::string(ModeName(Mode::CodeGen)) == "Code Gen",
          "the mode menu shows the mode's whole name");

    // The graph menu, Save and Clear.
    GraphInputs g;
    g.nodes = 12;
    GraphMenu gm = GraphMenuFor(g, 0);
    Check(gm.load.enabled && gm.export_graph.enabled && gm.clear.enabled, "a free graph: everything");
    Check(!gm.duplicate.enabled && gm.duplicate.reason == "Select nodes first" && !gm.remove.enabled,
          "Duplicate and Delete need a selection");
    g.locked = "training is active (including pause or cleanup)";
    gm = GraphMenuFor(g, 2);
    Check(!gm.load.enabled && gm.load.reason == "Not while training is active (including pause or cleanup)." &&
              !gm.clear.enabled && gm.clear.reason == gm.load.reason && !gm.remove.enabled &&
              gm.remove.reason == gm.load.reason && gm.export_graph.enabled,
          "Delete shows the graph lock reason while Export stays available");
    g.locked = "a data pipeline is active";
    gm = GraphMenuFor(g, 1);
    Check(!gm.remove.enabled && gm.remove.reason == gm.load.reason, "pipeline guards Delete even with a selection");
    g.locked.clear();
    Check(GraphMenuFor(g, 1).remove.enabled, "Delete returns after the run");
    g = {};
    gm = GraphMenuFor(g, 0);
    Check(!gm.clear.enabled && gm.clear.reason == "The canvas is already empty." && !gm.export_graph.enabled,
          "an empty canvas has nothing to clear or export");
    Check(SaveRefusal(0) == "The canvas is empty. Add a node, then save." && SaveRefusal(3).empty(),
          "Save on an empty canvas says why");

    // Zoom: on the 10 % grid, held to 25 % .. 200 %.
    Check(std::fabs(ZoomStep(1.0f, 1) - 1.1f) < 1e-4f && std::fabs(ZoomStep(1.0f, -1) - 0.9f) < 1e-4f, "one step");
    Check(std::fabs(ZoomStep(1.03f, 1) - 1.1f) < 1e-4f && std::fabs(ZoomStep(1.03f, -1) - 1.0f) < 1e-4f,
          "off the grid lands on it");
    Check(std::fabs(ZoomStep(2.0f, 1) - 2.0f) < 1e-4f && std::fabs(ZoomStep(0.25f, -1) - 0.25f) < 1e-4f,
          "held to the range");
    // A node's pins: a zoomed row each, centred on the side, never past the box.
    {
        const PinColumn one = FitPins(1, 64.0f, 16.0f);
        Check(std::fabs(one.pitch - 16.0f) < 1e-4f && std::fabs(one.offset - 24.0f) < 1e-4f,
              "one pin sits at the middle of the side");
        const PinColumn five = FitPins(5, 64.0f, 16.0f);
        Check(std::fabs(five.pitch - 12.0f) < 1e-4f && std::fabs(five.offset - 2.0f) < 1e-4f,
              "five pins share a side that has no room for five full rows, on whole pixels, centred");
        const PinColumn odd = FitPins(3, 64.0f * 0.9f, 16.0f * 0.9f);
        Check(std::fabs(odd.pitch - 14.0f) < 1e-4f && std::fabs(odd.offset - 7.0f) < 1e-4f,
              "a zoom off the pixel grid gives whole rows too");
        const PinColumn small = FitPins(2, 64.0f * 0.25f, 16.0f * 0.25f);
        Check(std::fabs(small.pitch - 4.0f) < 1e-4f && std::fabs(small.offset - 4.0f) < 1e-4f,
              "at 25 % the rows are a quarter as high, as the box is");
        for (const float zoom : {0.25f, 0.5f, 1.0f, 2.0f}) {
            for (size_t count = 1; count <= 12; ++count) {
                const PinColumn column = FitPins(count, 64.0f * zoom, 16.0f * zoom);
                Check(column.offset >= -1e-4f &&
                          column.offset + column.pitch * static_cast<float>(count) <= 64.0f * zoom + 1e-3f,
                      "the pins stay beside the box at every zoom");
            }
        }
        Check(FitPins(0, 64.0f, 16.0f).pitch == 0.0f && FitPins(3, 0.0f, 16.0f).pitch == 0.0f, "nothing to place");
    }
    Check(!ZoomIn(2.0f).enabled && ZoomIn(2.0f).reason == "The largest zoom (200%)" && ZoomIn(1.9f).enabled,
          "+ is off at 200 %");
    Check(!ZoomOut(0.25f).enabled && ZoomOut(0.25f).reason == "The smallest zoom (25%)" && ZoomOut(0.3f).enabled,
          "- is off at 25 %");
    Check(ZoomText(1.0f) == "100%" && ZoomText(0.25f) == "25%", "zoom text");

    // The fold: one row, items into More in a fixed order; the graph and the
    // run group never fold.
    BarWidths w;
    w.graph = 150, w.graph_icon = 40, w.run = 80, w.run_compact = 60, w.more = 70, w.save = 70, w.edit = 60;
    w.view_full = 110, w.view_short = 70, w.mode_full = 330, w.mode_menu = 120;
    w.framework = 110, w.code = 80, w.compile = 140, w.debug = 150, w.gap = 10;
    // level 0: 150+80 + 70+60+110+330+110+80+140+150 = 1280, 10 groups -> 9 gaps = 1370
    Check(BarWidth(w, 0) == 1370 && FoldLevel(w, 1400) == 0, "everything fits a wide bar");
    // level 1: the mode menu (-210) and View without the zoom (-40) = 1120
    Check(BarWidth(w, 1) == 1120 && FoldLevel(w, 1150) == 1, "first the mode becomes its menu and View loses the zoom");
    // level 2: Local Debug into More: -150 - gap + More 70 + gap = 1040
    Check(BarWidth(w, 2) == 1040 && FoldLevel(w, 1100) == 2 && ItemsInMore(w, FoldAt(2)) == 1,
          "then Local Debug goes into More");
    Check(BarWidth(w, 3) == 890 && ItemsInMore(w, FoldAt(3)) == 2, "then Compile");
    Check(BarWidth(w, 4) == 810, "then View");
    Check(BarWidth(w, 5) == 740, "then Edit");
    Check(BarWidth(w, 6) == 650, "then Code");
    Check(BarWidth(w, 7) == 530, "then the framework");
    Check(BarWidth(w, 8) == 450 && ItemsInMore(w, FoldAt(8)) == 7, "then Save: graph, mode, More and Train remain");
    Check(BarWidth(w, 9) == 430 && FoldLevel(w, 430) == 9, "then the run's line shortens");
    // level 10: the mode menu (120) and its gap go; More holds 8 items
    Check(BarWidth(w, 10) == 300 && ItemsInMore(w, FoldAt(10)) == 8, "then the mode goes into More");
    // level 11: the graph's button keeps its icon (150 -> 40): graph, More, Train
    Check(BarWidth(w, 11) == 190 && FoldLevel(w, 200) == 11 && FoldLevel(w, 100) == kMaxFold,
          "last, the graph's button is its icon; Train and More stay");
    const BarFold most = FoldAt(kMaxFold);
    Check(most.run_compact && most.save_in_more && most.debug_in_more && most.mode_in_more && most.graph_icon,
          "the narrowest fold");
    // The default dock seen on screen (2026-11-11): about 340 px for the bar
    Check(FoldLevel(w, 340) == 10, "the default dock keeps the graph's name, More and Train");
    BarWidths none = w;  // a bar without the items that would fold first
    none.debug = 0, none.compile = 0;
    Check(ItemsInMore(none, FoldAt(3)) == 0 && BarWidth(none, 3) == BarWidth(none, 1),
          "no More button while nothing it would hold is shown");
    BarWidths pipe = w;  // Data Pipeline mode: no framework, Run pipeline beside Code
    pipe.framework = 0, pipe.run_pipeline = 90;
    Check(ItemsInMore(pipe, FoldAt(6)) == 6 && ItemsInMore(pipe, FoldAt(7)) == 6,
          "Execute Pipeline folds with Code; no framework outside Code Gen");
    BarWidths sim = w;  // a simulation graph: its group in place of the mode, which never folds
    sim.mode_full = sim.mode_menu = sim.framework = sim.code = 0;
    sim.sim_full = 260, sim.sim_icons = 140;
    Check(BarWidth(sim, 0) - BarWidth(sim, 1) == 260 - 140 + 40, "the simulation group loses its words at level 1");
    BarWidths progress = w;
    progress.progress = 300;
    Check(BarWidth(progress, 9) == BarWidth(w, 9) + 310, "a running pipeline's progress never folds");

    // The window and the footer.
    Check(WindowTitle("mnist_mlp", false) == "CyxWiz Studio" + dot + "mnist_mlp" &&
              WindowTitle("mnist_mlp", true) == "CyxWiz Studio" + dot + "mnist_mlp \xE2\x80\xA2" &&
              WindowTitle("", false) == "CyxWiz Studio" + dot + "Untitled",
          "the tab names the graph and its unsaved mark");

    // Opening another graph over unsaved changes.
    Check(ReplaceAsks(true, 5, "") && !ReplaceAsks(false, 5, "") && !ReplaceAsks(true, 0, ""),
          "only a graph with unsaved changes and nodes asks before it is replaced");
    Check(!ReplaceAsks(true, 5, "training is active"), "a busy graph is refused with its reason, not asked about");
    const ReplaceQuestion named = ReplaceQuestionFor("e7_linear", "survival.cyxgraph");
    Check(named.title == "Save changes to e7_linear?" &&
              named.message == "The graph has changes that are not saved. Opening survival.cyxgraph replaces it." &&
              named.save_label == "Save" && named.discard_label == "Don't save" && named.keep_label == "Keep working",
          "the question names the graph and what replaces it");
    const ReplaceQuestion untitled = ReplaceQuestionFor("", "");
    Check(untitled.title == "Save the untitled graph?" && untitled.save_label == "Save..." &&
              Has(untitled.message, "Opening another graph replaces it."),
          "an untitled graph's Save asks for a file name");
    const ReplaceStep save_ok = AfterReplaceAnswer(ReplaceAnswer::Save, true);
    const ReplaceStep save_failed = AfterReplaceAnswer(ReplaceAnswer::Save, false);
    Check(save_ok.replace && !save_ok.ask_again && save_ok.error.empty(), "a graph that saved is replaced");
    Check(!save_failed.replace && save_failed.ask_again && Has(save_failed.error, "not replaced"),
          "a failed or cancelled save keeps the graph and asks again, saying why");
    Check(AfterReplaceAnswer(ReplaceAnswer::DontSave, false).replace, "Don't save replaces the graph");
    const ReplaceStep keep = AfterReplaceAnswer(ReplaceAnswer::KeepWorking, false);
    Check(!keep.replace && !keep.ask_again, "Keep working leaves everything as it was");
    Check(CountsText(11, 11) == "11 nodes" + dot + "11 links" && CountsText(1, 1) == "1 node" + dot + "1 link", "counts");
    Check(SelectionText(0).empty() && SelectionText(2) == "2 selected", "selection");
    Check(FooterFor(Mode::CodeGen, "PyTorch", "").text == "Code Gen mode" + dot + "Generate writes PyTorch code" &&
              !FooterFor(Mode::CodeGen, "PyTorch", "").locked,
          "the footer says what the mode does");
    const Footer locked = FooterFor(Mode::LocalTraining, "PyTorch", "a Data Input is loading its data");
    Check(locked.locked && locked.text == "Graph replacement locked: a Data Input is loading its data", "or the lock");
    const EmptyCanvas empty;
    Check(std::string(empty.title) == "Start a graph" && Has(empty.hint, "Search nodes"), "the empty canvas says how to start");

    std::cout << "studio toolbar presentation: " << g_checks << " checks passed\n";
    return 0;
}
