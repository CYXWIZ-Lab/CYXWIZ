#include "gui/subgraph_document.h"
#include "gui/canvas_frame_document.h"
#include "gui/graph_edit_state.h"
#include "core/graph_fingerprint.h"
#include "core/preparation_recipe.h"
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <functional>
using namespace gui;
using namespace gui::detail;
using json = nlohmann::json;
namespace {
int checks = 0;
void Check(bool condition, const char* message) {
    ++checks;
    if (!condition) throw std::runtime_error(message);
}
void Reject(const std::function<void()>& operation, const char* message) {
    bool rejected = false;
    try { operation(); } catch (const std::exception&) { rejected = true; }
    Check(rejected, message);
}
NodePin Pin(int id, bool input) {
    NodePin pin{};
    pin.id = id; pin.type = PinType::Dataset; pin.name = input ? "Data" : "Result"; pin.is_input = input;
    return pin;
}
MLNode Node(int id, NodeType type, int input, int output) {
    MLNode node{};
    node.id = id; node.type = type; node.category = NodeCategory::DataTransform;
    node.name = "Node " + std::to_string(id);
    node.description = "document fixture";
    node.parameters["text"] = "preserved";
    if (input) node.inputs.push_back(Pin(input, true));
    if (output) node.outputs.push_back(Pin(output, false));
    return node;
}
struct Fixture {
    MLNode source = Node(1, NodeType::DataInput, 0, 11);
    MLNode first = Node(2, NodeType::TextCleanNode, 21, 22);
    MLNode second = Node(3, NodeType::TextCleanNode, 31, 32);
    MLNode sink = Node(4, NodeType::ExportParquet, 41, 0);
    MLNode wrapper = Node(5, NodeType::Subgraph, 51, 52);
    NodeLink internal{2, 2, 22, 3, 31};
    SubgraphData group{5, {first, second}, {internal}, {21}, {32}, false};
    std::vector<MLNode> nodes{source, sink, wrapper};
    std::vector<NodeLink> links{{1, 1, 11, 5, 51}, {3, 5, 52, 4, 41}};
    json Save() { json doc; WriteEditorGraphContent(doc, nodes, links, {group}, {{2,{123,456}}}); return doc; }
};

void CheckFlatGraphWriter() {
    std::vector<MLNode> nodes;
    std::vector<NodeLink> links;
    for (int id = 1; id <= 1000; ++id) {
        nodes.push_back(Node(id, NodeType::TextCleanNode, id * 10 + 1, id * 10 + 2));
        nodes.back().parameters["text"] = std::to_string(id);
        if (id > 1) links.push_back({id, id - 1, (id - 1) * 10 + 2, id, id * 10 + 1});
    }
    json doc;
    WriteEditorGraphContent(doc, nodes, links, {}, {{1000, {25, 50}}});
    Check(doc.at("nodes").size() == 1000 && doc.at("links").size() == 999 &&
          doc.at("nodes").back().at("parameters").at("text") == "1000" &&
          doc.at("nodes").back().at("pos_x") == 25 && !doc.contains("subgraphs"),
          "flat graph preserves order, parameters and positions");
    for (const auto& link : doc.at("links")) {
        Check(link.at("from_pin_index") == 0 && link.at("to_pin_index") == 0 &&
              link.at("to_node") == link.at("from_node").get<int>() + 1, "indexed endpoints match");
    }
    links.back().to_pin = -1;
    Reject([&] { WriteEditorGraphContent(doc, nodes, links, {}, {}); }, "bad pin rejected");
    links.back().to_node = -1;
    Reject([&] { WriteEditorGraphContent(doc, nodes, links, {}, {}); }, "bad endpoint rejected");
    Reject([&] { WriteEditorGraphContent(doc, {Fixture{}.wrapper}, {}, {}, {}); },
           "flat path still rejects a wrapper without contents");
}

void CheckCanvasFrameDocument() {
    json doc = Fixture{}.Save();
    WriteCanvasFrames(doc, {});
    Check(!doc.contains("frames") && ReadCanvasFrames(doc).next_id == 1,
          "graphs without frames retain the legacy format");
    CanvasFrame f;
    f.id = 9;
    f.title = "Training";
    f.description = "Inputs\nand checks";
    f.position = {-16.5f, 20};
    f.size = {464, 274};
    f.color = {0.7f, 0.6f, 0.3f, 0.9f};
    f.is_selected = true;
    CanvasFrame other;
    other.id = 2;
    WriteCanvasFrames(doc, {f, other});
    const auto restored = ReadCanvasFrames(json::parse(doc.dump()));
    Check(restored.frames.size() == 2 && restored.next_id == 10 && restored.frames[1].id == 2,
          "frame order and next ID use the highest persisted ID");
    const auto& saved = restored.frames.front();
    Check(saved.id == f.id && saved.title == f.title && saved.description == f.description &&
          !saved.is_selected, "frame text survives without transient selection");
    Check(saved.position.x == -16.5f && saved.position.y == 20 && saved.size.x == 464 && saved.size.y == 274,
          "frame retains its canvas position and size");
    Check(saved.color.x == f.color.x && saved.color.y == f.color.y &&
          saved.color.z == f.color.z && saved.color.w == f.color.w, "frame color survives");
    const auto original = doc.dump();
    f.is_selected = false;
    WriteCanvasFrames(doc, {f, other});
    Check(doc.dump() == original, "selection alone leaves the saved document unchanged");
    f.position.x += 10;
    WriteCanvasFrames(doc, {f, other});
    Check(doc.dump() != original, "moving only a frame changes the dirty check");
    auto& records = doc["frames"];
    records[0]["id"] = 2;
    Reject([&] { ReadCanvasFrames(doc); }, "duplicate frame IDs");
    records[0]["id"] = 2147483647;
    Reject([&] { ReadCanvasFrames(doc); }, "frame ID without a successor");
    records[0]["id"] = 9;
    records[0]["width"] = 0;
    Reject([&] { ReadCanvasFrames(doc); }, "zero frame width");
    records = json::object();
    Reject([&] { ReadCanvasFrames(doc); }, "malformed frame list");
}

void CheckGraphRemoval() {
    Fixture f;
    f.nodes.front().parameters["dataset_name"] = "shared";
    f.group.internal_nodes.front().type = NodeType::DataInput;
    f.group.internal_nodes.front().parameters["dataset_name"] = "shared";
    std::vector<SubgraphData> subgraphs{f.group};
    Check(PlanGraphRemoval({1}, f.nodes, subgraphs).datasets.empty(), "collapsed input keeps a shared name");
    auto wrapper = PlanGraphRemoval({5}, f.nodes, subgraphs);
    Check(wrapper.ids == std::set<int>{2, 3, 5} && wrapper.datasets.empty(),
          "collapsed removal includes hidden IDs and protects a visible owner");
    auto all = PlanGraphRemoval({1, 5, 99}, f.nodes, subgraphs);
    Check(all.ids == std::set<int>{1, 2, 3, 5} && all.datasets == std::set<std::string>{"shared"},
          "release the final input name once and ignore stale IDs");

    subgraphs.front().expanded = true;
    f.nodes.push_back(f.group.internal_nodes.front());
    f.nodes.back().parameters["dataset_name"] = "live";
    f.nodes.push_back(f.second);
    f.links.push_back(f.internal);
    f.links.push_back({4, 1, 11, 4, 41});
    const auto member = PlanGraphRemoval({2, 99}, f.nodes, subgraphs);
    Check(member.skipped_members && member.ids.empty(), "protected or stale selection makes no edit");
    const auto mixed = PlanGraphRemoval({1, 2}, f.nodes, subgraphs);
    Check(mixed.skipped_members && mixed.ids == std::set<int>{1} && mixed.datasets.contains("shared"),
          "expanded member snapshot cannot keep an old name alive");
    auto expanded = PlanGraphRemoval({2, 5}, f.nodes, subgraphs);
    Check(!expanded.skipped_members && expanded.ids == wrapper.ids &&
              expanded.datasets == std::set<std::string>{"live"}, "expanded removal uses live members once");
    std::vector<NodeGroup> groups(1);
    groups.front().node_ids = {2, 1, 3, 4};
    std::map<int, ImVec2> cached{{1, {4, 4}}, {5, {2, 2}}}, pending{{2, {8, 8}}, {4, {1, 1}}};
    EraseGraphNodes(expanded.ids, f.nodes, f.links, subgraphs, groups, cached, pending);
    Check(f.nodes.size() == 2 && f.nodes[0].id == 1 && f.nodes[1].id == 4 && subgraphs.empty(),
          "one compaction keeps survivors in order");
    Check(f.links.size() == 1 && f.links.front().id == 4, "only unrelated links survive");
    Check(groups.front().node_ids == std::vector<int>{1, 4} && cached.size() == 1 && cached.contains(1) &&
              pending.size() == 1 && pending.contains(4), "remove group and position references");
    CanvasFrame frame{};
    frame.position = {0, 0};
    frame.size = {10, 10};
    pending[1] = {20, 20};
    Check(NodesInFrame(frame, f.nodes, cached, pending) == std::vector<int>{4},
          "frame cut uses pending positions for both moved and undrawn nodes");
}

void CheckGraphEdits() {
    Fixture f;
    ClipboardData clip;
    const std::vector<MLNode> nodes{f.source, f.first, f.second, f.sink};
    const std::vector<NodeLink> links{f.internal, {1, 1, 11, 2, 21}};
    Check(CopyGraphSelection(clip, {3, 2}, nodes, links, {}, {{2, {1, 2}}, {3, {5, 6}}}, {{2, {7, 8}}}),
          "ordinary selection copies");
    Check(clip.valid && clip.nodes.size() == 2 && clip.nodes.front().id == 3 && clip.nodes.back().id == 2,
          "clipboard preserves selection order");
    Check(clip.links.size() == 1 && clip.links.front().from_node == 2 && clip.links.front().to_node == 3,
          "only internal links copied");
    Check(clip.positions.at(2).x == 7 && clip.positions.at(3).x == 5, "pending position wins before first draw");
    Check(!CopyGraphSelection(clip, {1, 99}, nodes, links, {}, {}, {}) && !clip.valid, "stale copy cannot be pasted");
    Check(!CopyGraphSelection(clip, {2, 2}, nodes, links, {}, {}, {}), "duplicate IDs refused");
    Check(!CopyGraphSelection(clip, {5}, f.nodes, f.links, {}, {}, {}), "wrapper refused");
    Check(!CopyGraphSelection(clip, {2}, nodes, links, {f.group}, {}, {}), "subgraph member refused");
    Check(CopyGraphSelection(clip, {}, nodes, links, {}, {}, {}) && clip.nodes.empty(), "empty frame may be copied");
    GraphSnapshot press{};
    press.positions = {{1, {15, 22}}, {3, {4, 5}}};
    Check(!CanvasLayoutMoved(press, {{1, {15.1f, 22}}, {2, {9, 10}}}, {}), "jitter and new IDs are not moves");
    Check(CanvasLayoutMoved(press, {{3, {4, 6}}}, {}), "move survives missing earlier ID");
    const ImVec2 initial(300, 200);
    const auto press_only = ResizedFrame(initial, {0, 0}, 1.0f);
    Check(press_only.x == 300 && press_only.y == 200, "grabbing inside the handle preserves the undo size");
    const auto resized = ResizedFrame(initial, {164, 74}, 1.0f);
    Check(resized.x == 464 && resized.y == 274, "resize follows drag without losing the grab offset");
    const auto zoomed = ResizedFrame(initial, {82, 37}, 0.5f);
    Check(zoomed.x == resized.x && zoomed.y == resized.y, "resize uses canvas units");
    const auto clamped = ResizedFrame(initial, {-500, -500}, 1.5f);
    Check(clamped.x == 100 && clamped.y == 80, "resize retains the minimum frame size");
    press.frames.emplace_back();
    auto frames = press.frames;
    frames.front().size.x += 20;
    Check(CanvasLayoutMoved(press, press.positions, frames), "frame-only resize is undoable");
}

// Exercise the persistence boundary with the real Engine node factory and fresh IDs.
void ReadFresh(const json& doc) {
    const auto flat = FlattenSubgraphDocument(doc);
    Check(flat.at("nodes").size() == 5, "flatten contains every node exactly once");
    Check(flat.at("links").size() == 3, "flatten includes internal link");
    std::vector<MLNode> nodes;
    int next_pin = 1000;
    int next_node = 1;
    for (const auto& entry : flat.at("nodes")) {
        auto node = NodeEditor::CreateNodeWithIds(static_cast<NodeType>(entry.at("type").get<int>()),
            entry.at("name"), next_node, next_pin);
        node.id = entry.at("id");
        node.parameters = entry.at("parameters").get<std::map<std::string,std::string>>();
        nodes.push_back(std::move(node));
    }
    RestoreSubgraphPins(doc, nodes, next_pin);
    Check(nodes[2].inputs[0].type == PinType::Dataset, "wrapper retains Dataset input type");
    Check(nodes[2].outputs[0].type == PinType::Dataset, "wrapper retains Dataset output type");
    std::vector<NodeLink> links;
    auto find = [&](int id) -> const MLNode& { for (const auto& n : nodes) if (n.id == id) return n; throw std::runtime_error("missing fixture node"); };
    for (const auto& entry : flat.at("links")) {
        const auto& from = find(entry.at("from_node")); const auto& to = find(entry.at("to_node"));
        links.push_back({entry.at("id"), from.id, from.outputs.at(entry.at("from_pin_index")).id,
            to.id, to.inputs.at(entry.at("to_pin_index")).id});
    }
    const auto restored = RestoreSubgraphContents(doc, nodes, links);
    Check(restored.size() == 1 && restored[0].internal_nodes.size() == 2, "restored contents");
    Check(restored[0].internal_links.size() == 1, "restored internal link");
    Check(restored[0].input_pin_mappings[0] == restored[0].internal_nodes[0].inputs[0].id, "input mapping uses regenerated ID");
    Check(restored[0].output_pin_mappings[0] == restored[0].internal_nodes[1].outputs[0].id, "output mapping uses regenerated ID");
    Check(restored[0].internal_links[0].from_pin == restored[0].internal_nodes[0].outputs[0].id, "link uses regenerated ID");
    Check(nodes.size() == (restored[0].expanded ? 5u : 3u), "correct visible nodes");
    Check(links.size() == (restored[0].expanded ? 3u : 2u), "correct visible links");
}
}
// A graph with a Preparation Recipe (TOFIX134 S3 item ii): the fingerprint
// training keeps with the model and the one the Plot node and the Model
// window compare it with are of the same graph, the recipe's steps included.
void CheckRecipeFingerprint() {
    Fixture f;
    f.wrapper.parameters[cyxwiz::kRecipeRoleParameter] = cyxwiz::kPreparationRecipeRole;
    f.wrapper.parameters[cyxwiz::kRecipeContractParameter] = cyxwiz::kPreparationRecipeContractVersion;
    f.nodes[2] = f.wrapper;
    std::string error;
    const RunGraph run = LowerEditorGraph(f.nodes, f.links, {f.group}, &error);
    Check(error.empty(), "the recipe lowers");
    Check(run.nodes.size() == 4 && run.links.size() == 3, "the recipe's steps take its place");
    // What training keeps (EditorModelFingerprint, through NodeEditor) is
    // what the Plot node compares: the lowered graph it reads. The graph as
    // drawn (what training kept before) never matched it.
    const std::string kept = EditorModelFingerprint(f.nodes, f.links, {f.group});
    Check(kept == cyxwiz::ModelGraphFingerprint(run.nodes, run.links), "training and the plot fingerprint the same graph");
    Check(cyxwiz::ModelGraphFingerprint(f.nodes, f.links) != kept, "the graph as drawn is not the graph that runs");
    // A recipe step's edit changes it (the drawn graph does not hold the steps).
    auto edited = f.group;
    edited.internal_nodes[0].parameters["text"] = "changed";
    Check(EditorModelFingerprint(f.nodes, f.links, {edited}) != kept, "a recipe step's edit counts");
    // The lowered links keep their type, so a link-type change counts.
    auto typed = f.links;
    typed[1].type = LinkType::ResidualSkip;  // the recipe's output into the sink
    const RunGraph typed_run = LowerEditorGraph(f.nodes, typed, {f.group});
    bool kept_type = false;
    for (const auto& link : typed_run.links) kept_type = kept_type || (link.to_node == 4 && link.type == LinkType::ResidualSkip);
    Check(kept_type, "the lowered graph keeps a link's type");
    Check(EditorModelFingerprint(f.nodes, typed, {f.group}) != kept, "a link-type change counts with a subgraph");
    // Without subgraphs it is the graph's own fingerprint (checkpoints kept before still match).
    Check(EditorModelFingerprint({f.source, f.sink}, {}, {}) == cyxwiz::ModelGraphFingerprint({f.source, f.sink}, {}),
          "a graph without subgraphs keeps its fingerprint");
}
// A node inside an expanded subgraph loses the pin that led out of it, or into it.
void CheckGoneBoundaryPin() {
    for (const bool input : {false, true}) {
        Fixture f;
        f.group.expanded = true;
        f.nodes.push_back(f.first);
        f.nodes.push_back(f.second);
        f.links.push_back(f.internal);
        std::vector<SubgraphData> groups{f.group};
        Check(DropGoneBoundaryPins(f.nodes, f.links, groups).empty() && f.links.size() == 3, "a boundary whose pins are there stays");
        if (input) f.nodes[3].inputs = {Pin(29, true)};
        else f.nodes[4].outputs = {Pin(39, false)};
        Reject([&] { f.Save(); }, "the graph cannot be saved with a boundary on a pin that went");
        const auto removed = DropGoneBoundaryPins(f.nodes, f.links, groups);
        Check(removed.size() == 1 && removed[0].find(input ? "'Node 5' Data from 'Node 1'" : "'Node 5' Result to 'Node 4'") != std::string::npos,
              "the link that went is named");
        f.group = groups.front();
        const json saved = f.Save();
        Check(saved["subgraphs"][0]["inputs"].size() == (input ? 0u : 1u) && saved["subgraphs"][0]["outputs"].size() == (input ? 1u : 0u) &&
                  saved["links"].size() == 1 && saved["links"][0]["id"] == (input ? 3 : 1),
              "the graph is saved with the rest of the boundary and its link");
    }
}
int main(int argc, char** argv) {
    try {
        if (argc == 3 && std::string(argv[1]) == "--read") {
            std::ifstream file(argv[2]); json doc; file >> doc; ReadFresh(doc);
        } else {
            CheckFlatGraphWriter();
            CheckCanvasFrameDocument();
            CheckGraphRemoval();
            CheckGraphEdits();
            CheckRecipeFingerprint();
            CheckGoneBoundaryPin();
            Fixture f;
            const json original = f.Save();
            Check(original["nodes"].size() == 3, "collapsed root contains wrapper and external nodes");
            Check(original["subgraphs"][0]["nodes"][0]["pos_x"] == 123, "internal position preserved");
            Check(original["subgraphs"][0]["nodes"][0]["parameters"]["text"] == "preserved", "parameters preserved");
            {
                // A node set back by undo reads back as -159.99998 for -160: saved to
                // a hundredth of a grid unit, it is the same graph.
                json noisy;
                WriteEditorGraphContent(noisy, f.nodes, f.links, {f.group}, {{1, {-159.99998f, 12.344999f}}});
                bool rounded = false;
                for (const auto& node : noisy["nodes"])
                    if (node["id"] == 1) rounded = node["pos_x"] == -160.0 && node["pos_y"] == 12.34;
                Check(rounded, "positions are saved to a hundredth of a grid unit");
            }
            ReadFresh(original);
            f.group.expanded = true;
            f.nodes.push_back(f.first); f.nodes.push_back(f.second); f.links.push_back(f.internal);
            f.nodes[3].parameters["text"] = "edited while expanded";
            const json expanded = f.Save();
            Check(expanded["nodes"].size() == 3, "expanded save has no duplicate root internals");
            Check(expanded["subgraphs"][0]["nodes"][0]["parameters"]["text"] == "edited while expanded", "save captures live edit");
            ReadFresh(expanded);
            CaptureExpandedSubgraph(f.group, f.nodes, f.links);
            Check(f.group.internal_nodes[0].parameters.at("text") == "edited while expanded", "collapse captures live edit");
            auto bad = original; bad.erase("subgraphs"); bad.erase("subgraph_contract_version");
            Reject([&]{ FlattenSubgraphDocument(bad); }, "legacy wrapper-only graph rejected");
            bad = original; bad["subgraph_contract_version"] = 9;
            Reject([&]{ FlattenSubgraphDocument(bad); }, "future version rejected");
            bad = original; bad["subgraph_contract_version"] = 1.5;
            Reject([&]{ FlattenSubgraphDocument(bad); }, "fractional version rejected");
            bad = original; bad["subgraphs"][0]["inputs"][0]["pin_index"] = 0.5;
            Reject([&]{ FlattenSubgraphDocument(bad); }, "fractional pin index rejected");
            bad = original; bad["subgraphs"][0]["node_id"] = 900;
            Reject([&]{ FlattenSubgraphDocument(bad); }, "missing wrapper rejected");
            bad = original; bad["subgraphs"].push_back(bad["subgraphs"][0]);
            Reject([&]{ FlattenSubgraphDocument(bad); }, "duplicate owner rejected");
            bad = original; bad["subgraphs"][0]["nodes"][0]["id"] = 1;
            Reject([&]{ FlattenSubgraphDocument(bad); }, "duplicate node rejected");
            bad = original; bad["subgraphs"][0]["links"][0]["id"] = 1;
            Reject([&]{ FlattenSubgraphDocument(bad); }, "duplicate link rejected");
            bad = original; bad["subgraphs"][0]["inputs"][0]["node_id"] = 1;
            Reject([&]{ FlattenSubgraphDocument(bad); }, "foreign boundary rejected");
            bad = original; bad["subgraphs"][0]["nodes"][0]["type"] = static_cast<int>(NodeType::Subgraph);
            Reject([&]{ FlattenSubgraphDocument(bad); }, "nested subgraph rejected");
            bad = original; bad["links"][0]["to_node"] = 2;
            Reject([&]{ FlattenSubgraphDocument(bad); }, "outer-to-hidden edge rejected");
            bad = original; bad["subgraphs"][0]["outputs"][0]["pin_index"] = 17;
            auto nodes = std::vector<MLNode>{f.source, f.wrapper, f.first, f.second, f.sink}; int next = 200;
            Reject([&]{ RestoreSubgraphPins(bad, nodes, next); }, "out of range boundary rejected");
            auto absent_link = f.links; absent_link.pop_back();
            Reject([&]{ auto all=f.nodes; RestoreSubgraphContents(original, all, absent_link); }, "lost internal link rejected");
            f.links.push_back({99, 2, 22, 4, 41});
            Reject([&]{ f.Save(); }, "new cross-boundary edge rejected");
            auto ordinary = json{{"nodes", json::array()}, {"links", json::array()}};
            Check(FlattenSubgraphDocument(ordinary) == ordinary, "ordinary graph unchanged");
            // The editor's writer saves an extension node with its identity and pins (TOFIX125).
            MLNode extension = Node(70, NodeType::PluginCustom, 701, 702);
            extension.extension_type_id = "test.nodes:Gate";
            extension.extension_version = "1.0.0";
            json with_extension;
            WriteEditorGraphContent(with_extension, {extension, f.source}, {{7, 1, 11, 70, 701}}, {}, {});
            const auto& saved_extension = with_extension["nodes"][0];
            Check(saved_extension.contains("extension") &&
                  saved_extension["extension"]["type_id"] == "test.nodes:Gate" &&
                  saved_extension["extension"]["contract"] == 1, "extension node saved with its type id");
            Check(saved_extension["extension"]["inputs"].size() == 1 &&
                  saved_extension["extension"]["inputs"][0]["name"] == "Data" &&
                  saved_extension["extension"]["inputs"][0]["type"] == "Dataset" &&
                  saved_extension["extension"]["outputs"].size() == 1, "extension node saved with its pins");
            Check(!with_extension["nodes"][1].contains("extension"), "built-in node saved without an extension block");
            if (argc == 3 && std::string(argv[1]) == "--write") {
                std::ofstream file(argv[2]); file << original.dump(2); if (!file) throw std::runtime_error("cannot write fixture");
            }
        }
        std::cout << "PASS: " << checks << " subgraph document checks\n";
        return 0;
    } catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
}
