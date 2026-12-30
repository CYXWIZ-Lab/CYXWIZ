// The model fingerprint of a graph (TOFIX134 decision boundary slice S2,
// owner decision D2): adding, moving or editing a Plot or Dashboard node and
// its links, or unloading the data, leaves it as it was; any model, data or
// link change moves it; a graph without plots keeps the hash it always had.

#include "../src/core/graph_fingerprint.h"

#include <cstdlib>
#include <map>
#include <iostream>
#include <string>
#include <vector>

using namespace cyxwiz;
using gui::MLNode;
using gui::NodeLink;
using gui::NodeType;

namespace {

void Check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << "\n";
        std::exit(1);
    }
}

MLNode Node(int id, NodeType type, const std::string& name, std::map<std::string, std::string> parameters = {}) {
    MLNode n{};
    n.id = id;
    n.type = type;
    n.name = name;
    n.parameters = std::move(parameters);
    return n;
}

NodeLink Link(int id, int from, int from_pin, int to, int to_pin) {
    NodeLink l{};
    l.id = id;
    l.from_node = from;
    l.from_pin = from_pin;
    l.to_node = to;
    l.to_pin = to_pin;
    return l;
}

// The graph hash as first written (FNV-1a over the same parts), before plots
// and the loaded note were left out: a graph with neither hashes the same.
uint64_t OldHash(const std::vector<MLNode>& nodes, const std::vector<NodeLink>& links) {
    uint64_t h = 0xcbf29ce484222325ULL;
    const auto mix = [&h](const std::string& s) {
        for (unsigned char c : s) {
            h ^= c;
            h *= 0x100000001b3ULL;
        }
    };
    const auto mix_int = [&](int v) {
        mix(std::to_string(v));
        mix("|");
    };
    // The test graphs are given sorted by id, links by their ends.
    for (const auto& n : nodes) {
        mix_int(n.id);
        mix_int(static_cast<int>(n.type));
        mix(n.name);
        for (const auto& [k, v] : n.parameters) {
            mix(k);
            mix(v);
            mix(";");
        }
        mix("#");
    }
    for (const auto& l : links) {
        mix_int(l.from_node);
        mix_int(l.from_pin);
        mix_int(l.to_node);
        mix_int(l.to_pin);
        mix_int(static_cast<int>(l.type));
        mix(">");
    }
    return h;
}

}  // namespace

int main() {
    std::vector<MLNode> nodes = {Node(1, NodeType::DataInput, "Data Input", {{"dataset_name", "moons"}}),
                                 Node(2, NodeType::Dense, "Dense", {{"units", "16"}}),
                                 Node(3, NodeType::Dense, "Dense 2", {{"units", "2"}}),
                                 Node(4, NodeType::CrossEntropyLoss, "Cross Entropy")};
    std::vector<NodeLink> links = {Link(10, 1, 100, 2, 200), Link(11, 2, 201, 3, 300), Link(12, 3, 301, 4, 400)};
    const std::string model = ModelGraphFingerprint(nodes, links);
    Check(ModelGraphHash(nodes, links) == OldHash(nodes, links), "a graph without plots hashes as before");
    Check(!model.empty(), "a fingerprint is given");

    // A Plot and a Dashboard on the last layer: the model is the same.
    auto with_plots = nodes;
    with_plots.push_back(Node(5, NodeType::Plot, "Plot", {{"plot_spec", "{\"kind\":\"decision_boundary\"}"}}));
    with_plots.push_back(Node(6, NodeType::Dashboard, "Dashboard"));
    auto plot_links = links;
    plot_links.push_back(Link(13, 3, 301, 5, 500));
    plot_links.push_back(Link(14, 1, 101, 6, 600));
    Check(ModelGraphFingerprint(with_plots, plot_links) == model, "adding plots and their links keeps it");

    // Moving a plot, changing its settings: the same.
    with_plots[4].initial_pos_x = 400.0f;
    with_plots[4].has_initial_position = true;
    with_plots[4].parameters["plot_spec"] = "{\"kind\":\"scatter\"}";
    Check(ModelGraphFingerprint(with_plots, plot_links) == model, "editing a plot keeps it");

    // A Mel to Audio node only runs in Speak: adding it, its settings and its
    // place leave the model as it was.
    auto with_sound = nodes;
    with_sound.push_back(Node(7, NodeType::MelToAudio, "Speech", {{"griffin_lim_steps", "32"}}));
    auto sound_links = links;
    sound_links.push_back(Link(15, 3, 301, 7, 700));
    Check(ModelGraphFingerprint(with_sound, sound_links) == model, "adding a Mel to Audio node keeps it");
    with_sound.back().parameters["griffin_lim_steps"] = "64";
    with_sound.back().initial_pos_x = 400.0f;
    with_sound.back().has_initial_position = true;
    Check(ModelGraphFingerprint(with_sound, sound_links) == model, "editing a Mel to Audio node keeps it");

    // Moving a model node: the same (positions are not part of it).
    auto moved = nodes;
    moved[1].initial_pos_x = 900.0f;
    moved[1].initial_pos_y = 900.0f;
    moved[1].has_initial_position = true;
    Check(ModelGraphFingerprint(moved, links) == model, "moving a node keeps it");

    // A model change: a layer's units, a node renamed, a link removed, the data.
    auto units = nodes;
    units[1].parameters["units"] = "32";
    Check(ModelGraphFingerprint(units, links) != model, "a layer's units change it");
    auto renamed = nodes;
    renamed[2].name = "Output layer";
    Check(ModelGraphFingerprint(renamed, links) != model, "a renamed node changes it");
    auto fewer = links;
    fewer.pop_back();
    Check(ModelGraphFingerprint(nodes, fewer) != model, "a removed link changes it");
    auto data = nodes;
    data[0].parameters["dataset_name"] = "circles";
    Check(ModelGraphFingerprint(data, links) != model, "another dataset changes it");

    // Whether the data is in memory is not part of the graph: unloading it, or
    // applying the Data Input again, leaves the trained model up to date.
    auto held = nodes;
    held[0].parameters["data_loaded"] = "true";
    auto unloaded = nodes;
    unloaded[0].parameters["data_loaded"] = "false";
    Check(ModelGraphFingerprint(held, links) == ModelGraphFingerprint(unloaded, links), "unloading the data keeps it");
    Check(ModelGraphFingerprint(held, links) == model, "loading the data keeps it");

    // Order does not matter.
    std::vector<MLNode> reversed(nodes.rbegin(), nodes.rend());
    std::vector<NodeLink> reversed_links(links.rbegin(), links.rend());
    Check(ModelGraphFingerprint(reversed, reversed_links) == model, "node and link order do not change it");

    Check(IsOutsideTheModel(NodeType::Plot) && IsOutsideTheModel(NodeType::Dashboard) &&
              IsOutsideTheModel(NodeType::MelToAudio) && !IsOutsideTheModel(NodeType::Dense),
          "Plot, Dashboard and Mel to Audio are the nodes a trained model does not depend on");
    {
        // A step's run settings: its own and upstream settings, links and the
        // Data Split; not a node downstream or beside it.
        std::vector<MLNode> g = {Node(1, NodeType::DataInput, "Rows", {{"file_path", "a.csv"}}),
                                 Node(2, NodeType::CoxModel, "Cox", {{"penalizer", "0"}}),
                                 Node(3, NodeType::DataSplit, "Split", {{"seed", "7"}}),
                                 Node(4, NodeType::FilterRows, "Elsewhere", {{"filter", "x > 1"}})};
        const std::vector<NodeLink> wires = {Link(1, 1, 0, 2, 0), Link(2, 2, 0, 3, 0)};
        const uint64_t base = NodeRunSettingsHash(g, wires, 2);
        Check(base != 0 && NodeRunSettingsHash(g, wires, 99) == 0, "a step's settings hash; 0 for no such node");
        auto edited = g;
        edited[3].parameters["filter"] = "x > 2";
        Check(NodeRunSettingsHash(edited, wires, 2) == base, "a node beside it changes nothing");
        edited = g;
        edited[1].parameters["penalizer"] = "0.1";
        Check(NodeRunSettingsHash(edited, wires, 2) != base, "its own setting changes it");
        edited = g;
        edited[0].parameters["file_path"] = "b.csv";
        Check(NodeRunSettingsHash(edited, wires, 2) != base, "an upstream setting changes it");
        edited = g;
        edited[2].parameters["seed"] = "8";
        Check(NodeRunSettingsHash(edited, wires, 2) != base, "the Data Split's seed changes it");
        Check(NodeRunSettingsHash(g, {Link(2, 2, 0, 3, 0)}, 2) != base, "an input unlinked changes it");

        g[1].outputs = {{0, gui::PinType::Tensor, "Dataset", false}};
        g[2].inputs = {{10, gui::PinType::Tensor, "Training Dataset", true},
                       {11, gui::PinType::Tensor, "Validation Dataset", true},
                       {12, gui::PinType::Tensor, "Test Dataset", true}};
        g.push_back(Node(5, NodeType::DataInput, "Validation", {{"file_path", "val.csv"}}));
        g.push_back(Node(6, NodeType::DataInput, "Test", {{"file_path", "test.csv"}}));
        auto supplied = std::vector<NodeLink>{wires.front(), Link(2, 2, 0, 3, 10),
                                              Link(3, 5, 0, 3, 11), Link(4, 6, 0, 3, 12)};
        std::map<int, uint64_t> settings = {{4, 123}};
        SnapshotNodeRunSettings(g, supplied, {1, 2}, settings);
        Check(settings.size() == 3 && settings.at(4) == 123 && settings.at(1) == NodeRunSettingsHash(g, supplied, 1) &&
                  settings.at(2) == NodeRunSettingsHash(g, supplied, 2), "partial snapshot preserves earlier steps");
        const auto previous = settings.at(2);
        const auto unrelated = NodeRunSettingsHash(g, supplied, 4);
        edited = g;
        edited[4].parameters["file_path"] = "changed.csv";
        Check(NodeRunSettingsHash(edited, supplied, 2) != previous &&
                  NodeRunSettingsHash(edited, supplied, 4) == unrelated, "supplied validation affects its training path");
        edited = g;
        edited[5].parameters["file_path"] = "changed.csv";
        Check(NodeRunSettingsHash(edited, supplied, 2) != previous, "supplied test affects its training path");
        g.push_back(Node(7, NodeType::TimeSeriesWindow, "Window"));  // on the split's path: one beside it changes nothing
        supplied.push_back(Link(5, 3, 0, 7, 0));
        edited = g;
        edited[5].parameters["file_path"] = "changed.csv";
        Check(NodeRunSettingsHash(edited, supplied, 2) != NodeRunSettingsHash(g, supplied, 2),
              "an unrelated time-series window does not disconnect supplied inputs");
        auto series = supplied;
        series.push_back(Link(5, 3, 0, 7, 0));
        Check(NodeRunSettingsHash(edited, series, 2) == NodeRunSettingsHash(g, series, 2),
              "time series on the split path use their own split policy");
        g.pop_back();
        edited = g;
        std::swap(edited[2].inputs[1], edited[2].inputs[2]);
        Check(NodeRunSettingsHash(edited, supplied, 2) != previous, "a pin reorder changes role positions");
        Check(ModelGraphFingerprint(edited, supplied) == ModelGraphFingerprint(g, supplied),
              "run-only pin positions leave the persisted model hash format unchanged");
        SnapshotNodeRunSettings(g, supplied, {99}, settings);
        Check(settings.at(99) == 0, "a missing step in a group matches the single-step query");
        std::swap(supplied[2].to_pin, supplied[3].to_pin);
        Check(NodeRunSettingsHash(g, supplied, 2) != previous, "supplied validation and test roles matter");
        supplied.resize(2);
        Check(NodeRunSettingsHash(g, supplied, 2) != previous, "disconnecting supplied rows invalidates the run");
    }

    {
        // An editor's graph: a collapsed recipe keeps its steps apart from
        // the canvas's nodes, and an edit of one must still be seen.
        gui::SubgraphData recipe{};
        recipe.subgraph_node_id = 7;
        recipe.internal_nodes = {Node(20, NodeType::StandardScaler, "Scale", {{"columns", "a"}})};
        const uint64_t canvas = ModelGraphHash(nodes, links);
        const uint64_t whole = EditorGraphHash(nodes, links, {recipe});
        Check(EditorGraphHash(nodes, links, {}) == canvas, "an editor graph without subgraphs hashes as its canvas");
        Check(whole != canvas, "a subgraph's steps are part of the editor graph's hash");
        gui::SubgraphData edited = recipe;
        edited.internal_nodes[0].parameters["columns"] = "b";
        Check(ModelGraphHash(nodes, links) == canvas && EditorGraphHash(nodes, links, {edited}) != whole,
              "an edit of a step inside a subgraph changes it, and not the canvas's hash");
        Check(EditorGraphHash(nodes, links, {recipe}) == whole, "and the same graph hashes the same");
        gui::SubgraphData opened = recipe;
        opened.expanded = true;
        Check(EditorGraphHash(nodes, links, {opened}) != whole, "a subgraph opened on the canvas changes it");
    }

    std::cout << "test_graph_fingerprint: all checks passed\n";
    return 0;
}
