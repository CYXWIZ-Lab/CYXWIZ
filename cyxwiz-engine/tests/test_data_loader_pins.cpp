// The pins of a Data Loader are the list it saved (TOFIX222): they load from
// the graph's file before the links find their pins by position, a change of
// the list moves each link with its pin and takes only a removed pin's own, and
// a graph saved without a list is loaded, kept in line and saved as it was.
// What reaches the node never changes them. A SQL step's removed inputs are
// named as a Data Loader's removed pins are.
// Links only cyxwiz-training-core: the server node loads the same graphs.

#include "../src/core/data_parts.h"
#include "../src/core/graph_document.h"
#include "../src/core/graph_node_factory.h"
#include "../src/core/sql_step_contract.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <iostream>
#include <string>
#include <vector>

namespace {

using json = nlohmann::json;
int g_failures = 0;

void Check(bool condition, const std::string& message) {
    std::cout << (condition ? "  [PASS] " : "  [FAIL] ") << message << "\n";
    if (!condition) ++g_failures;
}

constexpr const char* kPins =
    "text: text(text); speaker: category(speaker); audio: sound(file); Labels: category(*label)";

json NodeEntry(int id, gui::NodeType type, const std::string& name, json parameters = json::object()) {
    return {{"id", id}, {"type", static_cast<int>(type)}, {"category", 0}, {"name", name}, {"description", ""},
            {"parameters", std::move(parameters)}, {"pos_x", 0.0}, {"pos_y", 0.0}};
}

json LinkEntry(int id, int from_node, int from_index, int to_node, int to_index) {
    return {{"id", id}, {"from_node", from_node}, {"from_pin", 0}, {"from_pin_index", from_index},
            {"to_node", to_node}, {"to_pin", 0}, {"to_pin_index", to_index}, {"link_type", 0}};
}

// Data Input -> Data Split -> Data Loader; its pin 0 to Dense 4, its pin 1 to
// Dense 5, and with a list pin 2 to Dense 6.
json Graph(const json& loader_parameters, bool third) {
    json parameters = loader_parameters;
    parameters["data_boundary_pin_contract"] = "dataset.v2";
    parameters["batch_size"] = "32";
    json document;
    document["version"] = "2.1";
    document["data_boundary_version"] = 2;
    document["data_validator_contract_version"] = 2;
    document["evaluation_table_contract_version"] = 2;
    document["classical_tree_table_contract_version"] = 2;
    document["nodes"] = json::array(
        {NodeEntry(1, gui::NodeType::DataInput, "Table",
                   {{"file_category", "tabular"}, {"data_boundary_pin_contract", "dataset.v2"}}),
         NodeEntry(2, gui::NodeType::DataSplit, "Split", {{"data_boundary_pin_contract", "dataset.v2"}}),
         NodeEntry(3, gui::NodeType::DataLoader, "Loader", parameters), NodeEntry(4, gui::NodeType::Dense, "A"),
         NodeEntry(5, gui::NodeType::Dense, "B"), NodeEntry(6, gui::NodeType::Dense, "C")});
    document["links"] = json::array({LinkEntry(1, 1, 0, 2, 0), LinkEntry(2, 2, 0, 3, 0), LinkEntry(3, 3, 0, 4, 0),
                                     LinkEntry(4, 3, 1, 5, 0)});
    if (third) document["links"].push_back(LinkEntry(5, 3, 2, 6, 0));
    return document;
}

struct Loaded {
    cyxwiz::GraphDocument graph;
    gui::MLNode& Loader() { return Node(3); }
    gui::MLNode& Node(int id) {
        for (auto& node : graph.nodes)
            if (node.id == id) return node;
        Check(false, "the graph has node " + std::to_string(id));
        return graph.nodes.front();
    }
    // "text>A, speaker>B": the Data Loader's links by the names of their ends.
    std::string Wires() {
        std::string wires;
        for (const auto& link : graph.links)
            for (const auto& pin : Loader().outputs)
                if (pin.id == link.from_pin) wires += (wires.empty() ? "" : ", ") + pin.name + ">" + Node(link.to_node).name;
        return wires;
    }
    std::string Names() {
        std::string names;
        for (const auto& pin : Loader().outputs) names += (names.empty() ? "" : ", ") + pin.name;
        return names;
    }
    std::vector<cyxwiz::DataPin> Pins() {
        std::vector<cyxwiz::DataPin> pins;
        std::string error;
        Check(cyxwiz::ParsePins(Loader().parameters[cyxwiz::kPinsParameter], pins, error), "the saved list reads: " + error);
        return pins;
    }
    std::vector<std::string> Apply(const cyxwiz::PinsChange& change) {
        return gui::ApplyPinsChange(Loader(), change, graph.nodes, graph.links, graph.next_pin_id);
    }
    // As a graph's file holds it: a link by the positions of its pins.
    json Save() {
        json document = Graph(json::object(), false);
        document["nodes"] = json::array();
        document["links"] = json::array();
        for (const auto& node : graph.nodes) document["nodes"].push_back(NodeEntry(node.id, node.type, node.name, node.parameters));
        const auto position = [](const std::vector<gui::NodePin>& pins, int id) {
            for (size_t i = 0; i < pins.size(); ++i)
                if (pins[i].id == id) return static_cast<int>(i);
            return -1;
        };
        for (const auto& link : graph.links)
            document["links"].push_back(LinkEntry(link.id, link.from_node, position(Node(link.from_node).outputs, link.from_pin),
                                                  link.to_node, position(Node(link.to_node).inputs, link.to_pin)));
        return document;
    }
};

Loaded Load(const json& document) {
    Loaded loaded;
    std::string error;
    Check(cyxwiz::ParseGraphDocument(document.dump(), loaded.graph, error), "the graph loads: " + error);
    return loaded;
}

bool Same(const std::vector<gui::NodePin>& a, const std::vector<gui::NodePin>& b) {
    bool same = a.size() == b.size();
    for (size_t i = 0; same && i < a.size(); ++i)
        same = a[i].id == b[i].id && a[i].name == b[i].name && a[i].type == b[i].type &&
               a[i].is_required == b[i].is_required && a[i].description == b[i].description;
    return same;
}

void TestLoad() {
    std::cout << "A graph with a list of pins loads with them\n";
    Loaded loaded = Load(Graph({{"pins", kPins}}, true));
    Check(loaded.Names() == "text, speaker, audio, Labels", "the outputs are the list, in its order: " + loaded.Names());
    Check(loaded.Wires() == "text>A, speaker>B, audio>C", "each link finds its pin by position: " + loaded.Wires());
    const auto& outputs = loaded.Loader().outputs;
    Check(outputs[3].type == gui::PinType::Labels && outputs[0].type == gui::PinType::Tensor,
          "the pin of the label column carries labels, the others tensors");
    Check(outputs[0].description.find("'text'") != std::string::npos && outputs[0].description.find("own length") != std::string::npos,
          "a pin's hover names its column and says that rows have their own length: " + outputs[0].description);
    const auto synced = gui::SyncParameterDrivenPins(loaded.graph.nodes, loaded.graph.links, loaded.graph.next_pin_id);
    Check(!synced.pins_changed && synced.removed_links.empty(), "the sync of every frame changes nothing");
    Check(gui::IsPinContractParameter(loaded.Loader(), cyxwiz::kPinsParameter), "the list is current state, not an unknown setting");

    cyxwiz::GraphDocument older;
    std::string refusal;
    Check(!cyxwiz::ParseGraphDocument(Graph({{"batch_parts", "paired_speech"}}, true).dump(), older, refusal) &&
              refusal.find("put \"pins\" in the place of \"batch_parts\"") != std::string::npos,
          "the four pins of an earlier Engine are refused, with what to write: " + refusal);
    // A list a newer version saved, one with a mistake typed in it, one cut short.
    for (const char* list : {"text: text(text) pad=\"3;5\"; speaker: category(speaker); audio: sound(file); Labels: category(*label)",
                             "text: text(text); speaker: category(speaker, *); audio: sound(file); Labels: category(*label)",
                             "text: text(text); speaker: category(speaker); audio: sound(file"}) {
        Loaded newer = Load(Graph({{"pins", list}}, true));
        Check(newer.Wires() == "text>A, speaker>B, audio>C", std::string("no wire moves with ") + list + ": " + newer.Wires());
        Check(newer.Save()["nodes"][2]["parameters"]["pins"] == list && Load(newer.Save()).Wires() == newer.Wires(), "and it is saved as it was");
    }
    Loaded broken = Load(Graph({{"pins", "(("}}, false));
    Check(broken.Names() == "Data, Labels", "a text without one name gives Data and Labels: " + broken.Names());
    Loaded plugin = Load(Graph({{"pins", "cloud: points(file); Labels: category(*label)"}}, false));
    Check(plugin.Names() == "cloud, Labels" && plugin.Wires() == "cloud>A, Labels>B",
          "a type whose plugin is not there keeps its pin and its wire");
}

void TestChanges() {
    std::cout << "A change of the list keeps every other pin's links\n";
    {
        Loaded g = Load(Graph({{"pins", kPins}}, true));
        cyxwiz::DataPin durations;
        durations.name = "durations";
        durations.type = cyxwiz::kNumberListType;
        durations.columns = {"durations"};
        const auto removed = g.Apply(cyxwiz::AddPin(g.Pins(), durations));
        Check(removed.empty() && g.Names() == "text, speaker, audio, Labels, durations" && g.Wires() == "text>A, speaker>B, audio>C",
              "a new pin goes to the end and no wire moves: " + g.Names());
        Check(g.Pins().size() == 5, "the node saves the new list");
    }
    {
        Loaded g = Load(Graph({{"pins", kPins}}, true));
        const int speaker = g.Loader().outputs[1].id, audio = g.Loader().outputs[2].id;
        const auto removed = g.Apply(cyxwiz::RemovePin(g.Pins(), 0));
        Check(g.Names() == "speaker, audio, Labels" && g.Wires() == "speaker>B, audio>C",
              "a removed pin takes its own link and no other: " + g.Wires());
        Check(g.Loader().outputs[0].id == speaker && g.Loader().outputs[1].id == audio, "the pins that stay keep their ids");
        Check(removed.size() == 1 && removed[0].find("'Loader' text -> 'A'") != std::string::npos &&
                  removed[0].find("no longer gives text") != std::string::npos,
              "the link it takes is named: " + (removed.empty() ? std::string("(none)") : removed[0]));
        const auto synced = gui::SyncParameterDrivenPins(g.graph.nodes, g.graph.links, g.graph.next_pin_id);
        Check(!synced.pins_changed, "the sync finds the pins in line");
    }
    {
        Loaded g = Load(Graph({{"pins", kPins}}, true));
        g.Apply(cyxwiz::MovePin(g.Pins(), 2, 0));
        Check(g.Names() == "audio, text, speaker, Labels" && g.Wires() == "text>A, speaker>B, audio>C",
              "a moved pin takes its link along: " + g.Names() + " | " + g.Wires());
        // Saved by position and loaded again: the same wires.
        Loaded again = Load(g.Save());
        Check(again.Names() == g.Names() && again.Wires() == g.Wires(), "saved and loaded again, the same pins and wires: " + again.Wires());
        Check(again.Save() == g.Save(), "and the file is the same");
    }
    {
        Loaded g = Load(Graph({{"pins", kPins}}, true));
        auto pins = g.Pins();
        pins[1].name = "voice";
        g.Apply({pins, {}, {}});
        Check(g.Wires() == "text>A, voice>B, audio>C", "a renamed pin keeps its wire: " + g.Wires());
    }
    {
        // From Data and Labels, which a node without a list has.
        Loaded g = Load(Graph(json::object(), false));
        const cyxwiz::SetColumns set = {{"a", cyxwiz::kNumbersType, cyxwiz::SetColumn::Known::Stored, true, false},
                                        {"words", cyxwiz::kTextType, cyxwiz::SetColumn::Known::Chosen, true, false},
                                        {"y", cyxwiz::kCategoryType, cyxwiz::SetColumn::Known::Stored, true, true}};
        cyxwiz::DataPin words;
        words.name = "words";
        words.type = cyxwiz::kTextType;
        words.columns = {"words"};
        g.Apply(cyxwiz::AddPin(cyxwiz::DataAndLabels(set), words));
        Check(g.Names() == "Data, Labels, words" && g.Wires() == "Data>A, Labels>B", "a pin added to Data and Labels: " + g.Wires());
        Loaded again = Load(g.Save());
        Check(again.Wires() == g.Wires() && again.Names() == g.Names(), "saved and loaded again, the same");
    }
}

void TestParameterChangedAnotherWay() {
    std::cout << "A preset or a reset that changes the list\n";
    Loaded g = Load(Graph({{"pins", kPins}}, true));
    g.Loader().parameters[cyxwiz::kPinsParameter] = "audio: sound(file); text: text(text)";
    auto synced = gui::SyncParameterDrivenPins(g.graph.nodes, g.graph.links, g.graph.next_pin_id);
    Check(synced.pins_changed && g.Wires() == "text>A, audio>C", "the pins that stay keep their wires by name: " + g.Wires());
    Check(synced.removed_links.size() == 1 && synced.removed_links[0].find("speaker") != std::string::npos,
          "the link of the pin that went is named");
    g.Loader().parameters.erase(cyxwiz::kPinsParameter);
    synced = gui::SyncParameterDrivenPins(g.graph.nodes, g.graph.links, g.graph.next_pin_id);
    Check(synced.pins_changed && g.Names() == "Data, Labels", "without the list the node gives Data and Labels: " + g.Names());
    synced = gui::SyncParameterDrivenPins(g.graph.nodes, g.graph.links, g.graph.next_pin_id);
    Check(!synced.pins_changed, "and a second sync changes nothing");
    // Two pins of one name (typed by hand): each has an id of its own.
    g.Loader().parameters[cyxwiz::kPinsParameter] = "Data: numbers(*); Data: text(text)";
    gui::SyncParameterDrivenPins(g.graph.nodes, g.graph.links, g.graph.next_pin_id);
    Check(g.Loader().outputs.size() == 2 && g.Loader().outputs[0].id != g.Loader().outputs[1].id, "two pins never share an id");
    // A column of each is chosen, by hand again: the wires stay.
    Loaded two = Load(Graph({{"pins", "a: text(x); a: text(y)"}}, false));
    two.Loader().parameters[cyxwiz::kPinsParameter] = "a: text(x2); a: text(y2)";
    synced = gui::SyncParameterDrivenPins(two.graph.nodes, two.graph.links, two.graph.next_pin_id);
    Check(two.Wires() == "a>A, a>B" && synced.removed_links.empty(), "and each keeps its own wire: " + two.Wires());
}

void TestOldGraph() {
    std::cout << "A graph saved without a list is what it was\n";
    for (const bool parts : {false, true}) {
        const json before = Graph(parts ? json{{cyxwiz::kPinsParameter, "text: text(text); speaker: category(speaker); audio: sound(file); durations: number_list(durations) as=int32"}} : json::object(), parts);
        Loaded g = Load(before);
        const auto outputs = g.Loader().outputs;
        if (parts) g.Node(1).parameters["file_category"] = "paired_speech";
        const json loaded = g.Save();
        const auto synced = gui::SyncParameterDrivenPins(g.graph.nodes, g.graph.links, g.graph.next_pin_id);
        Check(!synced.pins_changed && Same(outputs, g.Loader().outputs) && g.Save().dump() == loaded.dump(),
              std::string(parts ? "with the pins of recordings" : "with Data and Labels") + ": nothing changes, byte for byte");
        Check(parts || g.Loader().parameters.count(cyxwiz::kPinsParameter) == 0, "no list is added to it");
        Check(!parts || g.Save()["links"] == before["links"], "its links keep their positions");
    }
}

void TestAnotherSource() {
    std::cout << "The pins are the node's own, whatever reaches it\n";
    for (const bool list : {false, true}) {
        Loaded g = Load(Graph(list ? json{{"pins", kPins}} : json::object(), list));
        const std::string names = g.Names(), wires = g.Wires(), which = list ? "a list" : "Data and Labels";
        const auto outputs = g.Loader().outputs;
        const auto kept = [&](const std::string& when) {
            const auto synced = gui::SyncParameterDrivenPins(g.graph.nodes, g.graph.links, g.graph.next_pin_id);
            Check(!synced.pins_changed && synced.removed_links.empty() && Same(outputs, g.Loader().outputs) && g.Wires() == wires,
                  which + " " + when + ": " + g.Names() + " | " + g.Wires());
        };
        for (const char* category : {"audio", "paired_speech", "images", ""}) {
            g.Node(1).parameters["file_category"] = category;
            kept(std::string("stays with a file of another kind, '") + category + "'");
        }
        std::erase_if(g.graph.links, [](const gui::NodeLink& link) { return link.to_node == 2; });
        kept("stays with no data");
        std::erase_if(g.graph.links, [](const gui::NodeLink& link) { return link.from_node == 3; });
        const auto synced = gui::SyncParameterDrivenPins(g.graph.nodes, g.graph.links, g.graph.next_pin_id);
        Check(!synced.pins_changed && g.Names() == names, "and with none of its pins wired");
        // Copied, it brings its pins.
        std::vector<gui::MLNode> pasted = {g.Loader()};
        std::vector<gui::NodeLink> none;
        Check(!gui::SyncParameterDrivenPins(pasted, none, g.graph.next_pin_id).pins_changed && Same(pasted[0].outputs, outputs), "a copy has the same");
    }
    // The pins of an unmigrated graph's node are not built from a list.
    int next_pin_id = 1;
    std::vector<gui::MLNode> nodes(1);
    nodes[0].id = 1;
    nodes[0].type = gui::NodeType::DataLoader;
    nodes[0].parameters["pins"] = kPins;
    gui::RebuildDataBoundaryPins(nodes[0], /*legacy_contract=*/true, next_pin_id);
    const auto before = nodes[0].outputs;
    std::vector<gui::NodeLink> none;
    Check(!gui::SyncParameterDrivenPins(nodes, none, next_pin_id).pins_changed && Same(before, nodes[0].outputs), "an unmigrated Data Loader keeps its pins");
}

void TestSqlInputRemoved() {
    std::cout << "A SQL step's inputs follow its tables\n";
    int next_node_id = 1, next_pin_id = 1;
    std::vector<gui::MLNode> nodes;
    nodes.push_back(gui::CreateGraphNode(gui::NodeType::DataInput, "Orders", next_node_id, next_pin_id));
    nodes.push_back(gui::CreateGraphNode(gui::NodeType::SQLQuery, "Join", next_node_id, next_pin_id));
    nodes[1].parameters[cyxwiz::kSqlInputAliasesParameter] = "orders, users";
    std::vector<gui::NodeLink> links;
    gui::SyncParameterDrivenPins(nodes, links, next_pin_id);
    Check(nodes[1].inputs.size() == 2 && nodes[1].inputs[1].name == "users", "two tables give two inputs");
    if (nodes[1].inputs.size() != 2) return;
    gui::NodeLink link;
    link.id = 7;
    link.from_node = nodes[0].id;
    link.from_pin = nodes[0].outputs.front().id;
    link.to_node = nodes[1].id;
    link.to_pin = nodes[1].inputs[1].id;
    links.push_back(link);
    nodes[1].parameters[cyxwiz::kSqlInputAliasesParameter] = "orders";
    const auto removed = gui::SyncParameterDrivenPins(nodes, links, next_pin_id).removed_links;
    Check(links.empty() && removed == std::vector<std::string>{"Removed the link 'Orders' Dataset -> 'Join' users (link #7): the query of 'Join' no "
                                                               "longer reads table 'users'"},
          "the link of an input that went is named: " + (removed.empty() ? std::string("(none)") : removed.front()));
}

}  // namespace

int main() {
    std::cout << "test_data_loader_pins\n";
    TestLoad();
    TestChanges();
    TestParameterChangedAnotherWay();
    TestOldGraph();
    TestAnotherSource();
    TestSqlInputRemoved();
    std::cout << (g_failures == 0 ? "PASS" : "FAIL") << " (" << g_failures << " failures)\n";
    return g_failures == 0 ? 0 : 1;
}
