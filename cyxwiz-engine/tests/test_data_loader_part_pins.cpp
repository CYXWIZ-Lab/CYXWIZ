// A paired speech set's parts leave by its Data Loader (TOFIX251 251.13b,
// design 2): the Data Loader's list of pins gives its outputs on
// load (text, speaker, audio, durations, in this order, before the links
// resolve), and the per-frame sync sets it from the Data Input upstream only
// while none of its outputs is linked. Unlinking or replacing the source
// keeps the pins and their wires; a category change applied in the Data
// Input dialog (category_changed) switches every Data Loader it reaches and
// names each link it removes; the Data Split -> Data Loader link survives a
// switch. A SQL step's removed inputs are named the same way. Links only
// cyxwiz-training-core: the pins are made where the server node loads graphs.

#include "../src/core/data_parts.h"
#include "../src/core/graph_document.h"
#include "../src/core/graph_node_factory.h"
#include "../src/core/sql_step_contract.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

namespace {

using json = nlohmann::json;
int g_failures = 0;

void Check(bool condition, const std::string& message) {
    if (!condition) {
        std::cout << "  FAIL " << message << "\n";
        ++g_failures;
    }
}

const std::string kRecordingPins = cyxwiz::PinsText(cyxwiz::RecordingPins({"file", "text", "speaker", "durations"}));

json NodeEntry(int id, gui::NodeType type, const std::string& name, json parameters = json::object()) {
    return {{"id", id}, {"type", static_cast<int>(type)}, {"category", 0}, {"name", name}, {"description", ""},
            {"parameters", std::move(parameters)}, {"pos_x", 0.0}, {"pos_y", 0.0}};
}

json LinkEntry(int id, int from_node, int from_index, int to_node, int to_index) {
    return {{"id", id}, {"from_node", from_node}, {"from_pin", 0}, {"from_pin_index", from_index},
            {"to_node", to_node}, {"to_pin", 0}, {"to_pin_index", to_index}, {"link_type", 0}};
}

// Speech (paired) -> Split -> Loader (the parts); text -> Text layer;
// speaker -> Speaker layer.
json PairedGraph() {
    json document;
    document["version"] = "2.1";
    document["data_boundary_version"] = 2;
    document["data_validator_contract_version"] = 2;
    document["evaluation_table_contract_version"] = 2;
    document["classical_tree_table_contract_version"] = 2;
    document["nodes"] = json::array(
        {NodeEntry(1, gui::NodeType::DataInput, "Speech",
                   {{"file_category", "paired_speech"}, {"data_boundary_pin_contract", "dataset.v2"},
                    {"speaker_column", "speaker"}}),
         NodeEntry(2, gui::NodeType::DataSplit, "Split", {{"data_boundary_pin_contract", "dataset.v2"}}),
         NodeEntry(3, gui::NodeType::DataLoader, "Loader",
                   {{"data_boundary_pin_contract", "dataset.v2"},
                    {cyxwiz::kPinsParameter, kRecordingPins}}),
         NodeEntry(4, gui::NodeType::Dense, "Text layer"), NodeEntry(5, gui::NodeType::Dense, "Speaker layer")});
    document["links"] = json::array({LinkEntry(1, 1, 0, 2, 0), LinkEntry(2, 2, 0, 3, 0), LinkEntry(3, 3, 0, 4, 0),
                                     LinkEntry(4, 3, 1, 5, 0)});
    return document;
}

cyxwiz::GraphDocument Load(const json& document) {
    cyxwiz::GraphDocument graph;
    std::string error;
    if (!cyxwiz::ParseGraphDocument(document.dump(), graph, error)) Check(false, "the graph loads: " + error);
    return graph;
}

gui::MLNode* NodeById(std::vector<gui::MLNode>& nodes, int id) {
    for (auto& node : nodes)
        if (node.id == id) return &node;
    return nullptr;
}

const gui::NodeLink* LinkById(const std::vector<gui::NodeLink>& links, int id) {
    for (const auto& link : links)
        if (link.id == id) return &link;
    return nullptr;
}

std::string PinNames(const std::vector<gui::NodePin>& pins) {
    std::string names;
    for (const auto& pin : pins) names += (names.empty() ? "" : ", ") + pin.name;
    return names;
}

void AddLink(std::vector<gui::NodeLink>& links, int id, const gui::MLNode& from, size_t from_index,
             const gui::MLNode& to, size_t to_index) {
    gui::NodeLink link;
    link.id = id;
    link.from_node = from.id;
    link.from_pin = from.outputs.at(from_index).id;
    link.to_node = to.id;
    link.to_pin = to.inputs.at(to_index).id;
    links.push_back(link);
}

void RemoveLinksFrom(std::vector<gui::NodeLink>& links, int node_id) {
    links.erase(std::remove_if(links.begin(), links.end(),
                               [node_id](const gui::NodeLink& link) { return link.from_node == node_id; }),
                links.end());
}

gui::MLNode NewNode(gui::NodeType type, const std::string& name, int id, int& next_pin_id) {
    int next_node_id = id;
    gui::MLNode node = gui::CreateGraphNode(type, name, next_node_id, next_pin_id);
    node.id = id;
    return node;
}

// On load: the Data Loader's parts from its parameter, in order, before the
// links resolve by index; the Data Input gives Dataset only.
void CheckPinsOnLoad() {
    cyxwiz::GraphDocument graph = Load(PairedGraph());
    const gui::MLNode& speech = *NodeById(graph.nodes, 1);
    const gui::MLNode& loader = *NodeById(graph.nodes, 3);
    Check(PinNames(speech.outputs) == "Dataset", "the paired Data Input gives Dataset only: " + PinNames(speech.outputs));
    Check(PinNames(loader.outputs) == "text, speaker, audio, durations",
          "the Data Loader loads with the four parts, in order: " + PinNames(loader.outputs));
    Check(PinNames(loader.inputs) == "Partitions" && loader.inputs.front().type == gui::PinType::Dataset,
          "its input stays Partitions");
    bool tensors = loader.outputs.size() == 4, described = true;
    for (const auto& pin : loader.outputs) {
        tensors = tensors && pin.type == gui::PinType::Tensor && !pin.is_required;
        described = described && !pin.description.empty();
    }
    Check(tensors, "the parts are optional Tensor pins");
    Check(described && loader.outputs[2].description.find("Sound") != std::string::npos && loader.outputs[2].description.find("'file'") != std::string::npos,
          "each pin says what it reads on hover: " + loader.outputs[2].description);
    const auto* text = LinkById(graph.links, 3);
    const auto* speaker = LinkById(graph.links, 4);
    Check(text && text->from_pin == loader.outputs[0].id, "link 3 (index 0) leaves from text");
    Check(speaker && speaker->from_pin == loader.outputs[1].id, "link 4 (index 1) leaves from speaker");

    // Without the parameter: Data and Labels, whatever is upstream.
    json plain = PairedGraph();
    plain["nodes"][2]["parameters"].erase(std::string(cyxwiz::kPinsParameter));
    plain["links"] = json::array({LinkEntry(1, 1, 0, 2, 0), LinkEntry(2, 2, 0, 3, 0)});
    cyxwiz::GraphDocument without = Load(plain);
    Check(PinNames(NodeById(without.nodes, 3)->outputs) == "Data, Labels",
          "a Data Loader without a list loads with Data and Labels");
}

// The per-frame sync: a fixed point; a column setting, an unlinked or
// replaced source keep the pins and their wires; an unwired Data Loader
// follows its source; a wired one keeps its pins.
void CheckSync() {
    cyxwiz::GraphDocument graph = Load(PairedGraph());
    auto& nodes = graph.nodes;
    auto& links = graph.links;
    int next_pin_id = graph.next_pin_id;
    const auto loader_pins = [&] { return PinNames(NodeById(nodes, 3)->outputs); };
    const int partitions = NodeById(nodes, 3)->inputs.front().id;

    auto result = gui::SyncParameterDrivenPins(nodes, links, next_pin_id);
    Check(!result.pins_changed && result.removed_links.empty() && links.size() == 4,
          "an unchanged graph: the sync does nothing");

    NodeById(nodes, 1)->parameters["speaker_column"] = "";
    NodeById(nodes, 1)->parameters["audio_durations"] = "align";
    result = gui::SyncParameterDrivenPins(nodes, links, next_pin_id);
    Check(!result.pins_changed && loader_pins() == "text, speaker, audio, durations" && links.size() == 4,
          "a column setting never removes a pin or a link");

    // Unlink the source: no Data Input reaches the Data Loader, which keeps
    // its parts and wires; re-linked, nothing changes.
    RemoveLinksFrom(links, 1);
    result = gui::SyncParameterDrivenPins(nodes, links, next_pin_id);
    Check(!result.pins_changed && loader_pins() == "text, speaker, audio, durations" && links.size() == 3,
          "unlinked upstream: the parts and their wires stay");
    AddLink(links, 1, *NodeById(nodes, 1), 0, *NodeById(nodes, 2), 0);
    result = gui::SyncParameterDrivenPins(nodes, links, next_pin_id);
    Check(!result.pins_changed && links.size() == 4, "re-linked: nothing changes");

    // Replace the source with a table, parts wired: kept (Compile names it).
    RemoveLinksFrom(links, 1);
    nodes.push_back(NewNode(gui::NodeType::DataInput, "Table", 6, next_pin_id));
    NodeById(nodes, 6)->parameters["file_category"] = "tabular";
    AddLink(links, 5, *NodeById(nodes, 6), 0, *NodeById(nodes, 2), 0);
    result = gui::SyncParameterDrivenPins(nodes, links, next_pin_id);
    Check(!result.pins_changed && result.removed_links.empty() && loader_pins() == "text, speaker, audio, durations" &&
              links.size() == 4,
          "a table linked in while the parts are wired: the parts and their wires stay");

    // Unwired it keeps them too: a table may have pins of these names, and its
    // list is the node's own. Apply on the table gives Data and Labels, the Data
    // Split -> Data Loader link kept.
    RemoveLinksFrom(links, 3);
    result = gui::SyncParameterDrivenPins(nodes, links, next_pin_id);
    Check(!result.pins_changed && loader_pins() == "text, speaker, audio, durations", "a table linked in never takes a list away");
    result = gui::SyncParameterDrivenPins(nodes, links, next_pin_id, /*category_changed=*/6);
    Check(result.pins_changed && result.removed_links.empty() && loader_pins() == "Data, Labels" &&
              NodeById(nodes, 3)->parameters.count(cyxwiz::kPinsParameter) == 0,
          "applied, the Data Loader gives Data and Labels for a table: " + loader_pins());
    Check(NodeById(nodes, 3)->inputs.front().id == partitions && LinkById(links, 2) != nullptr &&
              LinkById(links, 2)->to_pin == partitions,
          "the Data Split -> Data Loader link survives the switch");
    result = gui::SyncParameterDrivenPins(nodes, links, next_pin_id);
    Check(!result.pins_changed, "a second sync changes nothing");

    // Back to the paired source, Data wired: kept; unwired, the parts.
    RemoveLinksFrom(links, 6);
    AddLink(links, 6, *NodeById(nodes, 1), 0, *NodeById(nodes, 2), 0);
    AddLink(links, 7, *NodeById(nodes, 3), 0, *NodeById(nodes, 4), 0);
    result = gui::SyncParameterDrivenPins(nodes, links, next_pin_id);
    Check(!result.pins_changed && loader_pins() == "Data, Labels" && LinkById(links, 7) != nullptr,
          "a paired source linked in while Data is wired: Data, Labels and the wire stay");
    RemoveLinksFrom(links, 3);
    const int last_id = next_pin_id;
    result = gui::SyncParameterDrivenPins(nodes, links, next_pin_id);
    Check(result.pins_changed && loader_pins() == "text, speaker, audio, durations" &&
              NodeById(nodes, 3)->outputs.front().id >= last_id &&
              NodeById(nodes, 3)->parameters.count(cyxwiz::kPinsParameter) == 1,
          "unwired, a pin a column, with new ids and the list saved: " + loader_pins());
}

// The dialog's Apply changes the category (category_changed): every Data
// Loader the Data Input reaches switches even when wired, and each link it
// removes is named; a Data Loader it does not reach stays.
void CheckCategoryChange() {
    cyxwiz::GraphDocument graph = Load(PairedGraph());
    auto& nodes = graph.nodes;
    auto& links = graph.links;
    int next_pin_id = graph.next_pin_id;
    // Another Data Loader the Data Input does not reach keeps its parts.
    nodes.push_back(NewNode(gui::NodeType::DataLoader, "Other", 7, next_pin_id));
    NodeById(nodes, 7)->parameters[cyxwiz::kPinsParameter] = kRecordingPins;
    gui::BuildDataLoaderOutputs(*NodeById(nodes, 7), next_pin_id);
    const std::string text_in = NodeById(nodes, 4)->inputs.front().name;
    const std::string speaker_in = NodeById(nodes, 5)->inputs.front().name;

    NodeById(nodes, 1)->parameters["file_category"] = "audio";
    auto result = gui::SyncParameterDrivenPins(nodes, links, next_pin_id);
    Check(!result.pins_changed && links.size() == 4, "the every-frame sync keeps the wired parts");
    result = gui::SyncParameterDrivenPins(nodes, links, next_pin_id, /*category_changed=*/1);
    Check(result.pins_changed && PinNames(NodeById(nodes, 3)->outputs) == "Data, Labels",
          "Apply out of paired speech: the Data Loader gives Data and Labels: " +
              PinNames(NodeById(nodes, 3)->outputs));
    Check(links.size() == 2 && LinkById(links, 1) && LinkById(links, 2),
          "the parts' links go; Data Input -> Data Split -> Data Loader stay");
    const std::vector<std::string> out = {
        "Removed the link 'Loader' text -> 'Text layer' " + text_in + " (link #3): 'Speech' no longer gives "
        "recordings with their texts",
        "Removed the link 'Loader' speaker -> 'Speaker layer' " + speaker_in + " (link #4): 'Speech' no longer gives "
        "recordings with their texts"};
    Check(result.removed_links == out, "each removed link is named: " +
                                           (result.removed_links.empty() ? std::string("(none)")
                                                                         : result.removed_links.front()));
    Check(PinNames(NodeById(nodes, 7)->outputs) == "text, speaker, audio, durations",
          "a Data Loader the Data Input does not reach keeps its parts");

    AddLink(links, 8, *NodeById(nodes, 3), 0, *NodeById(nodes, 4), 0);
    NodeById(nodes, 1)->parameters["file_category"] = "paired_speech";
    result = gui::SyncParameterDrivenPins(nodes, links, next_pin_id, /*category_changed=*/1);
    const std::vector<std::string> in = {"Removed the link 'Loader' Data -> 'Text layer' " + text_in +
                                         " (link #8): 'Speech' now gives recordings with their texts, which have "
                                         "pins of their own"};
    Check(result.removed_links == in && links.size() == 2 &&
              PinNames(NodeById(nodes, 3)->outputs) == "text, speaker, audio, durations",
          "Apply into paired speech: the Data link removed and named, the four parts given: " +
              (result.removed_links.empty() ? std::string("(none)") : result.removed_links.front()));
    result = gui::SyncParameterDrivenPins(nodes, links, next_pin_id, /*category_changed=*/1);
    Check(!result.pins_changed && result.removed_links.empty(), "applied again, nothing changes");
}

// Data Input -> Data Loader straight, no Data Split; a copied Data Loader
// (paste, duplicate) carries its parameter and pins.
void CheckStraightAndCopy() {
    int next_pin_id = 1;
    std::vector<gui::MLNode> nodes;
    std::vector<gui::NodeLink> links;
    nodes.push_back(NewNode(gui::NodeType::DataInput, "Speech", 1, next_pin_id));
    nodes.back().parameters["file_category"] = "paired_speech";
    gui::RebuildDataBoundaryPins(nodes.back(), /*legacy_contract=*/false, next_pin_id);
    nodes.push_back(NewNode(gui::NodeType::DataLoader, "Loader", 2, next_pin_id));
    gui::RebuildDataBoundaryPins(nodes.back(), /*legacy_contract=*/false, next_pin_id);
    AddLink(links, 1, nodes[0], 0, nodes[1], 0);
    auto result = gui::SyncParameterDrivenPins(nodes, links, next_pin_id);
    Check(result.pins_changed && PinNames(nodes[1].outputs) == "text, speaker, audio, durations",
          "linked straight from a paired Data Input, an unwired Data Loader gives the parts: " +
              PinNames(nodes[1].outputs));

    gui::MLNode copy = nodes[1];
    copy.id = 3;
    std::vector<gui::MLNode> pasted = {copy};
    std::vector<gui::NodeLink> none;
    result = gui::SyncParameterDrivenPins(pasted, none, next_pin_id);
    Check(!result.pins_changed && PinNames(pasted[0].outputs) == "text, speaker, audio, durations",
          "a copied Data Loader keeps its parts with no source");
}

// A SQL step's inputs follow its aliases; a removed input's link is named as
// a Data Loader's are.
void CheckSqlRemovalNamed() {
    int next_node_id = 1, next_pin_id = 1;
    std::vector<gui::MLNode> nodes;
    nodes.push_back(gui::CreateGraphNode(gui::NodeType::DataInput, "Orders", next_node_id, next_pin_id));
    nodes.push_back(gui::CreateGraphNode(gui::NodeType::SQLQuery, "Join", next_node_id, next_pin_id));
    nodes[1].parameters[cyxwiz::kSqlInputAliasesParameter] = "orders, users";
    std::vector<gui::NodeLink> links;
    gui::SyncParameterDrivenPins(nodes, links, next_pin_id);
    Check(nodes[1].inputs.size() == 2 && nodes[1].inputs[1].name == "users", "two aliases give two inputs");
    gui::NodeLink link;
    link.id = 7;
    link.from_node = nodes[0].id;
    link.from_pin = nodes[0].outputs.front().id;
    link.to_node = nodes[1].id;
    link.to_pin = nodes[1].inputs[1].id;
    links.push_back(link);
    nodes[1].parameters[cyxwiz::kSqlInputAliasesParameter] = "orders";
    const auto result = gui::SyncParameterDrivenPins(nodes, links, next_pin_id);
    Check(links.empty() && result.removed_links.size() == 1 &&
              result.removed_links.front() ==
                  "Removed the link 'Orders' Dataset -> 'Join' users (link #7): the query of 'Join' no longer reads "
                  "table 'users'",
          "a SQL step's removed input names its link: " +
              (result.removed_links.empty() ? std::string("(none)") : result.removed_links.front()));
}

// A Data Loader with the legacy Data / Labels pins gets no parts, whatever
// is upstream.
void CheckLegacyUntouched() {
    int next_pin_id = 1;
    std::vector<gui::MLNode> nodes(2);
    nodes[0].id = 1;
    nodes[0].type = gui::NodeType::DataInput;
    nodes[0].name = "Speech";
    nodes[0].parameters["file_category"] = "paired_speech";
    gui::RebuildDataBoundaryPins(nodes[0], /*legacy_contract=*/true, next_pin_id);
    nodes[1].id = 2;
    nodes[1].type = gui::NodeType::DataLoader;
    nodes[1].name = "Old";
    gui::RebuildDataBoundaryPins(nodes[1], /*legacy_contract=*/true, next_pin_id);
    std::vector<gui::NodeLink> links;
    AddLink(links, 1, nodes[0], 0, nodes[1], 0);
    const std::string before = PinNames(nodes[1].outputs);
    const auto result = gui::SyncParameterDrivenPins(nodes, links, next_pin_id, /*category_changed=*/1);
    Check(!result.pins_changed && PinNames(nodes[1].outputs) == before && links.size() == 1,
          "a legacy Data Loader keeps its pins");
}

}  // namespace

int main() {
    std::cout << "test_data_loader_part_pins\n";
    CheckPinsOnLoad();
    CheckSync();
    CheckCategoryChange();
    CheckStraightAndCopy();
    CheckSqlRemovalNamed();
    CheckLegacyUntouched();
    std::cout << (g_failures == 0 ? "PASS" : "FAIL") << " (" << g_failures << " failures)\n";
    return g_failures == 0 ? 0 : 1;
}
