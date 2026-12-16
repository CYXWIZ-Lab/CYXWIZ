// A paired speech Data Input's field pins (TOFIX251 251.13 commit 1): the
// four parts' pins after Dataset, from the node's category on load and every
// sync; a category change removes exactly the parts' pins and names each link
// it removes; a SQL step's removed inputs are named the same way. Links only
// cyxwiz-training-core: the pins are made where the server node loads graphs.

#include "../src/core/graph_document.h"
#include "../src/core/graph_node_factory.h"
#include "../src/core/sql_step_contract.h"

#include <nlohmann/json.hpp>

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

json NodeEntry(int id, gui::NodeType type, const std::string& name, json parameters = json::object()) {
    return {{"id", id}, {"type", static_cast<int>(type)}, {"category", 0}, {"name", name}, {"description", ""},
            {"parameters", std::move(parameters)}, {"pos_x", 0.0}, {"pos_y", 0.0}};
}

json LinkEntry(int id, int from_node, int from_index, int to_node, int to_index) {
    return {{"id", id}, {"from_node", from_node}, {"from_pin", 0}, {"from_pin_index", from_index},
            {"to_node", to_node}, {"to_pin", 0}, {"to_pin_index", to_index}, {"link_type", 0}};
}

// Speech (paired) -> Data Split; text -> Text layer; speaker -> Speaker layer.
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
         NodeEntry(2, gui::NodeType::DataSplit, "Split"), NodeEntry(3, gui::NodeType::Dense, "Text layer"),
         NodeEntry(4, gui::NodeType::Dense, "Speaker layer")});
    document["links"] = json::array({LinkEntry(1, 1, 0, 2, 0), LinkEntry(2, 1, 1, 3, 0), LinkEntry(3, 1, 2, 4, 0)});
    return document;
}

gui::MLNode* NodeById(cyxwiz::GraphDocument& graph, int id) {
    for (auto& node : graph.nodes)
        if (node.id == id) return &node;
    return nullptr;
}

const gui::NodeLink* LinkById(const cyxwiz::GraphDocument& graph, int id) {
    for (const auto& link : graph.links)
        if (link.id == id) return &link;
    return nullptr;
}

std::string PinNames(const std::vector<gui::NodePin>& pins) {
    std::string names;
    for (const auto& pin : pins) names += (names.empty() ? "" : ", ") + pin.name;
    return names;
}

void CheckPinsOnLoad(cyxwiz::GraphDocument& graph) {
    const gui::MLNode& speech = *NodeById(graph, 1);
    Check(PinNames(speech.outputs) == "Dataset, text, speaker, audio, durations",
          "a paired Data Input loads with Dataset then the parts, in order: " + PinNames(speech.outputs));
    Check(speech.outputs.size() == 5 && speech.outputs[0].type == gui::PinType::Dataset &&
              speech.outputs[1].type == gui::PinType::Tensor && speech.outputs[4].type == gui::PinType::Tensor,
          "Dataset stays a Dataset pin; the parts are Tensor pins");
    bool described = true;
    for (size_t i = 1; i < speech.outputs.size(); ++i) described = described && !speech.outputs[i].description.empty();
    Check(described && speech.outputs[1].description.find("Int64 [batch, tokens]") != std::string::npos,
          "each part's pin says its contract on hover");
    const auto* split = LinkById(graph, 1);
    const auto* text = LinkById(graph, 2);
    const auto* speaker = LinkById(graph, 3);
    Check(split && split->from_pin == speech.outputs[0].id, "link 1 (index 0) still leaves from Dataset");
    Check(text && text->from_pin == speech.outputs[1].id, "link 2 (index 1) leaves from text");
    Check(speaker && speaker->from_pin == speech.outputs[2].id, "link 3 (index 2) leaves from speaker");
}

void CheckSync(cyxwiz::GraphDocument& graph) {
    int next_pin_id = graph.next_pin_id;
    gui::MLNode& speech = *NodeById(graph, 1);

    // Nothing changed: the per-frame sync does nothing.
    auto result = gui::SyncParameterDrivenPins(graph.nodes, graph.links, next_pin_id);
    Check(!result.pins_changed && result.removed_links.empty() && graph.links.size() == 3,
          "an unchanged paired Data Input keeps its pins and links");

    // A column setting never removes a pin.
    speech.parameters["speaker_column"] = "";
    speech.parameters["durations"] = "none";
    result = gui::SyncParameterDrivenPins(graph.nodes, graph.links, next_pin_id);
    Check(!result.pins_changed && speech.outputs.size() == 5 && graph.links.size() == 3,
          "no speaker column and no durations: the four parts' pins and their links stay");

    // The category leaves paired speech: the parts' pins and their links go, each link named.
    speech.parameters["file_category"] = "audio";
    const std::string text_in = NodeById(graph, 3)->inputs.front().name;
    const std::string speaker_in = NodeById(graph, 4)->inputs.front().name;
    result = gui::SyncParameterDrivenPins(graph.nodes, graph.links, next_pin_id);
    Check(result.pins_changed && PinNames(speech.outputs) == "Dataset",
          "out of paired speech only Dataset stays: " + PinNames(speech.outputs));
    Check(graph.links.size() == 1 && LinkById(graph, 1) != nullptr, "the Dataset link stays; the parts' links go");
    const std::vector<std::string> expected = {
        "Removed the link 'Speech' text -> 'Text layer' " + text_in +
            " (link #2): 'Speech' no longer gives paired speech",
        "Removed the link 'Speech' speaker -> 'Speaker layer' " + speaker_in +
            " (link #3): 'Speech' no longer gives paired speech"};
    Check(result.removed_links == expected,
          "each removed link is named: " + (result.removed_links.empty() ? std::string("(none)")
                                                                          : result.removed_links.front()));

    // Back to paired speech: the four pins return, new ids, no links.
    const int last_id = next_pin_id;
    speech.parameters["file_category"] = "paired_speech";
    result = gui::SyncParameterDrivenPins(graph.nodes, graph.links, next_pin_id);
    Check(result.pins_changed && result.removed_links.empty() && speech.outputs.size() == 5 &&
              speech.outputs[1].id >= last_id && graph.links.size() == 1,
          "back in paired speech the four pins return, unlinked");
}

// A SQL step's inputs follow its aliases; a removed input's link is named as
// the Data Input's are.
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

// A Data Input with the legacy Data / Labels pins gets no parts' pins.
void CheckLegacyUntouched() {
    int next_pin_id = 1;
    gui::MLNode node;
    node.id = 1;
    node.type = gui::NodeType::DataInput;
    node.name = "Old";
    node.parameters["file_category"] = "paired_speech";
    gui::RebuildDataBoundaryPins(node, /*legacy_contract=*/true, next_pin_id);
    const size_t before = node.outputs.size();
    Check(gui::SyncDataInputFieldPins(node, next_pin_id).empty() && node.outputs.size() == before,
          "a legacy Data Input keeps its pins");
}

}  // namespace

int main() {
    std::cout << "test_data_input_field_pins\n";
    cyxwiz::GraphDocument graph;
    std::string error;
    if (!cyxwiz::ParseGraphDocument(PairedGraph().dump(), graph, error)) {
        std::cout << "  FAIL the paired graph loads: " << error << "\n";
        return 1;
    }
    CheckPinsOnLoad(graph);
    CheckSync(graph);
    CheckSqlRemovalNamed();
    CheckLegacyUntouched();
    std::cout << (g_failures == 0 ? "PASS" : "FAIL") << " (" << g_failures << " failures)\n";
    return g_failures == 0 ? 0 : 1;
}
