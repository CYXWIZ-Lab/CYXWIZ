// Inputs a user adds, names and removes (TOFIX145): the names in a node's
// parameters, the pins that follow them, the free pin's id, and what
// Properties says. The SQL step declares them; a made-up declaration shows the
// code asks the declaration and not the node type.
#include "../src/core/graph_document.h"
#include "../src/core/graph_node_factory.h"
#include "../src/core/named_inputs.h"
#include "../src/core/named_inputs_presentation.h"
#include "../src/core/node_metadata_registry.h"
#include "../src/core/sql_step_contract.h"

#include <nlohmann/json.hpp>

#include <iostream>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace {

int failures = 0;
int checks = 0;

void Check(bool condition, const std::string& message) {
    ++checks;
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        ++failures;
    }
}

void CheckText(const std::string& got, const std::string& wanted, const std::string& what) {
    Check(got == wanted, what + ": got \"" + got + "\", wanted \"" + wanted + "\"");
}

using Parameters = std::map<std::string, std::string>;
using cyxwiz::kSqlNamedInputs;

std::string Joined(const std::vector<std::string>& names) {
    std::string out;
    for (const auto& name : names) out += (out.empty() ? "" : "|") + name;
    return out;
}

std::string Names(const Parameters& parameters, const cyxwiz::NamedInputsDefinition& inputs = kSqlNamedInputs) {
    return Joined(cyxwiz::NamedInputNames(parameters, inputs));
}

std::string PinNames(const gui::MLNode& node) {
    std::string out;
    for (const auto& pin : node.inputs) out += (out.empty() ? "" : "|") + pin.name;
    return out;
}

// Two or more inputs, all of them in one list, any name allowed.
constexpr cyxwiz::NamedInputsDefinition kParts{
    .list_parameter = "parts",
    .default_name = "first",
    .new_name_prefix = "part",
    .min_count = 2,
    .max_count = 3,
};

void CheckReading() {
    CheckText(Names({}), "input", "nothing set");
    CheckText(Names({{"input_alias", " documents "}, {"input_aliases", ""}}), "documents", "one name, before the list");
    CheckText(Names({{"input_alias", "documents"}, {"input_aliases", " a , b,"}}), "a|b", "the list wins");
    CheckText(Names({{"input_aliases", "only"}}), "only", "a list of one");
    CheckText(Names({}, kParts), "first|part2", "the smallest count is there from the start");
}

void CheckAdding() {
    Parameters p{{"input_alias", "input"}, {"input_aliases", ""}};
    CheckText(cyxwiz::AddNamedInput(p, kSqlNamedInputs), "", "the second input");
    CheckText(Names(p), "input|input2", "names after one");
    CheckText(p["input_aliases"], "input, input2", "two names are saved as the list");
    for (int i = 0; i < 6; ++i) CheckText(cyxwiz::AddNamedInput(p, kSqlNamedInputs), "", "up to the limit");
    CheckText(Names(p), "input|input2|input3|input4|input5|input6|input7|input8", "eight inputs");
    const Parameters full = p;
    CheckText(cyxwiz::AddNamedInput(p, kSqlNamedInputs),
              "A step takes at most 8 inputs. Join some of them in a step before this one.", "the ninth is refused");
    Check(p == full, "a refusal changes nothing");

    Parameters taken{{"input_aliases", "orders, INPUT2, input4"}};
    cyxwiz::AddNamedInput(taken, kSqlNamedInputs);
    cyxwiz::AddNamedInput(taken, kSqlNamedInputs);
    CheckText(Names(taken), "orders|INPUT2|input4|input3|input5", "taken names are skipped, in either case");
}

void CheckRenaming() {
    Parameters p{{"input_alias", "input"}};
    CheckText(cyxwiz::RenameNamedInput(p, kSqlNamedInputs, 0, " orders "), "", "one input renamed");
    CheckText(p["input_alias"], "orders", "one name is saved on its own");
    Check(p.count("input_aliases") == 0, "a rename makes no list");

    p = {{"input_aliases", "orders, customers"}};
    CheckText(cyxwiz::RenameNamedInput(p, kSqlNamedInputs, 1, "people"), "", "the second renamed");
    CheckText(Names(p), "orders|people", "only the second");
    CheckText(cyxwiz::RenameNamedInput(p, kSqlNamedInputs, 1, "PEOPLE"), "", "its own name in capitals");
    const Parameters before = p;
    CheckText(cyxwiz::RenameNamedInput(p, kSqlNamedInputs, 1, "  "), "Type a name for the input.", "empty");
    CheckText(cyxwiz::RenameNamedInput(p, kSqlNamedInputs, 1, "orders"), "Another input is already called 'orders'.",
              "taken");
    CheckText(cyxwiz::RenameNamedInput(p, kSqlNamedInputs, 1, "Orders"),
              "Another input is already called 'orders'. Upper and lower case count as the same.", "taken in capitals");
    CheckText(cyxwiz::RenameNamedInput(p, kSqlNamedInputs, 1, "1st"),
              "The input name '1st' must start with a letter or underscore.", "a digit first");
    CheckText(cyxwiz::RenameNamedInput(p, kSqlNamedInputs, 1, "my table"),
              "The input name 'my table' may only contain letters, digits and underscores.", "a blank inside");
    CheckText(cyxwiz::RenameNamedInput(p, kSqlNamedInputs, 1, "a, b"),
              "The input name 'a, b' may only contain letters, digits and underscores.", "a list is not one name");
    CheckText(cyxwiz::RenameNamedInput(p, kSqlNamedInputs, 5, "x"), "This input is no longer there.", "no such input");
    Check(p == before, "a refused name changes nothing");

    Parameters parts{{"parts", "a, b"}};
    CheckText(cyxwiz::RenameNamedInput(parts, kParts, 0, "x, y"), "", "a declaration without name rules");
    CheckText(Names(parts, kParts), "x, y|b", "and a comma inside a name reads back");
}

void CheckRemoving() {
    Parameters p{{"input_alias", "input"}, {"input_aliases", "a, b, c"}};
    CheckText(cyxwiz::RemoveNamedInput(p, kSqlNamedInputs, 1), "", "the middle one");
    CheckText(Names(p), "a|c", "the others keep their names");
    CheckText(cyxwiz::RemoveNamedInput(p, kSqlNamedInputs, 0), "", "the first one");
    CheckText(Names(p), "c", "one is left");
    CheckText(p["input_alias"] + "/" + p["input_aliases"], "c/", "one name is saved on its own again");
    CheckText(cyxwiz::RemoveNamedInput(p, kSqlNamedInputs, 0), "A step needs at least one input.", "the last one stays");
    CheckText(Names(p), "c", "and nothing changed");

    Parameters parts;
    CheckText(cyxwiz::RemoveNamedInput(parts, kParts, 0), "A step needs at least 2 inputs.", "another smallest count");
}

void CheckDeclaration() {
    const auto* sql = cyxwiz::NamedInputsOf(gui::NodeType::SQLQuery);
    Check(sql == &kSqlNamedInputs, "the SQL step declares its inputs");
    Check(cyxwiz::NamedInputsOf(gui::NodeType::Dense) == nullptr, "a layer's input is fixed");
    Check(cyxwiz::NamedInputsOf(gui::NodeType::Concatenate) == nullptr, "a merge node keeps its one open pin");
}

void CheckPins() {
    int next_node_id = 1, next_pin_id = 1;
    std::vector<gui::MLNode> nodes;
    for (const char* name : {"Orders", "Customers", "Regions"})
        nodes.push_back(gui::CreateGraphNode(gui::NodeType::DataInput, name, next_node_id, next_pin_id));
    nodes.push_back(gui::CreateGraphNode(gui::NodeType::SQLQuery, "Join", next_node_id, next_pin_id));
    gui::MLNode& step = nodes[3];
    std::vector<gui::NodeLink> links;
    gui::SyncParameterDrivenPins(nodes, links, next_pin_id);
    CheckText(PinNames(step), "input", "a new step has one input");
    const int first = step.inputs.front().id;

    step.parameters["input_aliases"] = "orders, customers, regions";
    gui::SyncParameterDrivenPins(nodes, links, next_pin_id);
    CheckText(PinNames(step), "orders|customers|regions", "one pin a name");
    Check(step.inputs[0].id == first, "a rename keeps the pin");
    Check(step.inputs[1].type == gui::PinType::Dataset && step.inputs[1].is_input, "an added pin takes a table");
    CheckText(step.inputs[0].description, "Table named 'orders' inside the query", "a renamed pin says its new name");
    const int customers = step.inputs[1].id, regions = step.inputs[2].id;
    for (int i = 0; i < 3; ++i) {
        gui::NodeLink link;
        link.id = i + 1;
        link.from_node = nodes[static_cast<size_t>(i)].id;
        link.from_pin = nodes[static_cast<size_t>(i)].outputs.front().id;
        link.to_node = step.id;
        link.to_pin = step.inputs[static_cast<size_t>(i)].id;
        links.push_back(link);
    }

    // The middle one, as the Remove button does it.
    auto nodes_before = nodes;
    gui::RemovedPin removed;
    CheckText(gui::RemoveNamedInput(step, 1, removed), "", "remove the middle input");
    Check(removed.id == customers && removed.name == "customers" && removed.is_input, "it names the pin that went");
    CheckText(PinNames(step), "orders|regions", "the others stay");
    Check(step.inputs[0].id == first && step.inputs[1].id == regions, "on the pins they had");
    std::erase_if(links, [&](const gui::NodeLink& link) { return link.to_pin == removed.id; });
    const int pins_made = next_pin_id;
    const auto after = gui::SyncParameterDrivenPins(nodes, links, next_pin_id);
    Check(!after.pins_changed && after.removed_links.empty() && next_pin_id == pins_made, "nothing is left to sync");
    Check(links.size() == 2 && links[1].from_node == nodes[2].id && links[1].to_pin == regions,
          "Regions still feeds regions");

    // The same list typed into the settings.
    nodes = nodes_before;
    gui::MLNode& typed = nodes[3];
    typed.parameters["input_aliases"] = "orders, regions";
    links.clear();
    const auto pins = gui::SyncNamedInputPins(typed, next_pin_id);
    Check(pins.size() == 1 && pins.front().id == customers, "a name left out of the list takes its own pin");
    Check(typed.inputs.size() == 2 && typed.inputs[1].id == regions, "and no other");
    // A shorter list of other names says nothing about which input went.
    typed.parameters["input_aliases"] = "sales";
    gui::SyncNamedInputPins(typed, next_pin_id);
    Check(typed.inputs.size() == 1 && typed.inputs[0].id == first, "the last ones go when the names changed too");
    CheckText(PinNames(typed), "sales", "with the new name");

    CheckText(gui::RemoveNamedInput(typed, 0, removed), "A step needs at least one input.", "the last input stays");
    Check(typed.inputs.size() == 1, "with its pin");
    CheckText(gui::RemoveNamedInput(nodes[0], 0, removed), "The inputs of 'Orders' are fixed.", "another node type");

    // More names than the limit: pins up to it, and removing one lets the
    // name that had none have its pin.
    typed.parameters["input_aliases"] = "a, b, c, d, e, f, g, h, i";
    gui::SyncNamedInputPins(typed, next_pin_id);
    Check(typed.inputs.size() == cyxwiz::kSqlMaxInputs, "no pin over the limit");
    CheckText(gui::RemoveNamedInput(typed, 1, removed), "", "one of nine removed");
    gui::SyncNamedInputPins(typed, next_pin_id);
    CheckText(PinNames(typed), "a|c|d|e|f|g|h|i", "the ninth has a pin now");
}

// A saved graph brings each link back to its named input.
void CheckLoading() {
    using json = nlohmann::json;
    const auto node = [](int id, gui::NodeType type, const std::string& name, json parameters) {
        return json{{"id", id}, {"type", static_cast<int>(type)}, {"category", 0}, {"name", name},
                    {"description", ""}, {"parameters", std::move(parameters)}, {"pos_x", 0.0}, {"pos_y", 0.0}};
    };
    const auto link = [](int id, int from, int to_index) {
        return json{{"id", id}, {"from_node", from}, {"from_pin", 0}, {"from_pin_index", 0},
                    {"to_node", 3}, {"to_pin", 0}, {"to_pin_index", to_index}, {"link_type", 0}};
    };
    json document;
    document["version"] = "2.1";
    document["data_boundary_version"] = 2;
    document["data_validator_contract_version"] = 2;
    document["evaluation_table_contract_version"] = 2;
    document["classical_tree_table_contract_version"] = 2;
    document["nodes"] = json::array(
        {node(1, gui::NodeType::DataInput, "Orders", {{"data_boundary_pin_contract", "dataset.v2"}}),
         node(2, gui::NodeType::DataInput, "Regions", {{"data_boundary_pin_contract", "dataset.v2"}}),
         node(3, gui::NodeType::SQLQuery, "Join",
              {{"sql_contract_version", "1"}, {"query", "SELECT 1"}, {"input_aliases", "orders, regions"}})});
    document["links"] = json::array({link(1, 1, 0), link(2, 2, 1)});
    cyxwiz::GraphDocument graph;
    std::string error;
    if (!cyxwiz::ParseGraphDocument(document.dump(), graph, error)) {
        Check(false, "the graph loads: " + error);
        return;
    }
    const auto& step = graph.nodes.back();
    CheckText(PinNames(step), "orders|regions", "a loaded step has its inputs");
    Check(graph.links.size() == 2 && step.inputs.size() == 2 && graph.links[1].to_pin == step.inputs[1].id,
          "and the second link its pin");
}

void CheckFreePin() {
    for (const int node : {0, 1, 57, 100000}) {
        const int pin = cyxwiz::FreeInputPinId(node);
        Check(pin < -1, "a free pin has no real pin's id");
        Check(cyxwiz::NodeOfFreeInputPin(pin) == node, "and knows its node");
    }
    Check(cyxwiz::NodeOfFreeInputPin(-1) == -1 && cyxwiz::NodeOfFreeInputPin(0) == -1 &&
              cyxwiz::NodeOfFreeInputPin(12) == -1,
          "a real pin, or none, is no free pin");
}

void CheckPresentation() {
    using cyxwiz::named_inputs::BuildView;
    CheckText(cyxwiz::named_inputs::SourceName("DataInput", "Orders"), "Data Input \"Orders\"", "a step's name");

    auto view = BuildView(kSqlNamedInputs, {"orders", "customers", "regions"},
                          {{2, "SQLQuery", "Clean", -1}, {0, "DataInput", "Orders", 12480}}, "");
    CheckText(view.count, "3 of 8 inputs", "the count");
    Check(view.rows.size() == 3 && view.error.empty(), "one row an input");
    CheckText(view.rows[0].name, "orders", "its name");
    CheckText(view.rows[0].source, "from Data Input \"Orders\"  12,480 rows", "where it comes from");
    Check(view.rows[0].connected && !view.rows[1].connected && view.rows[2].connected, "which are connected");
    CheckText(view.rows[1].source, "Nothing connected yet. Drag a link onto its pin.", "nothing connected");
    CheckText(view.rows[2].source, "from SQLQuery \"Clean\"", "no row count before a run");
    Check(view.add_reason.empty() && view.remove_reason.empty(), "one can be added and removed");
    CheckText(view.note, "The name is the table name inside the query. Each input gets its own pin.", "what a name is");

    view = BuildView(kSqlNamedInputs, {"input"}, {{0, "DataInput", "One", 1}}, "");
    CheckText(view.count, "1 of 8 inputs", "one input");
    CheckText(view.rows[0].source, "from Data Input \"One\"  1 row", "one row");
    CheckText(view.remove_reason, "A step needs at least one input.", "why the last cannot go");

    view = BuildView(kSqlNamedInputs, {"a", "b", "c", "d", "e", "f", "g", "h"}, {}, "");
    CheckText(view.count, "8 of 8 inputs", "at the limit");
    CheckText(view.add_reason, "A step takes at most 8 inputs. Join some of them in a step before this one.",
              "why no more");
    CheckText(view.note, view.add_reason, "said under the button too");

    view = BuildView(kSqlNamedInputs, {"a", "A", "2x"}, {}, "a link has no node");
    CheckText(view.error, "The graph could not be read: a link has no node", "why nothing is known");
    Check(view.rows[0].source.empty() && !view.rows[0].connected, "and nothing is said about the links");
    CheckText(view.rows[1].problem, "Another input is already called 'a'. Upper and lower case count as the same.",
              "a typed list can hold a name twice");
    CheckText(view.rows[2].problem, "The input name '2x' must start with a letter or underscore.", "or one no query reads");

    view = BuildView(kParts, {"a", "b", "c", "d"}, {}, "");
    CheckText(view.rows[3].problem, "Over the limit: a step takes at most 3 inputs. Remove this one.", "over the limit");
    Check(view.rows[3].source.empty(), "it has no pin to drag a link onto");
    CheckText(view.add_reason, "A step takes at most 3 inputs.", "a limit without advice");
}

}  // namespace

int main() {
    CheckReading();
    CheckAdding();
    CheckRenaming();
    CheckRemoving();
    CheckDeclaration();
    CheckPins();
    CheckLoading();
    CheckFreePin();
    CheckPresentation();
    std::cout << checks - failures << " of " << checks << " checks passed\n";
    return failures == 0 ? 0 : 1;
}
