// Inputs a user adds, names and removes (TOFIX145): their names, pins and
// Properties rows, and the canvas's own edits, undo, refusals and link drag.
// The SQL step declares them; a made-up declaration shows the code asks the
// declaration and not the node type. Headless: ImGui and imnodes draw into
// memory, and the test moves the mouse.
#include "../src/core/graph_document.h"
#include "../src/core/graph_node_factory.h"
#include "../src/core/named_inputs.h"
#include "../src/core/named_inputs_presentation.h"
#include "../src/core/node_metadata_registry.h"
#include "../src/core/sql_step_contract.h"
#include "../src/gui/node_editor.h"
#include "../src/gui/properties.h"
#include "../src/gui/properties_named_inputs.h"

#include <imgui.h>
#include <imnodes.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <functional>
#include <iostream>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace gui {
struct NamedInputsTestAccess {
    static size_t UndoSteps(const NodeEditor& editor) { return editor.undo_stack_.size(); }
    static int NextPinId(const NodeEditor& editor) { return editor.next_pin_id_; }
    // The hover lookup names every pin of the graph, where it is now.
    static bool PinLookupIsCurrent(const NodeEditor& editor) {
        size_t pins = 0;
        for (const auto& node : editor.nodes_) {
            for (const auto* side : {&node.inputs, &node.outputs}) {
                for (const auto& pin : *side) {
                    const auto it = editor.pin_lookup_.find(pin.id);
                    if (it == editor.pin_lookup_.end() || it->second.first != &node || it->second.second != &pin)
                        return false;
                    ++pins;
                }
            }
        }
        return pins == editor.pin_lookup_.size();
    }
    static std::string LinkToNewInput(NodeEditor& editor, int from_node, int from_pin, int to_node) {
        return editor.LinkToNewNamedInput(from_node, from_pin, to_node);
    }
    // `member` in an expanded subgraph that takes its data in through `entry_pin`.
    static void PutInExpandedSubgraph(NodeEditor& editor, int wrapper_id, const std::string& name, int member,
                                      int entry_pin) {
        MLNode wrapper{};
        wrapper.id = wrapper_id;
        wrapper.type = NodeType::Subgraph;
        wrapper.name = name;
        SubgraphData data{};
        data.subgraph_node_id = wrapper_id;
        data.internal_nodes.push_back(*editor.FindNodeById(member));
        data.input_pin_mappings.push_back(entry_pin);
        data.expanded = true;
        editor.nodes_.push_back(std::move(wrapper));
        editor.subgraphs_.push_back(std::move(data));
        editor.RebuildPinLookup();
    }
    // What the canvas does with the mouse once its nodes are drawn.
    static void UseCanvas(NodeEditor& editor) { ImNodes::EditorContextSet(editor.editor_context_); }
    static bool DrawFreePin(const MLNode& node, float row) {
        if (!NodeEditor::ShowsFreeInputPin(node)) return false;
        NodeEditor::RenderFreeInputPin(node.id, row);
        return true;
    }
    static void HandleInteractions(NodeEditor& editor) { editor.HandleInteractions(); }
    static std::string TakeNotice(NodeEditor& editor) { return std::exchange(editor.link_refusal_text_, {}); }
    static bool AsksForFlatten(const NodeEditor& editor) { return editor.show_auto_insert_flatten_dialog_; }
};
}  // namespace gui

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

    auto nodes_before = nodes;
    gui::RemovedPin removed;
    CheckText(gui::RemoveNamedInput(step, 1, removed), "", "remove the middle input");
    Check(removed.id == customers && removed.name == "customers" && removed.is_input, "it names the pin that went");
    CheckText(PinNames(step), "orders|regions", "the others stay");
    Check(step.inputs[0].id == first && step.inputs[1].id == regions, "on the pins they had");

    // The same list typed into the settings.
    nodes = nodes_before;
    gui::MLNode& typed = nodes[3];
    typed.parameters["input_aliases"] = "orders, regions";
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

using json = nlohmann::json;

json SavedNode(int id, gui::NodeType type, const std::string& name, json parameters = json::object()) {
    return json{{"id", id}, {"type", static_cast<int>(type)}, {"category", 0}, {"name", name},
                {"description", ""}, {"parameters", std::move(parameters)}, {"pos_x", 0.0}, {"pos_y", 0.0}};
}

json SavedLink(int id, int from, int to, int to_index) {
    return json{{"id", id}, {"from_node", from}, {"from_pin", 0}, {"from_pin_index", 0},
                {"to_node", to}, {"to_pin", 0}, {"to_pin_index", to_index}, {"link_type", 0}};
}

std::string SavedGraph(json nodes, json links) {
    json document;
    document["version"] = "2.1";
    document["data_boundary_version"] = 2;
    document["data_validator_contract_version"] = 2;
    document["evaluation_table_contract_version"] = 2;
    document["classical_tree_table_contract_version"] = 2;
    document["nodes"] = std::move(nodes);
    document["links"] = std::move(links);
    return document.dump();
}

json SavedTable(int id, const std::string& name) {
    return SavedNode(id, gui::NodeType::DataInput, name, {{"data_boundary_pin_contract", "dataset.v2"}});
}

json SavedStep(int id, const std::string& name, const std::string& inputs) {
    return SavedNode(id, gui::NodeType::SQLQuery, name,
                     {{"sql_contract_version", "1"}, {"query", "SELECT 1"}, {"input_aliases", inputs}});
}

// A saved graph brings each link back to its named input.
void CheckLoading() {
    cyxwiz::GraphDocument graph;
    std::string error;
    const auto text = SavedGraph({SavedTable(1, "Orders"), SavedTable(2, "Regions"), SavedStep(3, "Join", "orders, regions")},
                                 {SavedLink(1, 1, 3, 0), SavedLink(2, 2, 3, 1)});
    if (!cyxwiz::ParseGraphDocument(text, graph, error)) {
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

// ---- The canvas's own edits.

using Access = gui::NamedInputsTestAccess;

constexpr int kOrders = 1, kCustomers = 2, kRegions = 3, kJoin = 4, kExtra = 5, kLoader = 6, kScaler = 7;

// Three tables joined, and steps whose outputs can or cannot feed one more input.
std::string JoinGraph() {
    return SavedGraph({SavedTable(kOrders, "Orders"), SavedTable(kCustomers, "Customers"), SavedTable(kRegions, "Regions"),
                       SavedStep(kJoin, "Join", "orders, customers, regions"), SavedTable(kExtra, "Extra"),
                       SavedNode(kLoader, gui::NodeType::DataLoader, "Loader", {{"data_boundary_pin_contract", "dataset.v2"}}),
                       SavedNode(kScaler, gui::NodeType::StandardScaler, "Scaler")},
                      {SavedLink(1, kOrders, kJoin, 0), SavedLink(2, kCustomers, kJoin, 1),
                       SavedLink(3, kRegions, kJoin, 2)});
}

const gui::MLNode& Node(gui::NodeEditor& editor, int id) { return *editor.GetNodeForConfiguration(id); }

int Output(gui::NodeEditor& editor, int node, gui::PinType type) {
    for (const auto& pin : Node(editor, node).outputs)
        if (pin.type == type) return pin.id;
    Check(false, "'" + Node(editor, node).name + "' has the output this test drags from");
    return -1;
}

// Everything these edits can change, to compare with how it was.
struct GraphState {
    std::string graph;
    int next_pin_id = 0;
    size_t undo_steps = 0;
    bool operator==(const GraphState&) const = default;
};

GraphState StateOf(const gui::NodeEditor& editor) {
    json graph = json::array();
    for (const auto& node : editor.GetNodes()) {
        json pins = json::array();
        for (const auto* side : {&node.inputs, &node.outputs})
            for (const auto& pin : *side) pins.push_back({pin.id, pin.name, pin.description, pin.is_input});
        graph.push_back({node.id, node.name, node.parameters, pins});
    }
    for (const auto& link : editor.GetLinks())
        graph.push_back({link.id, link.from_node, link.from_pin, link.to_node, link.to_pin});
    return {graph.dump(), Access::NextPinId(editor), Access::UndoSteps(editor)};
}

void CheckOneUndoStep(gui::NodeEditor& editor, const std::string& what, const std::function<std::string()>& edit) {
    using Command = gui::NodeEditor::EditCommand;
    const GraphState before = StateOf(editor);
    CheckText(edit(), "", what);
    const GraphState after = StateOf(editor);
    Check(after.graph != before.graph, what + ": the graph changed");
    Check(after.undo_steps == before.undo_steps + 1, what + ": one undo step");
    Check(Access::PinLookupIsCurrent(editor), what + ": the hover lookup follows");
    editor.RunEditCommand(Command::Undo);
    Check(StateOf(editor) == before, what + ": one Undo brings the graph back as it was");
    Check(Access::PinLookupIsCurrent(editor), what + ": and the hover lookup");
    editor.RunEditCommand(Command::Redo);
    Check(StateOf(editor) == after, what + ": Redo makes it again");
}

void CheckRefused(gui::NodeEditor& editor, const std::string& what, const std::string& why,
                  const std::function<std::string()>& edit) {
    const GraphState before = StateOf(editor);
    CheckText(edit(), why, what);
    Check(StateOf(editor) == before, what + ": a refusal changes nothing and is no undo step");
    Check(Access::PinLookupIsCurrent(editor), what + ": the hover lookup still holds");
}

const gui::NodeLink* LinkOn(const gui::NodeEditor& editor, int pin) {
    for (const auto& link : editor.GetLinks())
        if (link.to_pin == pin) return &link;
    return nullptr;
}

void CheckEditorEdits() {
    gui::NodeEditor editor;
    Check(editor.LoadGraphFromString(JoinGraph()), "the graph opens in the editor");
    Check(editor.GetLinks().size() == 3, "with its three links");
    const int orders = Node(editor, kJoin).inputs[0].id, customers = Node(editor, kJoin).inputs[1].id,
              regions = Node(editor, kJoin).inputs[2].id;

    CheckOneUndoStep(editor, "add an input", [&] { return editor.AddNamedInput(kJoin); });
    CheckText(PinNames(Node(editor, kJoin)), "orders|customers|regions|input2", "its pin comes last");

    CheckOneUndoStep(editor, "rename an input", [&] { return editor.RenameNamedInput(kJoin, 1, " people "); });
    CheckText(PinNames(Node(editor, kJoin)), "orders|people|regions|input2", "only that one");
    Check(Node(editor, kJoin).inputs[1].id == customers && LinkOn(editor, customers), "on its pin, with its link");
    const GraphState named = StateOf(editor);
    CheckText(editor.RenameNamedInput(kJoin, 1, "people"), "", "the name it has");
    Check(StateOf(editor) == named, "is no edit");

    // The middle one goes with its link.
    CheckOneUndoStep(editor, "remove a linked input", [&] { return editor.RemoveNamedInput(kJoin, 1); });
    CheckText(PinNames(Node(editor, kJoin)), "orders|regions|input2", "the others stay");
    Check(Node(editor, kJoin).inputs[0].id == orders && Node(editor, kJoin).inputs[1].id == regions, "on the pins they had");
    Check(!LinkOn(editor, customers) && editor.GetLinks().size() == 2, "only the link on the removed pin went");
    Check(LinkOn(editor, orders) && LinkOn(editor, orders)->from_node == kOrders && LinkOn(editor, regions) &&
              LinkOn(editor, regions)->from_node == kRegions,
          "the other inputs keep their sources");
    Check(editor.SyncParameterDrivenPins().empty() && editor.GetLinks().size() == 2, "nothing is left to sync");
    editor.RunEditCommand(gui::NodeEditor::EditCommand::Undo);
    Check(Node(editor, kJoin).inputs[1].id == customers && LinkOn(editor, customers) &&
              LinkOn(editor, customers)->from_node == kCustomers && LinkOn(editor, customers)->id == 2,
          "Undo brings back the pin and its link");

    // The same through the setting: the link goes with its pin there too.
    const auto names = Node(editor, kJoin).parameters.at("input_aliases");
    editor.GetNodeForConfiguration(kJoin)->parameters["input_aliases"] = "orders, regions, input2";
    Check(editor.SyncParameterDrivenPins().size() == 1 && !LinkOn(editor, customers) && LinkOn(editor, orders) &&
              LinkOn(editor, regions),
          "a name left out of the typed list takes its pin's link and no other");
    editor.GetNodeForConfiguration(kJoin)->parameters["input_aliases"] = names;
    editor.SyncParameterDrivenPins();

    CheckRefused(editor, "an empty name", "Type a name for the input.",
                 [&] { return editor.RenameNamedInput(kJoin, 1, "  "); });
    CheckRefused(editor, "a name that is taken",
                 "Another input is already called 'orders'. Upper and lower case count as the same.",
                 [&] { return editor.RenameNamedInput(kJoin, 1, "Orders"); });
    CheckRefused(editor, "an input that is not there", "This input is no longer there.",
                 [&] { return editor.RemoveNamedInput(kJoin, 7); });
    CheckRefused(editor, "a step that is not there", "This step is no longer on the canvas.",
                 [&] { return editor.AddNamedInput(99); });

    while (Node(editor, kJoin).inputs.size() < cyxwiz::kSqlMaxInputs && editor.AddNamedInput(kJoin).empty()) {
    }
    Check(Node(editor, kJoin).inputs.size() == cyxwiz::kSqlMaxInputs, "inputs up to the limit");
    const std::string full = "A step takes at most 8 inputs. Join some of them in a step before this one.";
    CheckRefused(editor, "the ninth input", full, [&] { return editor.AddNamedInput(kJoin); });
    CheckRefused(editor, "a link for a ninth input", full, [&] {
        return Access::LinkToNewInput(editor, kExtra, Output(editor, kExtra, gui::PinType::Dataset), kJoin);
    });

    while (Node(editor, kJoin).inputs.size() > 1 && editor.RemoveNamedInput(kJoin, 0).empty()) {
    }
    Check(Node(editor, kJoin).inputs.size() == 1 && editor.GetLinks().empty(), "down to one input, no link left behind");
    CheckRefused(editor, "the last input", "A step needs at least one input.",
                 [&] { return editor.RemoveNamedInput(kJoin, 0); });
}

void CheckLinkToNewInput() {
    gui::NodeEditor editor;
    Check(editor.LoadGraphFromString(JoinGraph()), "the graph opens in the editor");
    const auto link = [&](int from, gui::PinType type) {
        return [&editor, from, type] { return Access::LinkToNewInput(editor, from, Output(editor, from, type), kJoin); };
    };
    // A refused link leaves no input behind.
    CheckRefused(editor, "labels are no table", "Incompatible pin types", link(kLoader, gui::PinType::Labels));
    CheckRefused(editor, "a step's own output", "Cannot connect node to itself", link(kJoin, gui::PinType::Dataset));
    CheckRefused(editor, "a step that is not there", "This step is no longer on the canvas.", [&] {
        return Access::LinkToNewInput(editor, kExtra, Output(editor, kExtra, gui::PinType::Dataset), 99);
    });

    CheckOneUndoStep(editor, "a link for a new input", link(kExtra, gui::PinType::Dataset));
    CheckText(PinNames(Node(editor, kJoin)), "orders|customers|regions|input2", "one more input");
    const auto* made = LinkOn(editor, Node(editor, kJoin).inputs.back().id);
    Check(made && made->from_node == kExtra && made->to_node == kJoin && editor.GetLinks().size() == 4,
          "with the link on its pin");
}

void CheckExpandedSubgraph() {
    gui::NodeEditor editor;
    Check(editor.LoadGraphFromString(JoinGraph()), "the graph opens in the editor");
    Access::PutInExpandedSubgraph(editor, 50, "Clean up", kJoin, Node(editor, kJoin).inputs[0].id);
    CheckRefused(editor, "the input a subgraph enters through",
                 "Data enters the subgraph 'Clean up' through this input, so it has to stay.",
                 [&] { return editor.RemoveNamedInput(kJoin, 0); });
    CheckRefused(editor, "a link into an expanded subgraph", "Collapse the subgraph before changing external connections.",
                 [&] { return Access::LinkToNewInput(editor, kExtra, Output(editor, kExtra, gui::PinType::Dataset), kJoin); });
    CheckOneUndoStep(editor, "another input of a step in a subgraph", [&] { return editor.RemoveNamedInput(kJoin, 1); });
}

// ---- Frames: what the canvas and Properties put on the screen.

std::string g_screen_text;  // what the last frame wrote (ImGui's own text capture)

void StartFrame() {
    auto& io = ImGui::GetIO();
    io.DisplaySize = ImVec2(2000, 2000);
    io.DeltaTime = 1.0f / 60.0f;
    ImGui::NewFrame();
    ImGui::SetNextWindowPos(ImVec2(0, 0));
    ImGui::SetNextWindowSize(io.DisplaySize);
    g_screen_text.clear();
}

// The editor's nodes, drawn plainly with their real pins; then the editor's
// own handling of the mouse.
class Canvas {
public:
    explicit Canvas(gui::NodeEditor& editor) : editor_(editor) {
        Access::UseCanvas(editor_);
        ImGui::GetIO().AddMousePosEvent(1.0f, 1.0f);
        Frame();
        Frame();
    }

    // Drags a link from one pin to another and lets go: what the pointer said
    // just before.
    std::string Drag(int from, int to) {
        auto& io = ImGui::GetIO();
        PointAt(from);
        io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
        Frame();
        PointAt(to);
        const std::string words = Frame();
        io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
        Frame();
        return words;
    }

private:
    void PointAt(int pin) {
        Check(pins_.contains(pin), "the pin is on the canvas");
        ImGui::GetIO().AddMousePosEvent(pins_[pin].x, pins_[pin].y);
        Frame();
    }

    std::string Frame() {
        constexpr float kRow = 30.0f;
        StartFrame();
        ImGui::Begin("Canvas", nullptr,
                     ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoMove);
        ImNodes::BeginNodeEditor();
        float x = 40.0f;
        for (const auto& node : editor_.GetNodes()) {
            ImNodes::SetNodeGridSpacePos(node.id, ImVec2(x, 60.0f));
            x += 200.0f;
            struct Drawn {
                int pin;
                bool output;
                float y;
            };
            std::vector<Drawn> drawn;
            const auto note = [&drawn](int pin, bool output) {
                drawn.push_back({pin, output, (ImGui::GetItemRectMin().y + ImGui::GetItemRectMax().y) * 0.5f});
            };
            ImNodes::BeginNode(node.id);
            ImGui::Dummy(ImVec2(60, 10));
            for (const auto& pin : node.inputs) {
                ImNodes::BeginInputAttribute(pin.id);
                ImGui::Dummy(ImVec2(20, kRow));
                ImNodes::EndInputAttribute();
                note(pin.id, false);
            }
            if (Access::DrawFreePin(node, kRow)) note(cyxwiz::FreeInputPinId(node.id), false);
            for (const auto& pin : node.outputs) {
                ImNodes::BeginOutputAttribute(pin.id);
                ImGui::Dummy(ImVec2(20, kRow));
                ImNodes::EndOutputAttribute();
                note(pin.id, true);
            }
            ImNodes::EndNode();
            const float left = ImNodes::GetNodeScreenSpacePos(node.id).x;
            const float right = left + ImNodes::GetNodeDimensions(node.id).x;
            for (const auto& pin : drawn) pins_[pin.pin] = ImVec2(pin.output ? right : left, pin.y);
        }
        ImNodes::EndNodeEditor();
        ImGui::LogToClipboard();
        Access::HandleInteractions(editor_);
        ImGui::LogFinish();
        ImGui::End();
        ImGui::Render();
        // The capture ends with a line break, also when nothing was said.
        return g_screen_text.find_first_not_of(" \r\n") == std::string::npos ? std::string() : g_screen_text;
    }

    gui::NodeEditor& editor_;
    std::map<int, ImVec2> pins_;  // where each pin is on the screen
};

bool Says(const std::string& text, const std::string& words) { return text.find(words) != std::string::npos; }

// The words over the free pin and what the drop does are the same. imnodes
// itself ignores a drop on the node the link began at, so a step's own output
// gives its reason only before the drop.
void CheckDragToFreePin() {
    gui::NodeEditor editor;
    Check(editor.LoadGraphFromString(JoinGraph()), "the graph opens in the editor");
    const auto refused = [](gui::NodeEditor& graph, Canvas& canvas, int from, gui::PinType type, const std::string& why) {
        const std::string what = "'" + Node(graph, from).name + "' over the free pin";
        const GraphState before = StateOf(graph);
        const std::string words = canvas.Drag(Output(graph, from, type), cyxwiz::FreeInputPinId(kJoin));
        Check(Says(words, "Cannot link") && Says(words, why), what + ": the reason before the drop, got \"" + words + "\"");
        Check(!Says(words, cyxwiz::kFreeInputPinHint), what + ": no promise of an input");
        CheckText(Access::TakeNotice(graph), from == kJoin ? "" : why, what + ": the same reason after the drop");
        Check(StateOf(graph) == before, what + ": nothing changed");
    };
    Canvas canvas(editor);
    refused(editor, canvas, kLoader, gui::PinType::Labels, "Incompatible pin types");
    refused(editor, canvas, kScaler, gui::PinType::State,
            "The State output carries fitted values, not rows: link it to the State input of a Standard Scaler in "
            "Transform Only mode.");
    refused(editor, canvas, kJoin, gui::PinType::Dataset, "Cannot connect node to itself");

    const size_t steps = Access::UndoSteps(editor);
    const std::string words = canvas.Drag(Output(editor, kExtra, gui::PinType::Dataset), cyxwiz::FreeInputPinId(kJoin));
    Check(Says(words, cyxwiz::kFreeInputPinHint) && !Says(words, "Cannot link"),
          "a table over the free pin: what the drop does, got \"" + words + "\"");
    CheckText(Access::TakeNotice(editor), "", "a table on the free pin: nothing to explain");
    CheckText(PinNames(Node(editor, kJoin)), "orders|customers|regions|input2", "a table on the free pin: a new input");
    const auto* made = LinkOn(editor, Node(editor, kJoin).inputs.back().id);
    Check(made && made->from_node == kExtra && Access::UndoSteps(editor) == steps + 1,
          "a table on the free pin: its link, as one undo step");

    gui::NodeEditor expanded;
    Check(expanded.LoadGraphFromString(JoinGraph()), "the graph opens in the editor");
    Access::PutInExpandedSubgraph(expanded, 50, "Clean up", kJoin, Node(expanded, kJoin).inputs[0].id);
    Canvas with_group(expanded);
    refused(expanded, with_group, kExtra, gui::PinType::Dataset,
            "Collapse the subgraph before changing external connections.");
}

// The same rules on the pins a node has: what was said and done there stays.
void CheckDragToPin() {
    constexpr int kConv = 8, kDense = 9;
    gui::NodeEditor editor;
    Check(editor.LoadGraphFromString(SavedGraph(
              {SavedTable(kOrders, "Orders"), SavedStep(kJoin, "Join", "orders, customers"), SavedTable(kExtra, "Extra"),
               SavedNode(kScaler, gui::NodeType::StandardScaler, "Scaler"),
               SavedNode(kLoader, gui::NodeType::DataLoader, "Loader", {{"data_boundary_pin_contract", "dataset.v2"}}),
               SavedNode(kConv, gui::NodeType::Conv2D, "Conv"), SavedNode(kDense, gui::NodeType::Dense, "Dense")},
              json::array({SavedLink(1, kOrders, kJoin, 0)}))),
          "the second graph opens in the editor");
    Canvas canvas(editor);
    const int taken = Node(editor, kJoin).inputs[0].id, open = Node(editor, kJoin).inputs[1].id;
    const GraphState before = StateOf(editor);
    const std::string state = "The State output carries fitted values, not rows";
    Check(Says(canvas.Drag(Output(editor, kScaler, gui::PinType::State), open), state), "State over a table pin says why");
    Check(Says(Access::TakeNotice(editor), state), "and so does the drop");
    CheckText(canvas.Drag(Output(editor, kLoader, gui::PinType::Labels), open) + Access::TakeNotice(editor), "",
              "another refusal is quiet on a pin");
    CheckText(canvas.Drag(Output(editor, kExtra, gui::PinType::Dataset), taken) + Access::TakeNotice(editor), "",
              "a pin that has its link");
    Check(!Access::AsksForFlatten(editor), "nothing asked for a Flatten yet");
    canvas.Drag(Output(editor, kConv, gui::PinType::Tensor), Node(editor, kDense).inputs[0].id);
    Check(Access::AsksForFlatten(editor), "a convolution on a flat layer offers a Flatten");
    Check(StateOf(editor) == before, "none of them made a link");
    canvas.Drag(Output(editor, kExtra, gui::PinType::Dataset), open);
    Check(LinkOn(editor, open) && LinkOn(editor, open)->from_node == kExtra &&
              Access::UndoSteps(editor) == before.undo_steps + 1,
          "a table on an open pin is one link, one undo step");

    gui::NodeEditor expanded;
    Check(expanded.LoadGraphFromString(SavedGraph({SavedStep(kJoin, "Join", "orders, customers"), SavedTable(kExtra, "Extra")},
                                                  json::array())),
          "the third graph opens in the editor");
    Access::PutInExpandedSubgraph(expanded, 50, "Clean up", kJoin, Node(expanded, kJoin).inputs[0].id);
    Canvas with_group(expanded);
    with_group.Drag(Output(expanded, kExtra, gui::PinType::Dataset), Node(expanded, kJoin).inputs[1].id);
    Check(expanded.GetLinks().empty() && Access::TakeNotice(expanded).empty(),
          "a link across an expanded subgraph's border is refused quietly");
}

// Each row shows the source of its own input, from the frame after an edit.
void CheckSourcesFollowPins() {
    gui::NodeEditor editor;
    Check(editor.LoadGraphFromString(SavedGraph({SavedTable(kCustomers, "Customers"), SavedTable(kRegions, "Regions"),
                                                 SavedStep(kJoin, "Join", "a, b, c")},
                                                {SavedLink(1, kCustomers, kJoin, 1), SavedLink(2, kRegions, kJoin, 2)})),
          "a step with its first input open");
    const auto rows = [&](const gui::NodeEditor::DataStepContext& context) {
        std::string out;
        for (const auto& row : gui::NamedInputsView(editor, Node(editor, kJoin), kSqlNamedInputs, context).rows)
            out += row.name + ": " + (row.connected ? row.source : "none") + "; ";
        return out;
    };
    gui::Properties properties;
    properties.SetNodeEditor(&editor);
    editor.SetPropertiesPanel(&properties);
    properties.SetSelectedNode(editor.GetNodeForConfiguration(kJoin));
    const auto shown = [&] {
        StartFrame();
        ImGui::LogToClipboard();
        properties.Render();
        ImGui::LogFinish();
        ImGui::Render();
        return g_screen_text;
    };
    const std::string nothing = "Nothing connected yet", from_customers = "from Data Input \"Customers\"",
                      from_regions = "from Data Input \"Regions\"";

    const auto wiring = gui::InputWiringOf(editor, Node(editor, kJoin));
    const auto context = editor.GetDataStepContext(kJoin);
    CheckText(rows(context), "a: none; b: " + from_customers + "; c: " + from_regions + "; ", "before");
    shown();
    std::string screen = shown();
    Check(Says(screen, nothing) && Says(screen, from_customers) && Says(screen, from_regions),
          "Properties shows the open input and the two sources, got \"" + screen + "\"");
    Check(gui::InputWiringOf(editor, Node(editor, kJoin)) == wiring, "nothing changed, nothing to read again");

    // `b, c` typed under Details: no link changes, yet each moves up one.
    const auto links = editor.GetLinks().size();
    editor.GetNodeForConfiguration(kJoin)->parameters["input_aliases"] = "b, c";
    editor.SyncParameterDrivenPins();  // the canvas, every frame
    Check(editor.GetLinks().size() == links, "the links stay");
    Check(rows(context) != rows(editor.GetDataStepContext(kJoin)), "what was read before is out of date");
    Check(!(gui::InputWiringOf(editor, Node(editor, kJoin)) == wiring), "and the wiring says so");
    CheckText(rows(editor.GetDataStepContext(kJoin)), "b: " + from_customers + "; c: " + from_regions + "; ", "after");
    screen = shown();
    Check(!Says(screen, nothing) && Says(screen, from_customers) && Says(screen, from_regions),
          "Properties shows each source on its own row in the next frame, got \"" + screen + "\"");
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

    ImGui::CreateContext();
    ImNodes::CreateContext();
    ImGui::GetIO().IniFilename = nullptr;
    unsigned char* pixels = nullptr;
    int width = 0, height = 0;
    ImGui::GetIO().Fonts->GetTexDataAsRGBA32(&pixels, &width, &height);
    // ImGui captures a frame's text to the clipboard: kept here, never the PC's.
    ImGui::GetPlatformIO().Platform_SetClipboardTextFn = [](ImGuiContext*, const char* text) { g_screen_text = text; };
    CheckEditorEdits();
    CheckLinkToNewInput();
    CheckExpandedSubgraph();
    CheckDragToFreePin();
    CheckDragToPin();
    CheckSourcesFollowPins();
    ImNodes::DestroyContext();
    ImGui::DestroyContext();

    std::cout << checks - failures << " of " << checks << " checks passed\n";
    return failures == 0 ? 0 : 1;
}
