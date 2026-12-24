#include "preparation_recipe.h"

#include "graph_model.h"
#include "sql_step_contract.h"
#include "subgraph_order.h"

#include <map>
#include <set>
#include <stdexcept>
#include <vector>

namespace cyxwiz {
namespace {

using json = nlohmann::json;

[[noreturn]] void Fail(const std::string& reason) {
    throw std::runtime_error("Preparation Recipe: " + reason);
}

std::string NodeLabel(const json& node) {
    const std::string name = node.value("name", std::string());
    return name.empty() ? "node " + std::to_string(node.value("id", 0)) : "'" + name + "'";
}

std::string Parameter(const json& node, const char* key) {
    if (!node.contains("parameters") || !node.at("parameters").is_object()) return {};
    const auto& params = node.at("parameters");
    return params.contains(key) && params.at(key).is_string()
        ? params.at(key).get<std::string>() : std::string();
}

bool IsRecipeWrapper(const json& wrapper) {
    return Parameter(wrapper, kRecipeRoleParameter) == kPreparationRecipeRole;
}

std::map<std::string, std::string> Parameters(const json& node) {
    std::map<std::string, std::string> params;
    if (!node.contains("parameters") || !node.at("parameters").is_object()) return params;
    for (const auto& [key, value] : node.at("parameters").items()) {
        if (value.is_string()) params[key] = value.get<std::string>();
    }
    return params;
}

// Inputs a step needs bound inside the recipe: two for table combiners, one
// per named input for a SQL step.
int RequiredInputs(gui::NodeType type, const std::map<std::string, std::string>& parameters) {
    switch (type) {
    case gui::NodeType::JoinTables:
    case gui::NodeType::RowAppender:
    case gui::NodeType::ColumnAppender:
        return 2;
    case gui::NodeType::SQLQuery:
        return static_cast<int>(SqlStepInputAliases(parameters).size());
    default:
        return 1;
    }
}

int RequiredInputs(const json& node) {
    const auto type = static_cast<gui::NodeType>(node.at("type").get<int>());
    return RequiredInputs(type, type == gui::NodeType::SQLQuery ? Parameters(node) : std::map<std::string, std::string>{});
}

bool IsKnownContract(const std::string& version) {
    return version == "1" || version == "2";
}

}  // namespace

int PreparationRecipeOutput(const gui::MLNode& wrapper, const gui::SubgraphData& data,
                            const SubgraphOrder& order) {
    const auto role = wrapper.parameters.find(kRecipeRoleParameter);
    const auto version = wrapper.parameters.find(kRecipeContractParameter);
    if (wrapper.type != gui::NodeType::Subgraph || wrapper.id != data.subgraph_node_id ||
        role == wrapper.parameters.end() || role->second != kPreparationRecipeRole ||
        version == wrapper.parameters.end() || !IsKnownContract(version->second) ||
        order.primary_sink < 0 || wrapper.outputs.size() != 1 || wrapper.inputs.empty() ||
        wrapper.inputs.size() != data.input_pin_mappings.size() ||
        wrapper.inputs.size() > (version->second == "1" ? 1 : kPreparationRecipeMaxInputs)) return -1;
    for (const auto* step : order.steps) {
        if (!IsPreparationRecipeStepType(step->type) ||
            static_cast<int>(step->inputs.size()) != RequiredInputs(step->type, step->parameters)) return -1;
    }
    return order.primary_sink;
}

const char* RecipeStepGroup(gui::NodeType type) {
    switch (type) {
    case gui::NodeType::FilterRows:
    case gui::NodeType::SortRows:
    case gui::NodeType::RemoveDuplicateRows:
    case gui::NodeType::SampleRows:
    case gui::NodeType::FillMissingValues:
    case gui::NodeType::TableCropper:
    case gui::NodeType::RowToColumnNames:
        return "Rows";
    case gui::NodeType::SelectColumns:
    case gui::NodeType::RenameColumns:
    case gui::NodeType::ColumnAppender:
    case gui::NodeType::CellExtractor:
    case gui::NodeType::CellUpdater:
    case gui::NodeType::StringManipulation:
    case gui::NodeType::MathFormula:
    case gui::NodeType::RuleEngine:
    case gui::NodeType::Unpivot:
        return "Columns";
    case gui::NodeType::TextCleanNode:
    case gui::NodeType::JSONPathExtractor:
    case gui::NodeType::RegexTester:
        return "Text";
    case gui::NodeType::GroupByAggregate:
    case gui::NodeType::JoinTables:
    case gui::NodeType::RowAppender:
        return "Combine";
    // The SQL step (contract 1) and the checks.
    case gui::NodeType::SQLQuery:
    case gui::NodeType::RowCountCheck:
    case gui::NodeType::DataValidator:
        return "SQL and checks";
    default:
        return nullptr;
    }
}

bool IsPreparationRecipeStepType(gui::NodeType type) { return RecipeStepGroup(type) != nullptr; }

std::string PreparationRecipeRejection(const json& wrapper, const json& record) {
    const std::string label = NodeLabel(wrapper);
    if (!record.contains("nodes") || !record.at("nodes").is_array() ||
        record.at("nodes").empty()) {
        return label + " has no steps";
    }
    const auto& inputs = record.at("inputs");
    const auto& outputs = record.at("outputs");
    // Unmarked subgraphs are validated against the version marking would write.
    std::string contract = Parameter(wrapper, kRecipeContractParameter);
    if (contract.empty()) contract = kPreparationRecipeContractVersion;
    const size_t max_inputs = contract == "1" ? 1 : kPreparationRecipeMaxInputs;
    if (outputs.size() != 1) {
        return label + " has " + std::to_string(outputs.size()) +
               " output(s); a Preparation Recipe produces exactly one dataset output";
    }
    if (inputs.empty() || inputs.size() > max_inputs) {
        return label + " has " + std::to_string(inputs.size()) + " input(s); a Preparation "
               "Recipe (contract " + contract + ") takes " +
               (contract == "1" ? std::string("exactly one dataset input")
                                : "1 to " + std::to_string(kPreparationRecipeMaxInputs) +
                                      " dataset inputs");
    }

    std::map<int, const json*> steps;
    for (const auto& node : record.at("nodes")) {
        const auto type = static_cast<gui::NodeType>(node.at("type").get<int>());
        if (!IsPreparationRecipeStepType(type)) {
            return "step " + NodeLabel(node) + " cannot be inside a Preparation Recipe: "
                   "sources, exports, splits, fitted transforms and models are pipeline "
                   "stages; keep them outside the recipe";
        }
        const int id = node.at("id").get<int>();
        if (!steps.emplace(id, &node).second) return "duplicate node id " + std::to_string(id);
    }

    std::map<int, std::set<int>> bound;
    std::map<int, std::vector<int>> upstream;
    std::map<int, size_t> remaining_outputs;
    for (const auto& link : record.at("links")) {
        const int from = link.at("from_node").get<int>();
        const int to = link.at("to_node").get<int>();
        if (!steps.count(from) || !steps.count(to)) return label + " links to a missing step";
        if (!bound[to].insert(link.value("to_pin_index", 0)).second)
            return "step " + NodeLabel(*steps.at(to)) + " has multiple connections to one input";
        upstream[to].push_back(from);
        ++remaining_outputs[from];
    }
    for (const auto& binding : inputs) {
        const int id = binding.at("node_id").get<int>();
        if (!steps.count(id)) return label + " has an input bound to a missing step";
        if (!bound[id].insert(binding.at("pin_index").get<int>()).second)
            return "step " + NodeLabel(*steps.at(id)) + " has multiple connections to one input";
    }
    const int exit = outputs.at(0).at("node_id").get<int>();
    if (!steps.count(exit)) return label + " has an output bound to a missing step";

    for (const auto& [id, node] : steps) {
        const int needed = RequiredInputs(*node);
        const auto& pins = bound[id];
        if (static_cast<int>(pins.size()) < needed) {
            return "step " + NodeLabel(*node) + " has " + std::to_string(pins.size()) +
                   " connected input(s) but needs " + std::to_string(needed) +
                   "; every step input must come from another step or a recipe input";
        }
        if (!pins.empty() && (*pins.begin() < 0 || *pins.rbegin() >= needed))
            return "step " + NodeLabel(*node) + " has an input pin out of range";
        if (id != exit && remaining_outputs[id] == 0)
            return "step " + NodeLabel(*node) +
                   " does not lead to the recipe output; remove it or connect it";
    }

    // The output must be the only sink. Walk back once, admitting each
    // step when all its consumers have been visited. Anything left cycles.
    std::vector<int> pending;
    if (remaining_outputs[exit] == 0) pending.push_back(exit);
    size_t visited = 0;
    while (!pending.empty()) {
        const int current = pending.back();
        pending.pop_back();
        ++visited;
        const auto it = upstream.find(current);
        if (it == upstream.end()) continue;
        for (const int source : it->second)
            if (--remaining_outputs[source] == 0) pending.push_back(source);
    }
    if (visited != steps.size()) return label + " contains a cycle; remove the loop before running";
    return {};
}

json LowerPreparationRecipes(const json& document) {
    if (!document.contains("nodes") || !document.at("nodes").is_array() ||
        !document.contains("links") || !document.at("links").is_array()) {
        Fail("graph document needs nodes and links arrays");
    }
    json lowered;
    lowered["nodes"] = json::array();
    lowered["links"] = json::array();
    lowered["recipe_steps"] = json::object();

    std::map<int, const json*> wrappers;
    for (const auto& node : document.at("nodes")) {
        if (node.at("type").get<int>() == static_cast<int>(gui::NodeType::Subgraph)) {
            wrappers[node.at("id").get<int>()] = &node;
        } else {
            lowered["nodes"].push_back(node);
        }
    }
    if (wrappers.empty()) {
        lowered["links"] = document.at("links");
        return lowered;
    }
    if (!document.contains("subgraphs") || !document.at("subgraphs").is_array()) {
        Fail("the graph has a Subgraph node without saved contents; recreate it from "
             "the original nodes");
    }

    std::set<int> ids;
    for (const auto& node : lowered["nodes"]) ids.insert(node.at("id").get<int>());

    struct Boundary { int node_id; int pin_index; };
    std::map<int, std::vector<Boundary>> recipe_inputs;
    std::map<int, Boundary> recipe_output;
    for (const auto& record : document.at("subgraphs")) {
        const int owner = record.at("node_id").get<int>();
        const auto it = wrappers.find(owner);
        if (it == wrappers.end()) Fail("saved contents reference a missing Subgraph node");
        const json& wrapper = *it->second;
        if (!IsRecipeWrapper(wrapper)) {
            Fail("Subgraph " + NodeLabel(wrapper) +
                 " is a visual group, not a Preparation Recipe, and cannot run. Expand "
                 "it, or mark it as a Preparation Recipe (right-click > Make Preparation "
                 "Recipe)");
        }
        if (!IsKnownContract(Parameter(wrapper, kRecipeContractParameter))) {
            Fail(NodeLabel(wrapper) + " uses recipe contract version '" +
                 Parameter(wrapper, kRecipeContractParameter) +
                 "'; this Engine runs versions 1 and 2");
        }
        if (const auto why = PreparationRecipeRejection(wrapper, record); !why.empty()) {
            Fail(why);
        }
        for (const auto& step : record.at("nodes")) {
            const int id = step.at("id").get<int>();
            if (!ids.insert(id).second) Fail("duplicate node id " + std::to_string(id));
            lowered["nodes"].push_back(step);
            lowered["recipe_steps"][std::to_string(id)] = owner;
        }
        for (const auto& link : record.at("links")) lowered["links"].push_back(link);
        for (const auto& in : record.at("inputs")) {
            recipe_inputs[owner].push_back({in.at("node_id").get<int>(), in.at("pin_index").get<int>()});
        }
        const auto& out = record.at("outputs").at(0);
        recipe_output[owner] = {out.at("node_id").get<int>(), out.at("pin_index").get<int>()};
        wrappers.erase(it);
    }
    if (!wrappers.empty()) {
        Fail("Subgraph " + NodeLabel(*wrappers.begin()->second) + " has no saved contents");
    }

    for (json link : document.at("links")) {
        const int from = link.at("from_node").get<int>();
        const int to = link.at("to_node").get<int>();
        if (const auto out = recipe_output.find(from); out != recipe_output.end()) {
            if (link.value("from_pin_index", 0) != 0) Fail("recipe output pin out of range");
            link["from_node"] = out->second.node_id;
            link["from_pin_index"] = out->second.pin_index;
        }
        if (const auto in = recipe_inputs.find(to); in != recipe_inputs.end()) {
            // The wrapper's input pin i is recipe input i.
            const int pin = link.value("to_pin_index", 0);
            if (pin < 0 || static_cast<size_t>(pin) >= in->second.size()) {
                Fail("a link reaches recipe input " + std::to_string(pin) + ", but the recipe has " +
                     std::to_string(in->second.size()) + " input(s)");
            }
            link["to_node"] = in->second[static_cast<size_t>(pin)].node_id;
            link["to_pin_index"] = in->second[static_cast<size_t>(pin)].pin_index;
        }
        lowered["links"].push_back(std::move(link));
    }
    return lowered;
}

}  // namespace cyxwiz
