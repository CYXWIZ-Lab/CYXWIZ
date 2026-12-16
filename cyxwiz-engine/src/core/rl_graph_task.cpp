#include "rl_graph_task.h"

#include "graph_node_factory.h"
#include "rl/engine_terms.h"
#include "rl_graph_presentation.h"

#include <algorithm>

namespace cyxwiz::rl_graph {

namespace {

const gui::MLNode* FindNode(const std::vector<gui::MLNode>& nodes, int id) {
    for (const auto& n : nodes)
        if (n.id == id) return &n;
    return nullptr;
}

std::string Param(const gui::MLNode& node, const char* key) {
    const auto it = node.parameters.find(key);
    return it == node.parameters.end() ? std::string() : it->second;
}

// "a Rewards node", "an Observations node"
std::string NodeOfGroup(int group) {
    const std::string label = rl::TaskGroupLabel(group);
    const bool vowel = !label.empty() && std::string("AEIOU").find(label[0]) != std::string::npos;
    return std::string(vowel ? "an " : "a ") + label + " node";
}

// An Environment node's task pins are its first inputs, one per group
bool IsTaskPin(const gui::MLNode& node, size_t input) {
    return node.type == gui::NodeType::RLEnvironment && input < node.inputs.size() &&
           node.inputs[input].type == gui::PinType::Task;
}

}  // namespace

bool ReadGraphTask(const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links,
                   const gui::MLNode& environment, GraphTask& task, GraphTaskProblem& problem) {
    task = {};
    problem = {};
    problem.node_id = environment.id;
    task.document.model = Param(environment, kTaskModelParam);
    if (!rl::ReadTaskFields(Param(environment, kTaskFieldsParam), task.document.fields, problem.message) ||
        !rl::ReadTaskSettings(Param(environment, kTaskSettingsParam), task.document.settings, problem.message) ||
        !rl::ReadTaskWords(Param(environment, kTaskAboutParam), task.document.about, problem.message))
        return false;
    for (int g = 0; g < rl::kTaskGroupCount; ++g) {
        const auto pin = static_cast<size_t>(g);
        if (!IsTaskPin(environment, pin)) continue;
        const gui::MLNode* from = nullptr;
        for (const auto& link : links) {
            if (link.to_node != environment.id || link.to_pin != environment.inputs[pin].id) continue;
            const gui::MLNode* node = FindNode(nodes, link.from_node);
            if (!node) continue;
            if (from) {
                problem.message = "Two nodes feed " + environment.name + "'s " + environment.inputs[pin].name +
                                  ": keep one.";
                problem.node_id = node->id;
                return false;
            }
            from = node;
        }
        if (!from) continue;
        if (gui::TaskNodeGroup(from->type) != g) {
            problem.message =
                environment.name + "'s " + environment.inputs[pin].name + " takes " + NodeOfGroup(g) + ", not " + from->name + ".";
            problem.node_id = from->id;
            return false;
        }
        task.node_ids[pin] = from->id;
        if (!rl::ReadTaskTerms(Param(*from, kTaskTermsParam), task.document.groups[pin], problem.message)) {
            problem.node_id = from->id;
            return false;
        }
    }
    problem = {};
    return true;
}

int GraphTaskNode(const GraphTask& task, const gui::MLNode& environment, int group) {
    if (group < 0 || group >= rl::kTaskGroupCount) return environment.id;
    const int id = task.node_ids[static_cast<size_t>(group)];
    return id < 0 ? environment.id : id;
}

int FindGraphTerm(const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links, int group,
                  const std::string& name, int& index, rl::TaskTerm& term) {
    for (const auto& node : nodes) {
        if (gui::TaskNodeGroup(node.type) != group) continue;
        const bool in_a_task = std::any_of(links.begin(), links.end(), [&](const gui::NodeLink& link) {
            const gui::MLNode* to = link.from_node == node.id ? FindNode(nodes, link.to_node) : nullptr;
            return to && to->type == gui::NodeType::RLEnvironment;
        });
        if (!in_a_task) continue;  // another task's node, put aside
        const auto text = node.parameters.find(kTaskTermsParam);
        std::vector<rl::TaskTerm> terms;
        std::string error;
        if (text == node.parameters.end() || !rl::ReadTaskTerms(text->second, terms, error)) continue;
        for (size_t i = 0; i < terms.size(); ++i) {
            if (terms[i].name != name) continue;
            index = static_cast<int>(i);
            term = terms[i];
            return node.id;
        }
    }
    return -1;
}

bool EnvironmentSettings(const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links,
                         const gui::MLNode& environment, const std::string& task_setting,
                         std::map<std::string, std::string>& settings, GraphTaskProblem& problem) {
    settings = StoredSettings(environment.parameters);
    problem = {};
    if (task_setting.empty()) return true;
    GraphTask task;
    if (!ReadGraphTask(nodes, links, environment, task, problem)) return false;
    rl::TaskProblem found = rl::FindTaskProblem(task.document);
    if (found.message.empty()) found = rl::FindEngineTermProblem(task.document);
    if (!found.message.empty()) {
        problem.message = found.message;
        problem.node_id = GraphTaskNode(task, environment, found.group);
        return false;
    }
    const rl::SplitTask split = rl::SplitTaskDocument(task.document);
    settings[task_setting] = rl::WriteTaskDocument(split.plugin);
    if (!split.engine_terms.empty()) settings[rl::kEngineTermsSetting] = split.engine_terms;
    return true;
}

bool WriteGraphTask(std::vector<gui::MLNode>& nodes, std::vector<gui::NodeLink>& links, int environment_id,
                    const rl::TaskDocument& document, GraphTaskEdit& edit) {
    edit = {};
    size_t at = nodes.size();
    for (size_t i = 0; i < nodes.size(); ++i)
        if (nodes[i].id == environment_id && nodes[i].type == gui::NodeType::RLEnvironment) at = i;
    if (at == nodes.size()) return false;
    {
        gui::MLNode& environment = nodes[at];
        environment.parameters[kTaskModelParam] = document.model;
        environment.parameters[kTaskFieldsParam] = document.fields.empty() ? std::string() : rl::WriteTaskFields(document.fields);
        environment.parameters[kTaskSettingsParam] =
            document.settings.empty() ? std::string() : rl::WriteTaskSettings(document.settings);
        environment.parameters[kTaskAboutParam] = rl::WriteTaskWords(document.about);
    }
    int next_node = 0, next_pin = 0, next_link = 0;
    for (const auto& node : nodes) {
        next_node = std::max(next_node, node.id + 1);
        for (const auto& pin : node.inputs) next_pin = std::max(next_pin, pin.id + 1);
        for (const auto& pin : node.outputs) next_pin = std::max(next_pin, pin.id + 1);
    }
    for (const auto& link : links) next_link = std::max(next_link, link.id + 1);
    static const gui::NodeType kNodeTypes[rl::kTaskGroupCount] = {
        gui::NodeType::TaskObservations, gui::NodeType::TaskRewards, gui::NodeType::TaskEnds, gui::NodeType::TaskStart,
        gui::NodeType::TaskActions};
    for (int g = 0; g < rl::kTaskGroupCount; ++g) {
        const auto pin = static_cast<size_t>(g);
        if (!IsTaskPin(nodes[at], pin)) continue;
        const int pin_id = nodes[at].inputs[pin].id;
        const auto& terms = document.groups[pin];
        gui::MLNode* wired = nullptr;
        for (const auto& link : links) {
            if (link.to_node != environment_id || link.to_pin != pin_id) continue;
            for (auto& node : nodes)
                if (node.id == link.from_node && gui::TaskNodeGroup(node.type) == g) wired = &node;
        }
        if (wired) {
            wired->parameters[kTaskTermsParam] = rl::WriteTaskTerms(terms);
            continue;
        }
        if (terms.empty()) continue;
        gui::MLNode added = gui::CreateGraphNode(kNodeTypes[g], rl::TaskGroupLabel(g), next_node, next_pin);
        if (added.outputs.empty()) continue;
        added.parameters[kTaskTermsParam] = rl::WriteTaskTerms(terms);
        gui::NodeLink link{};
        link.id = next_link++;
        link.from_node = added.id;
        link.from_pin = added.outputs.front().id;
        link.to_node = environment_id;
        link.to_pin = pin_id;
        links.push_back(link);
        edit.added[pin] = added.id;
        nodes.push_back(std::move(added));  // may move the nodes: `at` is an index
    }
    return true;
}

bool HasTaskNodes(const std::vector<gui::NodeLink>& links, const gui::MLNode& environment) {
    for (size_t pin = 0; pin < environment.inputs.size(); ++pin) {
        if (!IsTaskPin(environment, pin)) continue;
        for (const auto& link : links)
            if (link.to_node == environment.id && link.to_pin == environment.inputs[pin].id) return true;
    }
    return false;
}

std::vector<const gui::MLNode*> TaskEnvironments(const std::vector<gui::MLNode>& nodes,
                                                 const std::vector<gui::NodeLink>& links, const gui::MLNode& task_node) {
    std::vector<const gui::MLNode*> fed;
    for (const auto& link : links) {
        if (link.from_node != task_node.id) continue;
        const gui::MLNode* to = FindNode(nodes, link.to_node);
        if (to && to->type == gui::NodeType::RLEnvironment && std::find(fed.begin(), fed.end(), to) == fed.end())
            fed.push_back(to);
    }
    return fed;
}

bool FeedsEnvironment(const std::vector<gui::NodeLink>& links, const gui::MLNode& task_node, int environment_id) {
    return std::any_of(links.begin(), links.end(), [&](const gui::NodeLink& link) {
        return link.from_node == task_node.id && link.to_node == environment_id;
    });
}

std::string TaskLinkProblem(const gui::MLNode& from, const gui::NodePin& from_pin, const gui::MLNode& to,
                            size_t to_input) {
    const bool gives_terms = from_pin.type == gui::PinType::Task;
    const bool takes_terms = to_input < to.inputs.size() && to.inputs[to_input].type == gui::PinType::Task;
    if (!gives_terms && !takes_terms) return {};
    if (gives_terms && !takes_terms) {
        const std::string group = rl::TaskGroupLabel(gui::TaskNodeGroup(from.type));
        return group.empty() ? std::string("Task terms go to an Environment node's task pins.")
                             : group + " goes to an Environment node's " + group + " pin.";
    }
    const int group = static_cast<int>(to_input);
    if (!gives_terms || gui::TaskNodeGroup(from.type) != group || !IsTaskPin(to, to_input))
        return to.name + "'s " + to.inputs[to_input].name + " takes " + NodeOfGroup(group) + ".";
    return {};
}

}  // namespace cyxwiz::rl_graph
