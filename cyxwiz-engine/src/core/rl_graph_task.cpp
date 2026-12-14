#include "rl_graph_task.h"

#include "rl_graph_presentation.h"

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

bool EnvironmentSettings(const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links,
                         const gui::MLNode& environment, const std::string& task_setting,
                         std::map<std::string, std::string>& settings, GraphTaskProblem& problem) {
    settings = StoredSettings(environment.parameters);
    problem = {};
    if (task_setting.empty()) return true;
    GraphTask task;
    if (!ReadGraphTask(nodes, links, environment, task, problem)) return false;
    const rl::TaskProblem found = rl::FindTaskProblem(task.document);
    if (!found.message.empty()) {
        problem.message = found.message;
        problem.node_id = GraphTaskNode(task, environment, found.group);
        return false;
    }
    settings[task_setting] = rl::WriteTaskDocument(task.document);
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

const gui::MLNode* TaskEnvironment(const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links,
                                   const gui::MLNode& task_node) {
    for (const auto& link : links) {
        if (link.from_node != task_node.id) continue;
        const gui::MLNode* to = FindNode(nodes, link.to_node);
        if (to && to->type == gui::NodeType::RLEnvironment) return to;
    }
    return nullptr;
}

std::string TaskLinkProblem(const gui::MLNode& from, const gui::NodePin& from_pin, const gui::MLNode& to,
                            size_t to_input) {
    const bool gives_terms = from_pin.type == gui::PinType::Task;
    const bool takes_terms = to_input < to.inputs.size() && to.inputs[to_input].type == gui::PinType::Task;
    if (!gives_terms && !takes_terms) return {};
    if (gives_terms && !takes_terms)
        return std::string(rl::TaskGroupLabel(gui::TaskNodeGroup(from.type))) + " goes to an Environment node's " +
               rl::TaskGroupLabel(gui::TaskNodeGroup(from.type)) + " pin.";
    const int group = static_cast<int>(to_input);
    if (!gives_terms || gui::TaskNodeGroup(from.type) != group || !IsTaskPin(to, to_input))
        return to.name + "'s " + to.inputs[to_input].name + " takes " + NodeOfGroup(group) + ".";
    return {};
}

}  // namespace cyxwiz::rl_graph
