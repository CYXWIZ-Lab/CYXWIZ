#include "rl_task_view.h"

#include "../core/rl/task_document.h"
#include "../core/rl_graph_presentation.h"
#include "../core/rl_task_presentation.h"
#include "../plugin/registries/plugin_environment_registry.h"
#include "../plugin/registries/plugin_task_registry.h"

#include <chrono>
#include <map>

namespace gui {

namespace {

using Clock = std::chrono::steady_clock;

// A task that does not fit is checked again this often, so a model added in
// the plugin's panel (or a file put right outside the graph) is seen
constexpr auto kRecheckEvery = std::chrono::seconds(2);
constexpr size_t kMostViews = 256;

struct Kept {
    std::string signature;  // everything the view is made from
    Clock::time_point checked_at{};
    Clock::time_point used_at{};
    TaskView view;
};

// Room for one more: the view asked for longest ago goes (a node long deleted)
template <typename Map>
void MakeRoom(Map& kept, size_t most) {
    if (kept.size() < most) return;
    auto oldest = kept.begin();
    for (auto it = kept.begin(); it != kept.end(); ++it)
        if (it->second.used_at < oldest->second.used_at) oldest = it;
    kept.erase(oldest);
}

std::string Param(const MLNode& node, const char* key) {
    const auto it = node.parameters.find(key);
    return it == node.parameters.end() ? std::string() : it->second;
}

const MLNode* FindNode(const std::vector<MLNode>& nodes, int id) {
    for (const auto& n : nodes)
        if (n.id == id) return &n;
    return nullptr;
}

void Add(std::string& signature, const std::string& part) {
    signature += std::to_string(part.size());
    signature += ':';
    signature += part;
}

// The plugin whose terms a task is made of when no Environment picks one: the
// only one that offers tasks
std::string OnlyTaskPlugin() {
    const auto ids = cyxwiz::plugin::PluginTaskRegistry::Instance().PluginIds();
    return ids.size() == 1 ? ids.front() : std::string();
}

void Describe(TaskView& view) {
    view.described = !view.plugin_id.empty() &&
                     cyxwiz::plugin::PluginTaskRegistry::Instance().Find(view.plugin_id, view.description);
    if (!view.described) view.description = {};
    else cyxwiz::rl_task::AddEngineKinds(view.description, cyxwiz::rl::EngineTermRegistry::Instance().Kinds());
}

void TakeProblem(TaskView& view, const MLNode& environment, const cyxwiz::rl::TaskProblem& found) {
    view.engine_problem = found.message;
    view.engine_group = found.message.empty() ? -1 : found.group;
    view.engine_term = found.message.empty() ? -1 : found.term;
    view.engine_node =
        found.message.empty() ? -1 : cyxwiz::rl_graph::GraphTaskNode(view.task, environment, found.group);
}

// The plugin's check of its part, then what the Engine's own terms need of the environment
void Check(TaskView& view, const MLNode& environment) {
    view.checked = false;
    view.check = {};
    view.plugin_error.clear();
    view.quantities_known = false;
    view.quantities.clear();
    if (view.described && view.read)
        view.checked = cyxwiz::plugin::PluginTaskRegistry::Instance().Check(view.plugin_id, view.written, view.check,
                                                                            view.plugin_error);
    if (view.split.engine_term_count == 0) return;
    cyxwiz::plugin::PluginEnvironmentRegistry::Environment made;
    std::string not_described;
    if (view.checked && view.check.fits) {
        auto settings = cyxwiz::rl_graph::StoredSettings(environment.parameters);
        const auto& environments = cyxwiz::plugin::PluginEnvironmentRegistry::Instance();
        cyxwiz::plugin::PluginEnvironmentRegistry::Environment picked;
        if (environments.Find(Param(environment, "environment"), picked)) {
            settings[picked.info.task_setting] = view.written;
            view.quantities_known = environments.Describe(picked.key, settings, made, not_described);
        }
        if (view.quantities_known) view.quantities = made.info.quantities;
    }
    if (view.checked)
        view.check = cyxwiz::rl_task::WholeTaskCheck(view.task.document, view.split, std::move(view.check),
                                                     cyxwiz::rl::EngineTermRegistry::Instance().Kinds(),
                                                     view.quantities_known ? &view.quantities : nullptr);
    // What the document alone shows comes first, then the Engine's terms
    cyxwiz::rl::TaskProblem found = cyxwiz::rl::FindTaskProblem(view.task.document);
    if (found.message.empty())
        found = cyxwiz::rl::FindEngineTermProblem(view.task.document, view.quantities_known ? &made.info : nullptr);
    if (found.message.empty() && !view.quantities_known) found.message = not_described;
    TakeProblem(view, environment, found);
}

// The view of an Environment node's task
void Build(const std::vector<MLNode>& nodes, const std::vector<NodeLink>& links, const MLNode& environment,
           TaskView& view) {
    view = {};
    view.environment_id = environment.id;
    cyxwiz::plugin::PluginEnvironmentRegistry::Environment picked;
    if (cyxwiz::plugin::PluginEnvironmentRegistry::Instance().Find(Param(environment, "environment"), picked)) {
        view.environment_known = true;
        view.takes_task = !picked.info.task_setting.empty();
        if (view.takes_task) view.plugin_id = picked.plugin_id;
    }
    if (view.plugin_id.empty()) view.plugin_id = OnlyTaskPlugin();
    Describe(view);
    cyxwiz::rl_graph::GraphTaskProblem problem;
    view.read = cyxwiz::rl_graph::ReadGraphTask(nodes, links, environment, view.task, problem);
    if (!view.read) {
        view.engine_problem = problem.message;
        view.engine_node = problem.node_id;
        return;
    }
    view.split = cyxwiz::rl::SplitTaskDocument(view.task.document);
    view.written = cyxwiz::rl::WriteTaskDocument(view.split.plugin);
    TakeProblem(view, environment, cyxwiz::rl::FindTaskProblem(view.task.document));
    // The plugin is asked whatever the Engine saw: its check also gives the
    // names the terms pick from. Only the environment that takes the task has
    // a model for it.
    if (view.takes_task) Check(view, environment);
}

// The view of a task node that feeds no Environment: its own terms, and the
// kinds of the only plugin that offers tasks
void BuildAlone(const MLNode& node, TaskView& view) {
    view = {};
    view.plugin_id = OnlyTaskPlugin();
    Describe(view);
    const int group = TaskNodeGroup(node.type);
    if (group < 0) return;
    view.read = cyxwiz::rl::ReadTaskTerms(Param(node, cyxwiz::rl_graph::kTaskTermsParam),
                                          view.task.document.groups[static_cast<size_t>(group)], view.engine_problem);
    if (view.read) {
        view.task.node_ids[static_cast<size_t>(group)] = node.id;
    } else {
        view.engine_node = node.id;
    }
}

// The Environment node whose task a task node is part of: of the ones it feeds, the first whose
// environment takes its task from the graph, else the first
const MLNode* EnvironmentOf(const std::vector<MLNode>& nodes, const std::vector<NodeLink>& links, const MLNode& node) {
    if (node.type == NodeType::RLEnvironment) return &node;
    const auto fed = cyxwiz::rl_graph::TaskEnvironments(nodes, links, node);
    if (fed.size() > 1) {
        cyxwiz::plugin::PluginEnvironmentRegistry::Environment picked;
        for (const MLNode* environment : fed)
            if (cyxwiz::plugin::PluginEnvironmentRegistry::Instance().Find(Param(*environment, "environment"), picked) &&
                !picked.info.task_setting.empty())
                return environment;
    }
    return fed.empty() ? nullptr : fed.front();
}

}  // namespace

const TaskView& TaskViewOf(const std::vector<MLNode>& nodes, const std::vector<NodeLink>& links, const MLNode& node,
                           bool watched) {
    static std::map<int, Kept> kept;  // by the Environment node's id; a lone task node: minus its id, minus one
    const MLNode* environment = EnvironmentOf(nodes, links, node);

    std::string signature;
    const auto& tasks = cyxwiz::plugin::PluginTaskRegistry::Instance();
    Add(signature, std::to_string(tasks.Changes()));  // a plugin loaded, unloaded or loaded again
    // And one that offers environments but no tasks: which environment is known follows it
    Add(signature, std::to_string(cyxwiz::plugin::PluginEnvironmentRegistry::Instance().GetCount()));
    // The Python bundles were read again, or the code of one approved
    Add(signature, std::to_string(cyxwiz::rl::EngineTermRegistry::Instance().Changes()));
    if (environment) {
        for (const auto& [name, value] : cyxwiz::rl_graph::StoredSettings(environment->parameters)) {
            Add(signature, name);
            Add(signature, value);
        }
        Add(signature, Param(*environment, "environment"));
        Add(signature, Param(*environment, cyxwiz::rl_graph::kTaskModelParam));
        Add(signature, Param(*environment, cyxwiz::rl_graph::kTaskFieldsParam));
        Add(signature, Param(*environment, cyxwiz::rl_graph::kTaskSettingsParam));
        Add(signature, Param(*environment, cyxwiz::rl_graph::kTaskAboutParam));
        Add(signature, environment->name);
        for (const auto& pin : environment->inputs) {
            if (pin.type != PinType::Task) continue;
            for (const auto& link : links) {
                if (link.to_node != environment->id || link.to_pin != pin.id) continue;
                const MLNode* from = FindNode(nodes, link.from_node);
                if (!from) continue;
                Add(signature, std::to_string(pin.id) + "<" + std::to_string(from->id) + "/" +
                                   std::to_string(static_cast<int>(from->type)) + "/" + from->name);
                Add(signature, Param(*from, cyxwiz::rl_graph::kTaskTermsParam));
            }
        }
    } else {
        Add(signature, Param(node, cyxwiz::rl_graph::kTaskTermsParam));
    }

    const int key = environment ? environment->id : -node.id - 1;
    const auto now = Clock::now();
    auto it = kept.find(key);
    if (it != kept.end() && it->second.signature == signature) {
        Kept& same = it->second;
        same.used_at = now;
        const bool fits = same.view.checked && same.view.check.fits;
        if (watched && environment && same.view.takes_task && !fits && now - same.checked_at >= kRecheckEvery) {
            Check(same.view, *environment);
            same.checked_at = now;
        }
        return same.view;
    }
    if (it == kept.end()) MakeRoom(kept, kMostViews);
    Kept& fresh = kept[key];
    fresh.signature = std::move(signature);
    fresh.checked_at = now;
    fresh.used_at = now;
    if (environment) Build(nodes, links, *environment, fresh.view);
    else BuildAlone(node, fresh.view);
    return fresh.view;
}

std::map<std::string, std::string> GraphEnvironmentSettings(const std::vector<MLNode>& nodes,
                                                            const std::vector<NodeLink>& links, const MLNode& environment,
                                                            const std::string& task_setting, bool watched,
                                                            std::string* problem) {
    std::map<std::string, std::string> settings = cyxwiz::rl_graph::StoredSettings(environment.parameters);
    if (task_setting.empty()) return settings;
    const TaskView& view = TaskViewOf(nodes, links, environment, watched);
    if (view.read && view.engine_problem.empty()) {
        settings[task_setting] = view.written;
        if (!view.split.engine_terms.empty()) settings[cyxwiz::rl::kEngineTermsSetting] = view.split.engine_terms;
    } else if (problem) {
        *problem = view.engine_problem;
    }
    return settings;
}

bool ReadTaskNodeTerms(const MLNode& node, std::vector<cyxwiz::rl::TaskTerm>& terms, std::string& error) {
    // Asked every frame for every task node on the canvas: the text is parsed when it changes
    struct Read {
        std::string text;
        bool ok = false;
        std::vector<cyxwiz::rl::TaskTerm> terms;
        std::string error;
        Clock::time_point used_at{};
    };
    static std::map<int, Read> kept;  // by node id
    const auto found = node.parameters.find(cyxwiz::rl_graph::kTaskTermsParam);
    static const std::string none;
    const std::string& text = found == node.parameters.end() ? none : found->second;
    auto it = kept.find(node.id);
    if (it == kept.end() || it->second.text != text) {
        if (it == kept.end()) {
            MakeRoom(kept, kMostViews);
            it = kept.emplace(node.id, Read{}).first;
        }
        Read& read = it->second;
        read.text = text;
        read.terms.clear();
        read.error.clear();
        read.ok = cyxwiz::rl::ReadTaskTerms(text, read.terms, read.error);
    }
    it->second.used_at = Clock::now();
    terms = it->second.terms;
    error = it->second.error;
    return it->second.ok;
}

}  // namespace gui
