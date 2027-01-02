// Properties panel: the per-node editors (TOFIX129 A7). Only the node types
// whose metadata says Custom come here (the NER vocabularies and sequence
// nodes, the simulation signals) plus the fallback for types with no
// metadata parameters (activations, Flatten, Reshape, Augmentation, plugin
// nodes, and the generic key/value editor). Every row goes through
// properties_rows so it carries its truth chip and the shared look.
#include "properties_node_editors.h"
#include "../core/file_dialogs.h"
#include "../core/node_metadata_registry.h"
#include <charconv>
#include <limits>
#include "node_editor.h"
#include "../core/rl/replay_buffer.h"
#include "../core/rl_graph_presentation.h"
#include "../plugin/builtin/classic_control_environments.h"
#include "../plugin/plugin_manager.h"
#include "../plugin/registries/plugin_environment_registry.h"
#include "icons.h"
#include "properties_rows.h"
#include "properties_task_nodes.h"
#include "rl_task_view.h"
#include "simulation_scope_plot.h"
#include "ui_buttons.h"
#include "ui_widgets.h"
#include "ui_tokens.h"
#include "rl_setting_field.h"
#include <cyxwiz/device.h>
#include <imgui.h>
#include <imgui_stdlib.h>
#include <spdlog/spdlog.h>
#include <algorithm>
#include <optional>
#include <set>
#include <utility>
#include <chrono>
#include <map>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <set>
#include <string>
#include <vector>

namespace gui::properties_node_editors {
namespace {

struct TrainingDeviceMemory {
    std::string name;
    uint64_t bytes = 0;  // 0: not known
};

// The device a run trains on (Preferences > Devices), its name and memory:
// asked once per choice, since a device query is too slow for every frame
TrainingDeviceMemory SelectedTrainingDeviceMemory() {
    static std::optional<std::pair<cyxwiz::DeviceType, int>> asked;
    static TrainingDeviceMemory known;
    const auto selected = cyxwiz::Device::GetProcessDevice();
    if (!selected) return {};
    const auto key = std::make_pair(selected->type, selected->device_id);
    if (asked != key) {
        asked = key;
        known = {};
        const cyxwiz::DeviceInfo info = cyxwiz::Device(key.first, key.second).GetInfo();
        if (info.memory_total_known && info.memory_total > 0) {
            known.name = info.name;
            known.bytes = info.memory_total;
        }
    }
    return known;
}

std::string ParamOr(const MLNode& node,
                    const char* key,
                    const char* fallback = "") {
    auto it = node.parameters.find(key);
    return it != node.parameters.end() ? it->second : fallback;
}

float ParseFiniteFloatOr(const std::string& text, float fallback) {
    try {
        size_t consumed = 0;
        const float value = std::stof(text, &consumed);
        return consumed == text.size() && std::isfinite(value)
                   ? value
                   : fallback;
    } catch (...) {
        return fallback;
    }
}

int ParseIntOr(const std::string& text, int fallback) {
    try {
        size_t consumed = 0;
        const int value = std::stoi(text, &consumed);
        return consumed == text.size() ? value : fallback;
    } catch (...) {
        return fallback;
    }
}

// The rows below show the stored value, or `fallback` when the node has
// none, and write the node only on a change (displaying never writes).

bool TextRow(MLNode& node,
             const char* key,
             const char* label,
             const char* fallback = "",
             ImGuiInputTextFlags flags = 0) {
    const std::string value = ParamOr(node, key, fallback);
    char buffer[256] = {};
    std::strncpy(buffer, value.c_str(), sizeof(buffer) - 1);
    properties_rows::Label(label);
    ImGui::PushID(key);
    const bool changed = ImGui::InputText("##v", buffer, sizeof(buffer), flags);
    if (changed) node.parameters[key] = buffer;
    ImGui::PopID();
    properties_rows::Status(key);
    return changed;
}

bool BoolRow(MLNode& node, const char* key, const char* label, bool fallback) {
    const std::string value = ParamOr(node, key, fallback ? "true" : "false");
    bool enabled = value == "true";
    properties_rows::Label(label);
    ImGui::PushID(key);
    const bool changed = ImGui::Checkbox("##v", &enabled);
    if (changed) node.parameters[key] = enabled ? "true" : "false";
    ImGui::PopID();
    properties_rows::Status(key);
    return changed;
}

bool EnumRow(MLNode& node,
             const char* key,
             const char* label,
             const char* const* values,
             int value_count,
             const char* fallback) {
    const std::string value = ParamOr(node, key, fallback);
    int current = 0;
    for (int i = 0; i < value_count; ++i) {
        if (value == values[i]) current = i;
    }
    properties_rows::Label(label);
    ImGui::PushID(key);
    const bool changed = ImGui::Combo("##v", &current, values, value_count);
    if (changed) node.parameters[key] = values[current];
    ImGui::PopID();
    properties_rows::Status(key);
    return changed;
}

// InputFloat with `min_value` as the floor; `format` is the stored precision.
bool FloatRow(MLNode& node,
              const char* key,
              const char* label,
              float fallback,
              float min_value = -INFINITY,
              float step = 0.1f,
              const char* format = "%.3f") {
    float v = std::max(ParseFiniteFloatOr(ParamOr(node, key), fallback), min_value);
    properties_rows::Label(label);
    ImGui::PushID(key);
    const bool changed = ImGui::InputFloat("##v", &v, step, step * 10.0f, format);
    if (changed) {
        v = std::max(v, min_value);
        char buf[32];
        std::snprintf(buf, sizeof(buf), format, v);
        node.parameters[key] = buf;
    }
    ImGui::PopID();
    properties_rows::Status(key);
    return changed;
}


void Note(const char* text) {
    const auto& t = cyxwiz::ui::CurrentTokens();
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextColored(t.text_dim, "%s", text);
    ImGui::PopTextWrapPos();
}

// A one-line description of a node type with no settings (an activation).
void Formula(const char* what, const char* formula) {
    const auto& t = cyxwiz::ui::CurrentTokens();
    ImGui::TextUnformatted(what);
    ImGui::TextColored(t.text_dim, "%s", formula);
}

void RenderSignalScope(MLNode& node, RenderNodePropertiesContext& context) {
    const auto& t = cyxwiz::ui::CurrentTokens();
    int win = std::clamp(ParseIntOr(ParamOr(node, "window_size"), 500), 10, 100000);
    bool auto_scale = ParamOr(node, "auto_scale", "true") == "true";  // the node's default is on
    {
        properties_rows::Rows rows("##scope");
        if (rows.ok) {
            properties_rows::Label("Window size");
            if (ImGui::InputInt("##scope_win", &win)) {
                win = std::clamp(win, 10, 100000);
                node.parameters["window_size"] = std::to_string(win);
                if (context.node_editor)
                    context.node_editor->GetSimulationSession().SetNodeParameter(node.id, "window_size",
                                                                                 node.parameters["window_size"]);
            }
            properties_rows::Status("window_size");
            properties_rows::Label("Auto scale");
            if (ImGui::Checkbox("##scope_auto", &auto_scale)) node.parameters["auto_scale"] = auto_scale ? "true" : "false";
            properties_rows::Status("auto_scale");
        }
    }

    // The run's history of this Scope, collected by the simulation session
    // whether or not this panel is drawn.
    std::vector<float> t_arr;
    std::vector<float> v_arr;
    if (context.node_editor) context.node_editor->GetSimulationSession().CopyScope(node.id, t_arr, v_arr);
    if (t_arr.empty()) Note("Connect one scalar signal and run the simulation to view data.");

    DrawScopeTrace("##scope_plot", "Signal", t_arr, v_arr, ImVec2(-1, 200), auto_scale, t.series[0]);
    if (cyxwiz::ui::SecondaryButton("Clear") && context.node_editor)
        context.node_editor->GetSimulationSession().ClearScope(node.id);
    ImGui::SameLine();
    ImGui::TextColored(t.text_dim, "Samples: %d", static_cast<int>(t_arr.size()));
}

// ========== Reinforcement learning (TOFIX195 S4.3) ==========

std::vector<cyxwiz::rl_graph::ListedEnvironment> ListedEnvironments() {
    std::vector<cyxwiz::rl_graph::ListedEnvironment> out;
    auto& plugins = cyxwiz::plugin::PluginManager::Instance();
    for (const auto& e : cyxwiz::plugin::PluginEnvironmentRegistry::Instance().Environments()) {
        std::string provider = "CyxWiz (built in)";
        if (e.plugin_id != cyxwiz::plugin::kBuiltinEnvironmentProviderId) {
            const auto* loaded = plugins.GetLoadedPlugin(e.plugin_id);
            provider = loaded && !loaded->manifest.name.empty() ? loaded->manifest.name : e.plugin_id;
        }
        out.push_back({e.key, provider, e.info});
    }
    return out;
}

// The environment as a node's settings make it (the plugin's DescribeEnvironment),
// asked again when the settings change or every 2 s, not every frame
bool DescribedEnvironment(const std::string& key, const std::map<std::string, std::string>& settings,
                          cyxwiz::plugin::PluginEnvironmentRegistry::Environment& out, std::string& error) {
    struct Cached {
        std::string key;
        std::map<std::string, std::string> settings;
        std::chrono::steady_clock::time_point at;
        bool ok = false;
        cyxwiz::plugin::PluginEnvironmentRegistry::Environment environment{};
        std::string error{};
    };
    static std::vector<Cached> cache;
    const auto now = std::chrono::steady_clock::now();
    for (auto it = cache.begin(); it != cache.end(); ++it) {
        if (it->key != key || it->settings != settings) continue;
        if (now - it->at < std::chrono::seconds(2)) {
            out = it->environment;
            error = it->error;
            return it->ok;
        }
        cache.erase(it);
        break;
    }
    Cached entry{key, settings, now};
    entry.ok = cyxwiz::plugin::PluginEnvironmentRegistry::Instance().Describe(key, settings, entry.environment, entry.error);
    if (cache.size() >= 16) cache.erase(cache.begin());
    cache.push_back(entry);
    out = entry.environment;
    error = entry.error;
    return entry.ok;
}

void FactRows(const std::vector<cyxwiz::rl_graph::Fact>& facts) {
    for (const auto& f : facts) properties_rows::ReadOnly(f.label.c_str(), f.value, "");
}

// One plugin setting of an Environment node (stored as setting.<key>)
bool RenderEnvironmentSetting(MLNode& node, const cyxwiz::plugin::PluginEnvironmentSetting& s) {
    const std::string key = cyxwiz::rl_graph::kSettingPrefix + s.key;
    std::string value = ParamOr(node, key.c_str(), s.default_value.c_str());
    properties_rows::Label(s.label.c_str(), false, s.description.c_str());
    ImGui::PushID(key.c_str());
    const bool edited = EnvironmentSettingField(s, value);
    ImGui::PopID();
    if (edited) node.parameters[key] = value;
    properties_rows::Status(key.c_str());
    return edited;
}

// The settings of an Environment node this panel shows (GraphEnvironmentSettings)
std::map<std::string, std::string> GraphSettings(const MLNode& env_node, const std::string& task_setting,
                                                 NodeEditor* editor) {
    return editor ? GraphEnvironmentSettings(editor->GetNodes(), editor->GetLinks(), env_node, task_setting, true)
                  : cyxwiz::rl_graph::StoredSettings(env_node.parameters);
}

// Environment: the environment list, its facts, the copies and the plugin's
// own settings (stored as setting.<key>); for an environment whose task is
// built in the graph, also the task's model, whether it fits and its settings
bool RenderEnvironment(MLNode& node, NodeEditor* editor) {
    using cyxwiz::rl_graph::kSettingPrefix;
    bool edited = false;
    const std::string current = ParamOr(node, "environment", "cyxwiz.builtin:CartPole-v1");
    const auto listed = ListedEnvironments();
    const auto choices = cyxwiz::rl_graph::EnvironmentChoices(listed, current);
    properties_rows::Rows rows("##rl_env");
    if (!rows.ok) return false;
    properties_rows::Label("Environment", true);
    std::string shown = current;
    for (const auto& c : choices)
        if (c.key == current) shown = c.label;
    ImGui::SetNextItemWidth(-FLT_MIN);
    if (ImGui::BeginCombo("##environment", shown.c_str())) {
        for (const auto& c : choices) {
            if (ImGui::Selectable(c.label.c_str(), c.key == current) && c.key != current) {
                node.parameters["environment"] = c.key;
                for (auto it = node.parameters.begin(); it != node.parameters.end();)
                    it = it->first.rfind(kSettingPrefix, 0) == 0 ? node.parameters.erase(it) : std::next(it);
                edited = true;
            }
        }
        ImGui::EndCombo();
    }
    properties_rows::Status("environment");
    const bool task_from_graph = editor && properties_task_nodes::TakesTaskFromGraph(node, *editor);
    if (task_from_graph && properties_task_nodes::RenderTaskModelRow(node, *editor)) edited = true;

    const cyxwiz::rl_graph::ListedEnvironment* env = nullptr;
    for (const auto& e : listed)
        if (e.key == ParamOr(node, "environment", current.c_str())) env = &e;
    int copies = std::clamp(ParseIntOr(ParamOr(node, "copies", "8"), 8), 1, 1024);
    properties_rows::Label("Copies", true, "Copies stepped side by side; one rollout is copies x steps per copy");
    ImGui::SetNextItemWidth(-FLT_MIN);
    if (ImGui::InputInt("##copies", &copies)) {
        node.parameters["copies"] = std::to_string(std::clamp(copies, 1, 1024));
        edited = true;
    }
    properties_rows::Status("copies");
    if (!env) {
        properties_rows::Note("No loaded plugin offers this environment: load its plugin in Plugin Manager, or pick another "
                              "environment.");
        return edited;
    }
    // As the node's settings make it: an extra observation changes what it observes
    cyxwiz::plugin::PluginEnvironmentRegistry::Environment described;
    std::string reason;
    const bool ok = DescribedEnvironment(env->key, GraphSettings(node, env->info.task_setting, editor), described, reason);
    // A task still being put together has no sizes yet: its facts come when it fits (the Task
    // section below says what it lacks)
    if (ok || !task_from_graph) FactRows(cyxwiz::rl_graph::EnvironmentFacts(ok ? described.info : env->info));
    if (!ok && !reason.empty() && !task_from_graph) properties_rows::Note(reason.c_str());
    // A task's model can leave some of the plugin's settings without a meaning: the description leaves them out
    const auto& settings = ok && !described.info.settings.empty() ? described.info.settings : env->info.settings;
    if (editor) {
        ImGui::TableNextRow();
        ImGui::TableSetColumnIndex(1);
        if (cyxwiz::ui::LinkButton("Task rules")) editor->ShowRLTaskRules(node.id);
        cyxwiz::ui::Tooltip("How an episode starts and ends, what the policy sees and does and what it is rewarded for. "
                            "Opens the Task rules tab of the RL Training Dashboard.");
    }
    // The main settings first, then each section under its heading, in the plugin's order; a task
    // from the graph has its own sections after the main settings
    std::vector<std::string> sections{""};
    for (const auto& s : settings)
        if (std::find(sections.begin(), sections.end(), s.section) == sections.end()) sections.push_back(s.section);
    // Beside a task from the graph the plugin's other sections start closed: the task's own
    // sections come first and take the room. Kept open per node once opened.
    static std::set<std::pair<int, std::string>> opened_sections;
    for (const auto& section : sections) {
        bool open = true;
        if (task_from_graph && !section.empty()) {
            const std::pair<int, std::string> key{node.id, section};
            open = opened_sections.count(key) != 0;
            const bool now = properties_rows::SectionToggle(section.c_str(), open);
            if (now != open) {
                if (now) opened_sections.insert(key);
                else opened_sections.erase(key);
            }
            open = now;
        } else {
            properties_rows::Section(section.c_str());
        }
        if (open)
            for (const auto& s : settings)
                if (s.section == section && RenderEnvironmentSetting(node, s)) edited = true;
        if (section.empty() && task_from_graph && properties_task_nodes::RenderTaskSections(node, *editor)) edited = true;
    }
    return edited;
}

}  // namespace

void RenderRlNodeFacts(MLNode& node, RenderNodePropertiesContext context) {
    if (!context.node_editor) return;
    auto& editor = *context.node_editor;
    const auto& nodes = editor.GetNodes();
    const auto& links = editor.GetLinks();
    const MLNode* env_node = cyxwiz::rl_graph::UpstreamEnvironment(nodes, links, node.id);
    cyxwiz::plugin::PluginEnvironmentRegistry::Environment env;
    std::string describe_error;
    const bool known = env_node && cyxwiz::plugin::PluginEnvironmentRegistry::Instance().Find(
                                       ParamOr(*env_node, "environment"), env);
    // As its Environment's settings make it (the observation it feeds the networks)
    if (known)
        DescribedEnvironment(env.key, GraphSettings(*env_node, env.info.task_setting, &editor), env, describe_error);
    properties_rows::Rows rows("##rl_facts");
    if (!rows.ok) return;
    if (node.type == NodeType::ValueHead) {
        FactRows(cyxwiz::rl_graph::ValueHeadFacts(cyxwiz::rl_graph::UpstreamUnits(nodes, links, node.id)));
        return;
    }
    if (node.type == NodeType::QHead) {
        // The actions SAC's and TD3's Q networks take; the choices DQN's gives a value each
        const NodeType learner = cyxwiz::rl_graph::LearnerFed(nodes, links, node.id);
        const bool dqn = learner == NodeType::DQN;
        const size_t actions = !known || env.info.OneChoice() != dqn
                                   ? 0
                                   : static_cast<size_t>(std::max(dqn ? env.info.ChoiceCount() : env.info.ActionSize(), 0));
        FactRows(cyxwiz::rl_graph::QHeadFacts(cyxwiz::rl_graph::UpstreamUnits(nodes, links, node.id), actions, learner));
        return;
    }
    if (!known) {
        properties_rows::Note(env_node ? "Its Environment is not offered by a loaded plugin."
                                       : "Connect it from an Environment's Observation through layers to see what "
                                         "it adds.");
        return;
    }
    if (node.type == NodeType::PolicyHead) {
        // As the learner it feeds makes it (SAC: a squashed Gaussian; TD3: a tanh action)
        FactRows(cyxwiz::rl_graph::PolicyHeadFacts(env.info, cyxwiz::rl_graph::UpstreamUnits(nodes, links, node.id),
                                                   cyxwiz::rl_graph::LearnerFed(nodes, links, node.id)));
        return;
    }
    const bool sac = node.type == NodeType::SAC;
    const bool td3 = node.type == NodeType::TD3;
    const bool dqn = node.type == NodeType::DQN;
    if (sac || td3 || dqn) {
        // SAC, TD3, DQN: what the replay buffer takes on the training device
        // (TOFIX216); DQN keeps each step's choice as one value
        const bool fits_learner = env.info.OneChoice() == dqn;
        long long buffer = 0;
        try {
            buffer = std::stoll(ParamOr(node, "buffer_size", "1000000"));
        } catch (...) {
            buffer = 0;
        }
        if (buffer > 0 && fits_learner) {
            const uint64_t bytes =
                cyxwiz::rl::ReplayBuffer::BytesFor(buffer, static_cast<size_t>(std::max(env.info.ObservationSize(), 0)),
                                                   dqn ? 1 : static_cast<size_t>(std::max(env.info.ActionSize(), 0)));
            const TrainingDeviceMemory device = SelectedTrainingDeviceMemory();
            const auto fit = cyxwiz::rl_graph::ReplayFitText(bytes, device.name, device.bytes);
            FactRows({{"Replay buffer", fit.text}});
            if (!fit.advice.empty()) properties_rows::Note(fit.advice.c_str());
        }
        if (sac && !env.info.OneChoice() && ParamOr(node, "target_entropy_mode", "auto") != "typed")
            FactRows({{"Target entropy", cyxwiz::rl_graph::AutoTargetEntropyText(
                                             static_cast<size_t>(std::max(env.info.ActionSize(), 0)))}});
        if (td3 && !env.info.OneChoice())
            FactRows({{"Exploration", cyxwiz::rl_graph::ExplorationNoiseText(
                                          ParamOr(node, "action_noise", "normal") != "none",
                                          ParamOr(node, "action_noise_std", "0.1"))}});
        if (dqn && fits_learner) {
            const auto number = [&node](const char* key, const char* fallback) {
                try {
                    return std::stod(ParamOr(node, key, fallback));
                } catch (...) {
                    return std::nan("");
                }
            };
            FactRows({{"Exploration", cyxwiz::rl_graph::ExplorationScheduleText(
                                          static_cast<float>(number("exploration_initial_eps", "1.0")),
                                          static_cast<float>(number("exploration_final_eps", "0.05")),
                                          static_cast<float>(number("exploration_fraction", "0.1")),
                                          static_cast<int64_t>(std::max(number("total_timesteps", "1000000"), 0.0)))}});
        }
        if (!fits_learner)
            properties_rows::Note(sac   ? "SAC learns continuous actions; this environment has a choice of actions: "
                                          "train it with PPO or DQN."
                                  : td3 ? "TD3 learns continuous actions; this environment has a choice of actions: "
                                          "train it with PPO or DQN."
                                        : "DQN chooses among actions; this environment has continuous actions: train "
                                          "it with SAC, TD3 or PPO.");
    }
    // Its trained policy (TOFIX195 S5; SAC's since TOFIX216 S4, TD3's since U4, DQN's since V4): play,
    // save, load
    const cyxwiz::ui::Tokens& tokens = cyxwiz::ui::CurrentTokens();
    {
        properties_rows::Label("Trained policy", false, "The policy of the last run, or one loaded from a .cyxmodel");
        properties_rows::Value(editor.RLPolicyLine(), editor.HasRLPolicy() ? tokens.text : tokens.text_dim);
        properties_rows::Status("");
        properties_rows::Label("");
        std::string why;
        const char* load = "Load policy...";
        if (editor.HasRLPolicy()) {
            if (cyxwiz::ui::PrimaryButton(ICON_FA_PLAY " Play", true, nullptr, cyxwiz::ui::ButtonSize::Small)) {
                if (!editor.PlayRLPolicy(why)) spdlog::error("Play policy: {}", why);
            }
            ImGui::SameLine();
            if (cyxwiz::ui::SecondaryButton("Save...")) editor.SaveRLPolicy(why);
            // Load goes under them when the cell is narrow
            // (the cursor is at the start of the next line: its x plus the room is the cell's right edge)
            const float load_w = cyxwiz::ui::ButtonWidth(load, cyxwiz::ui::ButtonSize::Small);
            const float cell_right = ImGui::GetCursorScreenPos().x + ImGui::GetContentRegionAvail().x;
            if (cell_right - (ImGui::GetItemRectMax().x + ImGui::GetStyle().ItemSpacing.x) >= load_w) ImGui::SameLine();
        }
        if (cyxwiz::ui::SecondaryButton(load)) editor.ChooseRLPolicyForGraph(why);
        properties_rows::Status("");
        if (!editor.RLPolicyMessage().empty()) properties_rows::Note(editor.RLPolicyMessage().c_str());
    }

    // The tuned settings for its environment
    const auto preset = sac   ? cyxwiz::rl_graph::TunedSacSettings(env.info.id)
                        : td3 ? cyxwiz::rl_graph::TunedTd3Settings(env.info.id)
                        : dqn ? cyxwiz::rl_graph::TunedDqnSettings(env.info.id)
                              : cyxwiz::rl_graph::TunedPpoSettings(env.info.id);
    if (!preset) return;
    properties_rows::Label("Tuned for", false, "Load tuned settings for this environment");
    if (cyxwiz::ui::SecondaryButton(env.info.id.c_str())) {
        for (const auto& [k, v] : preset->learner) node.parameters[k] = v;
        if (MLNode* e = editor.GetNodeForConfiguration(env_node->id))
            for (const auto& [k, v] : preset->environment) e->parameters[k] = v;
        for (const auto& l : links) {
            if (l.to_node != node.id) continue;
            MLNode* head = editor.GetNodeForConfiguration(l.from_node);
            if (head && head->type == NodeType::PolicyHead)
                for (const auto& [k, v] : preset->policy_head) head->parameters[k] = v;
        }
        if (context.invalidate_shapes) context.invalidate_shapes();
    }
    cyxwiz::ui::Tooltip((preset->source + (preset->layers_note.empty() ? "" : ". " + preset->layers_note)).c_str());
    properties_rows::Status("");
}

namespace {
void LanguageProperties(MLNode& node, const cyxwiz::NodeMetadata& metadata,
                        RenderNodePropertiesContext context) {
    namespace ui = cyxwiz::ui;
    static const std::map<std::string, std::string> labels = {
        {"graph", "Decoder graph"}, {"checkpoint", "Checkpoint directory"}, {"package", "Frozen package (optional)"},
        {"prompts", "Prompts (JSONL)"}, {"pairs", "Reviewed pairs (JSONL)"}, {"seed", "Seed"},
        {"folder", "Output directory"}, {"scorer", "Reward model (JSON)"}, {"epochs", "Epochs"},
        {"rate", "Learning rate"}, {"cycles", "Rollout cycles"}, {"passes", "Passes per batch"},
        {"microbatch", "Microbatch size"}, {"answers", "Answers per prompt"}, {"tokens", "Maximum new tokens"},
        {"clip", "Policy clip"}, {"kl", "KL weight"}, {"discount", "Discount"}, {"lambda", "GAE lambda"},
        {"value_clip", "Value clip"}, {"value_weight", "Value loss weight"}, {"normalize", "Normalize advantages"},
        {"bootstrap", "Bootstrap at token limit"}, {"context_terminal", "Treat full context as terminal"},
        {"per_token", "Weight by token count"}
    };
    Note(metadata.brief_description.c_str());
    ImGui::PushID(node.id);
    for (const auto& spec : metadata.parameters) {
        const auto& key = spec.name;
        const auto it = node.parameters.find(key);
        std::string value = it == node.parameters.end() ? "" : it->second;
        const auto label = labels.find(key);
        const char* title = label == labels.end() ? key.c_str() : label->second.c_str();
        ImGui::PushID(key.c_str());
        bool changed = false;
        bool remember = true;
        if (spec.type == "bool") {
            bool enabled = value == "true";
            changed = ImGui::Checkbox(title, &enabled);
            if (changed) value = enabled ? "true" : "false";
        } else if (spec.type == "directory" || spec.type == "file") {
            ui::FieldLabel(title);
            // A selection change removes the field before deactivation is
            // delivered. Write through, coalescing one undo per activation.
            static ImGuiID recorded = 0;
            const auto id = ImGui::GetID("##path");
            ImGui::SetNextItemWidth(-1);
            changed = ImGui::InputText("##path", &value);
            if (ImGui::IsItemActivated()) recorded = 0;
            if (changed) {
                remember = recorded != id;
                recorded = id;
            }
            if (ui::SecondaryButton(spec.type == "directory" ? "Choose folder..." : "Choose file...")) {
                auto path = spec.type == "directory" ? cyxwiz::FileDialogs::SelectFolder(title)
                                                      : cyxwiz::FileDialogs::OpenFile(title);
                if (path) {
                    changed = true;
                    value = *path;
                }
            }
        } else {
            ui::FieldLabel(title);
            double x = 0;
            auto parsed = std::from_chars(value.data(), value.data() + value.size(), x);
            if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size() || !std::isfinite(x))
                x = std::numeric_limits<double>::quiet_NaN();
            const bool integral = spec.type == "int";
            const double high = key == "seed" ? double(UINT32_MAX) : key == "passes" ? 12 :
                key == "tokens" ? 8192 : key == "answers" || key == "microbatch" ? 64 : integral ? 1000 :
                key == "value_weight" || key == "kl" ? 10 : key == "clip" ? .999999 : 1;
            const double low = key == "seed" || key == "kl" || key == "value_clip" || key == "lambda" ?
                0 : integral ? 1 : key == "rate" ? 1.e-8 : 1.e-6;
            if (ui::NumberField("##value", &x, {low, high, 0, integral ? "%.0f" : "%.8g",
                                              ImGui::GetContentRegionAvail().x}) && std::isfinite(x)) {
                char buffer[64];
                auto result = std::to_chars(buffer, buffer + sizeof(buffer), integral ? std::round(x) : x,
                                            std::chars_format::general, integral ? 12 : 9);
                if (result.ec == std::errc{}) {
                    value.assign(buffer, result.ptr);
                    changed = true;
                }
            }
        }
        if (changed && (it == node.parameters.end() || it->second != value)) {
            if (remember && context.node_editor) context.node_editor->RememberForUndo();
            node.parameters[key] = std::move(value);
            context.invalidate_shapes();
        }
        ImGui::PopID();
    }
    ImGui::PopID();
}
}  // namespace

void RenderNodeProperties(MLNode& node, RenderNodePropertiesContext context) {
    if (IsLanguageTrainingNode(node.type)) {
        if (const auto* metadata = cyxwiz::NodeMetadataRegistry::Instance().GetMetadata(node.type))
            LanguageProperties(node, *metadata, context);
        return;
    }
    const auto publish_simulation_parameter =
        [&](const char* key) {
            if (!context.node_editor) return;
            const auto value = node.parameters.find(key);
            if (value != node.parameters.end()) {
                context.node_editor->GetSimulationSession().SetNodeParameter(
                    node.id, key, value->second);
            }
        };
    bool edited = false;

    switch (node.type) {
        case NodeType::SequenceTagOutput: {
            Note("Declares token-level logits and BIO decode metadata.");
            properties_rows::Rows rows("##rows");
            if (!rows.ok) break;
            edited |= TextRow(node, "num_tags", "Number of tags", "0", ImGuiInputTextFlags_CharsDecimal);
            edited |= TextRow(node, "tag_vocab_file", "Tag vocabulary", "");
            static const char* decode_schemes[] = {"BIO"};
            edited |= EnumRow(node, "decode_scheme", "Decode scheme", decode_schemes, 1, "BIO");
            properties_rows::Note("Uses the number of tags for CrossEntropy class-count validation.");
            break;
        }

        case NodeType::NERSequenceBuilder: {
            Note("Consumes sentence-level string-list columns and emits padded id tensors.");
            properties_rows::Rows rows("##rows");
            if (!rows.ok) break;
            edited |= TextRow(node, "token_column", "Token column", "tokens");
            edited |= TextRow(node, "pos_column", "POS column", "");
            edited |= TextRow(node, "tag_column", "Tag column", "ner_tags");
            edited |= TextRow(node, "sentence_id_column", "Sentence id", "");
            properties_rows::Note("Required at launch: token and tag columns. POS and sentence id are optional.");
            edited |= TextRow(node, "max_sequence_length", "Max sequence length", "0", ImGuiInputTextFlags_CharsDecimal);
            edited |= TextRow(node, "ignore_index", "Padding label", "-100");
            properties_rows::Note("Outputs: word_ids, pos_ids, tag_ids, attention_mask, sequence_length. Training reads "
                                  "each sentence up to its length: the padding is always masked.");
            break;
        }

        case NodeType::TokenVocabulary:
        case NodeType::POSVocabulary:
        case NodeType::NERTagVocabulary: {
            const bool is_token = node.type == NodeType::TokenVocabulary;
            const bool is_tag = node.type == NodeType::NERTagVocabulary;
            const char* default_column = is_token ? "tokens" : (is_tag ? "ner_tags" : "pos_tags");
            Note("Builds a deterministic value,id table from one sequence column.");
            properties_rows::Rows rows("##rows");
            if (!rows.ok) break;
            edited |= TextRow(node, "column", "Source column", default_column);
            edited |= TextRow(node, "min_freq", "Minimum frequency", "1", ImGuiInputTextFlags_CharsDecimal);
            edited |= TextRow(node, "max_vocab_size", "Max vocab size", "0", ImGuiInputTextFlags_CharsDecimal);
            edited |= TextRow(node, "vocab_file", "Vocabulary file", "");
            if (is_tag) {
                edited |= TextRow(node, "outside_tag", "Outside tag", "O");
                edited |= TextRow(node, "bio_scheme", "Tag scheme", "BIO");
                properties_rows::Note("BIO tags are ordered deterministically with the outside tag first.");
            } else {
                edited |= BoolRow(node, "lowercase", "Lowercase values", is_token);
                edited |= TextRow(node, "pad_token", "Padding token", "[PAD]");
                edited |= TextRow(node, "unk_token", "Unknown token", "[UNK]");
                properties_rows::Note("Padding and unknown tokens are reserved before observed values.");
            }
            break;
        }

        // ========== Activation Functions ==========
        case NodeType::ReLU:
            Formula("ReLU activation", "f(x) = max(0, x)");
            break;
        case NodeType::Sigmoid:
            Formula("Sigmoid activation", "f(x) = 1 / (1 + exp(-x))");
            break;
        case NodeType::Tanh:
            Formula("Tanh activation", "f(x) = tanh(x)");
            break;
        case NodeType::Softmax:
            Formula("Softmax activation", "f(x_i) = exp(x_i) / sum(exp(x))");
            properties_rows::Note("Softmax normalizes the last dimension. Each sequence step sums to 1 independently.");
            break;
        case NodeType::Flatten:
            Formula("Flattens the input to one vector", "[H, W, C] -> [H * W * C]");
            break;

        // ========== Simulation signals ==========
        case NodeType::SignalSlider: {
            float val = ParseFiniteFloatOr(ParamOr(node, "value"), 0.0f);
            float mn = ParseFiniteFloatOr(ParamOr(node, "min"), -1.0f);
            float mx = ParseFiniteFloatOr(ParamOr(node, "max"), 1.0f);
            if (mn > mx) std::swap(mn, mx);
            val = std::clamp(val, mn, mx);
            const auto store = [&](const char* key, float v, const char* format) {
                char buf[32];
                std::snprintf(buf, sizeof(buf), format, v);
                node.parameters[key] = buf;
                publish_simulation_parameter(key);
            };
            properties_rows::Rows rows("##rows");
            if (!rows.ok) break;
            properties_rows::Label("Value");
            // A typed field with - / + a hundredth of the range (owner
            // 2026-10-21: no sliders), kept in the range.
            const float step = mx > mn ? (mx - mn) / 100.0f : 0.01f;
            ImGui::SetNextItemWidth(-FLT_MIN);
            if (ImGui::InputFloat("##slider_val", &val, step, step * 10.0f, "%.4g")) {
                store("value", std::clamp(val, mn, mx), "%.6g");
                edited = true;
            }
            properties_rows::Status("value");
            properties_rows::Label("Range");
            const float half = (ImGui::GetContentRegionAvail().x - ImGui::GetStyle().ItemSpacing.x) * 0.5f;
            ImGui::SetNextItemWidth(half);
            if (ImGui::InputFloat("##slider_min", &mn, 0, 0, "%.2f")) {
                if (mn > mx) {
                    mx = mn;
                    store("max", mx, "%.2f");
                }
                store("min", mn, "%.2f");
                store("value", std::clamp(val, mn, mx), "%.4f");
                edited = true;
            }
            ImGui::SameLine();
            ImGui::SetNextItemWidth(half);
            if (ImGui::InputFloat("##slider_max", &mx, 0, 0, "%.2f")) {
                if (mx < mn) {
                    mn = mx;
                    store("min", mn, "%.2f");
                }
                store("max", mx, "%.2f");
                store("value", std::clamp(val, mn, mx), "%.4f");
                edited = true;
            }
            properties_rows::Status("min");
            break;
        }

        case NodeType::SineWave: {
            Note("A*sin(2*pi*f*t + phase) + offset");
            properties_rows::Rows rows("##rows");
            if (!rows.ok) break;
            for (const auto& [label, key] : {std::pair{"Amplitude", "amplitude"}, std::pair{"Frequency", "frequency"},
                                             std::pair{"Phase", "phase"}, std::pair{"Offset", "offset"}}) {
                if (FloatRow(node, key, label, 0.0f)) {
                    publish_simulation_parameter(key);
                    edited = true;
                }
            }
            break;
        }

        case NodeType::StepSignal: {
            properties_rows::Rows rows("##rows");
            if (!rows.ok) break;
            if (FloatRow(node, "step_time", "Step time", 0.0f, 0.0f)) { publish_simulation_parameter("step_time"); edited = true; }
            if (FloatRow(node, "initial_value", "Initial value", 0.0f)) { publish_simulation_parameter("initial_value"); edited = true; }
            if (FloatRow(node, "final_value", "Final value", 0.0f)) { publish_simulation_parameter("final_value"); edited = true; }
            break;
        }

        case NodeType::RampSignal: {
            properties_rows::Rows rows("##rows");
            if (!rows.ok) break;
            if (FloatRow(node, "start_value", "Start value", 0.0f)) { publish_simulation_parameter("start_value"); edited = true; }
            if (FloatRow(node, "end_value", "End value", 0.0f)) { publish_simulation_parameter("end_value"); edited = true; }
            if (FloatRow(node, "duration", "Duration", 0.0f, 0.001f)) { publish_simulation_parameter("duration"); edited = true; }
            break;
        }

        case NodeType::SignalScope:
            Note("Plots incoming signal values in real time");
            RenderSignalScope(node, context);
            break;

        case NodeType::PluginCustom:
            RenderPluginCustomNodeProperties(node, context);
            break;

        case NodeType::RLEnvironment:
            edited |= RenderEnvironment(node, context.node_editor);
            break;

        case NodeType::TaskObservations:
        case NodeType::TaskRewards:
        case NodeType::TaskEnds:
        case NodeType::TaskStart:
        case NodeType::TaskActions:
            if (context.node_editor) edited |= properties_task_nodes::RenderTaskNode(node, *context.node_editor);
            break;

        case NodeType::ValueHead:
        case NodeType::QHead:
            RenderRlNodeFacts(node, context);
            break;

        default: {
            // Generic editor for a type with no metadata parameters and no
            // case above: one text row per stored key.
            if (node.parameters.empty()) {
                Note("No editable settings for this node type");
                break;
            }
            properties_rows::Rows rows("##rows");
            if (!rows.ok) break;
            std::vector<std::string> keys;
            for (const auto& [key, value] : node.parameters) keys.push_back(key);
            for (const auto& key : keys) {
                edited |= TextRow(node, key.c_str(), key.c_str(), "");
            }
            break;
        }
    }
    if (edited && context.invalidate_shapes) context.invalidate_shapes();
}
} // namespace gui::properties_node_editors
