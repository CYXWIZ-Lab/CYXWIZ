// Unloading a plugin removes everything it registered (TOFIX125, found in the
// step 1.5 check). UnloadPlugin freed the plugin library but left its nodes and
// panels registered, pointing into the freed library; only Shutdown and Disable
// removed them. Uses the image example plugin, built with the engine:
// plugins/examples/image_nodes (three nodes, one panel, no dangerous
// permissions, so it initialises without the approval dialog).
#include "../src/core/extension_node_registry.h"
#include "../src/plugin/plugin_manager.h"
#include "../src/plugin/plugin_session.h"
#include "../src/plugin/security/permission_store.h"
#include "../src/plugin/security/safe_execute.h"
#include "../src/plugin/registries/plugin_panel_registry.h"
#include "../src/plugin/registries/plugin_command_registry.h"
#include "../src/plugin/registries/plugin_preferences_registry.h"
#include "../src/plugin/engine_plugin_context.h"
#include "../src/plugin/registries/plugin_simulation_registry.h"
#include "../src/plugin/registries/plugin_environment_registry.h"
#include "../src/plugin/registries/plugin_task_registry.h"
#include "../src/plugin/builtin/classic_control_environments.h"
#include "../src/plugin/environment_plugin.h"
#include "../src/core/user_folders.h"

#include <spdlog/sinks/ringbuffer_sink.h>
#include <spdlog/spdlog.h>

#include <cmath>
#include <cstdlib>
#include <map>
#include <memory>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr const char* kPluginId = "com.cyxwiz.examples.image-nodes";

void Check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        std::exit(1);
    }
}

std::filesystem::path PluginDir() {
    auto dir = std::filesystem::current_path();
    while (!dir.empty()) {
        const auto candidate = dir / "plugins" / "examples" / "image_nodes";
        if (std::filesystem::exists(candidate / "plugin.json")) return candidate;
        const auto parent = dir.parent_path();
        if (parent == dir) break;
        dir = parent;
    }
    return {};
}

size_t NodesOfPlugin() {
    size_t count = 0;
    for (const auto& descriptor : cyxwiz::ExtensionNodeRegistry::Instance().All()) {
        if (descriptor.provider_id == kPluginId) ++count;
    }
    return count;
}

void LoadAndInitialize(cyxwiz::plugin::PluginManager& manager, const std::filesystem::path& dir) {
    Check(manager.LoadPlugin(dir), "the image example plugin loads from " + dir.string());
    Check(manager.InitializePlugin(kPluginId), "the image example plugin initialises");
    Check(NodesOfPlugin() == 3, "its three nodes are registered, got " + std::to_string(NodesOfPlugin()));
    Check(cyxwiz::plugin::PluginPanelRegistry::Instance().HasPanel(
              "com.cyxwiz.examples.image-nodes.settings"),
          "its settings panel is registered");
    auto& panels = cyxwiz::plugin::PluginPanelRegistry::Instance();
    Check(!panels.ShowPanel("com.example.other", "com.cyxwiz.examples.image-nodes.settings"),
          "a plugin cannot open another plugin's panel");
    Check(!panels.ShowPanel(kPluginId, "com.cyxwiz.examples.image-nodes.missing"),
          "showing a panel the plugin does not have fails");
    panels.SetPanelVisible("com.cyxwiz.examples.image-nodes.settings", false);
    Check(panels.ShowPanel(kPluginId, "com.cyxwiz.examples.image-nodes.settings") &&
              panels.IsPanelVisible("com.cyxwiz.examples.image-nodes.settings"),
          "a plugin opens its own panel");
}

// A plugin's menu commands (plugin API 1.4): one enabled, one disabled with a reason
class FakeCommands final : public cyxwiz::plugin::ICommandProvider {
public:
    int runs = 0;
    std::vector<cyxwiz::plugin::PluginCommandInfo> GetCommands() override {
        return {{"go", "Simulation", "run", "Go", "Goes.", false, true},
                {"halt", "Simulation", "run", "Halt", "Halts.", false}};
    }
    cyxwiz::plugin::PluginCommandState GetCommandState(const std::string& id) override {
        if (id == "halt") return {false, "Nothing is running.", false};
        return {};
    }
    void RunCommand(const std::string& id) override {
        if (id == "go") ++runs;
    }
};

void CheckCommandRegistry() {
    auto& commands = cyxwiz::plugin::PluginCommandRegistry::Instance();
    FakeCommands fake;
    for (const auto& info : fake.GetCommands()) commands.Register("com.example.sim", info, &fake);
    commands.Register("com.example.sim", fake.GetCommands()[0], &fake);  // a duplicate is skipped
    const auto snapshot = commands.Snapshot();
    Check(snapshot.size() == 2 && snapshot[0].key == "com.example.sim:go" && snapshot[0].state.enabled,
          "commands are listed in order with their state");
    Check(!snapshot[1].state.enabled && snapshot[1].state.disabled_reason == "Nothing is running.",
          "a disabled command keeps its reason");
    Check(snapshot[0].info.replaced_by_graph_run && !snapshot[1].info.replaced_by_graph_run,
          "a command keeps whether a graph run replaces it");
    Check(commands.Run("com.example.sim:go") && fake.runs == 1, "a command runs");
    Check(!commands.Run("com.example.sim:missing"), "an unknown command does not run");
    commands.RemoveByPlugin("com.example.sim");
    Check(commands.GetCount() == 0 && !commands.Run("com.example.sim:go"), "removing the plugin removes its commands");
}

// A plugin's Preferences sections (plugin API 1.4)
class FakePreferences final : public cyxwiz::plugin::IPreferencesProvider {
public:
    std::vector<std::string> drawn;
    std::vector<cyxwiz::plugin::PluginPreferencesSection> GetPreferenceSections() override {
        return {{"viewer", "Simulation", "My Viewer", "How it starts."}, {"odd", "Nowhere", "Odd one", ""}};
    }
    void RenderPreferences(const std::string& id) override {
        if (id == "odd") throw std::runtime_error("broken");
        drawn.push_back(id);
    }
};

void CheckPreferencesRegistry() {
    auto& preferences = cyxwiz::plugin::PluginPreferencesRegistry::Instance();
    FakePreferences fake;
    for (const auto& section : fake.GetPreferenceSections()) preferences.Register("com.example.sim", section, &fake);
    preferences.Register("com.example.sim", fake.GetPreferenceSections()[0], &fake);  // a duplicate is skipped
    const std::vector<std::string> tabs = {"General", "Simulation"};
    const auto simulation = preferences.SectionsFor("Simulation", tabs, "General");
    const auto general = preferences.SectionsFor("General", tabs, "General");
    Check(preferences.GetCount() == 2 && simulation.size() == 1 && simulation[0].key == "com.example.sim:viewer" &&
              simulation[0].section.title == "My Viewer" && simulation[0].section.hint == "How it starts.",
          "a section is listed in the tab it names");
    Check(general.size() == 1 && general[0].section.title == "Odd one", "a tab the Engine does not have puts it in General");
    Check(preferences.Render("com.example.sim:viewer") && fake.drawn == std::vector<std::string>{"viewer"},
          "the section draws");
    Check(!preferences.Render("com.example.sim:odd"), "a section that throws is reported, the dialog goes on");
    Check(!preferences.Render("com.example.sim:missing"), "an unknown section does not draw");
    preferences.RemoveByPlugin("com.example.sim");
    Check(preferences.GetCount() == 0 && preferences.SectionsFor("Simulation", tabs, "General").empty(),
          "removing the plugin removes its sections");
}

// A plugin's settings and the project folder (plugin API 1.4): kept for the
// session without a host's store, else read and written through it
void CheckPluginSettings() {
    using cyxwiz::plugin::EnginePluginContext;
    EnginePluginContext::SetHostServices({});
    EnginePluginContext a("com.example.a", "1.0.0", {1, 4, 0}, nullptr);
    EnginePluginContext b("com.example.b", "1.0.0", {1, 4, 0}, nullptr);
    Check(a.GetProjectDir().empty(), "no project without the host's services");
    Check(a.GetSetting("speed", "1") == "1", "a key never set gives the fallback");
    a.SetSetting("speed", "2");
    Check(a.GetSetting("speed", "1") == "2" && b.GetSetting("speed", "1") == "1",
          "a setting is kept per plugin for the session");

    std::map<std::string, std::string> store;
    EnginePluginContext::SetHostServices({
        [] { return std::filesystem::path("D:/projects/demo"); },
        [&store](const std::string& plugin, const std::string& key, std::string& value) {
            const auto it = store.find(plugin + "/" + key);
            if (it == store.end()) return false;
            value = it->second;
            return true;
        },
        [&store](const std::string& plugin, const std::string& key, const std::string& value) {
            store[plugin + "/" + key] = value;
        },
    });
    Check(a.GetProjectDir() == std::filesystem::path("D:/projects/demo"), "the project folder comes from the host");
    a.SetSetting("camera", "follow");
    Check(store.at("com.example.a/camera") == "follow" && a.GetSetting("camera") == "follow" &&
              b.GetSetting("camera", "track") == "track",
          "the host stores each plugin's settings under its id");
    a.SetSetting("", "ignored");
    Check(store.size() == 1, "an empty key is not stored");
    EnginePluginContext::SetHostServices({});
}

// A plugin whose nodes run in graph simulations (plugin API 1.4)
class FakeSimulation final : public cyxwiz::plugin::ISimulationProvider {
public:
    bool refuse = false;
    int begins = 0;
    int ends = 0;
    std::vector<cyxwiz::plugin::PluginSimulationGraphNode> nodes;
    std::vector<cyxwiz::plugin::PluginSimulationNodeInfo> GetSimulationNodes() override {
        return {{"Plant", "sim.view"}, {"Probe", ""}};
    }
    cyxwiz::plugin::PluginSimulationBeginResult BeginGraphRun(
        const std::vector<cyxwiz::plugin::PluginSimulationGraphNode>& graph_nodes) override {
        ++begins;
        nodes = graph_nodes;
        if (refuse) return {false, "The viewport is running the model."};
        return {};
    }
    void EndGraphRun() override { ++ends; }
};

gui::MLNode PluginNode(int id, const char* type_id, const char* name) {
    gui::MLNode node{};
    node.id = id;
    node.type = gui::NodeType::PluginCustom;
    node.name = name;
    node.extension_type_id = type_id;
    node.parameters["mjcf_path"] = "robot.xml";
    return node;
}

void CheckSimulationRegistry() {
    auto& simulation = cyxwiz::plugin::PluginSimulationRegistry::Instance();
    FakeSimulation fake;
    for (const auto& info : fake.GetSimulationNodes()) simulation.Register("com.example.sim", info, &fake);
    simulation.Register("com.example.sim", fake.GetSimulationNodes()[0], &fake);  // a duplicate is skipped
    Check(simulation.GetCount() == 2, "both simulation nodes are registered once");
    Check(simulation.IsSimulationNode("com.example.sim:Plant") && !simulation.IsSimulationNode("com.example.sim:Other"),
          "only the named node types run in a simulation");

    std::string reason;
    auto lease = simulation.BeginGraphRun(
        {PluginNode(1, "com.example.sim:Plant", "Plant"), PluginNode(2, "com.example.sim:Probe", "Probe")}, reason);
    Check(lease != nullptr, "a graph of simulation nodes begins: " + reason);
    Check(fake.begins == 1 && fake.nodes.size() == 2 && fake.nodes[0].node_type == "Plant" &&
              fake.nodes[0].node_id == 1 && fake.nodes[0].parameters.at("mjcf_path") == "robot.xml",
          "the plugin begins once, with its nodes and their settings");
    Check(lease->Panels().size() == 1 && lease->Panels()[0].second == "sim.view" &&
              lease->PluginIds().count("com.example.sim") == 1,
          "the run names the plugin and its one panel");
    Check(fake.ends == 0, "the plugin is not ended while the lease is held");
    lease.reset();
    Check(fake.ends == 1, "dropping the lease ends the plugin's run");

    lease = simulation.BeginGraphRun({PluginNode(3, "com.example.other:Thing", "Thing")}, reason);
    Check(lease == nullptr && reason.find("'Thing'") != std::string::npos && fake.begins == 1,
          "a plugin node no plugin runs in a simulation refuses the run, naming it");

    fake.refuse = true;
    lease = simulation.BeginGraphRun({PluginNode(1, "com.example.sim:Plant", "Plant")}, reason);
    Check(lease == nullptr && reason == "The viewport is running the model." && fake.ends == 1,
          "a plugin's refusal is the reason, and a refused plugin is not ended");

    lease = simulation.BeginGraphRun({}, reason);
    Check(lease != nullptr && lease->PluginIds().empty(), "a graph without plugin nodes needs no plugin");

    simulation.RemoveByPlugin("com.example.sim");
    Check(simulation.GetCount() == 0, "removing the plugin removes its simulation nodes");
}

// A plugin's environments (plugin API 1.4): copies of a point on a line.
// The action moves it by half the action; it ends at |x| >= 1 or after
// three steps. Copy i of seed s starts at 0.1 * ((s + i) % 3).
class FakeLine final : public cyxwiz::plugin::IEnvironmentBatch {
public:
    FakeLine(int count, int observation_size, int* releases, int reward_terms = 2, int endings = 1)
        : count_(count), observation_size_(observation_size), releases_(releases), reward_terms_(reward_terms),
          endings_(endings), x_(count), steps_(count) {}
    int Count() const override { return count_; }
    int ObservationSize() const override { return observation_size_; }
    int ActionSize() const override { return 1; }
    bool Reset(uint64_t seed, float* observations) override {
        seed_ = seed;
        for (int i = 0; i < count_; ++i) Start(i, observations);
        return true;
    }
    bool Step(const float* actions, const cyxwiz::plugin::PluginEnvironmentStepBuffers& out) override {
        for (int i = 0; i < count_; ++i) {
            if (!std::isfinite(actions[i])) {
                error_ = "copy " + std::to_string(i) + " got an action that is not a number";
                return false;
            }
            x_[i] += 0.5f * actions[i];
            ++steps_[i];
            out.rewards[i] = -std::abs(x_[i]);
            out.terminated[i] = std::abs(x_[i]) >= 1.0f ? 1 : 0;
            out.truncated[i] = !out.terminated[i] && steps_[i] >= 3 ? 1 : 0;
            if (out.reward_terms) {  // "reach" is the whole reward, "effort" costs nothing
                out.reward_terms[2 * i] = out.rewards[i];
                out.reward_terms[2 * i + 1] = 0.0f;
            }
            if (out.ended_by) out.ended_by[i] = out.terminated[i] ? 0 : -1;
            out.observations[i] = x_[i];
            if (out.terminated[i] || out.truncated[i]) {
                out.final_observations[i] = x_[i];
                Start(i, out.observations);
            }
        }
        return true;
    }
    std::string LastError() const override { return error_; }
    std::vector<cyxwiz::plugin::PluginEnvironmentStat> Stats() const override {
        return {{"Level", std::to_string(steps_.empty() ? 0 : steps_[0]), "steps of copy 0"}};
    }
    int RewardTermCount() const override { return reward_terms_; }
    int EndingCount() const override { return endings_; }
    void Release() override {
        ++*releases_;
        delete this;
    }

private:
    void Start(int i, float* observations) {
        x_[i] = 0.1f * static_cast<float>((seed_ + static_cast<uint64_t>(i)) % 3);
        steps_[i] = 0;
        observations[i] = x_[i];
    }
    int count_;
    int observation_size_;
    int* releases_;
    int reward_terms_;
    int endings_;
    uint64_t seed_ = 0;
    std::vector<float> x_;
    std::vector<int> steps_;
    std::string error_;
};

class FakeEnvironments final : public cyxwiz::plugin::IEnvironmentProvider {
public:
    int releases = 0;
    std::map<std::string, std::string> last_settings;
    std::vector<cyxwiz::plugin::PluginEnvironmentInfo> GetEnvironments() override {
        cyxwiz::plugin::PluginEnvironmentInfo line;
        line.id = "Line-v0";
        line.name = "Line";
        line.observation = {{"State", 1}};
        line.actions = {{.low = -1.0f, .high = 1.0f}};
        line.max_episode_steps = 3;
        line.settings = {{"speed", "Speed", "0.5", "How far one action moves the point"}};
        cyxwiz::plugin::PluginEnvironmentSetting wide;  // a flag in a section: it widens the observation
        wide.key = "wide";
        wide.label = "Wide";
        wide.default_value = "0";
        wide.kind = cyxwiz::plugin::PluginSettingKind::Flag;
        wide.section = "More";
        line.settings.push_back(wide);
        cyxwiz::plugin::PluginEnvironmentSetting colours;
        colours.key = "colours";
        colours.label = "Colours";
        colours.kind = cyxwiz::plugin::PluginSettingKind::Choices;
        colours.options = {{"red", "Red"}, {"blue", "Blue"}};
        colours.section = "More";
        line.settings.push_back(colours);
        line.reward_terms = {{"reach", "Target distance x -1"}, {"effort", ""}};
        line.endings = {"left the line"};
        auto liar = line;  // its copies report another observation size
        liar.id = "Liar-v0";
        auto short_of = line;  // its copies write fewer reward terms than it names
        short_of.id = "Short-v0";
        auto endless = line;  // its copies write no endings, though it names one
        endless.id = "Endless-v0";
        auto unnamed = line;  // an ending without a name: not added
        unnamed.id = "Unnamed-v0";
        unnamed.endings = {""};
        auto blind = line;  // observes nothing: not added
        blind.id = "Blind-v0";
        blind.observation.clear();
        auto nameless = line;  // a reward term without a name: not added
        nameless.id = "Nameless-v0";
        nameless.reward_terms[1].name.clear();
        auto graph = line;  // its task comes from the graph: listed without sizes, described with the task
        graph.id = "Graph-v0";
        graph.observation.clear();
        graph.actions.clear();
        graph.reward_terms.clear();
        graph.endings.clear();
        graph.task_setting = "task";
        cyxwiz::plugin::PluginEnvironmentInfo coin;  // one choice is no choice: not added
        coin.id = "Coin-v0";
        coin.observation = {{"State", 1}};
        coin.actions = {{.choices = 1}};
        return {line, liar, short_of, endless, unnamed, blind, nameless, graph, coin};
    }
    bool DescribeEnvironment(const std::string& id, const std::map<std::string, std::string>& settings,
                             cyxwiz::plugin::PluginEnvironmentInfo& info, std::string& error) override {
        for (const auto& listed : GetEnvironments()) {
            if (listed.id != id) continue;
            info = listed;
            const auto wide = settings.find("wide");
            if (wide != settings.end() && wide->second != "0" && wide->second != "1") {
                error = "Wide is 1 or 0.";
                return false;
            }
            if (wide != settings.end() && wide->second == "1") info.observation = {{"State", 2}};
            const auto forget = settings.find("forget");  // a description that loses a term's name
            if (forget != settings.end() && forget->second == "1") info.reward_terms[0].name.clear();
            if (id == "Graph-v0") {  // the task says what is observed: here, its length
                const auto task = settings.find("task");
                if (task == settings.end() || task->second.empty()) {
                    error = "Wire a task into the environment.";
                    return false;
                }
                info.observation = {{"State", static_cast<int>(task->second.size())}};
                info.actions = {{.low = -1.0f, .high = 1.0f}};
            }
            return true;
        }
        error = "No " + id;
        return false;
    }
    cyxwiz::plugin::PluginEnvironmentCreateResult CreateEnvironments(
        const std::string& id, const std::map<std::string, std::string>& settings, int count) override {
        last_settings = settings;
        const auto speed = settings.find("speed");
        if (speed != settings.end() && speed->second == "fast") return {nullptr, "Speed must be a number."};
        const auto wide = settings.find("wide");
        const bool is_wide = wide != settings.end() && wide->second == "1";
        return {new FakeLine(count, id == "Liar-v0" || is_wide ? 2 : 1, &releases, id == "Short-v0" ? 1 : 2,
                             id == "Endless-v0" ? 0 : 1),
                {}};
    }
};

// Hands a test's environments to the registry as the manager does a plugin's
void Offer(const std::string& plugin_id, const cyxwiz::plugin::PluginEnvironments& environments,
           std::shared_ptr<void> library = nullptr) {
    const auto offer = cyxwiz::plugin::PluginEnvironmentRegistry::Instance().Register(plugin_id, environments.Api(),
                                                                                      std::move(library));
    Check(offer.listed > 0, plugin_id + "'s environments are listed: " + offer.words);
}

void CheckEnvironmentRegistry() {
    using cyxwiz::plugin::PluginEnvironmentStepBuffers;
    auto& environments = cyxwiz::plugin::PluginEnvironmentRegistry::Instance();
    FakeEnvironments fake;
    auto library = std::make_shared<int>(0);
    std::weak_ptr<int> library_alive = library;
    cyxwiz::plugin::PluginEnvironments offered(fake);
    Offer("com.example.env", offered, library);
    Offer("com.example.env", offered, library);  // listed again: skipped
    Check(environments.GetCount() == 6, "the five usable environments are registered once, beside the built-in one");
    cyxwiz::plugin::PluginEnvironmentRegistry::Environment found;
    Check(environments.Find("com.example.env:Line-v0", found) && found.info.max_episode_steps == 3 &&
              found.info.settings.size() == 3 && found.info.settings[0].default_value == "0.5",
          "the environment's info and settings are kept");
    Check(found.info.settings[1].kind == cyxwiz::plugin::PluginSettingKind::Flag && found.info.settings[1].section == "More" &&
              found.info.settings[2].options.size() == 2 && found.info.settings[2].options[1].label == "Blue",
          "a setting's kind, section and options are kept");
    Check(found.info.reward_terms.size() == 2 && found.info.reward_terms[0].name == "reach" &&
              found.info.reward_terms[0].note == "Target distance x -1" && found.info.reward_terms[1].name == "effort" &&
              found.info.endings == std::vector<std::string>{"left the line"},
          "the names of the reward terms and endings are kept");
    {
        cyxwiz::plugin::PluginEnvironmentRegistry::Environment described;
        std::string why;
        Check(environments.Describe("com.example.env:Line-v0", {{"wide", "1"}}, described, why) &&
                  described.info.ObservationSize() == 2,
              "the description follows the settings (a wider observation)");
        Check(described.info.reward_terms.size() == 2 && described.info.reward_terms[1].name == "effort" &&
                  described.info.endings.size() == 1,
              "a description keeps the names of the reward terms and endings");
        Check(!environments.Describe("com.example.env:Line-v0", {{"wide", "maybe"}}, described, why) &&
                  why == "Wide is 1 or 0.",
              "settings the plugin cannot describe are refused with its reason");
        auto wide_batch = environments.Create("com.example.env:Line-v0", {{"wide", "1"}}, 2, why);
        Check(wide_batch && wide_batch->ObservationSize() == 2, "a batch is checked against its described size: " + why);
        Check(wide_batch && !wide_batch->Stats().empty() && wide_batch->Stats()[0].label == "Level",
              "the batch's stats reach the Engine");
    }
    Check(!environments.Find("com.example.env:Blind-v0", found) && !environments.Find("com.example.env:Coin-v0", found),
          "an environment that observes nothing or has one choice is not added");
    Check(!environments.Find("com.example.env:Nameless-v0", found), "an environment with a nameless reward term is not added");
    Check(!environments.Find("com.example.env:Unnamed-v0", found), "an environment with a nameless ending is not added");
    {
        cyxwiz::plugin::PluginEnvironmentRegistry::Environment described;
        std::string why;
        Check(!environments.Describe("com.example.env:Line-v0", {{"forget", "1"}}, described, why) &&
                  why.find("wrongly: a reward term has no name") != std::string::npos,
              "a description that loses a reward term's name is refused: " + why);
    }
    {
        // An environment whose task comes from the graph is listed without sizes and described with its task
        cyxwiz::plugin::PluginEnvironmentRegistry::Environment graph;
        std::string why;
        Check(environments.Find("com.example.env:Graph-v0", graph) && graph.info.task_setting == "task" &&
                  graph.info.ObservationSize() == 0,
              "an environment that takes its task from the graph is listed before it has one");
        Check(!environments.Describe("com.example.env:Graph-v0", {}, graph, why) && why == "Wire a task into the environment.",
              "without a task it cannot be described, with the plugin's reason");
        Check(environments.Describe("com.example.env:Graph-v0", {{"task", "12345"}}, graph, why) &&
                  graph.info.ObservationSize() == 5 && graph.info.ActionSize() == 1,
              "with its task it is described: " + why);
    }

    std::string error;
    Check(!environments.Create("com.example.env:Nope", {}, 2, error) && error.find("not available") != std::string::npos,
          "an unknown environment is an error");
    Check(!environments.Create("com.example.env:Line-v0", {}, 0, error), "zero copies is an error");
    Check(!environments.Create("com.example.env:Line-v0", {{"speed", "fast"}}, 2, error) &&
              error == "Speed must be a number.",
          "the plugin's refusal is the error");
    Check(!environments.Create("com.example.env:Liar-v0", {}, 2, error) && fake.releases == 2 &&
              error.find("do not match") != std::string::npos,
          "copies that do not match their description are refused and released");
    Check(!environments.Create("com.example.env:Short-v0", {}, 2, error) && fake.releases == 3 &&
              error.find("write 1 reward terms and 1 endings, but it describes 2 and 1") != std::string::npos,
          "copies that write another number of reward terms than described are refused and released: " + error);
    Check(!environments.Create("com.example.env:Endless-v0", {}, 2, error) && fake.releases == 4 &&
              error.find("write 2 reward terms and 0 endings, but it describes 2 and 1") != std::string::npos,
          "copies that write another number of endings than described are refused and released: " + error);
    {
        // What one step's named parts get wrong (the plugin check tool runs this on every step)
        using cyxwiz::plugin::EnvironmentStepProblem;
        const float rewards[2] = {1.5f, -2.0f};
        const uint8_t terminated[2] = {0, 1};
        const float good_terms[4] = {1.0f, 0.5f, -2.5f, 0.5f};
        const int32_t good_endings[2] = {-1, 1};
        Check(EnvironmentStepProblem(2, 2, 2, rewards, terminated, good_terms, good_endings).empty(),
              "terms that add up and an ending on the copy that terminated are right");
        Check(EnvironmentStepProblem(2, 0, 0, rewards, terminated, nullptr, nullptr).empty(),
              "an environment that names nothing has nothing to get wrong");
        const int32_t unnamed_end[2] = {-1, -1};
        Check(EnvironmentStepProblem(2, 2, 2, rewards, terminated, good_terms, unnamed_end).empty(),
              "a copy that terminated may name no ending");
        const float short_terms[4] = {1.0f, 0.5f, -2.5f, 0.0f};
        Check(EnvironmentStepProblem(2, 2, 2, rewards, terminated, short_terms, good_endings).find(
                  "copy 1's reward terms add up to -2.5") == 0,
              "terms that do not add up to the reward name the copy");
        const float nan_terms[4] = {1.0f, 0.5f, std::nanf(""), 0.5f};
        Check(!EnvironmentStepProblem(2, 2, 2, rewards, terminated, nan_terms, good_endings).empty(),
              "a term that is not a number does not add up");
        // Large terms that cancel: the float sum is off by more than the reward's size allows for
        const float big_reward[1] = {1.0019f};
        const uint8_t running[1] = {0};
        const float big_terms[2] = {40000.0019f, -39999.0f};
        Check(EnvironmentStepProblem(1, 2, 0, big_reward, running, big_terms, nullptr).empty(),
              "large terms that cancel are allowed the rounding of their sizes");
        const int32_t beyond[2] = {-1, 2};
        Check(EnvironmentStepProblem(2, 2, 2, rewards, terminated, good_terms, beyond) ==
                  "copy 1 was ended by number 2, but the environment names 2 endings",
              "an ending the environment does not name");
        const int32_t below[2] = {-2, 1};
        Check(!EnvironmentStepProblem(2, 2, 2, rewards, terminated, good_terms, below).empty(), "an ending below -1");
        const int32_t early[2] = {0, 1};
        Check(EnvironmentStepProblem(2, 2, 2, rewards, terminated, good_terms, early) ==
                  "copy 0 names an ending but did not terminate",
              "an ending on a copy that did not terminate");
    }

    auto batch = environments.Create("com.example.env:Line-v0", {{"speed", "0.5"}}, 3, error);
    Check(batch != nullptr, "three copies are created: " + error);
    Check(fake.last_settings.at("speed") == "0.5", "the settings reach the plugin");
    Check(batch->Count() == 3 && batch->ObservationSize() == 1 && batch->ActionSize() == 1, "the batch's sizes");
    std::vector<float> obs(3), rewards(3), final_obs(3, -9.0f), terms(3 * 2, 9.0f);
    std::vector<uint8_t> terminated(3), truncated(3);
    std::vector<int32_t> ended_by(3, 9);
    const PluginEnvironmentStepBuffers out{obs.data(),       rewards.data(), terminated.data(), truncated.data(),
                                           final_obs.data(), terms.data(),   ended_by.data()};
    Check(batch->Reset(1, obs.data(), error), "reset: " + error);
    Check(obs[0] == 0.1f && obs[1] == 0.2f && obs[2] == 0.0f, "each copy starts from the seed and its index");
    const float push[3] = {2.0f, 0.0f, -2.0f};
    Check(batch->Step(push, out, error), "step: " + error);
    Check(terminated[0] == 1 && terminated[1] == 0 && terminated[2] == 1, "copies 0 and 2 leave the line");
    Check(ended_by == std::vector<int32_t>({0, -1, 0}) && terms[0] == rewards[0] && terms[1] == 0.0f &&
              terms[2] == rewards[1] && terms[4] == rewards[2],
          "the step's reward by term and the ending's index reach the Engine");
    Check(final_obs[0] == 1.1f && final_obs[2] == -1.0f && final_obs[1] == -9.0f,
          "a copy that ended gives its last observation; the others are left alone");
    Check(obs[0] == 0.1f && obs[2] == 0.0f && obs[1] == 0.2f, "an ended copy starts again in the same step");
    const float still[3] = {0.0f, 0.0f, 0.0f};
    Check(batch->Step(still, out, error) && batch->Step(still, out, error), "two more steps");
    Check(truncated[1] == 1 && terminated[1] == 0, "copy 1 is cut at the step limit");
    const float bad[3] = {0.0f, std::nanf(""), 0.0f};
    Check(!batch->Step(bad, out, error) && error == "copy 1 got an action that is not a number",
          "a failed step says why");

    environments.RemoveByPlugin("com.example.env");
    Check(environments.GetCount() == 1, "removing the plugin removes its environments, not the built-in one");
    library.reset();
    Check(!library_alive.expired(), "a live batch keeps the plugin's library loaded");
    batch.reset();
    Check(fake.releases == 5 && library_alive.expired(), "dropping the batch releases it, then the library");
}

// A plugin whose tasks are built in the graph
class FakeTasks final : public cyxwiz::plugin::ITaskProvider {
public:
    cyxwiz::plugin::PluginTaskDescription DescribeTasks() override {
        using namespace cyxwiz::plugin;
        PluginTaskDescription d;
        PluginTaskTermKind speed;
        speed.group = PluginTaskGroup::Rewards;
        speed.kind = "travel_speed";
        speed.label = "Travel speed";
        speed.description = "The speed of a body along an axis.";
        PluginTaskParameter body;
        body.key = "body";
        body.label = "Body";
        body.kind = PluginTaskParameterKind::Part;
        body.part_kind = "body";
        body.required = true;
        PluginTaskParameter axis;
        axis.key = "axis";
        axis.label = "Axis";
        axis.kind = PluginTaskParameterKind::Choice;
        axis.options = {{"x", "x"}, {"y", "y"}};
        axis.default_value = "x";
        PluginTaskParameter keyless;  // a parameter without a key is left out
        keyless.label = "Nothing";
        speed.parameters = {body, axis, keyless};
        auto twin = speed;  // listed twice in its group: left out
        auto observed = speed;  // the same kind in another group is another kind
        observed.group = PluginTaskGroup::Observations;
        PluginTaskTermKind nameless;  // no kind: left out
        nameless.label = "Nameless";
        PluginTaskTermKind unlabelled;  // no label: left out
        unlabelled.kind = "unlabelled";
        d.kinds = {speed, twin, observed, nameless, unlabelled};
        PluginTaskParameter skip;
        skip.key = "frame_skip";
        skip.label = "Frame skip";
        skip.default_value = "1";
        PluginTaskParameter word;  // a field is a number: left out
        word.key = "word";
        word.kind = PluginTaskParameterKind::Text;
        d.fields = {skip, word};
        d.file_extension = ".task.json";
        d.file_label = "Task file";
        d.models_panel_id = "com.example.tasks.library";
        return d;
    }
    std::vector<cyxwiz::plugin::PluginTaskModel> GetTaskModels() override {
        return {{"arm.xml", "Arm"}, {"", "No reference"}, {"cart.xml", ""}};
    }
    cyxwiz::plugin::PluginTaskCheck CheckTask(const std::string& task) override {
        if (task == "crash") throw std::runtime_error("the model exploded");
        if (task == "odd crash") throw 7;
        cyxwiz::plugin::PluginTaskCheck check;
        check.fits = task == "good";
        check.message = check.fits ? "The task fits its model." : "Reward 'forward': the model has no body 'trunk2'.";
        if (!check.fits) {
            check.group = static_cast<int>(cyxwiz::plugin::PluginTaskGroup::Rewards);
            check.term = 0;
            check.key = "body";
            check.advice = "A term names a body by the name it has in the model file.";
        }
        check.terms = {{}, {{"Travel speed", "x 2", "A step gives 0 to 2"}}};
        check.group_notes = {"46 values"};
        check.parts = {{"body", {"trunk", "hip"}, "From the model's bodies."}};
        return check;
    }
    bool WriteTaskFile(const std::string& task, const std::string& path, std::string& error) override {
        if (path.empty()) {
            error = "No file to write.";
            return false;
        }
        written = path + "=" + task;
        return true;
    }
    bool ReadTaskFile(const std::string& path, std::string& task, std::string& error) override {
        if (path != "walk.task.json") {
            error = path + " is not a task file.";
            return false;
        }
        task = "good";
        return true;
    }
    std::string written;
};

// The words of FakeEnvironments' rules, right or wrong as `answer` says
class FakeRules final : public cyxwiz::plugin::IEnvironmentRulesProvider {
public:
    enum class Answer { Right, Silent, Refuse, Throw, LongObservation, LongAction, Overflow, Nameless, Empty, Unknown };
    Answer answer = Answer::Right;
    std::map<std::string, std::string> last_settings;
    int calls = 0;
    bool DescribeRules(const std::string& id, const std::map<std::string, std::string>& settings,
                       cyxwiz::plugin::PluginEnvironmentRules& rules, std::string& error) override {
        using cyxwiz::plugin::PluginRuleKind;
        ++calls;
        last_settings = settings;
        if (answer == Answer::Throw) throw std::runtime_error("the model is gone");
        if (answer == Answer::Refuse) {
            error = "No model for " + id;
            return false;
        }
        if (answer == Answer::Silent) return true;  // it describes nothing
        const auto wide = settings.find("wide");
        const auto task = settings.find("task");
        int seen = wide != settings.end() && wide->second == "1" ? 2 : 1;
        if (task != settings.end()) seen = static_cast<int>(task->second.size());
        rules.physics = "A point on a line";
        rules.source = "line.xml";
        rules.rules = {{PluginRuleKind::Start, "Middle", "At the middle of the line"},
                       {PluginRuleKind::Observation, "Place", "Where the point is", "m", seen},
                       {PluginRuleKind::Action, "Move", "How far it goes", "m", 1},
                       {PluginRuleKind::Reward, "reach", "Nearer is better"},
                       {PluginRuleKind::Ending, "left the line", "Beyond 1 m"}};
        if (answer == Answer::LongObservation) rules.rules[1].size = seen + 1;
        if (answer == Answer::LongAction) rules.rules[2].size = 2;
        if (answer == Answer::Overflow) {  // sizes that come to 1 in 32 bits
            rules.rules[1].size = 2147483647;
            rules.rules.push_back(rules.rules[1]);
            rules.rules.push_back({PluginRuleKind::Observation, "Rest", "", "", 3});
        }
        if (answer == Answer::Nameless) rules.rules[3].name.clear();
        if (answer == Answer::Empty) rules.rules[4].size = 0;
        if (answer == Answer::Unknown) rules.rules[0].kind = static_cast<PluginRuleKind>(9);
        return true;
    }
};

void CheckEnvironmentRules() {
    using Answer = FakeRules::Answer;
    auto& environments = cyxwiz::plugin::PluginEnvironmentRegistry::Instance();
    const std::string line = "com.example.rules:Line-v0";
    FakeEnvironments fake;
    FakeRules words;
    const uint64_t before = environments.Changes();
    const cyxwiz::plugin::PluginEnvironments with_rules(&fake, &words), without(fake);
    Offer("com.example.rules", with_rules);
    Offer("com.example.old", without);
    const uint64_t added = environments.Changes();
    Check(added > before, "adding environments is counted");

    cyxwiz::plugin::PluginEnvironmentRegistry::Rules rules;
    std::string error;
    Check(environments.DescribeRules(line, {}, rules, error) && rules.described && rules.problem.empty(),
          "a plugin's rules reach the Engine: " + error + rules.problem);
    Check(rules.info.ObservationSize() == 1 && rules.rules.physics == "A point on a line" && rules.rules.source == "line.xml" &&
              rules.rules.rules.size() == 5 && rules.rules.rules[1].name == "Place" && rules.rules.rules[1].unit == "m" &&
              rules.rules.rules[4].text == "Beyond 1 m",
          "with the environment's sizes, and every word");
    Check(environments.DescribeRules(line, {{"wide", "1"}}, rules, error) && rules.described &&
              rules.info.ObservationSize() == 2 && rules.rules.rules[1].size == 2 && words.last_settings.at("wide") == "1",
          "a setting that widens the observation widens its rule: " + error + rules.problem);
    Check(environments.DescribeRules("com.example.rules:Graph-v0", {{"task", "abc"}}, rules, error) && rules.described &&
              rules.info.ObservationSize() == 3 && rules.rules.rules[1].size == 3,
          "the rules of a task from the graph are the task's: " + error + rules.problem);

    // An environment that cannot be described has no rules; its rules are not asked for
    const int calls = words.calls;
    Check(!environments.DescribeRules("com.example.rules:Graph-v0", {}, rules, error) &&
              error == "Wire a task into the environment.",
          "without its task the environment says why: " + error);
    Check(!environments.DescribeRules(line, {{"wide", "maybe"}}, rules, error) && error == "Wide is 1 or 0.",
          "settings it refuses say why: " + error);
    Check(!environments.DescribeRules("com.example.rules:Gone-v0", {}, rules, error) && !error.empty(),
          "an environment that is not here says so");
    Check(words.calls == calls, "and the plugin was not asked for rules then");

    // A plugin without the interface, and one that describes nothing
    Check(environments.DescribeRules("com.example.old:Line-v0", {}, rules, error) && !rules.described &&
              rules.problem.empty() && rules.info.reward_terms.size() == 2,
          "an older plugin has a description and no rules, which is no problem");
    words.answer = Answer::Silent;
    Check(environments.DescribeRules(line, {}, rules, error) && rules.described && rules.rules.rules.empty(),
          "a plugin may leave every kind undescribed");

    // A plugin that fails or is wrong: its rules are left out and the reason kept
    const auto problem = [&](Answer answer, const std::string& says) {
        words.answer = answer;
        const bool found = environments.DescribeRules(line, {}, rules, error);
        Check(found && !rules.described && rules.rules.rules.empty() &&
                  rules.info.ObservationSize() == 1 && rules.problem.find(says) != std::string::npos,
              "expected '" + says + "', got '" + rules.problem + "' " + error);
    };
    problem(Answer::Refuse, "did not describe the rules of Line: No model for Line-v0");
    problem(Answer::Throw, "did not describe the rules of Line: the model is gone");
    problem(Answer::LongObservation, "wrongly: its observation rules cover 2 numbers, but the environment observes 1");
    problem(Answer::LongAction, "wrongly: its action rules cover 2 numbers, but the environment takes 1");
    problem(Answer::Overflow, "wrongly: its observation rules cover 4294967297 numbers");
    problem(Answer::Nameless, "wrongly: a rule has no name");
    problem(Answer::Empty, "'left the line' covers no numbers");
    problem(Answer::Unknown, "rules[0].kind is '', a kind this side does not know");

    environments.RemoveByPlugin("com.example.rules");
    environments.RemoveByPlugin("com.example.old");
    Check(environments.Changes() > added, "removing them is counted");
    Check(!environments.DescribeRules(line, {}, rules, error), "their rules go with them");
}

// How to test a policy of FakeEnvironments, right or wrong as `answer` says
class FakeEvaluation final : public cyxwiz::plugin::IEnvironmentEvaluationProvider {
public:
    enum class Answer { Right, Silent, Refuse, Throw, Nameless, Twice, Setting, Goal };
    Answer answer = Answer::Right;
    std::map<std::string, std::string> last_trained, last_played;
    bool DescribeEvaluation(const std::string& id, const std::map<std::string, std::string>&,
                            cyxwiz::plugin::PluginEnvironmentEvaluation& evaluation, std::string& error) override {
        if (answer == Answer::Throw) throw std::runtime_error("the model is gone");
        if (answer == Answer::Refuse) {
            error = "No model for " + id;
            return false;
        }
        if (answer == Answer::Silent) return true;  // it suggests nothing
        evaluation.conditions = {{"Narrow", "As it was", {}}, {"Wide", "Sees more", {{"wide", "1"}}}};
        evaluation.goals = {"left the line"};
        if (answer == Answer::Nameless) evaluation.conditions[0].name.clear();
        if (answer == Answer::Twice) evaluation.conditions[1].name = "Narrow";
        if (answer == Answer::Setting) evaluation.conditions[1].settings = {{"wise", "1"}};
        if (answer == Answer::Goal) evaluation.goals = {"arrived"};
        return true;
    }
    bool CompareWithTraining(const std::string&, const std::map<std::string, std::string>& trained,
                             const std::map<std::string, std::string>& played,
                             cyxwiz::plugin::PluginTrainingCoverage& coverage, std::string& error) override {
        last_trained = trained;
        last_played = played;
        if (answer == Answer::Throw) throw std::runtime_error("the model is gone");
        if (answer == Answer::Refuse) {
            error = "No record";
            return false;
        }
        coverage = {trained == played, "a narrow line"};
        return true;
    }
};

void CheckEnvironmentEvaluation() {
    using Answer = FakeEvaluation::Answer;
    auto& environments = cyxwiz::plugin::PluginEnvironmentRegistry::Instance();
    const std::string line = "com.example.evaluated:Line-v0", old = "com.example.old:Line-v0";
    FakeEnvironments fake;
    FakeEvaluation says;
    const cyxwiz::plugin::PluginEnvironments evaluated(&fake, nullptr, &says), without(fake);
    Offer("com.example.evaluated", evaluated);
    Offer("com.example.old", without);

    cyxwiz::plugin::PluginEnvironmentRegistry::Evaluation found;
    std::string error;
    Check(environments.DescribeEvaluation(line, {}, found, error) && found.described && found.problem.empty() &&
              found.evaluation.conditions.size() == 2 && found.evaluation.conditions[1].name == "Wide" &&
              found.evaluation.conditions[1].text == "Sees more" && found.evaluation.conditions[1].settings.at("wide") == "1" &&
              found.evaluation.goals == std::vector<std::string>{"left the line"},
          "a plugin's conditions and goals reach the Engine: " + error + found.problem);
    Check(environments.DescribeEvaluation(old, {}, found, error) && !found.described && found.problem.empty(),
          "an older plugin offers none, which is no problem");
    Check(!environments.DescribeEvaluation(line, {{"wide", "maybe"}}, found, error) && error == "Wide is 1 or 0.",
          "settings it refuses say why: " + error);

    auto coverage = environments.CompareWithTraining(line, {}, {{"wide", "1"}});
    Check(coverage.known && !coverage.coverage.covered && coverage.coverage.trained_on == "a narrow line" &&
              says.last_trained.empty() && says.last_played.at("wide") == "1",
          "a plugin says what training covered");
    coverage = environments.CompareWithTraining(line, {{cyxwiz::rl::kEngineTermsSetting, "{}"}}, {});
    Check(coverage.known && coverage.coverage.covered && says.last_trained.empty(), "it is not told of the Python terms");
    coverage = environments.CompareWithTraining(old, {}, {});
    Check(!coverage.known && coverage.problem.empty(), "without the interface nothing is known");

    says.answer = Answer::Silent;
    Check(environments.DescribeEvaluation(line, {}, found, error) && found.described && found.evaluation.conditions.empty(),
          "a plugin may suggest nothing");
    const auto problem = [&](Answer answer, const std::string& words) {
        says.answer = answer;
        Check(environments.DescribeEvaluation(line, {}, found, error) && !found.described &&
                  found.evaluation.conditions.empty() && found.problem.find(words) != std::string::npos,
              "expected '" + words + "', got '" + found.problem + "' " + error);
    };
    problem(Answer::Nameless, "a condition has no name");
    problem(Answer::Twice, "two conditions are named 'Narrow'");
    problem(Answer::Setting, "'Wide' sets 'wise', which the environment does not have");
    problem(Answer::Goal, "the goal 'arrived' is not one of its endings");
    problem(Answer::Refuse, "did not say how to test Line: No model for Line-v0");
    coverage = environments.CompareWithTraining(line, {}, {});
    Check(!coverage.known && coverage.problem.find("covered: No record") != std::string::npos, coverage.problem);
    problem(Answer::Throw, "did not say how to test Line: the model is gone");
    coverage = environments.CompareWithTraining(line, {}, {});
    Check(!coverage.known && coverage.problem.find("covered: the model is gone") != std::string::npos,
          coverage.problem);

    environments.RemoveByPlugin("com.example.evaluated");
    environments.RemoveByPlugin("com.example.old");
    Check(!environments.CompareWithTraining(line, {}, {}).known, "the answers go with the plugin");

    // The Engine's own: every condition it suggests can be made, and is told from the training's
    const std::string cart = "cyxwiz.builtin:CartPole-v1";
    for (const std::string trained : {"0", "200", "40000"}) {
        const std::map<std::string, std::string> settings = {{"max_episode_steps", trained}};
        const bool here = environments.DescribeEvaluation(cart, settings, found, error) && found.described;
        const size_t expected = trained == "40000" ? 1 : 3;
        Check(here && found.evaluation.conditions.size() == expected && found.evaluation.goals.empty(),
              "Cart Pole trained on " + trained + " steps suggests its conditions: " + error + found.problem);
        for (size_t i = 0; here && i < found.evaluation.conditions.size(); ++i) {
            auto played = settings;
            for (const auto& [key, value] : found.evaluation.conditions[i].settings) played[key] = value;
            cyxwiz::plugin::PluginEnvironmentRegistry::Environment made;
            const auto told = environments.CompareWithTraining(cart, settings, played);
            Check(environments.Describe(cart, played, made, error) && told.known && told.coverage.covered == (i == 0),
                  found.evaluation.conditions[i].name + ": only the training's own length is covered");
        }
    }
}

void CheckTaskRegistry() {
    using namespace cyxwiz::plugin;
    auto& tasks = PluginTaskRegistry::Instance();
    FakeTasks fake;
    FakeEnvironments places;
    const PluginEnvironments offered(&places, nullptr, nullptr, &fake), without(places);
    const auto offer = tasks.Register("com.example.tasks", offered.Api(), nullptr);
    Check(offer.reply == PluginReply::Done && offer.listed == 5, "its kinds are listed: " + offer.words);
    tasks.Register("com.example.tasks", offered.Api(), nullptr);  // a second time: skipped
    Check(tasks.Register("com.example.none", without.Api(), nullptr).reply == PluginReply::NotOffered,
          "a plugin without tasks offers none");
    PluginTaskDescription d;
    Check(tasks.PluginIds() == std::vector<std::string>{"com.example.tasks"}, "the plugins that offer tasks are listed");
    Check(tasks.GetCount() == 1 && tasks.Find("com.example.tasks", d) && !tasks.Find("com.example.other", d),
          "a plugin's tasks are registered once, by its id");
    Check(d.kinds.size() == 2 && d.kinds[0].group == PluginTaskGroup::Rewards && d.kinds[0].kind == "travel_speed" &&
              d.kinds[0].label == "Travel speed" && d.kinds[1].group == PluginTaskGroup::Observations,
          "a kind without a name or a label, or listed twice in its group, is left out");
    Check(d.kinds[0].parameters.size() == 2 && d.kinds[0].parameters[0].kind == PluginTaskParameterKind::Part &&
              d.kinds[0].parameters[0].part_kind == "body" && d.kinds[0].parameters[0].required &&
              d.kinds[0].parameters[1].options.size() == 2 && d.kinds[0].parameters[1].default_value == "x",
          "a kind's parameters are kept, without the one that has no key");
    Check(d.fields.size() == 1 && d.fields[0].key == "frame_skip" && d.file_extension == ".task.json" &&
              d.file_label == "Task file" && d.models_panel_id == "com.example.tasks.library",
          "the task's own numbers, its file type and its models panel are kept");
    const auto models = tasks.Models("com.example.tasks");
    Check(models.size() == 2 && models[0].reference == "arm.xml" && models[0].label == "Arm" && models[1].label == "cart.xml",
          "the models are listed; one without a reference is left out, one without a label shows its reference");
    Check(tasks.Models("com.example.other").empty(), "a plugin without tasks lists no models");

    PluginTaskCheck check;
    std::string error;
    Check(tasks.Check("com.example.tasks", "good", check, error) && check.fits && check.message == "The task fits its model." &&
              check.group == -1,
          "a task that fits: " + error);
    Check(tasks.Check("com.example.tasks", "bad", check, error) && !check.fits && check.group == 1 && check.term == 0 &&
              check.key == "body" && check.message.find("trunk2") != std::string::npos,
          "a task that does not fit names the term and the parameter");
    Check(check.terms.size() == 2 && check.terms[1].size() == 1 && check.terms[1][0].value == "x 2" &&
              check.terms[1][0].detail == "A step gives 0 to 2" && check.group_notes == std::vector<std::string>{"46 values"} &&
              check.parts.size() == 1 && check.parts[0].kind == "body" && check.parts[0].names.size() == 2 &&
              check.parts[0].note == "From the model's bodies." &&
              check.advice == "A term names a body by the name it has in the model file.",
          "the terms' summaries, the groups' notes, the model's parts with their note and the advice reach the Engine");
    Check(!tasks.Check("com.example.tasks", "crash", check, error) && error.find("the model exploded") != std::string::npos,
          "a plugin that throws while it checks is an error, not a crash: " + error);
    Check(!check.fits && check.message.empty() && check.parts.empty() && check.terms.empty() && check.advice.empty(),
          "nothing of the check before stays when a check fails");
    Check(!tasks.Check("com.example.tasks", "odd crash", check, error) &&
              error.find("it threw something that is not a std::exception") != std::string::npos,
          "a plugin that throws something else is an error too: " + error);
    Check(!tasks.Check("com.example.other", "good", check, error) && error.find("no longer offers tasks") != std::string::npos,
          "a plugin without tasks cannot check one");

    Check(tasks.WriteFile("com.example.tasks", "good", "walk.task.json", error) && fake.written == "walk.task.json=good",
          "a task file is written by the plugin: " + error);
    Check(!tasks.WriteFile("com.example.tasks", "good", "", error) && error == "No file to write.",
          "the plugin's refusal to write is the error");
    std::string task;
    Check(tasks.ReadFile("com.example.tasks", "walk.task.json", task, error) && task == "good", "a task file is read: " + error);
    Check(!tasks.ReadFile("com.example.tasks", "notes.txt", task, error) && error == "notes.txt is not a task file.",
          "the plugin's refusal to read is the error");

    tasks.RemoveByPlugin("com.example.tasks");
    Check(tasks.GetCount() == 0 && !tasks.Find("com.example.tasks", d), "removing the plugin removes its tasks");
}

// The Engine's own CartPole-v1 (Gymnasium's classic control), with no plugin
void CheckBuiltinCartPole() {
    using cyxwiz::plugin::PluginEnvironmentStepBuffers;
    auto& environments = cyxwiz::plugin::PluginEnvironmentRegistry::Instance();
    const std::string key = std::string(cyxwiz::plugin::kBuiltinEnvironmentProviderId) + ":CartPole-v1";
    cyxwiz::plugin::PluginEnvironmentRegistry::Environment cartpole;
    Check(environments.Find(key, cartpole), "CartPole-v1 is offered without any plugin");
    Check(cartpole.info.OneChoice() && cartpole.info.ChoiceCount() == 2 && cartpole.info.ObservationSize() == 4 &&
              cartpole.info.max_episode_steps == 500,
          "CartPole observes 4 values and takes one of 2 actions, 500 steps an episode");
    std::string error;
    Check(!environments.Create(key, {{"speed", "1"}}, 1, error) && error == "Cart Pole has no setting 'speed'.",
          "an unknown CartPole setting is refused");
    Check(!environments.Create(key, {{"max_episode_steps", "-1"}}, 1, error), "a negative step limit is refused");
    Check(environments.Describe(key, {{"max_episode_steps", "4"}}, cartpole, error) && cartpole.info.max_episode_steps == 4 &&
              environments.Describe(key, {{"max_episode_steps", "0"}}, cartpole, error) &&
              cartpole.info.max_episode_steps == 500,
          "its description has the step limit of its setting: " + error);
    Check(!environments.Describe(key, {{"max_episode_steps", "-1"}}, cartpole, error), "and refuses what a run would");
    {
        using cyxwiz::plugin::PluginRuleKind;
        cyxwiz::plugin::PluginEnvironmentRegistry::Rules rules;
        Check(environments.DescribeRules(key, {}, rules, error) && rules.described,
              "CartPole describes its rules: " + error + rules.problem);
        std::map<PluginRuleKind, int> of_kind;
        for (const auto& rule : rules.rules.rules) ++of_kind[rule.kind];
        Check(of_kind == std::map<PluginRuleKind, int>{{PluginRuleKind::Start, 1},
                                                       {PluginRuleKind::Observation, 4},
                                                       {PluginRuleKind::Action, 1},
                                                       {PluginRuleKind::Reward, 1},
                                                       {PluginRuleKind::Ending, 2}},
              "a start, four observations, a push, a reward and two endings");
        Check(!rules.rules.physics.empty() && !rules.rules.source.empty(), "with what simulates it and where that is written");
    }
    auto batch = environments.Create(key, {{"max_episode_steps", "4"}}, 2, error);
    Check(batch != nullptr, "two CartPole copies: " + error);
    std::vector<float> obs(8), final_obs(8), rewards(2);
    std::vector<uint8_t> terminated(2), truncated(2);
    const PluginEnvironmentStepBuffers out{obs.data(), rewards.data(), terminated.data(), truncated.data(),
                                           final_obs.data()};
    Check(batch->Reset(9, obs.data(), error), "reset: " + error);
    bool in_range = true;
    for (const float v : obs) in_range = in_range && v >= -0.05f && v <= 0.05f;
    Check(in_range, "every start value is within 0.05 of rest");
    const auto first = obs;
    Check(batch->Reset(9, obs.data(), error) && obs == first, "the same seed starts the same");
    const float push[2] = {1.0f, 0.0f};
    for (int s = 0; s < 4; ++s) {
        Check(batch->Step(push, out, error), "step: " + error);
        Check(rewards[0] == 1.0f && rewards[1] == 1.0f, "+1 a step");
    }
    Check(truncated[0] == 1 && truncated[1] == 1, "both copies are cut at the four-step limit");
    const float half[2] = {0.5f, 0.0f};
    Check(!batch->Step(half, out, error) && error.find("takes 0 (push left) or 1 (push right)") != std::string::npos,
          "an action that is neither 0 nor 1 is refused");
}

// Copies that say they have quantities and give them wrongly, as their environment's id says
class WrongQuantitiesBatch final : public cyxwiz::plugin::IEnvironmentBatch {
public:
    WrongQuantitiesBatch(int count, std::string id) : count_(count), id_(std::move(id)) {}
    int Count() const override { return count_; }
    int ObservationSize() const override { return 1; }
    int ActionSize() const override { return 1; }
    bool Reset(uint64_t, float* observations) override {
        for (int i = 0; i < count_; ++i) observations[i] = 0.0f;
        return true;
    }
    bool Step(const float*, const cyxwiz::plugin::PluginEnvironmentStepBuffers&) override { return true; }
    std::string LastError() const override { return id_ == "Refuses-v0" ? "The thermometer is not plugged in." : ""; }
    void Release() override { delete this; }
    bool SelectQuantities(const std::vector<std::string>& names) override {
        // What an environment that does not implement them answers
        if (id_ == "Silent-v0") return cyxwiz::plugin::IEnvironmentBatch::SelectQuantities(names);
        return id_ != "Refuses-v0";
    }
    int QuantityWidth() const override { return id_ == "Wide-v0" ? 5 : id_ == "Huge-v0" ? 2 : 4; }
    bool ReadQuantities(float*, float*) override { return false; }

private:
    int count_;
    std::string id_;
};

class WrongQuantities final : public cyxwiz::plugin::IEnvironmentProvider {
public:
    std::vector<cyxwiz::plugin::PluginEnvironmentInfo> GetEnvironments() override {
        std::vector<cyxwiz::plugin::PluginEnvironmentInfo> all;
        for (const char* id : {"Silent-v0", "Refuses-v0", "Wide-v0", "Huge-v0", "Unread-v0"}) {
            cyxwiz::plugin::PluginEnvironmentInfo info;
            info.id = id;
            info.name = "Oven";
            info.observation = {{"State", 1}};
            info.actions = {{.low = -1.0f, .high = 1.0f}};
            info.quantities = {{"oven.heat", "Heat", "Oven", "", 1, ""}, {"oven.walls", "Walls", "Oven", "", 3, ""}};
            if (info.id == "Huge-v0")  // the sizes add up to 2 in 32 bits
                info.quantities = {{"a", "", "", "", 2147483647, ""}, {"b", "", "", "", 2147483647, ""}, {"c", "", "", "", 4, ""}};
            all.push_back(info);
        }
        return all;
    }
    cyxwiz::plugin::PluginEnvironmentCreateResult CreateEnvironments(const std::string& id,
                                                                     const std::map<std::string, std::string>&, int count) override {
        return {new WrongQuantitiesBatch(count, id), {}};
    }
};

// What the host says of a plugin that lists quantities and does not give them as it says
void CheckWrongQuantities() {
    auto& environments = cyxwiz::plugin::PluginEnvironmentRegistry::Instance();
    WrongQuantities provider;
    const cyxwiz::plugin::PluginEnvironments offered(provider);
    Offer("com.example.oven", offered);
    const auto select = [&environments](const std::string& id, const std::vector<std::string>& names) {
        std::string error;
        auto batch = environments.Create("com.example.oven:" + id, {}, 2, error);
        if (!batch) return "not created: " + error;
        error.clear();
        if (batch->SelectQuantities(names, error)) return std::string("selected");
        return batch->QuantityWidth() == 0 ? error : "refused, but a width is set: " + error;
    };
    const std::vector<std::string> both = {"oven.heat", "oven.walls"};
    Check(select("Silent-v0", both) == "The plugin com.example.oven lists quantities for Oven but does not give them (it does "
                                       "not implement SelectQuantities).",
          "a plugin that lists quantities and does not implement them: " + select("Silent-v0", both));
    Check(select("Refuses-v0", both) == "The thermometer is not plugged in.", "a plugin's own reason is passed on");
    Check(select("Wide-v0", both) == "The plugin com.example.oven made a selection of 5 numbers per copy of Oven, but the "
                                     "quantities it describes have 4. The plugin is at fault.",
          "a selection wider than the description is refused: " + select("Wide-v0", both));
    Check(select("Huge-v0", {"a", "b", "c"}) == "The quantities asked of Oven have more than 1048576 numbers per copy.",
          "sizes that overflow are refused: " + select("Huge-v0", {"a", "b", "c"}));
    std::string error;
    auto unread = environments.Create("com.example.oven:Unread-v0", {}, 2, error);
    std::vector<float> obs(2), values(8);
    Check(unread && unread->SelectQuantities(both, error) && unread->QuantityWidth() == 4 &&
              unread->QuantitySizes() == std::vector<int>({1, 3}),
          "a selection of two sizes: " + error);
    if (unread) {
        Check(!unread->ReadQuantities(values.data(), nullptr, error) && error == "Reset the environments before their quantities are read.",
              "reading before the first reset is refused: " + error);
        const bool read = !unread->Reset(1, obs.data(), error) || unread->ReadQuantities(values.data(), nullptr, error);
        Check(!read && error == "The plugin com.example.oven did not give the quantities of Oven.",
              "a read the plugin fails without a reason still says who failed: " + error);
    }
    unread.reset();
    environments.RemoveByPlugin("com.example.oven");
}

// Lists what it is given
class ListedEnvironments final : public cyxwiz::plugin::IEnvironmentProvider {
public:
    std::vector<cyxwiz::plugin::PluginEnvironmentInfo> listed;
    std::vector<cyxwiz::plugin::PluginEnvironmentInfo> GetEnvironments() override { return listed; }
    cyxwiz::plugin::PluginEnvironmentCreateResult CreateEnvironments(const std::string&,
                                                                     const std::map<std::string, std::string>&, int) override {
        return {nullptr, "It makes none."};
    }
};

// Named quantities: the registry's checks, on the Engine's own Cart Pole
void CheckEnvironmentQuantities() {
    using cyxwiz::plugin::PluginEnvironmentStepBuffers;
    auto& environments = cyxwiz::plugin::PluginEnvironmentRegistry::Instance();
    const std::string key = std::string(cyxwiz::plugin::kBuiltinEnvironmentProviderId) + ":CartPole-v1";
    cyxwiz::plugin::PluginEnvironmentRegistry::Environment cartpole;
    std::string error;
    Check(environments.Describe(key, {}, cartpole, error) && cartpole.info.quantities.size() == 5 &&
              cartpole.info.quantities[0].name == "cart.position" && cartpole.info.quantities[0].unit == "m" &&
              cartpole.info.quantities[0].group == "Cart" && cartpole.info.quantities[0].label == "Cart position" &&
              cartpole.info.quantities[2].name == "pole.angle" && cartpole.info.quantities[2].unit == "rad" &&
              cartpole.info.quantities[4].name == "episode.steps" && cartpole.info.quantities[4].size == 1,
          "Cart Pole lists its quantities by name, with their groups, labels and units: " + error);

    cyxwiz::plugin::PluginEnvironmentRegistry::Environment in_listing;
    Check(environments.Find(key, in_listing) && in_listing.info.quantities.empty(),
          "the listing leaves the quantities out: they are the description's");

    // A description with a broken quantity list is not added
    {
        ListedEnvironments provider;
        const cyxwiz::plugin::PluginEnvironments offered(provider);
        cyxwiz::plugin::PluginEnvironmentRegistry::Environment found;
        provider.listed.assign(3, cartpole.info);
        provider.listed[0].id = "TwiceNamed-v0";
        provider.listed[0].quantities.push_back(cartpole.info.quantities[1]);
        provider.listed[1].id = "NoName-v0";
        provider.listed[1].quantities[3].name.clear();
        provider.listed[2].id = "NoNumbers-v0";
        provider.listed[2].quantities[0].size = 0;
        Offer("com.example.quantities", offered);
        Check(!environments.Find("com.example.quantities:TwiceNamed-v0", found) &&
                  !environments.Find("com.example.quantities:NoName-v0", found) &&
                  !environments.Find("com.example.quantities:NoNumbers-v0", found),
              "an environment with a quantity named twice, without a name or of size 0 is not added");
    }

    auto batch = environments.Create(key, {{"max_episode_steps", "3"}}, 2, error);
    Check(batch != nullptr, "two Cart Pole copies: " + error);
    if (!batch) return;
    Check(batch->QuantityWidth() == 0, "nothing is selected at first");
    constexpr float kUntouched = 77.0f;
    std::vector<float> none(4, kUntouched);
    Check(batch->ReadQuantities(none.data(), none.data(), error) && none == std::vector<float>(4, kUntouched),
          "reading without a selection writes nothing");
    Check(!batch->SelectQuantities({"pole.angle", "pole.height"}, error) && error == "Cart Pole has no quantity named 'pole.height'.",
          "a name the environment does not list is refused: " + error);
    Check(!batch->SelectQuantities({"pole.angle", "cart.speed", "pole.angle"}, error) &&
              error == "The quantity 'pole.angle' is asked for twice.",
          "a name given twice is refused: " + error);
    Check(batch->QuantityWidth() == 0, "a refused selection selects nothing");
    Check(batch->SelectQuantities({"episode.steps", "pole.angle", "cart.position"}, error) && batch->QuantityWidth() == 3 &&
              batch->QuantitySizes() == std::vector<int>({1, 1, 1}),
          "a selection is taken in the order asked: " + error);
    Check(!batch->SelectQuantities({"cart.speed"}, error) && error == "The quantities of these Cart Pole copies are already selected.",
          "a second selection is refused: " + error);

    std::vector<float> obs(8), final_obs(8), rewards(2), values(6, kUntouched), final_values(6, kUntouched);
    std::vector<uint8_t> terminated(2), truncated(2);
    const PluginEnvironmentStepBuffers out{obs.data(), rewards.data(), terminated.data(), truncated.data(), final_obs.data()};
    Check(batch->Reset(9, obs.data(), error) && batch->ReadQuantities(values.data(), final_values.data(), error),
          "reset and read: " + error);
    // The observation is cart position, cart speed, pole angle, pole speed
    const auto row_is = [&values](int copy, float steps, const float* seen) {
        const float* row = values.data() + 3 * copy;
        return row[0] == steps && row[1] == seen[2] && row[2] == seen[0];
    };
    Check(row_is(0, 0.0f, obs.data()) && row_is(1, 0.0f, obs.data() + 4), "at the reset the values are the observation's, at step 0");
    Check(final_values == std::vector<float>(6, kUntouched), "a reset writes no final value");
    const float push[2] = {1.0f, 0.0f};
    for (int s = 1; s <= 2; ++s) {
        Check(batch->Step(push, out, error) && batch->ReadQuantities(values.data(), final_values.data(), error), "step and read: " + error);
        Check(row_is(0, static_cast<float>(s), obs.data()) && row_is(1, static_cast<float>(s), obs.data() + 4),
              "after a step the values are the observation's, and the steps count");
        Check(final_values == std::vector<float>(6, kUntouched), "copies that go on get no final value");
    }
    // The third step is the limit: both episodes end and start again
    Check(batch->Step(push, out, error) && truncated[0] == 1 && truncated[1] == 1 &&
              batch->ReadQuantities(values.data(), final_values.data(), error),
          "the step that ends both episodes: " + error);
    Check(row_is(0, 0.0f, obs.data()) && row_is(1, 0.0f, obs.data() + 4), "the values now are the new episodes', at step 0");
    bool ended_on = true;
    for (int copy = 0; copy < 2; ++copy) {
        const float* row = final_values.data() + 3 * copy;
        const float* last = final_obs.data() + 4 * copy;
        ended_on = ended_on && row[0] == 3.0f && row[1] == last[2] && row[2] == last[0];
    }
    Check(ended_on, "the final values are what each episode ended on: its final observation's, after 3 steps");
    // Without a final buffer the values now are read all the same
    std::vector<float> again(6, kUntouched);
    Check(batch->ReadQuantities(again.data(), nullptr, error) && again == values, "the values are read without a final buffer too");

    // An empty selection is one: nothing is read
    auto plain = environments.Create(key, {}, 1, error);
    Check(plain && plain->SelectQuantities({}, error) && plain->QuantityWidth() == 0 &&
              !plain->SelectQuantities({"cart.speed"}, error),
          "an empty selection is a selection");
    auto late = environments.Create(key, {}, 1, error);
    Check(late && late->Reset(1, obs.data(), error) && !late->SelectQuantities({"cart.speed"}, error) &&
              error == "Select the quantities before the environments are reset the first time.",
          "a selection after the first reset is refused: " + error);
}

// The user's answers outlive the Engine: saved, then read again when it starts.
void CheckPermissionAnswersAreKept() {
    using cyxwiz::plugin::PluginPermission;
    using cyxwiz::plugin::security::PermissionDecision;
    auto& store = cyxwiz::plugin::security::PermissionStore::Instance();
    store.SetDecision("org.kept", "1.0.0", PluginPermission::SystemCommands, PermissionDecision::Allowed);
    store.SetDecision("org.kept", "1.0.0", PluginPermission::Network, PermissionDecision::Denied);
    store.Save();
    store.ClearPlugin("org.kept");
    cyxwiz::plugin::LoadStartupPlugins(cyxwiz::plugin::PluginManager::Instance());
    Check(store.GetDecision("org.kept", "1.0.0", PluginPermission::SystemCommands) == PermissionDecision::Allowed &&
                store.GetDecision("org.kept", "1.0.0", PluginPermission::Network) == PermissionDecision::Denied,
            "a start of the Engine reads the saved permission answers");
    Check(store.GetDecision("org.kept", "1.1.0", PluginPermission::SystemCommands) == PermissionDecision::Undecided,
            "another version asks again");

    // A broken entry costs only its own answers
    {
        std::ofstream file(cyxwiz::UserFile(cyxwiz::UserConfigDir(), "plugin_permissions.json"), std::ios::trunc);
        file << R"({"org.broken:1.0.0": {"not a number": "allowed"}, "org.kept:1.0.0": {"4": "allowed"}})";
    }
    store.Load();
    Check(store.GetDecision("org.kept", "1.0.0", PluginPermission::SystemCommands) == PermissionDecision::Allowed,
          "the answers beside a broken entry are kept");
    store.ClearPlugin("org.kept");
    store.Save();
}

}  // namespace

int main() {
    // Plugin library copies, permissions and the startup list go to a test
    // profile, never the user's folders.
    cyxwiz::ScopedUserFoldersOverrideForTesting folders(
        std::filesystem::temp_directory_path() / "cyxwiz-plugin-unload-profile");
    CheckPermissionAnswersAreKept();
    CheckCommandRegistry();
    CheckPreferencesRegistry();
    CheckPluginSettings();
    CheckSimulationRegistry();
    CheckEnvironmentRegistry();
    CheckEnvironmentRules();
    CheckEnvironmentEvaluation();
    CheckTaskRegistry();
    CheckBuiltinCartPole();
    CheckEnvironmentQuantities();
    CheckWrongQuantities();
    const auto dir = PluginDir();
    Check(!dir.empty(), "plugins/examples/image_nodes not found; run from the repository root");
    auto& manager = cyxwiz::plugin::PluginManager::Instance();

    // Unload from the running state: the Plugin Manager's Unload button.
    // Whatever runs the plugin's code (a graph run) hears of it first.
    LoadAndInitialize(manager, dir);
    const uint64_t generation = cyxwiz::ExtensionNodeRegistry::Instance().Generation();
    std::vector<std::string> stopping;
    manager.SetPluginStoppingHandler([&stopping](const std::string& id) { stopping.push_back(id); });
    manager.UnloadPlugin(kPluginId);
    Check(stopping.size() == 1 && stopping[0] == kPluginId, "unloading tells the stopping handler first");
    Check(manager.GetLoadedPlugin(kPluginId) == nullptr, "the plugin is unloaded");
    Check(NodesOfPlugin() == 0, "unloading removes its nodes, " + std::to_string(NodesOfPlugin()) + " left");
    Check(!cyxwiz::plugin::PluginPanelRegistry::Instance().HasPanel(
              "com.cyxwiz.examples.image-nodes.settings"),
          "unloading removes its panel");
    Check(cyxwiz::ExtensionNodeRegistry::Instance().Generation() > generation,
          "the registry generation changes, so the editor refreshes");

    // Load again: nothing left over blocks the second registration.
    LoadAndInitialize(manager, dir);

    // Disable still cleans up as before, and tells the stopping handler too.
    manager.DisablePlugin(kPluginId);
    Check(NodesOfPlugin() == 0, "disabling removes its nodes");
    Check(stopping.size() == 2, "disabling tells the stopping handler");
    manager.SetPluginStoppingHandler(nullptr);
    manager.UnloadPlugin(kPluginId);
    Check(NodesOfPlugin() == 0, "unloading a disabled plugin leaves nothing");

    // The Engine's exit: ShutdownAll, then UnloadAll. OnUnload is the
    // plugin's last call and still runs after the shutdown (it was skipped).
    auto ring = std::make_shared<spdlog::sinks::ringbuffer_sink_mt>(256);
    const auto previous_logger = spdlog::default_logger();
    spdlog::set_default_logger(std::make_shared<spdlog::logger>("unload-check", ring));
    LoadAndInitialize(manager, dir);
    manager.ShutdownAll();
    manager.UnloadAll();
    bool unloaded = false;
    for (const auto& line : ring->last_formatted()) {
        if (line.find("Image Nodes: OnUnload") != std::string::npos) unloaded = true;
    }
    spdlog::set_default_logger(previous_logger);
    Check(unloaded, "OnUnload runs after ShutdownAll at the Engine's exit");

    // What a plugin throws ends its call, never the Engine, and is told in its own words
    {
        using namespace cyxwiz::plugin::security;
        const auto threw = SafeExecute("com.example.sim", "Step", [] { throw std::runtime_error("the rail broke"); });
        Check(!threw.success && threw.error_message == "Plugin 'com.example.sim' threw during Step: the rail broke",
              "an exception is a failed call: " + threw.error_message);
        const auto odd = SafeExecute("com.example.sim", "Step", [] { throw 7; });
        Check(!odd.success && odd.error_message == "Plugin 'com.example.sim' threw unknown exception during Step",
              "so is anything else thrown: " + odd.error_message);
        bool answer = true;
        const auto load = SafeExecuteBool("com.example.sim", "OnLoad", []() -> bool { throw std::runtime_error("no key"); }, answer);
        Check(!load.success && !answer && load.error_message.find("no key") != std::string::npos,
              "a start that throws answers false: " + load.error_message);
        Check(SafeExecute("com.example.sim", "Step", [] {}).success, "the next call runs");
    }
    Check(manager.GetLoadedPlugin(kPluginId) == nullptr, "UnloadAll unloads the shut-down plugin");

    // A plugin whose OnInitialize fails after a successful OnLoad still gets
    // OnUnload, once, with the context OnLoad got (it may have kept it).
    {
        auto failing_ring = std::make_shared<spdlog::sinks::ringbuffer_sink_mt>(256);
        spdlog::set_default_logger(std::make_shared<spdlog::logger>("lifecycle-check", failing_ring));
        const std::string lifecycle_id = "com.cyxwiz.tests.lifecycle";
        Check(manager.LoadPlugin(LIFECYCLE_PLUGIN_DIR), "the lifecycle test plugin loads");
        Check(!manager.InitializePlugin(lifecycle_id), "its OnInitialize fails");
        manager.UnloadPlugin(lifecycle_id);
        int unloads = 0;
        bool other_context = false;
        for (const auto& line : failing_ring->last_formatted()) {
            if (line.find("Lifecycle test: OnUnload with another context") != std::string::npos) other_context = true;
            else if (line.find("Lifecycle test: OnUnload") != std::string::npos) ++unloads;
        }
        spdlog::set_default_logger(previous_logger);
        Check(unloads == 1 && !other_context,
              "a failed start gives OnUnload once with the OnLoad context (got " + std::to_string(unloads) + ")");
    }

    std::cout << "test_plugin_unload_registrations: all checks passed\n";
    return 0;
}
