#include "rl_python_presentation.h"

#include "rl/engine_terms.h"

#include <cstdio>

namespace cyxwiz::rl_python {

std::string PythonText(const std::string& text) {
    std::string out = "\"";
    for (const char ch : text) {
        switch (ch) {
            case '\\': out += "\\\\"; break;
            case '"': out += "\\\""; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (static_cast<unsigned char>(ch) < 0x20) {
                    char escaped[8];
                    std::snprintf(escaped, sizeof(escaped), "\\x%02x", static_cast<unsigned>(static_cast<unsigned char>(ch)));
                    out += escaped;
                } else {
                    out += ch;  // UTF-8, as Python reads its source
                }
        }
    }
    return out + "\"";
}

std::string PathText(const std::filesystem::path& path) {
    const auto text = path.u8string();
    return std::string(text.begin(), text.end());
}

namespace {

std::string LoadPluginLine(const Inputs& in) {
    return in.plugin_folder.empty() ? std::string() : "rl.load_plugin(" + PythonText(in.plugin_folder) + ")\n";
}

Script TrainScript(const Inputs& in, bool python_terms) {
    Script s;
    s.id = "train";
    s.title = "Train this graph";
    s.about = "Trains with the Engine's own learner, as Train does: the same compiler, run and device, and a policy "
              "that Policy Playback opens. Run it outside the Engine; this dashboard does not show its run.";
    if (in.learner.empty()) {
        s.note = "The graph has no PPO, SAC, TD3 or DQN node wired to this environment.";
        return s;
    }
    if (python_terms) {
        s.note = "This task has Python terms, which run in the Engine only: train it here.";
        return s;
    }
    if (in.graph_file.empty()) {
        s.note = "Save the graph first: the script reads its file.";
        return s;
    }
    if (in.unsaved) s.note = "The graph has changes that are not saved: the script trains the file as it was last saved.";
    s.code = "from pycyxwiz import rl\n\n" + LoadPluginLine(in) + "graph = rl.load_graph(" + PythonText(in.graph_file) +
             ")\n"
             "for problem in graph.problems:\n"
             "    print(problem[\"level\"], problem[\"node\"], problem[\"message\"])\n\n"
             "run = graph.train()\n"
             "for update in run:\n"
             "    print(update[\"steps\"], update[\"mean_return\"])\n\n"
             "run.policy().save(\"policy.cyxmodel\")\n";
    return s;
}

Script ProbeScript(const Inputs& in, bool python_terms) {
    Script s;
    s.id = "probe";
    s.title = "Step the environment";
    s.about = "Makes one copy of " + (in.environment.empty() ? in.environment_key : in.environment) +
              " as a Gymnasium environment and sends it one random action.";
    if (python_terms) s.note = "The task's Python terms are left out: they run in the Engine only.";
    std::string settings;
    for (const auto& [key, value] : in.settings)
        if (key != rl::kEngineTermsSetting)
            settings += "    " + PythonText(key) + ": " + PythonText(value) + ",\n";
    if (!settings.empty()) settings = ", {\n" + settings + "}";
    s.code = "from pycyxwiz import rl\n\n" + LoadPluginLine(in) + "env = rl.Env(" + PythonText(in.environment_key) + settings +
             ")\n"
             "observation, info = env.reset(seed=1)\n"
             "observation, reward, terminated, truncated, info = env.step(env.action_space.sample())\n"
             "print(observation, reward, terminated, truncated)\n"
             "print(info.get(\"reward_terms\"))\n"
             "env.close()\n";
    return s;
}

}  // namespace

Page BuildPage(const Inputs& in) {
    Page page;
    if (!in.empty.empty()) {
        page.empty = in.empty;
        return page;
    }
    const bool python_terms = in.settings.count(rl::kEngineTermsSetting) != 0;
    page.scripts.push_back(TrainScript(in, python_terms));
    page.scripts.push_back(ProbeScript(in, python_terms));
    page.topics = {
        {"Before you run a script",
         "Run it with a Python of its own, not in the Script Editor: the Engine refuses to train from there. Use the "
         "Python version the Engine was built with, with numpy and, for Env and VectorEnv, gymnasium. Keep the "
         "folder that holds pycyxwiz and _cyxwiz_envs on sys.path. Verify this computer's devices once in Preferences > "
         "Devices: a run trains on the device chosen there."},
        {"Read, pause and stop a run",
         "Each update holds steps, mean_return, reward_terms, endings and the learner's own numbers. run.pause(), "
         "run.resume() and run.stop() do what this dashboard's buttons do; run.wait() returns when the run has ended, "
         "and raises the reason when it failed."},
        {"Change a value without changing the file",
         "rl.load_graph(file, {\"" + (in.learner.empty() ? std::string("PPO") : in.learner) +
             "\": {\"seed\": 2}}) takes node names and their parameters. An environment's own setting is written "
             "setting.<name>. The policy keeps the changed graph."},
        {"Many copies at once",
         "rl.VectorEnv(key, 8) steps 8 copies together. A copy that ends starts again in the same step: its last "
         "observation is in info[\"final_obs\"], marked in info[\"_final_obs\"]."},
    };
    return page;
}

}  // namespace cyxwiz::rl_python
