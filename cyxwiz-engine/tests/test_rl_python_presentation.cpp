// The Python SDK tab's scripts and words (core/rl_python_presentation).
#include "../src/core/rl/engine_terms.h"
#include "../src/core/rl_python_presentation.h"

#include <cstdio>
#include <cstdlib>
#include <string>

namespace {

int failures = 0;
void Check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++failures;
}
bool Has(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

}  // namespace

int main() {
    using namespace cyxwiz::rl_python;
    Inputs in;
    in.environment_key = "com.example.sim:Walk";
    in.environment = "Walk";
    in.plugin_folder = "C:\\plugins\\sim";
    in.graph_file = "C:\\work\\my \"walk\".cyxgraph";
    in.learner = "SAC";
    in.settings = {{"grounds", "rough"}};

    Page page = BuildPage(in);
    Check(page.empty.empty() && page.scripts.size() == 2 && !page.topics.empty(), "a train script, a probe and the topics");
    const std::string train = page.scripts[0].code;
    Check(Has(train, "rl.load_plugin(\"C:\\\\plugins\\\\sim\")\n"), "the plugin loads from its folder, escaped");
    Check(Has(train, "rl.load_graph(\"C:\\\\work\\\\my \\\"walk\\\".cyxgraph\")"), "the graph's file, escaped");
    Check(page.scripts[0].note.empty(), "a saved graph needs no remark");
    Check(train.find("load_plugin") < train.find("load_graph"), "the plugin loads before the graph compiles");
    const std::string probe = page.scripts[1].code;
    Check(Has(probe, "rl.Env(\"com.example.sim:Walk\", {\n    \"grounds\": \"rough\",\n})"), "the probe has the graph's settings");

    in.unsaved = true;
    page = BuildPage(in);
    Check(!page.scripts[0].code.empty() && Has(page.scripts[0].note, "not saved"), "unsaved changes are said");
    in.graph_file.clear();
    page = BuildPage(in);
    Check(page.scripts[0].code.empty() && Has(page.scripts[0].note, "Save the graph first"), "a graph never saved has no train script");
    Check(!page.scripts[1].code.empty(), "and its environment can still be stepped");

    in.graph_file = "g.cyxgraph";
    in.unsaved = false;
    in.settings[cyxwiz::rl::kEngineTermsSetting] = "{}";
    page = BuildPage(in);
    Check(page.scripts[0].code.empty() && Has(page.scripts[0].note, "Engine only"), "a task with Python terms trains here only");
    Check(!Has(page.scripts[1].code, cyxwiz::rl::kEngineTermsSetting) && Has(page.scripts[1].note, "left out"),
          "and the probe leaves them out, and says so");

    in.settings.clear();
    in.learner.clear();
    in.plugin_folder.clear();
    page = BuildPage(in);
    Check(page.scripts[0].code.empty() && Has(page.scripts[0].note, "no PPO"), "without a learner there is nothing to train");
    Check(!Has(page.scripts[1].code, "load_plugin") && Has(page.scripts[1].code, "rl.Env(\"com.example.sim:Walk\")"),
          "a built-in environment loads no plugin, and no settings are written");

    Inputs none;
    none.empty = "No environment";
    page = BuildPage(none);
    Check(page.empty == "No environment" && page.scripts.empty() && page.topics.empty(), "no environment: only what to do");
    Check(PythonText("a\nb\x01") == "\"a\\nb\\x01\"", "control characters are escaped");
    return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
