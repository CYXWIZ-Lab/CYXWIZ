#pragma once

// What the RL Training Dashboard's Python SDK tab says (TOFIX273 4n): the
// script that trains the open graph with the Engine's own learner
// (pycyxwiz.rl.load_graph) and the one that steps its environment once. Pure
// data in and out: no ImGui, no plugin call.

#include <filesystem>
#include <map>
#include <string>
#include <vector>

namespace cyxwiz::rl_python {

struct Inputs {
    std::string empty;            // no environment to show: what to do about it
    std::string environment_key;  // "<provider>:<id>"
    std::string environment;      // its name, for the titles
    std::map<std::string, std::string> settings;  // the plugin's (Python terms are left out of the probe)
    std::string plugin_folder;    // of the provider; empty for a built-in environment
    std::string graph_file;       // as last saved; empty for a graph never saved
    bool unsaved = false;         // the canvas holds changes the file does not
    std::string learner;          // "PPO"; empty: the graph has none
};

struct Script {
    std::string id;     // stable, for the widgets
    std::string title;  // "Train this graph"
    std::string about;
    std::string note;   // what to do before it runs, or what it leaves out; empty: nothing
    std::string code;   // empty: the note says why there is none
};
struct Topic {
    std::string title, text;
};
struct Page {
    std::string empty;  // nothing else is filled
    std::vector<Script> scripts;
    std::vector<Topic> topics;
};

Page BuildPage(const Inputs& in);

// A path as the scripts write it: UTF-8, as Python reads its source
std::string PathText(const std::filesystem::path& path);

// `text` as a Python string literal
std::string PythonText(const std::string& text);

}  // namespace cyxwiz::rl_python
