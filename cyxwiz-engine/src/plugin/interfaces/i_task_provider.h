// SPDX-License-Identifier: Apache-2.0
// Part of the CyxWiz plugin SDK (see cmake/sdk/NOTICE).
#pragma once

// Tasks built in the graph (optional). A task is what an environment
// asks of a robot: what the policy observes, what it is rewarded for, when an
// episode ends, how an episode starts and what an action does. A plugin that
// builds its tasks from such terms tells the Engine which kinds of term it
// has; the user then puts a task together on the canvas (one node per group,
// wired into the Environment node) and the Engine hands it to the plugin's
// environment as text.
//
// The class that is the plugin's IEnvironmentProvider derives from this too,
// or plugin/environment_plugin.h is given both. The plugin also lists one
// environment whose PluginEnvironmentInfo::task_setting names the setting
// that takes the task; that environment runs what the graph describes.
//
// The task document. Wherever a task travels (CheckTask, WriteTaskFile,
// ReadTaskFile and the environment's task setting) it is UTF-8 JSON of this
// shape, written by the Engine and read by the plugin:
//
//   {
//     "format": 1,
//     "model": "<a reference GetTaskModels listed>",
//     "about": {"name": "Go1 walk", "description": "Walk forward."},
//     "fields": {"frame_skip": 10},
//     "settings": [{"key": "top_speed", "label": "Top speed", "value": 1.0, "unit": "m/s",
//                   "description": "", "min": 0, "max": 5, "integer": false}],
//     "observations": [{"kind": "joint_positions", "name": "joints", "params": {}}],
//     "rewards": [{"kind": "travel_speed", "name": "forward",
//                  "params": {"body": "trunk", "weight": {"setting": "top_speed", "times": 2}}}],
//     "ends": [], "start": [], "actions": []
//   }
//
// A term's "kind" is a PluginTaskTermKind::kind of its group; its "name" is
// the user's, unique in its group. A parameter's value is a number, a word,
// true or false, a list of numbers or of words, or {"setting": key, "times":
// factor}: the value of the task setting with that key, times the factor. A
// parameter the user left empty is not written. A field is a number or such
// a setting. Of a setting, only "key" and "value" are always there. "about"
// is the plugin's own: words (text under keys it chooses) that ReadTaskFile
// gives with a task; the Engine keeps them with the graph and hands them
// back unchanged, and leaves the key out when there are none.
//
// A task can also have terms the Engine runs itself, from the user's Python
// bundles. They are not in the document's lists. "engine_terms": {"rewards":
// 2, "observations": 1} says how many there are, by group (a group without
// any, and the key when there are none, is left out). After your step the
// Engine adds the rewards' numbers to each copy's reward, so a task with no
// reward term of yours still rewards something: accept it. The observations'
// numbers follow your own in what the policy sees: your rows and the
// observation size you give stay yours alone, and the Engine refuses a task
// with no observation of yours. The "ends" end a copy's episode after your
// step, so a task with no ending of yours can still end early: accept it. The
// Engine then starts the copy again through IEnvironmentBatch::RestartCopies,
// and refuses such a task for an environment that does not set
// PluginEnvironmentInfo::restarts_copies.
//
// Text is UTF-8 everywhere in this interface: the document, a model's
// reference and label, a part's name, a message, and the path of a task file
// (make a path of it with std::filesystem::path(std::u8string(...)), not with
// the PC's code page). What the Engine cannot write as UTF-8 reaches the
// plugin as the replacement character.
//
// Threads. The Engine calls the ITaskProvider functions one at a time, not
// always from the same thread, and may call them while a training run steps
// the plugin's environments on other threads: what the two share is the
// plugin's to guard. The environment's own functions take the task as its
// setting and follow IEnvironmentProvider's rules.

#include "i_environment_provider.h"

#include <string>
#include <vector>

namespace cyxwiz::plugin {

// The five groups of a task's terms, in the order the Engine lists them. The
// task document's keys are "observations", "rewards", "ends", "start" and
// "actions".
enum class PluginTaskGroup { Observations = 0, Rewards = 1, Ends = 2, Start = 3, Actions = 4 };
inline constexpr int kPluginTaskGroupCount = 5;

// How the Engine draws a term's parameter in Properties.
//   Number   a typed number, or a task setting times a factor
//   Numbers  `count` typed numbers (a place: 3); count 0: as many as the user types
//   Choice   one of `options`
//   Flag     on or off
//   Part     the name of one part, picked from PluginTaskCheck::parts of `part_kind`
//   Parts    several such names
//   Text     a word the user types (a name another term refers to)
enum class PluginTaskParameterKind { Number, Numbers, Choice, Flag, Part, Parts, Text };

struct PluginTaskParameter {
    std::string key;          // as the task document writes it ("body")
    std::string label;        // "Body"
    std::string description;  // what it changes, for the hover
    PluginTaskParameterKind kind = PluginTaskParameterKind::Number;
    std::string part_kind{};  // Part, Parts: which names to offer ("body"; a PluginTaskParts::kind)
    std::vector<PluginSettingOption> options{};  // Choice
    int count = 0;            // Numbers: how many (0: any)
    std::string unit{};       // Number, Numbers: shown after the value ("m/s")
    bool required = false;    // the term cannot be read without it
    std::string default_value{};  // what the term uses when it is not given, as the user would type it
};

// One kind of term ("Travel speed": the speed of a body along an axis).
struct PluginTaskTermKind {
    PluginTaskGroup group = PluginTaskGroup::Observations;
    std::string kind;         // as the task document writes it ("travel_speed")
    std::string label;        // "Travel speed"
    std::string description;  // one or two sentences, shown under the kind's name
    std::vector<PluginTaskParameter> parameters{};
};

// What the plugin's tasks are made of. Asked once, when the plugin starts.
struct PluginTaskDescription {
    std::vector<PluginTaskTermKind> kinds;
    // Numbers of the task itself, not of one term ("frame_skip": model steps
    // in one environment step). Number parameters only; they are the task
    // document's "fields".
    std::vector<PluginTaskParameter> fields{};
    // The plugin's own task files, for Save as a task file and Open a task
    // file as nodes: the extension with its dot (".task.json") and what the
    // file dialog calls them ("Task file"). Empty extension: the plugin has no
    // task files, and the Engine offers neither.
    std::string file_extension{};
    std::string file_label{};
    // The plugin panel where the user adds models (a robots library). Empty:
    // none; the Engine then shows no button for it.
    std::string models_panel_id{};
};

// A model a task can be about (a robot, a scene).
struct PluginTaskModel {
    std::string reference;  // what the task document's "model" holds
    std::string label;      // "Unitree Go1 (scene.xml)"
};

// The names a Part or Parts parameter offers, by kind ("body": every body of
// the task's model). A kind may also be names the task itself defines (the
// targets its start terms make).
struct PluginTaskParts {
    std::string kind;
    std::vector<std::string> names;
    // Where the names come from, shown under the picker ("From the model's
    // bodies."); empty: nothing is shown.
    std::string note{};
};

// What the Engine shows for one term: on its node's row and in Properties.
struct PluginTaskTermSummary {
    std::string note{};    // beside the name, muted ("Travel speed")
    std::string value{};   // at the row's right ("x 2", "12 values")
    std::string detail{};  // under the term in Properties ("A step gives 0 to 2")
};

// A task checked against its model.
struct PluginTaskCheck {
    bool fits = false;
    // fits: one line of facts ("The task fits its model."). Not fits: what is
    // wrong, in words that name the term ("Reward 'forward': the model has no
    // body 'trunk2'.").
    std::string message;
    // The term at fault, so the Engine can show it: its group
    // (PluginTaskGroup), its place in the group's list, and the parameter
    // (a PluginTaskParameter::key; "name" or "kind" when it is the term's
    // name or kind; empty: the whole term).
    // -1 and empty when the fault is not one term's (the model did not load).
    int group = -1;
    int term = -1;
    std::string key{};
    // One list per group, one summary per term in the document's order. A
    // plugin fills what it can when the task does not fit; a missing summary
    // is drawn empty.
    std::vector<std::vector<PluginTaskTermSummary>> terms{};
    // One line per group for its node ("46 values"); empty: none.
    std::vector<std::string> group_notes{};
    // The names the parameters can pick from, read from the task's model.
    std::vector<PluginTaskParts> parts{};
    // Not fits: one more line under the message, on how to put it right ("A
    // term names a joint by the name it has in the model file."); optional.
    std::string advice{};
};

class ITaskProvider {
public:
    virtual ~ITaskProvider() = default;

    // The term kinds, the task's own numbers and the task file type.
    virtual PluginTaskDescription DescribeTasks() = 0;

    // The models the user can pick now. Asked whenever the Engine draws the
    // picker's list, so a model added in the plugin's panel appears.
    virtual std::vector<PluginTaskModel> GetTaskModels() = 0;

    // Checks a task document against its model and describes its terms. The
    // Engine calls it when the task changes, not every frame, but a plugin
    // should still keep the last model it loaded.
    virtual PluginTaskCheck CheckTask(const std::string& task) = 0;

    // Writes the task as one of the plugin's task files. False with error.
    virtual bool WriteTaskFile(const std::string& task, const std::string& path, std::string& error) = 0;

    // Reads one of the plugin's task files into a task document. False with
    // error (not a task file, or a term the graph cannot hold).
    virtual bool ReadTaskFile(const std::string& path, std::string& task, std::string& error) = 0;
};

}  // namespace cyxwiz::plugin
