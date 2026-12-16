#pragma once

// A task built in the graph: the Engine's side of the task document that a
// plugin's ITaskProvider reads (plugin/interfaces/i_task_provider.h, which
// gives the document's shape). The five task nodes each keep their terms as
// text in one parameter; the Environment node keeps the model, the task's own
// numbers and its settings. Composed here into one document for the plugin,
// and read back from a document the plugin made of a task file. No device, no
// plugin, no GUI.

#include <array>
#include <string>
#include <utility>
#include <vector>

namespace cyxwiz::rl {

// The groups in the order of plugin::PluginTaskGroup
inline constexpr int kTaskGroupCount = 5;
const char* TaskGroupLabel(int group);  // "Observations", "Rewards", "Ends", "Start", "Actions"

// A parameter's value
struct TaskValue {
    enum class Kind { None, Number, Text, Flag, Numbers, Texts, Setting };
    Kind kind = Kind::None;
    double number = 0.0;  // Number; Setting: the factor the setting's value is multiplied by
    std::string text{};   // Text; Setting: the setting's key
    bool flag = false;
    std::vector<double> numbers{};
    std::vector<std::string> texts{};

    static TaskValue Number(double value);
    static TaskValue Text(std::string value);
    static TaskValue Flag(bool value);
    static TaskValue Numbers(std::vector<double> values);
    static TaskValue Texts(std::vector<std::string> values);
    static TaskValue Setting(std::string key, double times = 1.0);
    bool operator==(const TaskValue& other) const;
};

using TaskValues = std::vector<std::pair<std::string, TaskValue>>;  // in the order they were given

struct TaskTerm {
    std::string kind;  // a PluginTaskTermKind::kind of its group
    std::string name;  // the user's, unique in its group
    TaskValues params{};

    const TaskValue* Find(const std::string& key) const;
    void Set(const std::string& key, TaskValue value);  // kept in place when the key is there
    void Erase(const std::string& key);
};

// A number of the task the user can change without touching the terms
struct TaskSetting {
    std::string key;
    std::string label{};
    double value = 0.0;
    std::string unit{};
    std::string description{};
    bool has_min = false;
    double min = 0.0;
    bool has_max = false;
    double max = 0.0;
    bool integer = false;
};

// What a task says about itself (its name, its description ...): words the
// plugin gives with a task file and reads back when one is written. The
// Engine keeps them as they are and never reads a meaning into a key.
using TaskWords = std::vector<std::pair<std::string, std::string>>;

struct TaskDocument {
    std::string model{};
    TaskWords about{};
    TaskValues fields{};  // numbers of the task itself (Number or Setting)
    std::vector<TaskSetting> settings{};
    std::array<std::vector<TaskTerm>, kTaskGroupCount> groups{};
    // How many more terms of each group the Engine runs itself (rl/engine_terms.h), for the plugin to
    // know of: in the plugin's part of a split task only. Written, not read back.
    std::array<int, kTaskGroupCount> engine_terms{};
};

// One task node's terms, as its parameter keeps them (a JSON list). Empty
// text reads as no terms. False with the reason for text that is not a list
// of terms.
std::string WriteTaskTerms(const std::vector<TaskTerm>& terms);
bool ReadTaskTerms(const std::string& text, std::vector<TaskTerm>& terms, std::string& error);

// The Environment node's task settings and the task's own numbers, likewise
std::string WriteTaskSettings(const std::vector<TaskSetting>& settings);
bool ReadTaskSettings(const std::string& text, std::vector<TaskSetting>& settings, std::string& error);
std::string WriteTaskFields(const TaskValues& fields);
bool ReadTaskFields(const std::string& text, TaskValues& fields, std::string& error);
// The task's own words, likewise (no words: empty text)
std::string WriteTaskWords(const TaskWords& words);
bool ReadTaskWords(const std::string& text, TaskWords& words, std::string& error);

// The whole document, as the plugin reads it
std::string WriteTaskDocument(const TaskDocument& document);
bool ReadTaskDocument(const std::string& text, TaskDocument& document, std::string& error);

// A number as the user would type it: the shortest text that reads back as
// the same number, with a dot whatever the PC's language ("0.5", "1000", "0.00001")
std::string NumberText(double value);

// What a Number or Setting value comes to with these settings. False when it
// is neither, or names a setting that is not there.
bool ResolveTaskNumber(const TaskValue& value, const std::vector<TaskSetting>& settings, double& out);

// `wanted` when no term has that name, else the first free of wanted_2, wanted_3...
std::string UniqueTaskTermName(const std::vector<TaskTerm>& terms, const std::string& wanted);

// What the Engine can see is wrong before the plugin is asked; empty when
// nothing. Names the term at fault (group, its place in the group, the
// parameter), or -1 and empty when the fault is not one term's.
struct TaskProblem {
    std::string message{};
    int group = -1;
    int term = -1;
    std::string key{};
};
TaskProblem FindTaskProblem(const TaskDocument& document);

}  // namespace cyxwiz::rl
