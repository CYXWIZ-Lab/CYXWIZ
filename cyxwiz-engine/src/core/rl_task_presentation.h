#pragma once

// What the task nodes show: the rows on a task node, a term's fields in
// Properties, the Environment node's task section, and the edits behind
// them. The Engine does not know what a term means: the kinds and their
// parameters come from the plugin's description (ITaskProvider), the notes
// and the names to pick from come from its check of the task. Pure data in
// and out (no ImGui), so the canvas, Properties and the tests agree.

#include "rl/engine_terms.h"
#include "rl/task_document.h"
#include "../plugin/interfaces/i_task_provider.h"

#include <string>
#include <vector>

namespace cyxwiz::rl_task {

using rl::NumberText;
// What the user typed as a number; false when it is not one (or not finite)
bool ReadNumber(const std::string& text, double& value);

// ---- What the plugin's tasks are made of

const plugin::PluginTaskTermKind* FindKind(const plugin::PluginTaskDescription& description, int group,
                                           const std::string& kind);
std::vector<const plugin::PluginTaskTermKind*> KindsOf(const plugin::PluginTaskDescription& description, int group);

// ---- The Engine's own terms (Python bundles) among the plugin's

// The part_kind of a term's setting that names one of the environment's quantities; its
// PluginTaskParameter::count is how many numbers per copy the term needs (0: any)
inline constexpr const char* kQuantityParts = "cyxwiz.quantity";
// The Engine's kinds after the plugin's: each with its settings and the weight every reward has
void AddEngineKinds(plugin::PluginTaskDescription& description, const std::vector<rl::EngineTermKind>& kinds);
// The plugin's check of its part of the task (rl::SplitTaskDocument), as a check of the whole task:
// each summary and the fault at its term's place in the whole, the Engine's terms with their own
// words, and the environment's quantities to pick from (null: they are not known yet)
plugin::PluginTaskCheck WholeTaskCheck(const rl::TaskDocument& whole, const rl::SplitTask& split,
                                       plugin::PluginTaskCheck check, const std::vector<rl::EngineTermKind>& kinds,
                                       const std::vector<plugin::PluginEnvironmentQuantity>* quantities);

// One quantity in the picker's list
struct QuantityChoice {
    std::string group;  // the heading it is under ("Bodies"); the environment's order
    std::string name;
    std::string facts;  // "3 \xC2\xB7 m"
    std::string hover;  // its label and description
    bool fits = true;   // it has as many numbers as the term needs
};
// The quantities whose name, label or group holds `search` (its letters' case does not matter)
std::vector<QuantityChoice> QuantityChoices(const std::vector<plugin::PluginEnvironmentQuantity>& quantities, int size,
                                            const std::string& search);

// The line of a Python term's code in Properties, and what it offers
struct TermCode {
    bool shown = false;       // the term is the Engine's
    bool ok = false;          // its code runs
    std::string line;         // "Its code is approved on this PC."
    bool can_approve = false;
    bool can_view = false;
    std::string provider;     // the bundle's id
};
TermCode BuildTermCode(const std::string& kind, const std::vector<rl::EngineTermKind>& kinds);
// What a task file that was saved without `count` Python terms says after "Saved as ..."; empty for none
std::string LeftOutOfTaskFile(int count);

// ---- A task node on the canvas

struct NodeRow {
    std::string name;   // the term's name
    std::string note;   // muted, beside it ("Travel speed of trunk along x")
    std::string value;  // at the right ("× 2", "12")
    bool at_fault = false;  // the check names this term
};

struct NodeBody {
    std::string line;  // under the title ("4 terms", "46 values")
    std::vector<NodeRow> rows;
};

// `description` and `check` may be null (no plugin behind the node yet, or
// not checked): the rows then say each term's kind by its own word.
NodeBody BuildNodeBody(int group, const std::vector<rl::TaskTerm>& terms,
                       const plugin::PluginTaskDescription* description, const plugin::PluginTaskCheck* check);

// ---- A term in Properties

struct FieldRow {
    std::string key;
    std::string label;
    std::string description;
    std::string unit;
    plugin::PluginTaskParameterKind kind = plugin::PluginTaskParameterKind::Number;
    bool required = false;
    rl::TaskValue value;         // None: the user gave none
    std::string default_text;    // what the term uses then, shown dim
    std::vector<plugin::PluginSettingOption> options;  // Choice
    std::vector<std::string> parts;  // Part, Parts: the names to pick from
    std::string parts_note;      // under the picker ("From the model's bodies.", or why there are none)
    int count = 0;               // Numbers: how many (0: any); a quantity: how many it must have
    bool quantity = false;       // Part: the name of one of the environment's quantities
    std::string now;             // a setting times a factor: what it comes to ("1 m/s now.")
    bool at_fault = false;       // the check names this parameter
};

// The muted line under a field: what the value comes to now, what it is, and where its names come from
std::string FieldNote(const FieldRow& row);

struct TermEditor {
    bool found = false;          // the group has a term at that place
    std::string heading;         // "TERM 1 OF 4"
    std::string name;
    std::string kind;
    std::string kind_label;      // the kind's own word when the plugin does not list it
    std::string kind_description;
    bool kind_known = false;
    std::vector<FieldRow> fields;
    std::vector<std::string> leftover;  // settings the term has and its Python kind no longer takes
    std::string detail;          // "A step gives 0 to 2"
    std::string problem;         // what the check says about this term; empty: nothing
};

TermEditor BuildTermEditor(const plugin::PluginTaskDescription& description, const plugin::PluginTaskCheck* check,
                           const rl::TaskDocument& document, int group, int index);

// What a group's Properties says above its terms
std::string GroupIntro(int group);

// ---- Edits of a group's terms

// A new term of `kind`, named after the kind (made unique in `terms`)
rl::TaskTerm NewTerm(const plugin::PluginTaskTermKind& kind, const std::vector<rl::TaskTerm>& terms);
// The term becomes another kind: what the new kind also takes, in the same
// form, is kept; a name that was the old kind's follows the new one
void SetKind(rl::TaskTerm& term, const plugin::PluginTaskTermKind& kind, const std::vector<rl::TaskTerm>& terms);
// The term's name as typed, made unique in its group; empty text keeps the name
bool Rename(std::vector<rl::TaskTerm>& terms, int index, const std::string& typed);
bool Move(std::vector<rl::TaskTerm>& terms, int index, int by);
bool Remove(std::vector<rl::TaskTerm>& terms, int index);
// A parameter set, or forgotten when the value is None (the term then uses its default)
bool SetValue(rl::TaskTerm& term, const std::string& key, const rl::TaskValue& value);

// ---- The Environment node's task section

struct ModelChoice {
    std::string reference;
    std::string label;
};
// The plugin's models by label; a picked model the plugin does not list is
// first, as "<reference> · not on this PC"
std::vector<ModelChoice> ModelChoices(const std::vector<plugin::PluginTaskModel>& models, const std::string& current);

struct TaskStatus {
    bool fits = false;
    std::string message;  // the plugin's line, or the Engine's own reason
    std::string advice;   // not fits: what follows from it
    int group = -1;       // the term to show; -1: none
    int term = -1;
};
// `engine_problem`: what the Engine saw before asking the plugin (empty:
// nothing); `check` null: the plugin was not asked or failed (`plugin_error`).
TaskStatus BuildTaskStatus(const std::string& engine_problem, int engine_group, int engine_term,
                           const plugin::PluginTaskCheck* check, const std::string& plugin_error);

// One of the task's own numbers (a field of the plugin's description)
struct NumberRow {
    std::string key;
    std::string label;
    std::string description;
    std::string unit;
    rl::TaskValue value;       // None: not given
    std::string default_text;
    std::string now;           // a setting times a factor: what it comes to
};
std::vector<NumberRow> FieldRows(const plugin::PluginTaskDescription& description, const rl::TaskDocument& document);

// A new task setting from its label: a key made of the label's letters and
// digits ("Top speed" -> "top_speed"), unique among the settings
rl::TaskSetting NewSetting(const std::vector<rl::TaskSetting>& settings, const std::string& label);
// How many values of the task take this setting (terms and the task's own numbers)
int SettingUses(const rl::TaskDocument& document, const std::string& key);
// The setting's value as typed, kept inside its bounds and whole when it must be
bool SetSettingValue(rl::TaskSetting& setting, double value);

}  // namespace cyxwiz::rl_task
