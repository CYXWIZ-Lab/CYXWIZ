#include "rl_task_presentation.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <cstdlib>
#include <cstdio>
#include <cmath>

namespace cyxwiz::rl_task {

namespace {

using plugin::PluginTaskCheck;
using plugin::PluginTaskDescription;
using plugin::PluginTaskParameter;
using plugin::PluginTaskParameterKind;
using plugin::PluginTaskTermKind;

std::string Trimmed(const std::string& text) {
    const size_t first = text.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return {};
    return text.substr(first, text.find_last_not_of(" \t\r\n") - first + 1);
}

std::string Count(size_t n, const char* one, const char* many) {
    return std::to_string(n) + " " + (n == 1 ? one : many);
}

// The check's summaries of a group, when they are of the terms as they are now
const std::vector<plugin::PluginTaskTermSummary>* Summaries(const PluginTaskCheck* check, int group, size_t terms) {
    if (!check || group < 0 || static_cast<size_t>(group) >= check->terms.size()) return nullptr;
    const auto& rows = check->terms[static_cast<size_t>(group)];
    return rows.size() == terms ? &rows : nullptr;
}

bool AtFault(const PluginTaskCheck* check, int group, int term) {
    return check && !check->fits && check->group == group && check->term == term;
}

// What a setting times a factor comes to ("1 m/s now.")
std::string NowText(const rl::TaskValue& value, const std::vector<rl::TaskSetting>& settings, const std::string& unit) {
    if (value.kind != rl::TaskValue::Kind::Setting) return {};
    double now = 0.0;
    if (!rl::ResolveTaskNumber(value, settings, now)) return "The task has no setting '" + value.text + "'.";
    // To twelve digits: 0.1 times 3 is "0.3", not the sum's last bits
    char rounded[40];
    std::snprintf(rounded, sizeof(rounded), "%.12g", now);
    return NumberText(std::strtod(rounded, nullptr)) + (unit.empty() ? "" : " " + unit) + " now.";
}

// The value's form is the one the parameter takes
bool Fits(const rl::TaskValue& value, PluginTaskParameterKind kind) {
    using Kind = rl::TaskValue::Kind;
    switch (kind) {
        case PluginTaskParameterKind::Number: return value.kind == Kind::Number || value.kind == Kind::Setting;
        case PluginTaskParameterKind::Numbers: return value.kind == Kind::Numbers;
        case PluginTaskParameterKind::Choice:
        case PluginTaskParameterKind::Part:
        case PluginTaskParameterKind::Text: return value.kind == Kind::Text;
        case PluginTaskParameterKind::Flag: return value.kind == Kind::Flag;
        case PluginTaskParameterKind::Parts: return value.kind == Kind::Texts;
    }
    return false;
}

std::vector<rl::TaskTerm> Others(const std::vector<rl::TaskTerm>& terms, int index) {
    std::vector<rl::TaskTerm> others;
    for (size_t i = 0; i < terms.size(); ++i)
        if (static_cast<int>(i) != index) others.push_back(terms[i]);
    return others;
}

// A name the Engine gave from the kind: the kind's word, or that with _2, _3 ...
bool NamedAfter(const std::string& name, const std::string& kind) {
    if (name == kind) return true;
    if (name.size() <= kind.size() + 1 || name.compare(0, kind.size(), kind) != 0 || name[kind.size()] != '_') return false;
    return std::all_of(name.begin() + static_cast<std::ptrdiff_t>(kind.size()) + 1, name.end(),
                       [](char c) { return c >= '0' && c <= '9'; });
}

}  // namespace

std::string NumberText(double value) {
    if (!std::isfinite(value)) return {};
    if (value == 0.0) return "0";  // not "-0"
    // Plain digits where a person would write them so ("100000", "0.0001", never "1e+05"); the
    // shortest text that reads back as the same number either way
    const double size = std::fabs(value);
    const bool plain = size >= 1e-6 && size < 1e15;
    char buffer[64];
    const auto written = std::to_chars(buffer, buffer + sizeof(buffer), value,
                                       plain ? std::chars_format::fixed : std::chars_format::scientific);
    return written.ec == std::errc() ? std::string(buffer, written.ptr) : std::string();
}

bool ReadNumber(const std::string& text, double& value) {
    std::string typed = Trimmed(text);
    if (!typed.empty() && typed[0] == '+') typed.erase(0, 1);
    if (typed.empty()) return false;
    // strtod, not from_chars: Apple's libc++ only has floating from_chars from macOS 26.
    // Reject what from_chars would: leading space, a second sign, hex.
    if (std::isspace(static_cast<unsigned char>(typed[0])) || typed[0] == '+' ||
        typed.find_first_of("xX") != std::string::npos)
        return false;
    char* end = nullptr;
    errno = 0;
    const double read = std::strtod(typed.c_str(), &end);
    if (end != typed.c_str() + typed.size() || errno == ERANGE || !std::isfinite(read)) return false;
    value = read;
    return true;
}

const PluginTaskTermKind* FindKind(const PluginTaskDescription& description, int group, const std::string& kind) {
    for (const auto& k : description.kinds)
        if (static_cast<int>(k.group) == group && k.kind == kind) return &k;
    return nullptr;
}

std::vector<const PluginTaskTermKind*> KindsOf(const PluginTaskDescription& description, int group) {
    std::vector<const PluginTaskTermKind*> kinds;
    for (const auto& k : description.kinds)
        if (static_cast<int>(k.group) == group) kinds.push_back(&k);
    return kinds;
}

NodeBody BuildNodeBody(int group, const std::vector<rl::TaskTerm>& terms, const PluginTaskDescription* description,
                       const PluginTaskCheck* check) {
    NodeBody body;
    const auto* summaries = Summaries(check, group, terms.size());
    const bool noted = check && group >= 0 && static_cast<size_t>(group) < check->group_notes.size() &&
                       !check->group_notes[static_cast<size_t>(group)].empty() && summaries;
    body.line = noted ? check->group_notes[static_cast<size_t>(group)]
                      : terms.empty() ? std::string("No terms yet") : Count(terms.size(), "term", "terms");
    for (size_t i = 0; i < terms.size(); ++i) {
        NodeRow row;
        row.name = terms[i].name;
        if (summaries) {
            row.note = (*summaries)[i].note;
            row.value = (*summaries)[i].value;
        }
        if (row.note.empty()) {
            const PluginTaskTermKind* kind = description ? FindKind(*description, group, terms[i].kind) : nullptr;
            row.note = kind ? kind->label : terms[i].kind;
        }
        row.at_fault = AtFault(check, group, static_cast<int>(i));
        body.rows.push_back(std::move(row));
    }
    return body;
}

TermEditor BuildTermEditor(const PluginTaskDescription& description, const PluginTaskCheck* check,
                           const rl::TaskDocument& document, int group, int index) {
    TermEditor editor;
    if (group < 0 || group >= rl::kTaskGroupCount) return editor;
    const auto& terms = document.groups[static_cast<size_t>(group)];
    if (index < 0 || static_cast<size_t>(index) >= terms.size()) return editor;
    const rl::TaskTerm& term = terms[static_cast<size_t>(index)];
    editor.found = true;
    editor.heading = "TERM " + std::to_string(index + 1) + " OF " + std::to_string(terms.size());
    editor.name = term.name;
    editor.kind = term.kind;
    const PluginTaskTermKind* kind = FindKind(description, group, term.kind);
    editor.kind_known = kind != nullptr;
    editor.kind_label = kind ? kind->label : term.kind;
    editor.kind_description = kind ? kind->description
                                   : "The plugin behind this task has no term of this kind: pick another kind.";
    const bool at_fault = AtFault(check, group, index);
    if (at_fault) editor.problem = check->message;
    if (const auto* summaries = Summaries(check, group, terms.size())) editor.detail = (*summaries)[static_cast<size_t>(index)].detail;
    if (!kind) return editor;
    for (const PluginTaskParameter& parameter : kind->parameters) {
        FieldRow row;
        row.key = parameter.key;
        row.label = parameter.label.empty() ? parameter.key : parameter.label;
        row.description = parameter.description;
        row.unit = parameter.unit;
        row.kind = parameter.kind;
        row.required = parameter.required;
        row.default_text = parameter.default_value;
        row.options = parameter.options;
        row.count = parameter.count;
        if (const rl::TaskValue* value = term.Find(parameter.key)) row.value = *value;
        row.now = NowText(row.value, document.settings, parameter.unit);
        row.at_fault = at_fault && check->key == parameter.key;
        if (parameter.kind == PluginTaskParameterKind::Part || parameter.kind == PluginTaskParameterKind::Parts) {
            const plugin::PluginTaskParts* offered = nullptr;
            if (check)
                for (const auto& parts : check->parts)
                    if (parts.kind == parameter.part_kind) offered = &parts;
            if (!offered) {
                row.parts_note = "Nothing to pick from yet: the names come from the task's model.";
            } else {
                row.parts = offered->names;
                row.parts_note = offered->note;
                if (offered->names.empty()) row.parts_note += row.parts_note.empty() ? "There are none." : " There are none.";
            }
        }
        editor.fields.push_back(std::move(row));
    }
    return editor;
}

std::string GroupIntro(int group) {
    static const char* const said[rl::kTaskGroupCount] = {
        "The policy observes the values of these terms, one after the other.",
        "A step's reward is the sum of these terms, each times its weight.",
        "The first of these terms that is true ends the episode.",
        "These terms are applied in order when an episode starts.",
        "These terms turn the policy's actions into motor commands.",
    };
    if (group < 0 || group >= rl::kTaskGroupCount) return {};
    return std::string(said[group]) + " Pick a row on the node to change it.";
}

rl::TaskTerm NewTerm(const PluginTaskTermKind& kind, const std::vector<rl::TaskTerm>& terms) {
    rl::TaskTerm term;
    term.kind = kind.kind;
    term.name = rl::UniqueTaskTermName(terms, kind.kind);
    return term;
}

void SetKind(rl::TaskTerm& term, const PluginTaskTermKind& kind, const std::vector<rl::TaskTerm>& terms) {
    if (term.kind == kind.kind) return;
    rl::TaskValues kept;
    for (const auto& [key, value] : term.params)
        for (const auto& parameter : kind.parameters)
            if (parameter.key == key && Fits(value, parameter.kind)) kept.emplace_back(key, value);
    if (NamedAfter(term.name, term.kind)) {
        std::vector<rl::TaskTerm> others;
        for (const auto& other : terms)
            if (&other != &term) others.push_back(other);
        term.name = rl::UniqueTaskTermName(others, kind.kind);
    }
    term.kind = kind.kind;
    term.params = std::move(kept);
}

bool Rename(std::vector<rl::TaskTerm>& terms, int index, const std::string& typed) {
    if (index < 0 || static_cast<size_t>(index) >= terms.size()) return false;
    const std::string wanted = Trimmed(typed);
    rl::TaskTerm& term = terms[static_cast<size_t>(index)];
    if (wanted.empty() || wanted == term.name) return false;
    std::string name = rl::UniqueTaskTermName(Others(terms, index), wanted);
    if (name == term.name) return false;  // "upright" typed on "upright_2" beside an "upright"
    term.name = std::move(name);
    return true;
}

bool Move(std::vector<rl::TaskTerm>& terms, int index, int by) {
    const int to = index + by;
    if (index < 0 || to < 0 || by == 0 || static_cast<size_t>(index) >= terms.size() ||
        static_cast<size_t>(to) >= terms.size())
        return false;
    std::swap(terms[static_cast<size_t>(index)], terms[static_cast<size_t>(to)]);
    return true;
}

bool Remove(std::vector<rl::TaskTerm>& terms, int index) {
    if (index < 0 || static_cast<size_t>(index) >= terms.size()) return false;
    terms.erase(terms.begin() + index);
    return true;
}

bool SetValue(rl::TaskTerm& term, const std::string& key, const rl::TaskValue& value) {
    const rl::TaskValue* had = term.Find(key);
    if (value.kind == rl::TaskValue::Kind::None) {
        if (!had) return false;
        term.Erase(key);
        return true;
    }
    if (had && *had == value) return false;
    term.Set(key, value);
    return true;
}

std::vector<ModelChoice> ModelChoices(const std::vector<plugin::PluginTaskModel>& models, const std::string& current) {
    std::vector<ModelChoice> choices;
    bool listed = current.empty();
    for (const auto& model : models) {
        choices.push_back({model.reference, model.label.empty() ? model.reference : model.label});
        listed = listed || model.reference == current;
    }
    std::sort(choices.begin(), choices.end(), [](const ModelChoice& a, const ModelChoice& b) { return a.label < b.label; });
    // Not in the plugin's list: said so, unless the plugin listed nothing at all (it may not have answered)
    if (!listed) choices.insert(choices.begin(), {current, models.empty() ? current : current + " \xC2\xB7 not on this PC"});
    return choices;
}

TaskStatus BuildTaskStatus(const std::string& engine_problem, int engine_group, int engine_term,
                           const PluginTaskCheck* check, const std::string& plugin_error) {
    static const char* const kStaysOff = "Training does not start until the task fits.";
    TaskStatus status;
    if (!engine_problem.empty()) {
        status.message = engine_problem;
        status.advice = kStaysOff;
        status.group = engine_group;
        status.term = engine_term;
        return status;
    }
    if (!check) {
        status.message = plugin_error.empty() ? std::string("The task could not be checked.") : plugin_error;
        status.advice = kStaysOff;
        return status;
    }
    status.fits = check->fits;
    status.message = check->message;
    if (check->fits) return status;
    status.advice = check->advice.empty() ? std::string(kStaysOff) : std::string(kStaysOff) + " " + check->advice;
    status.group = check->group;
    status.term = check->term;
    return status;
}

std::vector<NumberRow> FieldRows(const PluginTaskDescription& description, const rl::TaskDocument& document) {
    std::vector<NumberRow> rows;
    for (const PluginTaskParameter& field : description.fields) {
        NumberRow row;
        row.key = field.key;
        row.label = field.label.empty() ? field.key : field.label;
        row.description = field.description;
        row.unit = field.unit;
        row.default_text = field.default_value;
        for (const auto& [key, value] : document.fields)
            if (key == field.key) row.value = value;
        row.now = NowText(row.value, document.settings, field.unit);
        rows.push_back(std::move(row));
    }
    return rows;
}

rl::TaskSetting NewSetting(const std::vector<rl::TaskSetting>& settings, const std::string& label) {
    rl::TaskSetting setting;
    setting.label = Trimmed(label);
    std::string key;
    for (const char c : setting.label) {
        const bool letter = (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9');
        if (letter) key += c;
        else if (c >= 'A' && c <= 'Z') key += static_cast<char>(c - 'A' + 'a');
        else if (!key.empty() && key.back() != '_') key += '_';
    }
    while (!key.empty() && key.back() == '_') key.pop_back();
    if (key.empty()) key = "setting";
    const auto taken = [&settings](const std::string& candidate) {
        return std::any_of(settings.begin(), settings.end(), [&](const rl::TaskSetting& s) { return s.key == candidate; });
    };
    setting.key = key;
    for (int n = 2; taken(setting.key); ++n) setting.key = key + "_" + std::to_string(n);
    if (setting.label.empty()) setting.label = setting.key;
    return setting;
}

int SettingUses(const rl::TaskDocument& document, const std::string& key) {
    int uses = 0;
    const auto count = [&](const rl::TaskValues& values) {
        for (const auto& [name, value] : values)
            if (value.kind == rl::TaskValue::Kind::Setting && value.text == key) ++uses;
    };
    count(document.fields);
    for (const auto& group : document.groups)
        for (const auto& term : group) count(term.params);
    return uses;
}

bool SetSettingValue(rl::TaskSetting& setting, double value) {
    if (!std::isfinite(value)) return false;
    if (setting.integer) value = std::round(value);
    if (setting.has_min) value = std::max(value, setting.min);
    if (setting.has_max) value = std::min(value, setting.max);
    if (value == setting.value) return false;
    setting.value = value;
    return true;
}

}  // namespace cyxwiz::rl_task
