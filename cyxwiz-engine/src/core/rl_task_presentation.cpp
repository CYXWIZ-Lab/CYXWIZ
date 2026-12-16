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

std::string Lower(std::string text) {
    for (char& c : text) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return text;
}

// The word a new term is named after: the kind's own, or of a Python kind its class's name
// ("py:project.hopper.terms/TargetHeight" -> "target_height")
std::string KindWord(const std::string& kind) {
    if (!rl::IsEngineTermKind(kind)) return kind;
    const std::string name = kind.substr(kind.rfind('/') + 1);
    std::string word;
    for (size_t i = 0; i < name.size(); ++i) {
        const bool upper = name[i] >= 'A' && name[i] <= 'Z';
        if (upper && i > 0 && !(name[i - 1] >= 'A' && name[i - 1] <= 'Z') && word.back() != '_') word += '_';
        word += static_cast<char>(std::tolower(static_cast<unsigned char>(name[i])));
    }
    return word;
}

// "max_speed" -> "Max speed"
std::string Words(std::string name) {
    std::replace(name.begin(), name.end(), '_', ' ');
    if (!name.empty()) name[0] = static_cast<char>(std::toupper(static_cast<unsigned char>(name[0])));
    return name;
}

const rl::EngineTermKind* FindEngineKind(const std::vector<rl::EngineTermKind>& kinds, const std::string& id) {
    for (const auto& kind : kinds)
        if (kind.id == id) return &kind;
    return nullptr;
}

PluginTaskParameter EngineParameter(const rl::EngineTermParameter& p) {
    using Kind = rl::EngineTermParameter::Kind;
    PluginTaskParameter parameter;
    parameter.key = p.name;
    parameter.label = Words(p.name);
    parameter.description = p.description;
    parameter.default_value = p.default_value;
    switch (p.kind) {
        case Kind::Number:
        case Kind::Integer: parameter.kind = PluginTaskParameterKind::Number; break;
        case Kind::Flag: parameter.kind = PluginTaskParameterKind::Flag; break;
        case Kind::Text: parameter.kind = PluginTaskParameterKind::Text; break;
        case Kind::Choice:
            parameter.kind = PluginTaskParameterKind::Choice;
            for (const auto& choice : p.choices) parameter.options.push_back({choice, choice});
            break;
        case Kind::Quantity:
            parameter.kind = PluginTaskParameterKind::Part;
            parameter.part_kind = kQuantityParts;
            parameter.count = p.size;
            parameter.required = p.default_value.empty();
            break;
    }
    return parameter;
}

std::string Numbers(int count) { return std::to_string(count) + (count == 1 ? " number" : " numbers"); }

// A name the Engine gave from the kind: the kind's word, or that with _2, _3 ...
bool NamedAfter(const std::string& name, const std::string& kind) {
    if (name == kind) return true;
    if (name.size() <= kind.size() + 1 || name.compare(0, kind.size(), kind) != 0 || name[kind.size()] != '_') return false;
    return std::all_of(name.begin() + static_cast<std::ptrdiff_t>(kind.size()) + 1, name.end(),
                       [](char c) { return c >= '0' && c <= '9'; });
}

}  // namespace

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

void AddEngineKinds(PluginTaskDescription& description, const std::vector<rl::EngineTermKind>& kinds) {
    for (const auto& kind : kinds) {
        PluginTaskTermKind shown;
        shown.group = static_cast<plugin::PluginTaskGroup>(kind.group);
        shown.kind = kind.id;
        shown.label = kind.label;
        shown.description = kind.description;
        if (!shown.description.empty() && shown.description.back() != '.') shown.description += '.';
        shown.description += (shown.description.empty() ? "" : " ") + std::string("From the Python bundle ") + kind.provider + " " +
                             kind.version + ".";
        for (const auto& p : kind.parameters) shown.parameters.push_back(EngineParameter(p));
        if (kind.group != static_cast<int>(plugin::PluginTaskGroup::Rewards)) {
            description.kinds.push_back(std::move(shown));
            continue;
        }
        PluginTaskParameter weight;
        weight.key = rl::kTermWeight;
        weight.label = "Weight";
        weight.description = "What each copy's number is multiplied by before it is added to the reward";
        weight.default_value = "1";
        shown.parameters.push_back(std::move(weight));
        description.kinds.push_back(std::move(shown));
    }
}

PluginTaskCheck WholeTaskCheck(const rl::TaskDocument& whole, const rl::SplitTask& split, PluginTaskCheck check,
                               const std::vector<rl::EngineTermKind>& kinds,
                               const std::vector<plugin::PluginEnvironmentQuantity>* quantities) {
    if (split.engine_term_count == 0) return check;
    if (check.fits && !check.message.empty())
        check.message += " With " + Count(static_cast<size_t>(split.engine_term_count), "Python term", "Python terms") + ".";
    check.terms.resize(std::max<size_t>(check.terms.size(), rl::kTaskGroupCount));
    for (int g = 0; g < rl::kTaskGroupCount; ++g) {
        const auto at = static_cast<size_t>(g);
        const auto& terms = whole.groups[at];
        const auto& places = split.places[at];
        if (places.size() == terms.size()) continue;  // none of the Engine's here
        std::vector<plugin::PluginTaskTermSummary> rows(terms.size());
        if (check.terms[at].size() == places.size())
            for (size_t i = 0; i < places.size(); ++i) rows[static_cast<size_t>(places[i])] = check.terms[at][i];
        for (size_t t = 0; t < terms.size(); ++t) {
            if (!rl::IsEngineTermKind(terms[t].kind)) continue;
            const rl::EngineTermKind* kind = FindEngineKind(kinds, terms[t].kind);
            const std::string label = kind ? kind->label : terms[t].kind.substr(terms[t].kind.rfind('/') + 1);
            rows[t].note = label + " \xC2\xB7 Python";
            if (g == static_cast<int>(plugin::PluginTaskGroup::Ends)) {
                rows[t].detail = "Ends the episode of a copy for which " + label + " gives 1";
                continue;
            }
            if (g == static_cast<int>(plugin::PluginTaskGroup::Observations)) {
                if (kind) rows[t].value = std::to_string(kind->size);
                if (kind) rows[t].detail = Count(static_cast<size_t>(kind->size), "number", "numbers") + " per copy, after the plugin's own observation";
                continue;
            }
            double weight = 1.0;
            const rl::TaskValue* given = terms[t].Find(rl::kTermWeight);
            if (given) rl::ResolveTaskNumber(*given, whole.settings, weight);
            rows[t].value = "\xC3\x97 " + NumberText(weight);
            rows[t].detail = "A step gives " + NumberText(weight) + " \xC3\x97 what " + label + " gives for the copy";
        }
        check.terms[at] = std::move(rows);
        if (check.group == g && check.term >= 0 && static_cast<size_t>(check.term) < places.size())
            check.term = places[static_cast<size_t>(check.term)];
        // The plugin counted its own terms only: an observation's numbers are counted again, with the
        // Engine's, once every term's are known
        if (at >= check.group_notes.size()) continue;
        check.group_notes[at].clear();
        if (g != static_cast<int>(plugin::PluginTaskGroup::Observations)) continue;
        size_t values = 0;
        bool known = true;
        for (const auto& row : check.terms[at]) {
            size_t count = 0;
            const char* const end = row.value.data() + row.value.size();
            const auto read = std::from_chars(row.value.data(), end, count);
            known = known && read.ec == std::errc{} && read.ptr == end;
            values += count;
        }
        if (known) check.group_notes[at] = Count(values, "value", "values");
    }
    if (quantities) {
        plugin::PluginTaskParts parts;
        parts.kind = kQuantityParts;
        for (const auto& q : *quantities) parts.names.push_back(q.name);
        check.parts.push_back(std::move(parts));
    }
    return check;
}

std::vector<QuantityChoice> QuantityChoices(const std::vector<plugin::PluginEnvironmentQuantity>& quantities, int size,
                                            const std::string& search) {
    const std::string wanted = Lower(Trimmed(search));
    std::vector<QuantityChoice> choices;
    for (const auto& q : quantities) {
        if (!wanted.empty() && Lower(q.name).find(wanted) == std::string::npos &&
            Lower(q.label).find(wanted) == std::string::npos && Lower(q.group).find(wanted) == std::string::npos)
            continue;
        QuantityChoice choice;
        choice.group = q.group.empty() ? std::string("Other") : q.group;
        choice.name = q.name;
        choice.facts = std::to_string(q.size) + (q.unit.empty() ? "" : " \xC2\xB7 " + q.unit);
        choice.hover = q.label + (q.label.empty() || q.description.empty() ? "" : "\n") + q.description;
        choice.fits = size <= 0 || q.size == size;
        choices.push_back(std::move(choice));
    }
    // A group is listed once, where its first quantity is
    std::vector<std::string> order;
    for (const auto& choice : choices)
        if (std::find(order.begin(), order.end(), choice.group) == order.end()) order.push_back(choice.group);
    std::stable_sort(choices.begin(), choices.end(), [&order](const QuantityChoice& a, const QuantityChoice& b) {
        return std::find(order.begin(), order.end(), a.group) < std::find(order.begin(), order.end(), b.group);
    });
    return choices;
}

TermCode BuildTermCode(const std::string& kind, const std::vector<rl::EngineTermKind>& kinds) {
    TermCode code;
    if (!rl::IsEngineTermKind(kind)) return code;
    code.shown = true;
    const rl::EngineTermKind* found = FindEngineKind(kinds, kind);
    if (!found) {
        const std::string rest = kind.substr(std::string(rl::kPythonTermPrefix).size());
        code.line = "The Python bundle " + rest.substr(0, rest.rfind('/')) +
                    " is not on this PC, or no longer has this term. Put it in the project's nodes folder, or pick another kind.";
        return code;
    }
    code.provider = found->provider;
    code.can_view = true;
    code.ok = found->approved;
    code.can_approve = !found->approved;
    if (found->approved) code.line = "Its code is approved on this PC.";
    else if (found->changed)
        code.line = "The code of Python bundle " + found->provider +
                    " changed since you approved it. The new code runs only after you approve it.";
    else
        code.line = "The code of Python bundle " + found->provider + " is not approved yet. It runs only after you approve it.";
    return code;
}

std::string FieldNote(const FieldRow& row) {
    std::string note;
    for (const std::string* more : {&row.now, &row.description, &row.parts_note}) {
        if (more->empty()) continue;
        if (!note.empty()) note += note.back() == '.' ? " " : ". ";
        note += *more;
    }
    return note;
}

std::string LeftOutOfTaskFile(int count) {
    if (count <= 0) return {};
    return count == 1 ? "Its Python term is not in the file: a task file holds the plugin's own terms."
                      : "Its " + std::to_string(count) +
                            " Python terms are not in the file: a task file holds the plugin's own terms.";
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
                           : rl::IsEngineTermKind(term.kind)
                               ? "No Python bundle on this PC has a term of this kind."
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
        row.quantity = parameter.part_kind == kQuantityParts;
        if (const rl::TaskValue* value = term.Find(parameter.key)) row.value = *value;
        row.now = NowText(row.value, document.settings, parameter.unit);
        row.at_fault = at_fault && check->key == parameter.key;
        if (parameter.kind == PluginTaskParameterKind::Part || parameter.kind == PluginTaskParameterKind::Parts) {
            const plugin::PluginTaskParts* offered = nullptr;
            if (check)
                for (const auto& parts : check->parts)
                    if (parts.kind == parameter.part_kind) offered = &parts;
            if (parameter.part_kind == kQuantityParts) {
                row.parts = offered ? offered->names : std::vector<std::string>{};
                row.parts_note = !offered ? "Nothing to pick from yet: the plugin's own terms must fit the model first."
                                 : parameter.count > 0 ? "From the environment's quantities: " + Numbers(parameter.count) + "."
                                                       : std::string("From the environment's quantities.");
            } else if (!offered) {
                row.parts_note = "Nothing to pick from yet: the names come from the task's model.";
            } else {
                row.parts = offered->names;
                row.parts_note = offered->note;
                if (offered->names.empty()) row.parts_note += row.parts_note.empty() ? "There are none." : " There are none.";
            }
        }
        editor.fields.push_back(std::move(row));
    }
    if (rl::IsEngineTermKind(term.kind))
        for (const auto& [key, value] : term.params)
            if (std::none_of(editor.fields.begin(), editor.fields.end(), [&key](const FieldRow& row) { return row.key == key; }))
                editor.leftover.push_back(key);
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
    term.name = rl::UniqueTaskTermName(terms, KindWord(kind.kind));
    return term;
}

void SetKind(rl::TaskTerm& term, const PluginTaskTermKind& kind, const std::vector<rl::TaskTerm>& terms) {
    if (term.kind == kind.kind) return;
    rl::TaskValues kept;
    for (const auto& [key, value] : term.params)
        for (const auto& parameter : kind.parameters)
            if (parameter.key == key && Fits(value, parameter.kind)) kept.emplace_back(key, value);
    if (NamedAfter(term.name, KindWord(term.kind))) {
        std::vector<rl::TaskTerm> others;
        for (const auto& other : terms)
            if (&other != &term) others.push_back(other);
        term.name = rl::UniqueTaskTermName(others, KindWord(kind.kind));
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
