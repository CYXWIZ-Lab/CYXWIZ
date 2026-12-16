#include "task_document.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <exception>
#include <set>

namespace cyxwiz::rl {

namespace {

using Json = nlohmann::ordered_json;

constexpr const char* kGroupKeys[kTaskGroupCount] = {"observations", "rewards", "ends", "start", "actions"};
constexpr const char* kGroupLabels[kTaskGroupCount] = {"Observations", "Rewards", "Ends", "Start", "Actions"};
// One term of a group, for a message ("Reward 'forward'")
constexpr const char* kGroupTerm[kTaskGroupCount] = {"Observation", "Reward", "End", "Start term", "Action term"};

// The JSON as text. Never throws: bytes that are not UTF-8 (a name typed in another encoding, a
// path a plugin gave in the PC's code page) are written as the replacement character, and the
// plugin's check then says what it cannot find.
std::string Text(const Json& json) { return json.dump(-1, ' ', false, Json::error_handler_t::replace); }

Json ValueJson(const TaskValue& value) {
    switch (value.kind) {
        case TaskValue::Kind::Number: return value.number;
        case TaskValue::Kind::Text: return value.text;
        case TaskValue::Kind::Flag: return value.flag;
        case TaskValue::Kind::Numbers: return value.numbers;
        case TaskValue::Kind::Texts: return value.texts;
        case TaskValue::Kind::Setting: return Json{{"setting", value.text}, {"times", value.number}};
        case TaskValue::Kind::None: break;
    }
    return nullptr;
}

// False for JSON that is no parameter value (a nested list, a mixed list, an object that names no setting)
bool ReadValue(const Json& json, TaskValue& value) {
    if (json.is_boolean()) {
        value = TaskValue::Flag(json.get<bool>());
    } else if (json.is_number()) {
        value = TaskValue::Number(json.get<double>());
    } else if (json.is_string()) {
        value = TaskValue::Text(json.get<std::string>());
    } else if (json.is_array()) {
        const bool numbers = !json.empty() && std::all_of(json.begin(), json.end(), [](const Json& j) { return j.is_number(); });
        const bool texts = std::all_of(json.begin(), json.end(), [](const Json& j) { return j.is_string(); });
        if (numbers) {
            value = TaskValue::Numbers(json.get<std::vector<double>>());
        } else if (texts) {
            value = TaskValue::Texts(json.get<std::vector<std::string>>());
        } else {
            return false;
        }
    } else if (json.is_object()) {
        const auto key = json.find("setting");
        if (key == json.end() || !key->is_string()) return false;
        const auto times = json.find("times");
        if (times != json.end() && !times->is_number()) return false;
        value = TaskValue::Setting(key->get<std::string>(), times == json.end() ? 1.0 : times->get<double>());
    } else {
        return false;
    }
    return true;
}

Json ValuesJson(const TaskValues& values) {
    Json out = Json::object();
    for (const auto& [key, value] : values) {
        // A parameter the user left empty is not written: an emptied list is as empty as no value
        const bool empty = value.kind == TaskValue::Kind::None ||
                           (value.kind == TaskValue::Kind::Numbers && value.numbers.empty()) ||
                           (value.kind == TaskValue::Kind::Texts && value.texts.empty());
        if (!empty) out[key] = ValueJson(value);
    }
    return out;
}

bool ReadValues(const Json& json, TaskValues& values, const std::string& where, std::string& error) {
    values.clear();
    if (json.is_null()) return true;
    if (!json.is_object()) {
        error = where + " must be a set of named values.";
        return false;
    }
    for (const auto& [key, item] : json.items()) {
        if (item.is_null()) continue;
        TaskValue value;
        if (!ReadValue(item, value)) {
            error = where + ": '" + key + "' is not a number, a word, a list of either, or a setting.";
            return false;
        }
        values.emplace_back(key, std::move(value));
    }
    return true;
}

Json TermsJson(const std::vector<TaskTerm>& terms) {
    Json out = Json::array();
    for (const auto& term : terms) out.push_back(Json{{"kind", term.kind}, {"name", term.name}, {"params", ValuesJson(term.params)}});
    return out;
}

bool ReadTermsJson(const Json& json, std::vector<TaskTerm>& terms, const std::string& where, std::string& error) {
    terms.clear();
    if (json.is_null()) return true;
    if (!json.is_array()) {
        error = where + " must be a list of terms.";
        return false;
    }
    for (size_t i = 0; i < json.size(); ++i) {
        const Json& item = json[i];
        const std::string at = where + ", term " + std::to_string(i + 1);
        if (!item.is_object() || !item.contains("kind") || !item["kind"].is_string()) {
            error = at + " has no kind.";
            return false;
        }
        TaskTerm term;
        term.kind = item["kind"].get<std::string>();
        if (item.contains("name") && item["name"].is_string()) term.name = item["name"].get<std::string>();
        if (!ReadValues(item.contains("params") ? item["params"] : Json(nullptr), term.params, at, error)) return false;
        terms.push_back(std::move(term));
    }
    return true;
}

Json SettingsJson(const std::vector<TaskSetting>& settings) {
    Json out = Json::array();
    for (const auto& setting : settings) {
        Json item = {{"key", setting.key}, {"label", setting.label}, {"value", setting.value}};
        if (!setting.unit.empty()) item["unit"] = setting.unit;
        if (!setting.description.empty()) item["description"] = setting.description;
        if (setting.has_min) item["min"] = setting.min;
        if (setting.has_max) item["max"] = setting.max;
        if (setting.integer) item["integer"] = true;
        out.push_back(std::move(item));
    }
    return out;
}

bool ReadSettingsJson(const Json& json, std::vector<TaskSetting>& settings, std::string& error) {
    settings.clear();
    if (json.is_null()) return true;
    if (!json.is_array()) {
        error = "The task settings must be a list.";
        return false;
    }
    for (size_t i = 0; i < json.size(); ++i) {
        const Json& item = json[i];
        if (!item.is_object() || !item.contains("key") || !item["key"].is_string() || !item.contains("value") ||
            !item["value"].is_number()) {
            error = "Task setting " + std::to_string(i + 1) + " needs a key and a number.";
            return false;
        }
        TaskSetting setting;
        setting.key = item["key"].get<std::string>();
        setting.value = item["value"].get<double>();
        const auto text = [&](const char* key, std::string& out) {
            if (item.contains(key) && item[key].is_string()) out = item[key].get<std::string>();
        };
        text("label", setting.label);
        text("unit", setting.unit);
        text("description", setting.description);
        if (item.contains("min") && item["min"].is_number()) {
            setting.has_min = true;
            setting.min = item["min"].get<double>();
        }
        if (item.contains("max") && item["max"].is_number()) {
            setting.has_max = true;
            setting.max = item["max"].get<double>();
        }
        if (item.contains("integer") && item["integer"].is_boolean()) setting.integer = item["integer"].get<bool>();
        settings.push_back(std::move(setting));
    }
    return true;
}

// The text parsed; false with the reason when it is not JSON
bool Parse(const std::string& text, Json& json, const std::string& what, std::string& error) {
    try {
        json = Json::parse(text);
        return true;
    } catch (const std::exception&) {
        error = what + " cannot be read: the text is damaged.";
        return false;
    }
}

}  // namespace

const char* TaskGroupLabel(int group) { return group >= 0 && group < kTaskGroupCount ? kGroupLabels[group] : ""; }

TaskValue TaskValue::Number(double value) {
    TaskValue v;
    v.kind = Kind::Number;
    v.number = value;
    return v;
}
TaskValue TaskValue::Text(std::string value) {
    TaskValue v;
    v.kind = Kind::Text;
    v.text = std::move(value);
    return v;
}
TaskValue TaskValue::Flag(bool value) {
    TaskValue v;
    v.kind = Kind::Flag;
    v.flag = value;
    return v;
}
TaskValue TaskValue::Numbers(std::vector<double> values) {
    TaskValue v;
    v.kind = Kind::Numbers;
    v.numbers = std::move(values);
    return v;
}
TaskValue TaskValue::Texts(std::vector<std::string> values) {
    TaskValue v;
    v.kind = Kind::Texts;
    v.texts = std::move(values);
    return v;
}
TaskValue TaskValue::Setting(std::string key, double times) {
    TaskValue v;
    v.kind = Kind::Setting;
    v.text = std::move(key);
    v.number = times;
    return v;
}
bool TaskValue::operator==(const TaskValue& other) const {
    return kind == other.kind && number == other.number && text == other.text && flag == other.flag &&
           numbers == other.numbers && texts == other.texts;
}

const TaskValue* TaskTerm::Find(const std::string& key) const {
    for (const auto& [k, value] : params)
        if (k == key) return &value;
    return nullptr;
}
void TaskTerm::Set(const std::string& key, TaskValue value) {
    for (auto& [k, v] : params) {
        if (k != key) continue;
        v = std::move(value);
        return;
    }
    params.emplace_back(key, std::move(value));
}
void TaskTerm::Erase(const std::string& key) {
    params.erase(std::remove_if(params.begin(), params.end(), [&](const auto& p) { return p.first == key; }), params.end());
}

std::string WriteTaskTerms(const std::vector<TaskTerm>& terms) { return Text(TermsJson(terms)); }

bool ReadTaskTerms(const std::string& text, std::vector<TaskTerm>& terms, std::string& error) {
    terms.clear();
    if (text.empty()) return true;
    Json json;
    return Parse(text, json, "The node's terms", error) && ReadTermsJson(json, terms, "The node's terms", error);
}

std::string WriteTaskSettings(const std::vector<TaskSetting>& settings) { return Text(SettingsJson(settings)); }

bool ReadTaskSettings(const std::string& text, std::vector<TaskSetting>& settings, std::string& error) {
    settings.clear();
    if (text.empty()) return true;
    Json json;
    return Parse(text, json, "The task settings", error) && ReadSettingsJson(json, settings, error);
}

std::string WriteTaskFields(const TaskValues& fields) { return Text(ValuesJson(fields)); }

bool ReadTaskFields(const std::string& text, TaskValues& fields, std::string& error) {
    fields.clear();
    if (text.empty()) return true;
    Json json;
    return Parse(text, json, "The task's numbers", error) && ReadValues(json, fields, "The task's numbers", error);
}

namespace {

Json WordsJson(const TaskWords& words) {
    Json out = Json::object();
    for (const auto& [key, text] : words) out[key] = text;
    return out;
}

// Of a task's words, only text is kept
void ReadWordsJson(const Json& json, TaskWords& words) {
    words.clear();
    if (!json.is_object()) return;
    for (const auto& [key, text] : json.items())
        if (text.is_string()) words.emplace_back(key, text.get<std::string>());
}

}  // namespace

std::string WriteTaskWords(const TaskWords& words) { return words.empty() ? std::string() : Text(WordsJson(words)); }

bool ReadTaskWords(const std::string& text, TaskWords& words, std::string& error) {
    words.clear();
    if (text.empty()) return true;
    Json json;
    if (!Parse(text, json, "What the task says about itself", error)) return false;
    ReadWordsJson(json, words);
    return true;
}

std::string WriteTaskDocument(const TaskDocument& document) {
    Json out = {{"format", 1},
                {"model", document.model},
                {"fields", ValuesJson(document.fields)},
                {"settings", SettingsJson(document.settings)}};
    if (!document.about.empty()) out["about"] = WordsJson(document.about);
    for (int g = 0; g < kTaskGroupCount; ++g) {
        out[kGroupKeys[g]] = TermsJson(document.groups[static_cast<size_t>(g)]);
        const int more = document.engine_terms[static_cast<size_t>(g)];
        if (more > 0) out["engine_terms"][kGroupKeys[g]] = more;
    }
    return Text(out);
}

bool ReadTaskDocument(const std::string& text, TaskDocument& document, std::string& error) {
    document = {};
    Json json;
    if (!Parse(text, json, "The task", error)) return false;
    if (!json.is_object()) {
        error = "The task cannot be read: it is not a task document.";
        return false;
    }
    if (json.contains("format") && json["format"] != 1) {
        error = "The task was written in a newer format than this Engine reads.";
        return false;
    }
    if (json.contains("model") && json["model"].is_string()) document.model = json["model"].get<std::string>();
    if (json.contains("about")) ReadWordsJson(json["about"], document.about);
    if (!ReadValues(json.contains("fields") ? json["fields"] : Json(nullptr), document.fields, "The task's numbers", error))
        return false;
    if (!ReadSettingsJson(json.contains("settings") ? json["settings"] : Json(nullptr), document.settings, error)) return false;
    for (int g = 0; g < kTaskGroupCount; ++g) {
        const char* key = kGroupKeys[g];
        if (!ReadTermsJson(json.contains(key) ? json[key] : Json(nullptr), document.groups[static_cast<size_t>(g)],
                           kGroupLabels[g], error))
            return false;
    }
    return true;
}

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

bool ResolveTaskNumber(const TaskValue& value, const std::vector<TaskSetting>& settings, double& out) {
    if (value.kind == TaskValue::Kind::Number) {
        out = value.number;
        return true;
    }
    if (value.kind != TaskValue::Kind::Setting) return false;
    for (const auto& setting : settings) {
        if (setting.key != value.text) continue;
        out = setting.value * value.number;
        return true;
    }
    return false;
}

std::string UniqueTaskTermName(const std::vector<TaskTerm>& terms, const std::string& wanted) {
    const auto taken = [&](const std::string& name) {
        return std::any_of(terms.begin(), terms.end(), [&](const TaskTerm& term) { return term.name == name; });
    };
    if (!taken(wanted)) return wanted;
    for (int n = 2;; ++n) {
        const std::string name = wanted + "_" + std::to_string(n);
        if (!taken(name)) return name;
    }
}

TaskProblem FindTaskProblem(const TaskDocument& document) {
    std::set<std::string> keys;
    for (const auto& setting : document.settings) {
        if (setting.key.empty()) return {"A task setting has no key."};
        if (!keys.insert(setting.key).second) return {"Two task settings have the key '" + setting.key + "'."};
        if (!std::isfinite(setting.value)) return {"The task setting '" + setting.key + "' is not a number."};
    }
    for (const auto& [key, value] : document.fields) {
        if (value.kind == TaskValue::Kind::Setting && !keys.count(value.text))
            return {"'" + key + "' takes the task setting '" + value.text + "', which is not there."};
    }
    for (int g = 0; g < kTaskGroupCount; ++g) {
        const auto& terms = document.groups[static_cast<size_t>(g)];
        std::set<std::string> names;
        for (size_t t = 0; t < terms.size(); ++t) {
            const auto& term = terms[t];
            const int at = static_cast<int>(t);
            if (term.name.empty())
                return {std::string(kGroupTerm[g]) + " " + std::to_string(t + 1) + " has no name.", g, at, "name"};
            const std::string who = std::string(kGroupTerm[g]) + " '" + term.name + "'";
            if (!names.insert(term.name).second) return {who + ": another term of the group has this name.", g, at, "name"};
            if (term.kind.empty()) return {who + " has no kind.", g, at, "kind"};
            for (const auto& [key, value] : term.params) {
                if (value.kind == TaskValue::Kind::Setting && !keys.count(value.text))
                    return {who + ": '" + key + "' takes the task setting '" + value.text + "', which is not there.", g, at, key};
            }
        }
    }
    if (document.model.empty()) return {"Pick the model the task is about."};
    return {};
}

}  // namespace cyxwiz::rl
