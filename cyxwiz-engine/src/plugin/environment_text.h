// SPDX-License-Identifier: Apache-2.0
// Part of the CyxWiz plugin SDK (see cmake/sdk/NOTICE).
#pragma once

// The text a plugin's environments are described in (plugin/environment_api.h):
// UTF-8 JSON. The Keys functions below are its one definition, for the plugin
// that writes a description and the Engine that reads it. A C++ plugin does
// not need them: plugin/environment_plugin.h does the writing.

// The keys only ever grow: none is removed, renamed or given another meaning.
// Reading leaves what a missing or null key stands for at the member's default
// and skips keys it does not know. A word for a kind that the reader does not
// know, a value of the wrong type, and text that is not UTF-8 are refused, with
// the place: "environments[2].settings[0].min is not a number".

#include "interfaces/i_environment_evaluation_provider.h"
#include "interfaces/i_environment_provider.h"
#include "interfaces/i_environment_rules_provider.h"
#include "interfaces/i_task_provider.h"

#include <array>
#include <charconv>
#include <cmath>
#include <concepts>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <locale>
#include <map>
#include <sstream>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

// A plugin and the Engine each keep their own copy of this code, also where
// the system would let two libraries share functions of one name: the two may
// hold different versions of it.
#if defined(__GNUC__) && !defined(_WIN32)
#define CYXWIZ_OWN_COPY [[gnu::visibility("hidden")]]
#else
#define CYXWIZ_OWN_COPY
#endif

namespace cyxwiz::plugin {
namespace CYXWIZ_OWN_COPY text {

// ---------------------------------------------------------------- the questions' own shapes

// The answers that are a list
struct EnvironmentList {
    std::vector<PluginEnvironmentInfo> environments;
};
struct TaskModels {
    std::vector<PluginTaskModel> models;
};
struct Stats {
    std::vector<PluginEnvironmentStat> stats;
};
struct Selected {
    int width = 0;
};

// What a question to the plugin says; each question uses some of it. The {}
// defaults let a call give the first members only (GCC warns of a member
// without one that such a call leaves out).
struct Question {
    std::string environment;
    std::map<std::string, std::string> settings, trained{}, played{};
    int count = 0;
    std::string task{}, path{};
};
// The same for a question to a batch ("label" is a PluginShownCopyLabel)
struct BatchQuestion {
    std::vector<std::string> names;
    int copy = -1;
    std::string name;
};

// ---------------------------------------------------------------- the keys

template <class T, class U>
concept Is = std::same_as<std::remove_const_t<T>, U>;

template <class Io, Is<EnvironmentList> T> void Keys(Io& io, T& x) { io("environments", x.environments); }
template <class Io, Is<TaskModels> T> void Keys(Io& io, T& x) { io("models", x.models); }
template <class Io, Is<Stats> T> void Keys(Io& io, T& x) { io("stats", x.stats); }
template <class Io, Is<Selected> T> void Keys(Io& io, T& x) { io("width", x.width); }

template <class Io, Is<Question> T> void Keys(Io& io, T& x) {
    io("environment", x.environment);
    io("settings", x.settings);
    io("trained", x.trained);
    io("played", x.played);
    io("count", x.count);
    io("task", x.task);
    io("path", x.path);
}
template <class Io, Is<BatchQuestion> T> void Keys(Io& io, T& x) {
    io("names", x.names);
    io("copy", x.copy);
    io("name", x.name);
}

template <class Io, Is<PluginSettingOption> T> void Keys(Io& io, T& x) {
    io("value", x.value);
    io("label", x.label);
}
template <class Io, Is<PluginEnvironmentSetting> T> void Keys(Io& io, T& x) {
    io("key", x.key);
    io("label", x.label);
    io("default", x.default_value);
    io("description", x.description);
    io("kind", x.kind);
    io("options", x.options);
    io("section", x.section);
    io("min", x.min);
    io("max", x.max);
    io("unit", x.unit);
}
template <class Io, Is<PluginEnvironmentStat> T> void Keys(Io& io, T& x) {
    io("label", x.label);
    io("value", x.value);
    io("note", x.note);
}
template <class Io, Is<PluginShownCopyLabel> T> void Keys(Io& io, T& x) {
    io("subtitle", x.subtitle);
    io("status", x.status);
    io("rows", x.rows);
    io("watch_only", x.watch_only);
}
template <class Io, Is<PluginEnvironmentRewardTerm> T> void Keys(Io& io, T& x) {
    io("name", x.name);
    io("note", x.note);
}
template <class Io, Is<PluginEnvironmentQuantity> T> void Keys(Io& io, T& x) {
    io("name", x.name);
    io("label", x.label);
    io("group", x.group);
    io("description", x.description);
    io("size", x.size);
    io("unit", x.unit);
}
template <class Io, Is<PluginObservationGroup> T> void Keys(Io& io, T& x) {
    io("name", x.name);
    io("size", x.size);
    io("unit", x.unit);
    io("policy_sees", x.policy_sees);
}
template <class Io, Is<PluginEnvironmentAction> T> void Keys(Io& io, T& x) {
    io("name", x.name);
    io("unit", x.unit);
    io("low", x.low);    // null: no limit
    io("high", x.high);
    io("choices", x.choices);
    io("choice_names", x.choice_names);
}
// The one thing of a description this text cannot say: an action's limit that
// is no number, or infinite on the wrong side. Written, it would be null,
// which reads as no limit. So the plugin's side does not describe such an
// environment and gives these words instead; empty: its limits can be written.
inline std::string UnwritableLimits(const PluginEnvironmentInfo& info) {
    for (size_t i = 0; i < info.actions.size(); ++i) {
        const auto& action = info.actions[i];
        const std::string which = action.name.empty() ? "action " + std::to_string(i) : "the action '" + action.name + "'";
        if (std::isnan(action.low) || std::isnan(action.high)) return which + " has a limit that is not a number";
        if (std::isinf(action.low) && action.low > 0.0f) return which + " has its low limit at +infinity";
        if (std::isinf(action.high) && action.high < 0.0f) return which + " has its high limit at -infinity";
    }
    return {};
}
template <class Io, Is<PluginEnvironmentInfo> T> void Keys(Io& io, T& x) {
    io("id", x.id);
    io("name", x.name);
    io("description", x.description);
    io("category", x.category);
    io("observation", x.observation);
    io("actions", x.actions);
    io("max_episode_steps", x.max_episode_steps);
    io("step_seconds", x.step_seconds);
    io("view_panel", x.view_panel_id);
    io("settings", x.settings);
    io("reward_terms", x.reward_terms);
    io("endings", x.endings);
    io("task_setting", x.task_setting);
    io("quantities", x.quantities);
    io("restarts_copies", x.restarts_copies);
}

template <class Io, Is<PluginEnvironmentRule> T> void Keys(Io& io, T& x) {
    io("kind", x.kind);
    io("name", x.name);
    io("text", x.text);
    io("unit", x.unit);
    io("size", x.size);
}
template <class Io, Is<PluginEnvironmentRules> T> void Keys(Io& io, T& x) {
    io("physics", x.physics);
    io("source", x.source);
    io("rules", x.rules);
}

template <class Io, Is<PluginEvaluationCondition> T> void Keys(Io& io, T& x) {
    io("name", x.name);
    io("text", x.text);
    io("settings", x.settings);
}
template <class Io, Is<PluginEnvironmentEvaluation> T> void Keys(Io& io, T& x) {
    io("conditions", x.conditions);
    io("goals", x.goals);
}
template <class Io, Is<PluginTrainingCoverage> T> void Keys(Io& io, T& x) {
    io("covered", x.covered);
    io("trained_on", x.trained_on);
}

template <class Io, Is<PluginTaskParameter> T> void Keys(Io& io, T& x) {
    io("key", x.key);
    io("label", x.label);
    io("description", x.description);
    io("kind", x.kind);
    io("part_kind", x.part_kind);
    io("options", x.options);
    io("count", x.count);
    io("unit", x.unit);
    io("required", x.required);
    io("default", x.default_value);
}
template <class Io, Is<PluginTaskTermKind> T> void Keys(Io& io, T& x) {
    io("group", x.group);
    io("kind", x.kind);
    io("label", x.label);
    io("description", x.description);
    io("parameters", x.parameters);
}
template <class Io, Is<PluginTaskDescription> T> void Keys(Io& io, T& x) {
    io("kinds", x.kinds);
    io("fields", x.fields);
    io("file_extension", x.file_extension);
    io("file_label", x.file_label);
    io("models_panel", x.models_panel_id);
}
template <class Io, Is<PluginTaskModel> T> void Keys(Io& io, T& x) {
    io("reference", x.reference);
    io("label", x.label);
}
template <class Io, Is<PluginTaskParts> T> void Keys(Io& io, T& x) {
    io("kind", x.kind);
    io("names", x.names);
    io("note", x.note);
}
template <class Io, Is<PluginTaskTermSummary> T> void Keys(Io& io, T& x) {
    io("note", x.note);
    io("value", x.value);
    io("detail", x.detail);
}
template <class Io, Is<PluginTaskCheck> T> void Keys(Io& io, T& x) {
    io("fits", x.fits);
    io("message", x.message);
    io("group", x.group);  // its place in PluginTaskGroup, or -1
    io("term", x.term);
    io("key", x.key);
    io("terms", x.terms);  // one list for each PluginTaskGroup, in its order
    io("group_notes", x.group_notes);
    io("parts", x.parts);
    io("advice", x.advice);
}

// The words of a kind, in the order of its values
inline constexpr std::array<const char*, 4> Words(PluginSettingKind) { return {"number", "flag", "choice", "choices"}; }
inline constexpr std::array<const char*, 6> Words(PluginRuleKind) {
    return {"start", "observation", "action", "reward", "ending", "during"};
}
inline constexpr std::array<const char*, 5> Words(PluginTaskGroup) {
    return {"observations", "rewards", "ends", "start", "actions"};
}
inline constexpr std::array<const char*, 7> Words(PluginTaskParameterKind) {
    return {"number", "numbers", "choice", "flag", "part", "parts", "text"};
}

// ---------------------------------------------------------------- writing

class Writer {
public:
    template <class T> static std::string Text(const T& value) {
        Writer writer;
        writer.Put(value);
        return std::move(writer.out_);
    }

    template <class T> void operator()(const char* key, const T& value) {
        Next();
        Put(std::string_view(key));
        out_ += ':';
        Put(value);
    }

private:
    void Next() {
        if (!first_) out_ += ',';
        first_ = false;
    }

    void Put(std::string_view text) {
        static constexpr char kHex[] = "0123456789abcdef";
        out_ += '"';
        for (const char c : text) {
            const auto byte = static_cast<unsigned char>(c);
            if (c == '"' || c == '\\') {
                out_ += '\\';
                out_ += c;
            } else if (byte < 0x20) {
                out_ += "\\u00";
                out_ += kHex[byte >> 4];
                out_ += kHex[byte & 15];
            } else {
                out_ += c;
            }
        }
        out_ += '"';
    }
    void Put(const std::string& text) { Put(std::string_view(text)); }
    void Put(bool value) { out_ += value ? "true" : "false"; }
    void Put(int value) { out_ += std::to_string(value); }
    // Exactly the number, whatever the locale; one that is not finite is null
    void Put(double value) {
        if (!std::isfinite(value)) {
            out_ += "null";
            return;
        }
        char buffer[40];
#if defined(__cpp_lib_to_chars)
        const auto end = std::to_chars(buffer, buffer + sizeof(buffer), value).ptr;
        out_.append(buffer, end);
#else
        std::snprintf(buffer, sizeof(buffer), "%.17g", value);
        for (char* c = buffer; *c; ++c) out_ += *c == ',' ? '.' : *c;
#endif
    }
    void Put(float value) { Put(static_cast<double>(value)); }
    template <class E>
        requires std::is_enum_v<E>
    void Put(E kind) {
        const auto words = Words(kind);
        const auto at = static_cast<size_t>(kind);
        Put(std::string_view(at < words.size() ? words[at] : ""));
    }
    template <class T> void Put(const std::vector<T>& list) {
        List([&] {
            for (const auto& value : list) {
                Next();
                Put(value);
            }
        });
    }
    void Put(const std::pair<std::string, std::string>& pair) {
        List([&] {
            Next();
            Put(pair.first);
            Next();
            Put(pair.second);
        });
    }
    void Put(const std::map<std::string, std::string>& values) {
        Within('{', '}', [&] {
            for (const auto& [key, value] : values) (*this)(key.c_str(), value);
        });
    }
    template <class T>
        requires std::is_class_v<T>
    void Put(const T& object) {
        Within('{', '}', [&] { Keys(*this, object); });
    }

    template <class F> void List(F&& inside) { Within('[', ']', std::forward<F>(inside)); }
    template <class F> void Within(char open, char close, F&& inside) {
        const bool first = std::exchange(first_, true);
        out_ += open;
        inside();
        out_ += close;
        first_ = first;
    }

    std::string out_;
    bool first_ = true;
};

// ---------------------------------------------------------------- reading

// Bytes of the UTF-8 character at `at` in the text, 0 when there is none
inline size_t Utf8Size(std::string_view text, size_t at) {
    const auto byte = [&](size_t i) {
        return at + i < text.size() ? static_cast<unsigned char>(text[at + i]) : static_cast<unsigned char>(0);
    };
    if (at >= text.size()) return 0;
    const unsigned char first = byte(0), second = byte(1);
    if (first < 0x80) return 1;
    const size_t size = first >= 0xC2 && first <= 0xDF ? 2 : (first & 0xF0) == 0xE0 ? 3 : first >= 0xF0 && first <= 0xF4 ? 4 : 0;
    for (size_t i = 1; i < size; ++i)
        if ((byte(i) & 0xC0) != 0x80) return 0;
    if ((first == 0xE0 && second < 0xA0) || (first == 0xED && second > 0x9F) ||  // too long, a surrogate
        (first == 0xF0 && second < 0x90) || (first == 0xF4 && second > 0x8F))    // too long, past the last one
        return 0;
    return size;
}

// Reads one JSON value into what Keys describes, in one pass.
class Reader {
public:
    // False with the reason; `out` is then partly filled and not to be used
    template <class T> static bool Read(std::string_view text, T& out, std::string& error) {
        Reader reader(text);
        reader.Get(out);
        reader.Space();
        if (reader.error_.empty() && reader.at_ != text.size()) reader.NotJson();
        error = std::move(reader.error_);
        return error.empty();
    }

private:
    static constexpr int kDeepest = 64;

    explicit Reader(std::string_view text) : text_(text) {}

    bool Ok() const { return error_.empty(); }
    char Peek() const { return at_ < text_.size() ? text_[at_] : '\0'; }
    void Space() {
        while (at_ < text_.size() && (text_[at_] == ' ' || text_[at_] == '\n' || text_[at_] == '\r' || text_[at_] == '\t'))
            ++at_;
    }
    bool Take(char c) {
        Space();
        if (!Ok() || Peek() != c || at_ >= text_.size()) return false;
        ++at_;
        return true;
    }
    bool TakeWord(std::string_view word) {
        Space();
        if (!Ok() || text_.substr(at_, word.size()) != word) return false;
        at_ += word.size();
        return true;
    }

    void Fail(const std::string& what) {
        if (Ok()) error_ = (path_.empty() ? std::string("the text") : path_) + " " + what;
    }
    void NotJson() {
        if (Ok())
            error_ = "it is not JSON at byte " + std::to_string(at_) + (path_.empty() ? std::string() : " (in " + path_ + ")");
    }
    // Another type of value than asked for, or no JSON at all
    void Expected(const char* what) {
        Space();
        const char c = Peek();
        const bool value = c == '"' || c == '{' || c == '[' || c == '-' || (c >= '0' && c <= '9') ||
                           text_.substr(at_, 4) == "true" || text_.substr(at_, 5) == "false";
        if (value) Fail(std::string("is not ") + what);
        else NotJson();
    }

    // ---- values
    template <class T> void Get(T& out) {
        if (Ok() && !TakeWord("null")) Value(out);
    }

    void Value(std::string& out) {
        if (Take('"')) String(out);
        else Expected("text");
    }
    void Value(bool& out) {
        if (TakeWord("true")) out = true;
        else if (TakeWord("false")) out = false;
        else Expected("true or false");
    }
    void Value(double& out) {
        Space();
        const std::string_view number = Number();
        if (number.empty()) {
            Expected("a number");
            return;
        }
        bool read = false;
#if defined(__cpp_lib_to_chars)
        read = std::from_chars(number.data(), number.data() + number.size(), out).ec == std::errc();
#else
        std::istringstream stream{std::string(number)};
        stream.imbue(std::locale::classic());
        read = static_cast<bool>(stream >> out);
#endif
        if (!read || !std::isfinite(out)) Fail("is a number too large or too small to hold");
    }
    void Value(float& out) {
        double value = 0.0;
        Value(value);
        if (Ok() && std::abs(value) > static_cast<double>(std::numeric_limits<float>::max()))
            Fail("is a number too large or too small to hold");
        if (Ok()) out = static_cast<float>(value);
    }
    void Value(int& out) {
        double value = 0.0;
        Value(value);
        if (!Ok()) return;
        if (value != std::floor(value) || value < std::numeric_limits<int>::min() || value > std::numeric_limits<int>::max())
            Fail("is not a whole number in range");
        else out = static_cast<int>(value);
    }
    template <class E>
        requires std::is_enum_v<E>
    void Value(E& out) {
        std::string word;
        Value(word);
        const auto words = Words(E{});
        for (size_t i = 0; Ok() && i < words.size(); ++i)
            if (word == words[i]) {
                out = static_cast<E>(i);
                return;
            }
        Fail("is '" + word + "', a kind this side does not know");
    }
    template <class T> void Value(std::vector<T>& out) {
        out.clear();
        List([&] {
            out.emplace_back();
            Get(out.back());
        });
    }
    void Value(std::pair<std::string, std::string>& out) {
        int read = 0;
        List([&] {
            std::string extra;
            Get(read == 0 ? out.first : read == 1 ? out.second : extra);
            ++read;
        });
        if (read != 2) Fail("is not a pair");
    }
    void Value(std::map<std::string, std::string>& out) {
        out.clear();
        Object([&](const std::string& key) { Get(out[key]); });
    }
    template <class T>
        requires std::is_class_v<T>
    void Value(T& out) {
        Object([&](const std::string& key) {
            Field field{*this, key};
            Keys(field, out);
            if (!field.taken) Skip();
        });
    }

    struct Field {
        Reader& reader;
        const std::string& key;
        bool taken = false;
        template <class T> void operator()(const char* name, T& out) {
            if (taken || key != name) return;
            taken = true;
            reader.Get(out);
        }
    };

    template <class F> void List(F&& element) {
        if (!Take('[')) {
            Expected("a list");
            return;
        }
        if (Take(']')) return;
        const size_t before = path_.size();
        const Deeper deeper(*this);
        for (int i = 0; Ok(); ++i) {
            path_ += '[' + std::to_string(i) + ']';
            element();
            if (!Ok()) return;  // the path stays for the reason
            path_.resize(before);
            if (Take(']')) return;
            if (!Take(',')) NotJson();
        }
    }
    template <class F> void Object(F&& member) {
        if (!Take('{')) {
            Expected("an object");
            return;
        }
        if (Take('}')) return;
        const size_t before = path_.size();
        const Deeper deeper(*this);
        while (Ok()) {
            std::string key;
            if (!Take('"')) {
                NotJson();
                return;
            }
            String(key);
            if (Ok() && !Take(':')) NotJson();
            if (!Ok()) return;
            path_ += (before == 0 ? "" : ".") + key;
            member(key);
            if (!Ok()) return;
            path_.resize(before);
            if (Take('}')) return;
            if (!Take(',')) NotJson();
        }
    }
    // Lists and objects within each other
    struct Deeper {
        explicit Deeper(Reader& r) : reader(r) {
            if (++reader.depth_ > kDeepest) reader.Fail("is too deep");
        }
        ~Deeper() { --reader.depth_; }
        Reader& reader;
    };

    // A value whose key this side does not know
    void Skip() {
        Space();
        std::string text;
        bool flag = false;
        switch (Peek()) {
            case '"': Value(text); break;
            case '{': Object([this](const std::string&) { Skip(); }); break;
            case '[': List([this] { Skip(); }); break;
            case 't':
            case 'f': Value(flag); break;
            case 'n':
                if (!TakeWord("null")) NotJson();
                break;
            default:
                if (Number().empty()) NotJson();
        }
    }

    // ---- a number as JSON writes it; empty: there is none here
    std::string_view Number() {
        const size_t start = at_;
        const auto digits = [this] {
            const size_t first = at_;
            while (Peek() >= '0' && Peek() <= '9') ++at_;
            return at_ - first;
        };
        if (Peek() == '-') ++at_;
        const size_t whole = at_;
        const size_t count = digits();
        bool good = count > 0 && (count == 1 || text_[whole] != '0');
        if (good && Peek() == '.') {
            ++at_;
            good = digits() > 0;
        }
        if (good && (Peek() == 'e' || Peek() == 'E')) {
            ++at_;
            if (Peek() == '+' || Peek() == '-') ++at_;
            good = digits() > 0;
        }
        if (good) return text_.substr(start, at_ - start);
        at_ = start;
        return {};
    }

    // ---- text, after its opening quote
    void String(std::string& out) {
        out.clear();
        while (at_ < text_.size()) {
            const auto byte = static_cast<unsigned char>(text_[at_]);
            if (byte == '"') {
                ++at_;
                return;
            }
            if (byte < 0x20) break;
            if (byte == '\\') {
                ++at_;
                if (!Escape(out)) break;
            } else if (byte < 0x80) {
                out += static_cast<char>(byte);
                ++at_;
            } else {
                const size_t size = Utf8Size(text_, at_);
                if (size == 0) {
                    Fail("is not UTF-8");
                    return;
                }
                out.append(text_.substr(at_, size));
                at_ += size;
            }
        }
        NotJson();
    }
    bool Escape(std::string& out) {
        const char c = Peek();
        if (at_ >= text_.size()) return false;
        ++at_;
        switch (c) {
            case '"':
            case '\\':
            case '/': out += c; return true;
            case 'b': out += '\b'; return true;
            case 'f': out += '\f'; return true;
            case 'n': out += '\n'; return true;
            case 'r': out += '\r'; return true;
            case 't': out += '\t'; return true;
            case 'u': break;
            default: return false;
        }
        uint32_t code = 0;
        if (!Hex(code)) return false;
        if (code >= 0xD800 && code <= 0xDBFF) {  // the first half of a character: its second must follow
            uint32_t low = 0;
            if (text_.substr(at_, 2) != "\\u") return false;
            at_ += 2;
            if (!Hex(low) || low < 0xDC00 || low > 0xDFFF) return false;
            code = 0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00);
        } else if (code >= 0xDC00 && code <= 0xDFFF) {
            return false;
        }
        const auto put = [&out](uint32_t byte) { out += static_cast<char>(static_cast<unsigned char>(byte)); };
        if (code < 0x80) {
            put(code);
        } else if (code < 0x800) {
            put(0xC0 | (code >> 6));
            put(0x80 | (code & 0x3F));
        } else if (code < 0x10000) {
            put(0xE0 | (code >> 12));
            put(0x80 | ((code >> 6) & 0x3F));
            put(0x80 | (code & 0x3F));
        } else {
            put(0xF0 | (code >> 18));
            put(0x80 | ((code >> 12) & 0x3F));
            put(0x80 | ((code >> 6) & 0x3F));
            put(0x80 | (code & 0x3F));
        }
        return true;
    }
    bool Hex(uint32_t& out) {
        if (text_.size() - at_ < 4) return false;
        const auto read = std::from_chars(text_.data() + at_, text_.data() + at_ + 4, out, 16);
        if (read.ec != std::errc() || read.ptr != text_.data() + at_ + 4) return false;
        at_ += 4;
        return true;
    }

    std::string_view text_;
    size_t at_ = 0;
    int depth_ = 0;
    std::string path_;   // where in the text: "environments[2].settings[0].min"
    std::string error_;  // the first thing wrong
};

}  // namespace text
}  // namespace cyxwiz::plugin
