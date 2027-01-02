#pragma once

// Reads a node's parameters as the audio nodes take them: a parameter the node
// does not hold keeps its default, and the first one that cannot be used is
// kept as a sentence ("hop_length must be a whole number, 0 or more, not 'x'").

#include <array>
#include <cmath>
#include <cstddef>
#include <locale>
#include <map>
#include <sstream>
#include <string>

namespace cyxwiz {

// The whole of `text` as a number; false for anything else.
template <typename Number>
bool ReadNodeNumber(const std::string& text, Number& out) {
    std::istringstream in(text);
    in.imbue(std::locale::classic());
    Number value{};
    if (!(in >> value) || !(in >> std::ws).eof()) return false;
    out = value;
    return true;
}

// Locale-independent decimal settings in saved graphs and the properties editor.
// Floating from_chars requires macOS 26. Some libraries round underflow to zero.
template <typename Number>
bool ReadNodeDecimal(const std::string& text, Number& out) {
    if (text.empty() || text.front() == '+' || text.find_first_not_of("0123456789eE.+-") != std::string::npos)
        return false;
    Number value{};
    if (!ReadNodeNumber(text, value) || !std::isfinite(value)) return false;
    if (value == 0 && text.find_first_of("123456789") < text.find_first_of("eE")) return false;
    out = value;
    return true;
}

// Reads one node's parameters; keeps the first one that cannot be used.
struct NodeValueReader {
    const std::map<std::string, std::string>& parameters;
    std::string error{};

    // Null when the node does not hold it (or holds nothing): the default stays.
    const std::string* Find(const char* name) const {
        const auto it = parameters.find(name);
        return it == parameters.end() || it->second.empty() ? nullptr : &it->second;
    }
    void Refuse(const char* name, const std::string& text, const std::string& wanted) {
        if (error.empty()) error = std::string(name) + " must be " + wanted + ", not '" + text + "'";
    }
    void Whole(const char* name, int least, int& out) {
        const std::string* text = Find(name);
        if (!text) return;
        int value = 0;
        if (ReadNodeNumber(*text, value) && value >= least) out = value;
        else Refuse(name, *text, "a whole number, " + std::to_string(least) + " or more");
    }
    template <typename Number>
    void Real(const char* name, Number& out) {
        const std::string* text = Find(name);
        if (!text) return;
        Number value{};
        if (ReadNodeNumber(*text, value) && std::isfinite(value)) out = value;
        else Refuse(name, *text, "a number");
    }
    void Flag(const char* name, bool& out) {
        const std::string* text = Find(name);
        if (!text) return;
        if (*text == "true" || *text == "false") out = *text == "true";
        else Refuse(name, *text, "true or false");
    }
    template <typename Enum, size_t Count>
    void Choice(const char* name, const std::array<const char*, Count>& words, Enum& out) {
        const std::string* text = Find(name);
        if (!text) return;
        std::string wanted;
        for (size_t i = 0; i < Count; ++i) {
            if (*text == words[i]) {
                out = static_cast<Enum>(i);
                return;
            }
            wanted += (i == 0 ? "" : i + 1 == Count ? " or " : ", ") + std::string(words[i]);
        }
        Refuse(name, *text, wanted);
    }
    // What the node holds of `name`, for a value Real or Whole took and the
    // node's own rule refuses.
    std::string Text(const char* name) const {
        const std::string* held = Find(name);
        return held ? *held : std::string();
    }
};

}  // namespace cyxwiz
