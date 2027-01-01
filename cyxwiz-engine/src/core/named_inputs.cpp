#include "named_inputs.h"

#include "column_list.h"

#include <algorithm>
#include <cctype>
#include <string_view>

namespace cyxwiz {
namespace {

using Parameters = std::map<std::string, std::string>;

std::string Trimmed(const Parameters& parameters, const char* key) {
    const auto it = parameters.find(key);
    return it == parameters.end() ? std::string() : column_list_detail::Trim(it->second);
}

std::string Lower(std::string text) {
    for (char& c : text) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return text;
}

// The first free name of an added input. `names` holds the ones taken.
std::string FreeName(const std::vector<std::string>& names, const NamedInputsDefinition& inputs) {
    for (size_t number = 2;; ++number) {
        const std::string name = inputs.new_name_prefix + std::to_string(number);
        const bool taken = std::any_of(names.begin(), names.end(),
                                       [&](const std::string& other) { return Lower(other) == Lower(name); });
        if (!taken) return name;
    }
}

void WriteNames(Parameters& parameters, const NamedInputsDefinition& inputs, const std::vector<std::string>& names) {
    if (names.size() != 1 || !*inputs.single_parameter) {
        parameters[inputs.list_parameter] = FormatColumnList(names, ", ");
        return;
    }
    parameters[inputs.single_parameter] = names.front();
    if (const auto list = parameters.find(inputs.list_parameter); list != parameters.end()) list->second.clear();
}

// Why input `index` cannot be called `name` beside the others.
std::string NameProblem(const std::vector<std::string>& names, const NamedInputsDefinition& inputs, size_t index,
                        const std::string& name) {
    if (name.empty()) return "Type a name for the input.";
    if (std::string why = inputs.name_problem ? inputs.name_problem(name) : std::string(); !why.empty()) {
        why.front() = static_cast<char>(std::toupper(static_cast<unsigned char>(why.front())));
        return why + ".";
    }
    for (size_t i = 0; i < names.size(); ++i) {
        if (i == index || Lower(names[i]) != Lower(name)) continue;
        return "Another input is already called '" + names[i] + "'." +
               (names[i] == name ? "" : " Upper and lower case count as the same.");
    }
    return {};
}

std::string CountOf(size_t count) { return count == 1 ? "one input" : std::to_string(count) + " inputs"; }

std::string Filled(std::string_view text, const std::string& name, const std::string& node_name) {
    constexpr std::string_view kName = "{name}", kNode = "{node}";
    std::string out;
    while (!text.empty()) {
        if (text.starts_with(kName)) {
            out += name;
            text.remove_prefix(kName.size());
        } else if (text.starts_with(kNode)) {
            out += node_name;
            text.remove_prefix(kNode.size());
        } else {
            out += text.front();
            text.remove_prefix(1);
        }
    }
    return out;
}

}  // namespace

std::vector<std::string> NamedInputNames(const Parameters& parameters, const NamedInputsDefinition& inputs) {
    if (const std::string list = Trimmed(parameters, inputs.list_parameter); !list.empty()) return ParseColumnList(list);
    const std::string single = Trimmed(parameters, inputs.single_parameter);
    std::vector<std::string> names = {single.empty() ? inputs.default_name : single};
    while (names.size() < inputs.min_count) names.push_back(FreeName(names, inputs));
    return names;
}

std::string AddNamedInput(Parameters& parameters, const NamedInputsDefinition& inputs) {
    auto names = NamedInputNames(parameters, inputs);
    if (std::string why = AddNamedInputBlock(names.size(), inputs); !why.empty()) return why;
    names.push_back(names.empty() ? inputs.default_name : FreeName(names, inputs));
    WriteNames(parameters, inputs, names);
    return {};
}

std::string RenameNamedInput(Parameters& parameters, const NamedInputsDefinition& inputs, size_t index,
                             const std::string& name) {
    auto names = NamedInputNames(parameters, inputs);
    if (index >= names.size()) return "This input is no longer there.";
    const std::string trimmed = column_list_detail::Trim(name);
    if (trimmed == names[index]) return {};
    if (std::string why = NameProblem(names, inputs, index, trimmed); !why.empty()) return why;
    names[index] = trimmed;
    WriteNames(parameters, inputs, names);
    return {};
}

std::string RemoveNamedInput(Parameters& parameters, const NamedInputsDefinition& inputs, size_t index) {
    auto names = NamedInputNames(parameters, inputs);
    if (index >= names.size()) return "This input is no longer there.";
    if (std::string why = RemoveNamedInputBlock(names.size(), inputs); !why.empty()) return why;
    names.erase(names.begin() + static_cast<std::ptrdiff_t>(index));
    WriteNames(parameters, inputs, names);
    return {};
}

std::string NamedInputProblem(const std::vector<std::string>& names, const NamedInputsDefinition& inputs, size_t index) {
    if (index >= names.size()) return {};
    if (index >= inputs.max_count)
        return "Over the limit: a step takes at most " + CountOf(inputs.max_count) + ". Remove this one.";
    return NameProblem(names, inputs, index, names[index]);
}

std::string AddNamedInputBlock(size_t count, const NamedInputsDefinition& inputs) {
    if (count < inputs.max_count) return {};
    const std::string limit = "A step takes at most " + CountOf(inputs.max_count) + ".";
    return *inputs.full_advice ? limit + " " + inputs.full_advice : limit;
}

std::string RemoveNamedInputBlock(size_t count, const NamedInputsDefinition& inputs) {
    return count > inputs.min_count ? std::string() : "A step needs at least " + CountOf(inputs.min_count) + ".";
}

std::string NamedInputPinDescription(const NamedInputsDefinition& inputs, const std::string& name) {
    return Filled(inputs.pin_description, name, {});
}

std::string NamedInputRemovedReason(const NamedInputsDefinition& inputs, const std::string& name,
                                    const std::string& node_name) {
    return Filled(inputs.removed_reason, name, node_name);
}

}  // namespace cyxwiz
