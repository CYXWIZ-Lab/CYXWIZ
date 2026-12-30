#include "core/formats/package_needs.h"

#include "core/graph_model.h"
#include "core/node_metadata.h"
#include "core/node_metadata_registry.h"

#include <algorithm>
#include <map>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <unordered_set>
#include <utility>

namespace cyxwiz::formats {
namespace {

using Json = nlohmann::json;

const NodeMetadata* NodeOf(int type) {
    if (type < 0 || type >= static_cast<int>(gui::NodeType::Unknown)) return nullptr;
    auto& registry = NodeMetadataRegistry::Instance();
    if (!registry.IsInitialized()) registry.Initialize();
    return registry.GetMetadata(static_cast<gui::NodeType>(type));
}

const ParameterDefinition* SettingOf(const NodeMetadata& node, const std::string& name) {
    const auto found = std::find_if(node.parameters.begin(), node.parameters.end(),
                                    [&](const ParameterDefinition& setting) { return setting.name == name; });
    return found == node.parameters.end() ? nullptr : &*found;
}

const char* WeightTypeName(TensorDType type) {
    switch (type) {
        case TensorDType::Float32: return "Float32";
        case TensorDType::Float64: return "Float64";
        case TensorDType::Int32: return "Int32";
        case TensorDType::Int64: return "Int64";
        case TensorDType::UInt8: return "UInt8";
        case TensorDType::Float16: return "Float16";
        case TensorDType::BFloat16: return "BFloat16";
        case TensorDType::Int8: return "Int8";
        case TensorDType::Int4: return "Int4";
    }
    return "unknown";
}

// The keys an entry may carry. Another key is a kind of need a later version added.
bool OnlyKnownKeys(const Json& entry) {
    for (const auto& [key, value] : entry.items())
        if (key != "name" && key != "node" && key != "setting" && key != "value" && key != "weights") return false;
    return true;
}

// A whole number that fits an int. A number past it is not a node or a type this version has, and must not
// become one by losing its upper bits.
bool IsInt(const Json& value) {
    if (value.is_number_unsigned()) return value.get<uint64_t>() <= static_cast<uint64_t>((std::numeric_limits<int>::max)());
    return value.is_number_integer() && value.get<int64_t>() >= (std::numeric_limits<int>::min)() &&
           value.get<int64_t>() <= (std::numeric_limits<int>::max)();
}

bool Has(const Json& entry) {
    if (!entry.is_object() || !OnlyKnownKeys(entry)) return false;
    const bool weights = entry.contains("weights"), node = entry.contains("node");
    if (weights == node) return false;  // one or the other
    if (weights)
        return !entry.contains("setting") && !entry.contains("value") && IsInt(entry["weights"]) &&
               ReadsWeightType(entry["weights"].get<int>());
    if (!IsInt(entry["node"])) return false;
    const NodeMetadata* metadata = NodeOf(entry["node"].get<int>());
    if (metadata == nullptr) return false;
    if (!entry.contains("setting")) return !entry.contains("value");
    if (!entry["setting"].is_string()) return false;
    const ParameterDefinition* setting = SettingOf(*metadata, entry["setting"].get<std::string>());
    if (setting == nullptr) return false;
    if (!entry.contains("value")) return true;
    if (!entry["value"].is_string()) return false;
    // A choice must be one this version offers. A setting that takes any text takes this one.
    return setting->enum_values.empty() ||
           std::find(setting->enum_values.begin(), setting->enum_values.end(), entry["value"].get<std::string>()) !=
               setting->enum_values.end();
}

}  // namespace

Json PackageNeeds(const std::string& graph_json, const std::set<TensorDType>& weight_types) {
    std::map<std::string, Json> entries;  // by what they ask for: each once, in a fixed order
    const auto add = [&](Json entry) {
        Json key = entry;
        key.erase("name");
        entries.emplace(key.dump(), std::move(entry));
    };
    const Json graph = graph_json.empty() ? Json() : Json::parse(graph_json, nullptr, false);
    if (graph.is_object() && graph.contains("nodes") && graph["nodes"].is_array()) {
        for (const Json& node : graph["nodes"]) {
            if (!node.is_object() || !node.contains("type") || !IsInt(node["type"])) continue;
            const int type = node["type"].get<int>();
            const NodeMetadata* metadata = NodeOf(type);
            if (metadata == nullptr) continue;
            add({{"node", type}, {"name", metadata->name}});
            const auto settings = node.find("parameters");
            if (settings == node.end() || !settings->is_object()) continue;
            for (const auto& [name, value] : settings->items()) {
                const ParameterDefinition* setting = SettingOf(*metadata, name);
                if (setting == nullptr || setting->consumption != ParameterConsumption::Runtime || !value.is_string()) continue;
                const std::string text = value.get<std::string>();
                if (text == (setting->absent_value.empty() ? setting->default_value : setting->absent_value)) continue;
                const std::string label = metadata->name + ": " + (setting->display_name.empty() ? name : setting->display_name);
                if (setting->enum_values.empty()) {
                    add({{"node", type}, {"setting", name}, {"name", label}});
                    continue;
                }
                const auto choice = std::find(setting->enum_values.begin(), setting->enum_values.end(), text);
                if (choice == setting->enum_values.end()) {
                    // Not one of this version's choices (an earlier spelling, say): this version cannot say
                    // which choice a reader needs, and a list it would refuse itself must never be written
                    add({{"node", type}, {"setting", name}, {"name", label}});
                    continue;
                }
                const size_t at = static_cast<size_t>(choice - setting->enum_values.begin());
                add({{"node", type}, {"setting", name}, {"value", text},
                     {"name", label + " = " + (at < setting->enum_labels.size() ? setting->enum_labels[at] : text)}});
            }
        }
    }
    for (const TensorDType type : weight_types)
        add({{"weights", static_cast<int>(type)}, {"name", std::string(WeightTypeName(type)) + " weights"}});
    Json needs = Json::array();
    for (auto& [key, entry] : entries) needs.push_back(std::move(entry));
    return needs;
}

std::vector<std::string> MissingPackageNeeds(const Json& needs) {
    std::vector<std::string> missing;
    std::unordered_set<std::string> seen;
    if (!needs.is_array()) return {"a list of needs in a form this version does not read"};
    for (const Json& entry : needs) {
        if (Has(entry)) continue;
        std::string name = entry.is_object() && entry.contains("name") && entry["name"].is_string()
                               ? entry["name"].get<std::string>() : std::string();
        // The name is the file's text: kept short, and to letters a message shows
        constexpr size_t kNameLength = 80;
        if (name.size() > kNameLength) {
            size_t cut = kNameLength;  // not inside a letter of several bytes
            while (cut > 0 && (static_cast<unsigned char>(name[cut]) & 0xC0) == 0x80) --cut;
            name = name.substr(0, cut) + "...";
        }
        std::replace_if(name.begin(), name.end(), [](unsigned char letter) { return letter < 0x20 || letter == 0x7f; }, ' ');
        if (name.empty()) name = "a part without a name";
        if (seen.insert(name).second) missing.push_back(std::move(name));
    }
    return missing;
}

void RequirePackageNeeds(const Json& manifest_json) {
    if (!manifest_json.is_object() || !manifest_json.contains("needs")) return;
    const std::vector<std::string> missing = MissingPackageNeeds(manifest_json["needs"]);
    if (missing.empty()) return;
    constexpr size_t kNamed = 6;
    std::string names;
    for (size_t i = 0; i < missing.size() && i < kNamed; ++i) names += (i ? "; " : "") + missing[i];
    if (missing.size() > kNamed) names += "; and " + std::to_string(missing.size() - kNamed) + " more";
    throw std::runtime_error("This package uses parts this version of CyxWiz does not have: " + names +
                             ". It was probably saved by a newer version. Update CyxWiz to open it.");
}

}  // namespace cyxwiz::formats
