#include "model_layout.h"

#include "../gui/node_import_guardrails.h"
#include "graph_compiler.h"
#include "graph_node_factory.h"
#include "node_metadata_registry.h"
#include "training_generation_preview_settings.h"

#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <fstream>
#include <iterator>
#include <mutex>
#include <stdexcept>
#include <system_error>

namespace cyxwiz::model_layout {

// resources/model_layouts/*.json, written into the build by cmake/CyxWizTrainingCore.cmake
struct Shipped {
    const char* file;
    const char* json;
};
extern const Shipped kShipped[];
extern const size_t kShippedCount;

namespace {

using Json = nlohmann::json;

constexpr size_t kMostNodes = 20'000;

void KnownKeys(const Json& object, const std::string& place, std::initializer_list<std::string_view> keys) {
    if (!object.is_object()) throw std::invalid_argument(place + " is not an object");
    for (const auto& [key, value] : object.items())
        if (std::find(keys.begin(), keys.end(), key) == keys.end())
            throw std::invalid_argument(place + " has an unknown setting \"" + key + "\"");
}

std::string Text(const Json& object, const char* key, const std::string& place) {
    const auto found = object.find(key);
    if (found == object.end() || !found->is_string() || found->get_ref<const std::string&>().empty())
        throw std::invalid_argument(place + " has no \"" + key + "\"");
    return found->get<std::string>();
}

Entry ReadEntry(const Json& value, const std::string& place) {
    Entry entry;
    if (value.is_string() && !value.get_ref<const std::string&>().empty()) {
        entry.name = value.get<std::string>();
        return entry;
    }
    KnownKeys(value, place, {"entry", "part", "of", "transpose", "missing"});
    entry.name = Text(value, "entry", place);
    const auto count = [&](const char* key, size_t otherwise) {
        const auto found = value.find(key);
        if (found == value.end()) return otherwise;
        if (!found->is_number_unsigned()) throw std::invalid_argument(place + ": \"" + key + "\" is not a whole number");
        return found->get<size_t>();
    };
    entry.part = count("part", 0);
    entry.parts = count("of", 1);
    if (value.contains("part") != value.contains("of") || entry.part >= entry.parts)
        throw std::invalid_argument(place + ": \"part\" needs an \"of\" above it");
    if (const auto found = value.find("transpose"); found != value.end()) {
        if (!found->is_boolean()) throw std::invalid_argument(place + ": \"transpose\" is not true or false");
        entry.transpose = found->get<bool>();
    }
    if (const auto found = value.find("missing"); found != value.end()) {
        if (*found != "zeros") throw std::invalid_argument(place + ": \"missing\" can only be \"zeros\"");
        entry.zeros_when_missing = true;
    }
    return entry;
}

// A single value as a node's settings hold it: 0.5, true, silu, null.
std::string ValueText(const Json& value, const std::string& place) {
    if (!value.is_primitive()) throw std::invalid_argument(place + " is not a single value");
    return value.is_string() ? value.get<std::string>() : value.dump();
}

std::vector<std::string> Texts(const Json& value, const std::string& place) {
    if (!value.is_array() || value.empty()) throw std::invalid_argument(place + " is not a list of values");
    std::vector<std::string> texts;
    for (const Json& one : value) texts.push_back(ValueText(one, place));
    return texts;
}

Setting ReadSetting(const Json& value, const std::string& place) {
    Setting setting;
    if (!value.is_object()) {
        setting.value = ValueText(value, place);
        return setting;
    }
    KnownKeys(value, place, {"config", "default", "values"});
    const auto config = value.find("config");
    if (config == value.end()) throw std::invalid_argument(place + " has no \"config\"");
    setting.keys = config->is_array() ? Texts(*config, place) : std::vector<std::string>{Text(value, "config", place)};
    if (const auto found = value.find("default"); found != value.end()) setting.value = ValueText(*found, place);
    if (const auto found = value.find("values"); found != value.end()) {
        if (!found->is_object() || found->empty()) throw std::invalid_argument(place + ": \"values\" is not a table");
        for (const auto& [from, to] : found->items()) setting.values.emplace(from, ValueText(to, place));
    }
    return setting;
}

gui::NodeType TypeOf(const std::string& name, const std::string& place) {
    auto& registry = NodeMetadataRegistry::Instance();
    registry.Initialize();
    for (const NodeMetadata* node : registry.GetAllMetadata())
        if (node->name == name) return node->type;
    throw std::invalid_argument(place + ": there is no node \"" + name + "\"");
}

Node ReadNode(const Json& value, const std::string& place) {
    KnownKeys(value, place, {"node", "name", "from", "settings"});
    Node node;
    node.type = Text(value, "node", place);
    node.name = Text(value, "name", place);
    const std::string here = "the node \"" + node.name + "\"";
    if (const auto from = value.find("from"); from != value.end()) {
        if (!from->is_array()) throw std::invalid_argument(here + ": \"from\" is not a list");
        node.from.emplace();
        for (const Json& one : *from) {
            if (one.is_string()) {
                node.from->push_back({one.get<std::string>(), {}});
                continue;
            }
            KnownKeys(one, here + ": \"from\"", {"node", "pin"});
            node.from->push_back({Text(one, "node", here), Text(one, "pin", here)});
        }
    }
    int next_node = 1, next_pin = 1;
    const gui::NodeType type = TypeOf(node.type, here);
    auto known = gui::CreateGraphNode(type, node.name, next_node, next_pin).parameters;
    if (type == gui::NodeType::DataLoader) known.merge(SerializeTrainingGenerationPreview({}));  // its Generation tab
    const auto& listed = NodeMetadataRegistry::Instance().GetMetadata(type)->parameters;
    if (const auto settings = value.find("settings"); settings != value.end()) {
        if (!settings->is_object()) throw std::invalid_argument(here + ": \"settings\" is not an object");
        for (const auto& [key, setting] : settings->items()) {
            if (!known.count(key) && !(type == gui::NodeType::DataLoader && IsSequenceLoaderSetting(key)) &&
                std::none_of(listed.begin(), listed.end(), [&key = key](const auto& one) { return one.name == key; }))
                throw std::invalid_argument(here + ": a " + node.type + " has no setting \"" + key + "\"");
            node.settings.emplace(key, ReadSetting(setting, here + ", \"" + key + "\""));
        }
    }
    return node;
}

Part ReadPart(const Json& value, const std::string& place) {
    Part part;
    if (!value.is_object() || !value.contains("nodes")) {
        part.nodes.push_back(ReadNode(value, place));
        return part;
    }
    KnownKeys(value, place, {"repeat", "nodes"});
    if (!value.contains("repeat")) throw std::invalid_argument(place + " has no \"repeat\"");
    part.repeat = ReadSetting(value["repeat"], place + ", \"repeat\"");
    if (!value["nodes"].is_array() || value["nodes"].empty())
        throw std::invalid_argument(place + ": \"nodes\" is not a list of nodes");
    for (const Json& node : value["nodes"]) part.nodes.push_back(ReadNode(node, place));
    return part;
}

// config.json's value at "a" or "a.b"; null: it is not there
const Json* Find(const Json& config, const std::string& key) {
    if (const auto found = config.find(key); found != config.end()) return &*found;
    const size_t dot = key.find('.');
    if (dot == std::string::npos) return nullptr;
    const auto inside = config.find(key.substr(0, dot));
    return inside != config.end() && inside->is_object() ? Find(*inside, key.substr(dot + 1)) : nullptr;
}

std::string Value(const Setting& setting, const Json& config, const std::string& place) {
    for (const std::string& key : setting.keys) {
        const Json* found = Find(config, key);
        if (!found || found->is_null()) continue;
        const std::string text = ValueText(*found, "config.json: " + key);
        if (setting.values.empty()) return text;
        if (const auto it = setting.values.find(text); it != setting.values.end()) return it->second;
        std::string known;
        for (const auto& [value, unused] : setting.values) known += (known.empty() ? "" : ", ") + value;
        throw std::invalid_argument("config.json: " + key + " is " + text + "; for " + place + " the layout knows " + known);
    }
    if (setting.value) return *setting.value;
    throw std::invalid_argument("config.json has no " + setting.keys.front() + ", which " + place + " needs");
}

std::string WithBlock(std::string name, size_t block) {
    static constexpr std::string_view kBlock = "{block}";
    if (const size_t at = name.find(kBlock); at != std::string::npos) name.replace(at, kBlock.size(), std::to_string(block));
    return name;
}

Json ReadConfig(const std::string& config_json) {
    Json config = Json::parse(config_json);
    if (!config.is_object()) throw std::invalid_argument("config.json is not an object");
    return config;
}

struct Layouts {
    std::mutex mutex;
    std::shared_ptr<const std::vector<Layout>> all;
};

Layouts& Current() {
    static Layouts layouts;
    return layouts;
}

void AddShipped(std::vector<Layout>& layouts) {
    const size_t own = layouts.size();
    for (size_t i = 0; i < kShippedCount; ++i) {
        Layout layout;
        std::string error;
        if (!Read(kShipped[i].json, layout, error)) {
            spdlog::error("Model layout {}: {}", kShipped[i].file, error);
            continue;
        }
        const auto end = layouts.begin() + static_cast<std::ptrdiff_t>(own);
        if (std::any_of(layouts.begin(), end, [&](const Layout& mine) { return mine.name == layout.name; })) continue;
        layout.source = "built in";
        layouts.push_back(std::move(layout));
    }
}

}  // namespace

bool Read(std::string_view json, Layout& layout, std::string& error) {
    try {
        const Json file = Json::parse(json);
        KnownKeys(file, "the layout", {"format", "name", "reads", "requires", "graph", "weights"});
        if (const std::string format = Text(file, "format", "the layout"); format != "cyxwiz-model-layout-v1")
            throw std::invalid_argument("the format \"" + format + "\"; this version reads cyxwiz-model-layout-v1");
        Layout read;
        read.name = Text(file, "name", "the layout");
        const auto weights = file.find("weights");
        if (weights == file.end() || !weights->is_object() || weights->empty())
            throw std::invalid_argument("the layout has no \"weights\"");
        for (const auto& [parameter, value] : weights->items())
            read.weights.emplace(parameter, ReadEntry(value, "weights \"" + parameter + "\""));
        if (const auto reads = file.find("reads"); reads != file.end()) read.reads = Texts(*reads, "\"reads\"");
        if (const auto conditions = file.find("requires"); conditions != file.end()) {
            if (!conditions->is_object()) throw std::invalid_argument("\"requires\" is not an object");
            for (const auto& [key, allowed] : conditions->items())
                read.conditions.emplace(key, Texts(allowed, "requires \"" + key + "\""));
        }
        if (const auto graph = file.find("graph"); graph != file.end()) {
            if (!graph->is_array() || graph->empty()) throw std::invalid_argument("\"graph\" is not a list of nodes");
            for (const Json& part : *graph)
                read.graph.push_back(ReadPart(part, "graph " + std::to_string(read.graph.size() + 1)));
        }
        layout = std::move(read);
        return true;
    } catch (const std::exception& reason) {
        error = reason.what();
        return false;
    }
}

bool BuildGraph(const Layout& layout, const std::string& config_json, std::string& graph_json, std::string& error) {
    try {
        const Json config = ReadConfig(config_json);
        if (layout.graph.empty()) throw std::invalid_argument("the layout " + layout.name + " has no graph");
        for (const auto& [key, allowed] : layout.conditions) {
            const Json* found = Find(config, key);
            if (!found) continue;
            const std::string text = found->is_string() ? found->get<std::string>() : found->dump();
            if (std::find(allowed.begin(), allowed.end(), text) == allowed.end())
                throw std::invalid_argument("config.json: " + key + " is " + text + ", which the layout " + layout.name +
                                            " does not build");
        }

        Json graph = gui::detail::CreateSerializedGraphDocument("2.1");
        graph["nodes"] = Json::array();
        graph["links"] = Json::array();
        std::map<std::string, gui::MLNode> made;
        std::string last;
        int next_node = 1, next_pin = 1;
        const auto add = [&](const Node& node, size_t block) {
            const std::string name = WithBlock(node.name, block);
            const std::string here = "the node " + name;
            gui::MLNode created = gui::CreateGraphNode(TypeOf(node.type, here), name, next_node, next_pin);
            if (made.size() >= kMostNodes) throw std::invalid_argument("more than " + std::to_string(kMostNodes) + " nodes");
            Json parameters = Json::object();
            for (const auto& [key, setting] : node.settings) parameters[key] = Value(setting, config, here + "'s " + key);
            graph["nodes"].push_back({{"id", created.id}, {"type", static_cast<int>(created.type)}, {"name", name},
                                      {"category", static_cast<int>(created.category)}, {"description", ""},
                                      {"pos_x", 240.0 * double(made.size())}, {"pos_y", 0.0},
                                      {"parameters", std::move(parameters)}});
            std::vector<Source> from = node.from.value_or(last.empty() ? std::vector<Source>{} : std::vector<Source>{{last, {}}});
            if (from.size() > created.inputs.size())
                throw std::invalid_argument(here + " has " + std::to_string(created.inputs.size()) + " inputs");
            for (size_t input = 0; input < from.size(); ++input) {
                const std::string source = WithBlock(from[input].node, block);
                const auto before = made.find(source);
                if (before == made.end()) throw std::invalid_argument(here + " follows " + source + ", which is not before it");
                const auto& pins = before->second.outputs;
                const auto pin = std::find_if(pins.begin(), pins.end(), [&](const gui::NodePin& one) {
                    return from[input].pin.empty() || one.name == from[input].pin;
                });
                if (pin == pins.end()) throw std::invalid_argument(source + " has no output " + from[input].pin);
                graph["links"].push_back({{"id", graph["links"].size() + 1}, {"from_node", before->second.id},
                                          {"from_pin_index", pin - pins.begin()}, {"to_node", created.id},
                                          {"to_pin_index", input}, {"link_type", 0}});
            }
            if (!made.emplace(name, std::move(created)).second) throw std::invalid_argument("two nodes are named " + name);
            last = name;
        };
        for (const Part& part : layout.graph) {
            size_t times = 1;
            if (part.repeat) {
                const std::string text = Value(*part.repeat, config, "the number of blocks");
                size_t read = 0;
                if (!text.empty() && text.find_first_not_of("0123456789") == std::string::npos && text.size() < 7)
                    read = std::stoul(text);
                if (read == 0) throw std::invalid_argument("config.json: " + text + " blocks");
                times = read;
            }
            for (size_t block = 0; block < times; ++block)
                for (const Node& node : part.nodes) add(node, block);
        }
        graph_json = graph.dump();
        return true;
    } catch (const std::exception& reason) {
        error = reason.what();
        return false;
    }
}

const Layout* ForModel(const std::vector<Layout>& layouts, const std::string& config_json) {
    const Json config = Json::parse(config_json, nullptr, false);
    const auto type = config.is_object() ? config.find("model_type") : config.end();
    if (!config.is_object() || type == config.end() || !type->is_string()) return nullptr;
    const std::string name = type->get<std::string>();
    const auto found = std::find_if(layouts.begin(), layouts.end(), [&](const Layout& layout) {
        return !layout.graph.empty() && std::find(layout.reads.begin(), layout.reads.end(), name) != layout.reads.end();
    });
    return found == layouts.end() ? nullptr : &*found;
}

std::shared_ptr<const std::vector<Layout>> All() {
    auto& current = Current();
    const std::lock_guard lock(current.mutex);
    if (!current.all) {
        std::vector<Layout> layouts;
        AddShipped(layouts);
        current.all = std::make_shared<const std::vector<Layout>>(std::move(layouts));
    }
    return current.all;
}

void SetUserFolder(const std::filesystem::path& folder, std::vector<std::string>* problems) {
    std::vector<std::filesystem::path> files;
    std::error_code ec;
    for (std::filesystem::directory_iterator it(folder, ec), end; !ec && it != end; it.increment(ec))
        if (it->path().extension() == ".json") files.push_back(it->path());
    std::sort(files.begin(), files.end());

    std::vector<Layout> layouts;
    for (const auto& path : files) {
        const auto utf8 = path.filename().u8string();
        const std::string name(utf8.begin(), utf8.end());
        std::ifstream file(path, std::ios::binary);
        const std::string text{std::istreambuf_iterator<char>(file), {}};
        Layout layout;
        std::string error;
        if (!Read(text, layout, error)) {
            spdlog::warn("Model layout {} is left out: {}", name, error);
            if (problems) problems->push_back(name + ": " + error);
            continue;
        }
        layout.source = name;
        layouts.push_back(std::move(layout));
    }
    AddShipped(layouts);
    auto& current = Current();
    const std::lock_guard lock(current.mutex);
    current.all = std::make_shared<const std::vector<Layout>>(std::move(layouts));
}

}  // namespace cyxwiz::model_layout
