#include "model_graph_compile.h"

#include "../gui/node_import_guardrails.h"
#include "graph_document.h"
#include "speaker_layers.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <exception>
#include <limits>
#include <map>
#include <string>
#include <utility>

namespace cyxwiz {

namespace {

// The graph with `shape` typed into each Data Input that has none
std::string WithInputShape(const std::string& graph_json, const std::vector<int64_t>& shape) {
    auto document = nlohmann::json::parse(graph_json, nullptr, false);
    if (!document.is_object() || !document.contains("nodes") || !document["nodes"].is_array()) return graph_json;
    for (auto& node : document["nodes"]) {
        if (!node.is_object() || !node.contains("type") || !node["type"].is_number_integer() ||
            node["type"].get<int>() != static_cast<int>(gui::NodeType::DataInput))
            continue;
        auto& parameters = node["parameters"];
        if (!parameters.contains("shape")) parameters["shape"] = nlohmann::json(shape).dump();
    }
    return document.dump();
}

// `trained`, the shape that the first layer read, as the Data Input's rows. The two differ
// for recordings, `known` as [0, values]: a Reshape in front of image layers is folded into
// what the first of them reads, [H, W, C], with as many values as the frames had.
std::vector<int64_t> RowsOf(const std::vector<int64_t>& trained, const std::vector<size_t>& known) {
    if (known.size() != 2 || known[0] != 0 || known[1] == 0 || trained.size() == 2) return trained;
    int64_t values = 1;
    for (const int64_t size : trained) {
        if (size <= 0 || values > std::numeric_limits<int64_t>::max() / size) return trained;
        values *= size;
    }
    const auto step = static_cast<int64_t>(known[1]);
    return values % step == 0 ? std::vector<int64_t>{values / step, step} : trained;
}

bool CompileAsSaved(const std::string& graph_json, TrainingConfiguration& config, std::string& error_message) {
    if (graph_json.empty()) {
        error_message = "No graph data available to rebuild model architecture";
        return false;
    }

    try {
        using json = nlohmann::json;
        const json j = json::parse(graph_json);
        // Graphs saved by the editor carry pin indices: load them with the
        // shared saved-graph loader (factory pins, parameter migrations, links
        // by pin index). Older exports without indices keep the pinless
        // reading they were written for.
        const bool has_port_indices = std::any_of(j["links"].begin(), j["links"].end(),
            [](const json& link) { return link.contains("from_pin_index") ||
                                        link.contains("to_pin_index"); });
        GraphDocument document;
        if (has_port_indices) {
            // A link that does not resolve fails the import (the editor skips it).
            GraphDocumentLoadOptions options;
            options.strict_links = true;
            std::string load_error;
            if (!BuildGraphDocument(j, j, options, document, load_error)) {
                error_message = (load_error.rfind("invalid link", 0) == 0 ? "Invalid serialized model graph link: "
                                                                            : "Could not load the model graph: ") +
                                load_error;
                return false;
            }
        } else {
            for (const auto& node_json : j["nodes"]) {
                gui::MLNode node;
                node.id = node_json["id"];
                std::string type_error;
                if (!ReadLoadableNodeType(node_json, node.type, type_error)) {
                    error_message = "Could not load the model graph: " + type_error;
                    return false;
                }
                node.name = node_json["name"];
                if (node_json.contains("parameters")) {
                    node.parameters = node_json["parameters"].get<std::map<std::string, std::string>>();
                }
                document.nodes.push_back(node);
            }
            for (const auto& link_json : j["links"]) {
                gui::NodeLink link;
                link.id = link_json["id"];
                link.from_node = link_json["from_node"];
                link.to_node = link_json["to_node"];
                link.from_pin = link_json.value("from_pin", 0);
                link.to_pin = link_json.value("to_pin", 0);
                document.links.push_back(link);
            }
        }
        const auto& nodes = document.nodes;
        const auto& links = document.links;

        // Compile graph to get layer configuration
        GraphCompiler compiler;
        config = compiler.Compile(nodes, links, true, GraphCompiler::Purpose::ModelImport);

        if (!config.is_valid) {
            error_message = "Graph compilation failed: " + config.error_message;
            return false;
        }
        return true;

    } catch (const std::exception& e) {
        error_message = std::string("Failed to parse graph: ") + e.what();
        return false;
    }
}

}  // namespace

bool KnowsInputShape(const TrainingConfiguration& config) {
    const auto& shape = config.input_shape;
    return !shape.empty() && std::find(shape.begin(), shape.end(), size_t{0}) == shape.end();
}

bool CompileModelGraph(const std::string& graph_json, TrainingConfiguration& config, std::string& error_message,
                       const std::vector<int64_t>& trained_shape) {
    const bool compiled = CompileAsSaved(graph_json, config, error_message);
    if (trained_shape.empty() || (compiled && (KnowsInputShape(config) || config.HasFields()))) return compiled;
    TrainingConfiguration again;
    std::string error;
    if (CompileAsSaved(WithInputShape(graph_json, RowsOf(trained_shape, config.input_shape)), again, error)) {
        config = std::move(again);
        error_message.clear();
        return true;
    }
    // Recordings whose frames alone are not known: the first compile says what is missing
    if (!config.input_shape.empty()) return compiled;
    config = std::move(again);
    error_message = std::move(error);
    return false;
}

std::string WithoutDatasetNames(const std::string& graph_json) {
    auto document = nlohmann::json::parse(graph_json, nullptr, false);
    if (!document.is_object() || !document.contains("nodes") || !document["nodes"].is_array()) return graph_json;
    for (auto& node : document["nodes"])
        if (node.is_object() && node.contains("parameters") && node["parameters"].is_object())
            node["parameters"].erase("dataset_name");
    return document.dump();
}

std::string WithCountedClasses(const std::string& graph_json, size_t train_classes) {
    if (train_classes == 0) return graph_json;
    auto document = nlohmann::json::parse(graph_json, nullptr, false);
    if (!document.is_object() || !document.contains("nodes") || !document["nodes"].is_array()) return graph_json;
    bool changed = false;
    for (auto& node : document["nodes"]) {
        if (!node.is_object() || !node.contains("type") || !node["type"].is_number_integer() ||
            node["type"].get<int>() != static_cast<int>(gui::NodeType::CosineDense))
            continue;
        auto& parameters = node["parameters"];
        if (parameters.is_object() && parameters.value(kCosineClassesParameter, std::string("train")) == kCosineClassesTyped)
            continue;
        parameters[kCosineClassesParameter] = kCosineClassesTyped;
        parameters[kCosineClassCountParameter] = std::to_string(train_classes);
        changed = true;
    }
    return changed ? document.dump() : graph_json;
}

}  // namespace cyxwiz
