#include "graph_document.h"

#include <unordered_map>

#include "data_input_parameters.h"
#include "data_parts.h"
#include "extension_node_document.h"
#include "fitted_state_link.h"
#include "graph_node_factory.h"
#include "graph_pin_identity.h"
#include "pipeline_runtime_capabilities.h"
#include "../gui/node_import_guardrails.h"

#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <stdexcept>

namespace gui {

namespace {

bool TryReadSerializedNodeType(const nlohmann::json& node_json,
                                      NodeType& node_type) {
    if (!node_json.contains("type") || !node_json["type"].is_number_integer()) {
        spdlog::error("Serialized node '{}' is missing an integer node type",
                      node_json.value("name", "<unnamed>"));
        return false;
    }

    const int type_value = node_json["type"].get<int>();
    if (type_value < 0 || type_value >= static_cast<int>(NodeType::Unknown)) {
        spdlog::error("Serialized node '{}' has unsupported node type id {}",
                      node_json.value("name", "<unnamed>"),
                      type_value);
        return false;
    }

    node_type = static_cast<NodeType>(type_value);
    return true;
}

// Plot node types retired in TOFIX134 P2 (the single Plot node replaced
// them); nullptr for any other type.
const char* RetiredPlotNodeName(NodeType type) {
    switch (type) {
        case NodeType::BarChart: return "Bar Chart";
        case NodeType::VisualizeData: return "Visualizer";
        case NodeType::LinePlot: case NodeType::ScatterPlot: case NodeType::Histogram:
        case NodeType::PieChart: case NodeType::AreaPlot: case NodeType::BoxPlot:
        case NodeType::ViolinPlot: case NodeType::ErrorBarPlot: case NodeType::StepPlot:
        case NodeType::HexbinPlot: case NodeType::Heatmap: case NodeType::ContourPlot:
        case NodeType::Imshow: case NodeType::Plot3D: case NodeType::Scatter3D:
        case NodeType::SurfacePlot: case NodeType::WireframePlot: case NodeType::PolarPlot:
        case NodeType::QuiverPlot: case NodeType::StreamPlot: case NodeType::SpectrogramPlot:
        case NodeType::NetworkGraph: return "plot template";
        default: return nullptr;
    }
}

bool HasParamValue(const std::map<std::string, std::string>& params,
                          const std::string& key) {
    auto it = params.find(key);
    return it != params.end() && !it->second.empty();
}

void CopyLegacyParamIfMissing(std::map<std::string, std::string>& params,
                                     const std::string& canonical_key,
                                     const std::string& legacy_key) {
    if (HasParamValue(params, canonical_key) ||
        !HasParamValue(params, legacy_key)) {
        return;
    }
    params[canonical_key] = params[legacy_key];
}

std::string FirstCsvToken(const std::string& value) {
    const size_t comma = value.find(',');
    std::string token = value.substr(0, comma);
    const size_t start = token.find_first_not_of(" \t");
    if (start == std::string::npos) {
        return "";
    }
    const size_t end = token.find_last_not_of(" \t");
    return token.substr(start, end - start + 1);
}

void CopyLegacyColumnIfMissing(std::map<std::string, std::string>& params,
                                      const std::string& canonical_key,
                                      const std::string& legacy_key) {
    if (HasParamValue(params, canonical_key) ||
        !HasParamValue(params, legacy_key)) {
        return;
    }
    const std::string token = FirstCsvToken(params[legacy_key]);
    if (!token.empty()) {
        params[canonical_key] = token;
    }
}

bool ResolveSavedGraphLinkPins(const nlohmann::json& link_json,
                                      const MLNode* from_node,
                                      const MLNode* to_node,
                                      bool preserve_legacy_data_validator_outputs,
                                      bool preserve_legacy_evaluation_table_inputs,
                                      bool preserve_legacy_classical_tree_pins,
                                      NodeLink& link) {
    if (!from_node || !to_node) {
        spdlog::warn(
            "Skipping saved graph link {} ({} -> {}): referenced node is missing",
            link.id,
            link.from_node,
            link.to_node);
        return false;
    }

    if (preserve_legacy_evaluation_table_inputs &&
        detail::IsLegacySplitInputEvaluationNode(to_node->type)) {
        spdlog::warn(
            "Skipping saved graph link {} ({} -> {}): legacy '{}' used split "
            "prediction/label inputs that cannot be inferred as the required "
            "Dataset table; reconnect one table containing both configured columns",
            link.id,
            link.from_node,
            link.to_node,
            to_node->name);
        return false;
    }

    if (preserve_legacy_classical_tree_pins &&
        detail::IsLegacySplitInputTreeTrainer(to_node->type) &&
        link_json.contains("to_pin_index") &&
        link_json["to_pin_index"].is_number_integer() &&
        link_json["to_pin_index"].get<int>() == 1) {
        spdlog::warn(
            "Skipping saved graph link {} ({} -> {}): legacy '{}' used a "
            "separate Labels input that cannot be inferred as a target column "
            "inside the required Dataset table; reconnect one table and set "
            "target_col",
            link.id,
            link.from_node,
            link.to_node,
            to_node->name);
        return false;
    }

    if (preserve_legacy_evaluation_table_inputs &&
        from_node->type == NodeType::ROCCurveNode &&
        link_json.contains("from_pin_index") &&
        link_json["from_pin_index"].is_number_integer() &&
        link_json["from_pin_index"].get<int>() == 1) {
        spdlog::warn(
            "Skipping saved graph link {} ({} -> {}): legacy ROC AUC output "
            "is now the 'auc' column in the Curve table",
            link.id,
            link.from_node,
            link.to_node);
        return false;
    }

    int from_pin_index = 0;
    const bool legacy_data_validator_source =
        preserve_legacy_data_validator_outputs &&
        from_node->type == NodeType::DataValidator;
    const bool legacy_classical_tree_source =
        preserve_legacy_classical_tree_pins &&
        detail::IsLegacySplitInputTreeTrainer(from_node->type);
    const bool source_pin_resolved = legacy_data_validator_source
        ? detail::ResolveLegacyDataValidatorOutputPinIndex(
              link_json, from_pin_index)
        : legacy_classical_tree_source
            ? detail::ResolveLegacyClassicalTreeOutputPinIndex(
                  link_json, from_pin_index)
            : detail::ResolveSerializedPinIndex(
                  link_json, "from_pin_index", from_node->outputs.size(),
                  from_pin_index);
    if (!source_pin_resolved) {
        const std::string saved_index = link_json.contains("from_pin_index")
            ? link_json["from_pin_index"].dump()
            : "legacy default 0";
        if (legacy_data_validator_source) {
            spdlog::warn(
                "Skipping saved graph link {} ({} -> {}): legacy DataValidator "
                "output index {} is not a runtime artifact; only Issues "
                "(legacy index 2) can be migrated",
                link.id,
                link.from_node,
                link.to_node,
                saved_index);
            return false;
        }
        if (legacy_classical_tree_source) {
            spdlog::warn(
                "Skipping saved graph link {} ({} -> {}): legacy tree Model "
                "output index {} was not a runtime artifact; only Predictions "
                "(legacy index 1) can be migrated to the Dataset output",
                link.id,
                link.from_node,
                link.to_node,
                saved_index);
            return false;
        }
        spdlog::warn(
            "Skipping saved graph link {} ({} -> {}): source pin index {} is invalid "
            "for node '{}' ({} outputs)",
            link.id,
            link.from_node,
            link.to_node,
            saved_index,
            from_node->name,
            from_node->outputs.size());
        return false;
    }

    int to_pin_index = 0;
    if (!detail::ResolveSerializedPinIndex(
            link_json, "to_pin_index", to_node->inputs.size(), to_pin_index)) {
        const std::string saved_index = link_json.contains("to_pin_index")
            ? link_json["to_pin_index"].dump()
            : "legacy default 0";
        spdlog::warn(
            "Skipping saved graph link {} ({} -> {}): target pin index {} is invalid "
            "for node '{}' ({} inputs)",
            link.id,
            link.from_node,
            link.to_node,
            saved_index,
            to_node->name,
            to_node->inputs.size());
        return false;
    }

    link.from_pin = from_node->outputs[from_pin_index].id;
    link.to_pin = to_node->inputs[to_pin_index].id;
    return true;
}

}  // namespace

bool RejectDenseEncodedSequencePlaceholder(const MLNode& node,
                                                  const std::string& source) {
    std::string matched_marker;
    if (!detail::IsDenseEncodedSequencePlaceholder(node, matched_marker)) {
        return false;
    }

    spdlog::error("{} node '{}' is encoded as Dense but matches sequence/NER "
                  "placeholder marker '{}'; import requires a first-class "
                  "supported node type instead of erasing the original identity",
                  source,
                  node.name,
                  matched_marker);
    return true;
}

void MigrateLegacyNodeParameters(NodeType type,
                                 std::map<std::string, std::string>& params) {
    cyxwiz::CanonicalizePipelineParameterAliases(type, params);
    switch (type) {
        case NodeType::DataInput:
            cyxwiz::MigrateDataInputFormatAliases(params);
            break;
        case NodeType::ExportCSV:
        case NodeType::ExportParquet:
        case NodeType::ExportJSON:
        case NodeType::DataOutput:
            // Saved before path_base existed: relative outputs meant the exports
            // folder. Make that explicit so reopening never moves an output.
            if (params.find("path_base") == params.end()) params["path_base"] = "exports";
            break;
        case NodeType::TimeSeriesWindow:
            CopyLegacyColumnIfMissing(params, "value_col", "target_column");
            CopyLegacyColumnIfMissing(params, "value_col", "column");
            CopyLegacyColumnIfMissing(params, "value_col", "columns");
            CopyLegacyParamIfMissing(params, "input_width", "window_size");
            CopyLegacyParamIfMissing(params, "shift", "forecast_horizon");
            break;

        case NodeType::TimeSeriesFeatures:
            CopyLegacyColumnIfMissing(params, "value_col", "columns");
            CopyLegacyParamIfMissing(params, "lag_values", "lag_features");
            CopyLegacyParamIfMissing(params, "lag_values", "lag_periods");
            CopyLegacyParamIfMissing(params, "rolling_windows", "rolling_window");
            CopyLegacyParamIfMissing(params, "rolling_aggregations", "rolling_features");
            break;

        case NodeType::Differencing:
            CopyLegacyColumnIfMissing(params, "value_col", "column");
            CopyLegacyColumnIfMissing(params, "value_col", "columns");
            CopyLegacyColumnIfMissing(params, "value_col", "target_column");
            break;

        default:
            break;
    }
}

}  // namespace gui

namespace cyxwiz {

bool ReadLoadableNodeType(const nlohmann::json& node_json, gui::NodeType& node_type, std::string& error) {
    using namespace gui;
    if (!TryReadSerializedNodeType(node_json, node_type)) {
        error = "node '" + node_json.value("name", std::string("<unnamed>")) + "' has an unsupported type";
        return false;
    }
    if (const char* retired = RetiredPlotNodeName(node_type)) {
        error = "node '" + node_json.value("name", std::string("<unnamed>")) + "' is a " + retired +
                " node, which the Plot node replaced: remove it from the file or rebuild the graph with "
                "a Plot node (its window picks the plot type)";
        return false;
    }
    if (node_type == NodeType::DatasetInput) {
        error = "node '" + node_json.value("name", std::string("<unnamed>")) +
                "' is a Dataset Input node, which the Data Input node replaced: remove it from the file or "
                "rebuild the graph with a Data Input node (double-click it, pick the data, Apply)";
        return false;
    }
    if (node_type == NodeType::TensorReshape) {
        error = "node '" + node_json.value("name", std::string("<unnamed>")) +
                "' is a Tensor Reshape node, which the Reshape node replaced: remove it from the file or "
                "rebuild the graph with a Reshape node";
        return false;
    }
    if (node_type == NodeType::Bidirectional) {
        error = "node '" + node_json.value("name", std::string("<unnamed>")) +
                "' is a Bidirectional node, which the recurrent layers' bidirectional setting replaced: "
                "remove it from the file or use LSTM/GRU/RNN with bidirectional = true";
        return false;
    }
    // TOFIX140 image transforms: the bundle nodes were retired for the
    // single transforms; a saved one is refused with what replaced it.
    if (node_type == NodeType::Augmentation || node_type == NodeType::GeometricTransform ||
        node_type == NodeType::ColorTransform || node_type == NodeType::ImagePreprocessor) {
        const char* replaced =
            node_type == NodeType::Augmentation
                ? "an Augmentation node, which the image transform nodes (Random Crop, flips, Image Rotate, "
                  "Color Jitter...) and Augmentation Preset replaced"
            : node_type == NodeType::GeometricTransform
                ? "a Geometric Transform node, which Random Crop, Image Rotate and Horizontal / Vertical Flip "
                  "replaced"
            : node_type == NodeType::ColorTransform
                ? "a Color Transform node, which Color Jitter replaced"
                : "an Image Preprocessor node, which Resize and Normalize replaced";
        error = "node '" + node_json.value("name", std::string("<unnamed>")) + "' is " + replaced +
                ": remove it from the file or rebuild that step with those nodes";
        return false;
    }
    if (node_type == NodeType::HuggingFaceDataset) {
        error = "node '" + node_json.value("name", std::string("<unnamed>")) +
                "' is a Hugging Face Dataset node, which was removed: remove it from the file and load "
                "the data with a Data Input node (double-click it, pick the files, Apply)";
        return false;
    }
    if (node_type == NodeType::KaggleDataset) {
        error = "node '" + node_json.value("name", std::string("<unnamed>")) +
                "' is a Kaggle Dataset node, which was removed: remove it from the file and load "
                "the data with a Data Input node (double-click it and choose Kaggle as its source)";
        return false;
    }
    if (node_type == NodeType::HDF5Dataset) {
        error = "node '" + node_json.value("name", std::string("<unnamed>")) +
                "' is an HDF5 Reader node, which Data Input replaced: remove it from the file or rebuild "
                "that step with a Data Input (it loads a dataset of an HDF5 file)";
        return false;
    }
    if (node_type == NodeType::AudioInput || node_type == NodeType::AudioFolderDataset) {
        error = "node '" + node_json.value("name", std::string("<unnamed>")) + "' is an " +
                (node_type == NodeType::AudioInput ? "Audio Input" : "Audio Folder") +
                " node, which Data Input replaced: remove it from the file and load the recordings with a Data "
                "Input (double-click it, pick the folder or the CSV that lists them, Apply)";
        return false;
    }
    // The Audio Augmentation node before TOFIX251 251.9 (noise_level, time_stretch,
    // pitch_shift; it never trained): its settings do not map onto the node's
    // probabilities and dB ranges, so the node is refused, not converted.
    if (node_type == NodeType::AudioAugmentation) {
        for (const char* key : {"parameters", "params"}) {
            const auto held = node_json.find(key);
            if (held == node_json.end() || !held->is_object()) continue;
            for (const char* old : {"noise_level", "time_stretch", "pitch_shift"}) {
                if (!held->contains(old)) continue;
                error = "node '" + node_json.value("name", std::string("<unnamed>")) +
                        "' is an Audio Augmentation node from an earlier Engine (it holds " + old +
                        "), whose noise, time stretch and pitch shift were removed: remove it from the file and "
                        "add a new Audio Augmentation node (gain, noise at an SNR, frequency and time masks)";
                return false;
            }
        }
    }
    // The four fixed pins of recordings with their texts, before the Data Loader
    // saved a list of pins: opened without one, its links would start at others.
    if (node_type == NodeType::DataLoader) {
        for (const char* key : {"parameters", "params"}) {
            const auto held = node_json.find(key);
            if (held == node_json.end() || !held->is_object() || !held->contains("batch_parts") || held->contains(cyxwiz::kPinsParameter)) continue;
            error = "node '" + node_json.value("name", std::string("<unnamed>")) +
                    "' is a Data Loader from an earlier Engine (it holds batch_parts), whose four pins its own list of pins replaced: in the file, "
                    "put \"pins\" in the place of \"batch_parts\", with the names of your file's columns in the brackets: \"text: text(text); "
                    "speaker: category(speaker); audio: sound(audio); durations: number_list(durations) as=int32\". In this order every link "
                    "stays where it was";
            return false;
        }
    }
    if (node_type == NodeType::SelfAttention) {
        error = "node '" + node_json.value("name", std::string("<unnamed>")) +
                "' is a Self Attention node, which Multi-Head Attention replaced: remove it from the file "
                "or rebuild the graph with a Multi-Head Attention node";
        return false;
    }
    if (node_type == NodeType::SharedEncoder || node_type == NodeType::SiameseBranch) {
        error = "node '" + node_json.value("name", std::string("<unnamed>")) + "' is a " +
                (node_type == NodeType::SharedEncoder ? "Shared Encoder" : "Siamese Branch") +
                " node. Shared Encoder / Siamese Branch were retired: metric-learning losses run the "
                "model once over the stacked batch; connect the encoder layers straight to the loss";
        return false;
    }
    // TOFIX195 S4.3: the native PPO graph replaced the RL sketch nodes
    if (node_type == NodeType::GymEnvironment || node_type == NodeType::ReplayBufferNode ||
        node_type == NodeType::PolicyNetwork || node_type == NodeType::ValueNetwork ||
        node_type == NodeType::RLTraining) {
        const char* replaced =
            node_type == NodeType::GymEnvironment     ? "a Gym Environment node, which Environment replaced"
            : node_type == NodeType::ReplayBufferNode ? "a Replay Buffer node, which PPO does not use"
            : node_type == NodeType::PolicyNetwork
                ? "a Policy Network node, which layer nodes ending in a Policy Head replaced"
            : node_type == NodeType::ValueNetwork
                ? "a Value Network node, which layer nodes ending in a Value Head replaced"
                : "an RL Training node, which PPO replaced";
        error = "node '" + node_json.value("name", std::string("<unnamed>")) + "' is " + replaced +
                ": remove it from the file or rebuild the graph from the PPO pattern";
        return false;
    }
    return true;
}

bool BuildGraphDocument(const nlohmann::json& document, const nlohmann::json& content,
                        const GraphDocumentLoadOptions& options, GraphDocument& out, std::string& error) {
    using namespace gui;
    out = {};
    try {
        const bool preserve_legacy_data_boundary = detail::PreserveLegacyDataBoundaryPins(document);
        const bool preserve_legacy_data_validator_outputs = detail::PreserveLegacyDataValidatorOutputs(document);
        const bool preserve_legacy_evaluation_table_inputs = detail::PreserveLegacyEvaluationTableInputs(document);
        const bool preserve_legacy_classical_tree_pins = detail::PreserveLegacyClassicalTreeTablePins(document);
        if (preserve_legacy_data_boundary) {
            spdlog::warn(
                "Loading an unversioned/legacy data boundary without changing its pins or links. Use the Data Split migration action to adopt Dataset v2 explicitly.");
        }

        // CreateGraphNode owns the pin contract; saved ids replace its node ids.
        int next_node_id = 1;
        int next_pin_id = 1;
        int max_node_id = 0;
        int max_link_id = 0;
        out.nodes.reserve(content["nodes"].size());
        for (const auto& node_json : content["nodes"]) {
            NodeType node_type = NodeType::Unknown;
            if (!ReadLoadableNodeType(node_json, node_type, error)) return false;

            const int saved_node_id = node_json.at("id").get<int>();
            const std::string saved_node_name = node_json.at("name").get<std::string>();
            MLNode node;
            if (node_type == NodeType::PluginCustom) {
                // Identified by the saved type id, never by the display name.
                std::string reason;
                if (!cyxwiz::ReadExtensionNode(node_json, next_node_id, next_pin_id, node, reason)) {
                    error = "node '" + saved_node_name + "': " + reason;
                    return false;
                }
            } else {
                node = CreateGraphNode(node_type, saved_node_name, next_node_id, next_pin_id);
            }
            node.id = saved_node_id;
            node.name = saved_node_name;
            node.description = node_json.value("description", std::string{});
            if (node_json.contains("parameters")) {
                node.parameters = node_json["parameters"].get<std::map<std::string, std::string>>();
            }
            MigrateLegacyNodeParameters(node.type, node.parameters);
            if (RejectDenseEncodedSequencePlaceholder(node, "Saved graph")) {
                error = "node '" + node.name + "' is a Dense standing in for a sequence placeholder";
                return false;
            }

            if (node.type == NodeType::DataInput || node.type == NodeType::DataSplit ||
                node.type == NodeType::DataLoader) {
                RebuildDataBoundaryPins(node, preserve_legacy_data_boundary, next_pin_id);
            }
            // Before links are restored by pin index: a node with several named
            // inputs (a SQL step) needs their pins to exist.
            (void)SyncNamedInputPins(node, next_pin_id);
            // A node in Transform Only takes its State as input 1 (TOFIX253).
            (void)cyxwiz::SyncFittedStatePins(node, next_pin_id);

            max_node_id = std::max(max_node_id, node.id);
            out.nodes.push_back(std::move(node));
        }

        if (options.restore_extra_pins) options.restore_extra_pins(out.nodes, next_pin_id);

        // Index after pin restoration, which can change the vector. Keep
        // the first match for each saved ID, like the former linear scan.
        std::unordered_map<int, const MLNode*> by_id;
        by_id.reserve(out.nodes.size());
        for (const auto& node : out.nodes) by_id.emplace(node.id, &node);
        const auto find_loaded_node = [&by_id](int node_id) -> const MLNode* {
            const auto it = by_id.find(node_id);
            return it == by_id.end() ? nullptr : it->second;
        };

        out.links.reserve(content["links"].size());
        for (const auto& link_json : content["links"]) {
            NodeLink link;
            link.id = link_json.at("id").get<int>();
            link.from_node = link_json.at("from_node").get<int>();
            link.to_node = link_json.at("to_node").get<int>();
            if (!ResolveSavedGraphLinkPins(link_json, find_loaded_node(link.from_node),
                                           find_loaded_node(link.to_node), preserve_legacy_data_validator_outputs,
                                           preserve_legacy_evaluation_table_inputs,
                                           preserve_legacy_classical_tree_pins, link)) {
                if (options.strict_links) {
                    throw std::runtime_error("invalid link " + std::to_string(link.id) +
                                             " (its pins do not exist on the loaded nodes)");
                }
                continue;
            }
            if (link_json.contains("link_type")) {
                link.type = static_cast<LinkType>(link_json["link_type"].get<int>());
            }
            max_link_id = std::max(max_link_id, link.id);
            out.links.push_back(link);
        }

        out.next_node_id = max_node_id + 1;
        out.next_link_id = max_link_id + 1;
        out.next_pin_id = next_pin_id;
        const bool restored = graph_pins::Restore(content, out);
        if (restored && !preserve_legacy_data_boundary) {
            // RebuildDataBoundaryPins annotates a migrated node. Adding the same
            // marker to an unmodified v2 node changes the recorded model hash.
            for (size_t i = 0; i < out.nodes.size(); ++i) {
                auto& node = out.nodes[i];
                if (node.type != NodeType::DataInput && node.type != NodeType::DataSplit &&
                    node.type != NodeType::DataLoader) continue;
                const auto& saved = content.at("nodes")[i];
                if (!saved.contains("parameters") || !saved.at("parameters").contains("data_boundary_pin_contract"))
                    node.parameters.erase("data_boundary_pin_contract");
            }
        }
        return true;
    } catch (const std::exception& e) {
        error = e.what();
        return false;
    }
}

bool HasSubgraphs(const nlohmann::json& document) {
    if (document.contains("subgraphs")) return true;
    const auto nodes = document.find("nodes");
    if (nodes == document.end()) return false;
    // Type-checked: a node whose type is not a number (a pattern template's
    // node, a hand-written file) is reported by BuildGraphDocument, not thrown here
    return std::any_of(nodes->begin(), nodes->end(), [](const nlohmann::json& node) {
        const auto type = node.find("type");  // end() when node is not an object
        return type != node.end() && type->is_number_integer() &&
               type->get<int>() == static_cast<int>(gui::NodeType::Subgraph);
    });
}

bool ParseGraphDocument(const std::string& json_text, GraphDocument& out, std::string& error) {
    out = {};
    nlohmann::json root;
    try {
        root = nlohmann::json::parse(json_text);
    } catch (const std::exception& e) {
        error = std::string("the graph is not valid JSON: ") + e.what();
        return false;
    }
    if (!root.is_object() || !root.contains("nodes") || !root["nodes"].is_array() || !root.contains("links") ||
        !root["links"].is_array()) {
        error = "the graph has no nodes and links arrays";
        return false;
    }
    if (HasSubgraphs(root)) {
        error = "the graph contains subgraphs; expand them in the Engine before running it here";
        return false;
    }
    if (!BuildGraphDocument(root, root, {}, out, error)) {
        error = "the graph could not be loaded: " + error;
        return false;
    }
    return true;
}

}  // namespace cyxwiz
