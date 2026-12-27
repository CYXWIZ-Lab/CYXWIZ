#pragma once

#include "../model_format.h"
#include "cyxmodel_archive.h"
#include <nlohmann/json.hpp>
#include <string>
#include <vector>
#include <map>
#include <fstream>
#include <filesystem>
#include <functional>

namespace cyxwiz {
namespace formats {

// The serving metadata and text assets accompanying one verified model.
// No tensor payloads or references into the archive survive extraction.
struct CyxModelServingAssets {
    ProbeResult metadata;
    std::string tokenizer_config, tokenizer_vocab, tokenizer_model;
    std::string token_vocab, pos_vocab, tag_vocab;
};

// A weight to write. Its bytes are asked for when they are needed, more than once, and let go after each use.
struct CyxModelWeight {
    std::vector<int64_t> shape;
    TensorDType dtype = TensorDType::Float32;
    std::function<std::vector<uint8_t>()> bytes;
};
using CyxModelWeights = std::map<std::string, CyxModelWeight>;

/**
 * CyxModel format handler
 *
 * The .cyxmodel format is a CYXW v3 binary package (or legacy directory) containing:
 * - manifest.json: Model metadata and version info
 * - graph.cyxgraph: Node graph definition (JSON)
 * - config.json: Training configuration
 * - history.json: Training history (optional)
 * - weights/: Directory containing binary tensor files
 *   - manifest.json: Tensor metadata
 *   - layer0_weight.bin, layer0_bias.bin, etc.
 * - optimizer/: Directory containing optimizer state (optional)
 *   - state.json: Optimizer configuration
 *   - momentum.bin, etc.
 */
class CyxModelFormat {
public:
    CyxModelFormat() = default;
    ~CyxModelFormat() = default;

    /**
     * Create a .cyxmodel archive from components
     * @param output_path Path to output .cyxmodel file
     * @param manifest Model manifest
     * @param graph_json Node graph as JSON string
     * @param config Training configuration
     * @param history Training history (optional)
     * @param weights Map of parameter_name -> tensor data
     * @param optimizer_state Optimizer state tensors (optional)
     * @param options Export options
     * @return true on success
     */
    bool Create(
        const std::string& output_path,
        const ModelManifest& manifest,
        const std::string& graph_json,
        const TrainingConfig& config,
        const TrainingHistory* history,
        const std::map<std::string, std::vector<uint8_t>>& weights,
        const std::map<std::string, std::vector<int64_t>>& weight_shapes,
        const std::map<std::string, std::vector<uint8_t>>* optimizer_state,
        const ExportOptions& options,
        const std::map<std::string, TensorDType>* weight_dtypes = nullptr
    );

    // The same, holding one weight at a time
    bool Create(
        const std::string& output_path,
        const ModelManifest& manifest,
        const std::string& graph_json,
        const TrainingConfig& config,
        const TrainingHistory* history,
        const CyxModelWeights& weights,
        const std::map<std::string, std::vector<uint8_t>>* optimizer_state,
        const ExportOptions& options
    );

    // What a package says it holds: everything but the weights' and the optimizer's values
    bool ReadContents(const std::string& input_path, ModelManifest& manifest, std::string& graph_json,
                      TrainingConfig& config, WeightsManifest& weights);
    // Its weights one at a time, in Float32 where it keeps 16 bits, each checked against its SHA-256 and against
    // `weights`. False with the reason in GetLastError, also for a weight that `weights` names and the file lacks.
    bool ReadWeights(const std::string& input_path, const WeightsManifest& weights,
                     const std::function<void(const TensorMeta& weight, std::vector<uint8_t>&& data)>& take);

    /**
     * Extract and read a .cyxmodel archive
     * @param input_path Path to .cyxmodel file
     * @param manifest Output manifest
     * @param graph_json Output graph JSON
     * @param config Output training config
     * @param history Output training history (optional)
     * @param weights Output weights map
     * @param weight_shapes Output weight shapes
     * @param optimizer_state Output optimizer state (optional)
     * @param options Import options
     * @return true on success
     */
    bool Extract(
        const std::string& input_path,
        ModelManifest& manifest,
        std::string& graph_json,
        TrainingConfig& config,
        TrainingHistory* history,
        std::map<std::string, std::vector<uint8_t>>& weights,
        std::map<std::string, std::vector<int64_t>>& weight_shapes,
        std::map<std::string, std::vector<uint8_t>>* optimizer_state,
        const ImportOptions& options,
        std::map<std::string, TensorDType>* weight_dtypes = nullptr,
        CyxModelServingAssets* serving = nullptr
    );


    // Validate/extract one captured inventory without reopening a conversion source.
    bool Extract(
        const std::map<std::string, std::vector<uint8_t>>& files,
        ModelManifest& manifest,
        std::string& graph_json,
        TrainingConfig& config,
        TrainingHistory* history,
        std::map<std::string, std::vector<uint8_t>>& weights,
        std::map<std::string, std::vector<int64_t>>& weight_shapes,
        std::map<std::string, std::vector<uint8_t>>* optimizer_state,
        const ImportOptions& options,
        std::map<std::string, TensorDType>* weight_dtypes = nullptr
    );

    /**
     * Probe a .cyxmodel file for metadata without full extraction
     * @param input_path Path to .cyxmodel file
     * @return ProbeResult with metadata
     */
    // Optional graph bytes come from the same inventory as the metadata.
    // `check_all` also reads the weights, to see that no byte of them changed;
    // without it a package says what it holds at once, whatever its size.
    ProbeResult Probe(const std::string& input_path, std::string* graph_json = nullptr, bool check_all = false);

    /**
     * Extract only the graph JSON from a .cyxmodel file
     * @param input_path Path to .cyxmodel file
     * @return Graph JSON string or empty on error
     */
    std::string ExtractGraphOnly(const std::string& input_path);

    /**
     * Extract tokenizer deployment assets from a .cyxmodel package.
     * @param input_path Path to .cyxmodel directory/archive
     * @param config_json Output tokenizer/config.json contents, if present
     * @param vocab_text Output tokenizer/vocab.txt contents, if present
     * @param model_data Output tokenizer/model.spm bytes, if present
     * @return true when at least one tokenizer asset is present
     */
    bool ExtractTextTokenizerAssets(
        const std::string& input_path,
        std::string& config_json,
        std::string& vocab_text
    );

    bool ExtractTextTokenizerAssets(
        const std::string& input_path,
        std::string& config_json,
        std::string& vocab_text,
        std::string& model_data
    );

    /**
     * Extract sequence vocabulary assets from a .cyxmodel package.
     * @param input_path Path to .cyxmodel directory/archive
     * @param token_vocab_text Output sequence/token vocabulary contents, if present
     * @param pos_vocab_text Output sequence/pos vocabulary contents, if present
     * @param tag_vocab_text Output sequence/tag vocabulary contents, if present
     * @return true when any sequence vocabulary asset is present
     */
    bool ExtractSequenceVocabularyAssets(
        const std::string& input_path,
        std::string& token_vocab_text,
        std::string& pos_vocab_text,
        std::string& tag_vocab_text
    );

    /**
     * Extract a native tree-family model artifact from a .cyxmodel package.
     * @param input_path Path to .cyxmodel directory/archive
     * @param artifact_json Output cyxwiz_tree_model JSON payload
     * @return true when tree/model.json is present
     */
    bool ExtractTreeModelArtifact(
        const std::string& input_path,
        std::string& artifact_json
    );

    // rl/policy.json of a trained RL policy; false when the package has none
    bool ExtractRLPolicy(const std::string& input_path, std::string& policy_json);

    /**
     * Get last error message
     */
    const std::string& GetLastError() const { return last_error_; }

    // JSON serialization helpers
    static nlohmann::json ManifestToJson(const ModelManifest& manifest);
    static ModelManifest JsonToManifest(const nlohmann::json& j);

    static nlohmann::json ConfigToJson(const TrainingConfig& config);
    static TrainingConfig JsonToConfig(const nlohmann::json& j);

    static nlohmann::json HistoryToJson(const TrainingHistory& history);
    static TrainingHistory JsonToHistory(const nlohmann::json& j);

    static nlohmann::json WeightsManifestToJson(const WeightsManifest& manifest);
    static WeightsManifest JsonToWeightsManifest(const nlohmann::json& j);

    // Binary tensor serialization (the weights' header: shape and dtype)
    std::vector<uint8_t> SerializeTensorWithHeader(
        const std::vector<uint8_t>& data,
        const std::vector<int64_t>& shape,
        TensorDType dtype
    );

    bool DeserializeTensorWithHeader(
        const std::vector<uint8_t>& data,
        std::vector<uint8_t>& tensor_data,
        std::vector<int64_t>& shape,
        TensorDType& dtype
    );

private:
    static ProbeResult ProbeInventory(const CyxModelAssets& files, bool binary, ProbeResult result);
    static void ReadTokenizer(const CyxModelAssets& files, std::string& config_json,
                              std::string& vocab_text, std::string& model_data);
    static void ReadVocabularies(const CyxModelAssets& files, std::string& token_vocab_text,
                                 std::string& pos_vocab_text, std::string& tag_vocab_text);
    std::string last_error_;

    bool CreateArchive(const std::string& output_path, const CyxModelEntries& files, bool compress);
    // `tensors` false leaves out the weights' and the optimizer's values, all but a few kilobytes of a package
    // Everything but the values, from a package's entries; every asset it declares must be among them
    bool ParseContents(const CyxModelAssets& files, ModelManifest& manifest, std::string& graph_json,
                       TrainingConfig& config, TrainingHistory* history, const ImportOptions& options,
                       WeightsManifest& weights);
    bool ReadPackage(const std::string& input_path,
                     std::map<std::string, std::vector<uint8_t>>& files, bool tensors);

    // Utility
    std::string GetTimestamp();
};

} // namespace formats
} // namespace cyxwiz
