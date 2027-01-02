#pragma once

#include <string>
#include <vector>
#include <map>
#include <optional>
#include <chrono>
#include <cctype>
#include <cstdint>

namespace cyxwiz {

/**
 * Supported model file formats
 */
enum class ModelFormat {
    CyxModel,       // .cyxmodel - Native CYXW v3 binary package (legacy directories readable)
    ONNX,           // .onnx - ONNX interchange format
    Safetensors,    // .safetensors - Safe tensor serialization
    GGUF,           // .gguf - GGML Universal Format for LLMs
    Unknown
};

/**
 * Quantization options for model export
 */
enum class Quantization {
    None,       // Original precision (typically float32)
    FP16,       // 16-bit floating point
    BF16,       // Brain floating point 16
    INT8,       // 8-bit integer
    INT4,       // 4-bit integer
    Q4_0,       // GGUF-specific: 4-bit quantization, type 0
    Q4_1,       // GGUF-specific: 4-bit quantization, type 1
    Q5_0,       // GGUF-specific: 5-bit quantization, type 0
    Q5_1,       // GGUF-specific: 5-bit quantization, type 1
    Q8_0        // GGUF-specific: 8-bit quantization, type 0
};

/**
 * Data type for tensor storage
 */
enum class TensorDType {
    Float32 = 0,
    Float64 = 1,
    Int32 = 2,
    Int64 = 3,
    UInt8 = 4,
    Float16 = 5,
    BFloat16 = 6,
    Int8 = 7,
    Int4 = 8
};

/**
 * Training configuration stored in .cyxmodel
 */
struct TrainingConfig {
    // Optimizer settings
    std::string optimizer_type;     // "SGD", "Adam", "AdamW", etc.
    float learning_rate = 0.001f;
    float momentum = 0.9f;
    float weight_decay = 0.0f;
    float beta1 = 0.9f;             // Adam
    float beta2 = 0.999f;           // Adam
    float epsilon = 1e-8f;          // Adam
    std::map<std::string, double> optimizer_options;  // settings beyond the legacy fields

    // Training settings
    int batch_size = 32;
    int epochs = 0;
    std::string loss_function;      // "CrossEntropy", "MSE", etc.

    // Data info
    std::string dataset_name;
    int num_classes = 0;
    std::vector<int64_t> input_shape;
};

/**
 * Export options for model serialization
 */
struct ExportOptions {
    ModelFormat format = ModelFormat::CyxModel;

    // Content options (for CyxModel format)
    bool include_optimizer_state = true;
    bool include_training_history = true;
    bool include_graph = true;
    bool include_tokenizer_assets = true;

    // Optional text tokenizer deployment assets for CyxModel packages.
    // When empty, ModelExporter may infer these from graph_json for text
    // graphs. Explicit values are copied into tokenizer/config.json and
    // tokenizer/vocab.txt inside the .cyxmodel directory package.
    std::string text_tokenizer_config_json;
    std::string text_tokenizer_vocab_path;
    // Owned bytes from the training dataset; mutually exclusive with a path.
    std::string text_tokenizer_vocab_data;
    // Optional SentencePiece-compatible model artifact. Mutually exclusive
    // path/data sources are copied into tokenizer/model.spm.
    std::string text_tokenizer_model_path;
    std::string text_tokenizer_model_data;
    std::optional<TrainingConfig> trained_config;
    // The Train classes a Cosine Dense counted; the saved graph has them typed,
    // so the model is rebuilt without its data. 0: none counted.
    size_t counted_classes = 0;

    // Optional sequence deployment assets for CyxModel packages.
    // When empty, ModelExporter may infer these from graph_json for
    // sequence-tagging / NER graphs. Explicit values are copied into
    // sequence/token_vocab.txt, sequence/pos_vocab.txt and
    // sequence/tag_vocab.txt.
    bool include_sequence_assets = true;
    size_t sequence_max_sequence_length = 0;
    bool sequence_batch_first = true;
    // The input contract of a model that reads padded token rows' lengths
    // (TOFIX242 2.5i): the pad id of its token ids, and per module that can
    // take lengths (in module order) whether it reads them. Absent in older
    // files: such a model is served without lengths, as it trained.
    std::optional<int64_t> token_pad_id;
    std::vector<bool> sequence_length_readers;
    bool sequence_create_causal_lm_targets = false;
    int64_t sequence_word_pad_id = 0;
    int64_t sequence_pos_pad_id = 0;
    int64_t sequence_tag_ignore_index = -100;
    int64_t sequence_target_ignore_index = -100;
    std::string sequence_token_vocabulary_path;
    std::string sequence_pos_vocabulary_path;
    std::string sequence_tag_vocabulary_path;

    // Optional native tree-family model artifact for table-path models.
    // CyxModelFormat stores this payload at tree/model.json.
    bool include_tree_model_artifact = false;
    std::string tree_model_artifact_json;
    std::string tree_model_artifact_path;

    // A trained reinforcement-learning policy's rl/policy.json (environment,
    // observation normalisation, PPO history). Written when not empty.
    std::string rl_policy_json;

    // Quantization
    Quantization quantization = Quantization::None;

    // ONNX-specific options
    int onnx_opset_version = 17;
    bool optimize_for_inference = true;
    bool add_softmax_output = false;        // Add Softmax at output for classification
    std::vector<std::string> dynamic_axes;  // e.g., {"input:0", "output:0"}

    // Metadata
    std::string model_name;
    std::string author;
    std::string description;
    std::map<std::string, std::string> custom_metadata;

    // Advanced options
    bool compress = false;                  // CYXW v3 is uncompressed; true rejects explicitly
    int compression_level = 6;              // 0-9, where 9 is maximum compression
};

/**
 * Import options for model loading
 */
struct ImportOptions {
    bool load_optimizer_state = false;      // Load optimizer state for resuming training
    bool load_training_history = false;     // Load training history/metrics
    bool strict_mode = true;                // Fail if layer names don't match
    bool allow_shape_mismatch = false;      // Allow loading if shapes differ
    std::string device = "cpu";             // Target device (cpu, cuda:0, etc.)
};

/**
 * Result of a model export operation
 */
struct ExportResult {
    bool success = false;
    std::string output_path;
    std::string error_message;
    size_t file_size_bytes = 0;
    int64_t export_time_ms = 0;

    // Statistics
    uint64_t num_parameters = 0;
    int num_layers = 0;
    size_t total_tensor_bytes = 0;
};

/**
 * Result of a model import operation
 */
struct ImportResult {
    bool success = false;
    std::string error_message;

    // Loaded model info
    std::string model_name;
    std::string model_family;
    std::string format_version;
    uint64_t num_parameters = 0;
    int num_layers = 0;
    std::vector<std::string> layer_names;
    bool supports_bert_encoder = false;
    std::string bert_encoder_task;
    std::string bert_encoder_input_kind;
    std::string bert_encoder_output_contract;
    bool bert_encoder_has_attention_mask = false;
    bool bert_encoder_requires_token_type_ids = false;

    // Warnings (non-fatal issues)
    std::vector<std::string> warnings;

    // Load statistics
    int64_t load_time_ms = 0;
};

/**
 * Result of probing a model file (metadata without full load)
 */
struct ProbeResult {
    bool valid = false;
    ModelFormat format = ModelFormat::Unknown;
    std::string format_version;
    std::string model_name;
    std::string model_family;
    bool supports_generation = false;
    std::string generation_output_contract;
    bool supports_bert_encoder = false;
    std::string bert_encoder_task;
    std::string bert_encoder_input_kind;
    std::string bert_encoder_output_contract;
    bool bert_encoder_has_attention_mask = false;
    bool bert_encoder_requires_token_type_ids = false;
    std::string author;
    std::string description;

    uint64_t num_parameters = 0;
    int num_layers = 0;
    size_t file_size = 0;
    std::vector<int64_t> input_shape;  // that its training fed it, without the rows; empty: not recorded

    // Layer information
    std::vector<std::string> layer_names;
    std::map<std::string, std::vector<int64_t>> layer_shapes;  // layer_name -> shape

    // Training info (if available)
    std::optional<int> epochs_trained;
    std::optional<float> final_accuracy;
    std::optional<float> final_loss;

    // CyxModel-specific
    bool has_optimizer_state = false;
    bool has_training_history = false;
    bool has_graph = false;
    bool has_tokenizer = false;
    bool has_vocabulary = false;
    bool has_sequence = false;
    bool has_sequence_token_vocabulary = false;
    bool has_sequence_pos_vocabulary = false;
    bool has_sequence_tag_vocabulary = false;
    bool has_tree_model_artifact = false;
    std::string tree_model_type;
    std::string tree_model_artifact_path;
    bool has_rl_policy = false;  // rl/policy.json: a trained RL policy
    bool sequence_batch_first = true;
    // The input contract of a model that reads padded token rows' lengths
    // (TOFIX242 2.5i): the pad id of its token ids, and per module that can
    // take lengths (in module order) whether it reads them. Absent in older
    // files: such a model is served without lengths, as it trained.
    std::optional<int64_t> token_pad_id;
    std::vector<bool> sequence_length_readers;
    bool sequence_create_causal_lm_targets = false;
    size_t sequence_max_sequence_length = 0;
    int64_t sequence_word_pad_id = 0;
    int64_t sequence_pos_pad_id = 0;
    int64_t sequence_tag_ignore_index = -100;
    int64_t sequence_target_ignore_index = -100;
    std::string sequence_token_vocabulary_path;
    std::string sequence_pos_vocabulary_path;
    std::string sequence_tag_vocabulary_path;

    // manifest metadata.custom (free-form key/value pairs).
    std::map<std::string, std::string> custom_metadata;

    std::string error_message;
};

/**
 * Tensor metadata for serialization
 */
struct TensorMeta {
    std::string name;
    std::vector<int64_t> shape;
    TensorDType dtype = TensorDType::Float32;
    size_t offset = 0;          // Offset in data file
    size_t size_bytes = 0;      // Size in bytes
};

/**
 * Manifest for weights directory in .cyxmodel
 */
struct WeightsManifest {
    std::string version = "1.0";
    std::vector<TensorMeta> tensors;

    // Total statistics
    int total_tensors = 0;
    size_t total_bytes = 0;
};

// TrainingHistory::best_by in a file whose history says nothing of a best.
inline constexpr const char* kBestNotKnown = "not_known";

/**
 * Training history stored in .cyxmodel
 */
struct TrainingHistory {
    std::vector<float> loss_history;
    std::vector<float> accuracy_history;
    std::vector<float> val_loss_history;
    std::vector<float> val_accuracy_history;
    std::vector<float> learning_rate_history;

    // The run's own measure (run_measure.h) by its key ("c_index"; empty:
    // none): a value per epoch and per validated epoch (NaN: nothing to
    // measure), and the best validation value when it judged the run. The
    // file keeps them under the key: "c_index", "val_c_index".
    std::string measure;
    std::vector<float> measure_history;
    std::vector<float> val_measure_history;
    std::optional<float> best_val_measure;

    // Per-epoch timestamps (optional)
    std::vector<int64_t> epoch_timestamps;

    // The highest training accuracy and the lowest training loss of any epoch.
    float best_accuracy = 0.0f;  // below 0: the run has none (kNoAccuracy, run_measure.h); the file then holds none
    float best_loss = std::numeric_limits<float>::max();
    // The best epoch as the run judged it (the first epoch is 1; 0: not known)
    // and the series that chose it: "val_<measure>", "val_loss", or "loss" for
    // a run without validation. Left empty, the file says kBestNotKnown, with
    // epoch 0 and no best loss or accuracy (a model trained on a remote node:
    // its series are the progress reports, not the epochs). A file without the
    // second (an older Engine's) has the lowest training loss's epoch, counted
    // from 0; it reads as empty.
    int best_epoch = 0;
    std::string best_by;
};

// An extension node type the model needs (TOFIX125 P6): from the graph's
// extension blocks, so a reader knows what to install before importing.
struct ModelExtensionRequirement {
    std::string type_id;       // "<provider_id>:<TypeName>"
    std::string version;       // node contract version it was trained with
    std::string content_hash;  // code hash it was trained with ("" for a C++ plugin)
};

/**
 * Model manifest for .cyxmodel format
 */
struct ModelManifest {
    std::string version = "1.0";
    std::string format = "cyxmodel";
    std::string created;            // ISO 8601 timestamp
    std::string cyxwiz_version;

    // Model info
    std::string model_name;
    std::string model_type;         // "SequentialModel", etc.
    std::string model_family;       // e.g., "causal_lm", "classifier"
    bool supports_generation = false;
    std::string generation_output_contract;
    bool supports_bert_encoder = false;
    std::string bert_encoder_task;
    std::string bert_encoder_input_kind;
    std::string bert_encoder_output_contract;
    bool bert_encoder_has_attention_mask = false;
    bool bert_encoder_requires_token_type_ids = false;
    uint64_t num_parameters = 0;
    int num_layers = 0;

    // Training summary
    int epochs_trained = 0;
    float final_accuracy = 0.0f;  // as best_accuracy
    float final_loss = 0.0f;

    // Metadata
    std::string author;
    std::string description;
    std::map<std::string, std::string> custom_metadata;

    // Content flags
    bool has_optimizer_state = false;
    bool has_training_history = false;
    bool has_graph = false;
    bool has_tokenizer = false;
    bool has_vocabulary = false;
    bool has_sequence = false;
    bool has_sequence_token_vocabulary = false;
    bool has_sequence_pos_vocabulary = false;
    bool has_sequence_tag_vocabulary = false;
    bool has_tree_model_artifact = false;
    std::string tree_model_type;
    std::string tree_model_artifact_path;
    bool has_rl_policy = false;  // rl/policy.json
    bool sequence_batch_first = true;
    // The input contract of a model that reads padded token rows' lengths
    // (TOFIX242 2.5i): the pad id of its token ids, and per module that can
    // take lengths (in module order) whether it reads them. Absent in older
    // files: such a model is served without lengths, as it trained.
    std::optional<int64_t> token_pad_id;
    std::vector<bool> sequence_length_readers;
    bool sequence_create_causal_lm_targets = false;
    size_t sequence_max_sequence_length = 0;
    int64_t sequence_word_pad_id = 0;
    int64_t sequence_pos_pad_id = 0;
    int64_t sequence_tag_ignore_index = -100;
    int64_t sequence_target_ignore_index = -100;
    std::string sequence_token_vocabulary_path;
    std::string sequence_pos_vocabulary_path;
    std::string sequence_tag_vocabulary_path;

    // Extension node types the graph uses, once per type.
    std::vector<ModelExtensionRequirement> extensions;
};

// Utility functions

/**
 * Get file extension for a model format
 */
inline std::string GetFormatExtension(ModelFormat format) {
    switch (format) {
        case ModelFormat::CyxModel:     return ".cyxmodel";
        case ModelFormat::ONNX:         return ".onnx";
        case ModelFormat::Safetensors:  return ".safetensors";
        case ModelFormat::GGUF:         return ".gguf";
        default:                        return "";
    }
}

/**
 * Get model format from file extension
 */
inline ModelFormat GetFormatFromExtension(const std::string& ext) {
    std::string lower_ext = ext;
    for (auto& c : lower_ext) {
        c = static_cast<char>(
            std::tolower(static_cast<unsigned char>(c)));
    }

    if (lower_ext == ".cyxmodel") return ModelFormat::CyxModel;
    if (lower_ext == ".onnx") return ModelFormat::ONNX;
    if (lower_ext == ".safetensors") return ModelFormat::Safetensors;
    if (lower_ext == ".gguf") return ModelFormat::GGUF;
    return ModelFormat::Unknown;
}

/**
 * Get human-readable format name
 */
inline std::string GetFormatName(ModelFormat format) {
    switch (format) {
        case ModelFormat::CyxModel:     return "CyxWiz Model";
        case ModelFormat::ONNX:         return "ONNX";
        case ModelFormat::Safetensors:  return "Safetensors";
        case ModelFormat::GGUF:         return "GGUF";
        default:                        return "Unknown";
    }
}

/**
 * Get size of a data type in bytes
 */
inline size_t GetDTypeSize(TensorDType dtype) {
    switch (dtype) {
        case TensorDType::Float32:  return 4;
        case TensorDType::Float64:  return 8;
        case TensorDType::Int32:    return 4;
        case TensorDType::Int64:    return 8;
        case TensorDType::UInt8:    return 1;
        case TensorDType::Float16:  return 2;
        case TensorDType::BFloat16: return 2;
        case TensorDType::Int8:     return 1;
        case TensorDType::Int4:     return 1;  // packed, 2 values per byte
        default:                    return 0;
    }
}

/**
 * Get human-readable quantization name
 */
inline std::string GetQuantizationName(Quantization quant) {
    switch (quant) {
        case Quantization::None:  return "None (FP32)";
        case Quantization::FP16:  return "FP16";
        case Quantization::BF16:  return "BF16";
        case Quantization::INT8:  return "INT8";
        case Quantization::INT4:  return "INT4";
        case Quantization::Q4_0:  return "Q4_0";
        case Quantization::Q4_1:  return "Q4_1";
        case Quantization::Q5_0:  return "Q5_0";
        case Quantization::Q5_1:  return "Q5_1";
        case Quantization::Q8_0:  return "Q8_0";
        default:                  return "Unknown";
    }
}

} // namespace cyxwiz
