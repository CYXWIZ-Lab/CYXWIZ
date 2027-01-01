#pragma once

#include "executable_model.h"

#include "model_format.h"
#include "formats/cyxmodel_format.h"
#include <cyxwiz/sequential.h>
#include <cyxwiz/optimizer.h>
#include <string>
#include <memory>
#include <functional>

namespace cyxwiz {

// Forward declarations
struct TrainingMetrics;

/**
 * Model Exporter - Export trained models to various formats
 *
 * Supported formats:
 * - .cyxmodel (Native): Complete model with graph, weights, config, history
 * - .onnx (ONNX): Industry standard interchange format
 * - .safetensors: Safe tensor serialization (HuggingFace)
 * - .gguf: GGML Universal Format for LLM inference
 */
class ModelExporter {
public:
    // Progress callback: (current_step, total_steps, status_message)
    using ProgressCallback = std::function<void(int, int, const std::string&)>;

    ModelExporter() = default;
    ~ModelExporter() = default;

    /**
     * Export a trained model to the specified format
     *
     * @param model Trained layer stack or executable graph
     * @param optimizer Optimizer state (optional, for resumable training)
     * @param training_metrics Training metrics (loss, accuracy history)
     * @param graph_json Node graph as JSON string (from NodeEditor)
     * @param output_path Destination file path
     * @param options Export options (format, quantization, etc.)
     * @param progress_cb Progress callback (optional)
     * @return ExportResult with success status and details
     */
    ExportResult Export(
        IExecutableModel& model,
        const Optimizer* optimizer,
        const TrainingMetrics* training_metrics,
        const std::string& graph_json,
        const std::string& output_path,
        const ExportOptions& options,
        ProgressCallback progress_cb = nullptr
    );

    /**
     * Export model to CyxModel format (.cyxmodel). A graph with branches
     * (GraphExecutableModel) is written with its graph, which rebuilds it
     * (manifest model_type "GraphModel").
     */
    ExportResult ExportCyxModel(
        IExecutableModel& model,
        const Optimizer* optimizer,
        const TrainingMetrics* training_metrics,
        const std::string& graph_json,
        const std::string& output_path,
        const ExportOptions& options,
        ProgressCallback progress_cb = nullptr
    );
    // A layer stack, as above.
    ExportResult ExportCyxModel(
        SequentialModel& model,
        const Optimizer* optimizer,
        const TrainingMetrics* training_metrics,
        const std::string& graph_json,
        const std::string& output_path,
        const ExportOptions& options,
        ProgressCallback progress_cb = nullptr
    );

    /**
     * Export a stack in inference mode with a dynamic batch. An initial
     * Embedding uses Int32 input [batch, steps] with a fixed trained_config
     * sample shape [steps]. Other inputs and model outputs use Float32.
     * TransformerEncoder uses opset 17+. Export the executable to preserve
     * lengths derived from token IDs or supplied as separate inputs.
     * Supply trained_config.input_shape for multidimensional samples before
     * Flatten. Without it the first Linear defines the input row width.
     * LayerNorm requires opset 17 or later and normalizes a trailing suffix
     * of the sample shape. The dynamic batch remains independent.
     * For padded attention or branches, use Export with the executable
     * and ModelFormat::ONNX to preserve length routes. Opsets 13 through
     * 20 support fixed Float32 samples, dynamic batch and one prediction.
     * Each consumed input length is an Int64 vector of valid step counts.
     * Unsupported modules and options fail before the file is opened.
     * Note: Requires CYXWIZ_HAS_ONNX_EXPORT compile flag
     */
    ExportResult ExportONNX(
        SequentialModel& model,
        const std::string& output_path,
        const ExportOptions& options,
        ProgressCallback progress_cb = nullptr
    );

    /**
     * Export model to Safetensors format (.safetensors)
     */
    ExportResult ExportSafetensors(
        IExecutableModel& model,
        const std::string& output_path,
        const ExportOptions& options,
        ProgressCallback progress_cb = nullptr
    );

    /**
     * Export model to GGUF format (.gguf)
     */
    ExportResult ExportGGUF(
        SequentialModel& model,
        const std::string& output_path,
        const ExportOptions& options,
        ProgressCallback progress_cb = nullptr
    );

    /**
     * Get supported export formats
     */
    static std::vector<ModelFormat> GetSupportedFormats();

    /**
     * Check if a format is supported
     */
    static bool IsFormatSupported(ModelFormat format);

    // Cheap format selection only. ValidateForExport checks the full plan.
    struct OnnxInput {
        int minimum_opset = 7;
        bool token_ids = false;
        bool attention = false;
    };
    static OnnxInput DescribeOnnxInput(IExecutableModel& model);
    static bool IsAttentionGraph(IExecutableModel& model);

    /**
     * Get file extension for a format
     */
    static std::string GetExtension(ModelFormat format);

    /**
     * Detect format from file path
     */
    static ModelFormat DetectFormat(const std::string& path);

    /**
     * Validate that a model can be exported to a format
     *
     * @param model Model to validate
     * @param format Target format
     * @param error_message Output: description of why validation failed
     * @return true if model can be exported to format
     */
    bool ValidateForExport(
        SequentialModel& model,
        ModelFormat format,
        std::string& error_message,
        const ExportOptions& options = {}
    );
    bool ValidateForExport(
        IExecutableModel& model,
        ModelFormat format,
        std::string& error_message,
        const ExportOptions& options = {}
    );

    /**
     * Get last error message
     */
    const std::string& GetLastError() const { return last_error_; }

private:
    std::string last_error_;

    ExportResult WriteOnnx(SequentialModel* stack, IExecutableModel* graph,
                           const std::string& output_path, const ExportOptions& options,
                           ProgressCallback progress_cb);

    // Helper to extract tensor data to byte vector
    std::vector<uint8_t> TensorToBytes(const Tensor& tensor, size_t num_bytes);

    // Helper to get tensor shape as int64 vector
    std::vector<int64_t> GetTensorShape(const Tensor& tensor);

    // The .cyxmodel writer both ExportCyxModel overloads use: the model's
    // parameters, its layer count, and whether it is a layer stack (a graph
    // with branches needs its graph in the package).
    ExportResult WriteCyxModel(
        const std::map<std::string, Tensor>& params,
        size_t layer_count,
        bool layer_stack,
        const Optimizer* optimizer,
        const TrainingMetrics* training_metrics,
        const std::string& graph_json,
        const std::string& output_path,
        const ExportOptions& options,
        ProgressCallback progress_cb
    );

    // The weight pass fills in the manifest's parameter total.
    ModelManifest CreateManifest(
        size_t layer_count,
        bool layer_stack,
        const TrainingMetrics* metrics,
        const ExportOptions& options
    );

    // Create TrainingConfig from optimizer and model
    TrainingConfig CreateTrainingConfig(
        const Optimizer* optimizer,
        const TrainingMetrics* metrics
    );

    // Create TrainingHistory from metrics
    TrainingHistory CreateTrainingHistory(const TrainingMetrics* metrics);
};

} // namespace cyxwiz
