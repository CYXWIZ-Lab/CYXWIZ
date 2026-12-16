#pragma once

#include "../panel.h"
#include "../../core/model_format.h"
#include "../../core/model_exporter.h"
#include <string>
#include <vector>
#include <cstdint>
#include <functional>
#include <memory>
#include <thread>
#include <optional>
#include <cyxwiz/device.h>
#include <atomic>
#include <mutex>

namespace cyxwiz {

// Forward declarations
class IExecutableModel;
class Optimizer;
struct TrainingMetrics;

/**
 * Export Dialog Panel
 * UI for exporting trained models to various formats
 */
class ExportDialog : public Panel {
public:
    ExportDialog();
    ~ExportDialog() override;

    void Render() override;

    // Dialog control
    void Open(ModelFormat initial_format = ModelFormat::CyxModel);
    void Close();
    bool IsOpen() const { return is_open_; }

    // Set model data for export (a layer stack or a graph with branches; the
    // dialog shares its ownership while it may export it).
    void SetModelData(
        std::shared_ptr<IExecutableModel> model,
        std::shared_ptr<const Optimizer> optimizer,
        std::shared_ptr<const TrainingMetrics> metrics,
        std::string graph_json,
        uint64_t graph_hash,
        const ExportOptions& trained_metadata = {},
        std::optional<ProcessDeviceSelection> model_device = std::nullopt
    );

    // The graph the model was trained from (its name prefills the file and the
    // model name).
    void SetSourceGraph(const std::string& graph_path) { graph_path_ = graph_path; }

    // Callbacks
    using ExportCompleteCallback = std::function<void(
        const ExportResult&,
        const ExportOptions&,
        uint64_t,
        const std::string&,
        bool,
        bool)>;
    void SetExportCompleteCallback(ExportCompleteCallback callback) {
        export_complete_callback_ = callback;
    }

private:
    void RenderFormatSelection();
    void RenderOptions();
    void RenderMetadata();
    void RenderProgress();
    void RenderButtons();

    // Start export in background thread
    void StartExport();

    // State
    bool is_open_ = false;

    // Preserve the model and its run data together through asynchronous export.
    std::shared_ptr<IExecutableModel> model_;
    bool LayerStack() const;
    // A layer is an extension node (TOFIX125 P6).
    bool HasExtensionModules() const;
    // ONNX can describe the model: built-in layers only.
    bool OnnxWritable() const;
    std::optional<ProcessDeviceSelection> model_device_;
    std::shared_ptr<const Optimizer> optimizer_;
    std::shared_ptr<const TrainingMetrics> metrics_;
    std::string graph_json_;
    uint64_t graph_hash_ = 0;
    std::string graph_path_;

    // Export settings
    ModelFormat selected_format_ = ModelFormat::CyxModel;
    ExportOptions export_options_;
    ExportOptions trained_metadata_;

    // UI buffers
    char output_path_[512] = "";
    char model_name_[256] = "";
    char author_[256] = "";
    char description_[1024] = "";

    // Options
    bool include_training_history_ = true;
    bool include_graph_ = true;
    int opset_version_ = 17;

    // Export state
    std::atomic<bool> is_exporting_{false};
    std::atomic<int> export_progress_{0};
    std::atomic<int> export_total_{0};
    std::string export_status_;
    std::mutex status_mutex_;
    std::unique_ptr<std::thread> export_thread_;

    ExportResult last_result_;
    bool show_result_ = false;
    std::atomic<bool> completion_pending_{false};
    ExportOptions completed_export_options_;
    uint64_t completed_graph_hash_ = 0;
    std::string completed_graph_json_;
    bool completed_optimizer_available_ = false;
    bool completed_metrics_available_ = false;

    // Callbacks
    ExportCompleteCallback export_complete_callback_;
};

} // namespace cyxwiz
