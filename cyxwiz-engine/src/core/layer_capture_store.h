#pragma once

// Layer captures saved with their run (TOFIX178 6.1c): in the debug run
// store, <store>/<run id>/layers/<label>/, beside the run's session.json.
// capture.json lists the layers and their tensors; each tensor is one
// tensor file (tensor_file.h). capture.json is written last, so a folder
// without it is an unfinished save and is not listed.

#include "layer_capture.h"
#include "training_run_scores.h"
#include "sample_trace_presentation.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace cyxwiz {

inline constexpr const char* kLocalDebugCaptureLabel = "local_debug";

// "epoch_0005": training snapshots sort by epoch.
std::string EpochCaptureLabel(int epoch);

std::filesystem::path LayerCaptureDir(const std::string& run_id, const std::string& label);

// Copies every tensor to the host once. Replaces a capture saved before
// under the same run and label.
bool SaveLayerCapture(const LayerCapture& capture, const std::string& run_id, const std::string& label,
                      std::string* error = nullptr);

std::shared_ptr<LayerCapture> LoadLayerCapture(const std::string& run_id, const std::string& label,
                                               std::string* error = nullptr);

// The run's saved captures, by label.
std::vector<std::string> ListLayerCaptures(const std::string& run_id);

// One saved capture: its label, the epoch of a training snapshot (0 for
// Local Debug) and the bytes its files take on disk.
struct LayerCaptureInfo {
    std::string label;
    int epoch = 0;
    std::uintmax_t bytes = 0;
};
// History rows need epoch labels and scores only. They do not request disk
// usage, sample contents or the trace. Open/compare retain the full record.
enum class CaptureRead { Full, History };
std::vector<LayerCaptureInfo> ListLayerCaptureInfo(const std::string& run_id,
                                                   CaptureRead read = CaptureRead::Full);

// The runs that have saved captures, newest first.
std::vector<std::string> ListRunsWithLayerCaptures(bool include_metrics = false);

// A training run's epochs, saved beside its snapshots (TOFIX178 6.3d):
// <store>/<run id>/layers/training.json, rewritten at each snapshot, so each
// snapshot's epoch and the run's best epoch so far are known.
struct TrainingEpochRecord {
    int epoch = 0;
    float train_loss = 0.0f;
    // Accuracy, or the MAE of a regression; none for a run that has neither.
    std::optional<float> train_metric{};
    std::optional<float> val_loss{};
    std::optional<float> val_metric{};
    std::optional<float> train_rmse{}, val_rmse{};
    bool train_no_pairs = false, val_no_pairs = false;
    std::string train_detail{}, val_detail{};
    std::string log_line{}; // Exact epoch message emitted by this run, without the sink prefix.
    std::optional<float> data_wait{}; // The share of the training pass spent waiting for its batches (0-1).
};
struct TrainingRunRecord {
    std::string run_id;
    std::string graph_name;
    int total_epochs = 0;
    bool regression = false;  // the metric is the MAE, not accuracy
    std::vector<TrainingEpochRecord> epochs;
    // The snapshots' items, for the layer views' status line.
    std::vector<std::string> item_names;   // empty when items have no name
    std::vector<std::string> class_names;  // empty when unknown
    std::vector<float> label_values;       // row-major, as the run's batches carry them
    std::vector<size_t> label_shape;
    std::string studio_graph, checkpoint_id, checkpoint_folder;
    std::vector<int> module_nodes;
    std::string output_rule;               // layer_view::OutputRuleKey; empty when unknown
    sample_trace::Facts trace;
    TrainingRunScores scores;
    std::string note;   // why the scores are not the model's (TryRunNote); empty for a whole run
    std::string ended;  // the run's stop code ("completed_all_epochs"); empty before its end
    RunMetric Metric() const { return regression ? RunMetric::Regression : scores.kind; }
};
bool SaveTrainingRunRecord(const TrainingRunRecord& record, std::string* error = nullptr);
// nullopt when the run has none (a Local Debug run, or a snapshot saved before 6.3d).
std::optional<TrainingRunRecord> LoadTrainingRunRecord(const std::string& run_id,
                                                       CaptureRead read = CaptureRead::Full);

// Protect live Local Debug results as well as captures opened from disk.
// A weak reference releases protection when the last reader moves on.
void ProtectOpenCapture(const std::string& run, const std::shared_ptr<const LayerCapture>& capture);

struct CaptureFolder {
    std::string run;
    uintmax_t snapshot_bytes = 0, other_bytes = 0;
    size_t snapshots = 0;
    bool loaded = false;
    std::string records;
    std::filesystem::file_time_type latest{};
};
std::vector<CaptureFolder> ProjectCaptures(const std::string& project);
// Only verified snapshot files from older runs of this project are eligible.
// Keep the newest runs, live readers and all non-snapshot history.
size_t PruneLayerCaptures(size_t keep_runs, const std::string& project, const std::string& current);
struct CaptureTiming {
    double evaluation_ms = -1, write_ms = -1;
    uintmax_t payload = 0, files = 0;
    size_t samples = 0, tensors = 0, missed = 0, priorities = 0, kept = 0;
};
std::optional<CaptureTiming> ReadCaptureTiming(const std::string& run, const std::string& label);

}  // namespace cyxwiz
