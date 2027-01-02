#pragma once

#include "../../core/preference_presentation.h"
#include "../plot/plot_view.h"
#include "../generation_preview_view.h"
#include "../panel.h"
#include "../../core/training_run_comparison_record.h"
#include "../../core/training_progress_estimate.h"
#include "../../core/word_vector_runs.h"
#include "../../core/training_dashboard_presentation.h"
#include "../../core/engine_config.h"
#include "../../core/missing_values_presentation.h"
#include <chrono>
#include <functional>
#include <limits>
#include <optional>
#include <map>
#include <memory>
#include <imgui.h>
#include <vector>
#include <string>
#include <mutex>
#include <utility>

namespace cyxwiz {

struct TrainingMetrics;

struct TrainingStatusSnapshot {
    bool has_data = false;
    bool is_training = false;
    bool is_preparing = false;
    bool preparation_failed = false;
    std::string status_message;
    std::string terminal_status;
    std::string terminal_reason;
    int current_epoch = 0;
    int last_executed_epoch = 0;
    int total_epochs = 0;
    int current_batch = 0;
    int total_batches = 0;
    std::optional<double> train_loss;  // none yet (a loss in dB is below 0)
    std::optional<double> val_loss;
    double train_accuracy = -1.0;
    double val_accuracy = -1.0;
    float preparation_progress = 0.0f;
    float samples_per_second = 0.0f;
    float total_training_time = 0.0f;
    int checkpoint_epoch = 0;
    int checkpoint_step = 0;
    std::string checkpoint_used;
    std::string active_model_provenance;
    size_t metric_points = 0;
    std::string materialization_status;
    std::string materialization_message;
    std::vector<std::pair<std::string, double>> latest_custom_metrics;
};

/**
 * TrainingPlotPanel - Real-time visualization of training metrics
 * Displays loss, accuracy, and other metrics as training progresses
 */
class TrainingPlotPanel : public Panel {
public:
    TrainingPlotPanel();
    // How the charts start (Preferences > Training); View changes them for the session
    void SetViewDefaults(const core::TrainingDashboardConfig& view);
    ~TrainingPlotPanel() override;

    void Render() override;

    // Training data updates (thread-safe).
    // epoch is a double so callers can pass fractional epochs from per-batch
    // callbacks (epoch - 1 + batch/total_batches), making the loss curve draw
    // smoothly during a long epoch instead of waiting for epoch boundaries.
    // Integer values still work — callers passing int are implicitly promoted.
    // A validation loss of NaN: no validation at this point (a loss may be
    // below 0).
    void AddLossPoint(double epoch, double train_loss,
                      double val_loss = std::numeric_limits<double>::quiet_NaN());
    void AddAccuracyPoint(double epoch, double train_acc, double val_acc = -1.0);
    // A finished epoch: the train value over the whole epoch (what the cards'
    // "best" reads) and its validation value. The train curve itself is the
    // per-batch points (each the mean since the previous point); the epoch
    // value is drawn only when that epoch had no batch point.
    void AddEpochLoss(int epoch, double train_loss, double val_loss = std::numeric_limits<double>::quiet_NaN());
    void AddEpochAccuracy(int epoch, double train_acc, double val_acc = -1.0);
    void AddCustomMetric(const std::string& metric_name, int epoch, double value);
    // A graph with several losses (TOFIX251 251.15): each loss's label, weight
    // and what it averages over, in the losses' order, set as the run starts;
    // empty (one loss) keeps the Dashboard as before. Then each loss's own
    // value at a batch point (x as AddLossPoint's) and at an epoch's end with
    // its validation (`val` empty: the epoch was not validated).
    struct RunLoss {
        std::string label;
        float weight = 1.0f;
        training_dashboard::LossScope scope = training_dashboard::LossScope::EveryRow;
    };
    void SetRunLosses(const std::vector<RunLoss>& losses);
    void SetPreferenceRun(preference::Run run);
    void AddLossPartPoint(double epoch, const std::vector<float>& values);
    void AddEpochLossParts(int epoch, const std::vector<float>& train, const std::vector<float>& val);

    // Control
    void Clear();

    // Word-vector runs (TOFIX152): word2vec and GloVe training of a Word
    // Embeddings node, from its figures. They have their own view behind the
    // Run switcher and never touch the model run's charts, cards or table.
    // Returns the run's number (0 when no run matches).
    int RecordWordVectorFigures(const OperatorFigures& figures);
    void RecordWordVectorProgress(int node_id, float step_share, const std::string& message);
    // The node's live run (node -1: every live run) ended without its last
    // figure: failed or cancelled.
    void EndWordVectorRuns(int node_id, bool cancelled, const std::string& error);
    // Show the dashboard on the node's latest run (the dialog's link).
    void ShowWordVectorRun(int node_id);
    bool HasWordVectorRun(int node_id) const;
    // The node dialog's line under its live run ("Counted ... · about ... left").
    std::string WordVectorRunLine(int node_id) const;
    struct WordVectorHooks {
        std::function<void(int node_id)> open_node_dialog;
        std::function<void(int node_id)> cancel;
        // The nearest words of `word` in the saved vectors; `note` says why
        // there are none.
        std::function<std::vector<std::pair<std::string, double>>(const std::string& saved, const std::string& word,
                                                                  std::string& note)>
            nearest;
        // The vocabulary's words, most frequent first, for the quick check's word.
        std::function<std::vector<std::string>(const std::string& saved)> words;
        // Where the CSV exports go (the project's exports folder).
        std::function<std::string()> export_folder;
        // The layers that load a finished run's file ("Embedding (5,000 x 100)").
        std::function<std::string(int node_id, const std::string& saved)> used_by;
    };
    void SetWordVectorHooks(WordVectorHooks hooks) { word_vector_hooks_ = std::move(hooks); }

    // Configuration
    void ShowAccuracyPlot(bool show) { show_accuracy_plot_ = show; }
    // The run's own measure (run_measure.h): its cards, its curves' chart and
    // what stands in place of accuracy; nullopt for a run without one. The
    // curves go through AddMeasurePoint.
    void SetMeasureFacts(std::optional<training_dashboard::RunFacts::Measure> facts) {
        std::lock_guard<std::mutex> lock(data_mutex_);
        ++data_version_;
        scale_curve_ = facts ? training_dashboard::ScaleCurve(*facts) : training_dashboard::Series{};
        measure_ = facts ? std::make_shared<const training_dashboard::RunFacts::Measure>(std::move(*facts)) : nullptr;
    }
    // An epoch's value on the measure's training or validation curve.
    void AddMeasurePoint(const RunMeasure& measure, bool validation, int epoch, double value) {
        AddCustomMetric((validation ? "Val " : "Train ") + measure.name, epoch, value * measure.scale);
    }
    void ShowCustomMetrics(bool show) { show_custom_metrics_ = show; }

    // Training state updates (thread-safe) - call from TrainingManager
    void SetTrainingState(bool is_training, int current_epoch, int total_epochs,
                          float epoch_time_seconds, float samples_per_second);
    void SetPreparationState(bool is_preparing,
                             const std::string& status_message = "",
                             float progress = 0.0f);
    void SetPreparationFailed(const std::string& error_message, bool device_only = false);
    bool ClearVerifiedDeviceFailure();
    bool IsPreparing() const;
    void RecordMaterializationProgress(const std::string& stage,
                                       const std::string& message,
                                       float progress,
                                       uint64_t estimated_memory_bytes = 0,
                                       uint64_t processed_items = 0,
                                       uint64_t total_items = 0,
                                       int node_id = -1,
                                       const std::string& node_name = "",
                                       const std::string& memory_risk_level = "",
                                       const std::string& status = "running",
                                       uint64_t available_memory_bytes = 0,
                                       uint64_t safe_memory_budget_bytes = 0,
                                       bool process_memory_detected = false,
                                       uint64_t process_resident_memory_bytes = 0,
                                       uint64_t process_private_memory_bytes = 0,
                                       uint64_t process_resident_growth_bytes = 0,
                                       const std::string& process_private_memory_name = "",
                                       const std::string& process_memory_source = "",
                                       const std::string& cache_key = "",
                                       const std::string& cache_artifact_path = "",
                                       const std::string& cache_manifest_path = "",
                                       int64_t cache_row_count = 0,
                                       int64_t cache_column_count = 0);
    void SetMaterializationComplete(const std::string& output_dataset,
                                    int operators_applied,
                                    const std::string& status = "completed");
    // Prepared-data cache on disk (Data preparation card).
    void SetMaterializationCacheInfo(const std::string& cache_directory,
                                     int entries,
                                     uint64_t total_bytes,
                                     uint64_t size_limit_bytes,
                                     int pruned_entries = 0,
                                     uint64_t pruned_bytes = 0,
                                     const std::string& rebuild_reason = "");
    // Something the user must know, e.g. preprocessing nodes not applied.
    void SetMaterializationNotice(const std::string& notice);
    void SetMaterializationClearResult(int removed_entries,
                                       uint64_t freed_bytes,
                                       const std::string& error);
    // Actions: "rebuild", "cancel_rebuild", "clear", "refresh".
    void SetMaterializationActionCallback(
        std::function<void(const std::string&)> callback) {
        materialization_action_callback_ = std::move(callback);
    }
    // Asks where to save a file (the Engine's save dialog); returns the
    // chosen path, or nullopt when cancelled.
    using SavePathCallback =
        std::function<std::optional<std::string>(const std::string& title, const std::string& default_name)>;
    void SetSavePathCallback(SavePathCallback callback) {
        save_path_callback_ = std::move(callback);
    }
    void SetTrainingComplete(float total_time_seconds,
                             const std::string& terminal_status = "completed",
                             const std::string& terminal_reason = "",
                             const std::string& checkpoint_used = "",
                             bool has_validation_metrics = false,
                             float checkpoint_val_loss = 0.0f,
                             float checkpoint_val_accuracy = 0.0f,
                             int checkpoint_epoch = 0);
    void SetTrainingComplete(float total_time_seconds,
                             const TrainingMetrics& metrics);
    // A run that continued a resume checkpoint: the epoch it continued after
    // and whether it replays exactly (the header says so; its time is the
    // resumed part's).
    void SetResumedRun(int resumed_after_epoch, bool exact, const std::string& not_exact_reason);
    // What the run says about itself (run_notes.h): why its scores are not the
    // model's, and how long its latest epoch waited for data.
    void SetRunNotes(std::string try_note, std::string data_wait);

    // A run refused for missing values gets the fix under its outcome
    // (TOFIX223 0.3, mockup board 2); the main window adds the steps.
    // The main window keeps what was done (one state for the report and the
    // Dashboard, following the canvas); the panel only draws it.
    struct MissingValuesActions {
        // Fills in what was done for the run's refusal (features, label, left out).
        std::function<void(missing_values_fix::Input& in)> state;
        // Adds a group's steps for the run's refusal (`in`: its columns).
        std::function<void(bool label, const std::vector<missing_values_fix::Step>& steps,
                           const missing_values_fix::Input& in)>
            add;
        std::function<void(bool label)> undo;
        // Asks for a new run; it starts after the panels drew.
        std::function<void()> train_again;
        std::function<void()> show_input;
    };
    void SetMissingValuesActions(MissingValuesActions actions) { missing_values_actions_ = std::move(actions); }
    // `measure`: the key of the checkpoint's run's own measure (run_measure.h;
    // empty: none), with its validation value at the checkpoint's epoch.
    void SetActiveCheckpointLoaded(const std::string& checkpoint_path,
                                   int checkpoint_epoch,
                                   float validation_loss,
                                   float validation_accuracy,
                                   bool has_validation_metrics,
                                   const std::string& measure,
                                   std::optional<float> validation_measure);

    // Per-batch progress updates (thread-safe). Called from TrainingManager's
    // batch_cb so the dashboard shows live activity inside an epoch instead of
    // freezing at "Epoch 0/N" for several minutes until the first epoch finishes.
    // Also updates current_epoch_ so the epoch counter advances as soon as the
    // first batch of that epoch runs (not at epoch end).
    void SetBatchProgress(int current_epoch, int current_batch, int total_batches,
                          float running_loss);
    void SetMetricReportingCadence(int batch_interval);
    // Samples per batch and batches per optimizer update, so the batch counter
    // can name its unit ("8 samples each") instead of reading as samples.
    void SetBatchComposition(int samples_per_batch, int batches_per_update);
    // The run's generation_previews folder (TOFIX159 A4); "" for a run without
    // previews. The Generations tab shows it while the run trains and after.
    void SetGenerationPreviewFolder(const std::filesystem::path& folder);
    // The run's data for the header: the dataset and its training,
    // validation and test rows (known once the first batch runs).
    void SetRunData(const std::string& dataset, size_t train_rows, size_t validation_rows, size_t test_rows);
    void AddRunComparisonRecord(const TrainingRunComparisonRecord& record);

    // Getters for live metrics (thread-safe)
    // Optional run details and metrics come from the same locked sample.
    TrainingStatusSnapshot GetStatusSnapshot(training_dashboard::HeaderFacts* run = nullptr) const;

private:
    struct MetricSeries {
        std::vector<double> epochs;
        std::vector<double> values;
        std::string name;
        ImVec4 color;
    };

    struct ValueRange {
        double min = 0.0;
        double max = 0.0;
        bool has_values = false;
    };

    struct MaterializationProgress {
        // When the step started and was last updated (step durations).
        std::chrono::steady_clock::time_point started_at{};
        std::chrono::steady_clock::time_point updated_at{};
        std::string stage;
        std::string message;
        std::string status = "running";
        std::string node_name;
        int node_id = -1;
        float progress = 0.0f;
        uint64_t estimated_memory_bytes = 0;
        uint64_t available_memory_bytes = 0;
        uint64_t safe_memory_budget_bytes = 0;
        std::string memory_risk_level;
        bool process_memory_detected = false;
        uint64_t process_resident_memory_bytes = 0;
        uint64_t process_private_memory_bytes = 0;
        uint64_t process_resident_growth_bytes = 0;
        std::string process_private_memory_name;
        std::string process_memory_source;
        uint64_t processed_items = 0;
        uint64_t total_items = 0;
        std::string cache_key;
        std::string cache_artifact_path;
        std::string cache_manifest_path;
        int64_t cache_row_count = 0;
        int64_t cache_column_count = 0;
    };

    // Plot IDs
    std::string loss_plot_id_;
    std::string accuracy_plot_id_;
    std::string custom_plot_id_;

    // Data storage
    MetricSeries train_loss_;
    MetricSeries val_loss_;
    MetricSeries train_accuracy_;
    MetricSeries val_accuracy_;
    MetricSeries train_loss_epochs_;      // one whole-epoch value per epoch
    MetricSeries train_accuracy_epochs_;
    std::vector<MetricSeries> custom_metrics_;
    // Each loss of a graph with several (SetRunLosses); empty with one.
    struct LossPart {
        RunLoss loss;
        MetricSeries train;         // batch points, and the epoch's value when it had none
        MetricSeries train_epochs;  // one whole-epoch value per epoch
        MetricSeries val;
        bool shown = true;          // its chip
    };
    std::vector<LossPart> loss_parts_;
    std::shared_ptr<const training_dashboard::RunFacts::Measure> measure_;
    // The measure whose curves have a chart of their own ("SI-SDR gain
    // (dB)"): it names one, and the run has no other custom metric.
    const RunMeasure* MeasureChart() const;
    bool total_shown_ = true;  // the Total chip
    bool each_loss_default_ = true;  // Preferences: each loss's chip starts shown
    std::vector<std::string> LossLabels() const;
    // The series of a loss line (training_dashboard::LossLines) and whether
    // its group's chip shows it.
    const MetricSeries& LossLineSeries(const training_dashboard::LossLine& line) const;
    bool LossLineShown(const training_dashboard::LossLine& line) const;
    std::vector<TrainingRunComparisonRecord> run_comparison_records_;
    // The exports (the header's More menu, the Runs card's Export): asked for
    // while drawing and run after the frame's lock is released, so the save
    // dialog never holds up the training thread.
    enum class PendingExport { None, Metrics, Runs };
    enum class ExportNoteAt { Header, Runs };
    PendingExport pending_export_ = PendingExport::None;
    ExportNoteAt export_note_at_ = ExportNoteAt::Header;  // where the note shows
    ExportNoteAt pending_note_at_ = ExportNoteAt::Header;  // the menu that asked
    std::string export_note_;  // where an export saved, or why it could not
    bool export_failed_ = false;
    bool runs_all_columns_ = false;
    // The confirmations, opened outside the menus that ask for them.
    bool open_clear_all_ = false;
    bool open_clear_runs_ = false;
    std::vector<MaterializationProgress> materialization_events_;
    std::string materialization_output_dataset_;
    std::string materialization_status_;
    std::string materialization_cache_key_;
    std::string materialization_cache_artifact_path_;
    std::string materialization_cache_manifest_path_;
    int64_t materialization_cache_row_count_ = 0;
    int64_t materialization_cache_column_count_ = 0;
    int materialization_operators_applied_ = 0;
    std::string materialization_notice_;
    std::string materialization_rebuild_reason_;
    std::string materialization_cache_directory_;
    int materialization_cache_entries_ = -1;  // -1: not measured yet
    uint64_t materialization_cache_bytes_ = 0;
    uint64_t materialization_cache_limit_bytes_ = 0;
    int materialization_pruned_entries_ = 0;
    uint64_t materialization_pruned_bytes_ = 0;
    std::string materialization_clear_message_;
    bool materialization_rebuild_pending_ = false;
    bool materialization_cache_refresh_requested_ = false;
    bool materialization_clear_confirm_ = false;

public:
    // The training's health under the cards (TOFIX129 D11): a line when
    // something stands out (dead units, gradients out of range), and a link
    // to the Model window's Health tab.
    struct HealthNotice {
        bool show = false;
        std::string text;
    };
    void SetHealthNotice(std::function<HealthNotice()> source, std::function<void()> open_health) {
        health_notice_ = std::move(source);
        open_health_ = std::move(open_health);
    }

private:
    std::function<HealthNotice()> health_notice_;
    std::function<void()> open_health_;
    std::function<void(const std::string&)> materialization_action_callback_;
    SavePathCallback save_path_callback_;

    // UI state
    bool show_loss_plot_ = true;
    // Charts opened in their own dockable windows.
    bool loss_window_open_ = false;
    bool accuracy_window_open_ = false;
    bool custom_window_open_ = false;
    bool scale_window_open_ = false;
    bool show_accuracy_plot_ = true;
    bool show_custom_metrics_ = false;
    bool show_scale_plot_ = false;
    bool last_epoch_table_ = false;  // the measure's table: of the last epoch, not the best one
    bool log_loss_scale_ = false;
    bool auto_scale_ = true;
    bool follow_current_epoch_ = false;
    bool show_smoothed_curves_ = false;
    int smoothing_window_ = 5;
    int visible_epoch_window_ = 30;
    size_t max_points_ = 100000;

    // Training state
    bool is_training_ = false;
    bool is_preparing_ = false;
    bool preparation_failed_ = false;
    bool preparation_device_only_ = false;
    std::string preparation_status_message_;
    std::string preparation_error_message_;
    float preparation_progress_ = 0.0f;
    int current_epoch_ = 0;
    int last_executed_epoch_ = 0;
    int total_epochs_ = 0;
    int current_batch_ = 0;
    int total_batches_ = 0;
    float current_batch_loss_ = 0.0f;
    int metric_reporting_interval_ = 10;
    int samples_per_batch_ = 0;
    int batches_per_update_ = 1;
    float last_epoch_time_ = 0.0f;
    float avg_epoch_time_ = 0.0f;
    float samples_per_second_ = 0.0f;
    // Remaining-time estimate from batch progress across all epochs (rate over a
    // recent window, plus measured epoch-boundary overhead).
    TrainingEtaEstimator eta_estimator_;
    std::chrono::steady_clock::time_point eta_clock_start_ = std::chrono::steady_clock::now();
    float total_training_time_ = 0.0f;
    std::string terminal_status_;
    std::string terminal_reason_;
    int resumed_after_epoch_ = 0;  // > 0: the run continued a resume checkpoint
    bool resume_exact_ = false;
    std::string resume_not_exact_reason_;
    std::string try_note_, data_wait_;  // SetRunNotes
    std::vector<MissingColumn> missing_columns_;  // a run refused for missing values
    int64_t missing_values_total_rows_ = -1;
    MissingValuesActions missing_values_actions_;
    std::string missing_values_supplied_role_;  // a supplied Validation / Test refused: fix its file
    missing_values_fix::NumberFill missing_values_fill_ = missing_values_fix::NumberFill::Mean;
    void ClearMissingValues();
    void RenderMissingValuesFix(const std::vector<MissingColumn>& columns, int64_t total_rows,
                                const std::string& input_name);
    std::string checkpoint_used_;
    bool has_checkpoint_validation_metrics_ = false;
    float checkpoint_val_loss_ = 0.0f;
    float checkpoint_val_accuracy_ = 0.0f;
    std::shared_ptr<const RunMeasure> checkpoint_measure_;  // a loaded checkpoint's run's own measure
    std::optional<float> checkpoint_val_measure_;  // the active checkpoint's validation value of its run's measure
    int checkpoint_epoch_ = 0;
    // The epoch whose weights the run ended with; 0: its last one's. A
    // checkpoint loaded for testing after it leaves this alone.
    int run_restored_epoch_ = 0;
    int checkpoint_step_ = 0;
    std::string active_model_provenance_;
    bool active_checkpoint_loaded_ = false;
    // The run's data and its held-out test (the header).
    std::string run_dataset_;
    size_t run_train_rows_ = 0;
    size_t run_validation_rows_ = 0;
    size_t run_test_rows_ = 0;
    bool has_test_metrics_ = false;
    float test_loss_ = 0.0f;
    float test_accuracy_ = 0.0f;
    std::shared_ptr<const RunMeasure> run_measure_;  // the finished run's own measure
    RunMeasureValue test_measure_;                   // and its held-out test value
    float test_mae_ = 0.0f;
    bool test_preference_ = false;  // the held-out test's margin and reward accuracy apply
    float test_margin_ = 0.0f;
    float test_reward_accuracy_ = 0.0f;
    bool run_details_open_ = false;
    std::vector<float> epoch_times_;  // For averaging
    bool last_render_visible_ = false;

    // Word-vector runs: the book, the run shown (0: the model run) and its
    // chart and quick check.
    WordVectorRunBook word_vector_runs_;
    int shown_run_ = 0;
    bool shown_run_chosen_ = false;  // picked by the user, not by a run starting
    bool focus_requested_ = false;
    WordVectorHooks word_vector_hooks_;
    struct WordVectorChart {
        std::unique_ptr<plot::PlotView> view;
        int run = 0;
        size_t version = ~size_t{0};
    } word_vector_chart_;
    struct QuickCheck {
        char input[64] = "";
        std::string word;
        std::vector<std::pair<std::string, double>> rows;
        std::string note;
        bool looked_up = false;
    };
    std::map<int, QuickCheck> quick_checks_;
    std::string word_vector_export_message_;

    // Thread safety
    mutable std::mutex data_mutex_;
    std::filesystem::path generation_folder_;  // Under data_mutex_.
    GenerationPreviewView generation_view_;
    bool show_generations_ = false;

    // Drawn copies of the series (TOFIX134 P0 item 8): reduced to a few
    // thousand points with their smoothed curves, rebuilt only when the data
    // or the smoothing changes. Drawing 100k points and smoothing them every
    // frame held data_mutex_ (and so the training thread) for the frame.
    struct DrawnSeries {
        MetricSeries line;
        std::vector<double> smooth_x;
        std::vector<double> smooth_y;
    };
    struct DrawnCache {
        uint64_t version = ~0ull;
        uint64_t build = 0;  // bumped on every rebuild (data or smoothing)
        int smoothing = 0;
        bool smoothed = false;
        DrawnSeries train_loss, val_loss, train_accuracy, val_accuracy;
        std::vector<MetricSeries> custom;
        std::vector<DrawnSeries> part_train, part_val;  // each loss's (several losses)
    };
    uint64_t data_version_ = 0;
    DrawnCache drawn_;
    // Call with data_mutex_ held.
    const DrawnCache& Drawn();

    // Charts drawn with the shared plot view (TOFIX134 P1 step 1.6): one view
    // per chart in the card and one in its own window.
    struct ChartSlot {
        std::unique_ptr<plot::PlotView> view;
        uint64_t build = ~0ull;
        bool log = false;
    };
    ChartSlot chart_slots_[4][2];  // [loss, accuracy, custom, scale][card, window]
    plot::Series ToPlotSeries(const MetricSeries& full, const MetricSeries& drawn, const std::vector<double>& smooth_x,
                              const std::vector<double>& smooth_y, int colour, bool markers) const;
    plot::Prepared ChartData(int chart) const;
    void DrawChart(int chart, const ImVec2& size, bool fit, bool in_window);

    // Helper methods
    // The header card: state, where it ran, on what data, how it ended, and
    // the Run details fold (core/training_dashboard_presentation BuildHeader).
    void RenderWindow();      // Render() without the pending export
    void RunPendingExport();  // asks where to save, writes, says where it saved
    void RenderTrainingStatus();
    training_dashboard::HeaderFacts HeaderFactsNow() const;
    // Run details > Data: the preparation's file, cache key, memory figures.
    std::vector<training_dashboard::DetailRow> PreparationRows() const;
    void RenderLossPlot(float plot_height);
    void RenderAccuracyPlot(float plot_height);
    void RenderCustomMetricsPlot(float plot_height);
    void RenderKpiCards();
    // The run's own measure as a table, of the best or the last epoch.
    void RenderMeasureTable();
    void RenderScalePlot(float plot_height);
    // What the cards and the insights read (core/training_dashboard_presentation),
    // built once a frame into facts_.
    training_dashboard::RunFacts DashboardFacts() const;
    training_dashboard::RunFacts facts_;
    training_dashboard::Series scale_curve_;  // of measure_; empty for a run without a scale
    void DrawLossPlot(const ImVec2& size, bool fit, bool in_window = false);
    void DrawAccuracyPlot(const ImVec2& size, bool fit, bool in_window = false);
    void DrawCustomMetricsPlot(const ImVec2& size, bool fit, bool in_window = false);
    void RenderChartWindows();
    void RenderEmptyState();
    void RenderControls();
    void RenderCurveSummary();
    void RenderSequenceMetricsSummary();
    void RenderPreferenceWorkspace();
    preference::Run preference_run_;
    int preference_split_ = 0;
    int preference_layer_ = -1;
    void RenderMaterializationSummary();
    // The engine tasks beside a word-vector run (the model run shows them
    // under Run details).
    void RenderActiveTaskSummary();
    void RenderRunComparisonTable();
    void RenderStatistics();
    // Word-vector runs (training_word_vector_runs.cpp).
    void RenderRunSwitcher();
    void RenderWordVectorRun(const WordVectorRun& run);
    void RenderWordVectorStatus(const WordVectorRun& run, const WordVectorRunView& view);
    void RenderWordVectorSteps(const WordVectorRunView& view);
    void RenderWordVectorCards(const WordVectorRunView& view);
    void RenderWordVectorChart(const WordVectorRun& run, const WordVectorRunView& view);
    void RenderWordVectorResult(const WordVectorRun& run, const WordVectorRunView& view);
    void RenderWordVectorQuickCheck(const WordVectorRun& run);
    void RenderWordVectorRunsTable();
    std::string ModelRunSummary() const;

    // Internal helpers
    // Render() already owns data_mutex_; these helpers must only be called
    // while that lock is held. Public entry points acquire the lock first.
    void ClearLocked();
    std::string MetricsCsvLocked() const;
    std::pair<double, double> CalculateEpochWindow(const MetricSeries& series) const;
    // Of the points of `series` in the window, together; the first one's whole
    // range when the window holds none of them.
    ValueRange CalculateVisibleRange(
        const std::vector<const MetricSeries*>& series,
        double min_epoch,
        double max_epoch) const;
    void TrimDataIfNeeded(MetricSeries& series);
    void RecordPanelEvent(const std::string& action,
                          const std::string& detail = "") const;
    double CalculateMean(const std::vector<double>& values, size_t last_n = 10) const;
    double CalculateMin(const std::vector<double>& values) const;
    double CalculateMax(const std::vector<double>& values) const;
};

} // namespace cyxwiz
