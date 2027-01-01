#pragma once

#include <filesystem>

#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>
#include <functional>
#include <map>
#include <utility>
#include "data_loader_run_hooks.h"
#include "../core/studio_toolbar_presentation.h"
#include "../core/menu_presentation.h"
#include "../core/graph_compiler.h"  // for cyxwiz::ValidationIssue
#include "../core/clip_preview.h"
#include "../core/compile_report_presentation.h"
#include "../core/cross_validation_presentation.h"
#include "../core/cross_validation_runner.h"
#include "../core/model_format.h"
#include "graph_training_launcher.h"

namespace cyxwiz {
class ProjectManager;
class TaskProgressPanel;
class TestedRows;
class AsyncTask;
struct DebugArtifactConsistencyInput;
} // namespace cyxwiz

namespace cyxwiz {
class LiveGraphCompile;
class PythonNodeProvider;
}  // namespace cyxwiz

namespace gui {

class NodeEditor;
class DataInputDialog;
class Console;
class Viewport;
class Properties;
class ThemeEditorPanel;
class CloudBrowserPanel;
class CloudDatasetManagerPanel;
class NodeBrowserPanel;
struct MLNode;
struct NodeLink;

} // namespace gui

namespace cyxwiz {
class ToolbarPanel;
class AssetBrowserPanel;
class TrainingPlotPanel;
class ScriptEditorPanel;
class TableViewerPanel;
class AnnotationEditorPanel;
class ConnectionDialog;
class JobStatusPanel;
class P2PTrainingPanel;
class PatternBrowserPanel;
class PythonNodeMakerPanel;
class ResumeRunDialog;
class QueryConsolePanel;
class MonitorPanel;
class VariableExplorerPanel;
class PlotOutputPanel;
class ExportDialog;
class ImportDialog;
class DeploymentDialog;
class ModelPanel;
class StudioDebuggerPanel;
class FeatureImportancePanel;
class HyperparamSearchPanel;
class NASPanel;
struct TrialSetup;
// Model Evaluation panels (Phase 6B)
// Linear Algebra panels (Phase 7)
class LinearAlgebraPanel;
// Optimization & Calculus panels (Phase 9)
class OptimizationPanel;
// Text: Language Model Generation (the data tools are Explore > Text)
class LanguageModelGenerationPanel;
class SpeakPanel;
class CleanPanel;
class ComparePanel;
class AudioPlayer;
// Utilities panels (Phase 12)
class UtilitiesPanel;
// Plugin Manager panel
class PluginManagerPanel;
// Data Studio panel (Phase 1 Week 1)
class DataStudioPanel;
class FoldsView;
// Node Info panel (Phase 2)
class NodeInfoPanel;
class SimulationMonitorPanel;
struct StudioDebuggerSnapshot;
struct StudioDebuggerRunControl;
struct StudioDebuggerRunInputs;
enum class StudioDebuggerRunMode;
} // namespace cyxwiz

namespace scripting {
class ScriptingEngine;
} // namespace scripting

namespace network {
class DataStreamClient;
class GRPCClient;
class JobManager;
} // namespace network

namespace gui {

class MainWindow {
public:
    MainWindow();
    ~MainWindow();

    void Render();
    Console* GetConsole() { return console_.get(); }
    cyxwiz::ScriptEditorPanel* GetScriptEditor() { return script_editor_.get(); }
    NodeEditor* GetNodeEditor() { return node_editor_.get(); }
    // Opens a .cyxgraph on the canvas and brings CyxWiz Studio to the front;
    // `then` runs once it is open. A graph with unsaved changes asks first
    // (NodeEditor::ConfirmReplaceUnsaved) and the answer opens it later. False
    // only when it could not be opened (LoadGraph said why); true when it
    // opened or waits for that answer.
    bool OpenGraphInNodeEditor(const std::string& path, std::function<void()> then = {});

    // Set network components (called by Application after construction)
    void SetNetworkComponents(network::GRPCClient* client, network::JobManager* job_manager);
    
    // Set DataStream client for cloud panels
    void SetDataStreamClient(network::DataStreamClient* client);

    // Get P2PTrainingPanel for job monitoring
    cyxwiz::P2PTrainingPanel* GetP2PTrainingPanel() { return p2p_training_panel_.get(); }

    // Start monitoring a job in P2PTrainingPanel
    void StartJobMonitoring(const std::string& job_id);

    // Check if a script is currently running
    bool IsScriptRunning() const;

    // Python steps that make a node (Make a Python node, Create node from
    // script) still running: closing waits for them.
    std::vector<std::string> NodeStepsRunning() const;

    // Stop any running script
    void StopRunningScript();

    // Check for unsaved files in Script Editor
    bool HasUnsavedFiles() const;
    std::vector<std::string> GetUnsavedFileNames() const;
    void SaveAllFiles();
    void AutoSaveFiles();  // File > Auto Save: only what already has a file

    // Get the scripting engine
    std::shared_ptr<scripting::ScriptingEngine> GetScriptingEngine() { return scripting_engine_; }

    // Prepare for shutdown - stops all background threads before destruction
    // Call this before destroying MainWindow for faster, cleaner shutdown
    void PrepareForShutdown();

    // A sound is playing: its playhead needs the full frame rate.
    bool SoundPlaying() const;

    // Exit request callback (set by Application to trigger window close)
    using ExitRequestCallback = std::function<void()>;
    void SetExitRequestCallback(ExitRequestCallback callback) { exit_request_callback_ = callback; }
    // Opens a .py or .cyx file in the Script Editor and shows the editor.
    void OpenScriptFile(const std::string& file_path);

    // Debug logging pointers (set by Application)
    void SetIdleLogPtr(bool* ptr);

    // Project settings persistence
    void SaveProjectSettings();      // Save current editor settings and layout to project
    void LoadProjectSettings();      // Load editor settings and layout from project
    void SaveLayout();               // Save only ImGui layout to project

    // Called when project is opened/closed
    void OnProjectOpened(const std::string& project_root);
    void OnProjectClosed(const std::string& project_root);
    void OnProjectVenvReady(const std::string& project_root);

private:
    // The Export Model dialog for the trained model (a layer stack or a graph
    // with branches), opened on the format the menu asked for.
    void OpenModelExport(cyxwiz::ModelFormat requested_format);
    void RenderDockSpace();
    void BuildInitialDockLayout();
    void RegisterPanelsWithSidebar();
    void SetDefaultPanelVisibility(bool force = false);  // Hide tool panels, show only core panels
    std::map<std::string, bool> default_panel_visibility_;  // registered panels before any saved state
    void RenderSidebar();
    void RenderStatusBar();
    // Renders a panel under a frame-metrics timer (Tools > Diagnostics > Frame Time Overlay).
    template <class PanelPtr>
    void TimedRender(const char* name, PanelPtr& panel);
    // Status bar height follows the interface text size (TOFIX129).
    static float StatusBarHeight();
    void RenderPythonEnvSetupStatus(const cyxwiz::ProjectManager& pm);
    void RenderPythonRestartNotice();
    void DetectKeyboardContext();
    void HandleGlobalShortcuts();

    // Training from node graph
    void StartTrainingFromGraph(const std::vector<MLNode>& nodes, const std::vector<NodeLink>& links,
                                std::string canvas_dataset = {});
    // Trains the canvas graph and shows the Training Dashboard (an RL graph has its own).
    void TrainCanvasGraph();

    // Testing from node graph
    // batch_limit: the first batches of the test part only (Run Quick Test);
    // 0 = the whole test part.
    void StartTestingFromGraph(const std::vector<MLNode>& nodes, const std::vector<NodeLink>& links,
                               int batch_limit = 0);
    void StartTestingWithConfig(const std::vector<MLNode>& nodes,
        const std::vector<NodeLink>& links, cyxwiz::TrainingConfiguration config, int batch_limit);
    std::shared_ptr<cyxwiz::AsyncTask> test_preparation_task_;
    uint64_t test_model_serial_ = 0;  // the tested model (ActiveModelInfo::serial), kept with its rows
    std::string test_checkpoint_;     // its checkpoint; empty: the model was not saved
    std::string tested_model_;        // it in words (ActiveModelWords)
    std::string tested_dataset_;      // the data its test reads
    std::shared_ptr<cyxwiz::TestedRows> tested_rows_;  // reads them again for its results
    std::shared_ptr<int> test_callback_lifetime_ = std::make_shared<int>(0);
    // A launch marked for another runner: Results > Cross-validation / Learning
    // curve (TOFIX129 D4), Hyperparameter Search and Neural Architecture
    // Search's Train the best N (TOFIX178 T4) mark the next
    // Train launch as theirs; it goes through Train's checks, data loads,
    // memory question and preparation, and only the dispatch differs.
    struct MarkedLaunch {
        std::string what;  // "Cross-validation", for the log
        // Makes the dispatch once the launch's data is loaded, for the graph
        // as it is then: a load names its dataset anew, so a runner that
        // kept the graph from the press would look for one nothing has.
        std::function<::gui::GraphTrainingDispatch(const std::vector<MLNode>&, const std::vector<NodeLink>&)> dispatch_for;
        std::function<void(const std::string&)> not_started;  // it stopped before its dispatch: why
        // The graph launched is the canvas's (its recipes count in the model
        // fingerprint); false: an architecture search's graph.
        bool editor_graph = true;
        // A graph that trains nothing (a cross-validation of the model steps
        // before its Data Split, TOFIX272 272.3): after Train's data loads,
        // this runs instead of the compile gate and the dispatch, with the
        // canvas graph as it is then (a load names its dataset anew).
        std::function<void(const std::vector<MLNode>&, const std::vector<NodeLink>&)> without_training{};
        // Train on all rows (TOFIX272 272.4): Train's own run (the Training
        // Dashboard, the pins, the trained model in use) on the rows a
        // cross-validation used. Its data steps run again with those rows
        // as the Train rows (PrepareAllRowsSteps), never from the canvas's
        // prepared table or the prepared-data cache, and nothing it
        // prepares is kept there. With `without_training`: the fit of a
        // graph that trains nothing on those rows (its Test input loads too).
        bool all_rows = false;
        std::string all_rows_table{};  // the table this launch trains from (AllRowsTableName)
        // Once the queued launch ended (the launcher's on_launch_end): the
        // run started, or why not. Empty: the launch hears only the refusals
        // before its dispatch (not_started).
        std::function<void(bool started, const std::string& why)> launch_ended{};
        // The card's Cancel was pressed while the launch's data steps ran:
        // their task may have ended already, with its completion to come.
        bool cancelled = false;
    };
    std::optional<MarkedLaunch> marked_launch_;
    // A Train press (toolbar, canvas, report, debugger, Resume) while a
    // marked launch waits for its loads, its data steps or the memory
    // question would be taken for that launch's own continuation: refused
    // (and logged) until it started or stopped.
    bool TrainPressRefused() const;
    // The launch under way is Train's own run (a plain Train, or Train on
    // all rows): the Training Dashboard shows it. A launch marked for another
    // runner (a cross-validation, a learning curve, a search) and a fit that
    // trains nothing leave the Dashboard as it is, the last run's figures:
    // their own view says the data loads or the data steps run.
    bool LaunchShowsOnDashboard() const;
    // The fingerprint "the graph changed since this run" compares: the
    // model's, of the part of the graph the folds read
    // (FoldsGraphWithoutTestInput).
    std::string FoldsFingerprintOf(const std::vector<MLNode>& nodes, const std::vector<NodeLink>& links) const;
    // Train's launch ends here and does not come back: the picked resume
    // checkpoint is dropped (pending_resume_from_), and a marked launch
    // still waiting hears why it did not start.
    void EndTrainLaunch(const std::string& why);
    // The searches that train through a marked launch.
    enum class SearchRunner { None, Parameters, Architecture };
    // Why another run cannot start now ("" when it can); `starting` is not
    // counted (it is already preparing its own launch).
    std::string LaunchBlocker(SearchRunner starting = SearchRunner::None) const;
    // Cross-validation / learning curve: the prepared table goes to
    // core/cross_validation_runner on a task.
    struct FoldsLaunch {
        std::shared_ptr<cyxwiz::FoldsView> view;
        cyxwiz::CrossValidationSettings settings;
        std::string results_table;  // where the finished run's table is published
        // The graph launched, captured on the UI thread: each fold runs its
        // data steps before the Data Split from it.
        cyxwiz::CrossValidationGraph graph;
        // The same launch with the graph as it is once its data is loaded.
        FoldsLaunch Of(const std::vector<MLNode>& nodes, const std::vector<NodeLink>& links) const {
            return {view, settings, results_table, {nodes, links, graph.roots}};
        }
    };
    // The graph's Cross-Validation / Learning Curves node (the first one), read.
    struct FoldsNode {
        int id = -1;
        std::string name;
        cyxwiz::CrossValidationSettings settings;
        std::string results_table;
        std::string error;
    };
    std::optional<FoldsNode> FindFoldsNode(bool learning_curve) const;
    // Results' Add to the graph: the node after the graph's Data Input.
    std::string AddFoldsNode(bool learning_curve, const cyxwiz::CrossValidationSettings& settings);
    // What Results' fold views set before a run: the graph's target kind and
    // split shares, and (time to event) the strata choices and the events
    // the folds would use, counted once per table; for a graph that fits
    // classes, the column whose shares its folds keep.
    cyxwiz::folds_view::GraphTarget FoldsGraphTarget();
    // Keyed by the dataset's name, the table itself (weakly: a table freed and
    // another made at its address is not the same one) and the event column.
    struct FoldsEventCount {
        std::string dataset;
        std::weak_ptr<const arrow::Table> table;
        std::string event_column;
        int64_t events = -1;
        std::vector<std::string> columns;
    };
    FoldsEventCount folds_event_count_;
    // The results tables cross-validation registered, with the graph each
    // ran on (folds_view::GraphIdentity): released when another graph or
    // project opens, as the canvas runs' tables are, unless the name now
    // holds another table.
    struct FoldsResultsTable {
        std::string name;
        std::weak_ptr<arrow::Table> table;
        std::string graph;
    };
    std::vector<FoldsResultsTable> folds_results_tables_;
    std::string OpenGraphIdentity() const;
    void ReleaseOtherGraphsFoldsTables();
    uint64_t folds_task_ = 0;  // the running cross-validation / learning curve task
    void StartFoldsFromGraph(std::shared_ptr<cyxwiz::FoldsView> view, const cyxwiz::CrossValidationSettings& settings);
    ::gui::GraphTrainingDispatch MakeFoldsDispatch(const FoldsLaunch& launch);
    // The run on a task that reports into the view and publishes the
    // finished run's table: `run` is RunCrossValidation or
    // RunFittedModelCrossValidation with the launch's settings.
    using FoldsRun = std::function<cyxwiz::CrossValidationOutcome(const cyxwiz::CrossValidationCallbacks&)>;
    void StartFoldsTask(const FoldsLaunch& launch, FoldsRun run);
    // The graph as the folds and the all-rows runs read it, with the
    // project's folders.
    cyxwiz::CrossValidationGraph FoldsGraphOf(std::vector<MLNode> nodes, std::vector<NodeLink> links) const;
    // Results > Cross-validation's Train on all rows (TOFIX272 272.4), after a
    // finished run of the open graph: a marked launch that trains through
    // Train on the rows the folds used for `request.epochs` (no validation
    // part, the graph's test rows kept for Test), or, for a graph that trains
    // nothing, one fit of its model steps on them. "" when it was taken; the
    // view hears later how it ended.
    std::string StartTrainOnAllRows(std::shared_ptr<cyxwiz::FoldsView> view,
                                    const cyxwiz::folds_view::AllRowsRequest& request);
    // The all-rows launch's data steps (then Train goes on with their table),
    // or the fit on all rows, on a task.
    void StartAllRowsSteps(const std::vector<MLNode>& nodes, const std::vector<NodeLink>& links,
                           const cyxwiz::TrainingConfiguration& config, const std::string& table);
    void StartAllRowsFit(std::weak_ptr<cyxwiz::FoldsView> view, std::vector<MLNode> nodes, std::vector<NodeLink> links,
                         std::string strata_column);
    uint64_t all_rows_task_ = 0;
    bool all_rows_fitting_ = false;  // the task is a fit, not the steps of a launch
    uint64_t all_rows_launches_ = 0;  // numbers each launch's table
    // A started launch's table is kept with the graph (folds_results_tables_);
    // an earlier launch's goes then unless its model is the one in use. A
    // launch that stopped takes its table out of the registry.
    void KeepAllRowsTable(const std::string& table, const std::string& run_graph);
    void ReleaseAllRowsTable(const std::string& table);
    // The card's Cancel: the steps or the fit task, a launch still waiting,
    // or its preparation.
    void CancelAllRows();
    void ShowTrainingDashboard();
    // The open graph's model fingerprint (NodeEditor::ModelFingerprint), worked
    // out again only after a change (EditorGraphHash moves with every edit, in
    // every mode, inside a collapsed recipe too): the folds view compares it
    // with the run's every frame.
    std::string FoldsGraphFingerprint();
    uint64_t folds_fingerprint_hash_ = 0, folds_fingerprint_generation_ = 0, folds_fingerprint_revision_ = 0;
    std::string folds_fingerprint_;
    // Hyperparameter Search's trials and Architecture Search's versions: the
    // prepared data becomes a TrialSetup for the runner's panel.
    void StartTrialsFromGraph(SearchRunner runner, std::vector<MLNode> nodes, std::vector<NodeLink> links);
    ::gui::GraphTrainingDispatch MakeTrialsDispatch(std::vector<MLNode> nodes, std::vector<NodeLink> links,
                                                    std::function<void(cyxwiz::TrialSetup)> begin,
                                                    std::function<void(const std::string&)> not_started);
    // The Data Loader dialog's "Find the largest that fits": a marked launch
    // prepares the open graph's data as Train does, then the search tries batch
    // sizes on the worker that calls it.
    ::gui::DataLoaderRunHooks::BatchSizeSearch LargestBatchSearchFromGraph(int first);
    // The Model window's learning rate range test (TOFIX129 D11): a marked
    // launch whose dispatch trains with config.learning_rate_range; the
    // trained model in use is kept. "" when it starts (or waits for the
    // data), else why not.
    std::string StartLearningRateRangeTest(const cyxwiz::LearningRateRangeSettings& settings);


    // Compile the current graph as a dry-run (no training) and show results in a popup
    void CompileGraphAndReport();
    void RenderCompileResultPopup();
    // Opens the compile report (main_window_compile_report.cpp) for what the
    // compile found, or for why Train / Local Debug / a checkpoint load
    // stopped (`stop_reason`, empty when the findings say it).
    void ShowCompileReport(cyxwiz::compile_report::Mode mode, std::string stop_reason = {});
    // The missing-values fix in that report (TOFIX223 0.3): the cards from
    // the state below, the steps each action adds and removes, and the
    // training "Fix and train" starts once its steps are on the canvas.
    struct MissingValuesEntry;
    void ShowMissingValuesReport(std::vector<MissingValuesBlock> blocks, const std::vector<MLNode>& nodes,
                                 const std::string& source_dataset);
    void RefreshMissingValuesReport();
    void RenderMissingValuesCards();
    // `steps` in the card's order: all go after the step that feeds the Data
    // Split, as one chain in that order.
    void AddMissingValuesSteps(MissingValuesEntry& entry, const std::vector<cyxwiz::missing_values_fix::Step>& steps);
    void RemoveMissingValuesSteps(MissingValuesEntry& entry, bool label);
    void LeaveColumnOut(size_t entry, const std::string& column);
    // The entry's steps checked against the canvas; true when what it says changed.
    bool SyncMissingValuesEntry(MissingValuesEntry& entry);
    void TrackMissingValuesSteps();
    void WireMissingValuesDashboard();
    // User-facing failure for an action that has no result panel of its own
    // (checkpoint load, Run Test refusals): shown on screen, also logged.
    void ShowOperationError(std::string title, std::string message);
    void LoadCheckpointForTesting();
    void RenderOperationErrorPopup();
    void RenderMaterializationMemoryConfirmationPopup();
    bool BuildStudioDebuggerSession(cyxwiz::StudioDebuggerSnapshot& session,
                                    cyxwiz::StudioDebuggerRunMode mode,
                                    int sample_index);
    bool BuildStudioDebuggerSessionFromSnapshot(cyxwiz::StudioDebuggerSnapshot& session,
                                                cyxwiz::StudioDebuggerRunMode mode,
                                                int sample_index,
                                                std::vector<MLNode> nodes,
                                                std::vector<NodeLink> links,
                                                int explain_node_id = -1,
                                                const cyxwiz::StudioDebuggerRunControl* control = nullptr,
                                                const cyxwiz::StudioDebuggerRunInputs* inputs = nullptr);
    void RecordArtifactConsistencyTrace(
        const cyxwiz::DebugArtifactConsistencyInput& input);
    // File > Open Model File's graph on the canvas (weights not loaded), and
    // the artifact check of what was read. False when Studio could not load it.
    bool OpenModelFileGraph(const cyxwiz::ProbeResult& probe, const std::string& graph_json,
                            const std::string& input_path);

    // Run Local Debug (F6) as a background Studio Debugger run: compile
    // gate, preflight, then one synthetic forward/backward pass.
    void LocalDebugGraphAndReport();

    // Shared compile pass used by both the explicit Compile button and
    // the Train button's pre-flight gate. Populates compile_result_*
    // members from a fresh GraphCompiler::Compile call. When requested, hand
    // the caller that same configuration only after every launch check passes.
    void BuildCompileResult(const std::vector<MLNode>& nodes,
                            const std::vector<NodeLink>& links,
                            cyxwiz::TrainingConfiguration* accepted = nullptr,
                            bool* device_only_blocker = nullptr);

    // The compile report (TOFIX129 B3): the findings, placements and
    // configuration of the last compile, and the report built from them when
    // the popup opens (core/compile_report_presentation).
    bool show_compile_result_popup_ = false;
    bool show_operation_error_popup_ = false;
    std::string operation_error_title_;
    std::string operation_error_message_;
    bool compile_result_success_ = false;
    bool compile_result_has_config_ = false;
    std::shared_ptr<const cyxwiz::RLTrainingConfiguration> compile_result_rl_;  // an RL graph's compile
    cyxwiz::compile_report::ConfigFacts compile_result_config_;
    std::vector<cyxwiz::ValidationIssue> compile_result_issues_;
    std::vector<cyxwiz::BackendPlacementEntry> compile_result_backend_placements_;
    cyxwiz::compile_report::Report compile_report_;
    cyxwiz::compile_report::Mode compile_report_mode_ = cyxwiz::compile_report::Mode::Compile;
    cyxwiz::compile_report::Input compile_report_input_;  // the report's input, rebuilt as the fix acts

    // Each input training refused for missing values, what was done there and
    // the steps added for it. What the card says follows the canvas: a step
    // is matched by id, type and name (an id another graph or an undo reused
    // is not ours), a step the canvas no longer has makes its group open
    // again, and one a redo puts back is taken back.
    struct MissingValuesEntry {
        struct AddedStep {
            int id = -1;
            NodeType type = NodeType::FilterRows;
            std::string name;
        };
        MissingValuesBlock block;
        std::string input_name;
        std::string source_dataset;  // the Data Input's own dataset (its column roles)
        std::string supplied_role;   // the Dashboard's run: a supplied input refused ("Validation" / "Test")
        cyxwiz::missing_values_fix::Done features = cyxwiz::missing_values_fix::Done::No;  // from the steps
        cyxwiz::missing_values_fix::Done label = cyxwiz::missing_values_fix::Done::No;
        std::vector<std::string> left_out;
        std::vector<AddedStep> feature_steps, label_steps;                // on the canvas
        std::vector<AddedStep> undone_feature_steps, undone_label_steps;  // removed; taken back on a redo
        // Requested, not on the canvas yet (ids -1), and the largest node id
        // before the request: a new node has a larger one.
        std::vector<AddedStep> awaiting_feature, awaiting_label;
        int awaiting_after_id = -1;
        uint64_t graph_generation = 0;  // the canvas graph it was made for
    };
    std::vector<MissingValuesEntry> missing_values_;
    MissingValuesEntry dashboard_missing_;  // the Training Dashboard's refused run (one at a time)
    cyxwiz::missing_values_fix::NumberFill missing_values_fill_ = cyxwiz::missing_values_fix::NumberFill::Mean;
    // Start training once the fix's steps are on the canvas (Fix and train,
    // the Dashboard's Train again): never from inside a panel's drawing.
    bool train_after_missing_values_fix_ = false;
    bool train_after_from_dashboard_ = false;  // Train again: the Dashboard's card must be fixed
    bool reopen_missing_values_report_ = false;  // Fix and train could not add a step: show the report again

    // Main-thread confirmation state for a warning/risky operator estimate.
    // The worker is not queued until the user accepts this frozen graph copy.
    bool show_materialization_memory_confirmation_popup_ = false;
    bool materialization_memory_confirmation_accepted_once_ = false;
    int materialization_memory_confirmation_node_id_ = -1;
    uint64_t materialization_memory_confirmation_estimated_bytes_ = 0;
    uint64_t materialization_memory_confirmation_available_bytes_ = 0;
    uint64_t materialization_memory_confirmation_budget_bytes_ = 0;
    std::string materialization_memory_confirmation_detail_;
    std::string materialization_memory_confirmation_risk_;
    std::string materialization_memory_confirmation_node_;
    int accepted_materialization_memory_node_id_ = -1;
    uint64_t accepted_materialization_memory_estimated_bytes_ = 0;
    std::string accepted_materialization_memory_risk_;
    std::vector<MLNode> pending_memory_confirmation_nodes_;
    std::vector<NodeLink> pending_memory_confirmation_links_;

    // Train or a Studio Debugger run on a reopened project: the Data Inputs
    // it has not loaded load first, each through an unshown Data Input dialog
    // (the same Apply as its OK), then what asked starts with the loaded graph.
    struct DataInputLoad {
        int node_id = -1;
        std::string node_name;
        std::unique_ptr<DataInputDialog> dialog;
    };
    struct DebugRunAfterLoads {
        cyxwiz::StudioDebuggerRunMode mode;
        int sample_index = 0;
        int explain_node_id = -1;
        int smoke_target = 100;
        bool check_pipeline = false;
    };
    std::vector<DataInputLoad> data_input_loads_;
    std::string data_input_loads_project_;
    uint64_t data_input_loads_graph_ = 0;  // the graph they load for (NodeEditor::GraphGeneration)
    std::string data_input_loads_names_;
    bool train_after_loads_ = false;
    bool data_items_after_loads_ = false;  // a debugger view waits for the loads
    std::optional<DebugRunAfterLoads> debug_run_after_loads_;
    // The names of the Data Inputs loading for the graph (started here when
    // none are), empty when its data is loaded. `readers`: the nodes whose
    // inputs the run reads (empty: the Data Loaders).
    std::string StartDataInputLoads(const std::vector<MLNode>& nodes, const std::vector<NodeLink>& links,
                                    const std::vector<int>& readers = {});
    // Train on a graph whose Training Dataset path has pipeline-run steps
    // (SQL, Text Clean ...): run them first, then train on the result.
    bool StartTrainingPipelineRun(const std::vector<MLNode>& nodes, const std::vector<NodeLink>& links);
    void PollTrainingPipelineRun();
    struct TrainingPipelineRun {
        std::shared_ptr<cyxwiz::AsyncTask> task;
        int feeder = -1;
        std::string project;
    };
    std::optional<TrainingPipelineRun> training_pipeline_run_;
    void PollDataInputLoads();

    // The last Local Debug run (TOFIX178 UI-1): passed or failed, when, why,
    // and the ModelGraphHash of the graph it ran on. The canvas bar shows
    // it; StartTrainingFromGraph warns when it is not a pass on the graph as
    // it is now, or, under EngineConfig::RequireDebugBeforeTrain(), refuses.
    cyxwiz::studio_toolbar::DebugInputs local_debug_;
    uint64_t local_debug_graph_hash_ = 0;
    uint64_t InspectorGraphHash();
    uint64_t inspector_generation_ = 0, inspector_revision_ = 0, inspector_hash_ = 0;
    double local_debug_checked_at_ = -1.0;
    // Twice a second: is the canvas still the graph the run used?
    void UpdateLocalDebugStatus();

    // Original panels
    std::unique_ptr<NodeEditor> node_editor_;
    std::unique_ptr<Console> console_;
    std::unique_ptr<Viewport> viewport_;
    std::unique_ptr<Properties> properties_;
    // Background compile of the canvas graph (TOFIX123): Properties AS
    // COMPILED card, link colours and tooltips follow it.
    std::unique_ptr<cyxwiz::LiveGraphCompile> live_compile_;
    uint64_t live_compile_serial_seen_ = 0;
    // The open graph's Mel Spectrogram for a recording's preview, worked out
    // when the graph changes.
    std::string clip_graph_seen_;
    std::optional<cyxwiz::clip::GraphMel> clip_graph_mel_;
    uint64_t live_compile_clears_seen_ = 0;  // the node editor's ValidationClears when its pins were last coloured
    // Scopes the dataset catalog subscription that recompiles the graph when a
    // dataset is added, replaced or removed (declared after live_compile_, so
    // it goes first).
    std::shared_ptr<int> live_compile_datasets_ = std::make_shared<int>(0);
    void UpdateLiveCompile();
    // Python node bundles (TOFIX125 P4): registered from <project>/nodes,
    // the user nodes folder and plugin nodes/ folders; Python is started
    // here, on the UI thread, when a Python node needs it.
    std::unique_ptr<cyxwiz::PythonNodeProvider> python_node_provider_;
    double python_nodes_checked_at_ = -1.0;
    std::string python_start_error_logged_;
    bool graph_needs_python_ = false;  // the open graph uses an approved Python node
    void UpdatePythonNodes();
    // The running interpreter follows the open project's environment: moved
    // in place when it can be, otherwise a restart is asked for.
    void SyncProjectPython();
    std::string python_restart_reason_;  // non-empty: this project needs a restart
    std::string python_restart_project_; // the project that verdict is for
    bool python_sync_pending_ = false;   // a project closed: sync on the next frame

    // New panel system
    std::unique_ptr<cyxwiz::ToolbarPanel> toolbar_;
    std::shared_ptr<cyxwiz::AudioPlayer> audio_player_;  // one sound at a time, whatever window plays it
    std::unique_ptr<cyxwiz::AssetBrowserPanel> asset_browser_;
    std::shared_ptr<cyxwiz::TrainingPlotPanel> training_plot_panel_;
    std::unique_ptr<cyxwiz::ScriptEditorPanel> script_editor_;
    std::unique_ptr<cyxwiz::TableViewerPanel> table_viewer_;
    std::unique_ptr<cyxwiz::AnnotationEditorPanel> annotation_editor_panel_;
    std::unique_ptr<cyxwiz::ConnectionDialog> connection_dialog_;
    std::unique_ptr<cyxwiz::JobStatusPanel> job_status_panel_;
    std::unique_ptr<cyxwiz::P2PTrainingPanel> p2p_training_panel_;
    std::unique_ptr<cyxwiz::TaskProgressPanel> task_progress_panel_;
    std::unique_ptr<cyxwiz::PatternBrowserPanel> pattern_browser_;
    // The side panels the Studio Debugger's Full size hid, shown again when
    // it turns off (TOFIX178 D1).
    std::vector<bool*> debugger_hidden_panels_;
    std::unique_ptr<cyxwiz::QueryConsolePanel> query_console_;
    std::unique_ptr<cyxwiz::PythonNodeMakerPanel> python_node_maker_;
    // Train > Resume a run... (TOFIX242 2.6h), and the resume checkpoint the
    // launch StartTrainingFromGraph runs continues. It lives only while that
    // launch waits for its data loads, data steps or memory question (they
    // come back to StartTrainingFromGraph); every end of the launch
    // (EndTrainLaunch) and every Train click clears it.
    std::unique_ptr<cyxwiz::ResumeRunDialog> resume_run_dialog_;
    std::filesystem::path pending_resume_from_;
    void OpenResumeRunDialog();
    std::string TrainingBusyReason() const;
    std::unique_ptr<gui::ThemeEditorPanel> theme_editor_;
    std::unique_ptr<cyxwiz::MonitorPanel> monitor_panel_;
    std::unique_ptr<cyxwiz::VariableExplorerPanel> variable_explorer_;
    std::unique_ptr<cyxwiz::PlotOutputPanel> plot_output_panel_;
    std::unique_ptr<cyxwiz::ExportDialog> export_dialog_;
    std::unique_ptr<cyxwiz::ImportDialog> import_dialog_;
    std::unique_ptr<cyxwiz::DeploymentDialog> deployment_dialog_;
    std::unique_ptr<cyxwiz::StudioDebuggerPanel> studio_debugger_panel_;

    // Model Analysis panels (Phase 2)
    std::unique_ptr<cyxwiz::ModelPanel> model_panel_;

    // Statistics panels (Phase 4)

    // Advanced Tools panels (Phase 5)
    std::unique_ptr<cyxwiz::FeatureImportancePanel> feature_importance_panel_;
    std::unique_ptr<cyxwiz::HyperparamSearchPanel> hyperparam_search_panel_;
    std::unique_ptr<cyxwiz::NASPanel> nas_panel_;

    // Clustering panels (Phase 6A)

    // Model Evaluation panels (Phase 6B)

    // Linear Algebra panels (Phase 7)
    std::unique_ptr<cyxwiz::LinearAlgebraPanel> linear_algebra_panel_;

    // Optimization & Calculus panels (Phase 9)
    std::unique_ptr<cyxwiz::OptimizationPanel> optimization_panel_;

    // Text: Language Model Generation
    std::unique_ptr<cyxwiz::LanguageModelGenerationPanel> language_model_generation_panel_;
    std::unique_ptr<cyxwiz::SpeakPanel> speak_panel_;
    std::unique_ptr<cyxwiz::CleanPanel> clean_panel_;
    std::unique_ptr<cyxwiz::ComparePanel> compare_panel_;

    // Utilities panels (Phase 12)
    std::unique_ptr<cyxwiz::UtilitiesPanel> utilities_panel_;
    
    // Cloud panels (DataStream)
    std::unique_ptr<gui::CloudBrowserPanel> cloud_browser_panel_;
    std::unique_ptr<gui::NodeBrowserPanel> node_browser_panel_;
    std::unique_ptr<cyxwiz::NodeInfoPanel> node_info_panel_;
    std::unique_ptr<cyxwiz::SimulationMonitorPanel> simulation_monitor_panel_;
    std::unique_ptr<gui::CloudDatasetManagerPanel> cloud_dataset_manager_panel_;

    // Plugin Manager
    std::unique_ptr<cyxwiz::PluginManagerPanel> plugin_manager_panel_;

    // Data Studio (Phase 1 Week 1)
    std::unique_ptr<cyxwiz::DataStudioPanel> data_studio_panel_;

    // Scripting engine (shared between panels)
    std::shared_ptr<scripting::ScriptingEngine> scripting_engine_;


    bool first_time_layout_;
    std::optional<cyxwiz::menu::StudioLayout> requested_layout_;
    int front_tabs_countdown_ = 0;  // frames until the default tabs come to the front

    // Network components
    network::JobManager* job_manager_ = nullptr;
    network::DataStreamClient* datastream_client_ = nullptr;
    std::string monitoring_job_id_;


    // Exit request callback
    ExitRequestCallback exit_request_callback_;
};

} // namespace gui
