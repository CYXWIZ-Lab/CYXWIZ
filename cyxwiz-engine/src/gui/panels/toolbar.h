#pragma once

#include "../../core/storage_caches.h"
#include "../panel.h"
#include "python_settings_panel.h"
#include "auth/auth_client.h"
#include "common/server_address_view.h"
#include "common/server_ca_view.h"
#include "../../core/backend_pack_manager_model.h"
#include "../../core/credential_store.h"
#include "../../core/data_sources_presentation.h"
#include "../../core/hub_datasets.h"
#include "../../core/menu_presentation.h"
#include "../../core/model_format.h"
#include "../../core/engine_config.h"
#include "../dialogs/create_project_dialog.h"
#include "../dialogs/new_file_dialog.h"
#include "../dialogs/about_dialog.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <functional>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>
#include <unordered_map>
#include <memory>
#include <future>
#include <filesystem>

// Forward declarations to avoid including device.h (which pulls in CUDA/OpenCL headers)
namespace cyxwiz {
    enum class DeviceType;
    struct DeviceInfo;
    class AsyncTask;
    class RouteQualificationService;
    struct RouteQualificationProgress;
    struct RouteQualificationSnapshot;
    struct RoutePerformanceRecommendation;
    namespace runtime {
        class BackendPackLifecycleService;
    }
}

namespace cyxwiz {

/**
 * Top Toolbar Panel
 * Renders main menu bar with File, Edit, View, Nodes, Train, Dataset, Script, Deploy, Plots, Help
 */
class ToolbarPanel : public Panel {
public:
    ToolbarPanel();
    ~ToolbarPanel() override;

    void Render() override;

    // Command Palette (Ctrl+P)
    void OpenCommandPalette();
    // One FontAwesome icon per action meaning; empty when the action has none.
    static const char* IconForAction(const std::string& id);
    bool IsCommandPaletteOpen() const { return show_command_palette_; }

    // User profile popup (for custom title bar integration)

    // Callbacks
    void SetStudioLayoutCallback(std::function<void(menu::StudioLayout)> callback) {
        studio_layout_callback_ = std::move(callback);
    }
    void SetSaveLayoutCallback(std::function<void()> callback) { save_layout_callback_ = callback; }
    void SetSaveProjectSettingsCallback(std::function<void()> callback) { save_project_settings_callback_ = callback; }
    void SetConnectToServerCallback(std::function<void()> callback) { connect_to_server_callback_ = callback; }
    void SetDeployToServerCallback(std::function<void()> callback) { deploy_to_server_callback_ = callback; }
    void SetImportDatasetCallback(std::function<void()> callback) { import_dataset_callback_ = callback; }
    void SetCreateCustomDatasetCallback(std::function<void()> callback) { create_custom_dataset_callback_ = callback; }
    void SetAugmentDatasetCallback(std::function<void()> callback) { augment_dataset_callback_ = callback; }
    void SetDatasetStatisticsCallback(std::function<void()> callback) { dataset_statistics_callback_ = callback; }
    void SetCompileGraphCallback(std::function<void()> callback) { compile_graph_callback_ = callback; }
    void SetLocalDebugCallback(std::function<void()> callback) { local_debug_callback_ = callback; }
    void SetStartTrainingCallback(std::function<void()> callback) { start_training_callback_ = callback; }
    void SetPauseTrainingCallback(std::function<void()> callback) { pause_training_callback_ = callback; }
    void SetResumeTrainingCallback(std::function<void()> callback) { resume_training_callback_ = callback; }
    // File > Save: project settings, open scripts and the graph (TOFIX129 G4).
    void SetSaveProjectCallback(std::function<void()> callback) { save_project_callback_ = callback; }
    void SetStopTrainingCallback(std::function<void()> callback) { stop_training_callback_ = callback; }
    // Train > Stop and keep a checkpoint, Train > Resume a run...
    void SetStopTrainingWithCheckpointCallback(std::function<void()> callback) {
        stop_training_with_checkpoint_callback_ = std::move(callback);
    }
    void SetResumeRunCallback(std::function<void()> callback) { resume_run_callback_ = std::move(callback); }
    void SetTrainingSettingsCallback(std::function<void()> callback) { training_settings_callback_ = callback; }
    void SetRLDashboardCallback(std::function<void()> callback) { rl_dashboard_callback_ = std::move(callback); }
    void SetOptimizerSettingsCallback(std::function<void()> callback) { optimizer_settings_callback_ = callback; }

    // Node editor callbacks
    void SetAddDenseNodeCallback(std::function<void()> cb) { add_dense_node_callback_ = cb; }
    void SetAddConvNodeCallback(std::function<void()> cb) { add_conv_node_callback_ = cb; }
    void SetAddPoolingNodeCallback(std::function<void()> cb) { add_pooling_node_callback_ = cb; }
    void SetAddDropoutNodeCallback(std::function<void()> cb) { add_dropout_node_callback_ = cb; }
    void SetAddBatchNormNodeCallback(std::function<void()> cb) { add_batchnorm_node_callback_ = cb; }
    void SetAddAttentionNodeCallback(std::function<void()> cb) { add_attention_node_callback_ = cb; }
    void SetDuplicateNodesCallback(std::function<void()> cb) { duplicate_nodes_callback_ = cb; }
    void SetDeleteNodesCallback(std::function<void()> cb) { delete_nodes_callback_ = cb; }
    void SetGroupNodesCallback(std::function<void()> cb) { group_nodes_callback_ = cb; }
    void SetUngroupNodesCallback(std::function<void()> cb) { ungroup_nodes_callback_ = cb; }
    // Nodes > Freeze: the command is one of NodeEditor::RunFreezeCommand's.
    void SetFreezeNodesCallback(std::function<void(const std::string&)> cb) { freeze_nodes_callback_ = cb; }

    void SetOpenPythonNodeMakerCallback(std::function<void()> callback) { open_python_node_maker_callback_ = callback; }
    void SetOpenThemeEditorCallback(std::function<void()> callback) { open_theme_editor_callback_ = callback; }
    void SetOpenProfilerCallback(std::function<void()> callback) { open_profiler_callback_ = callback; }
    // Tools > Monitoring opens the Monitor window on a tab ("system", "memory", "loaded_data", "frames").
    void SetOpenMonitorCallback(std::function<void(const std::string&)> callback) { open_monitor_callback_ = std::move(callback); }
    void SetOpenScriptCallback(std::function<void()> callback) { open_script_callback_ = callback; }
    void SetOpenScriptInEditorCallback(std::function<void(const std::string&)> callback) { open_script_in_editor_callback_ = callback; }
    void SetOpenPythonConsoleCallback(std::function<void()> callback) { open_python_console_callback_ = callback; }
    void SetRunScriptCallback(std::function<void()> callback) { run_script_callback_ = callback; }
    void SetStopScriptCallback(std::function<void()> callback) { stop_script_callback_ = callback; }

    // Menu bar state (TOFIX129): the menus, palette and shortcut handler read
    // the same snapshot every frame.
    struct MenuStateSnapshot {
        menu::Context focus = menu::Context::Any;
        int selected_nodes = 0;
        menu::TrainingState training = menu::TrainingState::Idle;
        bool run_keeps_checkpoints = false;  // Stop and keep a checkpoint
        bool rl_run = false;                 // the run in `training` is the canvas's RL run
        bool rl_comparing = false;           // it has ended and compares its two policies
        std::string rl_busy;                 // an RL run is active on the canvas: why no training may start
        bool script_open = false;
        bool script_running = false;
        // The open graph's simulation run (Simulation menu)
        bool simulation_graph = false;
        std::string simulation_graph_name;
        std::vector<menu::SimulationCommandEntry> simulation_commands;
    };
    void SetMenuStateProvider(std::function<MenuStateSnapshot()> provider) { menu_state_provider_ = provider; }
    // Simulation menu: a graph run command by its action id ("simulation.run")
    void SetSimulationCommandCallback(std::function<void(const std::string&)> callback) {
        simulation_command_callback_ = std::move(callback);
    }
    void SetFrameOverlayPtr(bool* ptr) { frame_overlay_ptr_ = ptr; }
    // One sentence about the hovered menu item, for the status bar. Empty
    // when no menu item is hovered this frame.
    const std::string& StatusHint() const { return status_hint_; }
    void OpenPreferences(const std::string& tab = "") {
        show_preferences_dialog_ = true;
        preferences_select_tab_ = tab;
    }
    // Run one menu action by id (the Command Palette and shortcuts use this).
    void Dispatch(const std::string& id, const std::string& argument = "");
    void SetSaveAllCallback(std::function<void()> callback) { save_all_callback_ = callback; }
    // File > Auto Save: saves what already has a file (never asks for a name)
    void SetAutoSaveCallback(std::function<void()> callback) { auto_save_callback_ = std::move(callback); }
    void SetAccountSettingsCallback(std::function<void()> callback) { account_settings_callback_ = callback; }
    void SetExitCallback(std::function<void()> callback) { exit_callback_ = callback; }
    void SetOnLoginSuccessCallback(std::function<void(const std::string&)> callback) { on_login_success_callback_ = callback; }
    void SetOnLogoutCallback(std::function<void()> callback) { on_logout_callback_ = callback; }
    // The server address changed in Preferences > Servers: reconnect.
    void SetServerChangedCallback(std::function<void()> callback) { server_changed_callback_ = callback; }

    // Edit menu callbacks
    void SetUndoCallback(std::function<void()> callback) { undo_callback_ = callback; }
    void SetRedoCallback(std::function<void()> callback) { redo_callback_ = callback; }
    void SetCutCallback(std::function<void()> callback) { cut_callback_ = callback; }
    void SetCopyCallback(std::function<void()> callback) { copy_callback_ = callback; }
    void SetPasteCallback(std::function<void()> callback) { paste_callback_ = callback; }
    void SetDeleteCallback(std::function<void()> callback) { delete_callback_ = callback; }
    void SetSelectAllCallback(std::function<void()> callback) { select_all_callback_ = callback; }
    void SetToggleLineCommentCallback(std::function<void()> callback) { toggle_line_comment_callback_ = callback; }
    void SetToggleBlockCommentCallback(std::function<void()> callback) { toggle_block_comment_callback_ = callback; }
    // Edit > Find / Replace open the Script Editor's inline widget (replace = true for Replace).
    void SetOpenFindCallback(std::function<void(bool)> callback) { open_find_callback_ = callback; }
    // Replace in Files: files open in the editor with unsaved edits are skipped;
    // open unmodified files are reloaded after the write.
    void SetFileHasUnsavedChangesCallback(std::function<bool(const std::string&)> callback) { file_has_unsaved_changes_callback_ = callback; }
    void SetReloadOpenFileCallback(std::function<void(const std::string&)> callback) { reload_open_file_callback_ = callback; }

    // New Edit menu callbacks
    void SetGoToLineCallback(std::function<void(int)> callback) { go_to_line_callback_ = callback; }
    void SetDuplicateLineCallback(std::function<void()> callback) { duplicate_line_callback_ = callback; }
    void SetMoveLineUpCallback(std::function<void()> callback) { move_line_up_callback_ = callback; }
    void SetMoveLineDownCallback(std::function<void()> callback) { move_line_down_callback_ = callback; }
    void SetIndentCallback(std::function<void()> callback) { indent_callback_ = callback; }
    void SetOutdentCallback(std::function<void()> callback) { outdent_callback_ = callback; }
    void SetTransformUppercaseCallback(std::function<void()> callback) { transform_uppercase_callback_ = callback; }
    void SetTransformLowercaseCallback(std::function<void()> callback) { transform_lowercase_callback_ = callback; }
    void SetTransformTitleCaseCallback(std::function<void()> callback) { transform_titlecase_callback_ = callback; }
    void SetSortLinesAscCallback(std::function<void()> callback) { sort_lines_asc_callback_ = callback; }
    void SetSortLinesDescCallback(std::function<void()> callback) { sort_lines_desc_callback_ = callback; }
    void SetJoinLinesCallback(std::function<void()> callback) { join_lines_callback_ = callback; }

    // Find dialog visibility
    bool IsFindInFilesDialogOpen() const { return show_find_in_files_dialog_; }
    bool IsReplaceInFilesDialogOpen() const { return show_replace_in_files_dialog_; }

    void OpenGoToLineDialog() { show_go_to_line_dialog_ = true; }
    void OpenFindInFilesDialog() { show_find_in_files_dialog_ = true; }
    void OpenReplaceInFilesDialog() { show_replace_in_files_dialog_ = true; }

    // Auto-save state
    bool IsAutoSaveEnabled() const { return auto_save_enabled_; }
    void SetAutoSaveEnabled(bool enabled) { auto_save_enabled_ = enabled; }

    // Editor settings callbacks (for Preferences -> Script Editor synchronization)
    // Preferences > Script Editor changed: the editor applies the settings
    void SetEditorSettingsCallback(std::function<void(const core::EditorConfig&)> callback) {
        editor_settings_callback_ = std::move(callback);
    }

    // Application theme callback (called when View -> Theme changes)
    void SetAppThemeChangedCallback(std::function<void(int)> callback) { app_theme_changed_callback_ = callback; }

    // Testing callbacks
    void SetRunTestCallback(std::function<void()> callback) { run_test_callback_ = callback; }
    void SetViewTestResultsCallback(std::function<void()> callback) { view_test_results_callback_ = callback; }
    void SetCrossValidateCallback(std::function<void()> callback) { cross_validate_callback_ = std::move(callback); }
    void SetLearningCurveCallback(std::function<void()> callback) { learning_curve_callback_ = std::move(callback); }

    // Tools menu callbacks
    void SetLoadCheckpointCallback(std::function<void()> cb) { load_checkpoint_callback_ = cb; }
    void SetRunQuickTestCallback(std::function<void()> cb) { run_quick_test_callback_ = cb; }
    void SetCompareTestResultsCallback(std::function<void()> cb) { compare_test_results_callback_ = cb; }
    void SetExportTestReportCallback(std::function<void()> cb) { export_test_report_callback_ = cb; }
    void SetClearCacheCallback(std::function<void()> cb) { clear_cache_callback_ = cb; }
    void SetRunGCCallback(std::function<void()> cb) { run_gc_callback_ = cb; }

    // Model conversion callbacks
    void SetConvertBinaryToDirCallback(std::function<void()> cb) { convert_binary_to_dir_callback_ = cb; }
    void SetConvertDirToBinaryCallback(std::function<void()> cb) { convert_dir_to_binary_callback_ = cb; }

    // Model Analysis callbacks (Phase 2)
    // Tools > Model: the Model window on a tab ("summary", "learning_rate", "explain", "health", "projector").
    void SetOpenModelCallback(std::function<void(const std::string&)> cb) { open_model_callback_ = std::move(cb); }

    // Data Science callbacks (Phase 3)
    void SetOpenCorrelationMatrixCallback(std::function<void()> cb) { open_correlation_matrix_callback_ = cb; }
    void SetOpenMissingValuePanelCallback(std::function<void()> cb) { open_missing_value_callback_ = cb; }
    void SetOpenOutlierDetectionCallback(std::function<void()> cb) { open_outlier_detection_callback_ = cb; }

    // Statistics callbacks (Phase 4)
    void SetOpenDescriptiveStatsCallback(std::function<void()> cb) { open_descriptive_stats_callback_ = cb; }
    void SetOpenHypothesisTestCallback(std::function<void()> cb) { open_hypothesis_test_callback_ = cb; }
    void SetOpenDistributionFitterCallback(std::function<void()> cb) { open_distribution_fitter_callback_ = cb; }
    void SetOpenRegressionCallback(std::function<void()> cb) { open_regression_callback_ = cb; }

    // Advanced Tools callbacks (Phase 5)
    void SetOpenDimReductionCallback(std::function<void()> cb) { open_dim_reduction_callback_ = cb; }
    void SetOpenFeatureImportanceCallback(std::function<void()> cb) { open_feature_importance_callback_ = cb; }
    void SetOpenHyperparamSearchCallback(std::function<void()> cb) { open_hyperparam_search_callback_ = cb; }
    void SetOpenNASCallback(std::function<void()> cb) { open_nas_callback_ = cb; }
    void SetOpenServingCallback(std::function<void()> cb) { open_serving_callback_ = cb; }
    // Apps > a loaded plugin: show its nodes in the Node Browser (TOFIX125).
    void SetShowPluginNodesCallback(std::function<void(const std::string&)> cb) { show_plugin_nodes_callback_ = std::move(cb); }
    // Apps > Plugin Manager, or Apps > a plugin with no nodes (its id; empty for the window alone)
    void SetShowPluginManagerCallback(std::function<void(const std::string&)> cb) { show_plugin_manager_callback_ = std::move(cb); }

    // Clustering callbacks (Phase 6A)
    void SetOpenKMeansCallback(std::function<void()> cb) { open_kmeans_callback_ = cb; }
    void SetOpenDBSCANCallback(std::function<void()> cb) { open_dbscan_callback_ = cb; }
    void SetOpenHierarchicalCallback(std::function<void()> cb) { open_hierarchical_callback_ = cb; }
    void SetOpenGMMCallback(std::function<void()> cb) { open_gmm_callback_ = cb; }
    void SetOpenClusterEvalCallback(std::function<void()> cb) { open_cluster_eval_callback_ = cb; }

    // Model Evaluation callbacks (Phase 6B)
    void SetOpenConfusionMatrixCallback(std::function<void()> cb) { open_confusion_matrix_callback_ = cb; }
    void SetOpenROCAUCCallback(std::function<void()> cb) { open_roc_auc_callback_ = cb; }
    void SetOpenPRCurveCallback(std::function<void()> cb) { open_pr_curve_callback_ = cb; }
    void SetOpenCrossValidationCallback(std::function<void()> cb) { open_cross_validation_callback_ = cb; }
    void SetOpenLearningCurvesCallback(std::function<void()> cb) { open_learning_curves_callback_ = cb; }

    // Data > Transform: each adds a step in Data Studio's Prepare (TOFIX129 D2)
    void SetOpenNormalizationCallback(std::function<void()> cb) { open_normalization_callback_ = cb; }
    void SetOpenStandardizationCallback(std::function<void()> cb) { open_standardization_callback_ = cb; }
    void SetOpenLogTransformCallback(std::function<void()> cb) { open_log_transform_callback_ = cb; }
    void SetOpenBoxCoxCallback(std::function<void()> cb) { open_boxcox_callback_ = cb; }
    void SetOpenFeatureScalingCallback(std::function<void()> cb) { open_feature_scaling_callback_ = cb; }

    // Linear Algebra callbacks (Phase 7)
    // Tools > Linear Algebra: the operation to open the window on ("multiply", "eigen", "svd", "qr", "cholesky").
    void SetOpenLinearAlgebraCallback(std::function<void(const std::string&)> cb) { open_linear_algebra_callback_ = std::move(cb); }

    // Signal Processing callbacks (Phase 8)
    void SetOpenFFTCallback(std::function<void()> cb) { open_fft_callback_ = cb; }
    void SetOpenSpectrogramCallback(std::function<void()> cb) { open_spectrogram_callback_ = cb; }
    void SetOpenFilterDesignerCallback(std::function<void()> cb) { open_filter_designer_callback_ = cb; }
    void SetOpenConvolutionCallback(std::function<void()> cb) { open_convolution_callback_ = cb; }
    void SetOpenWaveletCallback(std::function<void()> cb) { open_wavelet_callback_ = cb; }

    // Optimization & Calculus callbacks (Phase 9)
    // Tools > Optimization and Calculus: the window on an operation ("optimizers", "linear", ...).
    void SetOpenOptimizationCallback(std::function<void(const std::string&)> cb) { open_optimization_callback_ = std::move(cb); }

    // Time Series Analysis callbacks (Phase 10)
    void SetOpenDecompositionCallback(std::function<void()> cb) { open_decomposition_callback_ = cb; }
    void SetOpenACFPACFCallback(std::function<void()> cb) { open_acf_pacf_callback_ = cb; }
    void SetOpenStationarityCallback(std::function<void()> cb) { open_stationarity_callback_ = cb; }
    void SetOpenSeasonalityCallback(std::function<void()> cb) { open_seasonality_callback_ = cb; }
    void SetOpenForecastingCallback(std::function<void()> cb) { open_forecasting_callback_ = cb; }

    // Text Processing callbacks (Phase 11)
    void SetOpenTokenizationCallback(std::function<void()> cb) { open_tokenization_callback_ = cb; }
    void SetOpenWordFrequencyCallback(std::function<void()> cb) { open_word_frequency_callback_ = cb; }
    void SetOpenTFIDFCallback(std::function<void()> cb) { open_tfidf_callback_ = cb; }
    void SetOpenEmbeddingsCallback(std::function<void()> cb) { open_embeddings_callback_ = cb; }
    void SetOpenSentimentCallback(std::function<void()> cb) { open_sentiment_callback_ = cb; }
    void SetOpenLanguageModelGenerationCallback(std::function<void()> cb) { open_language_model_generation_callback_ = cb; }
    void SetOpenSpeakCallback(std::function<void()> cb) { open_speak_callback_ = std::move(cb); }
    void SetOpenCleanCallback(std::function<void()> cb) { open_clean_callback_ = std::move(cb); }
    void SetOpenCompareCallback(std::function<void()> cb) { open_compare_callback_ = std::move(cb); }

    // Tools > Utilities: opens the one window on a tab (TOFIX129 D12).
    void SetOpenUtilitiesCallback(std::function<void(const std::string&)> cb) { open_utilities_callback_ = std::move(cb); }

    // Export/Import callbacks
    void SetExportModelCallback(std::function<void(cyxwiz::ModelFormat)> callback) { export_model_callback_ = callback; }
    void SetImportModelCallback(std::function<void()> callback) { import_model_callback_ = callback; }

    // Minimap visibility pointers (for View -> Minimaps menu)
    void SetNodeEditorMinimapPtr(bool* ptr) { node_editor_minimap_ptr_ = ptr; }

    // Debug logging pointers (for View -> Developer Tools)
    void SetIdleLogPtr(bool* ptr) { idle_log_ptr_ = ptr; }
    void SetVerbosePythonLogPtr(std::atomic<bool>* ptr) { verbose_python_log_ptr_ = ptr; }
    // Tools > Diagnostics: the three switches (frame-rate log, Python command
    // log, frame overlay) are the user's saved settings. Apply sets them from
    // the Engine settings once the pointers above are set; Save writes them
    // after a change (the menu and Preferences > General).
    void ApplySavedDiagnostics();
    void SaveDiagnostics();

    // Python diagnostics callback (Preferences -> Python)
    void SetPythonDiagnosticsCallback(std::function<std::string()> callback) { python_diagnostics_callback_ = callback; }

    // Compute device selection callback
    void SetDeviceEvidenceAppliedCallback(std::function<void()> cb) {
        device_evidence_applied_callback_ = std::move(cb);
    }
    void SetComputeDeviceChangedCallback(
        std::function<bool(DeviceType,
                           int,
                           const std::string&,
                           std::string&)> cb) {
        compute_device_changed_callback_ = std::move(cb);
    }

    // Access to created plot windows

private:
    // Menu bar from the presentation model (toolbar_menus.cpp).
    menu::MenuInputs BuildMenuInputs() const;
    void RenderMenuBar();
    void RenderMenuItems(const std::vector<menu::MenuItem>& items);
    void BuildActionHandlers();
    // File > Open Script... and Script > Open Script...: one action.
    void OpenScriptFromDialog();

    // File search functionality
    void SearchInFiles(const std::string& search_text, const std::string& search_path,
                       const std::string& file_patterns, bool case_sensitive,
                       bool whole_word, bool use_regex);
    void RenderProjectDialogs();
    void HandleAutoSaveTimer();
    void RenderEditorDialogs();
    void RenderSearchDialogs();
    void RenderAccountDialogs();
    void RenderPreferencesDialog();
    bool CommitDeviceSelection();  // Use this device (false: the reason and alternatives show)
    void RenderPreferencesRail(float footer_height);
    // Preferences > Storage (TOFIX160 P7, toolbar_preferences_storage.cpp):
    // the prepared-data caches, measured off the UI thread, with Clear.
    void RenderStorageTab();
    void MeasureStorage();
    // Preferences > Servers (TOFIX168 step 3b, toolbar_preferences_servers.cpp)
    void RenderServersTab();
    void LoadServerSettings();
    void StartServerProbe(const std::string& key);
    void PollServerProbe();
    void ApplyServerAddress(const std::string& address);
    // The server's private CA under the address (TOFIX192 T1c): shown for an
    // https:// address, applied when chosen, cleared or the field is left.
    void RenderServerCaRow(const std::string& address);
    void ApplyServerCaFile(const std::string& path);
    // Preferences > Data sources (toolbar_preferences_data_sources.cpp)
    struct DataSourceField;
    void RenderDataSourcesTab();
    void RenderDataSource(const data_sources_view::Provider& provider, DataSourceField& field);
    void LoadDataSources();
    void LeaveDataSources();  // the page is left or Preferences closes: wipes what was typed
    void StartTokenTest(const data_sources_view::Provider& provider, DataSourceField& field);
    void DropTokenTest(DataSourceField& field);  // forgets the last answer and does not wait for the next
    void SignOut();
    void RenderAppearancePreferences();  // Preferences > Appearance
    // Preferences > Studio Debugger (toolbar_preferences_studio_debugger.cpp)
    void RenderStudioDebuggerPreferences();
    // Preferences > Nodes panel (toolbar_preferences_nodes_panel.cpp)
    void RenderNodesPanelPreferences();
    void RenderTrainingPreferences();
    std::optional<studio_canvas::Thresholds> pending_node_detail_;
    void RenderStudioPreferences();  // Preferences > Studio
    void RenderToolsPreferences();   // Preferences > Tools
    void RenderRestoreDefaults(const std::string& page);  // "Restore this page's defaults"
    void RestorePageDefaults(const std::string& page);
    // Preferences > Search (toolbar_preferences_search.cpp)
    void RenderSearchPreferences();
    void RenderShortcutsPreferences();   // Preferences > Shortcuts (toolbar_shortcuts_tab.cpp)
    bool RenderBackendManagerSection(bool training_active);
    // Installed packs > Add-ons: the add-on cards (toolbar_backend_addons.cpp).
    void RenderBackendAddOns(const std::vector<BackendPackManagerRecord>& records,
                             const std::filesystem::path& installer,
                             const std::filesystem::path& runtime_root,
                             bool installer_available);
    // Compute devices: one card per physical device (tofix119 C).
    struct ComputeDeviceCardsContext {
        bool training_active = false;
        bool verification_running = false;
        std::function<bool(size_t)> is_active;
        std::function<bool(size_t)> is_pending;
        std::function<bool(size_t)> is_saved;
        std::function<void(size_t)> request_device;
    };
    void RenderComputeDeviceCards(const ComputeDeviceCardsContext& context);
    // The line under Verify all while it runs (the shared presentation's words)
    static std::string VerificationProgressText(const RouteQualificationProgress& progress);

    // Command Palette functionality
    void RenderCommandPalette();
    void UpdateSearchResults(const std::string& query);
    int FuzzyMatch(const std::string& pattern, const std::string& text) const;
    std::string ToLowerCase(const std::string& str) const;

    // Helper functions
    std::string OpenFolderDialog();

    bool show_account_settings_dialog_ = false;
    bool auto_save_enabled_ = false;
    float auto_save_interval_ = 60.0f;  // Auto save every 60 seconds
    float auto_save_timer_ = 0.0f;      // Current timer countdown

    // Account/Auth state
    bool is_logged_in_ = false;
    bool is_logging_in_ = false;
    bool session_restore_pending_ = true;
    bool show_login_required_popup_ = false;
    std::string login_required_action_;  // What action requires login (for popup message)
    int popup_open_frames_ = 0;  // Track frames since popup opened (for click-away delay)
    float avatar_popup_x_ = 0.0f;  // X position for profile popup
    char login_identifier_[256] = "";  // Email or phone (auto-detected)
    char login_password_[256] = "";
    bool show_password_ = false;  // Toggle password visibility
    std::string logged_in_user_;
    std::string login_error_message_;
    std::string login_success_message_;
    std::future<auth::AuthResult> login_future_;


    std::function<void(menu::StudioLayout)> studio_layout_callback_;
    std::function<void()> save_layout_callback_;
    std::function<void()> save_project_settings_callback_;
    std::function<void()> connect_to_server_callback_;
    std::function<void()> deploy_to_server_callback_;
    std::function<void()> import_dataset_callback_;
    std::function<void()> create_custom_dataset_callback_;
    std::function<void()> augment_dataset_callback_;
    std::function<void()> dataset_statistics_callback_;
    std::function<void()> compile_graph_callback_;
    std::function<void()> local_debug_callback_;
    std::function<void()> start_training_callback_;
    std::function<void()> pause_training_callback_;
    std::function<void()> resume_training_callback_;
    std::function<void()> save_project_callback_;
    std::function<void()> stop_training_callback_;
    std::function<void()> stop_training_with_checkpoint_callback_;
    std::function<void()> resume_run_callback_;
    std::function<void()> training_settings_callback_;
    std::function<void()> rl_dashboard_callback_;
    std::function<void()> optimizer_settings_callback_;

    // Node editor callbacks
    std::function<void()> add_dense_node_callback_;
    std::function<void()> add_conv_node_callback_;
    std::function<void()> add_pooling_node_callback_;
    std::function<void()> add_dropout_node_callback_;
    std::function<void()> add_batchnorm_node_callback_;
    std::function<void()> add_attention_node_callback_;
    std::function<void()> duplicate_nodes_callback_;
    std::function<void()> delete_nodes_callback_;
    std::function<void()> group_nodes_callback_;
    std::function<void()> ungroup_nodes_callback_;
    std::function<void(const std::string&)> freeze_nodes_callback_;

    std::function<void()> open_python_node_maker_callback_;
    std::function<void()> open_theme_editor_callback_;
    std::function<void()> open_profiler_callback_;
    std::function<void(const std::string&)> open_monitor_callback_;
    std::function<void()> open_script_callback_;
    std::function<void(const std::string&)> open_script_in_editor_callback_;
    std::function<void()> open_python_console_callback_;
    std::function<void()> run_script_callback_;
    std::function<void()> stop_script_callback_;
    std::function<MenuStateSnapshot()> menu_state_provider_;
    std::function<void(const std::string&)> simulation_command_callback_;
    bool* frame_overlay_ptr_ = nullptr;
    std::unordered_map<std::string, std::function<void(const std::string&)>> action_handlers_;
    std::string status_hint_;
    std::function<void()> save_all_callback_;
    std::function<void()> auto_save_callback_;
    std::function<void()> account_settings_callback_;
    std::function<void()> exit_callback_;
    std::function<void(const std::string&)> on_login_success_callback_;
    std::function<void()> on_logout_callback_;
    std::function<void()> server_changed_callback_;

    // Project creation state
    CreateProjectDialog create_project_dialog_;  // File > New Project
    NewFileDialog new_script_dialog_;            // File / Script > New Script
    AboutDialog about_dialog_;                   // Help > About CyxWiz

    // Save As dialog state
    bool show_save_as_dialog_ = false;
    char save_as_name_buffer_[256] = "";
    char save_as_path_buffer_[512] = "";

    // New script dialog state

    // Plot windows management

    // Edit menu callbacks
    std::function<void()> undo_callback_;
    std::function<void()> redo_callback_;
    std::function<void()> cut_callback_;
    std::function<void()> copy_callback_;
    std::function<void()> paste_callback_;
    std::function<void()> delete_callback_;
    std::function<void()> select_all_callback_;
    std::function<void()> toggle_line_comment_callback_;
    std::function<void()> toggle_block_comment_callback_;
    std::function<void(bool)> open_find_callback_;
    std::function<bool(const std::string&)> file_has_unsaved_changes_callback_;
    std::function<void(const std::string&)> reload_open_file_callback_;

    // New Edit menu callbacks
    std::function<void(int)> go_to_line_callback_;
    std::function<void()> duplicate_line_callback_;
    std::function<void()> move_line_up_callback_;
    std::function<void()> move_line_down_callback_;
    std::function<void()> indent_callback_;
    std::function<void()> outdent_callback_;
    std::function<void()> transform_uppercase_callback_;
    std::function<void()> transform_lowercase_callback_;
    std::function<void()> transform_titlecase_callback_;
    std::function<void()> sort_lines_asc_callback_;
    std::function<void()> sort_lines_desc_callback_;
    std::function<void()> join_lines_callback_;

    // Find/Replace dialog state
    bool show_find_in_files_dialog_ = false;
    // Find in Files / Replace in Files text and options
    char find_text_buffer_[512] = "";
    char replace_text_buffer_[512] = "";
    bool find_case_sensitive_ = false;
    bool find_whole_word_ = false;
    bool find_use_regex_ = false;
    bool show_replace_in_files_dialog_ = false;

    // Find/Replace buffers
    char find_in_files_pattern_[256] = "*.py;*.cyx";  // File filter pattern
    char find_in_files_path_[512] = "";  // Search path

    // Find/Replace options

    // Find in Files results
    struct SearchResult {
        std::string file_path;
        int line_number;
        std::string line_content;
        int match_start;
        int match_length;
    };
    std::vector<SearchResult> search_results_;
    bool search_in_progress_ = false;
    std::string replace_in_files_summary_;  // shown after Replace All
    void ReplaceInFiles(const std::string& search_text, const std::string& replace_text,
                        const std::string& search_path, const std::string& file_patterns,
                        bool case_sensitive, bool whole_word, bool use_regex);

    // Preferences dialog state
    bool show_preferences_dialog_ = false;
    std::vector<cyxwiz::StorageCache> storage_caches_;
    bool storage_stale_ = true;
    bool storage_measuring_ = false;
    std::string storage_confirm_;    // the cache whose Clear is being asked
    std::string storage_done_id_;    // the cache last cleared, and what it freed
    std::string storage_done_note_;
    std::shared_ptr<int> storage_alive_ = std::make_shared<int>(0);
    bool preferences_open_appearance_ = false;
    std::string preferences_select_tab_;  // tab to select when the dialog opens
    // Preferences > Servers
    bool servers_loaded_ = false;  // buffers filled from the config when the tab opens
    char server_address_buf_[256] = {};
    char server_ca_buf_[1024] = {};
    cyxwiz::protocol::ServerCaViewCache server_ca_view_;
    char separate_central_buf_[256] = {};
    char separate_gateway_buf_[256] = {};
    char separate_api_buf_[256] = {};
    char deployment_address_buf_[256] = {};  // Preferences > Servers > Deployment
    bool server_change_confirm_ = false;  // signed in: asked before signing out
    bool show_separate_addresses_ = false;
    std::future<cyxwiz::protocol::ServerReach> server_probe_;
    cyxwiz::protocol::ServerReach server_reach_;
    std::string server_probed_;  // what the last probe asked about
    // Preferences > Data sources: one per provider while the page is open, else
    // none. Of a saved token only what the page shows is kept, never the token.
    struct DataSourceField {
        data_sources_view::Token token;
        std::array<char, core::kMaxSecretBytes + 1> typed{};
        std::string error;  // why the last Save, Remove or read failed
        std::future<hub::TokenCheck> test;  // of the saved token; valid while it runs
        hub::TokenCheck tested;             // what the last one found
    };
    std::vector<DataSourceField> data_source_fields_;
    // Tests that still run and whose answer nobody wants any more. A future of
    // std::async waits for its task when it goes away, which must not be on
    // the page: they end here, or with the Engine.
    std::vector<std::future<hub::TokenCheck>> dropped_token_tests_;
    std::string preferences_page_ = "General";  // the page shown (rail)
    std::string preferences_search_;            // the rail's search
    std::string restore_confirm_page_;          // the page asking "Restore ...?"
    // Set when this panel goes away, before it waits for server_probe_ and the
    // token tests, which look at it between their steps
    std::shared_ptr<std::atomic<bool>> closing_ = std::make_shared<std::atomic<bool>>(false);

    // Preferences > Python
    gui::PythonSettingsPanel python_settings_panel_;

    // Keyboard shortcuts (action name -> shortcut string)
    int shortcuts_context_ = 0;        // Preferences > Shortcuts: selected window
    char shortcuts_search_[128] = "";

    // Device preferences
    int selected_device_index_ = -1;  // Active index into cached_devices_
    int selected_backend_type_ = -1;
    bool show_oneapi_training_warning_ = false;
    int pending_oneapi_device_index_ = -1;
    bool device_selection_dirty_ = false;
    bool show_device_selection_error_ = false;
    std::string device_selection_error_;
    std::string device_inventory_notice_;
    std::string verification_start_error_;
    std::vector<int> device_selection_recommendation_indices_;
    bool devices_initialized_ = false;
    struct CachedDevice {
        int type = -1;  // 0=CPU, 1=CUDA, 2=OpenCL, 3=Metal, 4=Vulkan, 5=oneAPI
        int device_id = -1;
        std::string name;
        size_t memory_total = 0;
        size_t memory_available = 0;
        int kind = 0;
        int identity_confidence = 0;
        std::string provider;
        std::string driver_version;
        std::string physical_fingerprint;
        uint32_t hardware_vendor_id = 0;
        bool hardware_vendor_id_known = false;
        bool provider_known = false;
        bool driver_version_known = false;
        bool pci_location_known = false;
        int pci_domain = 0;
        int pci_bus = 0;
        int pci_device = 0;
        int pci_function = 0;
        bool physical_fingerprint_known = false;
        int metadata_status = 0;
        bool device_selectable = false;
        bool execution_validated = false;
        bool name_is_fallback = false;
        bool memory_total_known = false;
        bool memory_available_known = false;
        bool name_from_qualification = false;
        std::string identity_source;
        bool qualification_evidence_available = false;
        bool matrix_qualified = false;
        bool training_authorized = false;
        int training_authorization_status = 0;
        std::string qualification_matrix_id;
        std::string qualification_message;
        std::string training_authorization_message;
        std::string failure_category;
        std::string failed_operation;
        std::string observed_failure;
        std::string failure_interpretation;
        std::string recommended_action;
    };
    std::vector<CachedDevice> cached_devices_;
    std::shared_ptr<RouteQualificationService> route_qualification_service_;
    // Keep the last verification error visible even after task history rotates.
    std::shared_ptr<AsyncTask> route_qualification_task_;
    // Reuse startup discovery once, then only fresh Verify/commit results.
    bool reuse_verified_inventory_ = true;
    std::shared_ptr<const RouteQualificationSnapshot> device_evidence_;
    std::shared_ptr<const RoutePerformanceRecommendation> fastest_route_;
    std::function<void()> device_evidence_applied_callback_;
    // Set by a Verify that published new evidence; its provider checks are
    // applied on the next frame no run holds a device (a run keeps the
    // providers it started with)
    std::shared_ptr<std::atomic<bool>> compute_path_evidence_pending_ =
        std::make_shared<std::atomic<bool>>(false);
    void ApplyVerifiedComputePathEvidence();
    std::string backend_pack_details_id_;
    // Set by a route's Verify or a pack's "Verify routes"; consumed where the
    // verification service is started (single route or one backend, merged).
    int pending_route_verify_index_ = -1;
    std::string backend_pack_verify_backend_;
    std::set<std::string> compute_route_details_open_;
    bool show_backend_pack_maintenance_confirm_ = false;
    int backend_pack_maintenance_action_ = 0;
    std::string backend_pack_maintenance_backend_;
    std::string backend_pack_maintenance_pack_id_;
    std::string backend_pack_maintenance_message_;
    bool backend_pack_maintenance_queued_ = false;
    std::filesystem::path backend_pack_runtime_root_;
    std::shared_ptr<runtime::BackendPackLifecycleService>
        backend_pack_lifecycle_service_;
    std::vector<BackendPackManagerRecord> backend_pack_catalog_records_;
    // Bumped by each read of the records; an add-on file check of an older
    // read is dropped when it ends.
    std::uint64_t addon_file_check_generation_ = 0;
    // Lives with this panel: a file check that ends after it is gone is dropped.
    std::shared_ptr<int> addon_file_check_owner_ = std::make_shared<int>(0);
    bool backend_pack_catalog_loaded_ = false;
    bool backend_pack_catalog_available_ = false;
    std::string backend_pack_catalog_message_;

    // Go to Line dialog state
    bool show_go_to_line_dialog_ = false;
    int go_to_line_number_ = 1;

    // Editor settings callbacks
    std::function<void(const core::EditorConfig&)> editor_settings_callback_;

    // Application theme callback
    std::function<void(int)> app_theme_changed_callback_;

    // Testing callbacks
    std::function<void()> run_test_callback_;
    std::function<void()> view_test_results_callback_;
    std::function<void()> cross_validate_callback_;
    std::function<void()> learning_curve_callback_;

    // Tools menu callbacks
    std::function<void()> load_checkpoint_callback_;
    std::function<void()> run_quick_test_callback_;
    std::function<void()> compare_test_results_callback_;
    std::function<void()> export_test_report_callback_;
    std::function<void()> clear_cache_callback_;
    std::function<void()> run_gc_callback_;

    // Model conversion callbacks
    std::function<void()> convert_binary_to_dir_callback_;
    std::function<void()> convert_dir_to_binary_callback_;

    // Model Analysis callbacks (Phase 2)
    std::function<void(const std::string&)> open_model_callback_;

    // Data Science callbacks (Phase 3)
    std::function<void()> open_correlation_matrix_callback_;
    std::function<void()> open_missing_value_callback_;
    std::function<void()> open_outlier_detection_callback_;

    // Statistics callbacks (Phase 4)
    std::function<void()> open_descriptive_stats_callback_;
    std::function<void()> open_hypothesis_test_callback_;
    std::function<void()> open_distribution_fitter_callback_;
    std::function<void()> open_regression_callback_;

    // Advanced Tools callbacks (Phase 5)
    std::function<void()> open_dim_reduction_callback_;
    std::function<void()> open_feature_importance_callback_;
    std::function<void()> open_hyperparam_search_callback_;
    std::function<void()> open_nas_callback_;
    std::function<void()> open_serving_callback_;
    std::function<void(const std::string&)> show_plugin_nodes_callback_;
    std::function<void(const std::string&)> show_plugin_manager_callback_;

    // Clustering callbacks (Phase 6A)
    std::function<void()> open_kmeans_callback_;
    std::function<void()> open_dbscan_callback_;
    std::function<void()> open_hierarchical_callback_;
    std::function<void()> open_gmm_callback_;
    std::function<void()> open_cluster_eval_callback_;

    // Model Evaluation callbacks (Phase 6B)
    std::function<void()> open_confusion_matrix_callback_;
    std::function<void()> open_roc_auc_callback_;
    std::function<void()> open_pr_curve_callback_;
    std::function<void()> open_cross_validation_callback_;
    std::function<void()> open_learning_curves_callback_;

    // Data > Transform (Prepare steps)
    std::function<void()> open_normalization_callback_;
    std::function<void()> open_standardization_callback_;
    std::function<void()> open_log_transform_callback_;
    std::function<void()> open_boxcox_callback_;
    std::function<void()> open_feature_scaling_callback_;

    std::function<void(const std::string&)> open_linear_algebra_callback_;

    // Signal Processing callbacks (Phase 8)
    std::function<void()> open_fft_callback_;
    std::function<void()> open_spectrogram_callback_;
    std::function<void()> open_filter_designer_callback_;
    std::function<void()> open_convolution_callback_;
    std::function<void()> open_wavelet_callback_;

    // Optimization & Calculus callbacks (Phase 9)
    std::function<void(const std::string&)> open_optimization_callback_;

    // Time Series Analysis callbacks (Phase 10)
    std::function<void()> open_decomposition_callback_;
    std::function<void()> open_acf_pacf_callback_;
    std::function<void()> open_stationarity_callback_;
    std::function<void()> open_seasonality_callback_;
    std::function<void()> open_forecasting_callback_;

    // Text Processing callbacks (Phase 11)
    std::function<void()> open_tokenization_callback_;
    std::function<void()> open_word_frequency_callback_;
    std::function<void()> open_tfidf_callback_;
    std::function<void()> open_embeddings_callback_;
    std::function<void()> open_sentiment_callback_;
    std::function<void()> open_language_model_generation_callback_;
    std::function<void()> open_speak_callback_;
    std::function<void()> open_clean_callback_;
    std::function<void()> open_compare_callback_;

    // Tools > Utilities (TOFIX129 D12)
    std::function<void(const std::string&)> open_utilities_callback_;

    // Export/Import callbacks
    std::function<void(cyxwiz::ModelFormat)> export_model_callback_;
    std::function<void()> import_model_callback_;

    // Minimap visibility pointers
    bool* node_editor_minimap_ptr_ = nullptr;

    // Debug logging pointers
    bool* idle_log_ptr_ = nullptr;
    std::atomic<bool>* verbose_python_log_ptr_ = nullptr;  // read by Python worker threads
    std::function<std::string()> python_diagnostics_callback_;

    // Use this device (Preferences > Devices)
    std::function<bool(cyxwiz::DeviceType,
                       int,
                       const std::string&,
                       std::string&)> compute_device_changed_callback_;

    // Command Palette state
    bool show_command_palette_ = false;
    char search_buffer_[256] = "";
    std::vector<menu::PaletteEntry> palette_entries_;  // rebuilt when the palette opens
    std::vector<int> filtered_entries_;                // indices into palette_entries_, best first
    int selected_index_ = 0;                     // Currently selected item in list
    bool focus_search_input_ = false;            // Flag to focus input on open
};

} // namespace cyxwiz
