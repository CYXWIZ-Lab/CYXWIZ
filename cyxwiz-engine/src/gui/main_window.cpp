#include "../core/image_batchers.h"
#include "../core/studio_recording.h"
#include "../core/normalize_from_training.h"
#include "../core/cloud_dataset_file_format.h"
#include "../core/cloud_connection.h"
#include "../core/session_query_service.h"
#include "../core/pipeline_type_names.h"
#include "../core/image_quality_analysis.h"
#include "../core/prepared_image_set.h"
#include "separate_windows.h"
#include "language_graph_panel.h"
// Windows header order fix - must come first to prevent winsock conflicts
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <mswsock.h> // Before Parquet/gRPC headers undefine Windows OPTIONAL.
#endif

#include "../core/training_export_metadata.h"
#include "../core/graph_training_prep.h"
#include "main_window.h"
#include "appearance_settings.h"
#include "panel_memory.h"
#include "../core/live_graph_compile.h"
#include "../core/studio_toolbar_presentation.h"
#include "ui_buttons.h"
#include "ui_tokens.h"
#include "loaders/data_loader.h"
#include "node_config_dialog.h"
#include "../core/graph_topology_utils.h"
#include "graph_training_launcher.h"
#include "graph_training_inputs.h"
#include "../core/training_input_preparation.h"
#include "engine_graph_training_dispatch.h"
#include "node_editor.h"
#include "console.h"
#include "viewport.h"
#include "properties.h"
#include "dock_style.h"
#include "icons.h"
#include "theme.h"
#include "../core/error_codes.h"
#include "../core/debug_graph_trace_executor.h"
#include "../core/debug_error_code_timeline.h"
#include "../core/debug_export_correlation_tracer.h"
#include "../core/debug_runtime_backend_classifier.h"
#include "../core/debug_slow_path_detector.h"
#include "../core/debug_trace_record.h"
#include "../core/debug_operator_trace_producer.h"
#include "../core/compute_runtime_config.h"
#include "../core/compute_runtime_paths.h"
#include "../core/user_folders.h"
#include "../core/execution_device_preferences.h"
#include <cyxwiz/device.h>
#include <cyxwiz/gpu_execution_modes.h>
#include "../core/keyboard_shortcuts.h"
#include "../extension/python/python_node_factory.h"
#include "../extension/python/python_node_provider.h"
#include "python_bundle_ui.h"
#include "frame_metrics.h"
#include "../core/sequence_arrow_batcher.h"
#include "panels/toolbar.h"
#include "panels/asset_browser.h"
#include "panels/training_dashboard.h"
#include "../core/training_dashboard_presentation.h"
#include "../core/rl_device_presentation.h"
#include "../core/rl_graph_compile.h"
#include "panels/training_plot_panel.h"
#include "panels/script_editor.h"
#include "panels/table_viewer.h"
#include "panels/annotation_editor_panel.h"
#include "panels/connection_dialog.h"
#include "panels/job_status_panel.h"
#include "panels/p2p_training_panel.h"
#include "panels/task_progress_panel.h"
#include "panels/pattern_browser.h"
#include "panels/query_console.h"
#include "panels/python_node_maker_panel.h"
#include "panels/resume_run_dialog.h"
#include "../core/graph_run_identity.h"
#include "../core/studio_restart.h"
#include "../core/graph_document.h"
#include "patterns/pattern_library.h"
#include "panels/theme_editor.h"
#include "panels/monitor_panel.h"
#include "panels/variable_explorer.h"
#include "panels/plot_output_panel.h"
#include "panels/export_dialog.h"
#include "panels/import_dialog.h"
#include "panels/deployment_dialog.h"
#include "panels/model_panel.h"
#include "panels/studio_debugger_panel.h"
#include "../core/studio_debugger_presentation.h"
#include "panels/feature_importance_panel.h"
#include "panels/hyperparam_search_panel.h"
#include "panels/nas_panel.h"
#include "panels/linear_algebra_panel.h"
#include "panels/optimization_panel.h"
#include "data_studio/folds_view.h"
#include "data_studio/series_view.h"
#include "data_studio/signal_view.h"
#include "../core/node_executors/training_evaluation_operator.h"
#include "data_studio/text_view.h"
#include "panels/language_model_generation_panel.h"
#include "panels/speak_panel.h"
#include "panels/clean_panel.h"
#include "panels/compare_panel.h"
// Utilities panels (Phase 12)
#include "panels/utilities_panel.h"
#include "panels/cloud_browser.h"
#include "panels/node_browser_panel.h"
#include "panels/node_info_panel.h"
#include "panels/simulation_monitor_panel.h"
#include "../core/node_metadata.h"
#include "panels/cloud_dataset_manager.h"
#include "panels/plugin_manager_panel.h"
#include "plugin_permission_request.h"
#include "data_studio/data_studio_panel.h"
#include "dashboard/dashboard_links.h"
#include "../plugin/interfaces/i_task_provider.h"
#include "../plugin/plugin_manager.h"
#include "../plugin/plugin_context.h"
#include "../plugin/registries/plugin_panel_registry.h"
#include "tutorial/tutorial_system.h"
#include "../core/async_task_manager.h"
#include "../core/dataset_catalog.h"
#include "../scripting/scripting_engine.h"
#include "../network/job_manager.h"
#include "../network/grpc_client.h"
#include "../network/reservation_client.h"
#include "../network/p2p_client.h"
#include "../network/datastream_client.h"
#include "../auth/auth_client.h"
#include "../core/pipeline_execution_task.h"
#include "../core/project_manager.h"
#include "../core/engine_config.h"
#include "../core/project_session.h"
#include "../core/cache_prune.h"
#include "../core/project_cache_dir.h"
#include "../core/data_budget.h"
#include "../core/data_registry.h"
#include "../core/arrow_dataset.h"
#include "../core/split_partitioning.h"
#include "../core/parquet_backed_dataset.h"
#include "../core/graph_compiler.h"
#include "../core/debug_executor.h"
#include "../core/loss_node_types.h"
#include "../core/debug_sample_source.h"
#include "../core/debug_preparation.h"
#include "../core/layer_capture.h"
#include "../core/spatial_batch_layout.h"
#include "../core/spatial_sequential_head.h"
#include "../core/debug_session_manager.h"
#include "../core/preflight_validator.h"
#include "../core/smoke_run_executor.h"
#include "../core/debug_recommendation_engine.h"
#include "../core/debug_gradient_health_analyzer.h"
#include "../core/debug_loss_metric_explainer.h"
#include "../core/debug_training_stall_detector.h"
#include "../core/debug_memory_ownership_tracer.h"
#include "../core/debug_node_inspector.h"
#include "../core/training_trace_collector.h"
#include "../core/training_activity.h"
#include "../core/debug_run_store.h"
#include "../core/layer_capture_settings.h"
#include "../core/layer_capture_store.h"
#include "../core/layer_tensor_reader.h"
#include "../core/layer_view_presentation.h"
#include "../core/runtime_log_store.h"
#include "../core/training_executor.h"
#include "../core/metric_learning_evaluation.h"
#include "../core/metric_learning_inference_outputs.h"
#include "../core/model_builder.h"
#include "../core/training_checkpoint.h"
#include "../core/batch_size_try.h"
#include "../core/training_manager.h"
#include "../core/test_manager.h"
#include "../core/active_model_use.h"
#include "../core/tested_rows.h"
#include "../core/test_predictions_metrics.h"
#include "../core/test_predictions_table.h"
#include "../core/graph_compile_task.h"
#include "../core/cross_validation_folds.h"
#include "../core/training_input_graph.h"
#include "../core/model_converter.h"
#include "../core/model_importer.h"
#include "../core/node_metadata_registry.h"

#include <imgui.h>
#include <imgui_internal.h>
#include "studio_geometry.h"
#include <cyxwiz/cyxwiz.h>
#include <cyxwiz/word_embeddings.h>
#include <spdlog/spdlog.h>
#include <algorithm>
#include <atomic>
#include <cfloat>
#include <chrono>
#include <condition_variable>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <ctime>
#include <iterator>
#include <mutex>
#include <stdexcept>
#include <sstream>
#include <thread>

#include "../core/file_dialogs.h"
#include "../core/graph_fingerprint.h"

namespace gui {

namespace {

std::string JsonEscape(const std::string& value) {
    std::string escaped;
    escaped.reserve(value.size());
    for (char c : value) {
        switch (c) {
            case '"': escaped += "\\\""; break;
            case '\\': escaped += "\\\\"; break;
            case '\b': escaped += "\\b"; break;
            case '\f': escaped += "\\f"; break;
            case '\n': escaped += "\\n"; break;
            case '\r': escaped += "\\r"; break;
            case '\t': escaped += "\\t"; break;
            default:
                if (static_cast<unsigned char>(c) < 0x20) {
                    escaped += ' ';
                } else {
                    escaped += c;
                }
                break;
        }
    }
    return escaped;
}

std::string BuildAssistantGraphContextJson(NodeEditor& editor) {
    const auto& nodes = editor.GetNodes();
    const auto& links = editor.GetLinks();
    const int selected_node_id = editor.GetSelectedNodeId();

    std::ostringstream out;
    out << "{";
    out << "\"node_count\":" << nodes.size() << ",";
    out << "\"link_count\":" << links.size() << ",";
    out << "\"graph_hash\":\"" << cyxwiz::ModelGraphHash(nodes, links) << "\",";
    out << "\"selected_node\":";

    const auto selected = std::find_if(nodes.begin(), nodes.end(),
        [selected_node_id](const MLNode& node) { return node.id == selected_node_id; });
    if (selected == nodes.end()) {
        out << "null";
    } else {
        out << "{";
        out << "\"id\":" << selected->id << ",";
        out << "\"name\":\"" << JsonEscape(selected->name) << "\",";
        out << "\"type\":\"" << JsonEscape(editor.GetNodeTypeDisplayName(selected->type)) << "\"";
        out << "}";
    }

    out << "}";
    return out.str();
}

cyxwiz::plugin::AssistantContextSnapshot BuildAssistantContextSnapshot(
    NodeEditor* node_editor,
    cyxwiz::StudioDebuggerPanel* studio_debugger_panel) {
    cyxwiz::plugin::AssistantContextSnapshot assistant_context;
    assistant_context.engine_version = "dev";
    assistant_context.build_id = "local";
    assistant_context.selected_panel = "MainWindow";

    auto& project_manager = cyxwiz::ProjectManager::Instance();
    if (project_manager.HasActiveProject()) {
        assistant_context.workspace_root = project_manager.GetProjectRoot();
    }
    if (node_editor) {
        assistant_context.active_graph_path = node_editor->GetCurrentFilePath();
        const int selected_node_id = node_editor->GetSelectedNodeId();
        if (selected_node_id >= 0) {
            assistant_context.selected_node_id = std::to_string(selected_node_id);
        }
        assistant_context.debugger_context_json =
            "{\"schema\":\"cyxwiz.assistant.context_bundle.v1\",\"graph\":" +
            BuildAssistantGraphContextJson(*node_editor) +
            ",\"debugger\":null}";
    }
    if (studio_debugger_panel) {
        assistant_context.selected_trace_id =
            studio_debugger_panel->GetSelectedTraceIdForAssistant();
        assistant_context.debugger_context_json =
            "{\"schema\":\"cyxwiz.assistant.context_bundle.v1\",\"graph\":" +
            (node_editor ? BuildAssistantGraphContextJson(*node_editor) : std::string("null")) +
            ",\"debugger\":" +
            studio_debugger_panel->BuildAssistantDebuggerContextJson() +
            "}";
        assistant_context.training_context_json =
            studio_debugger_panel->BuildAssistantTrainingContextJson();
    }
    return assistant_context;
}

std::string NowLocalTimestampForDebugStore() {
    const auto now = std::chrono::system_clock::now();
    const auto now_time = std::chrono::system_clock::to_time_t(now);
    std::tm tm{};
#ifdef _WIN32
    localtime_s(&tm, &now_time);
#else
    localtime_r(&now_time, &tm);
#endif
    std::ostringstream out;
    out << std::put_time(&tm, "%Y-%m-%d %H:%M:%S");
    return out.str();
}

std::string MakeDebuggerRunId(uint64_t graph_hash) {
    const auto now = std::chrono::system_clock::now().time_since_epoch();
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(now).count();
    std::ostringstream out;
    out << "local-debug-" << std::hex << graph_hash << "-" << std::dec << ms;
    return out.str();
}

std::string MakeArtifactRunId(const std::string& action,
                              uint64_t graph_hash) {
    const auto now = std::chrono::system_clock::now().time_since_epoch();
    const auto ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(now).count();
    std::ostringstream out;
    out << "artifact-" << (action.empty() ? "action" : action) << "-"
        << std::hex << graph_hash << "-" << std::dec << ms;
    return out.str();
}

bool DirectoryHasRegularFile(const std::filesystem::path& path) {
    if (!std::filesystem::is_directory(path)) {
        return false;
    }
    std::error_code error;
    for (std::filesystem::directory_iterator it(path, error), end;
         !error && it != end;
         it.increment(error)) {
        if (it->is_regular_file(error)) {
            return true;
        }
    }
    return false;
}

cyxwiz::DebugArtifactObservation ObserveModelArtifact(
    const std::string& path,
    const cyxwiz::ProbeResult& probe,
    bool inspection_supported) {
    cyxwiz::DebugArtifactObservation observed;
    observed.available = inspection_supported;
    observed.manifest_valid = inspection_supported && probe.valid;
    observed.format_version = probe.format_version;
    observed.model_family = probe.model_family;
    if (!inspection_supported) {
        observed.evidence_scope = "unobserved_probe_unsupported";
        return observed;
    }

    if (probe.valid) {
        observed.parameter_count = probe.num_parameters;
        observed.layer_count =
            static_cast<size_t>(std::max(0, probe.num_layers));
        observed.optimizer_state_present = probe.has_optimizer_state;
        observed.training_history_present = probe.has_training_history;
        observed.sequence_assets_present = probe.has_sequence;
        observed.tree_model_artifact_present =
            probe.has_tree_model_artifact;
        observed.input_contract = probe.supports_bert_encoder
            ? probe.bert_encoder_input_kind
            : std::string{};
        observed.output_contract = probe.supports_generation
            ? probe.generation_output_contract
            : (probe.supports_bert_encoder
                ? probe.bert_encoder_output_contract
                : std::string{});
    }

    const std::filesystem::path artifact_path(path);
    if (probe.format == cyxwiz::ModelFormat::CyxModel &&
        std::filesystem::is_directory(artifact_path)) {
        observed.evidence_scope = "cyxmodel_directory_manifest_and_inventory";
        observed.manifest_present =
            std::filesystem::is_regular_file(artifact_path / "manifest.json");
        observed.training_config_present =
            std::filesystem::is_regular_file(artifact_path / "config.json");
        observed.weights_manifest_present = std::filesystem::is_regular_file(
            artifact_path / "weights" / "manifest.json");
        observed.graph_present = std::filesystem::is_regular_file(
            artifact_path / "graph.cyxgraph");
        observed.tokenizer_config_present = std::filesystem::is_regular_file(
            artifact_path / "tokenizer" / "config.json");
        observed.tokenizer_vocabulary_present =
            std::filesystem::is_regular_file(
                artifact_path / "tokenizer" / "vocab.txt");
        observed.optimizer_state_present =
            DirectoryHasRegularFile(artifact_path / "optimizer");
        observed.training_history_present =
            std::filesystem::is_regular_file(artifact_path / "history.json");
        observed.sequence_assets_present =
            DirectoryHasRegularFile(artifact_path / "sequence");
        observed.tree_model_artifact_present =
            std::filesystem::is_regular_file(
                artifact_path / "tree" / "model.json");
    } else if (probe.format == cyxwiz::ModelFormat::CyxModel &&
               std::filesystem::is_regular_file(artifact_path)) {
        // A single-file package: the probe read its header, which lists the
        // graph and tokenizer assets. Without this the export of a language
        // model was reported as a mismatch for assets it does carry.
        observed.evidence_scope = "cyxw_binary_header";
        observed.graph_present = probe.has_graph;
        observed.tokenizer_config_present = probe.has_tokenizer;
        observed.tokenizer_vocabulary_present = probe.has_vocabulary;
    } else if (probe.format == cyxwiz::ModelFormat::Safetensors) {
        observed.evidence_scope = "safetensors_header";
    } else {
        observed.evidence_scope = "manifest_probe";
        observed.graph_present = probe.has_graph;
        observed.tokenizer_config_present = probe.has_tokenizer;
        observed.tokenizer_vocabulary_present = probe.has_vocabulary;
    }
    return observed;
}

} // anonymous namespace

uint64_t MainWindow::InspectorGraphHash() {
    if (!node_editor_ || !studio_debugger_panel_ || !studio_debugger_panel_->HasSession()) return 0;
    // Both views can be visible. Only sort and hash the graph again after a change.
    const auto generation = node_editor_->GraphGeneration();
    const auto revision = live_compile_ ? live_compile_->GraphRevision() : 0;
    if (!live_compile_ || !inspector_hash_ || generation != inspector_generation_ || revision != inspector_revision_) {
        inspector_hash_ = cyxwiz::ModelGraphHash(node_editor_->GetNodes(), node_editor_->GetLinks());
        inspector_generation_ = generation;
        inspector_revision_ = revision;
    }
    return inspector_hash_;
}

MainWindow::MainWindow()
    : first_time_layout_(true) {

    // Run Parquet cache hygiene once at startup. Drops anything older than
    // 30 days and trims the directory back under 10 GB if it grew over the
    // cap during the previous session. Filesystem ops on a small directory,
    // fast enough to do synchronously without measurable startup impact.
    cyxwiz::ParquetBackedDataset::PruneCache();

    // Merge persisted GPU placement evidence (runtime fallbacks, preflight
    // probes) into the process-global store so the first compile of this
    // session already routes around known-unsafe device/shape keys.

    // Original panels
    node_editor_ = std::make_unique<NodeEditor>();
    node_editor_->SetGraphPreparationBusyCallback([this] { return test_preparation_task_ != nullptr; });
    node_editor_->SetTrainingDataLoadingCallback([this] { return !data_input_loads_.empty(); });
    console_ = std::make_unique<Console>();
    viewport_ = std::make_unique<Viewport>();
    properties_ = std::make_unique<Properties>();

    // Initialize scripting engine (shared resource)
    scripting_engine_ = std::make_shared<scripting::ScriptingEngine>();
    console_->SetScriptingEngine(scripting_engine_);
    // The assistant's view of the workspace is built when a command is sent,
    // on the UI thread: building it reads the training trace and the last run
    // from disk, far too slow for every frame.
    console_->SetAssistantCommandHandler(
        [](const cyxwiz::plugin::AssistantCommandRequest& request) {
            return cyxwiz::plugin::PluginManager::Instance()
                .RunAssistantCommand(request);
        },
        [this]() {
            cyxwiz::plugin::PluginManager::Instance().SetAssistantContextSnapshotForAll(
                BuildAssistantContextSnapshot(node_editor_.get(), studio_debugger_panel_.get()));
        });

    // New panel system
    toolbar_ = std::make_unique<cyxwiz::ToolbarPanel>();
    audio_player_ = std::make_shared<cyxwiz::AudioPlayer>();
    asset_browser_ = std::make_unique<cyxwiz::AssetBrowserPanel>();
    training_plot_panel_ = std::make_shared<cyxwiz::TrainingPlotPanel>();  // Now named "Training Dashboard"
    training_plot_panel_->SetViewDefaults(cyxwiz::core::EngineConfig::Instance().GetTrainingDashboard());
    WireMissingValuesDashboard();
    // Prepared-data cache actions from the dashboard's Data preparation card.
    training_plot_panel_->SetSavePathCallback([](const std::string& title, const std::string& default_name) {
        const std::string root = cyxwiz::ProjectManager::Instance().GetProjectRoot();
        const std::string folder = root.empty() ? std::string() : (std::filesystem::path(root) / "exports").string();
        return cyxwiz::FileDialogs::SaveFile(title.c_str(), {{"CSV Files", "csv"}, {"All Files", "*"}},
                                             folder.empty() ? nullptr : folder.c_str(), default_name.c_str());
    });
    training_plot_panel_->SetMaterializationActionCallback(
        [weak_panel = std::weak_ptr<cyxwiz::TrainingPlotPanel>(training_plot_panel_)](
            const std::string& action) {
            const std::filesystem::path project_root =
                cyxwiz::ProjectManager::Instance().GetProjectRoot();
            const auto publish_usage = [weak_panel, project_root]() {
                const auto usage = MeasureGraphMaterializationCache(project_root);
                const auto config = GraphMaterializationCacheConfig(project_root);
                cyxwiz::AsyncTaskManager::Instance().PostToMainThread(
                    [weak_panel, usage,
                     directory = cyxwiz::MaterializationCacheDirectory(config).string(),
                     limit = config.max_total_bytes]() {
                        if (auto panel = weak_panel.lock()) {
                            panel->SetMaterializationCacheInfo(
                                directory, usage.entries, usage.total_bytes, limit);
                        }
                    });
            };
            if (action == "rebuild") {
                RequestGraphMaterializationRebuild(true);
                spdlog::info("Prepared data will be rebuilt on the next training run");
            } else if (action == "cancel_rebuild") {
                RequestGraphMaterializationRebuild(false);
            } else if (action == "refresh") {
                cyxwiz::AsyncTaskManager::Instance().RunAsync(
                    "Measure prepared-data cache",
                    [publish_usage](cyxwiz::LambdaTask&) { publish_usage(); });
            } else if (action == "clear") {
                cyxwiz::AsyncTaskManager::Instance().RunAsync(
                    "Clear prepared-data cache",
                    [project_root, publish_usage, weak_panel](cyxwiz::LambdaTask& task) {
                        task.ReportProgress(0.1f, "Removing prepared datasets...");
                        const auto cleared = ClearGraphMaterializationCache(project_root);
                        cyxwiz::AsyncTaskManager::Instance().PostToMainThread(
                            [weak_panel, cleared]() {
                                if (auto panel = weak_panel.lock()) {
                                    panel->SetMaterializationClearResult(
                                        cleared.removed_entries, cleared.freed_bytes,
                                        cleared.error);
                                }
                            });
                        publish_usage();
                    });
            }
        });

    script_editor_ = std::make_unique<cyxwiz::ScriptEditorPanel>();
    table_viewer_ = std::make_unique<cyxwiz::TableViewerPanel>();
    annotation_editor_panel_ = std::make_unique<cyxwiz::AnnotationEditorPanel>();
    job_status_panel_ = std::make_unique<cyxwiz::JobStatusPanel>();
    p2p_training_panel_ = std::make_unique<cyxwiz::P2PTrainingPanel>();
    task_progress_panel_ = std::make_unique<cyxwiz::TaskProgressPanel>();
    // Background Tasks' last-run line: the run's details are in the Training Dashboard
    task_progress_panel_->SetOpenTrainingDashboard([this]() { ShowTrainingDashboard(); });
    // My patterns live with the user's settings, whatever folder the Engine starts in.
    // A folder whose name the system code page cannot spell leaves My patterns
    // off; it does not stop the Engine starting.
    try {
        ::gui::patterns::PatternLibrary::Instance().SetUserPatternsDirectory(
            (cyxwiz::core::EngineConfig::Instance().GetUserConfigDir() / "patterns").string());
    } catch (const std::system_error& e) {
        spdlog::warn("My patterns are off: the settings folder's name cannot be used ({})", e.what());
    }
    pattern_browser_ = std::make_unique<cyxwiz::PatternBrowserPanel>();
    query_console_ = std::make_unique<cyxwiz::QueryConsolePanel>();
    resume_run_dialog_ = std::make_unique<cyxwiz::ResumeRunDialog>();
    resume_run_dialog_->SetBusyReason([this]() { return TrainingBusyReason(); });
    resume_run_dialog_->SetOnResume([this](const std::filesystem::path& checkpoint) {
        if (!node_editor_ || TrainPressRefused()) return;
        spdlog::info("Resume a run: continuing {}", cyxwiz::PathText(checkpoint));
        pending_resume_from_ = checkpoint;  // a resume checkpoint, or an RL run's folder
        StartTrainingFromGraph(node_editor_->GetNodes(), node_editor_->GetLinks());
        // An RL graph has its own dashboard, started or refused
        if (training_plot_panel_ && !node_editor_->HasRLLearner()) training_plot_panel_->SetVisible(true);
    });
    resume_run_dialog_->SetOnOpenGraph([this](const std::filesystem::path& graph) {
        // The run's own copy of its graph, opened as a copy: Save asks for a
        // name, so it cannot write into the checkpoint
        OpenGraphInNodeEditor(cyxwiz::PathText(graph), [this]() { node_editor_->DetachFromFile(); });
    });
    python_node_maker_ = std::make_unique<cyxwiz::PythonNodeMakerPanel>();
    python_node_maker_->SetScriptingEngine(scripting_engine_);
    python_node_maker_->SetOpenInScriptEditorCallback([this](const std::string& path) {
        if (!script_editor_) return;
        script_editor_->OpenFile(path);
        script_editor_->SetVisible(true);
        ::gui::BringToFront(script_editor_->GetName());
    });
    theme_editor_ = std::make_unique<gui::ThemeEditorPanel>();
    monitor_panel_ = std::make_unique<cyxwiz::MonitorPanel>();
    variable_explorer_ = std::make_unique<cyxwiz::VariableExplorerPanel>();
    variable_explorer_->SetScriptingEngine(scripting_engine_);
    table_viewer_->SetScriptingEngine(scripting_engine_.get());  // Data Viewer reads again (TOFIX133 P5)

    // Plot output panel (like MATLAB's figure window)
    plot_output_panel_ = std::make_unique<cyxwiz::PlotOutputPanel>();
    plot_output_panel_->SetScriptingEngine(scripting_engine_);

    // Test results panel

    // Export/Import dialogs
    export_dialog_ = std::make_unique<cyxwiz::ExportDialog>();
    import_dialog_ = std::make_unique<cyxwiz::ImportDialog>();
    deployment_dialog_ = std::make_unique<cyxwiz::DeploymentDialog>();
    studio_debugger_panel_ = std::make_unique<cyxwiz::StudioDebuggerPanel>();

    // Tools > Model (TOFIX129 D11)
    model_panel_ = std::make_unique<cyxwiz::ModelPanel>();
    model_panel_->SetNodeEditor(node_editor_.get());
    model_panel_->SetStartRangeTest([this](const cyxwiz::LearningRateRangeSettings& settings) {
        return StartLearningRateRangeTest(settings);
    });
    // Decision boundary's banner (Train, Run Test) and Open the test results.
    model_panel_->SetBoundaryActions(
        [this]() { TrainCanvasGraph(); },
        [this]() {
            if (node_editor_) StartTestingFromGraph(node_editor_->GetNodes(), node_editor_->GetLinks());
        },
        [this](const std::string& dataset) {
            if (data_studio_panel_) data_studio_panel_->ShowProfile(dataset);
        });
    model_panel_->SetSendToProjection([this](std::shared_ptr<arrow::Table> table, const std::string& name) {
        cyxwiz::DataRegistry::Instance().RegisterArrowTable(std::move(table), name);
        if (data_studio_panel_) data_studio_panel_->ShowExplore(name, cyxwiz::DataStudioPanel::ExploreTab::Projection);
    });
    training_plot_panel_->SetHealthNotice(
        [this]() {
            const cyxwiz::HealthView view = model_panel_->CurrentHealth();
            return cyxwiz::TrainingPlotPanel::HealthNotice{view.has_health && view.warning, "Health: " + view.headline};
        },
        [this]() { model_panel_->Open("health"); });

    // Statistics panels (Phase 4)

    // Advanced Tools panels (Phase 5)
    feature_importance_panel_ = std::make_unique<cyxwiz::FeatureImportancePanel>();
    feature_importance_panel_->SetLoadCheckpointCallback([this]() { LoadCheckpointForTesting(); });
    nas_panel_ = std::make_unique<cyxwiz::NASPanel>();
    hyperparam_search_panel_ = std::make_unique<cyxwiz::HyperparamSearchPanel>();
    hyperparam_search_panel_->SetNodeEditor(node_editor_.get());
    hyperparam_search_panel_->SetStartCallback(
        [this]() {
            if (node_editor_)
                StartTrialsFromGraph(SearchRunner::Parameters, node_editor_->GetNodes(), node_editor_->GetLinks());
        },
                                               [this]() { return marked_launch_.has_value(); });

    // Clustering panels (Phase 6A)

    // Model Evaluation panels (Phase 6B)

    // Linear Algebra panels (Phase 7)
    linear_algebra_panel_ = std::make_unique<cyxwiz::LinearAlgebraPanel>();

    // Tools > Optimization and Calculus: one window (TOFIX129 D10)
    optimization_panel_ = std::make_unique<cyxwiz::OptimizationPanel>();

    // Text: Language Model Generation (the data tools are Explore > Text, TOFIX129 D8)
    language_model_generation_panel_ =
        std::make_unique<cyxwiz::LanguageModelGenerationPanel>();
    speak_panel_ = std::make_unique<cyxwiz::SpeakPanel>(*audio_player_);
    clean_panel_ = std::make_unique<cyxwiz::CleanPanel>(*audio_player_);
    compare_panel_ = std::make_unique<cyxwiz::ComparePanel>(*audio_player_);

    // Tools > Utilities: one window with six tabs (TOFIX129 D12).
    utilities_panel_ = std::make_unique<cyxwiz::UtilitiesPanel>();
    
    // Cloud panels (DataStream)
    cloud_browser_panel_ = std::make_unique<gui::CloudBrowserPanel>();
    // Its gateway connection serves the whole Engine: remote jobs whose
    // Data Inputs live in CyxCloud mint their access tokens through it.
    cloud_browser_panel_->SetConnectedCallback(
        [this](network::DataStreamClient* client) { SetDataStreamClient(client); });
    // Use for training: a Data Input on the dataset's largest trainable file
    // (Arrow IPC or Parquet); its dialog opens for another choice.
    cloud_browser_panel_->SetDatasetSelectedCallback(
        [this](const network::CloudDatasetInfo& dataset, const network::CloudFileInfo& file) {
            if (!node_editor_) return;
            node_editor_->AddDataInputFromCloud(dataset.id, dataset.name, file.id, cyxwiz::CloudFileName(file.path),
                                                static_cast<uint64_t>(file.size_bytes));
        });
    cloud_browser_panel_->SetSignInCallback([this]() {
        if (toolbar_) toolbar_->Dispatch("account.sign_in");
    });
    node_browser_panel_ = std::make_unique<gui::NodeBrowserPanel>();
    node_browser_panel_->SetNodeEditor(node_editor_.get());
    node_info_panel_ = std::make_unique<cyxwiz::NodeInfoPanel>();
    // The graph run's window; a run shows it when Preferences > Simulation says so.
    simulation_monitor_panel_ = std::make_unique<cyxwiz::SimulationMonitorPanel>();
    simulation_monitor_panel_->SetNodeEditor(node_editor_.get());
    if (node_editor_) {
        node_editor_->SetSimulationStartedCallback([this]() {
            if (cyxwiz::core::EngineConfig::Instance().OpenSimulationMonitorOnRun())
                simulation_monitor_panel_->ShowAndFocus();
        });
    }
    // Connect Node Browser hover to Info Panel
    if (node_browser_panel_ && node_info_panel_) {
        // Hover previews a node; a click keeps it in the Info panel.
        node_browser_panel_->SetNodeHoverCallback([this](cyxwiz::NodeType type) {
            node_info_panel_->PreviewNode(type);
        });
        node_browser_panel_->SetNodeSelectCallback([this](cyxwiz::NodeType type) {
            node_info_panel_->SetSelectedNode(type);
        });
        // Extension nodes share one NodeType and are identified by type id.
        node_browser_panel_->SetExtensionHoverCallback([this](const std::string& type_id) {
            node_info_panel_->PreviewExtension(type_id);
        });
        node_browser_panel_->SetExtensionSelectCallback([this](const std::string& type_id) {
            node_info_panel_->SetSelectedExtension(type_id);
        });
    }
    // A node clicked on the canvas is kept in the Info panel too.
    if (node_editor_ && node_info_panel_) {
        node_editor_->SetNodeSelectedCallback([this](const gui::MLNode* node, studio_cards::PanelAction action) {
            if (!node)
                node_info_panel_->CanvasNodeRemoved();
            else if (node->type == gui::NodeType::PluginCustom && !node->extension_type_id.empty())
                node_info_panel_->ShowCanvasExtension(node->extension_type_id);
            else
                node_info_panel_->ShowCanvasNode(node->type, node->id);

            if (!node) return;
            using studio_cards::PanelAction;
            if (!properties_ || action == PanelAction::None || action == PanelAction::Menu) return;
            const auto page = action == PanelAction::Info ? StudioPage::Info :
                              action == PanelAction::Debugger ? StudioPage::Debugger : StudioPage::Properties;
            node_editor_->Navigation().FocusInspector(page);
            *properties_->GetVisiblePtr() = true;
            if (page == StudioPage::Info && WindowIsOutside(node_info_panel_->GetName())) {
                node_info_panel_->Show();
                ::gui::BringToFront(node_info_panel_->GetName());
            } else if (page == StudioPage::Debugger && studio_debugger_panel_ &&
                       WindowIsOutside("###StudioDebuggerPanel")) {
                studio_debugger_panel_->InspectCanvasNode(
                    node->id, node->name, InspectorGraphHash());
                ::gui::BringToFront("###StudioDebuggerPanel");
            } else {
                ::gui::BringToFront("Properties");
            }
        });
        node_editor_->Navigation().ConnectInspector([this](StudioPage page, const MLNode& node, bool standalone) {
            if (page == StudioPage::Info) {
                if (standalone) {
                    node_info_panel_->Show();
                    ::gui::BringToFront(node_info_panel_->GetName());
                } else {
                    node_info_panel_->RenderBody(&node);
                }
            } else if (page == StudioPage::Debugger && studio_debugger_panel_) {
                const auto hash = InspectorGraphHash();
                if (standalone) {
                    studio_debugger_panel_->InspectCanvasNode(node.id, node.name, hash);
                    ::gui::BringToFront("###StudioDebuggerPanel");
                } else {
                    studio_debugger_panel_->RenderCanvasFindings(node.id, hash);
                }
            }
        });
        // The Info panel reads the shown node's values each frame (TOFIX249).
        node_info_panel_->SetNodeLookup([this](int id) -> const gui::MLNode* {
            return node_editor_ ? node_editor_->GetNodeForConfiguration(id) : nullptr;
        });
    }
    cloud_dataset_manager_panel_ = std::make_unique<gui::CloudDatasetManagerPanel>();

    // Plugin Manager panel
    plugin_manager_panel_ = std::make_unique<cyxwiz::PluginManagerPanel>();
    // A refused add-on's card opens Preferences > Devices > Installed packs.
    plugin_manager_panel_->SetOpenInstalledPacksCallback([this]() {
        if (toolbar_) toolbar_->OpenPreferences("Devices");
    });
    // A missing extension node, or an empty Plugins section, opens it (TOFIX125).
    if (node_editor_) {
        node_editor_->SetOpenPluginManagerCallback([this]() {
            if (plugin_manager_panel_) plugin_manager_panel_->SetVisible(true);
        });
        // A Data Input on Kaggle or Hugging Face: its token, and a project for its files.
        node_editor_->SetOpenPreferencesCallback([this](const std::string& page) {
            if (toolbar_) toolbar_->OpenPreferences(page);
        });
        node_editor_->SetOpenProjectCallback([this]() {
            if (toolbar_) toolbar_->Dispatch("file.open_project");
        });
    }

    // Data Studio panel (Phase 1 Week 1)
    data_studio_panel_ = std::make_unique<cyxwiz::DataStudioPanel>();
    data_studio_panel_->SetNodeEditor(node_editor_.get());

    // Data Studio's Show graph, Open dialog and Add Data Input bring the
    // CyxWiz Studio tab to the front (a node is added when Studio draws).
    linear_algebra_panel_->SetAddToGraph([this](const std::string& a, const std::string& b, const cyxwiz::linalg::HandOff& h) {
        return data_studio_panel_->AddNodeReading(a, h.type, h.name, h.parameters, h.step, b);
    });
    // Optimization and Calculus: a portfolio from a returns table, kept as a node (a branch).
    optimization_panel_->SetAddToGraph([this](const std::string& table, const cyxwiz::optcalc::GraphHandOff& h) {
        return data_studio_panel_->AddNodeReading(table, h.type, h.name, h.parameters, false, "");
    });
    data_studio_panel_->SetOpenNodeEditorCallback([this]() {
        if (node_editor_) {
            node_editor_->Raise();
            spdlog::debug("Raised CyxWiz Studio from Data Studio");
        }
    });
    // Explore > Plugins: no plugin with analytics, or its plugin is gone (TOFIX181).
    data_studio_panel_->SetOpenPluginManagerCallback([this]() {
        if (!plugin_manager_panel_) return;
        plugin_manager_panel_->SetVisible(true);
        ::gui::BringToFront(plugin_manager_panel_->GetName());
    });
    // A dashboard's "Edit roles in Data Studio" (TOFIX134 P3.8).
    if (node_editor_) {
        node_editor_->SetOpenPatternCallback([this](const std::string& pattern_id) {
            if (pattern_browser_) pattern_browser_->OpenWithPattern(pattern_id);
        });
        node_editor_->SetOpenDataStudioProfileCallback([this](const std::string& dataset) {
            if (data_studio_panel_) data_studio_panel_->ShowProfile(dataset);
        });
        node_editor_->SetOpenDataStudioImagesCallback([this](const std::string& dataset, bool prepare) {
            if (!data_studio_panel_) return;
            if (prepare) data_studio_panel_->ShowPrepare(dataset);
            else data_studio_panel_->ShowExplore(dataset, cyxwiz::DataStudioPanel::ExploreTab::Samples);
        });
        node_editor_->SetOpenDataStudioQueryCallback([this](const std::string& dataset, const std::string& sql) {
            if (data_studio_panel_) data_studio_panel_->ShowQuery(dataset, sql);
        });
        // Add to Dashboard from Data Studio's Visualize and Query tabs (TOFIX134 P3.11).
        auto& links = cyxwiz::dashboard::DashboardLinks();
        links.list = [this](const std::string& dataset) { return node_editor_->DashboardTargets(dataset); };
        links.new_source = [this](const std::string& dataset) { return node_editor_->DashboardSourceFor(dataset); };
        links.add = [this](int node_id, const std::string& dataset, const cyxwiz::dashboard::WidgetSpec& widget) {
            node_editor_->QueueDashboardWidget(node_id, dataset, widget);
        };
        links.player = audio_player_;
    }
    // Query results open in the Table Viewer (TOFIX134 P3.3).
    data_studio_panel_->SetOpenTableCallback([this](std::shared_ptr<arrow::Table> table, const std::string& name) {
        if (table_viewer_ && table) {
            table_viewer_->OpenArrow(std::move(table), name);
            table_viewer_->Show();
            ::gui::BringToFront(table_viewer_->GetName());  // in front, as from the other routes
        }
    });

    // Neural Architecture Search reads and edits the canvas; Train the best N
    // goes through Train's launch.
    nas_panel_->SetNodeEditor(node_editor_.get());
    nas_panel_->SetTrainCallback(
        [this](std::vector<MLNode> nodes, std::vector<NodeLink> links) {
            StartTrialsFromGraph(SearchRunner::Architecture, std::move(nodes), std::move(links));
        },
        [this]() { return marked_launch_.has_value(); });

    // An example in the Nodes panel opens in the Pattern Browser, where its
    // settings, the question before it replaces a graph and its result are.
    if (node_browser_panel_) {
        node_browser_panel_->SetExampleOpenCallback([this](const std::string& pattern_id) {
            if (pattern_browser_) pattern_browser_->OpenWithPattern(pattern_id);
        });
    }

    // Set scripting engine for the Script Editor. The Console-owned Python
    // REPL already received the same shared engine above.
    script_editor_->SetScriptingEngine(scripting_engine_);

    // Expose TrainingPlotPanel to Python scripts through the scripting engine
    // Registration is deferred - actual Python import happens on first script execution
    if (scripting_engine_) {
    }

    // Connect Viewport to TrainingPlotPanel for real-time metrics display
    viewport_->SetTrainingPanel(training_plot_panel_.get());
    viewport_->SetNodeEditor(node_editor_.get());
    node_editor_->Navigation().Connect([this](StudioPage page) {
        switch (page) {
            case StudioPage::Model:
            case StudioPage::System:
                *viewport_->GetVisiblePtr() = true;
                ::gui::BringToFront("Viewport");
                break;
            case StudioPage::Data:
                *data_studio_panel_->GetVisiblePtr() = true;
                ::gui::BringToFront("Data Studio");
                break;
            case StudioPage::Console:
                *console_->GetVisiblePtr() = true;
                ::gui::BringToFront("Console");
                break;
            case StudioPage::Training:
                training_plot_panel_->SetVisible(true);
                ::gui::BringToFront(training_plot_panel_->GetName());
                break;
            case StudioPage::Panels:
                toolbar_->OpenCommandPalette();
                break;
            default: break;  // Node targets use the editor's selection callback.
        }
    });

    // Word-vector runs on the Training Dashboard (TOFIX152): a Word
    // Embeddings node's training from the pipeline (its dialog's Train), and
    // what the dashboard asks back (its dialog, cancel, nearest words).
    {
        struct LoadedVectors {
            std::string path;
            std::filesystem::file_time_type stamp{};
            std::shared_ptr<cyxwiz::WordVectors> vectors;
        };
        auto loaded = std::make_shared<LoadedVectors>();
        // The saved file, read once per change.
        const auto vectors_of = [loaded](const std::string& path) -> std::shared_ptr<cyxwiz::WordVectors> {
            std::error_code error;
            const auto stamp = std::filesystem::last_write_time(path, error);
            if (error) return nullptr;
            if (loaded->path != path || loaded->stamp != stamp || !loaded->vectors) {
                loaded->path = path;
                loaded->stamp = stamp;
                loaded->vectors = std::make_shared<cyxwiz::WordVectors>(cyxwiz::WordEmbeddings::Load(path));
            }
            return loaded->vectors->success ? loaded->vectors : nullptr;
        };
        const auto resolve = [](const std::string& path) {
            std::filesystem::path p(path);
            if (p.is_relative()) p = std::filesystem::path(cyxwiz::ProjectManager::Instance().GetProjectRoot()) / p;
            std::error_code error;
            const auto canonical = std::filesystem::weakly_canonical(p, error);
            return error ? p.lexically_normal() : canonical;
        };
        cyxwiz::TrainingPlotPanel::WordVectorHooks hooks;
        hooks.open_node_dialog = [this](int node_id) {
            if (!node_editor_ || !properties_) return;
            if (MLNode* node = node_editor_->GetNodeForConfiguration(node_id)) properties_->ConfigureNode(node);
        };
        hooks.cancel = [this](int) {
            if (node_editor_ && cyxwiz::IsPipelineExecutionTaskActive(node_editor_->GetDataPipelineTaskId())) {
                cyxwiz::AsyncTaskManager::Instance().Cancel(node_editor_->GetDataPipelineTaskId());
            } else {
                gui::CancelGraphTrainingPreparation();
            }
        };
        hooks.nearest = [vectors_of](const std::string& saved, const std::string& word, std::string& note) {
            note.clear();
            const auto vectors = vectors_of(saved);
            if (!vectors) {
                note = "Cannot read " + saved;
                return std::vector<std::pair<std::string, double>>{};
            }
            std::string error;
            auto rows = cyxwiz::WordEmbeddings::Nearest(*vectors, word, 10, &error);
            if (!error.empty()) note = error;
            else if (rows.empty()) note = "No vector for \"" + word + "\".";
            return rows;
        };
        hooks.words = [vectors_of](const std::string& saved) {
            const auto vectors = vectors_of(saved);
            return vectors ? vectors->words : std::vector<std::string>{};
        };
        hooks.export_folder = []() { return cyxwiz::ProjectManager::Instance().GetExportsPath(); };
        hooks.used_by = [this, resolve](int, const std::string& saved) {
            if (!node_editor_ || saved.empty()) return std::string();
            const auto file = resolve(saved);
            std::string used_by;
            for (const auto& node : node_editor_->GetNodes()) {
                if (node.type != NodeType::Embedding) continue;
                const auto weights = node.parameters.find("weights_file");
                if (weights == node.parameters.end() || weights->second.empty() || resolve(weights->second) != file) {
                    continue;
                }
                const auto param = [&](const char* key) {
                    const auto it = node.parameters.find(key);
                    return it == node.parameters.end() ? std::string("?") : it->second;
                };
                used_by += (used_by.empty() ? "" : ", ") + node.name + " (" + param("num_embeddings") + " \xC3\x97 " +
                           param("embedding_dim") + ")";
            }
            return used_by.empty() ? used_by : used_by + " \xC2\xB7 loads the file when the graph trains";
        };
        training_plot_panel_->SetWordVectorHooks(std::move(hooks));

        NodeEditor::WordVectorFeed feed;
        const std::weak_ptr<cyxwiz::TrainingPlotPanel> panel = training_plot_panel_;
        feed.figures = [panel](const cyxwiz::OperatorFigures& figures) {
            if (auto p = panel.lock()) p->RecordWordVectorFigures(figures);
        };
        feed.progress = [panel](int node_id, float share, const std::string& message) {
            if (auto p = panel.lock()) p->RecordWordVectorProgress(node_id, share, message);
        };
        feed.ended = [panel](int node_id, bool cancelled, const std::string& error) {
            if (auto p = panel.lock()) p->EndWordVectorRuns(node_id, cancelled, error);
        };
        feed.show_run = [panel](int node_id) {
            if (auto p = panel.lock()) p->ShowWordVectorRun(node_id);
        };
        feed.has_run = [panel](int node_id) {
            const auto p = panel.lock();
            return p && p->HasWordVectorRun(node_id);
        };
        feed.run_line = [panel](int node_id) {
            const auto p = panel.lock();
            return p ? p->WordVectorRunLine(node_id) : std::string();
        };
        node_editor_->SetWordVectorFeed(std::move(feed));
    }

    script_editor_->SetScriptOutputSink(console_.get());

    // Connect Node Editor to Script Editor for code generation output
    node_editor_->SetScriptEditor(script_editor_.get());

    // Connect Node Editor to Properties panel for node selection display
    node_editor_->SetPropertiesPanel(properties_.get());

    // Connect Node Editor to ScriptingEngine for Python-based RL training
    node_editor_->SetScriptingEngine(scripting_engine_.get());

    // Connect Properties panel to Node Editor for shape inference
    properties_->SetNodeEditor(node_editor_.get());
    // A step's input or output opens in the Table Viewer (TOFIX146). The
    // viewer holds rows in memory, so a very large output opens its first rows.
    properties_->SetOpenReadinessCallback([this] {
        if (data_studio_panel_) data_studio_panel_->ShowReadiness();
    });
    properties_->SetOpenProfileCallback([this](const std::string& dataset_name) {
        if (data_studio_panel_) data_studio_panel_->ShowProfile(dataset_name);
    });
    properties_->SetOpenTableCallback([this](const std::string& dataset_name, const std::string& title) {
        if (!table_viewer_) return;
        auto dataset = cyxwiz::DataRegistry::Instance().GetArrowDataset(dataset_name);
        auto arrow_table = dataset ? dataset->GetArrowTable() : nullptr;
        if (!arrow_table) {
            spdlog::warn("Open in Table Viewer: '{}' is not in memory; run the step again", dataset_name);
            return;
        }
        constexpr int64_t kMaxRows = 200000;
        // Converted in a task; past kMaxRows the tab says "first N of M rows".
        table_viewer_->OpenArrow(arrow_table, title + " (" + dataset_name + ")", kMaxRows);
        table_viewer_->SetVisible(true);
        ::gui::BringToFront(table_viewer_->GetName());
    });
    ::gui::DataLoaderRunHooks loader_hooks;
    loader_hooks.player = audio_player_.get();
    loader_hooks.find_largest_batch = [this](int, int first) { return LargestBatchSearchFromGraph(first); };
    loader_hooks.waited_for_data = [](int) {
        const float share = cyxwiz::TrainingManager::Instance().GetCurrentMetrics().data_wait_share;
        return share < 0.0f ? std::string() : fmt::format("{:.1f} % of the time", 100.0f * share);
    };
    properties_->SetDataLoaderRunHooks(std::move(loader_hooks));

    live_compile_ = std::make_unique<cyxwiz::LiveGraphCompile>();
    // A dataset added, replaced or removed changes what the graph compiles to
    // without a graph edit: an image index built after loading gives the Data
    // Split its counts (TOFIX178 1.5), a table loaded gives its columns.
    cyxwiz::DatasetCatalog::Instance().Subscribe(live_compile_datasets_, [this](const cyxwiz::DatasetChange&) {
        if (live_compile_) live_compile_->Invalidate();
    });
    properties_->SetLiveCompile(live_compile_.get());
    studio_debugger_panel_->SetFullSizeCallback([this](bool on) {
        if (!on) {
            for (bool* visible : debugger_hidden_panels_) *visible = true;
            debugger_hidden_panels_.clear();
            return;
        }
        // The panels the default layout docks left and right of the centre.
        const std::vector<bool*> side = {
            asset_browser_ ? asset_browser_->GetVisiblePtr() : nullptr,
            node_browser_panel_ ? node_browser_panel_->GetVisiblePtr() : nullptr,
            pattern_browser_ ? pattern_browser_->GetVisiblePtr() : nullptr,
            properties_ ? properties_->GetVisiblePtr() : nullptr,
            node_info_panel_ ? node_info_panel_->GetVisiblePtr() : nullptr};
        for (bool* visible : side) {
            if (visible && *visible) {
                *visible = false;
                debugger_hidden_panels_.push_back(visible);
            }
        }
    });
    node_editor_->SetLiveCompile(live_compile_.get());

    // Connect Pattern Browser to Node Editor for proper node creation
    pattern_browser_->SetNodeEditor(node_editor_.get());

    // Connect Query Console to Node Editor for graph queries
    query_console_->SetNodeEditor(node_editor_.get());

    // Set up training callback for Node Editor
    node_editor_->SetCompileCallback([this]() {
        this->CompileGraphAndReport();
    });

    // Local Debug (F6): a background Studio Debugger run (compile gate,
    // preflight, the picked sample through DebugExecutor).
    node_editor_->SetDebugCallback([this]() {
        this->LocalDebugGraphAndReport();
    });
    node_editor_->SetOpenDebuggerCallback([this]() {
        if (studio_debugger_panel_) studio_debugger_panel_->Show();
    });
    node_editor_->SetOpenNodesPanelCallback([this]() {
        if (!node_browser_panel_) return;
        node_browser_panel_->SetVisible(true);
        ::gui::BringToFront("Nodes");
    });

    if (studio_debugger_panel_) {
        // Every mode but Runtime Trace compiles the graph, and the compile
        // gate needs its data loaded: a run on a reopened project loads it
        // first with Train's loads, then starts (PollDataInputLoads).
        studio_debugger_panel_->SetRunWaitCallback(
            [this](cyxwiz::StudioDebuggerRunMode mode, int sample_index,
                   int explain_node_id, int target, bool pipeline) -> std::optional<std::string> {
                if (!node_editor_ || mode == cyxwiz::StudioDebuggerRunMode::RuntimeTrace) return std::nullopt;
                const std::string loading = StartDataInputLoads(node_editor_->GetNodes(), node_editor_->GetLinks());
                if (loading.empty()) return std::nullopt;
                spdlog::info("Studio Debugger: loading {} first; the run starts when it is loaded", loading);
                debug_run_after_loads_ = DebugRunAfterLoads{mode, sample_index, explain_node_id, target, pipeline};
                return "Loading " + loading + " first; the run starts when it is loaded.";
            });
        // One run path for the panel's Run, F6 and Explain Node: the graph is
        // frozen here on the UI thread and the run executes on a worker.
        studio_debugger_panel_->SetRunDebugCallback([this](cyxwiz::StudioDebuggerRunMode mode,
                                                           int sample_index,
                                                           int explain_node_id, int target, bool pipeline) {
            std::vector<MLNode> nodes;
            std::vector<NodeLink> links;
            cyxwiz::StudioDebuggerRunInputs inputs;
            inputs.smoke_target = target;
            inputs.check_pipeline = pipeline;
            inputs.project_root = cyxwiz::ProjectManager::Instance().GetProjectRoot();
            inputs.rebuild_prepared_data =
                studio_debugger_panel_->ConsumeRebuildPreparedDataRequest();
            inputs.capture_settings = studio_debugger_panel_->CaptureSettings();
            inputs.capture_selection = studio_debugger_panel_->CaptureSelection();
            if (node_editor_) {
                for (const auto& group : node_editor_->GetGroups())
                    inputs.node_groups.push_back({group.name, group.node_ids});
                nodes = node_editor_->GetNodes();
                links = node_editor_->GetLinks();
                for (const auto& [id, position] : node_editor_->GetCachedNodePositions()) {
                    inputs.node_positions[id] = {position.x, position.y};
                }
            }
            return [this, mode, sample_index, explain_node_id,
                    nodes = std::move(nodes),
                    links = std::move(links),
                    inputs = std::move(inputs)](
                       const cyxwiz::StudioDebuggerRunControl& control) mutable {
                // ArrayFire selects a backend per thread. Use the same device as
                // Train before preparing the sample or constructing any layers.
                cyxwiz::Device::ActivateProcessDeviceOnThisThread();
                cyxwiz::StudioDebuggerSnapshot session;
                this->BuildStudioDebuggerSessionFromSnapshot(
                    session, mode, sample_index, std::move(nodes), std::move(links),
                    explain_node_id, &control, &inputs);
                return session;
            };
        });
        // Items from the graph's data for the debugger's views (Where it looks'
        // table fill, Top images): a reopened project's data loads first, as
        // for Train; the view asks again when it is loaded.
        studio_debugger_panel_->SetDataItemsCallback([this]() -> cyxwiz::StudioDebuggerPanel::DataItemsStart {
            if (!node_editor_) return {};
            if (const std::string loading = StartDataInputLoads(node_editor_->GetNodes(), node_editor_->GetLinks());
                !loading.empty()) {
                data_items_after_loads_ = true;
                return {{}, loading};
            }
            const cyxwiz::TrainingConfiguration* clean = live_compile_ ? live_compile_->CleanConfig() : nullptr;
            if (!clean) {
                cyxwiz::StudioDebuggerPanel::DataItemsStart waiting;
                waiting.compiling = live_compile_ && !live_compile_->UpToDate();
                return waiting;
            }
            auto& project = cyxwiz::ProjectManager::Instance();
            const std::filesystem::path root = project.GetProjectRoot();
            cyxwiz::StepRunRoots roots{root.string(), project.GetArtifactsPath(), project.GetExportsPath(),
                                       project.GetIngestionCachePath()};
            return {[config = *clean, nodes = node_editor_->GetNodes(), links = node_editor_->GetLinks(), roots,
                    cache_config = GraphMaterializationCacheConfig(root)](
                       size_t count, const std::function<bool()>& stop) mutable {
                cyxwiz::StudioDebuggerPanel::DataItems items;
                cyxwiz::DebugSampleRequest request;
                request.index = 0;
                request.count = count;
                request.spread = true;
                request.nodes = &nodes;
                request.links = &links;
                request.roots = roots;
                request.cache_config = cache_config;
                request.stop = stop;
                auto reconciled = config;
                const auto sample = cyxwiz::MakeDebugSample(reconciled, request);
                if (!sample.ok()) {
                    items.why = sample.unavailable;
                    return items;
                }
                if (sample.named_sample) {
                    items.why = "This tool takes one input. Use Local Debug or a training snapshot for named inputs.";
                    return items;
                }
                // The debugger's layout, as a capture keeps it: images
                // [H, W, C, N] for every model (DebugModelSession hands a
                // Flatten-first model its own batch-first layout; TOFIX207).
                items.features = cyxwiz::UsesSpatialSequentialInput(reconciled)
                                     ? cyxwiz::SpatialBatchFromRows(sample.features, reconciled.input_shape)
                                     : cyxwiz::ImagesBatchLast(sample.features);
                items.labels = sample.labels;
                items.indices = sample.item_indices;
                items.names = sample.item_names;
                items.class_names = sample.class_names;
                items.description = sample.description;
                return items;
            }};
        });
        studio_debugger_panel_->SetRunCompletedCallback(
            [this](const cyxwiz::StudioDebuggerSnapshot& session) {
                // The last run, pass or failure, of this exact graph: the
                // canvas bar shows it and the Train gate reads it.
                // A Local Debug run that stopped at its compile gate has no
                // debug result but did fail; a stopped run says nothing.
                const bool local_debug_run = session.mode == cyxwiz::StudioDebuggerRunMode::LocalDebug ||
                                             session.has_debug_result;
                if (local_debug_run && session.outcome != cyxwiz::StudioDebuggerOutcome::Stopped &&
                    session.outcome != cyxwiz::StudioDebuggerOutcome::NotStarted) {
                    using cyxwiz::studio_toolbar::DebugOutcome;
                    const bool passed = session.has_debug_result ? session.debug_result.success : session.success;
                    local_debug_.outcome = passed ? DebugOutcome::Passed : DebugOutcome::Failed;
                    local_debug_.failure = passed ? std::string()
                                           : !session.debug_result.failure_summary.empty()
                                               ? session.debug_result.failure_summary
                                               : session.failure_summary;
                    const std::time_t now = std::time(nullptr);
                    std::tm local{};
#if defined(_WIN32)
                    localtime_s(&local, &now);
#else
                    localtime_r(&now, &local);
#endif
                    char at[8];
                    std::strftime(at, sizeof(at), "%H:%M", &local);
                    local_debug_.at = at;
                    local_debug_.graph_changed = false;
                    local_debug_graph_hash_ = session.graph_hash;
                    spdlog::info("Studio Debugger: Local Debug {} at {} (graph {:#018x})",
                                 passed ? "passed" : "failed", local_debug_.at,
                                 local_debug_graph_hash_);
                }
            });
        cyxwiz::StudioDebuggerPanel::CanvasLinks links;
        links.show_canvas = [this]() {
            if (node_editor_) node_editor_->Show();
            ImGui::SetWindowFocus(gui::NodeEditor::kWindowId);
        };
        links.show_compile_report = [this]() { CompileGraphAndReport(); };
        links.train = [this]() {
            if (!node_editor_ || TrainPressRefused()) return;
            pending_resume_from_.clear();  // Train starts a new run
            StartTrainingFromGraph(node_editor_->GetNodes(), node_editor_->GetLinks());
            if (training_plot_panel_) training_plot_panel_->SetVisible(true);
        };
        links.local_debug = [this]() {
            return std::make_pair(cyxwiz::studio_toolbar::LocalDebugChip(local_debug_).headline,
                                  cyxwiz::studio_toolbar::LocalDebugCurrent(local_debug_));
        };
        studio_debugger_panel_->SetCanvasLinks(std::move(links));
        node_editor_->SetHoverEvidence([this](const MLNode& node, const NodePin* pin,
                                               cyxwiz::studio_hover::Evidence& evidence) {
            if (studio_debugger_panel_)
                studio_debugger_panel_->ReadCanvasEvidence(node.id, pin ? pin->id : -1,
                                                          pin && pin->is_input, evidence);
        });
        studio_debugger_panel_->current_graph = [this]() {
            if (!node_editor_) return cyxwiz::StudioRecording{};
            const auto& nodes = node_editor_->GetNodes();
            const auto& links = node_editor_->GetLinks();
            auto graph = cyxwiz::RecordStudioGraph(cyxwiz::ProjectManager::Instance().GetProjectRoot(),
                                                  cyxwiz::ModelGraphHash(nodes, links), nodes, links);
            const auto& positions = node_editor_->GetCachedNodePositions();
            for (auto& node : graph.nodes) {
                if (auto it = positions.find(node.id); it != positions.end()) {
                    node.x = it->second.x;
                    node.y = it->second.y;
                }
            }
            return graph;
        };
        studio_debugger_panel_->load_replay_data = [this]() -> std::string {
            if (!node_editor_) return {};
            const auto loading = StartDataInputLoads(node_editor_->GetNodes(), node_editor_->GetLinks());
            if (!loading.empty()) data_items_after_loads_ = true;
            return loading;
        };
        studio_debugger_panel_->restart_recipe = [this](const std::string& saved, bool rebuild) {
            auto input = std::make_shared<cyxwiz::StudioRestart>();
            try {
                auto& project = cyxwiz::ProjectManager::Instance();
                if (!node_editor_ || !project.HasActiveProject()) {
                    input->error = "Open the matching project and graph.";
                    return input;
                }
                const auto& nodes = node_editor_->GetNodes();
                const auto& links = node_editor_->GetLinks();
                input->identity = cyxwiz::GraphRunIdentity(saved, nodes, links, project.GetProjectRoot());
                cyxwiz::GraphDocument document;
                if (rebuild) {
                    // Loading a document regenerates pin IDs and restores data boundary
                    // defaults. Compare like documents, in addition to the live run identity.
                    cyxwiz::GraphDocument current;
                    if (!cyxwiz::ParseGraphDocument(saved, document, input->error) ||
                        !cyxwiz::ParseGraphDocument(node_editor_->GetGraphJson(), current, input->error))
                        return input;
                    if (document.links.size() != links.size() || current.links.size() != links.size() ||
                        cyxwiz::TrainingGraphFingerprint(document.nodes, document.links) !=
                            cyxwiz::TrainingGraphFingerprint(current.nodes, current.links)) {
                        input->error = "The saved graph does not match the open graph.";
                        return input;
                    }
                }
                cyxwiz::GraphCompiler compiler;
                auto& config = input->config;
                config = rebuild ? compiler.Compile(document.nodes,document.links) : compiler.Compile(nodes,links);
                if (!config.is_valid) {
                    input->error = "Cannot compile the saved graph. " + config.error_message;
                    return input;
                }
                cyxwiz::ResolveProjectRelativePaths(config,project.GetProjectRoot());
                if (config.dataset_roles.dev.IsSupplied() || config.dataset_roles.test.IsSupplied()) {
                    cyxwiz::NameSuppliedRoleLabels(rebuild ? document.nodes : nodes, config.dataset_roles);
                    cyxwiz::ResolveSuppliedRoleInputs(config.dataset_roles);
                }
                const int feeder = cyxwiz::TrainingInputFeeder(nodes, links);
                const auto canvas = feeder < 0 ? std::string{} : node_editor_->CurrentRunResult(feeder).value_or(std::string{});
                const auto root = project.GetProjectRoot();
                const auto cache = GraphMaterializationCacheConfig(root);
                input->prepare = [nodes, links, feeder, canvas, root, cache](cyxwiz::StudioRestart& attempt) {
                    cyxwiz::PreparedDataKey key;
                    if (feeder >= 0)
                        key = cyxwiz::ComputePreparedDataKey(nodes, links, feeder, cyxwiz::DataRegistry::Instance(), root);
                    BindRestartReaders(attempt, key, cache, canvas);
                };
            } catch (const std::exception& e) { input->error = e.what(); }
            return input;
        };
        studio_debugger_panel_->SetFocusNodeCallback([this](int node_id) {
            if (node_editor_) {
                node_editor_->Show();
                node_editor_->FocusNode(node_id);
            }
        });
    }

    node_editor_->SetExplainNodeCallback([this](int node_id) {
        if (!node_editor_ || !studio_debugger_panel_) {
            return;
        }
        studio_debugger_panel_->Show();
        if (!studio_debugger_panel_->StartRun(
                cyxwiz::StudioDebuggerRunMode::Preflight, 0, node_id)) {
            spdlog::info("Explain Node: a Studio Debugger run is already active");
        }
    });

    node_editor_->SetRunTestCallback([this](const std::vector<MLNode>& nodes, const std::vector<NodeLink>& links) {
        StartTestingFromGraph(nodes, links);
    });
    // The RL dashboard's card of a run that was cut off: Resume goes through
    // Train's own checks with that run's folder; Other runs... lists them all
    node_editor_->SetResumeRLRunCallback([this](const std::filesystem::path& run_folder) {
        spdlog::info("Resume a run: continuing {}", cyxwiz::PathText(run_folder));
        pending_resume_from_ = run_folder;
        StartTrainingFromGraph(node_editor_->GetNodes(), node_editor_->GetLinks());
    });
    node_editor_->SetOpenResumeRunsCallback([this]() { OpenResumeRunDialog(); });
    // ... and why its Resume would not start now: Train's own reasons, as the card's button says them
    node_editor_->SetTrainingBlockerCallback([this]() {
        const std::string why = LaunchBlocker();
        return why.empty() ? why : why + ".";
    });
    node_editor_->SetTrainCallback([this](const std::vector<MLNode>& nodes, const std::vector<NodeLink>& links) {
        if (TrainPressRefused()) return;
        pending_resume_from_.clear();  // Train starts a new run
        this->StartTrainingFromGraph(nodes, links);
        // Dedicated training dashboards own their progress.
        if (training_plot_panel_ && !compile_result_rl_ && !cyxwiz::language_graph::Present(nodes)) {  // an RL graph has its own dashboard, started or refused
            training_plot_panel_->SetVisible(true);
        }
    });

    // Make a Python node, from the Studio toolbar's More menu
    node_editor_->SetOpenPythonNodeMakerCallback([this]() {
        if (python_node_maker_) python_node_maker_->Open();
    });
    node_editor_->SetMakePythonTermCallback([this](int group) {
        using cyxwiz::node_maker::Kind;
        using cyxwiz::plugin::PluginTaskGroup;
        if (python_node_maker_)
            python_node_maker_->Open(group == static_cast<int>(PluginTaskGroup::Observations) ? Kind::ObservationTerm
                                     : group == static_cast<int>(PluginTaskGroup::Ends)       ? Kind::EndingTerm
                                                                                              : Kind::RewardTerm);
    });

    // Set up callbacks in the toolbar
    toolbar_->SetStudioLayoutCallback([this](cyxwiz::menu::StudioLayout layout) {
        requested_layout_ = layout;
        // Only an explicit reset clears the user's panel visibility choices.
        if (layout == cyxwiz::menu::StudioLayout::Automatic) {
            for (const auto& panel : GetDockStyle().GetPanels()) {
                const auto it = default_panel_visibility_.find(panel.name);
                if (panel.visible_ptr && it != default_panel_visibility_.end()) *panel.visible_ptr = it->second;
            }
            SetDefaultPanelVisibility(true);
            ForgetRememberedPanels();
        } else {
            if (node_editor_) *node_editor_->GetVisiblePtr() = true;
            if (data_studio_panel_) *data_studio_panel_->GetVisiblePtr() = true;
        }
        ::gui::MoveAllWindowsBack();
    });

    toolbar_->SetSaveLayoutCallback([this]() {
        this->SaveLayout();
    });

    toolbar_->SetSaveProjectSettingsCallback([this]() {
        this->SaveProjectSettings();
    });

    // View > Theme saves through gui::SetThemePreset (Engine-wide).
    toolbar_->SetAppThemeChangedCallback([](int theme_index) {
        spdlog::info("App theme changed: {}", theme_index);
    });

    toolbar_->SetLoadCheckpointCallback([this]() { LoadCheckpointForTesting(); });


    // Data enters only through Data Input nodes: both open a new one's dialog.
    toolbar_->SetImportDatasetCallback([this]() {
        if (node_editor_) node_editor_->AddDataInputAndConfigure();
    });

    toolbar_->SetCreateCustomDatasetCallback([this]() {
        if (node_editor_) node_editor_->AddDataInputAndConfigure();
    });

    toolbar_->SetAugmentDatasetCallback([this]() {
        if (node_editor_) {
            node_editor_->Show();
            spdlog::info("Opened Node Editor - use Augmentation nodes for data augmentation");
        }
    });

    // Row counts, columns and value summaries: Data Studio's Profile tab.
    toolbar_->SetDatasetStatisticsCallback([this]() {
        if (data_studio_panel_) data_studio_panel_->ShowProfile(data_studio_panel_->GetActiveDataset());
    });

    // Compile Graph - dry-run the graph compilation and show results in a popup
    toolbar_->SetCompileGraphCallback([this]() {
        CompileGraphAndReport();
    });

    // Local Debug - same action as F6 and the graph toolbar button.
    toolbar_->SetLocalDebugCallback([this]() {
        LocalDebugGraphAndReport();
    });

    // Start Training - compiles and runs training from node editor graph
    toolbar_->SetStartTrainingCallback([this]() {
        if (node_editor_) {
            TrainCanvasGraph();
            spdlog::info("Started training from Train menu");
        }
    });

    // Pause Training
    // (these act on the canvas's RL run when it is the training in progress)
    toolbar_->SetPauseTrainingCallback([this]() {
        if (cyxwiz::language_graph::panel::Active()) { cyxwiz::language_graph::panel::Pause(true); return; }
        auto& tm = cyxwiz::TrainingManager::Instance();
        if (tm.IsTrainingActive()) {
            tm.PauseTraining();
            spdlog::info("Paused training");
        } else if (node_editor_) {
            node_editor_->PauseRLTraining();
        }
    });

    // Tools > Monitoring (TOFIX129 D13): the Monitor window's tabs, its Clear
    // caches dialog (every cache of Preferences > Storage, at any time) and
    // Free unused memory, which says what it freed.
    toolbar_->SetOpenMonitorCallback([this](const std::string& tab) {
        if (monitor_panel_) monitor_panel_->Open(tab);
    });
    toolbar_->SetClearCacheCallback([this]() {
        if (monitor_panel_) monitor_panel_->OpenClearCaches();
    });
    toolbar_->SetRunGCCallback([this]() {
        if (!monitor_panel_) return;
        monitor_panel_->Open("system");  // the result shows there
        monitor_panel_->FreeUnusedMemory();
    });
    monitor_panel_->SetOpenProfiler([this]() {
        if (studio_debugger_panel_) studio_debugger_panel_->ShowRuntimeProfile();
    });
    // Python's own collection: the number of objects gc.collect() found.
    monitor_panel_->SetCollectPython([this](std::function<void(long long)> done) {
        if (!scripting_engine_ || scripting_engine_->IsCommandRunning() || scripting_engine_->IsScriptRunning()) return false;
        if (!scripting_engine_->IsInitialized()) {
            // Python starts on first use; before that it holds nothing.
            done(cyxwiz::monitor_view::kPythonNotStarted);
            return true;
        }
        scripting::ScriptingEngine::RunCallbacks callbacks;
        // Streamed scripts deliver stdout through on_output. Keep only the
        // last line's count, scoped to this invocation of the collector.
        auto count = std::make_shared<std::atomic<long long>>(cyxwiz::monitor_view::kPythonFailed);
        callbacks.on_output = [count](const std::string& line) {
            count->store(cyxwiz::monitor_view::PythonCollectionCount(line));
        };
        callbacks.on_stderr = [](const std::string&) {};  // Still queued to the console.
        callbacks.on_complete = [done, count](const scripting::ExecutionResult& result) {
            done(result.success && !result.was_cancelled ? count->load() : cyxwiz::monitor_view::kPythonFailed);
        };
        return scripting_engine_->ExecuteScriptAsync("import gc\nprint(gc.collect())", std::move(callbacks));
    });
    FrameMetrics::Instance().SetOpenMonitor([this]() {
        if (monitor_panel_) monitor_panel_->Open("frames");
    });

    // File > Save: settings and layout, every open script, and the graph
    // (asks where to put the graph the first time). Owner decision G4.
    toolbar_->SetSaveProjectCallback([this]() {
        SaveProjectSettings();
        if (script_editor_) script_editor_->SaveAllFiles();
        if (node_editor_ && !node_editor_->SaveCurrentGraph()) {
            spdlog::warn("File > Save: the graph was not saved");
        }
    });

    // Resume Training
    toolbar_->SetResumeTrainingCallback([this]() {
        if (cyxwiz::language_graph::panel::Active()) { cyxwiz::language_graph::panel::Pause(false); return; }
        auto& tm = cyxwiz::TrainingManager::Instance();
        if (tm.IsTrainingActive() && tm.IsPaused()) {
            tm.ResumeTraining();
            spdlog::info("Resumed training");
        } else if (!tm.IsTrainingActive() && node_editor_) {
            node_editor_->ResumeRLTraining();
        }
    });

    // Stop Training
    toolbar_->SetStopTrainingCallback([this]() {
        if (cyxwiz::language_graph::panel::Active()) { cyxwiz::language_graph::panel::Stop(false); return; }
        auto& tm = cyxwiz::TrainingManager::Instance();
        if (tm.IsTrainingActive()) {
            tm.StopTraining();
            spdlog::info("Stopped training");
        } else if (node_editor_) {
            node_editor_->StopRLTraining();
        }
    });

    // Stop and keep a checkpoint, Resume a run... (TOFIX242 2.6h)
    // (an RL run's Stop saves its checkpoint by itself)
    toolbar_->SetStopTrainingWithCheckpointCallback([this]() {
        if (cyxwiz::language_graph::panel::Active()) { cyxwiz::language_graph::panel::Stop(true); return; }
        auto& tm = cyxwiz::TrainingManager::Instance();
        if (tm.IsTrainingActive()) tm.StopTrainingWithCheckpoint();
        else if (node_editor_) node_editor_->StopRLTraining();
    });
    toolbar_->SetResumeRunCallback([this]() { OpenResumeRunDialog(); });

    // Training Settings - opens Training Dashboard
    toolbar_->SetTrainingSettingsCallback([this]() {
        if (training_plot_panel_) {
            training_plot_panel_->SetVisible(true);
            spdlog::info("Opened Training Dashboard");
        }
    });
    toolbar_->SetRLDashboardCallback([this]() {
        if (node_editor_) node_editor_->ShowRLDashboard();
    });

    // Optimizer Settings: training takes its optimizer from the graph, so the
    // item selects the graph's optimizer node (its settings show in
    // Properties) instead of a separate window with its own copy.
    toolbar_->SetOptimizerSettingsCallback([this]() {
        const cyxwiz::TrainingConfiguration* config = live_compile_ ? live_compile_->Config() : nullptr;
        if (node_editor_ && config && config->optimizer_node_id >= 0) {
            node_editor_->FocusNode(config->optimizer_node_id);
            return;
        }
        ShowOperationError("No optimizer in this graph",
                           "Training takes its optimizer from the graph. Add one from the Nodes panel "
                           "(Training: Adam, AdamW, SGD, ...), connect it to the loss, and its settings show in "
                           "Properties.");
    });

    // Set up Run Test callback
    toolbar_->SetRunTestCallback([this]() {
        if (node_editor_) {
            auto nodes = node_editor_->GetNodes();
            auto links = node_editor_->GetLinks();
            StartTestingFromGraph(nodes, links);
        }
    });

    // Train > Test > Run Quick Test: the first 10 batches of the test split
    // (TOFIX129 G3); the result says it is partial.
    toolbar_->SetRunQuickTestCallback([this]() {
        if (node_editor_) {
            StartTestingFromGraph(node_editor_->GetNodes(), node_editor_->GetLinks(), 10);
        }
    });
    // A test's results are Data Studio > Results > Test (TOFIX129 D4).
    if (cyxwiz::TestView* test = data_studio_panel_ ? data_studio_panel_->GetTestView() : nullptr) {
        test->run_test = [this]() {
            if (node_editor_) StartTestingFromGraph(node_editor_->GetNodes(), node_editor_->GetLinks());
        };
        test->explain_sample = [this](int sample) {
            if (model_panel_) model_panel_->ExplainSample(sample);
        };
        test->open_decision_boundary = [this]() {
            if (model_panel_) model_panel_->Open("decision_boundary");
        };
        // Results > Test's Keep: merges a threshold or a calibration into the
        // model's kept decision; an empty part with neither forgets it.
        test->kept_decision = []() -> std::optional<cyxwiz::ModelDecision> {
            const auto info = cyxwiz::TrainingManager::Instance().GetActiveModelSnapshot().info;
            if (!info->evaluation_config) return std::nullopt;
            return info->evaluation_config->decision;
        };
        test->keep_decision = [](const cyxwiz::ModelDecision& part, bool threshold, bool calibration) -> std::string {
            auto& training = cyxwiz::TrainingManager::Instance();
            const auto info = training.GetActiveModelSnapshot().info;
            if (!info->evaluation_config) return "There is no trained model in use.";
            cyxwiz::ModelDecision decision = info->evaluation_config->decision;
            decision.scores = cyxwiz::DecisionScoresForModel(*info->evaluation_config);
            if (!threshold && !calibration) decision = cyxwiz::ModelDecision{};
            if (threshold) {
                // Platt and isotonic calibrate one class's score: a threshold
                // for another class would re-target them.
                const bool one_class_fit = decision.calibration == cyxwiz::ModelDecision::Calibration::Platt ||
                                           decision.calibration == cyxwiz::ModelDecision::Calibration::Isotonic;
                if (one_class_fit && part.has_threshold && part.positive != decision.positive)
                    return "The kept calibration is for class " + std::to_string(decision.positive) +
                           ": keep a threshold for that class, or Forget the calibration first.";
                decision.has_threshold = part.has_threshold;
                decision.threshold = part.threshold;
                decision.positive = part.positive;
            }
            if (calibration) {
                // A threshold kept before was picked on the uncalibrated scores
                // (perhaps for another class): it no longer fits; pick it again
                // after the next Test.
                if (part.calibration != cyxwiz::ModelDecision::Calibration::None) decision.has_threshold = false;
                decision.calibration = part.calibration;
                decision.temperature = part.temperature;
                decision.platt_a = part.platt_a;
                decision.platt_b = part.platt_b;
                decision.isotonic_x = part.isotonic_x;
                decision.isotonic_y = part.isotonic_y;
                if (part.calibration != cyxwiz::ModelDecision::Calibration::None &&
                    part.calibration != cyxwiz::ModelDecision::Calibration::Temperature)
                    decision.positive = part.positive;
            }
            return training.SetActiveModelDecision(decision);
        };
    }
    // Results > Cross-validation / Learning curve train the open graph again (TOFIX129 D4).
    // Their nodes' second pin reads the last run's table from the registry.
    cyxwiz::TrainingEvaluationOperator::SetResultsLookup([](const std::string& name) -> std::shared_ptr<arrow::Table> {
        const auto dataset = cyxwiz::DataRegistry::Instance().GetArrowDataset(name);
        return dataset ? dataset->GetArrowTable() : nullptr;
    });
    if (data_studio_panel_) {
        for (const auto view_kind : {cyxwiz::ResultsView::View::CrossValidation, cyxwiz::ResultsView::View::LearningCurve}) {
            const std::shared_ptr<cyxwiz::FoldsView> view = data_studio_panel_->GetFoldsView(view_kind);
            const std::weak_ptr<cyxwiz::FoldsView> weak = view;
            view->run = [this, weak](const cyxwiz::CrossValidationSettings& settings) {
                if (const auto v = weak.lock()) StartFoldsFromGraph(v, settings);
            };
            view->cancel = [this]() {
                if (folds_task_) cyxwiz::AsyncTaskManager::Instance().Cancel(folds_task_);
            };
            view->run_blocker = [this]() { return LaunchBlocker(); };
            const bool curve = view_kind == cyxwiz::ResultsView::View::LearningCurve;
            view->graph_node = [this, curve]() -> std::optional<cyxwiz::FoldsView::GraphNode> {
                const auto node = FindFoldsNode(curve);
                if (!node) return std::nullopt;
                return cyxwiz::FoldsView::GraphNode{node->name, node->settings, node->error};
            };
            view->add_to_graph = [this, curve](const cyxwiz::CrossValidationSettings& settings) {
                return AddFoldsNode(curve, settings);
            };
            view->graph_target = [this]() { return FoldsGraphTarget(); };
            view->graph_identity = [this]() { return OpenGraphIdentity(); };
            // Train on all rows after a finished cross-validation (TOFIX272 272.4).
            if (curve) continue;
            view->train_all_rows = [this, weak](const cyxwiz::folds_view::AllRowsRequest& request) -> std::string {
                const auto v = weak.lock();
                return v ? StartTrainOnAllRows(v, request) : std::string("The view is closed.");
            };
            view->graph_fingerprint = [this]() { return FoldsGraphFingerprint(); };
            view->open_dashboard = [this]() { ShowTrainingDashboard(); };
            view->cancel_all_rows = [this]() { CancelAllRows(); };
        }
    }
    // Train > Evaluate: Results' views, running.
    const auto run_folds = [this](cyxwiz::ResultsView::View kind) {
        if (!data_studio_panel_) return;
        data_studio_panel_->ShowResults(kind);
        if (const auto view = data_studio_panel_->GetFoldsView(kind)) view->RequestRun();
    };
    toolbar_->SetCrossValidateCallback([run_folds]() { run_folds(cyxwiz::ResultsView::View::CrossValidation); });
    toolbar_->SetLearningCurveCallback([run_folds]() { run_folds(cyxwiz::ResultsView::View::LearningCurve); });
    toolbar_->SetCompareTestResultsCallback([this]() {
        if (!data_studio_panel_) return;
        data_studio_panel_->GetTestView()->ShowComparison();
        data_studio_panel_->ShowResults(cyxwiz::ResultsView::View::Test);
    });
    toolbar_->SetExportTestReportCallback([this]() {
        if (!data_studio_panel_ || !data_studio_panel_->GetTestView()->ExportReport())
            ShowOperationError("No test results", "Run a test first, then export its report.");
    });
    toolbar_->SetViewTestResultsCallback([this]() {
        if (data_studio_panel_) data_studio_panel_->ShowResults(cyxwiz::ResultsView::View::Test);
    });

    const std::weak_ptr<int> test_window_lifetime = test_callback_lifetime_;
    cyxwiz::TestManager::Instance().SetOnTestingEnd([this, test_window_lifetime](bool success, const cyxwiz::TestingMetrics& metrics) {
        if (test_window_lifetime.expired()) return;
        // The whole test's threshold and scores go with the checkpoint tested,
        // where a comparison of two new recordings reads them.
        if (success && !metrics.partial && metrics.pair_scores && !test_checkpoint_.empty()) {
            if (const std::string error = cyxwiz::WriteCheckpointPairScores(test_checkpoint_, *metrics.pair_scores);
                !error.empty())
                spdlog::warn("Run Test: the threshold and scores were not kept with the checkpoint: {}", error);
        }
        if (success && !metrics.causal_lm_mode) {
            // The run's per-sample results as the "test_predictions" table, so
            // Results and the ROC / PR nodes can read them like any dataset;
            // row_id joins them back to the tested table's columns.
            const std::shared_ptr<arrow::Table> table = cyxwiz::PredictionsTableFromMetrics(metrics, test_model_serial_);
            if (table) {
                cyxwiz::DataRegistry::Instance().RegisterArrowTable(table, cyxwiz::kTestPredictionsDataset);
                spdlog::info("Published {} test predictions as '{}'{}", table->num_rows(),
                             cyxwiz::kTestPredictionsDataset,
                             table->GetColumnByName("row_id") ? " (rows of '" + metrics.source_dataset + "')" : "");
            } else {
                // No per-row results kept: an older run's table must not stand in.
                cyxwiz::DataRegistry::Instance().UnregisterTabularDataset(cyxwiz::kTestPredictionsDataset);
            }
        }
        if (data_studio_panel_) {
            data_studio_panel_->GetTestView()->SetResults(
                metrics, success ? cyxwiz::TestManager::Instance().GetLastResultsSnapshot() : nullptr,
                std::exchange(tested_rows_, nullptr));
            data_studio_panel_->ShowResults(cyxwiz::ResultsView::View::Test);
        }
        if (!success) {
            spdlog::error(
                "Testing failed and was surfaced in Data Studio > Results > Test: {}",
                metrics.status_message.empty()
                    ? "unknown testing failure"
                    : metrics.status_message);
        }
    });

    // Set up Export Model callback
    toolbar_->SetExportModelCallback([this](cyxwiz::ModelFormat format) { OpenModelExport(format); });

    export_dialog_->SetExportCompleteCallback(
        [this](const cyxwiz::ExportResult& result,
               const cyxwiz::ExportOptions& options,
               uint64_t graph_hash,
               const std::string& source_graph,
               bool optimizer_available,
               bool metrics_available) {
            cyxwiz::DebugArtifactConsistencyInput input;
            input.action = "export";
            input.artifact_kind = cyxwiz::GetFormatName(options.format);
            input.artifact_path = result.output_path;
            input.producer_name = "ModelExporter";
            input.graph_hash = graph_hash;
            input.operation_success = result.success;
            input.operation_status = result.success
                ? "Model export completed."
                : result.error_message;
            input.source_graph_content = source_graph;

            const bool is_cyxmodel =
                options.format == cyxwiz::ModelFormat::CyxModel;
            const bool inspection_supported = is_cyxmodel ||
                options.format == cyxwiz::ModelFormat::Safetensors;
            cyxwiz::ProbeResult probe;
            probe.format = options.format;
            if (result.success && inspection_supported) {
                cyxwiz::ModelImporter importer;
                probe = importer.ProbeFile(result.output_path, is_cyxmodel ? &input.artifact_graph_content : nullptr);
            }
            input.observed = ObserveModelArtifact(
                result.output_path,
                probe,
                result.success && inspection_supported);

            std::error_code directory_error;
            const bool is_cyxmodel_directory = result.success && is_cyxmodel &&
                std::filesystem::is_directory(result.output_path, directory_error);
            input.expected.manifest_expected = is_cyxmodel_directory;
            input.expected.training_config_expected = is_cyxmodel_directory;
            input.expected.weights_manifest_expected = is_cyxmodel_directory;
            input.expected.graph_expected =
                is_cyxmodel && options.include_graph &&
                !source_graph.empty();
            const auto family_it =
                options.custom_metadata.find("model_family");
            const std::string expected_family =
                family_it == options.custom_metadata.end()
                    ? std::string{}
                    : family_it->second;
            const bool tokenizer_required =
                probe.supports_generation || probe.supports_bert_encoder ||
                expected_family == "causal_lm" ||
                expected_family == "bert_encoder";
            input.expected.tokenizer_config_required = tokenizer_required;
            input.expected.tokenizer_vocabulary_required =
                tokenizer_required;
            input.expected.optimizer_state_expected =
                is_cyxmodel && options.include_optimizer_state &&
                optimizer_available;
            input.expected.training_history_expected =
                is_cyxmodel && options.include_training_history &&
                metrics_available;
            if (result.success) {
                input.expected.parameter_count = result.num_parameters;
                if (is_cyxmodel) {
                    input.expected.layer_count = static_cast<size_t>(
                        std::max(0, result.num_layers));
                }
            }
            const auto expected_input_it =
                options.custom_metadata.find("bert_encoder_input_kind");
            if (expected_input_it != options.custom_metadata.end()) {
                input.expected.input_contract = expected_input_it->second;
            }
            const auto generation_output_it = options.custom_metadata.find(
                "generation_output_contract");
            const auto bert_output_it = options.custom_metadata.find(
                "bert_encoder_output_contract");
            if (generation_output_it != options.custom_metadata.end()) {
                input.expected.output_contract = generation_output_it->second;
            } else if (bert_output_it != options.custom_metadata.end()) {
                input.expected.output_contract = bert_output_it->second;
            }
            RecordArtifactConsistencyTrace(input);
            // The package just written is what Deploy > Model Serving offers next.
            if (result.success && is_cyxmodel && deployment_dialog_) {
                deployment_dialog_->SetModelPath(result.output_path);
            }
        });

    // File > Open Model File...: reads a model file and opens its graph.
    toolbar_->SetImportModelCallback([this]() {
        if (import_dialog_) import_dialog_->Open();
    });

    // A trained RL policy plays without touching the open graph (TOFIX195 S5)
    import_dialog_->SetPlayPolicyCallback([this](const std::string& input_path, std::string& error) {
        if (!node_editor_) {
            error = "Studio is not ready.";
            return false;
        }
        if (!node_editor_->LoadRLPolicy(input_path, error)) return false;
        return node_editor_->PlayRLPolicy(error);
    });

    import_dialog_->SetOpenGraphCallback(
        [this](const cyxwiz::ProbeResult& probe,
               const std::string& graph_json,
               const std::string& input_path) {
            // A graph with unsaved changes asks first; the answer opens this
            // one then. Asked is not a failure: the dialog closes.
            const auto open = [this, probe, graph_json, input_path]() {
                OpenModelFileGraph(probe, graph_json, input_path);
            };
            const std::string opening =
                "the graph of " + std::filesystem::path(input_path).filename().string();
            if (node_editor_ && !node_editor_->ConfirmReplaceUnsaved(opening, open)) return true;
            return OpenModelFileGraph(probe, graph_json, input_path);
        });

    // Set up Model Conversion callbacks
    toolbar_->SetConvertBinaryToDirCallback([]() {
        spdlog::info("Binary to Directory conversion requested");

        // Step 1: Select input binary file
        auto input_result = cyxwiz::FileDialogs::OpenModel();
        if (!input_result) {
            spdlog::info("Binary to Directory conversion cancelled");
            return;
        }

        std::string input_path = *input_result;

        // Verify it's a binary file
        if (!cyxwiz::ModelConverter::IsBinaryFormat(input_path)) {
            spdlog::error("Selected file is not a binary .cyxmodel format");
            return;
        }

        // Step 2: Select output folder
        auto output_result = cyxwiz::FileDialogs::SelectOutputFolder();
        if (!output_result) {
            spdlog::info("Binary to Directory conversion cancelled (output selection)");
            return;
        }

        // Generate output path
        std::filesystem::path in_path(input_path);
        std::string output_path = *output_result + "/" + in_path.stem().string() + ".cyxmodel";

        spdlog::info("Converting binary '{}' to directory '{}'", input_path, output_path);

        if (cyxwiz::ModelConverter::BinaryToDirectory(input_path, output_path)) {
            spdlog::info("Successfully converted to directory format: {}", output_path);
        } else {
            spdlog::error("Conversion failed: {}", cyxwiz::ModelConverter::GetLastError());
        }
    });

    toolbar_->SetConvertDirToBinaryCallback([]() {
        spdlog::info("Directory to Binary conversion requested");

        // Step 1: Select input directory
        auto input_result = cyxwiz::FileDialogs::SelectFolder("Select .cyxmodel Directory");
        if (!input_result) {
            spdlog::info("Directory to Binary conversion cancelled");
            return;
        }

        std::string input_path = *input_result;

        // Verify it's a directory format
        if (!cyxwiz::ModelConverter::IsDirectoryFormat(input_path)) {
            spdlog::error("Selected path is not a valid .cyxmodel directory format");
            return;
        }

        // Step 2: Select output file
        auto output_result = cyxwiz::FileDialogs::SaveModel();
        if (!output_result) {
            spdlog::info("Directory to Binary conversion cancelled (output selection)");
            return;
        }

        std::string output_path = *output_result;

        spdlog::info("Converting directory '{}' to binary '{}'", input_path, output_path);

        if (cyxwiz::ModelConverter::DirectoryToBinary(input_path, output_path)) {
            spdlog::info("Successfully converted to binary format: {}", output_path);
        } else {
            spdlog::error("Conversion failed: {}", cyxwiz::ModelConverter::GetLastError());
        }
    });

    // Set up Deploy to Server callback
    toolbar_->SetDeployToServerCallback([this]() {
        if (deployment_dialog_) {
            deployment_dialog_->OpenServerNode();
            spdlog::info("Opened Deployment dialog");
        }
    });

    // Nodes > Make a Python node...
    toolbar_->SetOpenPythonNodeMakerCallback([this]() {
        if (python_node_maker_) python_node_maker_->Open();
    });

    // Set up Node Editor operation callbacks (Nodes menu)
    toolbar_->SetAddDenseNodeCallback([this]() {
        if (node_editor_) {
            node_editor_->AddNodeFromMenu(gui::NodeType::Dense, "Dense (128)");
        }
    });
    toolbar_->SetAddConvNodeCallback([this]() {
        if (node_editor_) {
            node_editor_->AddNodeFromMenu(gui::NodeType::Conv2D, "Conv2D (32)");
        }
    });
    toolbar_->SetAddPoolingNodeCallback([this]() {
        if (node_editor_) {
            node_editor_->AddNodeFromMenu(gui::NodeType::MaxPool2D, "MaxPool2D");
        }
    });
    toolbar_->SetAddDropoutNodeCallback([this]() {
        if (node_editor_) {
            node_editor_->AddNodeFromMenu(gui::NodeType::Dropout, "Dropout (0.5)");
        }
    });
    toolbar_->SetAddBatchNormNodeCallback([this]() {
        if (node_editor_) {
            node_editor_->AddNodeFromMenu(gui::NodeType::BatchNorm, "BatchNorm");
        }
    });
    toolbar_->SetAddAttentionNodeCallback([this]() {
        if (node_editor_) {
            node_editor_->AddNodeFromMenu(gui::NodeType::MultiHeadAttention, "MultiHeadAttention");
        }
    });
    toolbar_->SetDuplicateNodesCallback([this]() {
        if (node_editor_) {
            node_editor_->DuplicateSelectedNodes();
        }
    });
    toolbar_->SetDeleteNodesCallback([this]() {
        if (node_editor_) {
            node_editor_->DeleteSelectedNodes();
        }
    });
    toolbar_->SetGroupNodesCallback([this]() {
        if (node_editor_) {
            node_editor_->GroupSelectedNodes();
        }
    });
    toolbar_->SetFreezeNodesCallback([this](const std::string& command) {
        if (node_editor_) node_editor_->RunFreezeCommand(command);
    });
    toolbar_->SetUngroupNodesCallback([this]() {
        if (node_editor_) {
            node_editor_->UngroupSelectedNodes();
        }
    });

    // Set up Theme Editor callback
    toolbar_->SetOpenThemeEditorCallback([this]() {
        if (theme_editor_) {
            theme_editor_->Show();
            // In front also when it was already open behind another window.
            ::gui::BringToFront(theme_editor_->GetName());
            spdlog::info("Opened Theme Editor panel");
        }
    });

    // Set up Profiler callback
    toolbar_->SetOpenProfilerCallback([this]() {
        if (studio_debugger_panel_) {
            studio_debugger_panel_->ShowRuntimeProfile();
            spdlog::info(
                "Opened canonical Studio Debugger runtime profile");
        }
    });

    // Verification can concern a different device. Only retire a device-only
    // refusal once the route that Train would actually request is authorized.
    const auto recheck_training_device = [this] {
        if (viewport_) viewport_->InvalidateDeviceEvidence();
        if (!training_plot_panel_) return;
        const auto route = cyxwiz::PreviewRequestedRouteTrainingReadiness();
        if (route.route_available && !route.route_unresolved && route.authorized &&
            training_plot_panel_->ClearVerifiedDeviceFailure()) {
            spdlog::info("Training device verified: {}. Choose Train to retry.", route.route_name);
        }
    };
    toolbar_->SetDeviceEvidenceAppliedCallback(recheck_training_device);
    toolbar_->SetComputeDeviceChangedCallback(
        [recheck_training_device](cyxwiz::DeviceType type,
           int device_id,
           const std::string& physical_fingerprint,
           std::string& error) {
            const auto result = cyxwiz::CommitExecutionDeviceSelection(
                {type, device_id, physical_fingerprint},
                [](const cyxwiz::PendingExecutionDeviceSelection& selection) {
                    cyxwiz::PreferredComputeRoute preferred;
                    preferred.type = selection.type;
                    preferred.last_device_id = selection.device_id;
                    preferred.physical_fingerprint =
                        selection.physical_fingerprint;
                    std::string persistence_error;
                    if (!cyxwiz::UpdatePreferredComputeRouteAtomic(
                            cyxwiz::GetComputeRuntimeConfigPath(),
                            preferred,
                            persistence_error)) {
                        throw std::runtime_error(persistence_error);
                    }
                    cyxwiz::CommitExecutionDeviceSelectionState(selection);
                });
            if (!result.committed) {
                error = "stage=" + std::string(
                    cyxwiz::DeviceSelectionTransactionStageName(result.stage)) +
                    " reason=" + result.message;
                spdlog::warn(
                    "Compute device selection was not committed: {}", error);
                return false;
            }
            spdlog::info(
                "Committed compute device for next training run: backend={} device={}",
                cyxwiz::ExecutionDeviceSelectionBackendName(type),
                device_id);
            recheck_training_device();
            return true;
        });

    // Set up Verbose Python Logging pointer (View menu - Developer Tools)
    if (scripting_engine_) {
        toolbar_->SetVerbosePythonLogPtr(scripting_engine_->GetVerboseLoggingPtr());
        toolbar_->SetPythonDiagnosticsCallback([this]() -> std::string {
            return scripting_engine_->GetPythonRuntimeDiagnostics();
        });
    }

    // Tools > Model opens the Model window on a tab (TOFIX129 D11).
    toolbar_->SetOpenModelCallback([this](const std::string& tab) {
        if (model_panel_) model_panel_->Open(tab);
    });

    // Data > Explore and Tools > Statistics > Summary Statistics / Distribution
    // Fitter: Data Studio's Explore tabs (TOFIX129 D1; the old windows are gone).
    toolbar_->SetOpenCorrelationMatrixCallback([this]() {
        if (data_studio_panel_)
            data_studio_panel_->ShowExplore(data_studio_panel_->GetActiveDataset(), cyxwiz::DataStudioPanel::ExploreTab::Correlation);
    });

    toolbar_->SetOpenMissingValuePanelCallback([this]() {
        if (data_studio_panel_)
            data_studio_panel_->ShowExplore(data_studio_panel_->GetActiveDataset(), cyxwiz::DataStudioPanel::ExploreTab::Missing);
    });

    toolbar_->SetOpenOutlierDetectionCallback([this]() {
        if (data_studio_panel_)
            data_studio_panel_->ShowExplore(data_studio_panel_->GetActiveDataset(), cyxwiz::DataStudioPanel::ExploreTab::Outliers);
    });

    // Set up Statistics callbacks (Tools menu - Phase 4)
    toolbar_->SetOpenDescriptiveStatsCallback([this]() {
        if (data_studio_panel_)
            data_studio_panel_->ShowExplore(data_studio_panel_->GetActiveDataset(), cyxwiz::DataStudioPanel::ExploreTab::Distribution);
    });

    toolbar_->SetOpenHypothesisTestCallback([this]() {
        if (data_studio_panel_)
            data_studio_panel_->ShowExplore(data_studio_panel_->GetActiveDataset(), cyxwiz::DataStudioPanel::ExploreTab::Tests);
    });

    toolbar_->SetOpenDistributionFitterCallback([this]() {
        if (data_studio_panel_)
            data_studio_panel_->ShowExplore(data_studio_panel_->GetActiveDataset(), cyxwiz::DataStudioPanel::ExploreTab::Distribution);
    });

    toolbar_->SetOpenRegressionCallback([this]() {
        if (data_studio_panel_)
            data_studio_panel_->ShowExplore(data_studio_panel_->GetActiveDataset(), cyxwiz::DataStudioPanel::ExploreTab::Regression);
    });

    // Advanced Tools callbacks (Phase 5)

    toolbar_->SetOpenFeatureImportanceCallback([this]() {
        if (feature_importance_panel_) {
            feature_importance_panel_->Toggle();
            spdlog::info("Toggled Feature Importance panel");
        }
    });

    toolbar_->SetOpenHyperparamSearchCallback([this]() {
        if (hyperparam_search_panel_) {
            hyperparam_search_panel_->Toggle();
            spdlog::info("Toggled Hyperparameter Search panel");
        }
    });

    toolbar_->SetOpenNASCallback([this]() {
        if (nas_panel_) {
            nas_panel_->Toggle();
            spdlog::info("Toggled Neural Architecture Search panel");
        }
    });

    toolbar_->SetShowPluginManagerCallback([this](const std::string& plugin_id) {
        if (!plugin_manager_panel_) return;
        if (plugin_id.empty()) plugin_manager_panel_->SetVisible(true);
        else plugin_manager_panel_->ShowPlugin(plugin_id);
        ::gui::BringToFront(plugin_manager_panel_->GetName());
    });
    toolbar_->SetShowPluginNodesCallback([this](const std::string& plugin_id) {
        if (node_browser_panel_) node_browser_panel_->ShowPluginNodes(plugin_id);
    });
    // Deploy > Model Serving: the embedded inference server, on this machine,
    // no account needed.
    toolbar_->SetOpenServingCallback([this]() {
        if (deployment_dialog_) {
            deployment_dialog_->OpenEmbedded();
            spdlog::info("Opened Model Serving (embedded server)");
        }
    });

    // Clustering callbacks (Phase 6A)
    // Tools > Clustering and Projection open Data Studio's Explore tabs Groups
    // and Projection on that method (TOFIX129 D5).
    const auto open_groups = [this](cyxwiz::groups::Method method) {
        if (data_studio_panel_) data_studio_panel_->ShowGroups(method);
    };
    toolbar_->SetOpenKMeansCallback([open_groups]() { open_groups(cyxwiz::groups::Method::KMeans); });

    toolbar_->SetOpenDBSCANCallback([open_groups]() { open_groups(cyxwiz::groups::Method::DBSCAN); });

    toolbar_->SetOpenHierarchicalCallback([open_groups]() { open_groups(cyxwiz::groups::Method::Hierarchical); });

    toolbar_->SetOpenGMMCallback([open_groups]() { open_groups(cyxwiz::groups::Method::Mixture); });

    // Cluster Evaluation: the scores are on every Groups answer.
    toolbar_->SetOpenClusterEvalCallback([open_groups]() { open_groups(cyxwiz::groups::Method::KMeans); });
    toolbar_->SetOpenDimReductionCallback([this]() {
        if (data_studio_panel_) data_studio_panel_->ShowProjection(cyxwiz::groups::ProjectionMethod::PCA);
    });

    // Tools > Evaluation: Confusion Matrix, ROC / AUC and PR Curve are Data
    // Studio > Results > Test (TOFIX129 D4); with no test yet it opens on
    // A table..., which reads any table of predictions.
    const auto open_test_view = [this]() {
        if (!data_studio_panel_) return;
        if (!data_studio_panel_->GetTestView()->HasResults()) data_studio_panel_->GetTestView()->ShowTable();
        data_studio_panel_->ShowResults(cyxwiz::ResultsView::View::Test);
    };
    toolbar_->SetOpenConfusionMatrixCallback(open_test_view);
    toolbar_->SetOpenROCAUCCallback(open_test_view);
    toolbar_->SetOpenPRCurveCallback(open_test_view);

    toolbar_->SetOpenCrossValidationCallback([this]() {
        if (data_studio_panel_) data_studio_panel_->ShowResults(cyxwiz::ResultsView::View::CrossValidation);
    });

    toolbar_->SetOpenLearningCurvesCallback([this]() {
        if (data_studio_panel_) data_studio_panel_->ShowResults(cyxwiz::ResultsView::View::LearningCurve);
    });

    // Data > Transform: a step in Data Studio's Prepare (TOFIX129 D2; the old windows are gone).
    toolbar_->SetOpenNormalizationCallback([this]() {
        if (data_studio_panel_) data_studio_panel_->AddTransformStep(gui::NodeType::MinMaxScaler);
    });
    toolbar_->SetOpenStandardizationCallback([this]() {
        if (data_studio_panel_) data_studio_panel_->AddTransformStep(gui::NodeType::StandardScaler);
    });
    toolbar_->SetOpenLogTransformCallback([this]() {
        if (data_studio_panel_) data_studio_panel_->AddTransformStep(gui::NodeType::LogTransform);
    });
    toolbar_->SetOpenBoxCoxCallback([this]() {
        if (data_studio_panel_) data_studio_panel_->AddTransformStep(gui::NodeType::PowerTransform, {{"family", "box-cox"}});
    });
    toolbar_->SetOpenFeatureScalingCallback([this]() {
        if (data_studio_panel_) data_studio_panel_->AddTransformStep(gui::NodeType::StandardScaler, {}, true);
    });

    // Tools > Linear Algebra opens the one Linear Algebra window on that
    // operation (TOFIX129 D9).
    toolbar_->SetOpenLinearAlgebraCallback([this](const std::string& operation) {
        if (linear_algebra_panel_) linear_algebra_panel_->Open(operation);
    });

    // Tools > Signal Processing opens Data Studio's Explore tab Signal on that
    // look, for the data in use (TOFIX129 D7); the Convolution Calculator is
    // the Filter look in Kernel mode.
    const auto open_signal = [this](cyxwiz::SignalView::Look look, bool kernel) {
        if (data_studio_panel_) data_studio_panel_->ShowSignal(look, kernel);
    };
    toolbar_->SetOpenFFTCallback([open_signal]() { open_signal(cyxwiz::SignalView::Look::Spectrum, false); });
    toolbar_->SetOpenSpectrogramCallback([open_signal]() { open_signal(cyxwiz::SignalView::Look::Spectrogram, false); });
    toolbar_->SetOpenFilterDesignerCallback([open_signal]() { open_signal(cyxwiz::SignalView::Look::Filter, false); });
    toolbar_->SetOpenConvolutionCallback([open_signal]() { open_signal(cyxwiz::SignalView::Look::Filter, true); });
    toolbar_->SetOpenWaveletCallback([open_signal]() { open_signal(cyxwiz::SignalView::Look::Wavelet, false); });

    // Tools > Optimization and Calculus opens the window on an operation (TOFIX129 D10).
    toolbar_->SetOpenOptimizationCallback([this](const std::string& operation) {
        if (optimization_panel_) optimization_panel_->Open(operation);
    });

    // Tools > Time Series opens Data Studio's Explore tabs Series (on that
    // look) and Forecast, for the data in use (TOFIX129 D6).
    const auto open_series = [this](cyxwiz::SeriesView::Look look) {
        if (data_studio_panel_) data_studio_panel_->ShowSeries(look);
    };
    toolbar_->SetOpenDecompositionCallback([open_series]() { open_series(cyxwiz::SeriesView::Look::Parts); });
    toolbar_->SetOpenACFPACFCallback([open_series]() { open_series(cyxwiz::SeriesView::Look::Correlogram); });
    toolbar_->SetOpenStationarityCallback([open_series]() { open_series(cyxwiz::SeriesView::Look::Stationarity); });
    toolbar_->SetOpenSeasonalityCallback([open_series]() { open_series(cyxwiz::SeriesView::Look::Seasonality); });
    toolbar_->SetOpenForecastingCallback([this]() {
        if (data_studio_panel_) data_studio_panel_->ShowForecast();
    });

    // Tools > Text (and Data > Tokenization) opens Data Studio's Explore tab
    // Text on that look, for the data in use (TOFIX129 D8).
    const auto open_text = [this](cyxwiz::TextView::Look look) {
        if (data_studio_panel_) data_studio_panel_->ShowText(look);
    };
    toolbar_->SetOpenTokenizationCallback([open_text]() { open_text(cyxwiz::TextView::Look::Tokens); });
    toolbar_->SetOpenWordFrequencyCallback([open_text]() { open_text(cyxwiz::TextView::Look::Words); });
    toolbar_->SetOpenTFIDFCallback([open_text]() { open_text(cyxwiz::TextView::Look::Terms); });
    toolbar_->SetOpenEmbeddingsCallback([open_text]() { open_text(cyxwiz::TextView::Look::Embeddings); });
    toolbar_->SetOpenSentimentCallback([open_text]() { open_text(cyxwiz::TextView::Look::Sentiment); });
    toolbar_->SetOpenLanguageModelGenerationCallback([this]() {
        if (language_model_generation_panel_) {
            language_model_generation_panel_->SetVisible(true);
            ::gui::BringToFront(cyxwiz::LanguageModelGenerationPanel::kWindowId);
            spdlog::info("Opened Language Model Generation panel");
        }
    });

    toolbar_->SetOpenCleanCallback([this]() {
        if (!clean_panel_) return;
        clean_panel_->Open();
        ::gui::BringToFront(clean_panel_->GetName());
    });
    toolbar_->SetOpenCompareCallback([this]() {
        if (!compare_panel_) return;
        compare_panel_->Open();
        ::gui::BringToFront(compare_panel_->GetName());
    });
    toolbar_->SetOpenSpeakCallback([this]() {
        if (!speak_panel_) return;
        speak_panel_->Open();
        ::gui::BringToFront(speak_panel_->GetName());
    });

    // Tools > Utilities opens the window on a tab (TOFIX129 D12).
    toolbar_->SetOpenUtilitiesCallback([this](const std::string& tab) {
        if (utilities_panel_) utilities_panel_->Open(tab);
    });

    // Set minimap visibility pointers for View -> Minimaps menu
    toolbar_->SetNodeEditorMinimapPtr(node_editor_->GetShowMinimapPtr());
    // How the Studio starts (Preferences > Studio); the menus change it for the session
    {
        const auto studio = cyxwiz::core::EngineConfig::Instance().GetStudio();
        node_editor_->SetShowMinimap(studio.minimap);
        toolbar_->SetAutoSaveEnabled(studio.auto_save_at_start);
    }

    // Register callbacks with ProjectManager for project lifecycle events.
    auto& lifecycle_project_manager = cyxwiz::ProjectManager::Instance();
    lifecycle_project_manager.SetOnProjectOpened([this](const std::string& project_root) {
        this->OnProjectOpened(project_root);
    });

    lifecycle_project_manager.SetOnProjectClosed([this](const std::string& project_root) {
        this->OnProjectClosed(project_root);
    });

    lifecycle_project_manager.SetOnProjectVenvReady([this](const std::string& project_root) {
        this->OnProjectVenvReady(project_root);
    });

    // The project stays open while its graph trains, tests or runs: closing it
    // cancelled the run's tasks and dropped its datasets without a word.
    lifecycle_project_manager.SetCloseGuard([this](const std::string& operation) {
        const std::string reason = node_editor_ ? node_editor_->GetGraphReplacementBlockReason() : std::string();
        if (reason.empty()) return true;
        ShowOperationError("Cannot " + operation,
                           "The project stays open while " + reason +
                               ". Stop it, or wait for it to finish, then try again.");
        return false;
    });

    // Start Page can open a project before MainWindow exists. Synchronize the
    // newly registered observers because the subsequent same-project open is
    // intentionally idempotent and does not emit another callback.
    if (lifecycle_project_manager.HasActiveProject()) {
        OnProjectOpened(lifecycle_project_manager.GetProjectRoot());
    }

    // Set up Open Script in Editor callback (called with file path to open)
    toolbar_->SetOpenScriptInEditorCallback([this](const std::string& file_path) { OpenScriptFile(file_path); });

    // Script > Run Script / Stop Script (the same actions as F5 / Shift+F5 in the editor)
    toolbar_->SetRunScriptCallback([this]() {
        if (script_editor_) {
            script_editor_->SetVisible(true);
            script_editor_->RunScript();
        }
    });
    toolbar_->SetStopScriptCallback([this]() {
        if (script_editor_) script_editor_->StopScript();
    });

    toolbar_->SetFrameOverlayPtr(FrameMetrics::Instance().enabled_ptr());

    // Menu bar state: focus window, selection, training and script state
    // (TOFIX129). Read by the menus, the palette and the shortcut handler.
    toolbar_->SetMenuStateProvider([this]() {
        cyxwiz::ToolbarPanel::MenuStateSnapshot s;
        switch (KeyboardShortcutManager::Instance().GetActiveContext()) {
            case KeyboardContext::NodeEditor: s.focus = cyxwiz::menu::Context::StudioCanvas; break;
            case KeyboardContext::ScriptEditor:
            case KeyboardContext::CompletionPopup: s.focus = cyxwiz::menu::Context::ScriptEditor; break;
            default: break;
        }
        if (node_editor_) s.selected_nodes = node_editor_->GetSelectedNodeCount();
        auto& tm = cyxwiz::TrainingManager::Instance();
        s.training = !tm.IsTrainingActive()        ? cyxwiz::menu::TrainingState::Idle
                     : tm.IsPaused()                ? cyxwiz::menu::TrainingState::Paused
                     : !tm.WaitingForGpu().empty() ? cyxwiz::menu::TrainingState::WaitingForGpu
                                                    : cyxwiz::menu::TrainingState::Running;
        s.run_keeps_checkpoints = tm.RunKeepsCheckpoints();
        if (cyxwiz::language_graph::panel::Active()) {
            s.training = cyxwiz::language_graph::panel::Paused() ? cyxwiz::menu::TrainingState::Paused : cyxwiz::menu::TrainingState::Running;
            s.run_keeps_checkpoints = cyxwiz::language_graph::panel::CanSave();
        }
        if (node_editor_) {
            s.rl_busy = node_editor_->RLTrainingBusyReason();
            // The canvas's RL run is the training in progress when the
            // TrainingManager has none: the Train menu's entries act on it
            if (const auto rl = node_editor_->RLRun(); rl.active && !tm.IsTrainingActive()) {
                s.rl_run = true;
                s.rl_comparing = rl.comparing;
                s.run_keeps_checkpoints = rl.keeps_checkpoints;
                s.training = rl.paused    ? cyxwiz::menu::TrainingState::Paused
                             : rl.waiting ? cyxwiz::menu::TrainingState::WaitingForGpu
                                          : cyxwiz::menu::TrainingState::Running;
            }
        }
        if (script_editor_) {
            s.script_open = script_editor_->HasEditableScript();
            s.script_running = script_editor_->IsScriptRunning();
        }
        if (node_editor_ && node_editor_->HasSimulationNodes()) {
            s.simulation_graph = true;
            s.simulation_graph_name = node_editor_->GetGraphStem();
            const auto c = node_editor_->GetSimulationCommands();
            for (const auto* view : {&c.run, &c.pause, &c.step, &c.stop, &c.clear})
                s.simulation_commands.push_back({cyxwiz::simulation::ActionId(view->command), view->label, view->hint,
                                                 view->enabled, view->disabled_reason});
        }
        return s;
    });
    toolbar_->SetSimulationCommandCallback([this](const std::string& action_id) {
        cyxwiz::simulation::Command command;
        if (node_editor_ && cyxwiz::simulation::CommandFromActionId(action_id, command))
            node_editor_->RunSimulationCommand(command);
    });

    // Set up Open Python Console callback
    toolbar_->SetOpenPythonConsoleCallback([this]() {
        if (console_) {
            if (console_->ActivatePythonRepl()) {
                spdlog::info("Opened Python REPL in Console");
            } else {
                spdlog::warn("Python REPL requires an active project");
            }
        }
    });

    // Set up Save All callback
    toolbar_->SetSaveAllCallback([this]() {
        SaveAllFiles();
        spdlog::info("All files saved via toolbar");
    });
    toolbar_->SetAutoSaveCallback([this]() { AutoSaveFiles(); });

    // Set up Exit callback (called when user confirms exit)
    toolbar_->SetExitCallback([this]() {
        if (exit_request_callback_) {
            exit_request_callback_();
        }
    });


    // Edit > Find / Replace: the Script Editor's inline widget (TOFIX133 P2).
    toolbar_->SetOpenFindCallback([this](bool replace) {
        if (!replace && KeyboardShortcutManager::Instance().GetActiveContext() == KeyboardContext::NodeEditor) {
            if (node_editor_) node_editor_->RunEditCommand(NodeEditor::EditCommand::Find);
        } else if (script_editor_) {
            script_editor_->OpenFind(replace);
        }
    });
    // Replace in Files: editor state (TOFIX129 G3)
    toolbar_->SetFileHasUnsavedChangesCallback([this](const std::string& path) {
        return script_editor_ && script_editor_->HasUnsavedChangesFor(path);
    });
    toolbar_->SetReloadOpenFileCallback([this](const std::string& path) {
        if (script_editor_) script_editor_->ReloadOpenFile(path);
    });

    // Edit menu: the focused editor, the Studio canvas or the Script Editor
    // (the menu's "Editing:" line names it).
    const auto edit = [this](NodeEditor::EditCommand command, void (cyxwiz::ScriptEditorPanel::*script)()) {
        return [this, command, script]() {
            if (KeyboardShortcutManager::Instance().GetActiveContext() == KeyboardContext::NodeEditor) {
                if (node_editor_) node_editor_->RunEditCommand(command);
            } else if (script_editor_) {
                (script_editor_.get()->*script)();
            }
        };
    };
    using Edit = NodeEditor::EditCommand;
    using Script = cyxwiz::ScriptEditorPanel;
    toolbar_->SetUndoCallback(edit(Edit::Undo, &Script::Undo));
    toolbar_->SetRedoCallback(edit(Edit::Redo, &Script::Redo));
    toolbar_->SetCutCallback(edit(Edit::Cut, &Script::Cut));
    toolbar_->SetCopyCallback(edit(Edit::Copy, &Script::Copy));
    toolbar_->SetPasteCallback(edit(Edit::Paste, &Script::Paste));
    toolbar_->SetDeleteCallback(edit(Edit::Delete, &Script::Delete));
    toolbar_->SetSelectAllCallback(edit(Edit::SelectAll, &Script::SelectAll));

    // Set up comment toggle callbacks
    toolbar_->SetToggleLineCommentCallback([this]() {
        if (script_editor_) {
            script_editor_->ToggleLineComment();
        }
    });

    toolbar_->SetToggleBlockCommentCallback([this]() {
        if (script_editor_) {
            script_editor_->ToggleBlockComment();
        }
    });

    // Set up Go to Line callback
    if (script_editor_) script_editor_->SetGoToLineRequest([this]() { if (toolbar_) toolbar_->OpenGoToLineDialog(); });
    if (script_editor_)
        script_editor_->SetOpenImageCallback([this](const std::vector<unsigned char>& png, const std::string& title) {
            if (plot_output_panel_) plot_output_panel_->ShowImage(png, title);
        });
    if (variable_explorer_) {
        // Variable Explorer (TOFIX133 P5): the session or an open notebook;
        // View data opens the value in the Table Viewer.
        auto& view = variable_explorer_->View();
        view.scopes = [this]() {
            std::vector<cyxwiz::VariablesView::Scope> out{{"", "Python session", "scripts and Console"}};
            if (script_editor_)
                for (auto& s : script_editor_->NotebookScopes()) out.push_back(std::move(s));
            return out;
        };
        view.on_open_table = [this](const cyxwiz::VariablesView::OpenRequest& request,
                                    const scripting::VariablesService::Result& result) {
            if (!table_viewer_) return;
            table_viewer_->OpenVariable(request, result);
            ::gui::BringToFront(table_viewer_->GetName());
        };
        view.on_insert_name = [this](const std::string& name) {
            if (script_editor_) script_editor_->InsertTextAtCursor(name);
        };
    }
    if (script_editor_) {
        // Notebook table results open in the Table Viewer (TOFIX133 P4 board 5).
        script_editor_->SetOpenVariableCallback([this](const cyxwiz::VariablesView::OpenRequest& request,
                                                       const scripting::VariablesService::Result& result) {
            if (!table_viewer_) return;
            table_viewer_->OpenVariable(request, result);
            ::gui::BringToFront(table_viewer_->GetName());
        });
        script_editor_->SetOpenTableCallback([this](std::shared_ptr<cyxwiz::DataTable> table) {
            if (!table_viewer_) return;
            table_viewer_->SetTable(std::move(table));
            table_viewer_->SetVisible(true);
            ::gui::BringToFront(table_viewer_->GetName());
        });
    }
    toolbar_->SetGoToLineCallback([this](int line) {
        if (script_editor_) {
            script_editor_->GoToLine(line);
        }
    });

    // Set up line operation callbacks
    toolbar_->SetDuplicateLineCallback([this]() {
        if (script_editor_) {
            script_editor_->DuplicateLine();
        }
    });

    toolbar_->SetMoveLineUpCallback([this]() {
        if (script_editor_) {
            script_editor_->MoveLineUp();
        }
    });

    toolbar_->SetMoveLineDownCallback([this]() {
        if (script_editor_) {
            script_editor_->MoveLineDown();
        }
    });

    toolbar_->SetIndentCallback([this]() {
        if (script_editor_) {
            script_editor_->Indent();
        }
    });

    toolbar_->SetOutdentCallback([this]() {
        if (script_editor_) {
            script_editor_->Outdent();
        }
    });

    // Set up text transformation callbacks
    toolbar_->SetTransformUppercaseCallback([this]() {
        if (script_editor_) {
            script_editor_->TransformToUppercase();
        }
    });

    toolbar_->SetTransformLowercaseCallback([this]() {
        if (script_editor_) {
            script_editor_->TransformToLowercase();
        }
    });

    toolbar_->SetTransformTitleCaseCallback([this]() {
        if (script_editor_) {
            script_editor_->TransformToTitleCase();
        }
    });

    // Set up sort and join lines callbacks
    toolbar_->SetSortLinesAscCallback([this]() {
        if (script_editor_) {
            script_editor_->SortLinesAscending();
        }
    });

    toolbar_->SetSortLinesDescCallback([this]() {
        if (script_editor_) {
            script_editor_->SortLinesDescending();
        }
    });

    toolbar_->SetJoinLinesCallback([this]() {
        if (script_editor_) {
            script_editor_->JoinLines();
        }
    });

    // The Script Editor's settings are Engine-wide (Preferences > Script
    // Editor, TOFIX129 B9-8): applied at start, from Preferences, and the
    // editor's View menu saves what it changes.
    if (script_editor_) {
        script_editor_->ApplyEditorSettings(cyxwiz::core::EngineConfig::Instance().GetEditor());
        toolbar_->SetEditorSettingsCallback([this](const cyxwiz::core::EditorConfig& settings) {
            if (script_editor_) script_editor_->ApplyEditorSettings(settings);
        });
        script_editor_->SetOnSettingsChangedCallback([this]() {
            if (!script_editor_) return;
            auto& config = cyxwiz::core::EngineConfig::Instance();
            config.SetEditor(script_editor_->EditorSettings());
            config.Save();
        });
    }

    // Set up asset browser double-click callback to open files in script editor
    asset_browser_->SetOnAssetDoubleClick([this](const cyxwiz::AssetBrowserPanel::AssetItem& item) {
        if (!item.is_directory && script_editor_) {
            // Python sources and notebooks (.py, .pyw, .cyx, .ipynb) and other
            // text files open in the Script Editor (the Asset Browser offers
            // Open / Open as text by the same rule).
            if (cyxwiz::scriptfile::IsPythonSource(item.absolute_path) ||
                cyxwiz::assets::OpensInScriptEditor(item.absolute_path)) {
                script_editor_->SetVisible(true);  // a closed Script Editor opens
                script_editor_->OpenFile(item.absolute_path);
                spdlog::info("Opened file in script editor: {}", item.name);
            }
        }
    });

    asset_browser_->SetOnCreateDataInput([this](const std::string& path) {
        if (node_editor_) node_editor_->AddDataInputFromAsset(path);
    });

    // A data file opens in the Table Viewer: the loaded dataset when a Data
    // Input loaded it, else the file's first rows (nothing registered).
    asset_browser_->SetOnOpenInTableViewer([this](const std::string& path) {
        if (!table_viewer_) return;
        constexpr int64_t kMaxRows = 200000;
        if (auto name = cyxwiz::DataRegistry::Instance().FindTabularDatasetBySourcePath(path))
            table_viewer_->OpenDataset(*name, kMaxRows);
        else
            table_viewer_->OpenFile(path, kMaxRows);
        table_viewer_->SetVisible(true);
        ::gui::BringToFront(table_viewer_->GetName());
    });

    // A loaded dataset opens in Data Studio's Query tab (TOFIX140).
    asset_browser_->SetOnOpenInDataStudio([this](const std::string& dataset) {
        if (!data_studio_panel_) return;
        data_studio_panel_->ShowQuery(dataset, "SELECT * FROM \"" + dataset + "\" LIMIT 100");
    });

    // A recording's preview plays it, and shows the open graph's Mel of it.
    const cyxwiz::ClipView::GraphMelSource graph_mel = [this]() -> const cyxwiz::clip::GraphMel* {
        if (!node_editor_ || !live_compile_) return nullptr;
        const std::string& file = node_editor_->GetCurrentFilePath();
        const std::string seen = std::to_string(live_compile_->GraphRevision()) + '\n' + file;
        if (seen != clip_graph_seen_) {
            clip_graph_seen_ = seen;
            clip_graph_mel_ = cyxwiz::clip::FindGraphMel(node_editor_->GetNodes(), node_editor_->GetLinks(),
                                                         cyxwiz::PathText(cyxwiz::PathFromText(file).stem()));
        }
        return clip_graph_mel_ ? &*clip_graph_mel_ : nullptr;
    };
    asset_browser_->SetClipPreview(audio_player_.get(), graph_mel);
    data_studio_panel_->SetSounds(audio_player_.get(), graph_mel);

    // Set up asset browser callback for "Open in Node Editor" (.cyxgraph files)
    asset_browser_->SetOnOpenInNodeEditor([this](const std::string& path) {
        OpenGraphInNodeEditor(path);
    });

    // Install custom dock node handler for Unreal-style tabs
    DockStyle::InstallCustomHandler();
    auto& dock_style = GetDockStyle();
    dock_style.SetSidebarPosition(gui::SidebarOnLeft() ? gui::SidebarPosition::Left
                                                        : gui::SidebarPosition::Right);
    dock_style.SetSidebarAutoHide(false);

    // Initialize Tutorial System
    auto& tutorial = cyxwiz::TutorialSystem::Instance();
    // A step outlines its window only while that window is shown: not when it
    // is closed, not drawn last frame or a tab behind another
    tutorial.SetWindowRectCallback([](const std::string& window_name) -> ImRect {
        ImGuiWindow* window = ImGui::FindWindowByName(window_name.c_str());
        if (!window || !window->WasActive || window->Hidden) return ImRect();
        if (window->DockIsActive && !window->DockTabIsVisible) return ImRect();
        return ImRect(window->Pos, ImVec2(window->Pos.x + window->Size.x, window->Pos.y + window->Size.y));
    });

    // Register panels with sidebar for hide/unhide toggles. Their state
    // now is the built-in default that Reset to Default returns to.
    RegisterPanelsWithSidebar();
    for (const auto& panel : GetDockStyle().GetPanels())
        if (panel.visible_ptr) default_panel_visibility_[panel.name] = *panel.visible_ptr;

    // Set default panel visibility (hides tool panels on first launch)
    SetDefaultPanelVisibility();
    // Then the panels open in the last session (TOFIX129 0.6).
    ApplyRememberedPanels();

    spdlog::debug("MainWindow initialized with docking layout system");
}

void MainWindow::OpenScriptFile(const std::string& file_path) {
    if (!script_editor_) return;
    script_editor_->OpenFile(file_path);
    script_editor_->SetVisible(true);  // Show the Script Editor panel
    spdlog::info("Opened script in editor: {}", file_path);
}

MainWindow::~MainWindow() {
    cyxwiz::language_graph::panel::Shutdown();
    spdlog::info("MainWindow destructor: starting cleanup");
    cyxwiz::ProjectManager::Instance().SetCloseGuard(nullptr);
    cyxwiz::python_ui::SetProvider(nullptr);
    cyxwiz::python_ui::SetOpenCodeHandler(nullptr);
    test_callback_lifetime_.reset();
    if (test_preparation_task_) test_preparation_task_->RequestCancel();
    auto& test_manager = cyxwiz::TestManager::Instance();
    test_manager.SetOnTestingEnd(nullptr);
    test_manager.StopTesting();
    test_manager.WaitForTestingStop();


    auto& training_mgr = cyxwiz::TrainingManager::Instance();
    if (training_mgr.IsTrainingActive()) {
        spdlog::info("~MainWindow: stopping active training before panel cleanup");
        training_mgr.StopTraining();
        training_mgr.WaitForTrainingStop();
    }

    // Each stops its job and waits for it.
    speak_panel_.reset();
    clean_panel_.reset();
    compare_panel_.reset();

    // Persist placement evidence gathered this session (covers compile-time
    // probe results even when no training ran).

    spdlog::info("~MainWindow: training_plot_panel_ (before scripting_engine)");
    training_plot_panel_.reset();

    // IMPORTANT: Destroy panels that hold shared_ptr<ScriptingEngine> BEFORE
    // the MainWindow's scripting_engine_, so all references are released
    // before we begin any Python cleanup
    spdlog::info("~MainWindow: console_ (holds scripting_engine)");
    console_.reset();
    spdlog::info("~MainWindow: script_editor_ (holds scripting_engine)");
    script_editor_.reset();
    spdlog::info("~MainWindow: variable_explorer_ (holds scripting_engine)");
    variable_explorer_.reset();
    spdlog::info("~MainWindow: plot_output_panel_ (holds scripting_engine)");
    plot_output_panel_.reset();

    // NOW reset MainWindow's scripting_engine_ - it should be the last reference
    spdlog::info("~MainWindow: scripting_engine_");
    scripting_engine_.reset();
    spdlog::info("~MainWindow: utilities_panel_");
    utilities_panel_.reset();
    spdlog::info("~MainWindow: optimization_panel_");
    optimization_panel_.reset();
    spdlog::info("~MainWindow: linear_algebra_panel_");
    linear_algebra_panel_.reset();
    spdlog::info("~MainWindow: hyperparam_search_panel_");
    hyperparam_search_panel_.reset();
    spdlog::info("~MainWindow: nas_panel_");
    nas_panel_.reset();
    spdlog::info("~MainWindow: feature_importance_panel_");
    feature_importance_panel_.reset();
    spdlog::info("~MainWindow: model_panel_");
    model_panel_.reset();
    spdlog::info("~MainWindow: deployment_dialog_");
    deployment_dialog_.reset();
    spdlog::info("~MainWindow: import_dialog_");
    import_dialog_.reset();
    spdlog::info("~MainWindow: export_dialog_");
    export_dialog_.reset();
    // variable_explorer_ already reset at the beginning
    spdlog::info("~MainWindow: monitor_panel_");
    monitor_panel_.reset();
    spdlog::info("~MainWindow: theme_editor_");
    theme_editor_.reset();
    spdlog::info("~MainWindow: python_node_maker_");
    python_node_maker_.reset();
    spdlog::info("~MainWindow: query_console_");
    query_console_.reset();
    spdlog::info("~MainWindow: pattern_browser_");
    pattern_browser_.reset();
    spdlog::info("~MainWindow: task_progress_panel_");
    task_progress_panel_.reset();
    spdlog::info("~MainWindow: p2p_training_panel_");
    p2p_training_panel_.reset();
    spdlog::info("~MainWindow: job_status_panel_");
    job_status_panel_.reset();
    spdlog::info("~MainWindow: connection_dialog_");
    connection_dialog_.reset();
    spdlog::info("~MainWindow: table_viewer_");
    table_viewer_.reset();
    // script_editor_ and console_ already reset with the scripting-engine panels.
    // training_plot_panel_ already reset at the beginning
    spdlog::info("~MainWindow: asset_browser_");
    asset_browser_.reset();
    spdlog::info("~MainWindow: toolbar_");
    toolbar_.reset();
    spdlog::info("~MainWindow: properties_");
    properties_.reset();
    spdlog::info("~MainWindow: viewport_");
    viewport_.reset();
    spdlog::info("~MainWindow: node_editor_");
    node_editor_.reset();

    spdlog::info("~MainWindow: all panels destroyed");
}

// The application's frame-rate log switch is the last of the three
// Diagnostics switches to arrive: all three then take their saved values.
void MainWindow::SetIdleLogPtr(bool* ptr) {
    if (toolbar_) {
        toolbar_->SetIdleLogPtr(ptr);
        toolbar_->ApplySavedDiagnostics();
    }
}

bool MainWindow::OpenModelFileGraph(const cyxwiz::ProbeResult& probe, const std::string& graph_json,
                                    const std::string& input_path) {
    bool graph_loaded = false;
    if (node_editor_ && node_editor_->LoadGraphFromString(graph_json)) {
        graph_loaded = true;
        node_editor_->Show();
        spdlog::info("Opened the graph of {} (weights not loaded)", input_path);
    } else {
        spdlog::error("Open Model File: Studio could not load the graph of {}", input_path);
    }

    uint64_t graph_hash = 0;
    if (graph_loaded) {
        graph_hash = cyxwiz::ModelGraphHash(
            node_editor_->GetNodes(), node_editor_->GetLinks());
    }
    cyxwiz::DebugArtifactConsistencyInput input;
    input.action = "import_inspection";
    input.artifact_kind = cyxwiz::GetFormatName(probe.format);
    input.artifact_path = input_path;
    input.producer_name = "ModelImporter";
    input.graph_hash = graph_hash;
    input.operation_success = graph_loaded;
    input.operation_status = graph_loaded
        ? "Opened the model file's graph; weights were not loaded."
        : "Studio could not load the model file's graph.";
    input.artifact_graph_content = graph_json;
    const bool inspection_supported =
        probe.format == cyxwiz::ModelFormat::CyxModel ||
        probe.format == cyxwiz::ModelFormat::Safetensors;
    input.observed = ObserveModelArtifact(
        input_path, probe, inspection_supported);
    const bool is_cyxmodel =
        probe.format == cyxwiz::ModelFormat::CyxModel;
    const bool is_cyxmodel_directory =
        is_cyxmodel &&
        std::filesystem::is_directory(input_path);
    input.expected.manifest_expected = is_cyxmodel_directory;
    input.expected.training_config_expected = is_cyxmodel_directory;
    input.expected.weights_manifest_expected = is_cyxmodel_directory;
    input.expected.graph_expected = is_cyxmodel && probe.has_graph;
    input.expected.tokenizer_config_required =
        probe.supports_generation || probe.supports_bert_encoder;
    input.expected.tokenizer_vocabulary_required =
        probe.supports_generation || probe.supports_bert_encoder;
    input.expected.optimizer_state_expected = false;
    input.expected.training_history_expected = false;
    RecordArtifactConsistencyTrace(input);
    return graph_loaded;
}

bool MainWindow::OpenGraphInNodeEditor(const std::string& path, std::function<void()> then) {
    if (!node_editor_) {
        return false;
    }

    return node_editor_->RequestGraphOpen(path, [this, path, then = std::move(then)]() {
        node_editor_->Show();
        ::gui::BringToFront(gui::NodeEditor::kWindowId);
        spdlog::info("Opened graph in Node Editor: {}", std::filesystem::path(path).filename().string());
        if (then) then();
    });
}

void MainWindow::SetNetworkComponents(network::GRPCClient* client, network::JobManager* job_manager) {
    // Store job manager reference
    job_manager_ = job_manager;

    // Create connection dialog with network components
    connection_dialog_ = std::make_unique<cyxwiz::ConnectionDialog>(client, job_manager);

    // Connect NodeEditor so ConnectionDialog can access the model graph
    if (connection_dialog_ && node_editor_) {
        connection_dialog_->SetNodeEditor(node_editor_.get());
    }

    // Create and wire up ReservationClient for node reservation (async connect to avoid blocking startup)
    if (connection_dialog_ && client) {
        auto reservation_client = std::make_shared<network::ReservationClient>();
        // Set auth token from AuthClient if authenticated
        auto& auth = cyxwiz::auth::AuthClient::Instance();
        if (auth.IsAuthenticated()) {
            reservation_client->SetAuthToken(auth.GetJwtToken());
        }
        // Connect asynchronously - won't block the main thread
        reservation_client->ConnectAsync(cyxwiz::core::EngineConfig::Instance().GetCentralServerAddress());
        connection_dialog_->SetReservationClient(reservation_client);
        spdlog::debug("ReservationClient wired to ConnectionDialog (connecting in background)");
    }

    // Create a shared P2PClient for reservation-based connections
    if (connection_dialog_) {
        auto p2p_client = std::make_shared<network::P2PClient>();
        connection_dialog_->SetP2PClient(p2p_client);
        spdlog::debug("P2PClient created and wired to ConnectionDialog");
    }

    // Wire up P2PTrainingPanel to ConnectionDialog
    if (connection_dialog_ && p2p_training_panel_) {
        connection_dialog_->SetP2PTrainingPanel(p2p_training_panel_.get());
        spdlog::debug("P2PTrainingPanel wired to ConnectionDialog");
    }

    // Set JobManager for JobStatusPanel
    if (job_status_panel_) {
        job_status_panel_->SetJobManager(job_manager);
        job_manager->SetJobStatusPanel(job_status_panel_.get());
    }

    // Set up callback in toolbar to show connection dialog
    if (toolbar_) {
        toolbar_->SetConnectToServerCallback([this]() {
            if (connection_dialog_) {
                connection_dialog_->Show();
            }
        });

        // Set up auth callbacks to propagate JWT token to gRPC client
        toolbar_->SetOnLoginSuccessCallback([client](const std::string& jwt_token) {
            if (client) {
                client->SetAuthToken(jwt_token);
                spdlog::info("Auth token set on gRPC client after login");
            }
        });

        toolbar_->SetOnLogoutCallback([client]() {
            if (client) {
                client->ClearAuthToken();
                spdlog::info("Auth token cleared from gRPC client after logout");
            }
        });

        // Preferences > Servers changed the server (TOFIX168 step 3b): drop
        // every connection to the old one. Central reconnects in the
        // background; CyxCloud connects again when a panel needs it.
        toolbar_->SetServerChangedCallback([this]() {
            if (connection_dialog_) connection_dialog_->OnServerChanged();
            if (deployment_dialog_) deployment_dialog_->OnServerChanged();
            if (datastream_client_ && datastream_client_->IsConnected()) datastream_client_->Disconnect();
        });
    }
    if (connection_dialog_ && toolbar_) {
        connection_dialog_->SetOpenServerPreferencesCallback([this]() { toolbar_->OpenPreferences("Servers"); });
    }
    if (deployment_dialog_ && toolbar_) {
        deployment_dialog_->SetOpenServerPreferencesCallback([this]() { toolbar_->OpenPreferences("Servers"); });
    }

    spdlog::debug("Network components set in MainWindow");
}

void MainWindow::SetDataStreamClient(network::DataStreamClient* client) {
    datastream_client_ = client;

    // The Cloud Browser owns the client; the other cloud screens borrow it.
    if (cloud_dataset_manager_panel_) {
        cloud_dataset_manager_panel_->SetDataStreamClient(client);
        spdlog::info("DataStreamClient set on CloudDatasetManagerPanel");
    }
    // Remote jobs with CyxCloud datasets mint their access tokens through it.
    if (connection_dialog_) connection_dialog_->SetDataStreamClient(client);

    spdlog::info("DataStreamClient set in MainWindow");
}

void MainWindow::StartJobMonitoring(const std::string& job_id) {
    spdlog::info("Starting P2P monitoring for job: {}", job_id);

    monitoring_job_id_ = job_id;

    // Note: The P2PClient won't be available immediately - it's created when
    // the job is assigned to a node. For now, we'll start monitoring with
    // the job_id, and the P2PTrainingPanel will connect when the client is ready.

    if (p2p_training_panel_) {
        // Start monitoring - this sets up the panel state
        // The P2PClient will be connected later when available
        p2p_training_panel_->StartMonitoring(job_id, "");
        p2p_training_panel_->Show();

        spdlog::info("P2PTrainingPanel now monitoring job: {}", job_id);
    }

    // Try to get the P2PClient if it's already available
    if (job_manager_) {
        auto p2p_client = job_manager_->GetP2PClient(job_id);
        if (p2p_client && p2p_training_panel_) {
            p2p_training_panel_->SetP2PClient(p2p_client);
            spdlog::info("P2PClient connected to monitoring panel");
        }
    }
}

std::vector<std::string> MainWindow::NodeStepsRunning() const {
    std::vector<std::string> steps;
    if (python_node_maker_) {
        if (std::string step = python_node_maker_->RunningStep(); !step.empty())
            steps.push_back(step + " (Make a Python node)");
    }
    if (script_editor_) {
        if (std::string step = script_editor_->CreateNodeStepRunning(); !step.empty())
            steps.push_back(step + " (Create node from script)");
    }
    return steps;
}

bool MainWindow::IsScriptRunning() const {
    if (scripting_engine_) {
        return scripting_engine_->IsScriptRunning();
    }
    return false;
}

void MainWindow::StopRunningScript() {
    if (scripting_engine_) {
        scripting_engine_->StopScript();
    }
}

// Unsaved work: the Script Editor's scripts and the canvas's graph (closing
// the Engine asked about scripts only, so a changed graph closed silently)
bool MainWindow::HasUnsavedFiles() const {
    if (node_editor_ && node_editor_->HasUnsavedGraph()) return true;
    return script_editor_ && script_editor_->HasUnsavedFiles();
}

std::vector<std::string> MainWindow::GetUnsavedFileNames() const {
    std::vector<std::string> names;
    if (node_editor_ && node_editor_->HasUnsavedGraph()) names.push_back(node_editor_->GraphDisplayName() + " (graph)");
    if (script_editor_) {
        for (auto& name : script_editor_->GetUnsavedFileNames()) names.push_back(std::move(name));
    }
    return names;
}

void MainWindow::SaveAllFiles() {
    // An untitled graph asks where to save it; cancelled, it stays unsaved
    if (node_editor_ && node_editor_->HasUnsavedGraph()) node_editor_->SaveCurrentGraph();
    if (script_editor_) script_editor_->SaveAllFiles();
}

void MainWindow::AutoSaveFiles() {
    // A Save dialog every minute for an untitled graph or script would be no
    // help: those wait for File > Save
    if (node_editor_ && node_editor_->HasUnsavedGraph() && !node_editor_->GetCurrentFilePath().empty())
        node_editor_->SaveCurrentGraph();
    if (script_editor_) script_editor_->SaveFilesThatHaveAPath();
}

bool MainWindow::SoundPlaying() const { return audio_player_ && audio_player_->Playing(); }

void MainWindow::PrepareForShutdown() {
    spdlog::info("MainWindow: Preparing for shutdown...");

    // What the Cloud Browser only wants to know ends now, so that the shutdown
    // does not wait for it. A change that was sent, like a deletion, goes on:
    // the shutdown gives background work 5 seconds
    if (cloud_browser_panel_) cloud_browser_panel_->EndReads();

    // The project remembers what was open (scripts, the graph) for the next
    // time it opens, also when the Engine reopens it at start
    if (cyxwiz::ProjectManager::Instance().HasActiveProject()) SaveProjectSettings();

    // Stop any running script first (this can take time to interrupt Python)
    if (scripting_engine_ && scripting_engine_->IsScriptRunning()) {
        spdlog::info("MainWindow: Stopping running script...");
        scripting_engine_->StopScript();
    }

    // Stop P2P training monitoring and cancel any model downloads
    if (p2p_training_panel_) {
        if (p2p_training_panel_->IsDownloading()) {
            spdlog::info("MainWindow: Cancelling model download...");
            p2p_training_panel_->CancelDownloadAndWait();
        }
        if (p2p_training_panel_->IsMonitoring()) {
            spdlog::info("MainWindow: Stopping P2P monitoring...");
            p2p_training_panel_->StopMonitoring();
        }
    }

    spdlog::info("MainWindow: Shutdown preparation complete");
}

void MainWindow::Render() {
    FrameMetrics::Instance().BeginFrame();
    TrackPanelChanges();
    // Handle global keyboard shortcuts
    HandleGlobalShortcuts();

    cyxwiz::AsyncTaskManager::Instance().ProcessCompletedCallbacks();
    PollDataInputLoads();
    PollTrainingPipelineRun();
    ReleaseOtherGraphsFoldsTables();
    // Dataset labels for the catalog: each Data Input node's name for its
    // dataset, so Data Studio and queries say "Spotify", not ds_datainput_1,
    // and each node's name for the table a pipeline run made from it.
    static double labels_at = -1.0;
    if (node_editor_ && ImGui::GetTime() - labels_at > 0.5) {
        labels_at = ImGui::GetTime();
        std::map<std::string, std::string> labels, targets, sources;
        // Data Inputs that share a name ("Data Input" x 3) are told apart by id.
        std::map<std::string, int> input_names;
        for (const auto& n : node_editor_->GetNodes())
            if (n.type == gui::NodeType::DataInput) ++input_names[n.name];
        for (const auto& n : node_editor_->GetNodes()) {
            if (n.type != gui::NodeType::DataInput) {
                // PipelineExecutor names a node's output ds_operator_<Type>_<id>.
                const std::string type = cyxwiz::PipelineTypeName(n.type);
                if (type != "Unknown" && !n.name.empty()) labels.emplace("ds_operator_" + type + "_" + std::to_string(n.id), n.name);
                continue;
            }
            std::vector<std::string> names{"ds_datainput_" + std::to_string(n.id)};  // read for a plot or a run (PipelineExecutor)
            auto it = n.parameters.find("dataset_name");
            if (it != n.parameters.end() && !it->second.empty()) names.push_back(it->second);
            auto label = n.parameters.find("label_column");
            auto file = n.parameters.find("file_path");
            const std::string shown = input_names[n.name] > 1 ? n.name + " #" + std::to_string(n.id) : n.name;
            for (const auto& dataset : names) {
                if (!n.name.empty()) labels.emplace(dataset, shown);
                if (label != n.parameters.end() && !label->second.empty()) targets.emplace(dataset, label->second);
                if (file != n.parameters.end() && !file->second.empty()) sources.emplace(dataset, file->second);
            }
        }
        // Every node a run reached, by the result name the run recorded (legacy
        // nodes name theirs ds_sql_<id>, ds_filter_<id>, ...; recipe steps are
        // not on the canvas): its node's name, " #id" when two share it.
        {
            std::map<std::string, int> step_names;
            std::vector<std::pair<std::string, const gui::MLNode*>> made;
            for (const auto& [id, facts] : node_editor_->GetNodeRunFacts()) {
                const gui::MLNode* step = node_editor_->FindStep(id);
                if (!step || step->type == gui::NodeType::DataInput || facts.output_dataset.empty() || step->name.empty()) continue;
                made.push_back({facts.output_dataset, step});
                ++step_names[step->name];
            }
            for (const auto& [dataset, step] : made)
                labels[dataset] = step_names[step->name] > 1 ? step->name + " #" + std::to_string(step->id) : step->name;
        }
        cyxwiz::DatasetCatalog::Instance().SetTargets(std::move(targets));
        cyxwiz::DatasetCatalog::Instance().SetSources(std::move(sources));
        static size_t labels_seen = 0;
        if (labels.size() != labels_seen) {
            labels_seen = labels.size();
            spdlog::info("Dataset catalog: {} dataset label(s) from the graph", labels_seen);
        }
        cyxwiz::DatasetCatalog::Instance().SetLabels(std::move(labels));
    }
    UpdatePythonNodes();
    UpdateLiveCompile();
    UpdateLocalDebugStatus();

    // Check if we need to connect P2PClient to monitoring panel
    if (!monitoring_job_id_.empty() && job_manager_ && p2p_training_panel_) {
        auto p2p_client = job_manager_->GetP2PClient(monitoring_job_id_);
        if (p2p_client) {
            // Check if P2PTrainingPanel doesn't have the client yet
            // (SetP2PClient is idempotent so we can call it multiple times safely)
            p2p_training_panel_->SetP2PClient(p2p_client);
        }
    }

    RenderDockSpace();

    // Render Unreal-style sidebar for panel toggles
    RenderSidebar();

    // Render new panel system - Toolbar (replaces old menu bar)
    TimedRender("toolbar", toolbar_);

    // Render new panels
    TimedRender("asset browser", asset_browser_);
    TimedRender("training plot", training_plot_panel_);  // Now "Training Dashboard"
    TimedRender("script editor", script_editor_);
    TimedRender("table viewer", table_viewer_);
    TimedRender("annotation editor", annotation_editor_panel_);
    TimedRender("connection dialog", connection_dialog_);
    TimedRender("job status", job_status_panel_);
    TimedRender("p2p training", p2p_training_panel_);
    TimedRender("task progress", task_progress_panel_);
    TimedRender("pattern browser", pattern_browser_);
    TimedRender("query console", query_console_);
    TimedRender("python node maker", python_node_maker_);
    TimedRender("theme editor", theme_editor_);
    TimedRender("Monitor", monitor_panel_);
    cyxwiz::VariablesView::PollAll(scripting_engine_.get());  // results for every Variables view
    TimedRender("variable explorer", variable_explorer_);
    TimedRender("plot output", plot_output_panel_);
    TimedRender("export dialog", export_dialog_);
    TimedRender("import dialog", import_dialog_);
    TimedRender("deployment dialog", deployment_dialog_);
    if (studio_debugger_panel_ && studio_debugger_panel_->FollowingCanvas() && node_editor_) {
        const auto* selected = node_editor_->GetNodeForConfiguration(node_editor_->GetSelectedNodeId());
        const auto hash = selected ? InspectorGraphHash() : 0;
        studio_debugger_panel_->FollowCanvasNode(selected ? selected->id : -1,
                                                selected ? selected->name : std::string(), hash);
    }
    TimedRender("studio debugger", studio_debugger_panel_);

    // Render Model Analysis panels (Phase 2)
    TimedRender("model", model_panel_);

    // Render Statistics panels (Phase 4)

    // Render Advanced Tools panels (Phase 5)
    TimedRender("feature importance", feature_importance_panel_);
    TimedRender("nas", nas_panel_);
    TimedRender("hyperparam search", hyperparam_search_panel_);

    TimedRender("linear algebra", linear_algebra_panel_);

    // Optimization & Calculus panels (Phase 9)
    TimedRender("optimization", optimization_panel_);

    // Text: Language Model Generation
    TimedRender("language model generation", language_model_generation_panel_);
    if (auto result = cyxwiz::language_graph::panel::Render()) {
        using cyxwiz::studio_toolbar::DebugOutcome;
        local_debug_.outcome = result->failure.empty() ? DebugOutcome::Passed : DebugOutcome::Failed;
        local_debug_.failure = result->failure;
        local_debug_.at = "language preflight";
        local_debug_graph_hash_ = result->hash;
        local_debug_checked_at_ = 0;
    }
    TimedRender("speak", speak_panel_);
    TimedRender("clean_recording", clean_panel_);
    TimedRender("compare_voices", compare_panel_);

    // Tools > Utilities (TOFIX129 D12)
    TimedRender("utilities", utilities_panel_);
    
    // Cloud panels
    TimedRender("cloud browser", cloud_browser_panel_);
    TimedRender("node browser", node_browser_panel_);
    TimedRender("node info", node_info_panel_);
    TimedRender("simulation monitor", simulation_monitor_panel_);
    TimedRender("cloud dataset manager", cloud_dataset_manager_panel_);

    // Plugin Manager panel
    TimedRender("plugin manager", plugin_manager_panel_);

    // Data Studio panel (Phase 1 Week 1)
    TimedRender("data studio", data_studio_panel_);

    // Render plugin-provided panels (one line in the frame overlay)
    {
        PanelTimer timer("plugin panels");
        cyxwiz::plugin::PluginPanelRegistry::Instance().RenderAllVisible();
    }

    // Render permission approval dialogs
    ::gui::RenderPluginPermissionRequest();
    cyxwiz::python_ui::RenderApprovalDialog();

    // Render original panels
    TimedRender("node editor", node_editor_);
    TimedRender("console", console_);
    TimedRender("viewport", viewport_);
    TimedRender("properties", properties_);

    // Render the Compile Graph result popup (triggered from Train -> Compile Graph menu)
    RenderCompileResultPopup();
    TrackMissingValuesSteps();
    RenderOperationErrorPopup();
    RenderMaterializationMemoryConfirmationPopup();
    if (resume_run_dialog_) resume_run_dialog_->Render();

    // Render tutorial overlay (on top of all panels)
    cyxwiz::TutorialSystem::Instance().Render();

    // Render status bar at the bottom of the screen
    FrameMetrics::Instance().Render();
    FrameMetrics::Instance().EndFrame();
    RenderStatusBar();
    // Any panel's tab menu (Move to its own window / Dock back) while
    // Preferences let every window leave (TOFIX129 A8b).
    ::gui::WindowMenus();
}

// ImGui keeps the non-central siblings at their saved pixel sizes. On a
// smaller display the central Studio can lose nearly its entire width.
// Only adjust the stock split arrangement, never re-dock tabs or windows.
static void FitRestoredStudio(ImGuiDockNode* root, ImVec2 available) {
    const auto split = [](ImGuiDockNode* node, ImGuiAxis axis) {
        return node && node->SplitAxis == axis && node->ChildNodes[0] && node->ChildNodes[1];
    };
    if (!split(root, ImGuiAxis_X)) return;
    auto* body = root->ChildNodes[1];
    if (!split(body, ImGuiAxis_X)) return;
    auto* middle = body->ChildNodes[0];
    if (!split(middle, ImGuiAxis_Y)) return;
    auto* studios = middle->ChildNodes[0];

    const auto dock = [](const char* name) -> ImGuiID {
        if (const auto* window = ImGui::FindWindowByName(name)) return window->DockId;
        const auto* saved = ImGui::FindWindowSettingsByID(ImHashStr(name));
        return saved ? saved->DockId : 0;
    };
    if (split(studios, ImGuiAxis_X)) {
        if (dock(NodeEditor::kWindowId) != studios->ChildNodes[0]->ID ||
            dock("Data Studio") != studios->ChildNodes[1]->ID) return;
        studio::FitSplit(available.x, available.y, root->ChildNodes[0]->SizeRef.x,
                         body->ChildNodes[1]->SizeRef.x, studios->ChildNodes[1]->SizeRef.x,
                         middle->ChildNodes[1]->SizeRef.y);
    } else if (!studios->IsLeafNode() || dock(NodeEditor::kWindowId) != studios->ID ||
               dock("Data Studio") != studios->ID) {
        return;
    }

    // Both the split and tabbed Studio arrangements share this lower row.
    // The lower panes use a ratio. Let the dashboard keep a readable column
    // when the window shrinks, without taking more than half from Console.
    auto* bottom = middle->ChildNodes[1];
    if (split(bottom, ImGuiAxis_X) && dock("Training Dashboard") == bottom->ChildNodes[1]->ID) {
        float& console = bottom->ChildNodes[0]->SizeRef.x;
        float& dashboard = bottom->ChildNodes[1]->SizeRef.x;
        const float span = available.x - root->ChildNodes[0]->SizeRef.x - body->ChildNodes[1]->SizeRef.x;
        const float total = console + dashboard;
        if (span > 0 && total > 0 && dashboard < total * 0.5f) {
            dashboard = std::max(dashboard, total * std::min(0.5f, 280.0f / span));
            console = total - dashboard;
        }
    }
}

// Size the stock browser from the native tab metrics. Leave manual splitter
// drags alone until the viewport or the space needed by its labels changes.
static void FitBrowserTabs(ImGuiDockNode* root, float width) {
    if (!root || root->SplitAxis != ImGuiAxis_X || !root->ChildNodes[0]) return;
    auto* left = root->ChildNodes[0];
    if (!left->IsLeafNode() || left->Windows.Size < 2 || left->IsHiddenTabBar()) return;
    const auto& style = ImGui::GetStyle();
    float needed = 2.0f * (style.FramePadding.x + style.WindowBorderSize) +
                   (left->Windows.Size - 1) * style.ItemInnerSpacing.x;
    if (left->HasCloseButton) needed += ImGui::GetFontSize() + style.ItemInnerSpacing.x;
    if (left->HasWindowMenuButton && style.WindowMenuButtonPosition != ImGuiDir_None)
        needed += ImGui::GetFontSize() + style.ItemInnerSpacing.x;
    bool nodes = false, assets = false;
    for (auto* window : left->Windows) {
        if (window->ID == ImHashStr("Nodes")) nodes = true;
        else if (window->ID == ImHashStr("Asset Browser")) assets = true;
        // A custom tab group owns its saved splitter position. ImGui can
        // scroll its tab bar when the user prefers a narrow dock.
        else if (window->ID != ImHashStr("Graph outline") && window->ID != ImHashStr("Pattern Browser")) return;
        needed += ImGui::TabItemCalcSize(window).x;
    }
    if (!nodes || !assets) return;
    auto* state = ImGui::GetStateStorage();
    const ImGuiID viewport_key = ImGui::GetID("##browser_viewport_width");
    const ImGuiID tabs_key = ImGui::GetID("##browser_tabs_width");
    if (state->GetFloat(viewport_key) == width && state->GetFloat(tabs_key) == needed) return;
    state->SetFloat(viewport_key, width);
    state->SetFloat(tabs_key, needed);

    float occupied = style.DockingSeparatorSize;
    for (auto* pane = root->CentralNode; pane && pane->ParentNode && pane->ParentNode != root; pane = pane->ParentNode) {
        auto* parent = pane->ParentNode;
        if (parent->SplitAxis != ImGuiAxis_X) continue;
        auto* sibling = parent->ChildNodes[parent->ChildNodes[0] == pane ? 1 : 0];
        if (sibling && sibling->IsVisible) occupied += sibling->SizeRef.x + style.DockingSeparatorSize;
    }
    left->SizeRef.x = studio::BrowserWidth(left->SizeRef.x, needed + 2.0f, width, occupied);
}

// Helper function to draw active tab indicator on a dock node
static void DrawDockNodeActiveTabIndicator(ImGuiDockNode* node) {
    if (!node) return;

    // Recursively process child nodes
    if (node->ChildNodes[0]) DrawDockNodeActiveTabIndicator(node->ChildNodes[0]);
    if (node->ChildNodes[1]) DrawDockNodeActiveTabIndicator(node->ChildNodes[1]);

    // Only process leaf nodes with tab bars
    if (!node->TabBar || node->Windows.Size == 0) return;

    ImGuiTabBar* tab_bar = node->TabBar;
    const DockTabStyle& style = GetDockStyle().GetStyle();

    // Only draw if we have an active tab and indicator is enabled
    if (!style.show_active_indicator || tab_bar->VisibleTabId == 0) return;

    ImGuiTabItem* active_tab = ImGui::TabBarFindTabByID(tab_bar, tab_bar->VisibleTabId);
    if (!active_tab) return;

    // Get the draw list for the host window
    ImGuiWindow* host_window = node->HostWindow;
    if (!host_window) return;

    ImDrawList* draw_list = host_window->DrawList;

    // Calculate tab position relative to the tab bar
    ImVec2 tab_bar_min = tab_bar->BarRect.Min;
    ImVec2 tab_min = ImVec2(tab_bar_min.x + active_tab->Offset, tab_bar_min.y);
    ImVec2 tab_max = ImVec2(tab_min.x + active_tab->Width, tab_bar_min.y + style.active_indicator_height);

    // Draw the indicator line at the TOP of the active tab
    ImU32 indicator_color = ImGui::ColorConvertFloat4ToU32(style.active_indicator_color);
    draw_list->AddRectFilled(tab_min, tab_max, indicator_color);
}

void MainWindow::UpdatePythonNodes() {
    if (python_sync_pending_) {
        python_sync_pending_ = false;
        SyncProjectPython();
    }
    // Bundles: every 2 s, cheap (file names, sizes and times; node.json is
    // read only when something changed).
    const double now = ImGui::GetTime();
    if (python_nodes_checked_at_ < 0.0 || now - python_nodes_checked_at_ >= 2.0) {
        python_nodes_checked_at_ = now;
        if (!python_node_provider_) {
            python_node_provider_ =
                std::make_unique<cyxwiz::PythonNodeProvider>(cyxwiz::PythonNodeApprovals::User());
            cyxwiz::python_ui::SetProvider(python_node_provider_.get());
            cyxwiz::python_ui::SetOpenCodeHandler([this](const std::filesystem::path& path) {
                OpenScriptFile(path.string());
            });
        }
        std::vector<std::filesystem::path> roots;
        auto& projects = cyxwiz::ProjectManager::Instance();
        if (projects.HasActiveProject()) {
            roots.push_back(cyxwiz::PythonNodeProvider::ProjectNodesFolder(projects.GetProjectRoot()));
        }
        roots.push_back(cyxwiz::UserPythonNodesFolder());
        for (const auto* plugin : cyxwiz::plugin::PluginManager::Instance().GetAllPlugins()) {
            if (plugin) roots.push_back(plugin->plugin_dir / "nodes");
        }
        python_node_provider_->Refresh(roots);
        SyncProjectPython();
        // Start Python before a compile needs it: the open graph uses a node
        // whose code is approved (TOFIX125). Otherwise the first compile
        // would fail and only start Python for the next one.
        graph_needs_python_ = node_editor_ && scripting_engine_ && !scripting_engine_->IsInitialized() &&
                              python_node_provider_->UsesApprovedNode(node_editor_->GetNodes());
    }

    // Python itself: started here, on the UI thread, when a Python node
    // needed it or the graph will (the factories never start it).
    auto& runtime = cyxwiz::PythonNodeRuntime::Instance();
    if ((!runtime.Wanted() && !graph_needs_python_) || !scripting_engine_) return;
    runtime.ClearWanted();
    graph_needs_python_ = false;  // one attempt per check; the next check (2 s) may try again
    if (scripting_engine_->IsInitialized()) return;
    std::string error;
    if (scripting_engine_->StartPython(&error)) {
        spdlog::info("Python started for Python nodes");
        python_start_error_logged_.clear();
        if (live_compile_) live_compile_->Invalidate();  // build and count the Python nodes now
    } else if (error != python_start_error_logged_) {
        python_start_error_logged_ = error;
        spdlog::warn("Python nodes need Python, which did not start: {}", error);
    }
}

void MainWindow::UpdateLocalDebugStatus() {
    if (!node_editor_) return;
    const double now = ImGui::GetTime();
    if (local_debug_.outcome != cyxwiz::studio_toolbar::DebugOutcome::NotRun &&
        now - local_debug_checked_at_ >= 0.5) {
        local_debug_checked_at_ = now;
        local_debug_.graph_changed =
            cyxwiz::ModelGraphHash(node_editor_->GetNodes(), node_editor_->GetLinks()) != local_debug_graph_hash_;
    }
    local_debug_.running = studio_debugger_panel_ && studio_debugger_panel_->IsRunning();
    node_editor_->SetLocalDebugStatus(local_debug_, cyxwiz::core::EngineConfig::Instance().RequireDebugBeforeTrain());
}

void MainWindow::UpdateLiveCompile() {
    if (!live_compile_ || !node_editor_) return;
    // A Data Pipeline can also carry a trainable model. Use the editor's
    // extension-aware check and keep training colours off pipeline pins.
    const bool pipeline = node_editor_->GetExecutionMode() == gui::ExecutionMode::DuckDBPipeline;
    // There it runs only for an open panel that trains the graph, or a dialog that shows it compiled.
    const bool wanted = (studio_debugger_panel_ && studio_debugger_panel_->IsVisible()) ||
                        (hyperparam_search_panel_ && hyperparam_search_panel_->IsVisible()) ||
                        (properties_ && properties_->DialogReadsLiveCompile());
    const bool inspect = !pipeline || (wanted && node_editor_->IsGraphValid());
    if (studio_debugger_panel_) studio_debugger_panel_->SetLiveCompile(inspect ? live_compile_.get() : nullptr);
    if (!inspect) return;
    // Counting parameters builds the model once; not while training uses
    // the device.
    const bool training = cyxwiz::TrainingManager::Instance().IsTrainingActive();
    live_compile_->project_root = cyxwiz::ProjectManager::Instance().GetProjectRoot();
    live_compile_->Update(node_editor_->GetNodes(), node_editor_->GetLinks(), !training);
    if (pipeline) return;
    // A new compile colours the pins; so does the last one when the canvas
    // cleared its colours (an undo that only moved nodes) and that compile is
    // of the graph as it is now.
    if (!live_compile_->UpToDate()) return;
    const bool new_result = live_compile_->ResultSerial() != live_compile_serial_seen_;
    const bool colours_cleared = node_editor_->ValidationClears() != live_compile_clears_seen_;
    if (!new_result && !colours_cleared) return;
    live_compile_serial_seen_ = live_compile_->ResultSerial();
    live_compile_clears_seen_ = node_editor_->ValidationClears();
    // Pins and links show this compile, as the Compile button does.
    node_editor_->SetAllNodesPinState(NodeEditor::NodePinState::CompilePassed);
    for (const auto& issue : live_compile_->Config()->issues) {
        if (issue.level == cyxwiz::IssueLevel::Error && issue.node_id >= 0) {
            node_editor_->SetNodePinState(issue.node_id, NodeEditor::NodePinState::CompileFailed);
        }
    }
}

void MainWindow::RenderDockSpace() {
    static bool opt_fullscreen = false;  // Set to false to show native title bar with window controls
    static bool opt_padding = false;
    static ImGuiDockNodeFlags dockspace_flags = ImGuiDockNodeFlags_None;

    // Status bar height constant - must match RenderStatusBar()
    const float status_bar_height = StatusBarHeight();

    // Always get viewport to fill the available space, minus status bar
    const ImGuiViewport* viewport = ImGui::GetMainViewport();
    // A pinned panel-toggle sidebar gets its own strip instead of being
    // drawn over the docked panels on that side.
    const DockStyle& dock_style = GetDockStyle();
    const float sidebar_reserve = dock_style.PinnedSidebarReserve();
    const bool sidebar_left = dock_style.GetSidebarPosition() == SidebarPosition::Left;
    ImGui::SetNextWindowPos(ImVec2(viewport->WorkPos.x + (sidebar_left ? sidebar_reserve : 0.0f),
                                   viewport->WorkPos.y));
    ImGui::SetNextWindowSize(ImVec2(viewport->WorkSize.x - sidebar_reserve,
                                    viewport->WorkSize.y - status_bar_height));
    ImGui::SetNextWindowViewport(viewport->ID);

    ImGuiWindowFlags window_flags = ImGuiWindowFlags_NoDocking | ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoMove;
    window_flags |= ImGuiWindowFlags_NoBringToFrontOnFocus | ImGuiWindowFlags_NoNavFocus;

    if (opt_fullscreen) {
        ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 0.0f);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
    }

    if (!opt_padding)
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0.0f, 0.0f));
    ImGui::Begin("DockSpace", nullptr, window_flags);
    if (!opt_padding)
        ImGui::PopStyleVar();

    if (opt_fullscreen)
        ImGui::PopStyleVar(2);

    // DockSpace
    ImGuiIO& io = ImGui::GetIO();
    if (io.ConfigFlags & ImGuiConfigFlags_DockingEnable) {
        ImGuiID dockspace_id = ImGui::GetID("CyxWizDockSpace");

        // After a fresh layout, bring the main tab of each area to the front
        // (otherwise the panel that opened last wins its slot). New dock tabs
        // select themselves in their first frames, and a dock node selects
        // only the tab focused while it updates, so this starts after a few
        // frames and focuses one window per frame, CyxWiz Studio last.
        if (front_tabs_countdown_ > 0) {
            static constexpr const char* kFrontTabs[] = {"Asset Browser", "Nodes", "Console", "Data Studio", gui::NodeEditor::kWindowId};
            constexpr int kCount = static_cast<int>(sizeof(kFrontTabs) / sizeof(kFrontTabs[0]));
            --front_tabs_countdown_;
            if (front_tabs_countdown_ < kCount) {
                const char* name = kFrontTabs[kCount - 1 - front_tabs_countdown_];
                if (ImGui::FindWindowByName(name)) ImGui::SetWindowFocus(name);
                // A file opened from the command line stays in front.
                if (front_tabs_countdown_ == 0 && script_editor_ && script_editor_->IsVisible() &&
                    script_editor_->HasOpenFiles() && ImGui::FindWindowByName(script_editor_->GetName()))
                    ImGui::SetWindowFocus(script_editor_->GetName());
            }
        }

        auto* saved = ImGui::DockBuilderGetNode(dockspace_id);
        const ImVec2 available = ImGui::GetContentRegionAvail();
        if (!requested_layout_ && saved &&
            (available.x < saved->Size.x || available.y < saved->Size.y ||
             (first_time_layout_ && saved->Size.x <= 0.0f)))
            FitRestoredStudio(saved, available);

        // Only explicit layout commands rebuild an existing arrangement.
        if (requested_layout_) {
            BuildInitialDockLayout();
            requested_layout_.reset();
            first_time_layout_ = false;
        }

        // Build the initial layout ONLY if no saved layout exists
        if (first_time_layout_) {
            // Check if dockspace node already exists (loaded from imgui.ini)
            ImGuiDockNode* node = ImGui::DockBuilderGetNode(dockspace_id);
            if (node == nullptr || !node->IsSplitNode()) {
                // No saved layout, build default
                BuildInitialDockLayout();
            }
            first_time_layout_ = false;
        }

        FitBrowserTabs(ImGui::DockBuilderGetNode(dockspace_id), available.x);
        ::gui::SetMainDockSpace(dockspace_id);
        ImGui::DockSpace(dockspace_id, ImVec2(0.0f, 0.0f), dockspace_flags);

        // Draw Unreal-style active tab indicators on all dock nodes
        ImGuiDockNode* root_node = ImGui::DockBuilderGetNode(dockspace_id);
        if (root_node) {
            DrawDockNodeActiveTabIndicator(root_node);
        }
    }

    ImGui::End();
}

void MainWindow::BuildInitialDockLayout() {
    ImGuiID dockspace_id = ImGui::GetID("CyxWizDockSpace");

    // Clear any existing layout
    ImGui::DockBuilderRemoveNode(dockspace_id);
    ImGui::DockBuilderAddNode(dockspace_id, ImGuiDockNodeFlags_DockSpace);
    const ImVec2 dock_size = ImGui::GetContentRegionAvail();
    ImGui::DockBuilderSetNodeSize(dockspace_id, dock_size);
    const bool split = cyxwiz::menu::SplitStudio(
        requested_layout_.value_or(cyxwiz::menu::StudioLayout::Automatic), dock_size.x);

    ImGuiID dock_id_left = 0;
    ImGuiID dock_id_right = 0;
    ImGuiID dock_id_center = dockspace_id;
    ImGuiID dock_id_center_left = 0;
    ImGuiID dock_id_center_right = 0;
    ImGuiID dock_id_bottom = 0;
    ImGuiID dock_id_bottom_left = 0;
    ImGuiID dock_id_bottom_right = 0;

    // Leave enough width for node names and properties without crowding the canvas.
    dock_id_left = ImGui::DockBuilderSplitNode(dock_id_center, ImGuiDir_Left, 0.18f, nullptr, &dock_id_center);

    // Split right side for Properties (20% width)
    dock_id_right = ImGui::DockBuilderSplitNode(dock_id_center, ImGuiDir_Right, 0.25f, nullptr, &dock_id_center);

    // Preserve terminal height using the actual dock area below navigation.
    const float layout_height = std::max(1.0f, dock_size.y);
    const float bottom_ratio = std::clamp(390.0f / layout_height, 0.42f, 0.6f);
    dock_id_bottom = ImGui::DockBuilderSplitNode(dock_id_center, ImGuiDir_Down, bottom_ratio, nullptr, &dock_id_center);

    if (split) {
        dock_id_center_right = ImGui::DockBuilderSplitNode(dock_id_center, ImGuiDir_Right, 0.32f, nullptr,
                                                            &dock_id_center_left);
    } else {
        dock_id_center_left = dock_id_center_right = dock_id_center;
    }

    // Split bottom section horizontally: left (Console) and right (Inspector)
    dock_id_bottom_right = ImGui::DockBuilderSplitNode(dock_id_bottom, ImGuiDir_Right, 0.25f, nullptr, &dock_id_bottom_left);


    // Dock windows to their designated areas
    // Window names must EXACTLY match the names in ImGui::Begin() calls in each panel
    ImGui::DockBuilderDockWindow("Graph outline", dock_id_left);
    ImGui::DockBuilderDockWindow("Asset Browser", dock_id_left);
    ImGui::DockBuilderDockWindow(gui::NodeEditor::kWindowId, dock_id_center_left);
    ImGui::DockBuilderDockWindow(cyxwiz::LanguageModelGenerationPanel::kWindowId, dock_id_center_left);
    ImGui::DockBuilderDockWindow("Script Editor", dock_id_center_left); // Tabbed with CyxWiz Studio
    ImGui::DockBuilderDockWindow("Data Studio", dock_id_center_right);
    ImGui::DockBuilderDockWindow("Properties", dock_id_right);
    ImGui::DockBuilderDockWindow("Language training###LanguageTraining", dock_id_bottom_left);
    ImGui::DockBuilderDockWindow("Console", dock_id_bottom_left);
    ImGui::DockBuilderDockWindow("Training Dashboard", dock_id_bottom_right);
    // A tab beside the Console (a split below it left the terminals too
    // short to show their output; TOFIX129 A4).
    ImGui::DockBuilderDockWindow("Viewport", dock_id_bottom_left);

    // Every other sidebar panel gets a home too, as a tab beside the panel
    // it belongs with, instead of opening as a small floating window
    // (TOFIX129 0.6). Names are the window ids the panels pass to Begin.
    const ImGuiID dock_id_right_bottom =
        ImGui::DockBuilderSplitNode(dock_id_right, ImGuiDir_Down, 0.45f, nullptr, &dock_id_right);
    for (const char* name : {"Nodes", "Pattern Browser"}) ImGui::DockBuilderDockWindow(name, dock_id_left);
    ImGui::DockBuilderDockWindow("Info", dock_id_right_bottom);
    for (const char* name : {"Table Viewer", "Annotation Editor", "###Visualizer", "Query Console",
                             "Plot Output", "###CloudBrowser", "###DatasetManager", "Plugin Manager"})
        ImGui::DockBuilderDockWindow(name, dock_id_center_right);
    for (const char* name : {"###VariableExplorer", "Background Tasks", "Job Status & Orchestration",
                             "P2P Training Progress"})
        ImGui::DockBuilderDockWindow(name, dock_id_bottom_left);
    ImGui::DockBuilderDockWindow("###StudioDebuggerPanel", dock_id_bottom_right);
    ImGui::DockBuilderDockWindow("Simulation Monitor", dock_id_bottom_right);

    // Finish the docking layout
    ImGui::DockBuilderFinish(dockspace_id);
    front_tabs_countdown_ = 8;

    spdlog::info("Built Studio layout with Data Studio {}", split ? "alongside" : "tabbed");
}

void MainWindow::RegisterPanelsWithSidebar() {
    DockStyle& dock_style = GetDockStyle();

    // Clear any existing registrations
    dock_style.ClearPanels();

    // Sidebar and View > Panels share this list: grouped by area, one icon
    // per panel (TOFIX129). Order here is the order on screen.
    auto add = [&dock_style](const char* name, const char* icon, auto& panel, const char* group,
                             const char* shortcut = "") {
        if (panel) dock_style.RegisterPanel(name, icon, panel->GetVisiblePtr(), nullptr, group, shortcut);
    };

    // Workspace
    add("CyxWiz Studio", ICON_FA_DIAGRAM_PROJECT, node_editor_, "Workspace");
    add("Properties", ICON_FA_SLIDERS, properties_, "Workspace");
    add("Nodes", ICON_FA_CUBES, node_browser_panel_, "Workspace");
    add("Node Info", ICON_FA_CIRCLE_INFO, node_info_panel_, "Workspace");
    add("Patterns", ICON_FA_LAYER_GROUP, pattern_browser_, "Workspace",
        cyxwiz::menu::ShortcutFor("view.patterns", cyxwiz::menu::Context::Any).c_str());
    add("Asset Browser", ICON_FA_IMAGES, asset_browser_, "Workspace");
    add("Script Editor", ICON_FA_CODE, script_editor_, "Workspace");
    add("Console", ICON_FA_TERMINAL, console_, "Workspace");
    add("Viewport", ICON_FA_CUBE, viewport_, "Workspace");
    add("Simulation Monitor", ICON_FA_WAVE_SQUARE, simulation_monitor_panel_, "Workspace");

    // Data
    add("Data Studio", ICON_FA_WAND_MAGIC_SPARKLES, data_studio_panel_, "Data");
    add("Table Viewer", ICON_FA_TABLE, table_viewer_, "Data");
    add("Annotation Editor", ICON_FA_DRAW_POLYGON, annotation_editor_panel_, "Data");
    add("Query Console", ICON_FA_MAGNIFYING_GLASS_CHART, query_console_, "Data");
    add("Variable Explorer", ICON_FA_LIST_UL, variable_explorer_, "Data");
    add("Plot Output", ICON_FA_CHART_AREA, plot_output_panel_, "Data");

    // Training
    add("Training", ICON_FA_CHART_LINE, training_plot_panel_, "Training");
    add("Studio Debugger", ICON_FA_BUG, studio_debugger_panel_, "Training");
    // Its window belongs to the Studio (it plays a policy trained there). Not remembered between
    // sessions: no policy plays at launch, so it would open empty
    if (node_editor_)
        dock_style.RegisterPanel("Policy Playback", ICON_FA_PLAY, node_editor_->GetPolicyPlaybackVisiblePtr(), nullptr,
                                 "Training", "", false);
    add("Background Tasks", ICON_FA_HOURGLASS_HALF, task_progress_panel_, "Training");

    // Network
    add("Jobs", ICON_FA_LIST_CHECK, job_status_panel_, "Network");
    add("P2P Training", ICON_FA_NETWORK_WIRED, p2p_training_panel_, "Network");
    add("Cloud Browser", ICON_FA_CLOUD, cloud_browser_panel_, "Network");
    add("Cloud Manager", ICON_FA_CLOUD_ARROW_UP, cloud_dataset_manager_panel_, "Network");

    // Extensions
    add("Plugin Manager", ICON_FA_PLUG, plugin_manager_panel_, "Extensions");

    // Command Palette: an action, pinned at the bottom of the sidebar
    if (toolbar_) {
        dock_style.RegisterPanel("Command Palette", ICON_FA_MAGNIFYING_GLASS, nullptr,
                                 [this]() { toolbar_->OpenCommandPalette(); }, "",
                                 cyxwiz::menu::ShortcutFor("view.command_palette", cyxwiz::menu::Context::Any));
    }

    spdlog::debug("Registered {} panels with sidebar", dock_style.GetPanels().size());
}

void MainWindow::SetDefaultPanelVisibility(bool force) {
    // Only set defaults on first launch (no imgui.ini exists), or on
    // View > Layout > Reset to Default.
    if (!first_time_layout_ && !force) {
        return;
    }

    spdlog::debug("Setting default panel visibility (first launch)");

    // === CORE PANELS ===
    // Original panels (node_editor_, console_, properties_, viewport_) don't have SetVisible
    // They use ImGui window visibility directly. We leave them alone.
    // New-style panels that should be visible:
    if (asset_browser_) asset_browser_->SetVisible(true);
    if (studio_debugger_panel_) studio_debugger_panel_->SetVisible(false);

    // === HIDE ALL OTHER PANELS ===
    // Users can enable these via View menu when needed

    // Main panels - hide by default
    if (training_plot_panel_) training_plot_panel_->SetVisible(false);
    if (script_editor_) script_editor_->SetVisible(false);
    if (table_viewer_) table_viewer_->SetVisible(false);
    if (job_status_panel_) job_status_panel_->SetVisible(false);
    if (p2p_training_panel_) p2p_training_panel_->SetVisible(false);
    if (task_progress_panel_) task_progress_panel_->SetVisible(false);
    if (pattern_browser_) pattern_browser_->SetVisible(false);
    if (query_console_) query_console_->SetVisible(false);
    if (python_node_maker_) python_node_maker_->SetVisible(false);
    if (theme_editor_) theme_editor_->SetVisible(false);
    if (monitor_panel_) monitor_panel_->SetVisible(false);
    if (variable_explorer_) variable_explorer_->SetVisible(false);
    if (plot_output_panel_) plot_output_panel_->SetVisible(false);

    // Model Analysis panels (Phase 2)
    if (model_panel_) model_panel_->SetVisible(false);

    // Statistics panels (Phase 4)

    // Advanced Tools panels (Phase 5)
    if (feature_importance_panel_) feature_importance_panel_->SetVisible(false);
    if (nas_panel_) nas_panel_->SetVisible(false);

    // Clustering panels (Phase 6A)

    if (linear_algebra_panel_) linear_algebra_panel_->SetVisible(false);

    // Optimization & Calculus panels (Phase 9)
    if (optimization_panel_) optimization_panel_->SetVisible(false);

    // Text: Language Model Generation
    if (language_model_generation_panel_) language_model_generation_panel_->SetVisible(false);
    if (speak_panel_) speak_panel_->SetVisible(false);
    if (clean_panel_) clean_panel_->SetVisible(false);
    if (compare_panel_) compare_panel_->SetVisible(false);

    // Tools > Utilities (TOFIX129 D12)
    if (utilities_panel_) utilities_panel_->SetVisible(false);
    
    // Cloud panels (hidden by default - access via sidebar/view menu)
    if (cloud_browser_panel_) cloud_browser_panel_->SetVisible(false);
    if (cloud_dataset_manager_panel_) cloud_dataset_manager_panel_->SetVisible(false);

    // Plugin Manager (hidden by default)
    if (plugin_manager_panel_) plugin_manager_panel_->SetVisible(false);

    spdlog::debug("Default panel visibility set - showing only core panels");
}

std::string MainWindow::StartDataInputLoads(const std::vector<MLNode>& nodes, const std::vector<NodeLink>& links,
                                            const std::vector<int>& readers) {
    if (!data_input_loads_.empty()) return data_input_loads_names_;
    if (!node_editor_) return {};
    const auto ids = cyxwiz::CollectDataInputsToLoad(
        nodes, links, [](const std::string& name) { return cyxwiz::loaders::GetByRegisteredDataset(name) != nullptr; },
        readers);
    std::string names;
    for (const int id : ids) {
        MLNode* node = node_editor_->GetNodeForConfiguration(id);
        // Compile says of the old form that the user applies it first.
        if (!node || cyxwiz::audio_input_view::IsPairedSpeech(node->parameters)) continue;
        std::unique_ptr<DataInputDialog> dialog;
        const auto apply = [&] {
            dialog = std::make_unique<DataInputDialog>(node);
            dialog->SetNodeEditor(node_editor_.get());
            dialog->Apply();
        };
        if (studio_debugger_panel_) studio_debugger_panel_->TrackInputLoad(apply);
        else apply();
        spdlog::info("Loading '{}' first (its data is not loaded in this session)", node->name);
        names += (names.empty() ? "" : ", ") + node->name;
        data_input_loads_.push_back({id, node->name, std::move(dialog)});
    }
    if (data_input_loads_.empty()) return {};
    data_input_loads_project_ = cyxwiz::ProjectManager::Instance().GetProjectRoot();
    data_input_loads_graph_ = node_editor_->GraphGeneration();
    data_input_loads_names_ = names;
    return names;
}

// Runs the graph's data steps through the Training Dataset input's feeder on
// the canvas executor (one run, one cache, the canvas shows it); training
// starts when it ends (PollTrainingPipelineRun).
bool MainWindow::StartTrainingPipelineRun(const std::vector<MLNode>& nodes, const std::vector<NodeLink>& links) {
    if (!node_editor_) return false;
    if (node_editor_->IsDataPipelineRunning()) {
        spdlog::warn("Train: the data pipeline is running; train when it ends");
        return false;
    }
    const int feeder = cyxwiz::TrainingInputFeeder(nodes, links);
    if (feeder < 0 || !node_editor_->ExecuteDataPipelineThrough(feeder, /*with_checks=*/false)) return false;
    training_pipeline_run_ = TrainingPipelineRun{node_editor_->GetDataPipelineTask(), feeder,
                                                 cyxwiz::ProjectManager::Instance().GetProjectRoot()};
    spdlog::info("Train: running the data steps before the Data Split first; training starts when they end");
    if (training_plot_panel_ && LaunchShowsOnDashboard()) {
        training_plot_panel_->SetPreparationState(true, "Running the data steps before training...", 0.01f);
        training_plot_panel_->SetVisible(true);
    }
    return true;
}

// The run Train started: when it ends, train on its result, or say why not.
void MainWindow::PollTrainingPipelineRun() {
    if (!training_pipeline_run_) return;
    const auto abandon = [this](const std::string& reason) {
        training_pipeline_run_.reset();
        if (training_plot_panel_ && training_plot_panel_->IsPreparing())
            training_plot_panel_->SetPreparationFailed(reason);
        EndTrainLaunch(reason);
    };
    if (!node_editor_) {
        abandon("Not started: the canvas closed while the data steps ran.");
        return;
    }
    const auto& task = training_pipeline_run_->task;
    const auto state = task ? task->GetState() : cyxwiz::TaskState::Failed;
    if (state == cyxwiz::TaskState::Pending || state == cyxwiz::TaskState::Running) return;
    const auto run = std::move(*training_pipeline_run_);
    training_pipeline_run_.reset();
    if (cyxwiz::ProjectManager::Instance().GetProjectRoot() != run.project) {
        spdlog::info("Train: the project changed while the data steps ran; not training");
        abandon("Not started: the project changed while the data steps ran.");
        return;
    }
    // LastRunResult belongs to the current canvas run. A replacement may
    // reuse the same feeder ID, even in the same project.
    if (!run.task || run.task != node_editor_->GetDataPipelineTask()) {
        abandon("Not started: the data pipeline changed while the data steps ran.");
        return;
    }
    std::optional<std::string> result;
    if (state == cyxwiz::TaskState::Completed) {
        if (cyxwiz::TrainingInputFeeder(node_editor_->GetNodes(), node_editor_->GetLinks()) != run.feeder ||
            node_editor_->NodeRunOutOfDate(run.feeder)) {
            abandon("Not started: the training input changed while the data steps ran. Run Train again.");
            return;
        }
        result = node_editor_->LastRunResult(run.feeder);
    }
    if (!result) {
        std::string why = run.task->GetErrorMessage();
        if (why.empty()) why = state == cyxwiz::TaskState::Cancelled ? "the run was cancelled" : "the run left no table";
        spdlog::error("Train: the data steps before the Data Split failed: {}", why);
        compile_result_success_ = false;
        compile_result_issues_.clear();
        compile_result_issues_.push_back({cyxwiz::IssueLevel::Error, run.feeder, "",
                                          "The data steps before the Data Split failed: " + why,
                                          cyxwiz::errors::Training::InvalidTrainingSetup});
        ShowCompileReport(cyxwiz::compile_report::Mode::TrainBlocked, "the data steps failed");
        // Only a dashboard this launch put in its preparation state.
        if (training_plot_panel_ && training_plot_panel_->IsPreparing())
            training_plot_panel_->SetPreparationFailed("The data steps failed: " + why);
        EndTrainLaunch("Not started: the data steps before the Data Split failed.");
        return;
    }
    spdlog::info("Train: the data steps ended; training reads '{}'", *result);
    // A refusal before compilation finishes must not leave this table for a later Train.
    StartTrainingFromGraph(node_editor_->GetNodes(), node_editor_->GetLinks(), std::move(*result));
}

// The loads Train or a Studio Debugger run started: when all have ended,
// start what waited for them, or say which data could not be loaded and why.
void MainWindow::PollDataInputLoads() {
    if (data_input_loads_.empty()) return;
    bool busy = false;
    for (auto& load : data_input_loads_) {
        load.dialog->RebindNode(node_editor_ ? node_editor_->GetNodeForConfiguration(load.node_id) : nullptr);
        if (studio_debugger_panel_) studio_debugger_panel_->TrackInputLoad([&] { load.dialog->PollLoad(); });
        else load.dialog->PollLoad();
        busy = busy || load.dialog->IsBusy();
    }
    if (busy) return;
    std::vector<cyxwiz::ValidationIssue> failures;
    std::string failed_names, load_reasons;
    for (const auto& load : data_input_loads_) {
        const MLNode* node = node_editor_ ? node_editor_->GetNodeForConfiguration(load.node_id) : nullptr;
        const auto name = node ? node->parameters.find("dataset_name") : std::map<std::string, std::string>::const_iterator{};
        if (node && name != node->parameters.end() && cyxwiz::loaders::GetByRegisteredDataset(name->second)) continue;
        const std::string why = load.dialog->LoadMessage().empty() ? "the node was removed" : load.dialog->LoadMessage();
        failures.push_back({cyxwiz::IssueLevel::Error, load.node_id, load.node_name,
                            "Could not load the data: " + why, ""});
        failed_names += (failed_names.empty() ? "" : ", ") + load.node_name;
        load_reasons += (load_reasons.empty() ? "" : "; ") + load.node_name + " (" + why + ")";
    }
    data_input_loads_.clear();
    data_input_loads_names_.clear();
    if (std::exchange(data_items_after_loads_, false) && studio_debugger_panel_) {
        // The catalog pumps changes on a timer. Invalidate before this frame's
        // UpdateLiveCompile so waiting views cannot take the pre-load schema.
        if (failures.empty() && live_compile_) live_compile_->Invalidate();
        studio_debugger_panel_->DataLoadsEnded(failed_names);
    }
    const bool train = std::exchange(train_after_loads_, false);
    const auto debug_run = std::exchange(debug_run_after_loads_, std::nullopt);
    const auto debugger_not_started = [&](const std::string& why) {
        if (debug_run && studio_debugger_panel_) studio_debugger_panel_->SetRunStatusMessage("Not started: " + why);
    };
    // Another graph can have nodes of the same ids: what was asked for is not on the canvas any more.
    const bool other_project = cyxwiz::ProjectManager::Instance().GetProjectRoot() != data_input_loads_project_;
    if (!node_editor_ || other_project || node_editor_->GraphGeneration() != data_input_loads_graph_) {
        const std::string changed = std::string(other_project ? "the project changed" : "another graph was opened") +
                                    " while its data loaded.";
        spdlog::info("Not started: {}", changed);
        if (train) {
            const std::string reason = "Not started: " + changed;
            if (training_plot_panel_ && training_plot_panel_->IsPreparing())
                training_plot_panel_->SetPreparationFailed(reason);
            EndTrainLaunch(reason);
        }
        debugger_not_started(changed);
        return;
    }
    const auto nodes = node_editor_->GetNodes();
    const auto links = node_editor_->GetLinks();
    if (!failures.empty()) {
        spdlog::error("Could not load {}", failed_names);
        // A cross-validation that trains nothing is never compiled: its view
        // says why the data did not load, with no compile report.
        if (train && marked_launch_ && marked_launch_->without_training) {
            EndTrainLaunch("Not started: could not load " + load_reasons + ".");
            debugger_not_started("could not load " + load_reasons + ".");
            return;
        }
        BuildCompileResult(nodes, links);
        // The load's reason replaces the compiler's "open the node and click
        // Apply" for those nodes: Apply would fail the same way.
        std::erase_if(compile_result_issues_, [&](const cyxwiz::ValidationIssue& issue) {
            return issue.error_code == cyxwiz::errors::Compiler::DataNotLoaded &&
                   std::any_of(failures.begin(), failures.end(),
                               [&](const cyxwiz::ValidationIssue& failure) { return failure.node_id == issue.node_id; });
        });
        compile_result_issues_.insert(compile_result_issues_.begin(), failures.begin(), failures.end());
        compile_result_success_ = false;
        ShowCompileReport(train ? cyxwiz::compile_report::Mode::TrainBlocked : cyxwiz::compile_report::Mode::DebugBlocked,
                          "the data could not be loaded");
        if (train) {
            // Only a dashboard this launch put in its preparation state (a
            // cross-validation that trains nothing leaves it alone).
            if (training_plot_panel_ && training_plot_panel_->IsPreparing())
                training_plot_panel_->SetPreparationFailed("Could not load " + failed_names);
            EndTrainLaunch("Not started: could not load " + failed_names + " (the compile report says why).");
        }
        debugger_not_started("could not load " + failed_names + " (the compile report says why).");
        return;
    }
    if (train) {
        // Both asked while the data loaded: one model on the device at a time.
        debugger_not_started("training started on this data; run again when it ends.");
        StartTrainingFromGraph(nodes, links);
    } else if (debug_run && studio_debugger_panel_) {
        studio_debugger_panel_->StartRun(debug_run->mode, debug_run->sample_index, debug_run->explain_node_id,
                                         debug_run->smoke_target, debug_run->check_pipeline);
    }
}

void MainWindow::StartFoldsFromGraph(std::shared_ptr<cyxwiz::FoldsView> view, const cyxwiz::CrossValidationSettings& settings) {
    if (!node_editor_ || !view) return;
    const auto stop_view = [view](const std::string& why) {
        cyxwiz::CrossValidationOutcome stopped;
        stopped.error = why;
        view->Finished(std::move(stopped));
    };
    if (const std::string why = LaunchBlocker(); !why.empty()) {
        stop_view(why);
        return;
    }
    const auto node = FindFoldsNode(view->IsLearningCurve());
    const std::string results_table = node ? node->results_table
                                           : cyxwiz::TrainingEvaluationOperator::DefaultResultsTable(view->IsLearningCurve());
    const cyxwiz::CrossValidationGraph graph = FoldsGraphOf(node_editor_->GetNodes(), node_editor_->GetLinks());
    const FoldsLaunch launch{view, settings, results_table, graph};
    marked_launch_ = MarkedLaunch{view->IsLearningCurve() ? "Learning curve" : "Cross-validation",
                                  [this, launch](const std::vector<MLNode>& nodes, const std::vector<NodeLink>& links) {
                                      return MakeFoldsDispatch(launch.Of(nodes, links));
                                  },
                                  stop_view};
    // A graph that trains nothing and whose Data Split's rows come through a
    // model step: after the data loads, its folds run the data steps alone,
    // with no compile gate (TOFIX272 272.3).
    if (cyxwiz::FittedModelStepOf(graph.nodes, graph.links))
        marked_launch_->without_training = [this, launch](const std::vector<MLNode>& nodes,
                                                          const std::vector<NodeLink>& links) {
            const FoldsLaunch loaded = launch.Of(nodes, links);
            // The graph the run fits, for Train on all rows' "the graph changed".
            if (node_editor_) loaded.view->RunFingerprint(FoldsFingerprintOf(nodes, links));
            StartFoldsTask(loaded, [loaded](const cyxwiz::CrossValidationCallbacks& callbacks) {
                return cyxwiz::RunFittedModelCrossValidation(loaded.graph, loaded.settings, callbacks);
            });
        };
    view->Started();
    StartTrainingFromGraph(graph.nodes, graph.links);
}

std::optional<MainWindow::FoldsNode> MainWindow::FindFoldsNode(bool learning_curve) const {
    if (!node_editor_) return std::nullopt;
    const NodeType type = learning_curve ? NodeType::LearningCurvesNode : NodeType::CrossValidationNode;
    for (const auto& n : node_editor_->GetNodes()) {
        if (n.type != type) continue;
        FoldsNode found;
        found.id = n.id;
        found.name = n.name;
        cyxwiz::TrainingEvaluationOperator::SettingsFromParameters(learning_curve, n.parameters, found.settings, found.results_table,
                                                                  found.error);
        return found;
    }
    return std::nullopt;
}

std::string MainWindow::AddFoldsNode(bool learning_curve, const cyxwiz::CrossValidationSettings& settings) {
    if (!node_editor_) return "No graph is open.";
    const auto& nodes = node_editor_->GetNodes();
    const auto& links = node_editor_->GetLinks();
    // After the Data Input the training rows come from, as the folds read it
    // (a Test input on the Data Split is not it); a graph with no training
    // rows yet: after its only Data Input.
    const char* const several =
        "The graph has several Data Inputs: add the node from the palette after the one it trains from.";
    const MLNode* input = nullptr;
    if (std::string error; !cyxwiz::OneTrainingSource(nodes, links, cyxwiz::TrainingInputFeeder(nodes, links), input, error))
        return several;
    if (!input) {
        for (const auto& n : nodes) {
            if (n.type != NodeType::DataInput) continue;
            if (input) return several;
            input = &n;
        }
    }
    if (!input) return "The graph has no Data Input to put it after.";
    const char* name = learning_curve ? "Learning Curves" : "Cross-Validation";
    const std::string after = input->name;  // the request may move the nodes
    node_editor_->RequestStepAfter(input->id, learning_curve ? NodeType::LearningCurvesNode : NodeType::CrossValidationNode, name,
                                   cyxwiz::TrainingEvaluationOperator::ParametersFromSettings(
                                       learning_curve, settings, cyxwiz::TrainingEvaluationOperator::DefaultResultsTable(learning_curve)));
    return std::string("Added a ") + name + " node after \"" + after +
           "\": the graph keeps these settings, and Run uses them from now on.";
}

cyxwiz::folds_view::GraphTarget MainWindow::FoldsGraphTarget() {
    if (!node_editor_) return {};
    const auto& nodes = node_editor_->GetNodes();
    cyxwiz::folds_view::GraphTarget target = cyxwiz::folds_view::GraphTargetOf(nodes, node_editor_->GetLinks());
    // Time to event reads the table's events and strata; a step that fits
    // classes, the column whose shares its folds keep.
    const bool fitted_classes = target.fitted && target.kind == cyxwiz::CrossValidationTarget::Classes;
    if (target.kind != cyxwiz::CrossValidationTarget::TimeToEvent && !fitted_classes) return target;
    // The table of the Data Input the training rows come from (a Test input
    // on the Data Split is not it), as the folds read it, when it is in
    // memory, and its event column (the Data Split's wins, as at compile).
    const auto& links = node_editor_->GetLinks();
    const MLNode* input = nullptr;
    const int feeder = cyxwiz::TrainingInputFeeder(nodes, links);
    if (std::string error; !cyxwiz::OneTrainingSource(nodes, links, feeder, input, error) || !input) return target;
    const MLNode* split = nullptr;
    for (const auto& n : nodes)
        if (n.type == NodeType::DataSplit && !split) split = &n;
    const auto param = [](const MLNode& n, const char* key) {
        const auto it = n.parameters.find(key);
        return it == n.parameters.end() ? std::string() : it->second;
    };
    // A fitted-model graph's: its model step's.
    const std::string event_column =
        target.fitted ? target.fitted->event_column : cyxwiz::training_input::EventColumnOf(*input, split);
    std::string dataset_name = param(*input, "dataset_name");
    if (dataset_name.empty()) dataset_name = param(*input, "dataset");
    const auto dataset = dataset_name.empty() ? nullptr : cyxwiz::DataRegistry::Instance().GetArrowDataset(dataset_name);
    const auto table = dataset ? dataset->GetArrowTable() : nullptr;
    if (fitted_classes) {
        if (table) target.fold_events_column = cyxwiz::FittedFoldSharesColumn(*table, *target.fitted, *input);
        return target;
    }
    if (event_column.empty()) return target;
    // The strata choices. The folds read the strata from the table the data
    // steps give, so that table's columns while its last run stands: the
    // feeder finished in the last run asked, and it, the steps before it and
    // the Data Splits are as that run was asked with (what Train asks before
    // it takes the steps' table; the run cache cannot say, a Cox Model saves
    // its model on every run and so always runs). A fitted model's own risk
    // is no stratum.
    const auto& ran = node_editor_->GetNodeRunFacts();
    const auto made = ran.find(feeder);
    const bool steps_stand = feeder != input->id && made != ran.end() && made->second.error.empty() &&
                             !node_editor_->NodeRunOutOfDate(feeder);
    const std::vector<std::string> prepared =
        steps_stand ? node_editor_->OutputColumns(feeder) : std::vector<std::string>{};
    std::vector<std::string> not_strata = {target.fitted ? target.fitted->time_column : param(*input, "label_column"),
                                           event_column, cyxwiz::kSplitPartitionColumn};
    if (target.fitted) not_strata.push_back(target.fitted->risk_column);
    if (!table) {
        // A canvas run reads the Data Input's file itself; the Data Input's
        // own table is in memory only once it was loaded. Until then the
        // steps' columns alone.
        target.columns = cyxwiz::folds_view::StrataChoices({}, prepared, not_strata);
        return target;
    }
    if (target.fitted) target.fold_events_column = cyxwiz::FittedFoldSharesColumn(*table, *target.fitted, *input);
    if (folds_event_count_.dataset != dataset_name || folds_event_count_.table.lock() != table ||
        folds_event_count_.event_column != event_column) {
        folds_event_count_ = {dataset_name, table, event_column, -1, {}};
        for (const auto& field : table->schema()->fields()) folds_event_count_.columns.push_back(field->name());
        if (const auto events = cyxwiz::EventsOfColumn(table, event_column); events.ok())
            folds_event_count_.events = std::count(events->begin(), events->end(), char{1});
    }
    target.columns = cyxwiz::folds_view::StrataChoices(folds_event_count_.columns, prepared, not_strata);
    // The folds use the rows the split does not keep for its test.
    if (folds_event_count_.events >= 0)
        target.events = static_cast<int64_t>(static_cast<double>(folds_event_count_.events) * (1.0 - target.split_test));
    return target;
}

void MainWindow::EndTrainLaunch(const std::string& why) {
    pending_resume_from_.clear();
    if (!marked_launch_) return;
    const auto not_started = std::move(marked_launch_->not_started);
    marked_launch_.reset();
    if (not_started) not_started(why);
}

std::string MainWindow::StartLearningRateRangeTest(const cyxwiz::LearningRateRangeSettings& settings) {
    if (!node_editor_) return "No graph is open.";
    if (const std::string blocked = LaunchBlocker(); !blocked.empty()) return blocked + ".";
    // The graph's own training path with the rate rising every step; one
    // epoch at least per step, the test ends itself.
    auto engine = MakeEngineGraphTrainingDispatch(cyxwiz::DataRegistry::Instance(), cyxwiz::TrainingManager::Instance());
    ::gui::GraphTrainingDispatch dispatch =
        [engine = std::move(engine), settings](cyxwiz::TrainingConfiguration config, int, int batch_size,
                                               std::weak_ptr<cyxwiz::TrainingPlotPanel>, std::function<void(bool)> done) {
            config.learning_rate_range = settings;
            config.learning_rate_range.enabled = true;
            return engine(std::move(config), std::max(1, settings.steps), batch_size, {}, std::move(done));
        };
    const auto dispatch_for = [dispatch = std::move(dispatch)](const auto&, const auto&) { return dispatch; };
    marked_launch_ = MarkedLaunch{"Learning rate range test", dispatch_for, [this](const std::string& why) {
                                      if (model_panel_) model_panel_->RangeLaunchEnded(why);
                                  }};
    StartTrainingFromGraph(node_editor_->GetNodes(), node_editor_->GetLinks());
    return "";
}

std::string MainWindow::LaunchBlocker(SearchRunner starting) const {
    if (!node_editor_) return "No graph is open";
    if (folds_task_) return "A cross-validation or learning curve is running";
    if (all_rows_task_)
        return all_rows_fitting_ ? "A fit on all rows is running" : "The data for training on all rows is being prepared";
    if (marked_launch_ && marked_launch_->all_rows)
        return marked_launch_->without_training ? "A fit on all rows is being prepared"
                                                : "Training on all rows is being prepared";
    if (marked_launch_) return "A cross-validation, learning curve or search is being prepared";
    if (starting != SearchRunner::Parameters && hyperparam_search_panel_ && hyperparam_search_panel_->IsSearching())
        return "A hyperparameter search is running";
    if (starting != SearchRunner::Architecture && nas_panel_ && nas_panel_->IsTraining())
        return "Architecture search versions are training";
    if (cyxwiz::TrainingManager::Instance().IsTrainingActive()) return "Train is running; run this when it has finished";
    // Train's own launch counts while its data loads or its data steps run:
    // a run started now would take that wait for its own.
    if (train_after_loads_ || training_pipeline_run_ || HasActiveGraphTrainingPreparation())
        return "A training is being prepared";
    if (test_preparation_task_ || cyxwiz::TestManager::Instance().IsTestingActive()) return "A test is running";
    return "";
}

std::string MainWindow::OpenGraphIdentity() const {
    return cyxwiz::folds_view::GraphIdentity(cyxwiz::ProjectManager::Instance().GetProjectRoot(),
                                             node_editor_ ? node_editor_->GraphGeneration() : 0);
}

void MainWindow::ReleaseOtherGraphsFoldsTables() {
    if (folds_results_tables_.empty()) return;
    const std::string open = OpenGraphIdentity();
    // The model in use may have trained on all rows of another graph: Run
    // Test still reads its table.
    const std::string in_use = cyxwiz::TrainingManager::Instance().GetActiveModelInfo().effective_dataset_name;
    auto& registry = cyxwiz::DataRegistry::Instance();
    std::erase_if(folds_results_tables_, [&](const FoldsResultsTable& kept) {
        if (kept.graph == open || kept.name == in_use) return false;
        const auto table = kept.table.lock();
        const auto registered = registry.GetArrowDataset(kept.name);
        if (table && registered && registered->GetArrowTable() == table) {
            registry.UnregisterTabularDataset(kept.name);
            spdlog::info("Released '{}': a table a cross-validation made for a graph no longer open", kept.name);
        }
        return true;
    });
}

// The last step of a marked launch: the prepared table to the runner, on a
// task that reports into the view.
::gui::GraphTrainingDispatch MainWindow::MakeFoldsDispatch(const FoldsLaunch& launch) {
    return [this, launch](cyxwiz::TrainingConfiguration config, int epochs, int batch_size,
                          std::weak_ptr<cyxwiz::TrainingPlotPanel>, std::function<void(bool)>) -> bool {
        if (cyxwiz::TrainingManager::Instance().IsTrainingActive())
            throw std::runtime_error("Train is running; run this again when it has finished.");
        // The launcher wrote the prepared table and its label into the configuration.
        const std::string dataset_name = config.dataset_name;
        const std::string label_column = config.dataset_roles.train.label_column;
        const auto dataset = cyxwiz::DataRegistry::Instance().GetArrowDataset(dataset_name);
        // One whose Data Loader has pins of its own is refused by the runner.
        if (!dataset && !config.HasFields())
            throw std::runtime_error("Cross-validation reads the prepared table from memory, and '" + dataset_name +
                                     "' is kept on disk. Raise Data budget (MB) in Preferences > General, or use "
                                     "fewer rows.");
        // The graph the folds train, after its loads: Train on all rows waits
        // for a run again once the canvas differs from it.
        launch.view->RunFingerprint(config.graph_fingerprint);
        StartFoldsTask(launch, [config, dataset, label_column, epochs, batch_size, launch](
                                   const cyxwiz::CrossValidationCallbacks& callbacks) {
            return cyxwiz::RunCrossValidation(config, dataset, label_column, epochs, batch_size, launch.settings, callbacks,
                                              &launch.graph);
        });
        return true;
    };
}

void MainWindow::StartFoldsTask(const FoldsLaunch& launch, FoldsRun run) {
    const std::weak_ptr<int> lifetime = test_callback_lifetime_;
    const std::shared_ptr<cyxwiz::FoldsView> view = launch.view;
    const std::string results_table = launch.results_table;
    const std::string name = launch.settings.train_shares.empty() ? "Cross-validation" : "Learning curve";
    const std::string run_graph = OpenGraphIdentity();
    folds_task_ = cyxwiz::AsyncTaskManager::Instance().RunAsync(
        name,
        [this, lifetime, view, run = std::move(run), name, results_table, run_graph](cyxwiz::LambdaTask& task) {
            cyxwiz::CrossValidationCallbacks callbacks;
            callbacks.should_cancel = [&task] { return task.ShouldStop(); };
            callbacks.on_progress = [&task, view, name](const cyxwiz::CrossValidationProgress& p) {
                view->Progress(p);
                const float done = (static_cast<float>(p.run - 1) +
                                    (p.epochs > 0 ? static_cast<float>(p.epoch) / static_cast<float>(p.epochs) : 0.0f)) /
                                   static_cast<float>(std::max(1, p.runs));
                task.ReportProgress(done, name + ": " +
                                              (p.repeats > 1 ? "repeat " + std::to_string(p.repeat) + " of " +
                                                                   std::to_string(p.repeats) + ", "
                                                             : std::string()) +
                                              "fold " + std::to_string(p.fold) + " of " + std::to_string(p.folds));
            };
            callbacks.on_run = [view](const cyxwiz::CrossValidationRun& done) { view->FoldDone(done); };
            // The runner reports every failure in its outcome; the view hears
            // how the run ended in every case, so it never stays "running"
            // after a failed task.
            cyxwiz::CrossValidationOutcome outcome = run(callbacks);
            // The run's table, for the node's second pin and any reader (as test_predictions is).
            if (outcome.ok) {
                if (auto table = cyxwiz::CrossValidationTable(outcome)) {
                    cyxwiz::AsyncTaskManager::Instance().PostToMainThread(
                        [this, lifetime, table, results_table, run_graph]() {
                            cyxwiz::DataRegistry::Instance().RegisterArrowTable(table, results_table);
                            if (lifetime.expired()) return;
                            std::erase_if(folds_results_tables_,
                                          [&](const FoldsResultsTable& kept) { return kept.name == results_table; });
                            folds_results_tables_.push_back({results_table, table, run_graph});
                        });
                }
            }
            const bool failed = !outcome.ok && !outcome.cancelled;
            const std::string why = outcome.error;
            view->Finished(std::move(outcome));
            if (failed) task.MarkFailed(why);
        },
        nullptr,
        [this, lifetime](bool, const std::string&) {
            if (!lifetime.expired()) folds_task_ = 0;
        },
        lifetime);
}

cyxwiz::CrossValidationGraph MainWindow::FoldsGraphOf(std::vector<MLNode> nodes, std::vector<NodeLink> links) const {
    auto& project = cyxwiz::ProjectManager::Instance();
    return cyxwiz::CrossValidationGraph{std::move(nodes), std::move(links),
                                        {project.GetProjectRoot(), project.GetArtifactsPath(), project.GetExportsPath(),
                                         project.GetIngestionCachePath()}};
}

std::string MainWindow::FoldsGraphFingerprint() {
    if (!node_editor_) return {};
    // Lowering the recipes every frame would be wasted: only after the graph
    // changed. Its hash moves with every edit in every mode (the live
    // compile's revision stops in Data Pipeline mode), the edit of a step
    // inside a collapsed recipe included; a load moves the other two.
    const auto& nodes = node_editor_->GetNodes();
    const auto& links = node_editor_->GetLinks();
    const uint64_t hash = cyxwiz::EditorGraphHash(nodes, links, node_editor_->GetSubgraphs());
    const uint64_t generation = node_editor_->GraphGeneration();
    const uint64_t revision = live_compile_ ? live_compile_->GraphRevision() : 0;
    if (folds_fingerprint_.empty() || hash != folds_fingerprint_hash_ || generation != folds_fingerprint_generation_ ||
        revision != folds_fingerprint_revision_) {
        folds_fingerprint_ = FoldsFingerprintOf(nodes, links);
        folds_fingerprint_hash_ = hash;
        folds_fingerprint_generation_ = generation;
        folds_fingerprint_revision_ = revision;
    }
    return folds_fingerprint_;
}

std::string MainWindow::FoldsFingerprintOf(const std::vector<MLNode>& nodes, const std::vector<NodeLink>& links) const {
    if (!node_editor_) return {};
    const auto read = cyxwiz::FoldsGraphWithoutTestInput(nodes, links);
    if (!read) return node_editor_->ModelFingerprint(nodes, links, true);
    // Marked: taking the Test input away changes the rows the folds use, and
    // must not read as the same graph.
    return node_editor_->ModelFingerprint(read->nodes, read->links, true) + "+test-input";
}

bool MainWindow::TrainPressRefused() const {
    if (!marked_launch_ && !all_rows_task_) return false;
    spdlog::warn("Train: {}; cancel or stop it first", LaunchBlocker());
    return true;
}

bool MainWindow::LaunchShowsOnDashboard() const {
    return !marked_launch_ || (marked_launch_->all_rows && !marked_launch_->without_training);
}

void MainWindow::ShowTrainingDashboard() {
    if (!training_plot_panel_) return;
    training_plot_panel_->SetVisible(true);
    ::gui::BringToFront(training_plot_panel_->GetName());
}

void MainWindow::KeepAllRowsTable(const std::string& table, const std::string& run_graph) {
    auto& registry = cyxwiz::DataRegistry::Instance();
    const auto dataset = registry.GetArrowDataset(table);
    if (!dataset || !dataset->GetArrowTable()) return;
    // The model in use is still the earlier one until this run's replaces
    // it: Run Test may read its table meanwhile.
    const std::string in_use = cyxwiz::TrainingManager::Instance().GetActiveModelInfo().effective_dataset_name;
    const std::string prefix = std::string(cyxwiz::kAllRowsTablePrefix) + "_";
    std::erase_if(folds_results_tables_, [&](const FoldsResultsTable& kept) {
        if (kept.name.rfind(prefix, 0) != 0 || kept.name == in_use || kept.name == table) return false;
        const auto earlier = kept.table.lock();
        const auto registered = registry.GetArrowDataset(kept.name);
        if (earlier && registered && registered->GetArrowTable() == earlier) registry.UnregisterTabularDataset(kept.name);
        return true;
    });
    folds_results_tables_.push_back({table, dataset->GetArrowTable(), run_graph});
}

void MainWindow::ReleaseAllRowsTable(const std::string& table) {
    // A started launch's table is kept: its model may be the one in use.
    for (const auto& kept : folds_results_tables_)
        if (kept.name == table) return;
    auto& registry = cyxwiz::DataRegistry::Instance();
    if (registry.GetArrowDataset(table)) {
        registry.UnregisterTabularDataset(table);
        spdlog::info("Released '{}': the training on all rows it was made for did not start", table);
    }
}

void MainWindow::CancelAllRows() {
    // The data steps or the fit: their task ends the launch with its words.
    if (all_rows_task_) {
        if (marked_launch_) marked_launch_->cancelled = true;
        cyxwiz::AsyncTaskManager::Instance().Cancel(all_rows_task_);
        return;
    }
    // Still waiting for its data to load or for the memory question: nothing
    // runs yet, and the loads go on without training after them.
    if (marked_launch_ && marked_launch_->all_rows) {
        train_after_loads_ = false;
        // The Training Dashboard waited with this launch while its data
        // loaded: no launch comes back to end that.
        if (LaunchShowsOnDashboard() && training_plot_panel_ && training_plot_panel_->IsPreparing())
            training_plot_panel_->SetPreparationFailed("Training on all rows did not start: cancelled");
        EndTrainLaunch("Not started: cancelled.");
        return;
    }
    // Its preparation runs: the launch's end says it was cancelled.
    ::gui::CancelGraphTrainingPreparation();
}

std::string MainWindow::StartTrainOnAllRows(std::shared_ptr<cyxwiz::FoldsView> view,
                                            const cyxwiz::folds_view::AllRowsRequest& request) {
    if (!node_editor_ || !view) return "No graph is open.";
    if (const std::string blocked = LaunchBlocker(); !blocked.empty()) return blocked + ".";
    if (node_editor_->IsRLTrainingActive()) return "A PPO run is training; stop it first.";
    const std::weak_ptr<cyxwiz::FoldsView> weak = view;
    const std::vector<MLNode> nodes = node_editor_->GetNodes();
    const std::vector<NodeLink> links = node_editor_->GetLinks();
    // A graph that trains nothing: after Train's data loads (as its folds
    // ran), its model steps are fitted once on the pool, on a task.
    if (cyxwiz::FittedModelStepOf(nodes, links)) {
        const auto not_started = [weak](const std::string& why) {
            if (const auto v = weak.lock()) v->AllRowsNotStarted(why);
        };
        marked_launch_ = MarkedLaunch{"Fit on all rows", {}, not_started};
        marked_launch_->all_rows = true;
        marked_launch_->without_training = [this, weak, strata = request.strata_column](
                                               const std::vector<MLNode>& loaded_nodes,
                                               const std::vector<NodeLink>& loaded_links) {
            StartAllRowsFit(weak, loaded_nodes, loaded_links, strata);
        };
        StartTrainingFromGraph(nodes, links);
        return "";
    }
    // Train's own launch, whose last step marks the pool and trains it with
    // the card's epochs: the Training Dashboard, the pins and the trained
    // model in use are this run's. Its table has a name of its own, so the
    // table the model in use is tested on stays as it is until this run's
    // model replaces it.
    const std::string table = cyxwiz::AllRowsTableName(++all_rows_launches_);
    const int epochs = std::max(1, request.epochs);
    // Said once, however the launch stops (the missing-values report, the
    // launch's end, a Cancel): its table goes, the view says why.
    auto ended = std::make_shared<bool>(false);
    const auto not_started = [this, weak, table, ended](const std::string& why) {
        if (*ended) return;
        *ended = true;
        ReleaseAllRowsTable(table);
        if (const auto v = weak.lock()) v->AllRowsNotStarted(why);
    };
    // The launch's own training and test rows, for the started line.
    auto rows = std::make_shared<std::pair<int64_t, int64_t>>(0, 0);
    auto engine = MakeEngineGraphTrainingDispatch(cyxwiz::DataRegistry::Instance(), cyxwiz::TrainingManager::Instance());
    ::gui::GraphTrainingDispatch dispatch =
        [engine = std::move(engine), table, epochs, rows](cyxwiz::TrainingConfiguration config, int, int batch_size,
                                                          std::weak_ptr<cyxwiz::TrainingPlotPanel> plot_panel,
                                                          std::function<void(bool)> done) {
            auto& registry = cyxwiz::DataRegistry::Instance();
            const std::string label = config.dataset_roles.train.label_column;
            const cyxwiz::AllRowsTable pool =
                cyxwiz::MarkAllRows(config, registry.GetArrowDataset(config.dataset_name), label);
            // A refusal here ends the launch through its end (launch_ended).
            if (!pool.table) throw std::runtime_error(pool.error);
            if (!registry.RegisterArrowTable(pool.table, table))
                throw std::runtime_error("the table for training on all rows could not be registered");
            *rows = {pool.train_rows, pool.test_rows};
            config.dataset_name = table;
            config.dataset_roles.train.dataset_name = table;
            cyxwiz::UseAllRows(config, epochs);
            spdlog::info("Train on all rows: {} training rows, {} test rows kept for Test, {} epochs, no validation part",
                         pool.train_rows, pool.test_rows, epochs);
            return engine(std::move(config), epochs, batch_size, std::move(plot_panel), std::move(done));
        };
    const auto dispatch_for = [dispatch = std::move(dispatch)](const auto&, const auto&) { return dispatch; };
    MarkedLaunch launch{"Train on all rows", dispatch_for, not_started};
    launch.all_rows = true;
    launch.all_rows_table = table;
    launch.launch_ended = [this, weak, table, epochs, rows, not_started, run_graph = OpenGraphIdentity()](
                              bool started, const std::string& why) {
        if (!started) {
            // No word: it stopped at missing values, whose handler says so.
            if (why.empty()) return;
            not_started(why.rfind("Not started", 0) == 0 ? why : "Not started: " + why);
            return;
        }
        KeepAllRowsTable(table, run_graph);
        if (const auto v = weak.lock()) v->AllRowsStarted(rows->first, rows->second, epochs);
    };
    marked_launch_ = std::move(launch);
    pending_resume_from_.clear();  // a new run
    StartTrainingFromGraph(nodes, links);
    if (training_plot_panel_) training_plot_panel_->SetVisible(true);
    return "";
}

void MainWindow::StartAllRowsSteps(const std::vector<MLNode>& nodes, const std::vector<NodeLink>& links,
                                   const cyxwiz::TrainingConfiguration& config, const std::string& table) {
    const cyxwiz::CrossValidationGraph graph = FoldsGraphOf(nodes, links);
    const std::weak_ptr<int> lifetime = test_callback_lifetime_;
    const std::string run_graph = OpenGraphIdentity();
    auto steps = std::make_shared<cyxwiz::AllRowsSteps>();
    if (training_plot_panel_) {
        training_plot_panel_->SetPreparationState(
            true, "Running the data steps with every row the folds used as training rows...", 0.02f);
        training_plot_panel_->SetVisible(true);
    }
    all_rows_fitting_ = false;
    all_rows_task_ = cyxwiz::AsyncTaskManager::Instance().RunAsync(
        "Train on all rows: data steps",
        [graph, config, steps, table](cyxwiz::LambdaTask& task) {
            *steps = cyxwiz::PrepareAllRowsSteps(config, graph, config.dataset_roles.train.label_column, table,
                                                 [&task] { return task.ShouldStop(); });
            if (!steps->error.empty() && !steps->cancelled) task.MarkFailed(steps->error);
        },
        nullptr,
        [this, lifetime, steps, nodes, links, run_graph, table, fingerprint = config.graph_fingerprint](
            bool success, const std::string& error) {
            if (lifetime.expired()) return;
            all_rows_task_ = 0;
            // Only the launch the steps ran for goes on; one that stopped
            // meanwhile (its Cancel) leaves no table behind.
            if (!marked_launch_ || marked_launch_->all_rows_table != table) {
                ReleaseAllRowsTable(table);
                return;
            }
            // The graph it ran for must still be the one open, unchanged.
            std::string why = steps->error;
            // A task cancelled before it ran, or as its last step ended,
            // leaves no reason of its own and no table to train on; so does
            // a Cancel pressed after the task ended and before this.
            if (why.empty() && (!success || marked_launch_->cancelled)) why = error.empty() ? "cancelled" : error;
            if (why.empty() && (OpenGraphIdentity() != run_graph || FoldsGraphFingerprint() != fingerprint))
                why = "the graph changed while its data steps ran";
            if (!why.empty()) {
                if (training_plot_panel_ && training_plot_panel_->IsPreparing())
                    training_plot_panel_->SetPreparationFailed("Training on all rows did not start: " + why);
                EndTrainLaunch("Not started: " + why);
                return;
            }
            StartTrainingFromGraph(nodes, links, table);
        },
        lifetime);
}

void MainWindow::StartAllRowsFit(std::weak_ptr<cyxwiz::FoldsView> view, std::vector<MLNode> nodes,
                                 std::vector<NodeLink> links, std::string strata_column) {
    const cyxwiz::CrossValidationGraph graph = FoldsGraphOf(std::move(nodes), std::move(links));
    const std::weak_ptr<int> lifetime = test_callback_lifetime_;
    auto fit = std::make_shared<cyxwiz::AllRowsFit>();
    all_rows_fitting_ = true;
    all_rows_task_ = cyxwiz::AsyncTaskManager::Instance().RunAsync(
        "Fit on all rows",
        [graph, strata_column = std::move(strata_column), fit](cyxwiz::LambdaTask& task) {
            *fit = cyxwiz::FitFittedModelOnAllRows(graph, strata_column, [&task] { return task.ShouldStop(); });
            if (!fit->ok && !fit->cancelled) task.MarkFailed(fit->error);
        },
        nullptr,
        [this, lifetime, view = std::move(view), fit](bool success, const std::string& error) {
            if (lifetime.expired()) return;
            all_rows_task_ = 0;
            all_rows_fitting_ = false;
            // A task cancelled before it ran leaves an empty result: a
            // cancelled fit, not a failed one with no reason.
            if (!success && !fit->ok && fit->error.empty()) {
                fit->cancelled = error.empty();
                fit->error = error;
            }
            if (const auto v = view.lock()) v->AllRowsFitted(*fit);
        },
        lifetime);
}

void MainWindow::StartTrialsFromGraph(SearchRunner runner, std::vector<MLNode> nodes, std::vector<NodeLink> links) {
    std::string what;
    std::function<void(cyxwiz::TrialSetup)> begin;
    std::function<void(const std::string&)> not_started;
    if (runner == SearchRunner::Parameters && hyperparam_search_panel_) {
        cyxwiz::HyperparamSearchPanel* panel = hyperparam_search_panel_.get();
        what = "Hyperparameter search";
        begin = [panel](cyxwiz::TrialSetup setup) { panel->BeginTrials(std::move(setup)); };
        not_started = [panel](const std::string& why) { panel->NotStarted(why); };
    } else if (runner == SearchRunner::Architecture && nas_panel_) {
        cyxwiz::NASPanel* panel = nas_panel_.get();
        what = "Architecture search training";
        begin = [panel](cyxwiz::TrialSetup setup) { panel->BeginTraining(std::move(setup)); };
        not_started = [panel](const std::string& why) { panel->NotStarted(why); };
    } else {
        return;
    }
    if (const std::string why = LaunchBlocker(runner); !why.empty()) {
        not_started("Not started: " + why + ".");
        return;
    }
    marked_launch_ = MarkedLaunch{what,
                                  [this, begin, not_started](const std::vector<MLNode>& loaded_nodes,
                                                             const std::vector<NodeLink>& loaded_links) {
                                      return MakeTrialsDispatch(loaded_nodes, loaded_links, begin, not_started);
                                  },
                                  not_started, runner != SearchRunner::Architecture};
    StartTrainingFromGraph(nodes, links);
}

::gui::DataLoaderRunHooks::BatchSizeSearch MainWindow::LargestBatchSearchFromGraph(int first) {
    ::gui::DataLoaderRunHooks::BatchSizeSearch search;
    if (const std::string why = LaunchBlocker(); !why.empty()) {
        search.unavailable = why + ".";
        return search;
    }
    // Written by the launch, read by the search once `ended`: the launch holds
    // the device until then.
    struct Launch {
        std::mutex mutex;
        std::condition_variable changed;
        std::optional<cyxwiz::TrialSetup> setup;
        std::string refused;
        bool ended = false;
    };
    const auto launch = std::make_shared<Launch>();
    const auto end = [launch](const std::string& why) {
        {
            const std::lock_guard lock(launch->mutex);
            if (launch->refused.empty()) launch->refused = why;
            launch->ended = true;
        }
        launch->changed.notify_all();
    };
    const auto take = [launch](cyxwiz::TrialSetup setup) {
        const std::lock_guard lock(launch->mutex);
        launch->setup = std::move(setup);
    };
    MarkedLaunch marked{"Largest batch search",
                        [this, take, end](const std::vector<MLNode>& nodes, const std::vector<NodeLink>& links) {
                            return MakeTrialsDispatch(nodes, links, take, end);
                        },
                        end};
    marked.launch_ended = [end](bool started, const std::string& why) {
        end(started        ? std::string()
            : why.empty() ? "The data has missing values, which training refuses. Press Train to see them and the fix."
                          : why);
    };
    marked_launch_ = std::move(marked);
    StartTrainingFromGraph(node_editor_->GetNodes(), node_editor_->GetLinks());
    search.run = [launch, first](const std::function<bool()>& stopped, const std::function<void(int)>& trying) {
        ::gui::DataLoaderRunHooks::BatchSizeSearch::Found found;
        std::optional<cyxwiz::TrialSetup> setup;
        bool ended = false;
        {
            std::unique_lock lock(launch->mutex);
            while (!launch->ended && !stopped()) launch->changed.wait_for(lock, std::chrono::milliseconds(100));
            ended = launch->ended;
            setup = std::exchange(launch->setup, std::nullopt);
            found.words = !ended ? "Stopped before a size was tried." : launch->refused;
        }
        // Its data is still being prepared, and Train waits for that.
        if (!ended) ::gui::CancelGraphTrainingPreparation();
        if (!ended || !setup) return found;
        cyxwiz::LargestBatchHooks hooks;
        hooks.cancelled = stopped;
        hooks.on_try = [&trying](int batch_size, int) { trying(batch_size); };
        const auto outcome = cyxwiz::FindLargestBatch(setup->recipe, std::move(setup->launched), first, hooks);
        found.batch_size = outcome.batch_size;
        found.words = cyxwiz::LargestBatchWords(outcome);
        return found;
    };
    return search;
}

// The last step of a search's launch: what Train would train (the launched
// configuration and the recipe for its prepared data) becomes the setup
// each trial or version trains a fresh copy from.
::gui::GraphTrainingDispatch MainWindow::MakeTrialsDispatch(std::vector<MLNode> nodes, std::vector<NodeLink> links,
                                                            std::function<void(cyxwiz::TrialSetup)> begin,
                                                            std::function<void(const std::string&)> not_started) {
    return [nodes = std::move(nodes), links = std::move(links), begin = std::move(begin),
            not_started = std::move(not_started)](
               cyxwiz::TrainingConfiguration config, int epochs, int batch_size,
               std::weak_ptr<cyxwiz::TrainingPlotPanel>, std::function<void(bool)>) -> bool {
        if (cyxwiz::TrainingManager::Instance().IsTrainingActive()) {
            not_started("Not started: Train is running; start again when it has finished.");
            throw std::runtime_error("Train is running; start again when it has finished.");
        }
        config.epochs = epochs;
        config.batch_size = batch_size;
        cyxwiz::TrialSetup setup;
        setup.recipe = ::gui::GraphTrainingRecipe(cyxwiz::DataRegistry::Instance(), config);
        if (!setup.recipe) {
            const std::string why = setup.recipe.error.empty() ? "the prepared data cannot train" : setup.recipe.error;
            not_started("Not started: " + why + ".");
            throw std::runtime_error(why);
        }
        setup.nodes = nodes;
        setup.links = links;
        setup.launched = std::move(config);
        begin(std::move(setup));
        return true;
    };
}

namespace {

// The data the canvas runs already prepared for training (TOFIX178 S0-d): the
// feeder's result (a table, or sparse features, S0-f) when it and every step
// before it are unchanged since. Empty when the data must be prepared: no such
// result or a requested rebuild.
std::string CanvasPreparedTrainingInput(NodeEditor* editor, const std::vector<MLNode>& nodes,
                                        const std::vector<NodeLink>& links) {
    if (!editor || IsGraphMaterializationRebuildRequested()) return {};
    const int feeder = cyxwiz::TrainingInputFeeder(nodes, links);
    if (feeder < 0) {
        spdlog::debug("StartTrainingFromGraph: no step feeds the Training Dataset input from its main output");
        return {};
    }
    std::string result = editor->CurrentRunResult(feeder).value_or(std::string());
    spdlog::debug("StartTrainingFromGraph: canvas result of node {}: '{}'", feeder, result);
    return result;
}

// How the model's output turns into an answer, for the layer views'
// prediction (TOFIX178 6.2e): a Sigmoid or Softmax last layer already gives
// probabilities; otherwise the loss says whether the output is logits.
cyxwiz::layer_view::OutputRule OutputRuleFor(const cyxwiz::TrainingConfiguration& config) {
    using Rule = cyxwiz::layer_view::OutputRule;
    using T = gui::NodeType;
    if (cyxwiz::UsesContinuousTargetMetrics(config)) return Rule::Value;
    const T last = config.layers.empty() ? T::Dense : config.layers.back().type;
    if (last == T::Softmax) return Rule::Probabilities;
    if (last == T::Sigmoid) return Rule::Probability;
    // A graph with several losses (TOFIX251 251.15): its last layer need not
    // be the first loss's head, so the loss does not say what it gives.
    if (cyxwiz::RunLosses(config).size() > 1) return Rule::Unknown;
    switch (config.loss_type) {
        case T::BCEWithLogits: return Rule::Sigmoid;
        case T::CrossEntropyLoss: return Rule::Softmax;
        case T::BCELoss: return Rule::Probability;
        default: return Rule::Unknown;
    }
}

// What the Studio Debugger's capture settings keep (TOFIX178 6.1c, 6.2d);
// nullopt when nothing is captured `for_training` or for Local Debug.
std::optional<cyxwiz::LayerCaptureOptions> LayerCaptureFor(const cyxwiz::core::StudioDebuggerConfig& settings,
                                                           bool for_training) {
    if (!cyxwiz::layer_capture::CapturesAnything(settings, for_training)) return std::nullopt;
    cyxwiz::LayerCaptureOptions options;
    options.byte_budget = static_cast<size_t>(std::clamp(settings.capture_limit_kib, 1,
                                            cyxwiz::layer_capture::kMaxKiB)) * 1024;
    options.samples = cyxwiz::layer_capture::CaptureSamples(settings);
    options.activations = settings.capture_activations;
    options.parameters = settings.capture_parameters;
    options.gradients = settings.capture_gradients;
    return options;
}

}  // namespace

void MainWindow::TrainCanvasGraph() {
    if (!node_editor_ || TrainPressRefused()) return;
    pending_resume_from_.clear();  // Train starts a new run
    StartTrainingFromGraph(node_editor_->GetNodes(), node_editor_->GetLinks());
    if (training_plot_panel_ && !compile_result_rl_ && !cyxwiz::language_graph::Present(node_editor_->GetNodes())) {  // an RL graph has its own dashboard, started or refused
        training_plot_panel_->SetVisible(true);
    }
}

void MainWindow::StartTrainingFromGraph(const std::vector<MLNode>& nodes, const std::vector<NodeLink>& links,
                                        std::string canvas_dataset) {
    // A launch Results > Cross-validation / Learning curve marked: Train's own
    // checks and preparation, then its own dispatch. A stop on the way ends it
    // with a word in the view, except while the data loads, the data steps run
    // or the memory question is open (all come back here). The same ends a
    // picked resume checkpoint: a refusal here never leaves it for the next
    // Train.
    const std::optional<MarkedLaunch> marked = marked_launch_;
    // Train on all rows is Train's own run on other rows; the other marked
    // launches (folds, searches, the range test) leave Train's state alone.
    const bool all_rows = marked && marked->all_rows;
    const bool other_runner = marked && !all_rows;
    bool launch_waiting = false;
    struct LaunchEnd {
        MainWindow* window;
        const bool& waiting;
        std::string why = "Not started: Train's checks stopped it (the compile report says why).";
        ~LaunchEnd() {
            if (!waiting) window->EndTrainLaunch(why);
        }
    } launch_end{this, launch_waiting};
    // The all-rows launch's data steps are running: only their own end goes
    // on (it resets the task first), never a second start of the launch.
    if (marked && all_rows_task_) {
        spdlog::warn("Train: {}; cancel or stop it first", LaunchBlocker());
        launch_waiting = true;  // the waiting launch is not ended by this refusal
        return;
    }
    if (!marked && (folds_task_ || all_rows_task_ || marked_launch_ ||
                    (hyperparam_search_panel_ && hyperparam_search_panel_->IsSearching()) ||
                    (nas_panel_ && nas_panel_->IsTraining()))) {
        spdlog::warn("Train: {}; cancel or stop it first", LaunchBlocker());
        return;
    }
    // A launch that waited (its data loaded, its data steps ran) and is
    // refused here has no compile report to say why and no worker to end
    // the Training Dashboard's wait: both get the reason.
    const auto refused = [&](const std::string& why) {
        launch_end.why = "Not started: " + why + ".";
        if (LaunchShowsOnDashboard() && training_plot_panel_ && training_plot_panel_->IsPreparing() &&
            !cyxwiz::TrainingManager::Instance().IsTrainingActive())
            training_plot_panel_->SetPreparationFailed(launch_end.why);
    };
    if (test_preparation_task_ || cyxwiz::TestManager::Instance().IsTestingActive()) {
        spdlog::warn("Train: wait for Run Test preparation/evaluation or cancel it first");
        refused("a test is running");
        return;
    }
    if (cyxwiz::language_graph::panel::Active()) {
        cyxwiz::language_graph::panel::Show();
        refused("language training is active");
        return;
    }
    // One training at a time, whatever its kind: an RL run holds the device
    if (node_editor_ && node_editor_->IsRLTrainingActive()) {
        std::string busy = node_editor_->RLTrainingBusyReason();  // whole sentences, as a hover shows them
        spdlog::warn("Train: {}", busy);
        // After "Not started: " the reason goes on in that sentence, and refused() ends it
        if (!busy.empty() && busy.back() == '.') busy.pop_back();
        if (!busy.empty() && busy.front() >= 'A' && busy.front() <= 'Z')
            busy.front() = static_cast<char>(busy.front() - 'A' + 'a');
        refused(busy);
        return;
    }
    // A reopened project keeps each Data Input's settings, not its loaded
    // data: load what training needs first, then train. A cross-validation
    // that trains nothing reads its Data Split's training rows (the node
    // that feeds them), not a Data Loader's: a Test input on the Split is
    // read by no fold, so it neither loads nor blocks the run.
    std::vector<int> readers;
    if (marked && marked->without_training) {
        if (const int feeder = cyxwiz::TrainingInputFeeder(nodes, links); feeder >= 0) readers.push_back(feeder);
        // A fit on all rows scores the Data Split's Test input: it loads too.
        if (all_rows)
            if (const auto split = cyxwiz::TrainingSplitPolicyOf(nodes, links, true); split && split->test_input >= 0)
                readers.push_back(split->test_input);
    }
    if (const std::string loading = StartDataInputLoads(nodes, links, readers); !loading.empty()) {
        train_after_loads_ = true;
        // Only Train's own run shows on the Training Dashboard: a launch for
        // another runner and a fit that trains nothing leave it as it is.
        if (!LaunchShowsOnDashboard()) {
            spdlog::info("{}: loading {} first; it starts when it is loaded", marked->what, loading);
        } else {
            spdlog::info("Train: loading {} first; training starts when it is loaded", loading);
            if (training_plot_panel_) {
                training_plot_panel_->SetPreparationState(true, "Loading " + loading + " before training...", 0.01f);
                training_plot_panel_->SetVisible(true);
            }
        }
        launch_waiting = true;
        return;
    }
    // A graph that trains nothing (a cross-validation of the model steps
    // before its Data Split): nothing to compile, no table to prepare up front. Its
    // folds run the data steps each on their own task, each step under the
    // pipeline run's own data checks and memory guard.
    if (marked && marked->without_training) {
        marked_launch_.reset();
        spdlog::info("{} started (the graph's data steps, fold by fold; nothing trains)", marked->what);
        marked->without_training(nodes, links);
        return;
    }

    const bool memory_confirmation_accepted =
        materialization_memory_confirmation_accepted_once_;
    const int accepted_memory_node_id =
        accepted_materialization_memory_node_id_;
    const uint64_t accepted_memory_estimated_bytes =
        accepted_materialization_memory_estimated_bytes_;
    const std::string accepted_memory_risk =
        std::move(accepted_materialization_memory_risk_);
    materialization_memory_confirmation_accepted_once_ = false;
    accepted_materialization_memory_node_id_ = -1;
    accepted_materialization_memory_estimated_bytes_ = 0;
    try {
        spdlog::info("StartTrainingFromGraph: Compiling {} nodes, {} links", nodes.size(), links.size());
        missing_values_.clear();  // a new attempt: its own check
        dashboard_missing_ = MissingValuesEntry{};  // and a refused run gets a fresh card

        // Loading a Data Input or running its pipeline can put the dashboard
        // into Preparing before these checks. A refusal has no worker to end it.
        bool device_only_blocker = false;
        const auto blocked = [this, &device_only_blocker](std::string reason = {}) {
            if (training_plot_panel_ && training_plot_panel_->IsPreparing() &&
                !cyxwiz::TrainingManager::Instance().IsTrainingActive()) {
                const auto error = std::find_if(compile_result_issues_.begin(), compile_result_issues_.end(),
                    [](const auto& issue) { return issue.level == cyxwiz::IssueLevel::Error && !issue.message.empty(); });
                training_plot_panel_->SetPreparationFailed(error != compile_result_issues_.end() ? error->message :
                    reason.empty() ? "Training blocked. See the compile report." : reason,
                    device_only_blocker);
            }
            ShowCompileReport(cyxwiz::compile_report::Mode::TrainBlocked, std::move(reason));
        };

        // === Pre-flight compile gate ===
        // Run the same Compile pass the explicit Compile button uses, and
        // populate compile_result_* so the popup can render structured
        // findings. If the graph has any Error-level issues, refuse to
        // start training and trigger the popup with a "blocked" header
        // instead of silently logging.
        cyxwiz::TrainingConfiguration config;
        BuildCompileResult(nodes, links, &config, &device_only_blocker);
        if (!compile_result_success_) {
            blocked();
            for (const auto& issue : compile_result_issues_) {
                if (issue.level == cyxwiz::IssueLevel::Error)
                    spdlog::error("StartTrainingFromGraph: blocked [{}] {}", issue.error_code, issue.message);
            }
            return;
        }

        // An RL graph trains with the Engine's PPO (TOFIX195 S4.3): no data,
        // no Local Debug, its own dashboard
        if (compile_result_rl_) {
            if (cyxwiz::TrainingManager::Instance().IsTrainingActive()) {
                spdlog::warn("Train: a model is training; stop it first");
                return;
            }
            // Resume a run picked one of this graph's runs: it goes on in its
            // folder (the launch's end drops the pick); else a new run
            std::string error;
            if (!node_editor_ || !node_editor_->StartRLTraining(compile_result_rl_, error, pending_resume_from_)) {
                if (error.empty()) error = "the node editor is not available";
                spdlog::error("Train: {}", error);
                blocked(error);
            }
            return;
        }

        // === Local Debug staleness gate ===
        // After the compile gate passes, check whether the user has run
        // a successful Local Debug on the current graph. Three states:
        //   - no prior successful debug      => warn (or error under strict mode)
        //   - prior debug on DIFFERENT graph => warn (or error under strict mode)
        //   - prior debug on same graph      => silent
        // Under EngineConfig::RequireDebugBeforeTrain() the warning becomes
        // an Error-level issue and training refuses to start.
        using cyxwiz::studio_toolbar::DebugOutcome;
        const uint64_t current_graph_hash = cyxwiz::ModelGraphHash(nodes, links);
        const bool same_as_last_debug =
            local_debug_.outcome == DebugOutcome::Passed &&
            current_graph_hash == local_debug_graph_hash_;
        if (!same_as_last_debug) {
            const bool strict = cyxwiz::core::EngineConfig::Instance()
                                    .RequireDebugBeforeTrain();
            const std::string msg =
                local_debug_.outcome == DebugOutcome::NotRun
                    ? "No Local Debug (F6) run on this graph yet. Consider running one before Train."
                : current_graph_hash != local_debug_graph_hash_
                    ? "Graph changed since the last Local Debug run. Consider F6 before F5."
                    : "The last Local Debug (F6) failed on this graph. Consider fixing it before Train.";
            const cyxwiz::IssueLevel lvl = strict
                ? cyxwiz::IssueLevel::Error
                : cyxwiz::IssueLevel::Warning;
            compile_result_issues_.push_back(
                {lvl, -1, "", msg, cyxwiz::errors::Ui::InvalidWorkflowState});
            if (strict) {
                compile_result_success_ = false;
                blocked("this project requires a Local Debug (F6) run first");
                spdlog::error("StartTrainingFromGraph: blocked by "
                              "require_debug_before_train (hash mismatch)");
                return;
            }
            spdlog::warn("StartTrainingFromGraph: {}", msg);
        }

        if (cyxwiz::language_graph::Present(nodes)) {
            if (marked) {
                blocked("Use Train on the complete language workflow.");
                return;
            }
            std::string reason;
            if (!cyxwiz::language_graph::panel::Start(nodes, links, cyxwiz::ProjectManager::Instance().GetProjectRoot(),
                    reason, pending_resume_from_.string())) blocked(reason);
            return;
        }
        // Kept with the trained model: a later edit shows it out of date. The
        // graph with its recipes lowered, as the Plot node compares it; an
        // architecture search's graph is not the canvas's (none of its recipes).
        const bool editor_graph = !marked || marked->editor_graph;
        config.graph_fingerprint = node_editor_ ? node_editor_->ModelFingerprint(nodes, links, editor_graph) : std::string();

        // A deferred launch can carry a copy of the original nodes. Check it
        // before recording any run data. A direct launch already hashed the
        // editor's own vectors above.
        const bool direct_launch = node_editor_ && &nodes == &node_editor_->GetNodes() &&
                                   &links == &node_editor_->GetLinks();
        if (!other_runner && !direct_launch &&
            (!node_editor_ || current_graph_hash != cyxwiz::ModelGraphHash(node_editor_->GetNodes(), node_editor_->GetLinks()))) {
            refused("the graph changed during preparation. Start training again");
            return;
        }

        spdlog::info("Graph compiled successfully: {} layers, input={}, output={}",
                     config.layers.size(), config.input_size, config.output_size);

        auto& project = cyxwiz::ProjectManager::Instance();
        if (config.checkpoint_dir.empty() && project.HasActiveProject()) {
            config.checkpoint_dir = project.GetCheckpointsPath();
            spdlog::info(
                "StartTrainingFromGraph: using project checkpoint directory '{}'",
                config.checkpoint_dir);
        }
        // Embedding weights, the warm-start checkpoint, the Embedding Output
        // file and a typed checkpoint folder are project-relative, like Data
        // Input paths. With no project a relative checkpoint folder goes to
        // the user's no-project folder, never the working folder.
        if (project.HasActiveProject()) {
            cyxwiz::ResolveProjectRelativePaths(config, project.GetProjectRoot());
        } else if (!config.checkpoint_dir.empty() && std::filesystem::path(config.checkpoint_dir).is_relative()) {
            if (const auto base = cyxwiz::NoProjectRunDir("checkpoints"); !base.empty())
                config.checkpoint_dir = (base / config.checkpoint_dir).lexically_normal().string();
        }

        auto& registry = cyxwiz::DataRegistry::Instance();
        auto& tm = cyxwiz::TrainingManager::Instance();

        // Layer snapshots every N epochs on the debugger's picked sample (not
        // for a cross-validation).
        {
            const auto studio_debugger = studio_debugger_panel_ ? studio_debugger_panel_->CaptureSettings()
                                                                : cyxwiz::core::EngineConfig::Instance().GetStudioDebugger();
            const auto capture = other_runner ? std::nullopt : LayerCaptureFor(studio_debugger, true);
            std::optional<cyxwiz::TrainingExecutor::LayerSnapshotSchedule> snapshots;
            if (capture) {
                snapshots.emplace();
                snapshots->options = *capture;
                auto& selection = snapshots->options.selection;
                if (studio_debugger_panel_) selection = studio_debugger_panel_->CaptureSelection();
                const auto owner = cyxwiz::StudioProjectKey(cyxwiz::ProjectManager::Instance().GetProjectRoot());
                if (selection.revision != current_graph_hash || selection.project != owner) selection.stars.clear();
                selection.project = owner;
                selection.revision = current_graph_hash;
                snapshots->every_epochs = studio_debugger.capture_every_epochs;
                snapshots->source_index = studio_debugger_panel_
                    ? static_cast<size_t>(std::max(0, studio_debugger_panel_->SelectedSampleIndex()))
                    : 0;
                snapshots->source_count = cyxwiz::layer_capture::CaptureSamples(studio_debugger);
                snapshots->keep_runs = static_cast<size_t>(studio_debugger.keep_capture_runs);
                snapshots->output_rule = cyxwiz::layer_view::OutputRuleKey(OutputRuleFor(config));
                if (node_editor_ && !node_editor_->GetCurrentFilePath().empty())
                    snapshots->graph_name =
                        std::filesystem::path(node_editor_->GetCurrentFilePath()).stem().string();
            }
            tm.SetNextLayerSnapshots(std::move(snapshots));
        }
        // Keep the document and its name for every run that can become the
        // active model. Train on all rows cannot resume on the graph's split,
        // so it captures the graph but keeps no resume checkpoints.
        {
            const std::filesystem::path resume_from = pending_resume_from_;
            if (other_runner) {
                tm.SetNextRunCheckpoints(std::nullopt);
            } else {
                cyxwiz::TrainingManager::RunCheckpointPlan plan;
                plan.graph_path = node_editor_->GetCurrentFilePath();
                plan.graph_hash = current_graph_hash;
                plan.identity = cyxwiz::GraphRunIdentity(node_editor_->GetGraphJson(), nodes, links, project.GetProjectRoot());
                if (!all_rows && studio_debugger_panel_ && studio_debugger_panel_->current_graph) {
                    auto frozen = studio_debugger_panel_->current_graph();
                    if (frozen.revision == current_graph_hash) {
                        plan.studio_graph = frozen.Encode();
                        plan.live = studio_debugger_panel_->PrepareLiveDebug(frozen);
                        if (plan.live) {
                            cyxwiz::DebugSampleRequest selection;
                            selection.nodes = &nodes;
                            selection.links = &links;
                            selection.index = static_cast<size_t>(std::max(0, studio_debugger_panel_->SelectedSampleIndex()));
                            cyxwiz::debug_prep::BindTraining(*plan.live, selection, config.dataset_name, frozen.revision);
                        }
                    }
                }
                if (!all_rows) {
                    plan.keep = config.keep_resume_checkpoints;
                    plan.every_minutes = config.resume_checkpoint_every_minutes;
                    plan.resume_from = resume_from;
                }
                if (!resume_from.empty() &&
                    (!config.initialize_from_checkpoint.empty() || !config.initialize_from_weights_file.empty())) {
                    // The checkpoint holds the weights (Q-6h6).
                    spdlog::info("Resume a run: the Data Loader's Start from is not used; the run continues {}",
                                 resume_from.string());
                    config.initialize_from_checkpoint.clear();
                    config.initialize_from_weights_file.clear();
                }
                tm.SetNextRunCheckpoints(std::move(plan));
            }
        }

        cyxwiz::MaterializationMemoryPolicy materialization_memory_policy;
        materialization_memory_policy.hard_limit_bytes = cyxwiz::DataBudgetBytes();

        // The canvas already prepared this data: training reads that table and
        // prepares nothing, so it needs no memory plan for a preparation either.
        // A Train that just ran the steps itself reads that run's result.
        // Not for Train on all rows: those tables were prepared with the
        // graph's own Train rows; its own table comes back here by name.
        if (canvas_dataset.empty() && !all_rows)
            canvas_dataset = CanvasPreparedTrainingInput(node_editor_.get(), nodes, links);
        // The same table kept on disk by an earlier session (TOFIX178 S0-e2):
        // training loads it and nothing runs.
        const std::string project_root = cyxwiz::ProjectManager::Instance().GetProjectRoot();
        cyxwiz::PreparedDataKey prepared_key;
        if (const int feeder = cyxwiz::TrainingInputFeeder(nodes, links); feeder >= 0) {
            prepared_key = cyxwiz::ComputePreparedDataKey(nodes, links, feeder, registry, project_root);
            spdlog::debug("StartTrainingFromGraph: prepared data key {}", prepared_key.cacheable
                              ? prepared_key.key.substr(0, 16)
                              : "none (" + prepared_key.reason + ")");
        }
        const bool prepared_on_disk = !all_rows && canvas_dataset.empty() && !IsGraphMaterializationRebuildRequested() &&
            cyxwiz::ProbePreparedData(GraphMaterializationCacheConfig(project_root), prepared_key);
        if (prepared_on_disk) spdlog::info("StartTrainingFromGraph: the prepared data is on disk from an earlier session");
        cyxwiz::MaterializationMemoryContext preflight_memory_context;
        preflight_memory_context.policy = materialization_memory_policy;
        GraphMaterializationPreflightResult memory_preflight;
        if (canvas_dataset.empty() && !prepared_on_disk) {
            spdlog::info("StartTrainingFromGraph: preparing materialization memory plan");
            memory_preflight = PreflightGraphMaterialization(
                nodes, links, config, registry,
                std::move(preflight_memory_context),
                cyxwiz::ProjectManager::Instance().GetProjectRoot());
        } else if (!canvas_dataset.empty()) {
            spdlog::info("StartTrainingFromGraph: the canvas run already prepared '{}'", canvas_dataset);
        }
        if (memory_preflight.blocked) {
            compile_result_success_ = false;
            compile_result_issues_.clear();
            compile_result_issues_.push_back({
                cyxwiz::IssueLevel::Error,
                memory_preflight.evidence.node_id,
                memory_preflight.evidence.node_name,
                memory_preflight.status_detail,
                cyxwiz::errors::Training::InvalidTrainingSetup});
            blocked("the prepared data would not fit in memory");
            spdlog::error(
                "StartTrainingFromGraph: pre-start materialization memory "
                "check blocked training: {}",
                memory_preflight.status_detail);
            return;
        }
        const auto memory_risk_rank = [](const std::string& risk) {
            if (risk == "risky") return 2;
            if (risk == "warning") return 1;
            return 0;
        };
        const bool accepted_current_estimate =
            memory_confirmation_accepted &&
            accepted_memory_node_id == memory_preflight.evidence.node_id &&
            accepted_memory_estimated_bytes ==
                memory_preflight.evidence.estimated_memory_bytes &&
            memory_risk_rank(memory_preflight.evidence.memory_risk_level) <=
                memory_risk_rank(accepted_memory_risk);
        if (memory_preflight.requires_confirmation &&
            !accepted_current_estimate) {
            pending_memory_confirmation_nodes_ = nodes;
            pending_memory_confirmation_links_ = links;
            materialization_memory_confirmation_node_id_ =
                memory_preflight.evidence.node_id;
            materialization_memory_confirmation_estimated_bytes_ =
                memory_preflight.evidence.estimated_memory_bytes;
            materialization_memory_confirmation_available_bytes_ =
                memory_preflight.evidence.available_memory_bytes;
            materialization_memory_confirmation_budget_bytes_ =
                memory_preflight.evidence.safe_memory_budget_bytes;
            materialization_memory_confirmation_detail_ =
                memory_preflight.status_detail;
            materialization_memory_confirmation_risk_ =
                memory_preflight.evidence.memory_risk_level;
            materialization_memory_confirmation_node_ =
                memory_preflight.evidence.node_name;
            show_materialization_memory_confirmation_popup_ = true;
            launch_waiting = true;
            spdlog::warn(
                "StartTrainingFromGraph: awaiting main-thread confirmation "
                "for {} materialization estimate at node '{}'",
                materialization_memory_confirmation_risk_,
                materialization_memory_confirmation_node_);
            return;
        }
        if (memory_preflight.requires_confirmation) {
            spdlog::warn(
                "StartTrainingFromGraph: user accepted {} materialization "
                "estimate at node '{}'",
                memory_preflight.evidence.memory_risk_level,
                memory_preflight.evidence.node_name);
        }

        // After the memory estimate: the data steps before the Split run once, in the pipeline run, the
        // canvas's own engine (TOFIX178 S0-e): run it through the Split's
        // input, then train on its result (a table or sparse features).
        // Non-table paths (images) are still prepared by training itself.
        const bool run_steps = config.training_data_needs_pipeline_run ||
                               (prepared_key.table_path && prepared_key.steps > 0);
        if (canvas_dataset.empty() && !prepared_on_disk && run_steps) {
            // Train on all rows: the steps again with every row the folds
            // used marked Train; it comes back here with their table.
            if (all_rows) {
                StartAllRowsSteps(nodes, links, config, marked->all_rows_table);
                launch_waiting = true;
                return;
            }
            if (StartTrainingPipelineRun(nodes, links)) {
                launch_waiting = true;
                return;
            }
            compile_result_success_ = false;
            compile_result_issues_.clear();
            compile_result_issues_.push_back({cyxwiz::IssueLevel::Error, -1, "",
                                              "The data steps before the Data Split could not be started "
                                              "(a data pipeline run is in progress, or nothing feeds the Split).",
                                              cyxwiz::errors::Training::InvalidTrainingSetup});
            blocked("the data steps could not run");
            return;
        }

        // Set up node editor callback to update training animation and pin state.
        // When training ends, flip all nodes' pin state to Trained so pins go
        // solid green - the user's at-a-glance signal that the graph has been run.
        // (Not for a cross-validation: it leaves the trained state and the
        // Training Dashboard alone.)
        std::function<void(bool)> node_editor_callback;
        if (!other_runner) {
            node_editor_callback = [this](bool is_training) {
                if (!node_editor_) return;
                node_editor_->SetTrainingActive(is_training);
                if (!is_training) {
                    node_editor_->SetAllNodesPinState(NodeEditor::NodePinState::Trained);
                }
            };
        }

        auto dispatch_training =
            marked ? marked->dispatch_for(nodes, links) : MakeEngineGraphTrainingDispatch(registry, tm);
        const std::string source_dataset = config.dataset_name;  // the Data Input's own (its column roles)
        const std::weak_ptr<cyxwiz::TrainingPlotPanel> plot_panel =
            other_runner ? std::weak_ptr<cyxwiz::TrainingPlotPanel>()
                         : std::weak_ptr<cyxwiz::TrainingPlotPanel>(training_plot_panel_);

        // Training would refuse missing values: the launch task finds them
        // off the UI thread and the report offers the fix. Nothing started:
        // the canvas is free again for the fix's steps (its pins unchanged).
        // The report is for this graph only: one opened or cleared during
        // the check gets no card for these columns and node ids.
        const uint64_t launch_graph = node_editor_ ? node_editor_->GraphGeneration() : 0;
        auto on_missing_values = [this, sources = detail::MissingValueSources(nodes, config), source_dataset,
                                  launch_graph, held = static_cast<bool>(node_editor_callback),
                                  not_started = marked ? marked->not_started : nullptr](
                                     std::vector<MissingValuesBlock> blocks) {
            const std::string why = "Not started: the data has missing values (the report says where).";
            if (held && node_editor_) node_editor_->SetTrainingActive(false);
            if (not_started) not_started(why);
            // Loading the data or running its steps first left the Dashboard
            // preparing (its last run was cleared then): end that here.
            if (training_plot_panel_ && training_plot_panel_->IsPreparing())
                training_plot_panel_->SetPreparationFailed(why);
            if (!node_editor_ || node_editor_->GraphGeneration() != launch_graph) {
                spdlog::info("Missing values: the graph changed during the check; no report");
                return;
            }
            ShowMissingValuesReport(std::move(blocks), sources, source_dataset);
        };

        // Train on all rows reads and keeps no prepared data: a rebuild the
        // user asked for stays for the next Train.
        const bool rebuild_asked = all_rows && IsGraphMaterializationRebuildRequested();
        auto launch_result = StartGraphTrainingFromCompiledConfig(
            nodes, links, std::move(config), registry, plot_panel,
            std::move(node_editor_callback), std::move(dispatch_training),
            memory_preflight.estimate_available
                ? std::make_optional(memory_preflight.evidence)
                : std::nullopt,
            cyxwiz::ProjectManager::Instance().GetProjectRoot(),
            canvas_dataset,
            // Train on all rows keeps nothing in the prepared-data cache: its
            // table is not the graph's.
            all_rows ? cyxwiz::PreparedDataKey{} : prepared_key,
            std::move(on_missing_values),
            marked ? marked->launch_ended : nullptr);
        if (rebuild_asked) RequestGraphMaterializationRebuild(true);

        // Started: the launch task checks the data, then prepares and
        // dispatches (the Dashboard shows itself once the check passes).
        if (launch_result.started && marked) {
            marked_launch_.reset();  // the preparation runs, then its dispatch
            spdlog::info("{} started", marked->what);
        } else if (launch_result.started) {
            spdlog::info("Training launch queued");
        } else {
            compile_result_success_ = false;
            compile_result_issues_.clear();

            cyxwiz::ValidationIssue issue;
            issue.level = cyxwiz::IssueLevel::Error;
            const std::string detail = launch_result.status_detail.empty()
                ? launch_result.error_message
                : launch_result.status_detail;
            issue.message = launch_result.status_title.empty() ? detail
                                                               : launch_result.status_title + ": " + detail;
            issue.error_code = cyxwiz::errors::Training::InvalidTrainingSetup;
            compile_result_issues_.push_back(std::move(issue));
            blocked("the training launch was refused");
        }

    } catch (const std::exception& e) {
        spdlog::error("StartTrainingFromGraph exception: {}", e.what());
    } catch (...) {
        spdlog::error("StartTrainingFromGraph unknown exception");
    }
}

// ---------------------------------------------------------------------------
// Compile Graph (dry-run) - validates and compiles the node graph without
// starting training, then shows the result in a modal popup. Lets users catch
// config errors before committing to a full training run.
// ---------------------------------------------------------------------------

void MainWindow::CompileGraphAndReport() {
    if (!node_editor_) {
        compile_result_success_ = false;
        compile_result_has_config_ = false;
        compile_result_backend_placements_.clear();
        compile_result_issues_ = {{cyxwiz::IssueLevel::Error, -1, "", "The node editor is not available.",
                                   cyxwiz::errors::Ui::InvalidWorkflowState}};
        ShowCompileReport(cyxwiz::compile_report::Mode::Compile);
        return;
    }

    BuildCompileResult(node_editor_->GetNodes(), node_editor_->GetLinks());
    ShowCompileReport(cyxwiz::compile_report::Mode::Compile);
}

void MainWindow::LocalDebugGraphAndReport() {
    if (!node_editor_ || !studio_debugger_panel_) {
        compile_result_success_ = false;
        compile_result_has_config_ = false;
        compile_result_backend_placements_.clear();
        compile_result_issues_ = {{cyxwiz::IssueLevel::Error, -1, "",
                                   "The node editor or the Studio Debugger is not available.",
                                   cyxwiz::errors::Ui::InvalidWorkflowState}};
        ShowCompileReport(cyxwiz::compile_report::Mode::DebugBlocked);
        return;
    }

    // An RL graph has no batch to debug: Train runs its PPO (TOFIX195 S4.3)
    const auto& graph = node_editor_->GetNodes();
    if (cyxwiz::language_graph::Present(graph)) {
        const auto& links = node_editor_->GetLinks();
        BuildCompileResult(graph, links);
        std::string reason;
        if (!compile_result_success_ || !cyxwiz::language_graph::panel::Start(graph, links,
                cyxwiz::ProjectManager::Instance().GetProjectRoot(), reason, {}, true, cyxwiz::ModelGraphHash(graph, links)))
            ShowCompileReport(cyxwiz::compile_report::Mode::DebugBlocked, reason);
        return;
    }
    if (std::any_of(graph.begin(), graph.end(), [](const MLNode& n) { return cyxwiz::IsRLGraphNode(n.type); })) {
        compile_result_success_ = false;
        compile_result_has_config_ = false;
        compile_result_backend_placements_.clear();
        compile_result_issues_ = {{cyxwiz::IssueLevel::Info, -1, "",
                                   "Local Debug runs one batch of a model trained on data. An RL graph has no batch: "
                                   "Train runs its PPO, and the RL Training Dashboard shows each update.",
                                   cyxwiz::errors::Ui::InvalidWorkflowState}};
        ShowCompileReport(cyxwiz::compile_report::Mode::DebugBlocked);
        return;
    }

    // F6 runs Local Debug through the Studio Debugger's background run path
    // (compile gate, preflight, the picked sample), with progress and Stop.
    // The staleness cache is updated by the run-completed callback.
    studio_debugger_panel_->Show();
    if (!studio_debugger_panel_->StartRun(cyxwiz::StudioDebuggerRunMode::LocalDebug, 0)) {
        spdlog::info("LocalDebugGraphAndReport: a Studio Debugger run is already active");
    }
}

void MainWindow::RecordArtifactConsistencyTrace(
    const cyxwiz::DebugArtifactConsistencyInput& input) {
    if (!studio_debugger_panel_) {
        return;
    }

    cyxwiz::DebugExportCorrelationTracer tracer;
    const std::string run_id = MakeArtifactRunId(
        input.action, input.graph_hash);
    cyxwiz::DebugTraceRecord trace = tracer.BuildConsistencyTrace(
        run_id, input);

    cyxwiz::StudioDebuggerSnapshot session;
    session.run_id = run_id;
    session.graph_hash = input.graph_hash;
    session.success = trace.payload.value("success", false);
    const std::string outcome = trace.payload.value(
        "consistency_outcome", std::string{"unobserved"});
    session.failure_summary = session.success
        ? std::string{}
        : std::string("Artifact consistency outcome: ") + outcome;
    session.graph_summary =
        std::string("Artifact consistency outcome: ") + outcome;
    session.sample_summary = input.action + ": " + input.artifact_path;
    session.issues = trace.issues;
    session.traces.push_back(trace);
    session.studio_events.push_back({
        run_id,
        NowLocalTimestampForDebugStore(),
        input.graph_hash,
        -1,
        input.action.rfind("import", 0) == 0
            ? "Model.ImportConsistency"
            : "Model.ExportConsistency",
        session.success ? "completed" : "failed",
        input.operation_status
    });

    cyxwiz::DebugRecommendationEngine recommendation_engine;
    session.recommendations = recommendation_engine.Build(
        session.traces,
        session.issues,
        session.smoke_result,
        session.last_run,
        session.training_trace);

    cyxwiz::DebugRunStoreRecord record;
    record.summary.run_id = run_id;
    record.summary.timestamp = NowLocalTimestampForDebugStore();
    record.summary.graph_hash = input.graph_hash;
    record.summary.success = session.success;
    record.summary.summary = session.graph_summary;
    record.issues = session.issues;
    record.traces = session.traces;
    record.studio_events = session.studio_events;
    record.recommendations = session.recommendations;
    if (!cyxwiz::DebugRunStore::Save(record)) {
        spdlog::warn(
            "Failed to persist artifact consistency run {}", run_id);
    }
    // History is scoped by the panel when the run is published.
    studio_debugger_panel_->SetSession(std::move(session));
    studio_debugger_panel_->Show();
}

bool MainWindow::BuildStudioDebuggerSession(cyxwiz::StudioDebuggerSnapshot& session,
                                            cyxwiz::StudioDebuggerRunMode mode,
                                            int sample_index) {
    if (!node_editor_) {
        session = cyxwiz::StudioDebuggerSnapshot{};
        session.failure_summary = "Node editor is not available.";
        return false;
    }

    auto nodes = node_editor_->GetNodes();
    auto links = node_editor_->GetLinks();
    return BuildStudioDebuggerSessionFromSnapshot(
        session, mode, sample_index, std::move(nodes), std::move(links));
}

bool MainWindow::BuildStudioDebuggerSessionFromSnapshot(
    cyxwiz::StudioDebuggerSnapshot& session,
    cyxwiz::StudioDebuggerRunMode mode,
    int sample_index,
    std::vector<MLNode> nodes,
    std::vector<NodeLink> links,
    int explain_node_id,
    const cyxwiz::StudioDebuggerRunControl* control,
    const cyxwiz::StudioDebuggerRunInputs* inputs) {
    const auto* node_positions = inputs ? &inputs->node_positions : nullptr;
    session = cyxwiz::StudioDebuggerSnapshot{};
    const auto run_started = std::chrono::steady_clock::now();
    session.mode = mode;
    // Planned as if Smoke were available; the real capability is known
    // once Compile reports the graph's data domain.
    cyxwiz::SmokeCapability planned_smoke;
    planned_smoke.supported = true;
    const bool pipeline = inputs && inputs->check_pipeline && explain_node_id < 0 &&
        mode == cyxwiz::StudioDebuggerRunMode::Preflight;
    const int target = inputs ? std::clamp(inputs->smoke_target, 1, 128) : 100;
    session.smoke_result.requested_samples = target;
    session.steps = cyxwiz::PlanStudioDebuggerSteps(mode, planned_smoke, pipeline);
    bool stopped = false;
    auto step_started = std::chrono::steady_clock::now();
    auto find_step = [&session](const char* id) -> cyxwiz::StudioDebuggerStep* {
        for (auto& step : session.steps) {
            if (step.id == id) return &step;
        }
        return nullptr;
    };
    auto report_progress = [&session, control](const std::string& running) {
        if (!control || !control->on_progress) return;
        size_t done = 0;
        for (const auto& step : session.steps) {
            if (step.state != cyxwiz::StudioDebuggerStepState::Pending &&
                step.state != cyxwiz::StudioDebuggerStepState::Running) {
                ++done;
            }
        }
        const float progress = session.steps.empty()
            ? 0.0f : static_cast<float>(done) / static_cast<float>(session.steps.size());
        control->on_progress(session.steps, running, progress);
    };
    auto begin_step = [&](const char* id) {
        step_started = std::chrono::steady_clock::now();
        if (auto* step = find_step(id)) {
            step->state = cyxwiz::StudioDebuggerStepState::Running;
            report_progress(step->name);
        }
    };
    auto end_step = [&](const char* id, cyxwiz::StudioDebuggerStepState state,
                        const std::string& detail) {
        if (auto* step = find_step(id)) {
            step->state = state;
            if (!detail.empty()) step->detail = detail;
            step->seconds = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - step_started).count();
            report_progress("");
        }
    };
    auto stop_requested = [&]() {
        if (!stopped && control && control->should_stop && control->should_stop()) {
            stopped = true;
        }
        return stopped;
    };
    // Outcome from the steps, never from the last stage that ran.
    auto finalize_outcome = [&]() {
        for (auto& step : session.steps) {
            if (step.state == cyxwiz::StudioDebuggerStepState::Running) {
                step.state = stopped ? cyxwiz::StudioDebuggerStepState::Stopped
                                     : cyxwiz::StudioDebuggerStepState::Failed;
            } else if (step.state == cyxwiz::StudioDebuggerStepState::Pending) {
                step.state = cyxwiz::StudioDebuggerStepState::Skipped;
            }
        }
        const bool has_warnings = std::any_of(
            session.issues.begin(), session.issues.end(),
            [](const cyxwiz::ValidationIssue& issue) {
                return issue.level != cyxwiz::IssueLevel::Info;
            });
        session.outcome = cyxwiz::AggregateStudioDebuggerOutcome(
            session.steps, stopped, has_warnings);
        session.success = session.outcome == cyxwiz::StudioDebuggerOutcome::Passed ||
            session.outcome == cyxwiz::StudioDebuggerOutcome::NeedsAttention;
        if (session.success) {
            session.failure_summary.clear();
        } else if (session.failure_summary.empty()) {
            if (stopped) {
                session.failure_summary = "Stopped before all steps finished.";
            }
            for (const auto& step : session.steps) {
                if (!session.failure_summary.empty()) break;
                if ((step.state == cyxwiz::StudioDebuggerStepState::Failed ||
                     step.state == cyxwiz::StudioDebuggerStepState::Unsupported) &&
                    step.required) {
                    session.failure_summary = step.detail.empty()
                        ? step.name + " did not pass." : step.detail;
                }
            }
        }
        session.duration_seconds = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - run_started).count();
    };

    session.node_count = nodes.size();
    session.link_count = links.size();
    if (inputs) session.node_groups = inputs->node_groups;
    session.graph_hash = cyxwiz::ModelGraphHash(nodes, links);
    if (inputs) {
        auto graph = cyxwiz::RecordStudioGraph(inputs->project_root, session.graph_hash, nodes, links);
        for (auto& node : graph.nodes) {
            if (auto it = inputs->node_positions.find(node.id); it != inputs->node_positions.end()) {
                node.x = it->second.first;
                node.y = it->second.second;
            }
        }
        session.studio_graph = graph.Encode();
    }
    session.run_id = MakeDebuggerRunId(session.graph_hash);
    const bool run_full = mode == cyxwiz::StudioDebuggerRunMode::FullWorkflow;
    bool run_local_debug = run_full || mode == cyxwiz::StudioDebuggerRunMode::LocalDebug;
    const bool run_smoke = run_full || mode == cyxwiz::StudioDebuggerRunMode::SmokeRun;
    const bool run_runtime = run_full || mode == cyxwiz::StudioDebuggerRunMode::RuntimeTrace;

    const char* mode_name = "FullWorkflow";
    switch (mode) {
        case cyxwiz::StudioDebuggerRunMode::FullWorkflow: mode_name = "FullWorkflow"; break;
        case cyxwiz::StudioDebuggerRunMode::Preflight: mode_name = "Preflight"; break;
        case cyxwiz::StudioDebuggerRunMode::LocalDebug: mode_name = "LocalDebug"; break;
        case cyxwiz::StudioDebuggerRunMode::SmokeRun: mode_name = "SmokeRun"; break;
        case cyxwiz::StudioDebuggerRunMode::RuntimeTrace: mode_name = "RuntimeTrace"; break;
    }
    const size_t selected_sample_index = static_cast<size_t>(std::max(0, sample_index));
    cyxwiz::DebugSession debug_session = cyxwiz::DebugSessionManager::StartSession(
        session.run_id, mode_name, session.graph_hash, nodes, links, selected_sample_index);
    session.traces = debug_session.traces;
    session.studio_events = debug_session.studio_events;
    // Canvas positions let the debugger lay the graph out like the canvas.
    if (node_positions && !node_positions->empty()) {
        for (auto& trace : session.traces) {
            if (trace.phase != "GraphSnapshot" || !trace.payload.contains("nodes") ||
                !trace.payload["nodes"].is_array()) {
                continue;
            }
            for (auto& node : trace.payload["nodes"]) {
                const auto position = node_positions->find(node.value("id", -1));
                if (position != node_positions->end()) {
                    node["x"] = position->second.first;
                    node["y"] = position->second.second;
                }
            }
        }
    }
    session.sample_summary = run_local_debug ? "Local Debug item " + std::to_string(selected_sample_index)
                                             : cyxwiz::DebuggerRunScope(session);
    // tofix96: training evidence is this run's execution truth only while
    // that training is live. A finished run is shown as historical and does
    // not feed this run's execution summary, analyzers or recommendations
    // (Runtime Trace inspects it on purpose, so it may analyze it).
    auto training_trace = cyxwiz::TrainingTraceCollector::LatestTrace();
    if (training_trace.available) {
        session.training_trace = std::move(training_trace);
        const bool live = cyxwiz::IsTrainingTraceLive(
            session.training_trace,
            cyxwiz::TrainingManager::Instance().IsTrainingActive() || cyxwiz::TrainingActivity::RLActive());
        session.training_trace_historical = !live;
        if (live) {
            session.execution =
                cyxwiz::MakeDebugRunExecutionSummary(
                    session.training_trace,
                    mode == cyxwiz::StudioDebuggerRunMode::RuntimeTrace);
        }
    }
    const cyxwiz::TrainingTraceSummary no_training_evidence;
    const bool use_training_evidence = !session.training_trace_historical ||
        mode == cyxwiz::StudioDebuggerRunMode::RuntimeTrace;
    auto training_evidence = [&]() -> const cyxwiz::TrainingTraceSummary& {
        return use_training_evidence ? session.training_trace : no_training_evidence;
    };
    const cyxwiz::CrashRunSummary no_crash_evidence;
    auto crash_evidence = [&]() -> const cyxwiz::CrashRunSummary& {
        return use_training_evidence ? session.last_run : no_crash_evidence;
    };
    if (auto last_run = cyxwiz::CrashRunRecorder::LoadLastRun()) {
        session.last_run = *last_run;
    }
    const std::string& run_id = session.run_id;
    cyxwiz::DebugRunReplayCapsule replay_capsule =
        cyxwiz::MakeDebugRunReplayCapsule(
            debug_session, nullptr, session.execution);
    auto collect_runtime_diagnostics = [&session, &run_id, use_training_evidence]() {
        cyxwiz::RuntimeLogSnapshotRequest request;
        request.limit = cyxwiz::RuntimeLogStore::kDefaultCapacity;
        const auto snapshot =
            cyxwiz::RuntimeLogStore::Instance().Snapshot(request);
        std::vector<cyxwiz::RuntimeLogEvent> events;
        for (const auto& event : snapshot.events) {
            const bool same_debug_run = event.run_id == run_id;
            const bool linked_training_run = use_training_evidence &&
                !session.training_trace.run_id.empty() &&
                event.run_id == session.training_trace.run_id;
            if ((same_debug_run || linked_training_run) &&
                (!event.primary_error_code.empty() ||
                 !event.issue_codes.empty())) {
                events.push_back(event);
            }
        }
        return events;
    };
    auto append_error_timeline =
        [&session, &run_id, &collect_runtime_diagnostics, &crash_evidence]() {
            const bool already_present = std::any_of(
                session.traces.begin(), session.traces.end(),
                [](const cyxwiz::DebugTraceRecord& trace) {
                    return trace.phase == "ErrorCodeTimeline";
                });
            if (already_present) {
                return;
            }
            cyxwiz::DebugErrorCodeTimeline timeline;
            session.traces.push_back(timeline.BuildTrace(
                run_id,
                session.traces,
                collect_runtime_diagnostics(),
                crash_evidence()));
        };
    auto append_training_stall_analysis =
        [&session, &run_id, &training_evidence](
            const cyxwiz::TrainingConfiguration* training_config) {
            const bool already_present = std::any_of(
                session.traces.begin(), session.traces.end(),
                [](const cyxwiz::DebugTraceRecord& trace) {
                    return trace.phase == "TrainingStallAnalysis";
                });
            if (already_present) {
                return;
            }
            cyxwiz::DebugTrainingStallConfigEvidence evidence;
            if (training_config) {
                evidence.learning_rate_available = true;
                evidence.learning_rate = training_config->learning_rate;
            }
            cyxwiz::DebugTrainingStallDetector detector;
            session.traces.push_back(detector.BuildTrace(
                run_id, session.traces, training_evidence(), evidence));
        };
    const cyxwiz::TrainingConfiguration* loss_metric_config = nullptr;
    // The label policy the Local Debug step's loss used (its sample's data):
    // the explainer shows its class weights.
    std::shared_ptr<const cyxwiz::LabelPolicy> loss_metric_labels;
    auto save_session = [&session, &replay_capsule, &loss_metric_config, &loss_metric_labels,
                         &nodes, &finalize_outcome]() {
        finalize_outcome();
        const bool loss_metric_present = std::any_of(
            session.traces.begin(), session.traces.end(),
            [](const cyxwiz::DebugTraceRecord& trace) {
                return trace.phase == "LossMetricExplanation";
            });
        if (loss_metric_config && !loss_metric_present) {
            cyxwiz::DebugLossMetricExplainer explainer;
            session.traces.push_back(explainer.BuildTrace(
                session.run_id, *loss_metric_config, nodes, session.traces, loss_metric_labels.get()));
        }
        const bool has_backend_placements = std::any_of(
            session.traces.begin(), session.traces.end(),
            [](const cyxwiz::DebugTraceRecord& trace) {
                return trace.phase == "BackendPlacement";
            });
        const bool backend_audit_present = std::any_of(
            session.traces.begin(), session.traces.end(),
            [](const cyxwiz::DebugTraceRecord& trace) {
                return trace.phase == "BackendDecisionAudit";
            });
        if (has_backend_placements && !backend_audit_present) {
            cyxwiz::DebugRuntimeBackendClassifier classifier;
            session.traces.push_back(classifier.BuildAuditTrace(
                session.run_id, session.traces, session.execution));
        }
        const bool gradient_health_present = std::any_of(
            session.traces.begin(), session.traces.end(),
            [](const cyxwiz::DebugTraceRecord& trace) {
                return trace.phase == "GradientHealth";
            });
        if (!gradient_health_present) {
            cyxwiz::DebugGradientHealthAnalyzer analyzer;
            session.traces.push_back(analyzer.BuildTrace(
                session.run_id, session.traces));
        }
        const bool lifecycle_present = std::any_of(
            session.traces.begin(), session.traces.end(),
            [](const cyxwiz::DebugTraceRecord& trace) {
                return trace.phase == "TensorLifecycle";
            });
        if (!lifecycle_present) {
            cyxwiz::DebugMemoryOwnershipTracer memory_tracer;
            session.traces.push_back(
                memory_tracer.BuildTensorLifecycleTrace(
                    session.run_id,
                    session.traces,
                    session.execution));
        }
        session.traces.push_back(
            cyxwiz::BuildStudioDebuggerRunSummaryTrace(session));
        cyxwiz::DebugRunStoreRecord record;
        record.summary.run_id = session.run_id;
        record.summary.timestamp = NowLocalTimestampForDebugStore();
        record.summary.graph_hash = session.graph_hash;
        record.summary.studio_graph = session.studio_graph;
        record.summary.success = session.success;
        record.summary.summary = cyxwiz::DebuggerRunScope(session) + ": " +
            cyxwiz::StudioDebuggerOutcomeLabel(session.outcome);
        if (!session.failure_summary.empty()) record.summary.summary += " · " + session.failure_summary;
        record.summary.execution = session.execution;
        record.replay_capsule = replay_capsule;
        record.issues = session.issues;
        record.traces = session.traces;
        record.studio_events = session.studio_events;
        record.recommendations = session.recommendations;
        if (cyxwiz::DebugRunStore::Save(record)) {
            if (session.preparation && !session.preparation->origin.empty() &&
                !cyxwiz::debug_prep::Save(*session.preparation, session.run_id, session.graph_hash))
                spdlog::warn("Studio Debugger: could not save preparation for {}", session.run_id);
            if (!session.smoke_result.images.empty() && !session.smoke_result.SaveGallery(session.run_id))
                spdlog::warn("Studio Debugger: could not save first-batch previews for {}", session.run_id);
        }
        // The panel refreshes history using the active project on completion.
    };

    session.studio_events.push_back({
        run_id,
        NowLocalTimestampForDebugStore(),
        session.graph_hash,
        -1,
        "StudioDebugger.Run",
        "started",
        std::string("Studio Debugger started mode: ") + mode_name
    });

    if (mode == cyxwiz::StudioDebuggerRunMode::RuntimeTrace) {
        begin_step("runtime");
        cyxwiz::DebugRecommendationEngine recommendation_engine;
        cyxwiz::DebugSlowPathDetector slow_path_detector;
        session.traces.push_back(slow_path_detector.BuildTrace(
            run_id, session.traces, training_evidence()));
        append_training_stall_analysis(nullptr);
        append_error_timeline();
        session.recommendations = recommendation_engine.Build(
            session.traces, session.issues, session.smoke_result,
            crash_evidence(), training_evidence());
        const auto runtime = cyxwiz::RuntimeCoverage(session.training_trace, session.training_trace_historical,
                                                      !session.last_run.run_id.empty());
        end_step("runtime", runtime.state, runtime.detail);
        session.graph_summary = runtime.detail;
        save_session();
        return true;
    }

    cyxwiz::TrainingConfiguration config;
    bool compile_success = false;
    bool compile_completed = false;
    std::string compile_summary;
    begin_step("compile");
    try {
        cyxwiz::GraphCompiler compiler;
        config = compiler.Compile(nodes, links);
        compile_completed = true;
        session.graph_domain = cyxwiz::StudioDebuggerDomainLabel(config.preprocessing_domain);
        session.issues = config.issues;
        compile_success = config.is_valid;
        if (compile_success) {
            loss_metric_config = &config;
        }

        std::ostringstream out;
        out << "Layers:          " << config.layers.size() << "\n";
        out << "Input size:      " << config.input_size << "\n";
        out << "Output size:     " << config.output_size << "\n";
        out << "Batch size:      " << config.batch_size << "\n";
        out << "Dataset:         " << (config.dataset_name.empty() ? "(none)" : config.dataset_name) << "\n";
        out << "Issues:          " << config.issues.size() << "\n";
        compile_summary = out.str();
        session.graph_summary = compile_summary;
    } catch (const std::exception& e) {
        session.failure_summary = std::string("Compile threw: ") + e.what();
        session.success = false;
        session.issues.push_back({
            cyxwiz::IssueLevel::Error,
            -1,
            "",
            session.failure_summary,
            cyxwiz::errors::Compiler::InvariantViolation
        });
        compile_summary = session.failure_summary;
    }

    replay_capsule = cyxwiz::MakeDebugRunReplayCapsule(
        debug_session,
        &config,
        session.execution,
        run_smoke ? target : 0);

    cyxwiz::DebugTraceRecord compile_trace = cyxwiz::DebugNodeTraceContract::Make(
        run_id,
        -1,
        "GraphCompiler",
        "Compile",
        "Compile",
        cyxwiz::DebugTraceRole::CompileArtifact,
        {},
        {},
        "graph",
        "GraphCompiler",
        compile_success ? "passed" : "failed");
    compile_trace.issues = session.issues;
    compile_trace.payload["success"] = compile_success;
    compile_trace.payload["node_count"] = nodes.size();
    compile_trace.payload["link_count"] = links.size();
    cyxwiz::DebugNodeTraceContract::AttachIssueSummary(compile_trace, session.issues);
    cyxwiz::DebugNodeTraceContract::AttachDiagnosticContext(
        compile_trace,
        "compile",
        "GraphCompiler",
        "cyxwiz-engine/src/core/graph_compiler.cpp",
        "cyxwiz::GraphCompiler::Compile");
    compile_trace.payload["summary"] = compile_summary;
    session.traces.push_back(std::move(compile_trace));

    if (!config.backend_placements.empty()) {
        cyxwiz::DebugRuntimeBackendClassifier backend_classifier;
        for (const auto& placement : config.backend_placements) {
            session.traces.push_back(backend_classifier.BuildPlacementTrace(
                run_id, session.graph_hash, placement));
        }
        session.studio_events.push_back({
            run_id, NowLocalTimestampForDebugStore(), session.graph_hash, -1,
            "BackendPlacementAudit", "captured",
            "Captured " + std::to_string(config.backend_placements.size()) +
                " compiler placement decision(s); actual runtime backend "
                "remains unobserved without same-run execution evidence."
        });
    }

    auto append_node_explanation =
        [&session, &run_id, &nodes, &links, explain_node_id](
            const cyxwiz::TrainingConfiguration* explanation_config) {
            if (explain_node_id < 0) {
                return;
            }
            const auto node_it = std::find_if(
                nodes.begin(), nodes.end(),
                [explain_node_id](const MLNode& node) {
                    return node.id == explain_node_id;
                });
            if (node_it == nodes.end()) {
                return;
            }
            std::string node_type = node_it->name;
            if (const auto* metadata =
                    cyxwiz::NodeMetadataRegistry::Instance().GetMetadata(
                        node_it->type)) {
                node_type = metadata->name;
            }
            cyxwiz::DebugNodeInspector inspector;
            session.traces.push_back(inspector.BuildExplanationTrace(
                run_id,
                session.graph_hash,
                *node_it,
                node_type,
                explanation_config,
                nodes,
                links,
                session.traces,
                session.issues,
                session.recommendations));
            session.studio_events.push_back({
                run_id,
                NowLocalTimestampForDebugStore(),
                session.graph_hash,
                explain_node_id,
                "StudioDebugger.ExplainNode",
                "captured",
                "Captured node explanation from the frozen debug snapshot."
            });
        };

    if (!compile_success) {
        session.success = false;
        if (session.failure_summary.empty()) {
            session.failure_summary = "Compile gate failed.";
        }
        end_step("compile", cyxwiz::StudioDebuggerStepState::Failed,
                 session.failure_summary);
        session.studio_events.push_back({
            run_id, NowLocalTimestampForDebugStore(), session.graph_hash, -1,
            "Compile", "failed", session.failure_summary
        });
        if (explain_node_id >= 0) {
            cyxwiz::DebugRecommendationEngine recommendation_engine;
            session.recommendations = recommendation_engine.Build(
                session.traces, session.issues, session.smoke_result,
                crash_evidence(), training_evidence());
        }
        append_error_timeline();
        append_node_explanation(compile_completed ? &config : nullptr);
        save_session();
        return false;
    }
    session.studio_events.push_back({
        run_id, NowLocalTimestampForDebugStore(), session.graph_hash, -1,
        "Compile", "passed", "Graph compiled."
    });
    end_step("compile", cyxwiz::StudioDebuggerStepState::Passed,
             std::to_string(config.layers.size()) + " layers, " +
                 session.graph_domain + " data");
    // Smoke capability from the compiled domain, before Smoke is dispatched.
    const cyxwiz::SmokeCapability smoke_capability =
        cyxwiz::CompiledSmokeCapability(config);
    if (run_local_debug && !smoke_capability.local_supported) {
        auto* local = find_step("local_debug");
        local->state = cyxwiz::StudioDebuggerStepState::Unsupported;
        local->detail = cyxwiz::OneLossFeatureRefusal(config, "Local Debug");
        local->required = !run_full;
        run_local_debug = false;
    }
    if (auto* smoke_step = find_step("smoke"); smoke_step && !smoke_capability.supported) {
        smoke_step->state = cyxwiz::StudioDebuggerStepState::Unsupported;
        smoke_step->detail = smoke_capability.reason + " " + smoke_capability.alternative;
        if (run_full) {
            smoke_step->required = false;
        }
    }
    auto finish_stopped = [&]() {
        session.studio_events.push_back({
            run_id, NowLocalTimestampForDebugStore(), session.graph_hash, -1,
            "StudioDebugger.Run", "stopped", "Stopped by the user."
        });
        append_error_timeline();
        save_session();
        return false;
    };
    if (stop_requested()) {
        return finish_stopped();
    }
    begin_step("preflight");

    cyxwiz::PreflightValidator preflight_validator;
    session.preflight = preflight_validator.Validate(config, nodes, links, session.graph_hash);
    session.preflight_summary = session.preflight.summary;
    cyxwiz::DebugTraceRecord preflight_trace = cyxwiz::DebugNodeTraceContract::Make(
        run_id,
        -1,
        "PreflightValidator",
        "Preflight",
        "Preflight",
        session.preflight.ready
            ? cyxwiz::DebugTraceRole::CompileArtifact
            : cyxwiz::DebugTraceRole::Warning,
        {},
        {},
        "graph",
        "PreflightValidator",
        session.preflight.ready ? "ready" : "blocked");
    preflight_trace.issues = session.preflight.issues;
    preflight_trace.payload["ready"] = session.preflight.ready;
    preflight_trace.payload["success"] = session.preflight.ready;
    cyxwiz::DebugNodeTraceContract::AttachIssueSummary(preflight_trace, session.preflight.issues);
    cyxwiz::DebugNodeTraceContract::AttachDiagnosticContext(
        preflight_trace,
        "preflight",
        "PreflightValidator",
        "cyxwiz-engine/src/core/preflight_validator.cpp",
        "cyxwiz::PreflightValidator::Validate");
    preflight_trace.payload["summary"] = session.preflight.summary;
    session.traces.push_back(std::move(preflight_trace));
    session.studio_events.push_back({
        run_id, NowLocalTimestampForDebugStore(), session.graph_hash, -1,
        "Preflight", session.preflight.ready ? "ready" : "blocked",
        session.preflight.ready ? "Preflight checks passed." : "Preflight reported blocking issues."
    });
    end_step("preflight",
             session.preflight.ready ? cyxwiz::StudioDebuggerStepState::Passed
                                     : cyxwiz::StudioDebuggerStepState::Failed,
             session.preflight.ready ? std::string{}
                                     : "Preflight reported blocking issues.");

    if (stop_requested()) return finish_stopped();
    // The prepared-data cache and project folders Train uses: Smoke Run and
    // Local Debug's picked sample run the data steps with them.
    auto step_cache_config = GraphMaterializationCacheConfig(inputs ? inputs->project_root : std::filesystem::path{});
    if (inputs && inputs->rebuild_prepared_data) {
        step_cache_config.mode = cyxwiz::MaterializationCacheMode::Rebuild;
    }
    cyxwiz::StepRunRoots step_roots;
    {
        auto& project = cyxwiz::ProjectManager::Instance();
        step_roots = {inputs ? inputs->project_root.string() : project.GetProjectRoot(),
                      project.GetArtifactsPath(), project.GetExportsPath(), project.GetIngestionCachePath()};
    }

    session.preparation = std::make_shared<cyxwiz::debug_prep::History>();
    const auto run_batches = [&](bool prepare_only) {
        const char* id = prepare_only ? "pipeline" : "smoke";
        const char* phase = prepare_only ? "DataPipeline" : "SmokeRun";
        begin_step(id);
        cyxwiz::SmokeRunOptions options;
        options.cache_config = step_cache_config;
        options.roots = step_roots;
        options.pipeline_only = prepare_only;
        options.preparation = session.preparation.get();
        options.should_stop = stop_requested;
        cyxwiz::SmokeRunResult result;
        try {
            result = cyxwiz::SmokeRunExecutor{}.Run(config, nodes, links, run_id, target, options);
        } catch (const std::exception& e) {
            result.supported = true;
            result.requested_samples = target;
            result.stopped = stop_requested();
            result.summary = result.stopped ? "Stopped during preparation." : e.what();
            if (!result.stopped) result.issues.push_back({cyxwiz::IssueLevel::Error, config.data_source_node_id,
                phase, result.summary, cyxwiz::errors::Training::TrainingExecutionFailed});
        }
        session.traces.insert(session.traces.end(), std::make_move_iterator(result.traces.begin()),
                              std::make_move_iterator(result.traces.end()));
        result.traces.clear();
        session.issues.insert(session.issues.end(), result.issues.begin(), result.issues.end());
        using State = cyxwiz::StudioDebuggerStepState;
        const auto state = result.stopped ? State::Stopped : !result.supported ? State::Unsupported :
                           result.success ? State::Passed : State::Failed;
        session.studio_events.push_back({run_id, NowLocalTimestampForDebugStore(), session.graph_hash,
            config.data_source_node_id, phase, cyxwiz::StudioDebuggerStepStateKey(state), result.summary});
        end_step(id, state, result.summary);
        if (!prepare_only) session.smoke_result = std::move(result);
    };
    if (pipeline && session.preflight.ready) run_batches(true);
    if (!session.preflight.ready || mode == cyxwiz::StudioDebuggerRunMode::Preflight) {
        if (!session.preflight.ready) {
            for (auto& step : session.steps) {
                if (step.state == cyxwiz::StudioDebuggerStepState::Pending && step.id != "runtime")
                    step.detail = "Blocked by Preflight.";
            }
            if (run_runtime) {
                begin_step("runtime");
                const auto runtime = cyxwiz::RuntimeCoverage(session.training_trace, session.training_trace_historical,
                                                              !session.last_run.run_id.empty());
                end_step("runtime", runtime.state, runtime.detail);
            }
        }
        session.failure_summary = session.preflight.ready ? "" : "Preflight reported issues.";
        append_training_stall_analysis(&config);
        cyxwiz::DebugRecommendationEngine recommendation_engine;
        session.recommendations = recommendation_engine.Build(
            session.traces, session.issues, session.smoke_result,
            crash_evidence(), training_evidence());
        append_error_timeline();
        append_node_explanation(&config);
        save_session();
        return session.success;
    }

    if (stop_requested()) {
        return finish_stopped();
    }
    const auto trace_preprocessing = [&](const cyxwiz::DebugSample* sample) {
        if (config.dataset_name.empty()) return;
        auto arrow_dataset = cyxwiz::DataRegistry::Instance().GetArrowDataset(
            config.dataset_name);
        if (arrow_dataset) {
            cyxwiz::DebugOperatorTraceProducer operator_trace_producer;
            auto operator_traces = operator_trace_producer.TracePreprocessingGraph(
                run_id,
                nodes,
                links,
                arrow_dataset->GetArrowTable(),
                config.dataset_name,
                selected_sample_index, 32,
                sample && sample->table_split ? &*sample->table_split : nullptr,
                sample && sample->prepared_table ? &*sample->prepared_table : nullptr,
                session.preparation.get());
            const bool has_operator_traces = !operator_traces.empty();
            session.traces.insert(
                session.traces.end(),
                std::make_move_iterator(operator_traces.begin()),
                std::make_move_iterator(operator_traces.end()));
            if (has_operator_traces) {
                session.studio_events.push_back({
                    run_id, NowLocalTimestampForDebugStore(), session.graph_hash, -1,
                    "OperatorPreprocessingTrace", "captured",
                    "Captured Arrow preprocessing trace."
                });
            }
        }
    };
    // Local Debug observes the split when it prepares the selected sample.
    if (run_smoke && !run_local_debug) trace_preprocessing(nullptr);
    if (run_smoke && smoke_capability.supported) run_batches(false);
    if (run_local_debug && stop_requested()) {
        return finish_stopped();
    }

    if (run_local_debug) begin_step("local_debug");
    if (run_local_debug) try {
        // The debugger continues to use the compiled configuration for
        // explanations, stall analysis, replay metadata, and persistence
        // after Local Debug completes. Preserve that session source of truth;
        // this once-per-debug-run copy is outside training hot loops.
        // The picked sample, prepared as validation sees it (TOFIX178 6.0b);
        // a synthetic one when its data kind cannot hand an item over yet.
        // The model is built from the configuration reconciled to that data.
        cyxwiz::TrainingConfiguration debug_config = config;
        const auto studio_debugger = inputs && inputs->capture_settings
                                         ? *inputs->capture_settings
                                         : cyxwiz::core::EngineConfig::Instance().GetStudioDebugger();
        auto capture = LayerCaptureFor(studio_debugger, false);
        if (capture && inputs) {
            auto& selection = capture->selection;
            selection = inputs->capture_selection;
            const auto owner = cyxwiz::StudioProjectKey(inputs->project_root);
            if (selection.revision != session.graph_hash || selection.project != owner) selection.stars.clear();
            selection.project = owner;
            selection.revision = session.graph_hash;
        }
        cyxwiz::DebugSampleRequest sample_request;
        sample_request.index = selected_sample_index;
        if (capture) sample_request.count = cyxwiz::layer_capture::CaptureSamples(studio_debugger);
        sample_request.nodes = &nodes;
        sample_request.links = &links;
        sample_request.roots = step_roots;
        sample_request.cache_config = step_cache_config;
        sample_request.preparation = session.preparation.get();
        sample_request.stop = [&stop_requested]() { return stop_requested(); };
        const auto sample = cyxwiz::MakeDebugSample(debug_config, sample_request);
        if (stop_requested()) return finish_stopped();
        trace_preprocessing(&sample);
        const auto& prep = *session.preparation;
        if (prep.normalize >= 0 && prep.At(selected_sample_index) &&
            std::any_of(prep.columns.begin(), prep.columns.end(), [](const auto& column) { return column.normalized; })) {
            auto trace = cyxwiz::DebugNodeTraceContract::Make(
                run_id, prep.normalize, debug_config.preprocessing.norm_node_name, "Normalize", "Normalize",
                cyxwiz::DebugTraceRole::PreprocessingOutput, {}, {}, "rows", "Validation batcher", "ok");
            trace.payload["selected_sample_index"] = selected_sample_index;
            trace.payload["fit_rows"] = prep.fitted;
            trace.payload["message"] = "Inspect normalization, scale and offset in Runtime > Data preparation.";
            session.traces.push_back(std::move(trace));
        }
        cyxwiz::DebugExecutor exe(sample.ok() ? debug_config : config);
        if (sample.ok() && sample.named_sample) {
            exe.SetNamedSample(sample.named_sample, sample.description);
            session.sample_facts.item_names = sample.item_names;
        } else if (sample.ok()) {
            exe.SetInputSample(sample.features, sample.labels, sample.description, sample.label_policy);
            loss_metric_labels = sample.label_policy;
            // The items' names, labels and classes, and how the output reads,
            // for the layer views (a few labels: one small read).
            auto& facts = session.sample_facts;
            facts.item_names = sample.item_names;
            if (!cyxwiz::UsesTimeToEventTargets(debug_config)) {
                facts.class_names = sample.class_names;
                facts.output_rule = cyxwiz::layer_view::OutputRuleKey(OutputRuleFor(debug_config));
                try {
                    facts.labels = cyxwiz::layer_view::ItemLabels(cyxwiz::layer_view::ReadValues(sample.labels),
                                                                  sample.labels.Shape());
                } catch (const std::exception& e) {
                    spdlog::debug("Local Debug: the sample's labels were not read: {}", e.what());
                }
            }
        }
        if (capture) {
            if (sample.ok() && !sample.item_names.empty()) capture->samples = sample.item_names.size();
            exe.SetLayerCapture(*capture);
        }
        session.debug_result = exe.Run();
        if (const auto& layers = session.debug_result.layer_capture) {
            std::string error;
            if (cyxwiz::SaveLayerCapture(*layers, run_id, cyxwiz::kLocalDebugCaptureLabel, &error)) {
                cyxwiz::ProtectOpenCapture(run_id, layers);
                spdlog::debug("Local Debug: layer capture saved ({} layers, {:.1f} MB{})", layers->Layers().size(),
                              layers->BytesHeld() / 1048576.0,
                              layers->Truncated() ? ", over the budget: some tensors left out" : "");
                cyxwiz::PruneLayerCaptures(static_cast<size_t>(studio_debugger.keep_capture_runs),
                                           layers->Options().selection.project, run_id);
            } else {
                spdlog::warn("Local Debug: the layer capture was not saved: {}", error);
            }
        }
        // Name what actually ran: the picked item and its split part, or the
        // synthetic stand-in.
        if (!session.debug_result.input_description.empty()) {
            session.sample_summary = "Local Debug · " + session.debug_result.input_description;
        }
        if (!sample.ok()) {
            session.debug_result.issues.push_back(
                {cyxwiz::IssueLevel::Warning, -1, "Local Debug",
                 "Sample " + std::to_string(selected_sample_index) + " could not run (" + sample.unavailable +
                     (cyxwiz::LossComparesRows(config.loss_type)
                          ? "). Select a row with verified peers in one split."
                          : "); Local Debug ran a synthetic sample instead"),
                 cyxwiz::errors::Runtime::UnsupportedNode});
        }
        session.has_debug_result = true;
        session.success = session.debug_result.success;
        session.failure_summary = session.debug_result.failure_summary;

        if (!session.debug_result.issues.empty()) {
            session.issues.insert(
                session.issues.end(),
                session.debug_result.issues.begin(),
                session.debug_result.issues.end());
        }

        if (!session.debug_result.model_build_traces.empty()) {
            cyxwiz::DebugGraphTraceExecutor graph_trace_executor;
            auto model_build_traces = graph_trace_executor.TraceSteps(
                run_id, session.debug_result.model_build_traces);
            session.traces.insert(
                session.traces.end(),
                std::make_move_iterator(model_build_traces.begin()),
                std::make_move_iterator(model_build_traces.end()));
        }

        const bool local_debug_build_failed =
            session.debug_result.reached == cyxwiz::DebugStage::BuildModel &&
            !session.debug_result.success &&
            !session.debug_result.failure_summary.empty();
        if (local_debug_build_failed) {
            cyxwiz::DebugTraceRecord record = cyxwiz::DebugNodeTraceContract::Make(
                run_id,
                -1,
                "LocalDebugBuildModel",
                "BuildModel",
                "BuildModel",
                cyxwiz::DebugTraceRole::Error,
                {},
                {},
                "model",
                "LocalDebug",
                "failed");
            record.payload["build_model_reached"] = true;
            record.payload["success"] = false;
            cyxwiz::DebugNodeTraceContract::AddError(
                record,
                session.debug_result.failure_summary,
                cyxwiz::errors::Training::ModelBuildFailed);
            cyxwiz::DebugNodeTraceContract::AttachDiagnosticContext(
                record,
                "local_debug_build_model",
                "DebugExecutor",
                "cyxwiz-engine/src/core/debug_executor.cpp",
                "cyxwiz::DebugExecutor::Run");
            session.traces.push_back(std::move(record));
        }

        for (const auto& trace : session.debug_result.layer_traces) {
            const bool has_shape_mismatch = trace.has_shape_mismatch();
            cyxwiz::DebugTraceRecord record = cyxwiz::DebugNodeTraceContract::Make(
                run_id,
                trace.node_id,
                trace.name,
                [&trace]() -> std::string {
                    if (const auto* metadata =
                            cyxwiz::NodeMetadataRegistry::Instance().GetMetadata(trace.type)) {
                        return metadata->name;
                    }
                    return "Node type " + std::to_string(static_cast<int>(trace.type));
                }(),
                "Forward",
                cyxwiz::DebugTraceRole::Activation,
                trace.actual_input_shape,
                trace.actual_shape,
                "float32",
                "LocalDebug",
                (trace.has_nan || trace.has_inf) ? "warning" :
                    (has_shape_mismatch ? "shape_mismatch" : "ok"));
            record.duration_ms = trace.forward_ms;
            record.payload["module_index"] = trace.module_index;
            record.payload["compiled_layer_index"] =
                trace.compiled_layer_index;
            record.payload["module_name"] = trace.module_name;
            record.payload["predicted_input_shape"] =
                trace.predicted_input_shape;
            record.payload["actual_input_shape"] =
                trace.actual_input_shape;
            record.payload["input_shape_matches"] =
                trace.input_shape_matches;
            record.payload["predicted_shape"] = trace.predicted_shape;
            record.payload["actual_shape"] = trace.actual_shape;
            record.payload["output_shape_matches"] = trace.shape_matches;
            record.payload["shape_matches"] = trace.shape_matches;
            record.payload["all_shapes_match"] = !has_shape_mismatch;
            record.payload["shape_mismatch_kind"] =
                cyxwiz::ShapeMismatchKindName(trace.shape_mismatch);
            record.payload["is_first_shape_mismatch"] =
                trace.is_first_shape_mismatch;
            record.payload["upstream_node_id"] = trace.upstream_node_id;
            record.payload["upstream_node_name"] =
                trace.upstream_node_name;
            record.payload["has_nan"] = trace.has_nan;
            record.payload["has_inf"] = trace.has_inf;
            cyxwiz::AttachDebugNumericsPayload(
                record, trace.numerics, "activation");
            record.payload["success"] = !has_shape_mismatch &&
                !trace.has_nan && !trace.has_inf;
            if (has_shape_mismatch) {
                record.issues.push_back({
                    cyxwiz::IssueLevel::Warning,
                    trace.node_id,
                    trace.name,
                    std::string(
                        "Local Debug shape differed from compiler prediction") +
                        (trace.is_first_shape_mismatch
                            ? " at the first observed divergence."
                            : "."),
                    cyxwiz::errors::Compiler::TensorShapeMismatch
                });
                record.payload["suggested_fix"] = trace.upstream_node_id >= 0
                    ? "Inspect this node's configured shapes and the recorded "
                      "upstream graph node."
                    : "Inspect this node's configured shapes and the Local "
                      "Debug model input.";
            }
            if (trace.has_nan || trace.has_inf) {
                record.issues.push_back({
                    cyxwiz::IssueLevel::Warning,
                    trace.node_id,
                    trace.name,
                    "Local Debug forward output contained non-finite values.",
                    cyxwiz::errors::Training::TrainingExecutionFailed
                });
            }
            cyxwiz::DebugNodeTraceContract::AttachIssueSummary(record, record.issues);
            cyxwiz::DebugNodeTraceContract::AttachDiagnosticContext(
                record,
                "local_debug_forward",
                "DebugExecutor",
                "cyxwiz-engine/src/core/debug_executor.cpp",
                "cyxwiz::DebugExecutor::Run");
            session.traces.push_back(std::move(record));
        }

        const bool local_debug_forward_failed =
            session.debug_result.reached == cyxwiz::DebugStage::Forward &&
            !session.debug_result.success &&
            !session.debug_result.failure_summary.empty();
        if (local_debug_forward_failed) {
            cyxwiz::DebugTraceRecord record = cyxwiz::DebugNodeTraceContract::Make(
                run_id,
                -1,
                "LocalDebugForward",
                "Forward",
                "Forward",
                cyxwiz::DebugTraceRole::Activation,
                {},
                {},
                "float32",
                "LocalDebug",
                "failed");
            record.payload["forward_reached"] = true;
            record.payload["success"] = false;
            cyxwiz::DebugNodeTraceContract::AddError(
                record,
                session.debug_result.failure_summary,
                cyxwiz::errors::Training::TrainingExecutionFailed);
            cyxwiz::DebugNodeTraceContract::AttachDiagnosticContext(
                record,
                "local_debug_forward",
                "DebugExecutor",
                "cyxwiz-engine/src/core/debug_executor.cpp",
                "cyxwiz::DebugExecutor::Run");
            session.traces.push_back(std::move(record));
        }

        const bool has_local_debug_loss =
            session.debug_result.reached == cyxwiz::DebugStage::Loss ||
            session.debug_result.reached == cyxwiz::DebugStage::Backward ||
            session.debug_result.reached == cyxwiz::DebugStage::OptimizerStep ||
            session.debug_result.reached == cyxwiz::DebugStage::Complete;
        if (has_local_debug_loss) {
            const bool loss_stage_failed =
                session.debug_result.reached == cyxwiz::DebugStage::Loss &&
                !session.debug_result.success &&
                !session.debug_result.failure_summary.empty();
            const auto loss_node = std::find_if(
                nodes.begin(), nodes.end(),
                [&config](const MLNode& node) {
                    return node.id == config.loss_node_id;
                });
            const std::string loss_node_name = loss_node == nodes.end()
                ? config.GetLossName()
                : loss_node->name;
            cyxwiz::DebugTraceRecord record = cyxwiz::DebugNodeTraceContract::Make(
                run_id,
                config.loss_node_id,
                loss_node_name,
                config.GetLossName(),
                "Loss",
                cyxwiz::DebugTraceRole::Loss,
                {},
                {},
                "float32",
                "LocalDebug",
                session.debug_result.loss_finite ? "ok" : "failed");
            session.debug_result.loss_batch.Attach(record);
            if (session.debug_result.loss_batch.rows) {
                record.payload["selected_sample_index"] = selected_sample_index;
                if (sample.table_split) record.payload["selected_part"] = sample.table_split->selected_part;
                record.payload["comparison_item_indices"] = sample.item_indices;
            }
            record.payload["loss"] = session.debug_result.loss_value;
            record.payload["loss_finite"] = session.debug_result.loss_finite;
            record.payload["loss_stage_failed"] = loss_stage_failed;
            record.payload["prediction_shape"] =
                session.debug_result.loss_prediction_shape;
            record.payload["target_shape"] =
                session.debug_result.loss_target_shape;
            record.payload["prediction_target_shape_check_available"] =
                session.debug_result.loss_target_compatibility.available;
            record.payload["prediction_target_shapes_compatible"] =
                session.debug_result.loss_target_compatibility.compatible;
            record.payload["prediction_target_shape_reason"] =
                session.debug_result.loss_target_compatibility.reason;
            record.payload["success"] = session.debug_result.loss_finite && !loss_stage_failed;
            if (!session.debug_result.loss_finite) {
                cyxwiz::DebugNodeTraceContract::AddError(
                    record,
                    loss_stage_failed
                        ? session.debug_result.failure_summary
                        : "Local Debug loss was not finite.",
                    cyxwiz::errors::Training::TrainingExecutionFailed);
            }
            cyxwiz::DebugNodeTraceContract::AttachDiagnosticContext(
                record,
                "local_debug_loss",
                "DebugExecutor",
                "cyxwiz-engine/src/core/debug_executor.cpp",
                "cyxwiz::DebugExecutor::Run");
            session.traces.push_back(std::move(record));
        }

        const bool local_debug_backward_failed =
            session.debug_result.reached == cyxwiz::DebugStage::Backward &&
            !session.debug_result.success &&
            !session.debug_result.failure_summary.empty();
        if (local_debug_backward_failed) {
            cyxwiz::DebugTraceRecord record = cyxwiz::DebugNodeTraceContract::Make(
                run_id,
                -1,
                "LocalDebugBackward",
                "Backward",
                "Backward",
                cyxwiz::DebugTraceRole::Error,
                {},
                {},
                "float32",
                "LocalDebug",
                "failed");
            record.payload["backward_reached"] = true;
            record.payload["success"] = false;
            cyxwiz::DebugNodeTraceContract::AddError(
                record,
                session.debug_result.failure_summary,
                cyxwiz::errors::Training::TrainingExecutionFailed);
            cyxwiz::DebugNodeTraceContract::AttachDiagnosticContext(
                record,
                "local_debug_backward",
                "DebugExecutor",
                "cyxwiz-engine/src/core/debug_executor.cpp",
                "cyxwiz::DebugExecutor::Run");
            session.traces.push_back(std::move(record));
        }

        for (const auto& grad : session.debug_result.grad_norms) {
            const auto& comparison = session.debug_result.loss_batch;
            const bool zero_warning = grad.is_zero && !grad.score_shift && comparison.unavailable.empty();
            cyxwiz::DebugTraceRecord record = cyxwiz::DebugNodeTraceContract::Make(
                run_id,
                grad.node_id,
                grad.node_name.empty() ? grad.param_name : grad.node_name,
                "Parameter",
                "Backward",
                cyxwiz::DebugTraceRole::Gradient,
                {},
                grad.gradient_shape,
                "float32",
                "LocalDebug",
                !grad.has_gradient ? "missing_gradient" :
                    (grad.is_nan ? "nan" : (grad.is_inf ? "inf" : (zero_warning ? "zero" : "ok"))));
            comparison.Attach(record);
            if (grad.score_shift) record.payload["score_shift"] = true;
            if (grad.penalty_only) record.payload["penalty_only"] = true;
            record.payload["l2_norm"] = grad.l2_norm;
            record.payload["gradient_l2_norm"] = grad.l2_norm;
            record.payload["parameter_l2_norm"] =
                grad.parameter_l2_norm;
            record.payload["grad_parameter_ratio"] =
                grad.grad_parameter_ratio;
            record.payload["update_l2_norm"] = grad.update_l2_norm;
            record.payload["update_parameter_ratio"] =
                grad.update_parameter_ratio;
            record.payload["relative_norm_denominator_floor"] =
                cyxwiz::kDebugNormDenominatorFloor;
            record.payload["update_observed"] = grad.update_observed;
            record.payload["parameter_name"] = grad.param_name;
            record.payload["parameter_shape"] = grad.parameter_shape;
            record.payload["gradient_shape"] = grad.gradient_shape;
            record.payload["parameter_gradient_shapes_match"] =
                grad.has_gradient &&
                grad.parameter_shape == grad.gradient_shape;
            record.payload["module_index"] = grad.layer_index;
            record.payload["compiled_layer_index"] =
                grad.compiled_layer_index;
            record.payload["has_gradient"] = grad.has_gradient;
            record.payload["is_nan"] = grad.is_nan;
            record.payload["is_inf"] = grad.is_inf;
            record.payload["is_zero"] = grad.is_zero;
            cyxwiz::AttachDebugNumericsPayload(
                record, grad.numerics, "gradient");
            record.payload["missing_gradient_reason"] =
                grad.missing_gradient_reason;
            record.payload["success"] = grad.has_gradient &&
                !grad.is_nan && !grad.is_inf && !zero_warning;
            if (!grad.has_gradient) {
                record.issues.push_back({
                    cyxwiz::IssueLevel::Warning,
                    grad.node_id,
                    grad.node_name.empty() ? grad.param_name : grad.node_name,
                    grad.missing_gradient_reason,
                    cyxwiz::errors::Training::TrainingExecutionFailed
                });
            } else if (grad.is_nan) {
                record.issues.push_back({
                    cyxwiz::IssueLevel::Warning,
                    grad.node_id,
                    grad.node_name.empty() ? grad.param_name : grad.node_name,
                    "Local Debug gradient norm was NaN.",
                    cyxwiz::errors::Training::TrainingExecutionFailed
                });
            } else if (zero_warning) {
                record.issues.push_back({
                    cyxwiz::IssueLevel::Warning,
                    grad.node_id,
                    grad.node_name.empty() ? grad.param_name : grad.node_name,
                    "Local Debug gradient norm was zero.",
                    cyxwiz::errors::Training::TrainingExecutionFailed
                });
            }
            cyxwiz::DebugNodeTraceContract::AttachIssueSummary(record, record.issues);
            cyxwiz::DebugNodeTraceContract::AttachDiagnosticContext(
                record,
                "local_debug_backward",
                "DebugExecutor",
                "cyxwiz-engine/src/core/debug_executor.cpp",
                "cyxwiz::DebugExecutor::Run");
            session.traces.push_back(std::move(record));
        }
        const bool reached_optimizer_step =
            session.debug_result.reached == cyxwiz::DebugStage::OptimizerStep ||
            session.debug_result.reached == cyxwiz::DebugStage::Complete;
        if (reached_optimizer_step) {
            const bool optimizer_failed =
                session.debug_result.reached == cyxwiz::DebugStage::OptimizerStep &&
                !session.debug_result.success &&
                !session.debug_result.failure_summary.empty();
            cyxwiz::DebugTraceRecord record = cyxwiz::DebugNodeTraceContract::Make(
                run_id,
                -1,
                "LocalDebugOptimizerStep",
                "OptimizerStep",
                "OptimizerStep",
                cyxwiz::DebugTraceRole::OptimizerStep,
                {},
                {},
                "optimizer",
                "LocalDebug",
                optimizer_failed ? "failed" : "ok");
            record.payload["optimizer_step_reached"] = reached_optimizer_step;
            record.payload["success"] = !optimizer_failed;
            if (optimizer_failed) {
                cyxwiz::DebugNodeTraceContract::AddError(
                    record,
                    session.debug_result.failure_summary,
                    cyxwiz::errors::Training::TrainingExecutionFailed);
            }
            cyxwiz::DebugNodeTraceContract::AttachDiagnosticContext(
                record,
                "local_debug_optimizer",
                "DebugExecutor",
                "cyxwiz-engine/src/core/debug_executor.cpp",
                "cyxwiz::DebugExecutor::Run");
            session.traces.push_back(std::move(record));
        }
        session.studio_events.push_back({
            run_id, NowLocalTimestampForDebugStore(), session.graph_hash, -1,
            "LocalDebug", session.debug_result.success ? "passed" : "failed",
            session.debug_result.success ? "Local Debug completed." : session.debug_result.failure_summary
        });

        std::ostringstream out;
        out << session.graph_summary;
        out << "\nDebugger:\n";
        const char* stage_name = "Unknown";
        switch (session.debug_result.reached) {
            case cyxwiz::DebugStage::NotRun:        stage_name = "NotRun"; break;
            case cyxwiz::DebugStage::BuildModel:    stage_name = "BuildModel"; break;
            case cyxwiz::DebugStage::Forward:       stage_name = "Forward"; break;
            case cyxwiz::DebugStage::Loss:          stage_name = "Loss"; break;
            case cyxwiz::DebugStage::Backward:      stage_name = "Backward"; break;
            case cyxwiz::DebugStage::OptimizerStep: stage_name = "OptimizerStep"; break;
            case cyxwiz::DebugStage::Complete:      stage_name = "Complete"; break;
        }
        out << "  Stage: " << stage_name << "\n";
        out << "  Forward time: " << session.debug_result.forward_total_ms << " ms\n";
        out << "  Backward time: " << session.debug_result.backward_total_ms << " ms\n";
        out << "  Optimizer time: " << session.debug_result.optimizer_step_ms << " ms\n";
        out << "  Loss: " << session.debug_result.loss_value
            << (session.debug_result.loss_finite ? "" : " (NON-FINITE)") << "\n";
        out << "  Params with grad: " << session.debug_result.params_with_grad << "\n";
        out << "  Params missing: " << session.debug_result.params_missing_grad << "\n";
        session.graph_summary = out.str();
        end_step("local_debug",
                 session.debug_result.success ? cyxwiz::StudioDebuggerStepState::Passed
                                              : cyxwiz::StudioDebuggerStepState::Failed,
                 session.debug_result.success ? std::string("Stage reached: ") + stage_name
                                              : session.debug_result.failure_summary);
    } catch (const std::exception& e) {
        session.failure_summary = std::string("Debug run threw: ") + e.what();
        end_step("local_debug", cyxwiz::StudioDebuggerStepState::Failed,
                 session.failure_summary);
        session.success = false;
        session.issues.push_back({
            cyxwiz::IssueLevel::Error,
            -1,
            "",
            session.failure_summary,
            cyxwiz::errors::Training::TrainingExecutionFailed
        });
        session.studio_events.push_back({
            run_id, NowLocalTimestampForDebugStore(), session.graph_hash, -1,
            "LocalDebug", "failed", session.failure_summary
        });
        append_error_timeline();
        save_session();
        return false;
    }

    // tofix96: the outcome comes from the per-step requirements in
    // finalize_outcome(); a later passing stage never erases an earlier
    // required failure.
    if (run_runtime && stop_requested()) {
        return finish_stopped();
    }

    if (run_runtime) {
        begin_step("runtime");
        const auto runtime = cyxwiz::RuntimeCoverage(session.training_trace, session.training_trace_historical,
                                                      !session.last_run.run_id.empty());
        end_step("runtime", runtime.state, runtime.detail);
    }
    cyxwiz::DebugSlowPathLocalTimings local_timings;
    if (session.has_debug_result) {
        local_timings.forward_available =
            session.debug_result.forward_total_ms > 0.0f;
        local_timings.forward_ms = session.debug_result.forward_total_ms;
        local_timings.backward_available =
            session.debug_result.backward_total_ms > 0.0f;
        local_timings.backward_ms = session.debug_result.backward_total_ms;
        local_timings.optimizer_available =
            session.debug_result.optimizer_step_ms > 0.0f;
        local_timings.optimizer_ms = session.debug_result.optimizer_step_ms;
    }
    cyxwiz::DebugSlowPathDetector slow_path_detector;
    session.traces.push_back(slow_path_detector.BuildTrace(
        run_id, session.traces, training_evidence(), local_timings));
    append_training_stall_analysis(&config);
    append_error_timeline();
    cyxwiz::DebugRecommendationEngine recommendation_engine;
    session.recommendations = recommendation_engine.Build(
        session.traces, session.issues, session.smoke_result,
        crash_evidence(), training_evidence());

    append_node_explanation(&config);

    save_session();
    return session.success;
}

void MainWindow::BuildCompileResult(const std::vector<MLNode>& nodes,
                                    const std::vector<NodeLink>& links,
                                    cyxwiz::TrainingConfiguration* accepted,
                                    bool* device_only_blocker) {
    if (device_only_blocker) *device_only_blocker = false;
    bool refused_device = false;
    spdlog::info("BuildCompileResult: compiling {} nodes, {} links", nodes.size(), links.size());

    compile_result_issues_.clear();
    compile_result_has_config_ = false;
    compile_result_backend_placements_.clear();
    compile_result_success_ = false;
    compile_result_rl_.reset();
    if (properties_) {
        properties_->ClearBackendPlacementFacts();
    }

    try {
        // The selected route's resolution, before the compiler asks the
        // providers about it: the compiler and the readiness preview below
        // read this one answer. The devices are enumerated only when none was
        // read since the selection changed, never on each Compile.
        (void)cyxwiz::EnsureExecutionRouteResolution();
        cyxwiz::GraphCompiler compiler;
        cyxwiz::TrainingConfiguration config = compiler.Compile(nodes, links);

        compile_result_issues_ = config.issues;
        compile_result_backend_placements_ = config.backend_placements;
        compile_result_success_ = config.is_valid;
        compile_result_rl_ = config.rl;
        if (config.is_valid && cyxwiz::language_graph::Present(nodes)) {
            // The nested decoder is checked on the selected device by Local Debug.
            // A data loader, split and supervised batch size do not describe this run.
            const auto* trainer = cyxwiz::NodeMetadataRegistry::Instance().GetMetadata(config.loss_type);
            compile_result_issues_.push_back({cyxwiz::IssueLevel::Info, -1, trainer ? trainer->name : "Language Training",
                "Connections and settings verified. Use Local Debug to check the files and selected device.", {}});
            if (accepted) *accepted = std::move(config);
            return;
        }
        // Launch readiness (data columns, device qualification, row limits):
        // reported by Compile, and therefore also before Train starts.
        // An RL graph on a GPU route: how its networks will compute and why
        // (a missing provider with what to do, or the small-network advice
        // where that is the cause); a note, never a switch (TOFIX206)
        if (config.is_valid && config.rl) {
            const auto [first_units, second_units] = cyxwiz::RLNetworkUnits(*config.rl);
            const auto route = cyxwiz::PreviewRequestedRouteTrainingReadiness();
            if (route.route_unresolved) {
                // A model graph reads it in its launch readiness (below)
                cyxwiz::ValidationIssue issue;
                issue.level = cyxwiz::IssueLevel::Warning;
                issue.node_id = config.rl->learner_node_id;
                issue.node_name = cyxwiz::RLAlgorithmName(config.rl->algorithm);
                issue.message = route.message;
                compile_result_issues_.push_back(std::move(issue));
            }
            // Strict + path, where the networks' expected path on the route is a shipped provider
            const cyxwiz::DeclaredComputePath* networks_path =
                cyxwiz::FindDeclaredComputePath(cyxwiz::GpuOperationFamily::FusedMlp, route.type);
            const bool path_required =
                cyxwiz::RequiresExpectedComputePath(
                    cyxwiz::GetSessionExecutionPolicy().value_or(cyxwiz::ExecutionPolicy::Compatibility)) &&
                networks_path && cyxwiz::ComputePathRunsOnProvider(*networks_path) &&
                networks_path->status == cyxwiz::ComputePathStatus::Shipped;
            const std::string advice = route.route_available
                ? cyxwiz::rl_device::CompileAdvice(
                      cyxwiz::rl_device::BackendWord(cyxwiz::ExecutionDeviceSelectionBackendName(route.type)),
                      first_units, second_units,
                      cyxwiz::ForecastRLNetworks(*config.rl, route.type, route.device_id), path_required)
                : std::string();
            if (!advice.empty()) {
                cyxwiz::ValidationIssue issue;
                issue.level = cyxwiz::IssueLevel::Info;
                issue.node_id = config.rl->learner_node_id;
                issue.node_name = cyxwiz::RLAlgorithmName(config.rl->algorithm);
                issue.message = advice;
                compile_result_issues_.push_back(std::move(issue));
            }
        }
        if (config.is_valid && !config.rl && !cyxwiz::language_graph::Present(nodes)) {
            const auto route = cyxwiz::PreviewRequestedRouteTrainingReadiness();
            for (auto& issue : gui::CheckGraphLaunchReadiness(
                     nodes, config, cyxwiz::DataRegistry::Instance(), &route, &refused_device)) {
                if (issue.level == cyxwiz::IssueLevel::Error) compile_result_success_ = false;
                compile_result_issues_.push_back(std::move(issue));
            }
        }
        if (properties_) {
            std::vector<properties_truth::BackendPlacementTruthFact> facts;
            facts.reserve(compile_result_backend_placements_.size());
            for (const auto& placement : compile_result_backend_placements_) {
                properties_truth::BackendPlacementTruthFact fact;
                fact.node_id = placement.node_id;
                fact.node_type = placement.node_type;
                fact.expected_backend = placement.expected_backend;
                fact.fallback_backend = placement.fallback_backend;
                fact.status = placement.status;
                fact.reason_code = placement.reason_code;
                fact.explanation = placement.explanation;
                fact.suggested_action = placement.suggested_action;
                facts.push_back(std::move(fact));
            }
            properties_->SetBackendPlacementFacts(std::move(facts));
        }

        // The configuration facts (the report's Configuration tab). Even when
        // the graph has errors, the partial facts show what the compiler
        // extracted before the issues.
        auto& facts = compile_result_config_;
        facts = {};
        compile_result_has_config_ = true;
        facts.layers = config.layers.size();
        facts.input_size = config.input_size;
        facts.input_shape = config.input_shape;
        facts.output_size = config.output_size;
        std::string dataset = config.dataset_name;
        std::string input_name;
        for (const auto& node : nodes) {
            if (node.type != NodeType::DataInput) continue;
            input_name = node.name;
            if (dataset.empty()) {
                auto it = node.parameters.find("dataset_name");
                if (it != node.parameters.end()) dataset = it->second;
            }
            break;
        }
        auto& reg = cyxwiz::DataRegistry::Instance();
        facts.dataset = dataset.empty() ? input_name : dataset;
        const bool registered = !dataset.empty() &&
            (reg.IsArrowDataset(dataset) || reg.IsParquetBackedDataset(dataset) || reg.IsTextDataset(dataset) ||
             reg.IsImageDataset(dataset) || reg.IsAudioDataset(dataset) || reg.IsSparseFeatureDataset(dataset) ||
             reg.HasDataset(dataset));
        if (!registered) {
            facts.backing = cyxwiz::compile_report::Backing::NotLoaded;
        } else if (reg.IsArrowDataset(dataset)) {
            if (auto arrow_ds = reg.GetArrowDataset(dataset)) {
                facts.backing = cyxwiz::compile_report::Backing::InMemoryArrow;
                facts.backing_megabytes = arrow_ds->GetMemoryUsage() / (1024.0 * 1024.0);
                facts.rows = static_cast<long long>(arrow_ds->GetNumRows());
            }
        } else if (reg.IsParquetBackedDataset(dataset)) {
            if (auto pq_ds = reg.GetParquetBackedDataset(dataset)) {
                facts.backing = cyxwiz::compile_report::Backing::DiskParquet;
                facts.backing_megabytes = pq_ds->GetFileSizeBytes() / (1024.0 * 1024.0);
                facts.rows = static_cast<long long>(pq_ds->GetNumRows());
                facts.row_groups = static_cast<long long>(pq_ds->GetNumRowGroups());
            }
        } else {
            facts.backing = cyxwiz::compile_report::Backing::OtherLoaded;
            if (const auto* text = reg.GetTextDatasetEntry(dataset)) {
                facts.backing_label = "text, loaded lazily";
                facts.rows = static_cast<long long>(text->num_samples);
            } else if (const auto* image = reg.GetImageDatasetEntry(dataset)) {
                facts.backing_label = "image folder, loaded lazily";
                facts.rows = static_cast<long long>(image->num_images);
            } else if (reg.CopyAudioDatasetEntry(dataset)) {
                facts.backing_label = "audio folder, loaded lazily";
            } else {
                facts.backing_label = "loaded";
            }
        }
        for (const auto& node : nodes) {
            if (node.type == NodeType::DataSplit && facts.split_node.empty()) facts.split_node = node.name;
            if (node.type == NodeType::DataLoader && facts.loader_node.empty()) facts.loader_node = node.name;
        }
        facts.has_split = config.has_data_split;
        facts.train_ratio = config.train_ratio;
        facts.val_ratio = config.val_ratio;
        facts.test_ratio = config.test_ratio;
        facts.split_shuffled = config.dataset_roles.policy.shuffle;
        facts.split_in_time_order = config.is_time_series;
        facts.split_seed = config.split_seed;
        facts.has_loader = config.has_data_loader;
        facts.batch_size = static_cast<int>(config.batch_size);
        facts.epochs = static_cast<int>(config.epochs);
        facts.shuffle = config.shuffle;
        facts.drop_last = config.drop_last;
        facts.num_workers = static_cast<int>(config.num_workers);
        facts.prefetch_factor = static_cast<int>(config.prefetch_factor);
        facts.log_interval = static_cast<int>(config.log_interval);
        facts.validation_freq = static_cast<int>(config.validation_freq);
        facts.seed = static_cast<unsigned long long>(config.dataloader_seed);
        facts.grad_accum_steps = static_cast<int>(config.grad_accum_steps);
        facts.loader = config.loader;
        facts.loss = cyxwiz::RunLossName(config);
        facts.optimizer = config.GetOptimizerName();
        facts.learning_rate = config.learning_rate;
        facts.normalize = config.preprocessing.has_normalization;
        facts.norm_mean = config.preprocessing.norm_mean;
        facts.norm_std = config.preprocessing.norm_std;
        facts.norm_channel_mean = config.preprocessing.norm_channel_mean;
        facts.norm_channel_std = config.preprocessing.norm_channel_std;
        facts.norm_imagenet = config.preprocessing.norm_statistics == "imagenet";
        facts.norm_at_run = config.preprocessing.NormalizeMeasuresAtRunStart();
        facts.norm_per_channel = config.preprocessing.norm_per_channel;
        facts.norm_per_column = config.preprocessing.norm_per_column;
        facts.one_hot = config.preprocessing.has_onehot;
        facts.num_classes = static_cast<int>(config.preprocessing.num_classes);

        const auto count = [&](cyxwiz::IssueLevel level) {
            return std::count_if(compile_result_issues_.begin(), compile_result_issues_.end(),
                                 [level](const auto& issue) { return issue.level == level; });
        };
        const auto errors = count(cyxwiz::IssueLevel::Error);
        spdlog::info("BuildCompileResult: {} - layers={}, errors={}, warnings={}",
                     compile_result_success_ ? "valid" : config.is_valid ? "launch blocked" : "INVALID",
                     config.layers.size(), errors, count(cyxwiz::IssueLevel::Warning));

        // Populate pin state on the node editor so pins turn green
        // (compile passed) or red filled (compile failed) after compile.
        if (node_editor_) {
            node_editor_->SetAllNodesPinState(NodeEditor::NodePinState::CompilePassed);
            // Include node-specific readiness errors added after compilation.
            for (const auto& issue : compile_result_issues_) {
                if (issue.level == cyxwiz::IssueLevel::Error && issue.node_id >= 0) {
                    node_editor_->SetNodePinState(
                        issue.node_id, NodeEditor::NodePinState::CompileFailed);
                }
            }
        }
        if (accepted && compile_result_success_) *accepted = std::move(config);
        if (device_only_blocker) *device_only_blocker = refused_device && errors == 1;
    } catch (const std::exception& e) {
        compile_result_success_ = false;
        cyxwiz::ValidationIssue exc_issue;
        exc_issue.level = cyxwiz::IssueLevel::Error;
        exc_issue.message = std::string("Compilation threw an exception: ") + e.what();
        exc_issue.error_code = cyxwiz::errors::Compiler::InvariantViolation;
        compile_result_issues_.push_back(std::move(exc_issue));
        spdlog::error("BuildCompileResult exception: {}", e.what());
    } catch (...) {
        compile_result_success_ = false;
        cyxwiz::ValidationIssue exc_issue;
        exc_issue.level = cyxwiz::IssueLevel::Error;
        exc_issue.message = "Compilation threw an unknown exception";
        exc_issue.error_code = cyxwiz::errors::Compiler::InvariantViolation;
        compile_result_issues_.push_back(std::move(exc_issue));
        spdlog::error("BuildCompileResult unknown exception");
    }
}

void MainWindow::StartTestingFromGraph(const std::vector<MLNode>& nodes, const std::vector<NodeLink>& links,
                                       int batch_limit) {
    auto& training = cyxwiz::TrainingManager::Instance();
    if (test_preparation_task_ || training.IsTrainingActive() ||
        cyxwiz::TestManager::Instance().IsTestingActive()) {
        ShowOperationError("Cannot run test",
            "Another test preparation, training run or test is active. Wait for it to finish.");
        return;
    }
    if (const auto busy = cyxwiz::ActiveModelBusy(false, false); !busy.empty()) {
        ShowOperationError("Cannot run test", busy + ". Wait for it to finish.");
        return;
    }
    // A launch that waits for its data or its data steps comes back to
    // Train's checks, which refuse it while a test runs, and one whose
    // preparation runs starts training when that ends: the test waits. A fit
    // on all rows trains nothing and leaves the model in use alone.
    if (marked_launch_ || train_after_loads_ || training_pipeline_run_ || HasActiveGraphTrainingPreparation()) {
        ShowOperationError("Cannot run test", LaunchBlocker() + ". Wait for it to finish.");
        return;
    }
    auto model = training.GetActiveModel();
    if (!model) {
        ShowOperationError("Cannot run test",
            "No model is active. Train the graph, or use Train > Test > Load Checkpoint "
            "for Testing with the graph the checkpoint was trained with open.");
        return;
    }
    const auto fingerprint = cyxwiz::ModelGraphHash(nodes, links);
    const std::weak_ptr<int> lifetime = test_callback_lifetime_;
    auto graph = std::make_shared<const cyxwiz::GraphCompileSnapshot>(
        cyxwiz::GraphCompileSnapshot{nodes, links});
    test_preparation_task_ = cyxwiz::SubmitGraphCompileSnapshot(graph,
        [this, lifetime, graph, model, fingerprint, batch_limit](bool success,
            const std::string& error, cyxwiz::TrainingConfiguration config) {
            if (lifetime.expired()) return;
            test_preparation_task_.reset();
            if (!success) { ShowOperationError("Cannot run test", error); return; }
            auto& training = cyxwiz::TrainingManager::Instance();
            if (!node_editor_ || training.IsTrainingActive() ||
                cyxwiz::TestManager::Instance().IsTestingActive() ||
                training.GetActiveModel() != model ||
                cyxwiz::ModelGraphHash(node_editor_->GetNodes(), node_editor_->GetLinks()) != fingerprint) {
                ShowOperationError("Cannot run test",
                    "The graph or model changed while the test was being prepared. Run Test again.");
                return;
            }
            if (const auto busy = cyxwiz::ActiveModelBusy(false, false); !busy.empty()) {
                ShowOperationError("Cannot run test", busy + ". Run Test again when it has finished.");
                return;
            }
            try { StartTestingWithConfig(graph->nodes, graph->links, std::move(config), batch_limit); }
            catch (const std::exception& error) { spdlog::error("Run Test launch failed: {}", error.what()); }
        });
}

void MainWindow::StartTestingWithConfig(const std::vector<MLNode>& nodes,
    const std::vector<NodeLink>& links, cyxwiz::TrainingConfiguration config, int batch_limit) {
    if (!config.is_valid) {
        spdlog::error("Graph compilation failed: {}", config.error_message);
        return;
    }

    spdlog::info("Graph compiled successfully: {} layers, input={}, output={}",
                 config.layers.size(), config.input_size, config.output_size);

    if (config.batch_size <= 0) {
        config.batch_size = 32;
    }

    auto& tm = cyxwiz::TrainingManager::Instance();
    if (!tm.HasTrainedModel()) {
        ShowOperationError("Cannot run test",
            "No model is active. Train a model, or use Train > Test > Load "
            "Checkpoint for Testing before running Test.");
        return;
    }

    // The model and its info together: the serial kept with the test's rows
    // is the tested model's.
    const auto snapshot = tm.GetActiveModelSnapshot();
    const auto& active_model_info = *snapshot.info;
    test_model_serial_ = active_model_info.serial;  // kept with the test's rows
    test_checkpoint_ = active_model_info.checkpoint_path;
    cyxwiz::TestedWords tested;
    if (active_model_info.origin == cyxwiz::ActiveModelOrigin::LoadedCheckpoint) {
        tested.model = cyxwiz::training_dashboard::ActiveModelWords("loaded_checkpoint_for_testing",
                                                                    active_model_info.checkpoint_metadata.epoch);
    } else if (const auto& run = snapshot.metrics) {
        tested.model = cyxwiz::training_dashboard::ActiveModelWords(
            run->active_model_provenance,
            run->restored_checkpoint_epoch > 0 ? run->restored_checkpoint_epoch : run->last_executed_epoch);
    }
    if (active_model_info.origin ==
            cyxwiz::ActiveModelOrigin::LoadedCheckpoint &&
        !active_model_info.graph_fingerprint.empty()) {
        if (!node_editor_ || node_editor_->ModelFingerprint(nodes, links, true) != active_model_info.graph_fingerprint) {
            ShowOperationError("Cannot run test",
                "The graph changed after the checkpoint was loaded (any edit, including "
                "a Data Input file, counts). Load the checkpoint again with this graph open, "
                "then run Test.");
            return;
        }
    }

    if (active_model_info.evaluation_config &&
        active_model_info.evaluation_config->sequence_batch.enabled) {
        config = *active_model_info.evaluation_config;
        spdlog::info("StartTestingFromGraph: using the active model sequence preparation contract");
    }
    // The run's data, resolved as Train resolves it (TOFIX242 2.3e): the
    // dataset the model trained on (its prepared table when the steps before
    // the Data Split made one), with the graph's supplied Validation / Test
    // inputs. Run Test reads the recipe's test role: the rows the run left
    // out, or the supplied Test dataset.
    std::string dataset_name = config.dataset_roles.train.IsSupplied() ? config.dataset_roles.train.dataset_name
                                                                       : config.dataset_name;
    std::string label_column = config.dataset_roles.train.label_column;
    if (!active_model_info.effective_dataset_name.empty()) {
        dataset_name = active_model_info.effective_dataset_name;
        if (!active_model_info.effective_label_column.empty()) {
            label_column = active_model_info.effective_label_column;
        }
        spdlog::info("StartTestingFromGraph: reusing active model's effective dataset '{}' ({})", dataset_name,
                     label_column.empty() ? std::string("no label column: an image or audio set's classes are its "
                                                        "folder names or labels file")
                                          : "label column '" + label_column + "'");
    }
    if (label_column.empty()) {
        label_column = cyxwiz::FindGraphLabelColumn(nodes, dataset_name, config.data_source_node_id);
    }
    if (dataset_name.empty()) {
        ShowOperationError("Cannot run test", "No dataset is loaded. Configure the Data Input node first.");
        return;
    }
    if (const std::string refusal = cyxwiz::ReadTrainedTable(config, dataset_name, label_column, nodes);
        !refusal.empty()) {
        ShowOperationError("Cannot run test", refusal);
        return;
    }
    label_column = config.dataset_roles.train.label_column;
    // As Train's preflight: supplied Test rows the pipeline run joined to the
    // training rows are its Test partition (TOFIX178 S0-g4), and a supplied
    // input without its own Label column reads the training label.
    cyxwiz::NameSuppliedRoleLabels(nodes, config.dataset_roles);
    cyxwiz::ResolveSuppliedRoleInputs(config.dataset_roles);
    const bool own_test = config.dataset_roles.test.IsSupplied() && !config.dataset_roles.test.joined_to_training;
    tested.dataset = own_test ? config.dataset_roles.test.dataset_name : dataset_name;
    spdlog::info("StartTestingFromGraph: dataset '{}', test part: {}", dataset_name,
                 own_test
                     ? "the supplied Test dataset '" + config.dataset_roles.test.dataset_name + "'"
                     : std::string("the rows the run left out"));

    const auto& model = snapshot.model;
    if (!model || tm.GetActiveModel() != model) {
        spdlog::error(
            "StartTestingFromGraph: active model changed before testing. Start Run Test again.");
        return;
    }

    if (!active_model_info.model_device) {
        spdlog::error("StartTestingFromGraph: active model has no device ownership. "
                      "Reload it through Train > Test > Load Checkpoint for Testing.");
        return;
    }

    // The test part is the one the model trained without: the Data Split it
    // trained with (kept with the model and its checkpoints), even when the
    // graph's Data Split changed since; otherwise the test could score rows
    // or images the model trained on.
    if (active_model_info.evaluation_config && active_model_info.evaluation_config->dataset_name == dataset_name)
        if (const std::string changed = cyxwiz::TakeTrainedSplit(*active_model_info.evaluation_config, config); !changed.empty())
            spdlog::warn("Run Test: {}", changed);
    // The threshold / calibration kept with the model (Results > Test).
    config.decision = active_model_info.evaluation_config ? active_model_info.evaluation_config->decision
                                                          : cyxwiz::ModelDecision{};
    // Normalize from the training rows (TOFIX253 Part B): the values the model
    // trained with, kept with it; a test (a supplied file too) never measures.
    if (const std::string refusal = cyxwiz::TakeTrainedNormalization(
            active_model_info.evaluation_config ? active_model_info.evaluation_config->preprocessing
                                                : cyxwiz::GraphPreprocessingConfig{},
            config.preprocessing);
        !refusal.empty()) {
        ShowOperationError("Cannot run the test", refusal);
        return;
    }

    // A model trained in this session, or loaded from a checkpoint v2, is
    // tested with its run (owner Q16, Q17): its classes and class weights,
    // and only on the graph it trained with. A checkpoint of format 1.0 keeps
    // no run: its label policy is rebuilt from the training data's Train rows.
    std::optional<cyxwiz::TrainedRun> trained_run = cyxwiz::TrainedRunOf(active_model_info);
    if (active_model_info.origin == cyxwiz::ActiveModelOrigin::LoadedCheckpoint &&
        active_model_info.trained_role_transform) {
        const std::string changed = cyxwiz::RoleTransformChange(
            *active_model_info.trained_role_transform,
            cyxwiz::BuildRoleTransform(config, active_model_info.label_policy));
        if (!changed.empty()) {
            ShowOperationError("Cannot run test", "The graph changed since the checkpoint was trained (" + changed +
                                                      "). Load a checkpoint of this graph, or train again.");
            return;
        }
    }
    if (trained_run) {
        if (const std::string changed = cyxwiz::TrainedGraphChange(trained_run->config, config); !changed.empty()) {
            ShowOperationError("Cannot run test", "The graph changed since training (" + changed +
                                                      "). Train again, or load the matching checkpoint.");
            return;
        }
        if (config.pair_metrics && !cyxwiz::GivesTheModelsThreshold(trained_run->config, config)) {
            spdlog::info("Run Test: the Pair Metrics node is not set as the model trained with it, so the test's "
                         "threshold is not kept with the checkpoint");
            test_checkpoint_.clear();
        }
    }

    const int test_batch_size = config.batch_size;
    // The recipe Train would take for this data: a dataset no Data Input
    // loaded (the older registry map) is refused by name, as training refuses it.
    const auto recipe = ::gui::GraphTrainingRecipe(cyxwiz::DataRegistry::Instance(), config);
    if (!recipe || !recipe.make_test) {
        ShowOperationError("Cannot run test", recipe.error.empty()
                                                  ? "This data has no test part Run Test can read."
                                                  : recipe.error);
        return;
    }
    // Results > Test > Errors reads rows of the test again, a page at a time.
    tested_rows_ = std::make_shared<cyxwiz::TestedRows>(
        config, trained_run, test_batch_size, active_model_info.serial, active_model_info.model_device,
        cyxwiz::TestedRows::Sources{
            [](const cyxwiz::TrainingConfiguration& tested) {
                return ::gui::GraphTrainingRecipe(cyxwiz::DataRegistry::Instance(), tested);
            },
            [] {
                const auto now = cyxwiz::TrainingManager::Instance().GetActiveModelSnapshot();
                return cyxwiz::TestedRows::ModelInUse{now.model, now.info->serial};
            },
            [] {
                return cyxwiz::ActiveModelBusy(cyxwiz::TrainingManager::Instance().IsTrainingActive(),
                                               cyxwiz::TestManager::Instance().IsTestingActive());
            },
            [] {
                return cyxwiz::ActiveModelUse::TryClaim("Results > Test > Errors",
                                                        cyxwiz::TrainingManager::Instance().IsTrainingActive(),
                                                        cyxwiz::TestManager::Instance().IsTestingActive(), nullptr);
            }});
    // Set here, where the test starts: a test refused on the way never
    // leaves a quick test's limit for the next full one.
    cyxwiz::TestManager::Instance().SetNextRunBatchLimit(batch_limit);
    const bool started = cyxwiz::TestManager::Instance().StartTesting(
        std::move(config), cyxwiz::TestedRows::Noting(tested_rows_, recipe.make_test), test_batch_size, model, nullptr,
        active_model_info.model_device,
        std::move(trained_run), std::move(tested));

    if (started) {
        spdlog::info("StartTestingFromGraph: testing started successfully");
    } else {
        spdlog::error("StartTestingFromGraph: failed to start testing");
    }
}

void MainWindow::RenderSidebar() {
    // Render the Unreal-style sidebar (auto-hides, appears on hover)
    GetDockStyle().RenderSidebarToggles(StatusBarHeight());
}


void MainWindow::DetectKeyboardContext() {
    auto& kb = KeyboardShortcutManager::Instance();

    // Check for modal dialogs first (highest priority)
    if (toolbar_) {
        if (toolbar_->IsFindInFilesDialogOpen() || toolbar_->IsReplaceInFilesDialogOpen() ||
            toolbar_->IsCommandPaletteOpen()) {
            kb.SetActiveContext(KeyboardContext::ModalDialog);
            return;
        }
    }

    // Check for completion popup in script editor
    if (script_editor_ && script_editor_->IsCompletionPopupOpen()) {
        kb.SetActiveContext(KeyboardContext::CompletionPopup);
        return;
    }

    // Check which panel is focused using panel-level focus tracking
    // This is more reliable than window name matching since panels track child window focus

    // Script Editor - uses IsFocused() which tracks child windows (TextEditor)
    if (script_editor_ && script_editor_->IsFocused()) {
        kb.SetActiveContext(KeyboardContext::ScriptEditor);
        return;
    }

    // For other panels, fall back to window name matching
    if (ImGui::IsWindowFocused(ImGuiFocusedFlags_AnyWindow)) {
        // Get the focused window name
        ImGuiWindow* focused = ImGui::GetCurrentContext()->NavWindow;
        // An open menu (the main menu bar or a popup) takes focus while it is
        // open; the panel the user worked in keeps the context, so the menu's
        // commands for that panel (Nodes > Duplicate, Freeze, ...) stay
        // available.
        if (focused && (focused->Flags & (ImGuiWindowFlags_Popup | ImGuiWindowFlags_ChildMenu) ||
                        std::string(focused->Name ? focused->Name : "").find("##MainMenuBar") != std::string::npos)) {
            return;
        }
        if (focused) {
            std::string window_name = focused->Name ? focused->Name : "";

            // CyxWiz Studio detection
            if (window_name.find("CyxWiz Studio") != std::string::npos ||
                window_name.find("##NodeEditor") != std::string::npos) {
                kb.SetActiveContext(KeyboardContext::NodeEditor);
                return;
            }

            // Console detection
            if (window_name.find("Console") != std::string::npos ||
                window_name.find("Python Console") != std::string::npos) {
                kb.SetActiveContext(KeyboardContext::Console);
                return;
            }

            // Asset Browser detection
            if (window_name.find("Asset") != std::string::npos ||
                window_name.find("Project") != std::string::npos) {
                kb.SetActiveContext(KeyboardContext::AssetBrowser);
                return;
            }

            // Table Viewer detection
            if (window_name.find("Table") != std::string::npos) {
                kb.SetActiveContext(KeyboardContext::TableViewer);
                return;
            }
        }
    }

    // Default to main window context
    kb.SetActiveContext(KeyboardContext::MainWindow);
}

// ============================================================================
// Project Settings Persistence
// ============================================================================

void MainWindow::SaveLayout() {
    // Save to the default imgui.ini in the executable directory
    // This ensures consistent layout across all projects
    // IniFilename is absolute (Application): a relative path would follow
    // the working directory, which script runs move to the project root.
    // A second running Engine has none: the first one keeps the layout
    if (const char* ini = ImGui::GetIO().IniFilename) {
        ImGui::SaveIniSettingsToDisk(ini);
        spdlog::info("Saved layout to imgui.ini");
    } else {
        spdlog::debug("Layout not saved: another running Engine keeps imgui.ini");
    }
}

void MainWindow::SaveProjectSettings() {
    auto& pm = cyxwiz::ProjectManager::Instance();
    if (!pm.HasActiveProject()) {
        spdlog::debug("Editor settings not saved: no project open (they apply to this session)");
        return;
    }

    // The project keeps what was open (its editor settings are Engine-wide)
    if (script_editor_) {
        // Persist open scripts for project restore
        pm.GetConfig().open_scripts.clear();
        auto open_paths = script_editor_->GetOpenFilePaths();
        for (const auto& path : open_paths) {
            pm.GetConfig().open_scripts.push_back(path);
        }
        pm.GetConfig().active_script_index = script_editor_->GetActiveTabIndex();
    }
    // The graph on the canvas, reopened with the project (Preferences > General)
    if (node_editor_) {
        pm.GetConfig().open_graph =
            cyxwiz::project_session::StoredGraph(node_editor_->GetCurrentFilePath(), pm.GetProjectRoot());
    }

    // Save layout file
    SaveLayout();

    pm.SaveProject();
    spdlog::info("Saved project settings");
}

void MainWindow::LoadProjectSettings() {
    auto& pm = cyxwiz::ProjectManager::Instance();
    if (!pm.HasActiveProject()) {
        return;
    }

    // Theme, text sizes and the Script Editor's settings are Engine-wide
    // (Preferences); the project brings back what was open.
    ImGui::GetIO().FontGlobalScale = 1.0f;

    // Restore open scripts
    const auto& open_scripts = pm.GetConfig().open_scripts;
    for (const auto& script_path : open_scripts) {
        std::string resolved_path = script_path;
        std::filesystem::path fs_path(script_path);
        if (fs_path.is_relative()) {
            resolved_path = pm.ResolveAssetPath(script_path);
        }
        if (script_editor_ && std::filesystem::exists(resolved_path)) {
            script_editor_->OpenFile(resolved_path);
        }
    }
    if (script_editor_ && !open_scripts.empty()) {
        script_editor_->SetActiveTabIndex(pm.GetConfig().active_script_index);
    }

    spdlog::debug("Loaded project settings ({} open scripts)", open_scripts.size());
}

void MainWindow::OnProjectOpened(const std::string& project_root) {
    spdlog::debug("Project opened: {}", project_root);

    if (console_) console_->SetProjectRoot(project_root);
    // Saved query results (dashboards) live in the project.
    cyxwiz::SessionQueryService::Instance().SetProjectRoot(project_root);
    cyxwiz::SetProjectCacheRoot(project_root);
    // DuckDB spills sorts, joins and group-bys into the project (TOFIX154).
    cyxwiz::SetDataSpillDirectory((std::filesystem::path(project_root) / "cache" / "duckdb_tmp").string());
    // The project's prepared-data caches: older than 30 days, then the oldest
    // past 10 GB, go (TOFIX160 P7; the temp cache is pruned at startup). A
    // file a loaded dataset reads stays.
    cyxwiz::AsyncTaskManager::Instance().RunAsync(
        "Prune the project's prepared-data caches", [project_root](cyxwiz::LambdaTask& task) {
            const auto in_use = cyxwiz::DataRegistry::Instance().FileInUse();
            uint64_t freed = 0;
            for (const auto& cache : cyxwiz::PreparedDataCacheFolders(project_root, in_use)) {
                if (cache.label.find("this project") == std::string::npos) continue;
                freed += cyxwiz::PruneNamedCacheFolder(cache).freed_bytes;
            }
            task.MarkCompleted(freed ? cyxwiz::FormatDataBytes(freed) + " freed" : "nothing to remove");
        });

    // Load project settings and layout
    LoadProjectSettings();

    SyncProjectPython();

    // Show the project's files (SetProjectRoot scans when the root is new).
    if (asset_browser_) {
        asset_browser_->SetProjectRoot(project_root);
    }
}

void MainWindow::OnProjectClosed(const std::string& project_root) {
    spdlog::info("Project closed: {}", project_root);
    cyxwiz::SessionQueryService::Instance().SetProjectRoot("");
    cyxwiz::SetProjectCacheRoot("");
    cyxwiz::SetDataSpillDirectory("");

    // A pipeline run writes into the closed project's artifact/export paths;
    // it stops with the project (TOFIX101 section 7).
    if (node_editor_) node_editor_->CancelOwnedBackgroundWork();

    if (console_) console_->CloseProject(project_root);
    if (data_studio_panel_) data_studio_panel_->StopSounds();

    // Note: Settings should be saved before CloseProject() is called
    // (the toolbar handles this in its Close Project menu action)

    // Next frame: opening another project closes this one first in the same
    // call, and Python then moves once, to the new project's environment.
    python_sync_pending_ = true;

    // Clear the asset browser
    if (asset_browser_) {
        asset_browser_->Clear();
    }

    // Drop every tabular dataset (Arrow + Parquet-backed) so the next
    // project starts with an empty registry. Without this, datasets from
    // the previous project linger and can collide with same-named entries
    // (auto-generated from file stem) in the new project, leading to
    // stale dispatch in StartTrainingFromGraph.
    cyxwiz::DataRegistry::Instance().ClearAllTabularDatasets();

    // Reset the dock layout to default when project is closed
    // This gives a clean slate for the next project
    first_time_layout_ = true;  // This will trigger BuildInitialDockLayout on next render
}

void MainWindow::OnProjectVenvReady(const std::string& project_root) {
    spdlog::info("Project venv ready: {}", project_root);

    auto& pm = cyxwiz::ProjectManager::Instance();
    if (!pm.HasActiveProject()) {
        spdlog::info("Skipping Python reload: no active project");
        return;
    }
    if (pm.GetProjectRoot() != project_root) {
        spdlog::info("Skipping Python reload: active project root differs");
        return;
    }

    SyncProjectPython();
}

void MainWindow::SyncProjectPython() {
    if (!scripting_engine_ || !scripting_engine_->IsInitialized()) return;
    auto& pm = cyxwiz::ProjectManager::Instance();
    const std::string project = pm.HasActiveProject() ? pm.GetProjectRoot() : std::string();
    // A restart verdict holds until another project opens.
    if (!python_restart_reason_.empty() && python_restart_project_ == project) return;
    // A training run's Python nodes use the interpreter; the next check tries.
    if (cyxwiz::TrainingManager::Instance().IsTrainingActive()) return;

    std::string detail;
    std::string reason;
    switch (scripting_engine_->SwitchPythonToProject(&detail)) {
        case scripting::PythonProjectSwitch::Unchanged:
            break;
        case scripting::PythonProjectSwitch::Switched:
            spdlog::info("Python now runs {} (switched without a restart)", detail);
            if (live_compile_) live_compile_->Invalidate();
            break;
        case scripting::PythonProjectSwitch::RestartNeeded:
            reason = detail;
            spdlog::warn("This project's Python environment needs a restart of the Engine: {}", detail);
            break;
        case scripting::PythonProjectSwitch::Busy:
            return;  // the next check (2 s) tries again
    }
    python_restart_reason_ = reason;
    python_restart_project_ = project;
    cyxwiz::PythonNodeRuntime::Instance().SetRestartReason(
        reason.empty() ? std::string()
                       : "Python runs another project's environment; restart the Engine (File > Restart) "
                         "to use this project's: " + reason);
}

void MainWindow::RenderPythonRestartNotice() {
    if (python_restart_reason_.empty()) return;
    ImGui::SameLine(0.0f, 16.0f);
    ImGui::TextColored(cyxwiz::ui::CurrentTokens().warning, "%s Restart to use this project's Python",
                       ICON_FA_TRIANGLE_EXCLAMATION);
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Python already runs another environment and cannot move to this project's in place:\n%s",
                          python_restart_reason_.c_str());
    }
    ImGui::SameLine();
    if (cyxwiz::ui::LinkButton("Restart##python_env") && toolbar_) toolbar_->Dispatch("file.restart");
}

void MainWindow::RenderPythonEnvSetupStatus(const cyxwiz::ProjectManager& pm) {
    using SetupState = cyxwiz::ProjectManager::PythonEnvSetupState;
    const auto status = pm.GetPythonEnvSetupStatus();
    if (status.state == SetupState::None || status.project_root != pm.GetProjectRoot()) {
        return;
    }
    const auto age = std::chrono::steady_clock::now() - status.changed;
    ImGui::SameLine(0.0f, 16.0f);
    switch (status.state) {
        case SetupState::Pending:
            ImGui::TextColored(cyxwiz::ui::CurrentTokens().running, "%s %s", ICON_FA_SPINNER,
                               status.message.c_str());
            break;
        case SetupState::Ready:
            // Confirm briefly, then get out of the way.
            if (age < std::chrono::seconds(8)) {
                ImGui::TextColored(cyxwiz::ui::CurrentTokens().success, "%s %s",
                                   ICON_FA_CIRCLE_CHECK, status.message.c_str());
            }
            break;
        case SetupState::Failed:
            ImGui::TextColored(cyxwiz::ui::CurrentTokens().error, "%s Python environment setup failed",
                               ICON_FA_TRIANGLE_EXCLAMATION);
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("%s", status.message.c_str());
            }
            break;
        case SetupState::None:
            break;
    }
}

template <class PanelPtr>
void MainWindow::TimedRender(const char* name, PanelPtr& panel) {
    if (!panel) return;
    PanelTimer timer(name);
    panel->Render();
}

float MainWindow::StatusBarHeight() {
    return ImGui::GetTextLineHeight() + 8.0f;
}

void MainWindow::RenderStatusBar() {
    const ImGuiViewport* viewport = ImGui::GetMainViewport();
    const float status_bar_height = StatusBarHeight();

    // Position status bar at the bottom of the screen
    ::gui::NextWindowStaysInMain();
    ImGui::SetNextWindowPos(ImVec2(viewport->WorkPos.x, viewport->WorkPos.y + viewport->WorkSize.y - status_bar_height));
    ImGui::SetNextWindowSize(ImVec2(viewport->WorkSize.x, status_bar_height));

    ImGuiWindowFlags flags = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
                             ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoSavedSettings |
                             ImGuiWindowFlags_NoDocking | ImGuiWindowFlags_NoNav;

    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(8, 4));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
    ImGui::PushStyleColor(ImGuiCol_WindowBg, ImGui::GetStyleColorVec4(ImGuiCol_MenuBarBg));

    if (ImGui::Begin("##StatusBar", nullptr, flags)) {
        // Left side: Project info
        auto& pm = cyxwiz::ProjectManager::Instance();
        if (pm.HasActiveProject()) {
            ImGui::Text("%s %s", ICON_FA_FOLDER_OPEN, pm.GetProjectName().c_str());
            RenderPythonEnvSetupStatus(pm);
            RenderPythonRestartNotice();
        } else {
            ImGui::TextDisabled("%s No Project", ICON_FA_FOLDER);
        }

        // Reserve the task control before showing a menu hint. The menu
        // tooltip always carries the full text, even on narrow windows.
        const auto running_tasks = cyxwiz::AsyncTaskManager::Instance().GetActiveTaskCount();
        const float tasks_width = cyxwiz::TaskStatusIndicator::Width(running_tasks);
        const bool has_tasks = tasks_width > 0.0f && task_progress_panel_;
        const float right_width = has_tasks ? tasks_width : ImGui::CalcTextSize(ICON_FA_CIRCLE_CHECK " Ready").x;
        const float right_x = ImGui::GetWindowWidth() - right_width - 16.0f;
        ImGui::SameLine();
        if (toolbar_ && !toolbar_->StatusHint().empty() &&
            ImGui::GetCursorPosX() + ImGui::CalcTextSize(toolbar_->StatusHint().c_str()).x +
                ImGui::CalcTextSize("|").x + 2.0f * ImGui::GetStyle().ItemSpacing.x < right_x) {
            ImGui::TextDisabled("|");
            ImGui::SameLine();
            ImGui::TextUnformatted(toolbar_->StatusHint().c_str());
        }

        // Right side: the running tasks (a click opens Background Tasks), else Ready
        ImGui::SameLine(right_x);
        if (has_tasks) {
            if (cyxwiz::TaskStatusIndicator::Render(running_tasks)) {
                task_progress_panel_->Show();
                ::gui::BringToFront(task_progress_panel_->GetName());
            }
        } else {
            // Show ready status on the right
            ImGui::TextDisabled("%s Ready", ICON_FA_CIRCLE_CHECK);
        }
    }
    ImGui::End();

    ImGui::PopStyleColor();
    ImGui::PopStyleVar(2);
}

// Why no training may start now: one runs, or an RL run is active on the canvas.
std::string MainWindow::TrainingBusyReason() const {
    if (cyxwiz::TrainingManager::Instance().IsTrainingActive()) return "Training is running. Stop it first.";
    return node_editor_ ? node_editor_->RLTrainingBusyReason() : std::string();
}

// Train > Resume a run...: the graph's runs that kept a resume checkpoint.
void MainWindow::OpenResumeRunDialog() {
    if (node_editor_ && cyxwiz::language_graph::Present(node_editor_->GetNodes())) {
        if (cyxwiz::language_graph::panel::Active()) { cyxwiz::language_graph::panel::Show(); return; }
        if (TrainPressRefused()) return;
        if (auto path = cyxwiz::FileDialogs::SelectFolder("Choose the language restart checkpoint folder")) {
            pending_resume_from_ = *path;
            StartTrainingFromGraph(node_editor_->GetNodes(), node_editor_->GetLinks());
        }
        return;
    }
    if (!node_editor_ || !resume_run_dialog_) return;
    if (const std::string busy = TrainingBusyReason(); !busy.empty()) {
        ShowOperationError("Cannot resume a run", busy);
        return;
    }
    // An RL graph's runs keep checkpoints of their own kind (the same folder, the same window)
    if (node_editor_->HasRLLearner()) {
        resume_run_dialog_->Open(node_editor_->RLRunsToResume());
        return;
    }
    const auto& nodes = node_editor_->GetNodes();
    const auto& links = node_editor_->GetLinks();
    auto& project = cyxwiz::ProjectManager::Instance();
    const std::string project_root = project.HasActiveProject() ? project.GetProjectRoot() : std::string();
    const std::string checkpoints = project.HasActiveProject() ? project.GetCheckpointsPath() : std::string();
    resume_run_dialog_->Open(cyxwiz::GraphRunsFolder(nodes, project_root, checkpoints),
                             cyxwiz::ResumeRequestFromGraph(nodes, links));
}

// Train > Load Checkpoint for Testing, also offered by Feature Importance:
// compiles the graph, prepares its data and makes the checkpoint the active model.
void MainWindow::LoadCheckpointForTesting() {
    auto& training = cyxwiz::TrainingManager::Instance();
    auto& testing = cyxwiz::TestManager::Instance();
    if (training.IsTrainingActive() || testing.IsTestingActive()) {
        ShowOperationError("Cannot load checkpoint",
            "Stop the active training or testing task first.");
        return;
    }
    if (!node_editor_) {
        ShowOperationError("Cannot load checkpoint", "The node editor is unavailable.");
        return;
    }
    if (node_editor_->GetNodes().empty()) {
        // The checkpoint's weights are loaded into the model built from the
        // graph on the canvas; without that graph there is nothing to load into.
        ShowOperationError("Cannot load checkpoint",
            "The canvas is empty. Open the graph this checkpoint was trained with, "
            "Apply its Data Inputs, then load the checkpoint.");
        return;
    }

    auto& project = cyxwiz::ProjectManager::Instance();
    const std::string default_path = project.HasActiveProject()
        ? project.GetCheckpointsPath()
        : std::string();
    auto selected = cyxwiz::FileDialogs::SelectFolder(
        "Select Checkpoint or Training Run",
        default_path.empty() ? nullptr : default_path.c_str());
    if (!selected) {
        return;
    }

    auto nodes = node_editor_->GetNodes();
    auto links = node_editor_->GetLinks();
    auto config = std::make_shared<cyxwiz::TrainingConfiguration>();
    BuildCompileResult(nodes, links, config.get());
    if (!compile_result_success_) {
        ShowCompileReport(cyxwiz::compile_report::Mode::CheckpointBlocked);
        spdlog::error(
            "LoadCheckpoint: active graph did not pass the compile gate.");
        return;
    }

    const std::string graph_fingerprint = node_editor_->ModelFingerprint(nodes, links, true);
    // The editor can change while the checkpoint is loading. Capture the
    // document that supplied the compiled configuration before dispatch.
    auto export_graph = std::make_shared<const cyxwiz::ModelExportGraph>(cyxwiz::ModelExportGraph{
        node_editor_->GetGraphJson(), node_editor_->GetCurrentFilePath(), cyxwiz::ModelGraphHash(nodes, links)});
    const std::string selected_path = *selected;
    const cyxwiz::StepRunRoots step_roots{project.GetProjectRoot(), project.GetArtifactsPath(),
                                          project.GetExportsPath(), project.GetIngestionCachePath()};
    auto load_result =
        std::make_shared<cyxwiz::CheckpointEvaluationLoadResult>();
    std::weak_ptr<cyxwiz::TrainingPlotPanel> dashboard =
        training_plot_panel_;

    cyxwiz::AsyncTaskManager::Instance().RunAsync(
        "Load checkpoint for testing",
        [config = std::move(config), nodes = std::move(nodes), links = std::move(links), selected_path,
         graph_fingerprint, export_graph, load_result,
         step_roots](cyxwiz::LambdaTask& task) {
            auto& evaluation_config = *config;
            task.ReportProgress(0.05f,
                                "Preparing evaluation dataset...");
            std::string effective_dataset_name =
                evaluation_config.dataset_name;
            if (effective_dataset_name.empty()) {
                effective_dataset_name =
                    evaluation_config.dataset_roles.train.dataset_name;
            }
            if (effective_dataset_name.empty()) {
                throw std::runtime_error(
                    "Checkpoint testing cannot resolve the graph's "
                    "source dataset. Apply the Data Input node first.");
            }

            // The data steps before the Data Split, as training ran them:
            // the table kept on disk, else a run of those steps (TOFIX178 S0-f2).
            if (const int feeder = cyxwiz::TrainingInputFeeder(nodes, links); feeder >= 0) {
                const auto prepared = cyxwiz::PrepareStepResult(
                    nodes, links, feeder, cyxwiz::DataRegistry::Instance(), step_roots,
                    GraphMaterializationCacheConfig(step_roots.project),
                    [&task]() { return task.ShouldStop(); },
                    [&task](float progress, const std::string& message) {
                        task.ReportProgress(0.05f + 0.55f * std::clamp(progress, 0.0f, 1.0f), message);
                    });
                if (prepared.cancelled) return;
                if (!prepared.ok)
                    throw std::runtime_error("Checkpoint evaluation preprocessing failed: " + prepared.error);
                effective_dataset_name = prepared.dataset;
            }
            std::string effective_label =
                evaluation_config.dataset_roles.train.label_column.empty()
                    ? evaluation_config.target.primary_column
                    : evaluation_config.dataset_roles.train.label_column;
            if (const std::string refusal = cyxwiz::ReadTrainedTable(evaluation_config, effective_dataset_name,
                                                                     effective_label, nodes);
                !refusal.empty())
                throw std::runtime_error(refusal);
            task.ReportProgress(0.65f, "Inspecting checkpoint...");
            *load_result = cyxwiz::TrainingManager::Instance()
                .LoadCheckpointForEvaluation(
                    evaluation_config,
                    cyxwiz::DataRegistry::Instance().GetArrowDataset(
                        evaluation_config.dataset_name),
                    selected_path, graph_fingerprint,
                    [&task]() { return task.IsCancelRequested(); }, export_graph);
            if (task.IsCancelRequested()) {
                return;
            }
            if (!load_result->success) {
                throw std::runtime_error(load_result->error_message);
            }
            task.ReportProgress(1.0f, "Checkpoint loaded for testing");
        },
        nullptr,
        [this, lifetime = std::weak_ptr<int>(test_callback_lifetime_), dashboard, load_result](
            bool success, const std::string& error) {
            if (!success || !load_result->success) {
                const std::string reason = error.empty() ? load_result->error_message : error;
                if (!lifetime.expired()) {
                    ShowOperationError("Cannot load checkpoint", reason);
                } else {
                    spdlog::error("LoadCheckpoint: {}", reason);
                }
                return;
            }

            const bool has_validation =
                !load_result->metadata.val_loss_history.empty() ||
                !load_result->metadata.val_accuracy_history.empty() ||
                load_result->metadata.val_loss != 0.0f ||
                load_result->metadata.val_accuracy > 0.0f;
            if (auto panel = dashboard.lock()) {
                panel->SetActiveCheckpointLoaded(
                    load_result->resolved_checkpoint_path,
                    load_result->metadata.epoch,
                    load_result->metadata.val_loss,
                    load_result->metadata.val_accuracy,
                    has_validation,
                    load_result->metadata.measure,
                    load_result->metadata.val_measure);
                panel->SetVisible(true);
            }
            spdlog::info(
                "LoadCheckpoint: active model is ready for Train > Test");
        });
}

void MainWindow::OpenModelExport(cyxwiz::ModelFormat requested_format) {
    if (export_dialog_) {
        if (export_dialog_->IsExporting()) {
            export_dialog_->Open(requested_format);
            return;
        }
        const auto active = cyxwiz::TrainingManager::Instance().GetActiveModelSnapshot();
        if (active.model) {
            const auto& trained = *active.info;
            const auto& graph = trained.export_graph;
            cyxwiz::ExportOptions options;
            try {
                if (trained.evaluation_config) {
                    options = cyxwiz::TrainingExportMetadata(*trained.evaluation_config);
                    if (const auto modules = cyxwiz::ModulesUpToEmbedding(*trained.evaluation_config))
                        options.custom_metadata[cyxwiz::kEmbeddingModulesKey] = std::to_string(*modules);
                }
            } catch (const std::exception& e) {
                export_dialog_->Close();
                ShowOperationError("Cannot export model", e.what());
                return;
            }
            export_dialog_->SetModelData(active.model, active.optimizer, active.metrics, graph,
                                         std::move(options), trained.model_device);
            spdlog::info("Loaded trained model into Export dialog");
        } else {
            export_dialog_->SetModelData(nullptr, nullptr, nullptr, nullptr);
            spdlog::warn("No trained model available for export");
        }

        export_dialog_->Open(requested_format);
        spdlog::info("Opened Export Model dialog ({})", cyxwiz::GetFormatName(requested_format));
    }
}

} // namespace gui
