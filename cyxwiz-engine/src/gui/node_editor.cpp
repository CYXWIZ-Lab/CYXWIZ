#include "ui_buttons.h"
#include "ui_tokens.h"
#include "ui_widgets.h"
#include "../core/graph_fingerprint.h"
#include "../core/graph_topology_utils.h"
#include "../core/pipeline_type_names.h"
#include "node_editor.h"
#include "node_editor_task_nodes.h"
#include "appearance_settings.h"
#include "../core/freeze_actions.h"
#include "../core/live_graph_compile.h"
#include "../core/graph_node_factory.h"
#include "../core/new_node_graph_defaults.h"
#include "subgraph_presentation.h"
#include "training_flow_canvas.h"
#include "node_documentation.h"
#include "graph_replacement_policy.h"
#include "../core/test_manager.h"
#include "panels/script_editor.h"
#include "properties.h"
#include "properties_parameter_rules.h"
#include "../core/studio_toolbar_presentation.h"
#include "icons.h"
#include "../core/audio_input_presentation.h"
#include "../core/data_registry.h"
#include "../core/training_input_graph.h"
#include "../core/training_input_preparation.h"
#include "../core/training_manager.h"
#include "../core/training_trace_collector.h"
#include "../core/async_task_manager.h"
#include "../core/project_manager.h"
#include "../core/graph_executor.h"
#include "../core/engine_config.h"
#include "../core/simulation_runtime_capabilities.h"
#include "separate_windows.h"
#include "../core/pipeline_executor.h"  // Unified Canvas Phase 2
#include "../core/pipeline_execution_task.h"
#include "../core/word_embeddings_presentation.h"
#include "../core/preparation_recipe.h"
#include "../core/sql_step_contract.h"
#include "subgraph_document.h"
#include "../core/pipeline_runtime_capabilities.h"
#include "panels/training_dashboard.h"
#include "../core/rl/rl_training_run.h"
#include "../core/rl/training_watch.h"
#include "../core/rl/trained_policy.h"
#include "../core/rl_device_presentation.h"
#include "../core/rl_playback_presentation.h"
#include "../core/model_export_presentation.h"
#include "../core/file_dialogs.h"
#include "../plugin/engine_plugin_context.h"
#include "panels/policy_playback_panel.h"
#include "../plugin/registries/plugin_environment_registry.h"
#include "../core/plot/plot_model.h"
#include "../scripting/scripting_engine.h"
#include "../core/extension_node_registry.h"
#include "../plugin/plugin_manager.h"
#include "../plugin/registries/plugin_panel_registry.h"
#include "../plugin/registries/plugin_simulation_registry.h"
#include "../core/extension_node_presentation.h"
#include "../core/node_metadata_registry.h"
#include "../core/fitted_state_link.h"
#include "../core/rl/engine_terms.h"
#include "../core/rl_graph_task.h"
#include "graph_training_launcher.h"
#include "python_bundle_ui.h"
#include <imgui.h>
#include <imgui_internal.h>
#include <imnodes.h>
#include <imnodes_internal.h>
#include <spdlog/spdlog.h>
#include <algorithm>
#include <cstdio>
#include <cfloat>
#include <memory>
#include <chrono>
#include <map>
#include <set>
#include <queue>
#include <functional>
#include <cmath>
#include <cstring>
#include <nlohmann/json.hpp>
#include <filesystem>
#include <fstream>
#ifdef _WIN32
#include <windows.h>
#include <commdlg.h>
#endif

namespace gui {

namespace ui = cyxwiz::ui;

namespace {
// ImGui 1.91 gives a popup the font scale of the window it opens from, and the
// canvas draws at the zoom: a menu opened on the canvas was as small (or as
// large) as the nodes. It begins at the normal size.
bool BeginUnzoomedPopup(const char* id) {
    ImGuiWindow* window = ImGui::GetCurrentWindow();
    const float keep = window->FontWindowScale;
    if (window->FontWindowScaleParents > 0.0f) window->FontWindowScale = 1.0f / window->FontWindowScaleParents;
    const bool open = ImGui::BeginPopup(id);
    window->FontWindowScale = keep;
    return open;
}
}  // namespace

void NodeEditor::SetWorkflowDescription(const std::string& desc) {
    strncpy(workflow_description_, desc.c_str(), sizeof(workflow_description_) - 1);
    workflow_description_[sizeof(workflow_description_) - 1] = '\0';
}

// ===== Pin / Node State =====

void NodeEditor::SetNodePinState(int node_id, NodePinState state) {
    node_pin_state_[node_id] = state;
}

void NodeEditor::SetAllNodesPinState(NodePinState state) {
    for (const auto& node : nodes_) {
        node_pin_state_[node.id] = state;
    }
}

void NodeEditor::FocusNode(int node_id, bool raise) {
    if (node_id < 0) {
        return;
    }

    // Defer the actual ImNodes interaction until Render(), where the editor
    // context is definitely active.
    if (const auto* data = GetSubgraphData(node_id); data && data->expanded && !data->internal_nodes.empty()) {
        node_id = data->internal_nodes.front().id;
    }
    pending_focus_node_id_ = node_id;
    if (raise) Raise();
}

void NodeEditor::ShowNodes(std::vector<int> node_ids) {
    if (node_ids.size() == 1) {
        FocusNode(node_ids.front());
        return;
    }
    pending_show_nodes_ = std::move(node_ids);
    Raise();
}

void NodeEditor::Raise() {
    show_window_ = true;
    ::gui::BringToFront(kWindowId);
}

void NodeEditor::ClearValidationState() {
    node_pin_state_.clear();
    ++validation_clears_;
}

NodeEditor::NodePinState NodeEditor::GetNodePinState(int node_id) const {
    auto it = node_pin_state_.find(node_id);
    if (it == node_pin_state_.end()) return NodePinState::Default;
    return it->second;
}

void NodeEditor::AddAnnotation() {
    // In the free spot nearest the middle of the view, clear of nodes and
    // other notes (it was always at 400, 300, over whatever was there).
    const ImVec2 at = FindEmptyPosition(kNoteSize);
    AddAnnotationAt(at);
    RevealIfOffScreen(at, kNoteSize);
}

ImU32 DefaultAnnotationColour() {
    // A sticky-note tint of the panel colour; the user may change it and
    // the chosen colour is saved with the graph.
    const ui::Tokens& t = ui::CurrentTokens();
    return ui::ToU32(ui::Mix(t.bg_panel, t.warning, 0.35f));
}

void NodeEditor::AddAnnotationAt(const ImVec2& position) {
    SaveUndoState();  // adding a note is undoable (owner walk 2026-11-14)
    CanvasAnnotation annotation;
    annotation.id = next_annotation_id_++;
    annotation.title = "Note";
    annotation.content = "Enter description here...";
    annotation.position = position;
    annotation.size = kNoteSize;
    annotation.color = DefaultAnnotationColour();
    annotation.is_minimized = false;
    annotations_.push_back(annotation);
}

NodeEditor::NodeEditor()
    : show_window_(true),
      next_node_id_(1),
      next_pin_id_(1),
      next_link_id_(1),
      show_context_menu_(false),
      context_menu_node_id_(-1),
      selected_node_id_(-1),
      selected_framework_(cyxwiz::CodeFramework::PyTorch),
      execution_mode_(ExecutionMode::CodeGeneration),  // Unified Canvas Phase 2: Default to code generation
      editor_context_(nullptr),
      script_editor_(nullptr),
      properties_panel_(nullptr) {

    // Create ImNodes editor context
    editor_context_ = ImNodes::EditorContextCreate();
    ImNodes::EditorContextSet(editor_context_);

    // Configure ImNodes
    ImNodesIO& io = ImNodes::GetIO();
    io.LinkDetachWithModifierClick.Modifier = &ImGui::GetIO().KeyCtrl;
    io.MultipleSelectModifier.Modifier = &ImGui::GetIO().KeyCtrl;

    // Enable left-click drag for panning (always enabled, no modifier needed)
    static bool always_true = true;
    io.EmulateThreeButtonMouse.Modifier = &always_true;

    ImNodesStyle& style = ImNodes::GetStyle();
    style.Flags |= ImNodesStyleFlags_GridLines;

    // Initialize shape inference engine

    training_flow_ = std::make_unique<TrainingFlowCanvas>();
    rl_playback_ = std::make_unique<cyxwiz::PolicyPlaybackPanel>();  // shown by Play or View > Panels
    // A played policy takes the plugin's view: a training run's Watch progress goes off
    rl_playback_->SetOnPlay([this]() {
        if (rl_watch_mode_ == 0) return;
        rl_watch_mode_ = 0;
        if (rl_dashboard_) rl_dashboard_->SetWatch(0);
        spdlog::info("Watch progress off: a policy playback shows its copy in the view");
    });

    // The canvas starts empty (owner 2026-10-02); ready-made graphs are
    // under Examples in the Nodes panel.

    // A plugin is never shut down under a graph run that evaluates its nodes.
    // Nor under a PPO run or a policy playback stepping one of its environments.
    cyxwiz::plugin::PluginManager::Instance().SetPluginStoppingHandler([this](const std::string& plugin_id) {
        if (simulation_plugins_.count(plugin_id)) {
            spdlog::info("Graph simulation stopped: its plugin {} is stopping", plugin_id);
            OnStopSimulation();
        }
        const auto owned = [&plugin_id](const std::string& environment_key) {
            return environment_key.rfind(plugin_id + ":", 0) == 0;
        };
        // The run's preview first (it plays the run's networks in its own copy)
        if (rl_watch_ && owned(rl_watch_->EnvironmentKey())) rl_watch_->Stop();
        if (rl_run_ && rl_run_->Active() && rl_run_->Config() && owned(rl_run_->Config()->environment_key)) {
            spdlog::info("{} stopped: its environment's plugin {} is stopping",
                         cyxwiz::RLAlgorithmName(rl_run_->Config()->algorithm), plugin_id);
            rl_run_->StopAndWait();
        }
        // Its playback and its stress test (each steps its own copies)
        rl_playback_->StopIfUses(owned);
    });

    // An RL graph's Environment names an environment of the plugin
    // environment registry: the compiler finds it there (TOFIX195 S4.3)
    cyxwiz::SetRLEnvironmentLookup([](const std::string& key, const std::map<std::string, std::string>& settings,
                                      cyxwiz::plugin::PluginEnvironmentInfo& info, std::string& error) {
        auto& registry = cyxwiz::plugin::PluginEnvironmentRegistry::Instance();
        cyxwiz::plugin::PluginEnvironmentRegistry::Environment environment;
        if (!registry.Find(key, environment)) return false;
        // As the node's settings make it (an extra observation switched on)
        if (!registry.Describe(key, settings, environment, error)) return false;
        info = environment.info;
        return true;
    });
    // An environment that takes its task from the graph's task nodes says so
    // where it is listed
    cyxwiz::SetRLTaskSettingLookup([](const std::string& key) {
        cyxwiz::plugin::PluginEnvironmentRegistry::Environment environment;
        return cyxwiz::plugin::PluginEnvironmentRegistry::Instance().Find(key, environment)
                   ? environment.info.task_setting
                   : std::string();
    });
}

NodeEditor::~NodeEditor() {
    cyxwiz::plugin::PluginManager::Instance().SetPluginStoppingHandler(nullptr);
    OnStopSimulation();
    // Owned background work must not outlive the editor: the pipeline task is
    // asked to stop and its queued UI delivery is dropped before any editor
    // state goes away. The worker owns its executor, so the run itself is safe.
    CancelOwnedBackgroundWork();
    if (editor_context_) {
        ImNodes::EditorContextFree(editor_context_);
    }
}

std::vector<std::string> NodeEditor::SyncParameterDrivenPins(int category_changed) {
    const PinSyncResult result = gui::SyncParameterDrivenPins(nodes_, links_, next_pin_id_, category_changed);
    for (const auto& removed : result.removed_links) spdlog::warn("{}", removed);
    // pin_lookup_ holds pointers into each node's pin vector; adding a pin
    // can reallocate it, so the lookup must be rebuilt before any hover query.
    if (result.pins_changed) RebuildPinLookup();
    return result.removed_links;
}

void NodeEditor::SaveUndoStateWithParameters(int node_id, const std::map<std::string, std::string>& parameters) {
    GraphSnapshot snapshot = CaptureSnapshot();
    for (auto& node : snapshot.nodes)
        if (node.id == node_id) node.parameters = parameters;
    PushUndoSnapshot(std::move(snapshot));
}

void NodeEditor::ShowPipelineNotice(std::string message) {
    show_window_ = true;
    pipeline_notice_ = std::move(message);
    pipeline_notice_pending_ = true;
}

void NodeEditor::CancelOwnedBackgroundWork() {
    const size_t cancelled =
        cyxwiz::AsyncTaskManager::Instance().CancelOwnedBy(task_owner_token_);
    if (cancelled > 0) {
        spdlog::info("Node editor cancelled {} owned background task(s)", cancelled);
    }
}

std::string NodeEditor::GetGraphReplacementBlockReason() const {
    return std::string(GraphReplacementBlockReason({
        is_training_.load() || cyxwiz::TrainingManager::Instance().IsTrainingActive() ||
            HasActiveGraphTrainingPreparation(),
        cyxwiz::TestManager::Instance().IsTestingActive(),
        graph_preparation_busy_callback_ && graph_preparation_busy_callback_(),
        training_data_loading_callback_ && training_data_loading_callback_(),
        properties_panel_ && properties_panel_->IsDialogBusy(),
        simulation_session_.IsActive(), pipeline_execution_active_,
        IsRLTrainingActive()}));
}

bool NodeEditor::CanReplaceGraph(const char* operation) {
    const auto reason = GetGraphReplacementBlockReason();
    if (reason.empty()) return true;
    show_window_ = true;
    graph_busy_message_ = std::string("Cannot ") + operation + " while " + reason +
        ". Wait for completion or stop the active operation before trying again.";
    graph_busy_dialog_pending_ = true;
    spdlog::warn("Cannot {} while {}; wait for completion or stop the active operation first.", operation, reason);
    return false;
}

// The window's id was "CyxWiz Studio" before its title named the graph. When
// a saved layout knows only that id, the window opens once where it was
// docked instead of floating.
void NodeEditor::CarryDockFromOldName() {
    if (dock_carried_) return;
    dock_carried_ = true;
    if (ImGui::FindWindowSettingsByID(ImHashStr(kWindowId))) return;
    if (const ImGuiWindowSettings* old = ImGui::FindWindowSettingsByID(ImHashStr("CyxWiz Studio")); old && old->DockId)
        ImGui::SetNextWindowDockID(old->DockId, ImGuiCond_FirstUseEver);
}

void NodeEditor::Render() {
    simulation_session_.Poll();
    if (!simulation_session_.IsActive()) simulation_plugins_.clear();
    ApplySubgraphRequest();
    ApplyStepAfterInsert();
    if (task_row_clicked_node_ >= 0) {
        task_term_selected_[task_row_clicked_node_] = task_row_clicked_;
        task_row_clicked_node_ = -1;
    }
    if (pending_edited_graph_) {
        // Asked for by a panel that was drawing one of the graph's nodes (ReplaceWithEditedGraphNextFrame)
        const PendingEditedGraph edited = std::move(*pending_edited_graph_);
        pending_edited_graph_.reset();
        ReplaceWithEditedGraph(edited.nodes, edited.links, edited.places, edited.what.c_str());
    }

    // The RL run, its dashboard and the policy playback are windows of their
    // own: they keep going and stay on screen with the Studio window closed.
    // RL metrics scripts reported (TOFIX134 P0 item 7); a script that reports
    // without an RL run started from the canvas still gets the dashboard.
    if (scripting_engine_) {
        const auto samples = scripting_engine_->TakeRLMetrics();
        if (!samples.empty() && !rl_dashboard_) {
            rl_dashboard_ = std::make_shared<cyxwiz::TrainingDashboardPanel>();
            rl_dashboard_->SetVisible(true);
        }
        for (const auto& sample : samples) rl_dashboard_->UpdateCustomMetric(sample.name, sample.value);
    }
    PollRLTraining();
    if (rl_dashboard_) rl_dashboard_->Render();
    rl_playback_->Render();

    if (!show_window_) return;

    SyncParameterDrivenPins();
    SyncPipelineExecutionVisualization();

    // Set the editor context for this node editor instance
    ImNodes::EditorContextSet(editor_context_);

    // An example picked on the empty canvas last frame (see pending_example_path_).
    if (!pending_example_path_.empty()) {
        const std::string path = std::move(pending_example_path_);
        pending_example_path_.clear();
        if (LoadGraph(path)) {
            // A copy to work on: Save asks for a name instead of
            // overwriting the example next to the Engine, and its data paths
            // keep working wherever it is saved.
            DetachFromExample();
            spdlog::info("Opened the example graph {}", path);
        }
    }

    // Handle full context reset (after ClearGraph)
    // This fully recreates the ImNodes editor context to clear all internal state
    // and prevent crashes from stale node references
    if (pending_context_reset_) {
        spdlog::info("Resetting ImNodes editor context");
        const ImVec2 panning = ImNodes::EditorContextGetPanning();
        ImNodes::EditorContextFree(editor_context_);
        editor_context_ = ImNodes::EditorContextCreate();
        ImNodes::EditorContextSet(editor_context_);
        if (pending_context_keep_view_) ImNodes::EditorContextResetPanning(panning);
        pending_context_reset_ = false;
        pending_context_keep_view_ = false;
    }

    // The tab names the graph and its unsaved mark (TOFIX129 A3-2); the id stays.
    const std::string title =
        cyxwiz::studio_toolbar::WindowTitle(current_file_path_.empty() ? std::string() : GetGraphStem(), unsaved_) +
        kWindowId;
    CarryDockFromOldName();
    ::gui::NextWindowMayLeave(kWindowId);
    const bool expanded = ImGui::Begin(title.c_str(), &show_window_);
    ::gui::TabMenu(kWindowId, &show_window_);
    if (expanded) {
        ShowToolbar();
        UpdateTrainingFlow();

        // Check if mouse is over minimap (using stored bounds from previous frame)
        // This needs to be done before ImNodes::BeginNodeEditor to prevent canvas panning
        ImVec2 mouse_pos = ImGui::GetMousePos();
        bool mouse_in_minimap_bounds = show_minimap_ &&
            mouse_pos.x >= minimap_screen_min_.x && mouse_pos.x <= minimap_screen_max_.x &&
            mouse_pos.y >= minimap_screen_min_.y && mouse_pos.y <= minimap_screen_max_.y;

        // If mouse is in minimap or minimap is being navigated, temporarily consume mouse input
        // This prevents ImNodes from handling panning when we're working with the minimap
        if (mouse_in_minimap_bounds || minimap_navigating_) {
            // Mark mouse as captured so ImNodes doesn't process canvas panning
            ImGui::GetIO().WantCaptureMouse = true;
        }

        // Apply zoom to ImNodes style
        ImNodes::PushStyleVar(ImNodesStyleVar_GridSpacing, 32.0f * zoom_);
        ImNodes::PushStyleVar(ImNodesStyleVar_NodePadding, ImVec2(8.0f * zoom_, 8.0f * zoom_));
        ImNodes::PushStyleVar(ImNodesStyleVar_PinCircleRadius, 4.0f * zoom_);
        ImNodes::PushStyleVar(ImNodesStyleVar_LinkThickness, 3.0f * zoom_);
        ImNodes::PushStyleVar(ImNodesStyleVar_PinLineThickness, 1.0f * zoom_);
        ImGui::SetWindowFontScale(zoom_);
        ImNodes::EditorContextSetZoom(zoom_);

        canvas_size_ = ImGui::GetContentRegionAvail();
        canvas_origin_ = ImGui::GetCursorScreenPos();
        // The canvas was not drawn last frame (a node's dialog docked over its
        // tab by a double-click, another tab chosen during a press): the
        // press's release was not seen here, and the drag it began went on
        // with the next press anywhere (a Data Input's icon drag moved it to
        // the pointer on the canvas tab, top left, after its dialog's OK).
        const int frame = ImGui::GetFrameCount();
        if (canvas_drawn_frame_ >= 0 && frame - canvas_drawn_frame_ > 1) EndPressCanvasMissed();
        canvas_drawn_frame_ = frame;
        ImNodes::BeginNodeEditor();

        // Moving the view while the left button is down (the second press of
        // a double-click that opens the node's dialog) would drag the node
        // under the pointer by the distance the view moves: wait for the release.
        const bool press_in_progress = ImGui::IsMouseDown(ImGuiMouseButton_Left);
        // A node ImNodes has not drawn yet (added while the canvas was behind
        // another tab) cannot be selected: SelectNode would store an invalid
        // index and the selection would read a garbage id every frame. It
        // waits until the node has been drawn once.
        const bool focus_drawn = pending_focus_node_id_ >= 0 && cached_node_positions_.count(pending_focus_node_id_);
        if (pending_focus_node_id_ >= 0 && !press_in_progress && (focus_drawn || !FindNodeById(pending_focus_node_id_))) {
            auto it = std::find_if(nodes_.begin(), nodes_.end(),
                                   [this](const MLNode& node) {
                                       return node.id == pending_focus_node_id_;
                                   });
            if (it != nodes_.end()) {
                ImNodes::ClearNodeSelection();
                ImNodes::SelectNode(pending_focus_node_id_);
                selected_node_id_ = pending_focus_node_id_;
                const auto position = cached_node_positions_.find(
                    pending_focus_node_id_);
                if (position != cached_node_positions_.end()) {
                    const ImVec2 size = ImNodes::GetNodeDimensions(pending_focus_node_id_);
                    CenterViewOn(ImVec2(position->second.x + size.x * 0.5f / zoom_,
                                        position->second.y + size.y * 0.5f / zoom_));
                }
                if (properties_panel_) {
                    properties_panel_->SetSelectedNode(&(*it));
                }
            } else {
                spdlog::warn("NodeEditor: deferred focus node {} not found", pending_focus_node_id_);
            }
            pending_focus_node_id_ = -1;
        }
        if (!pending_show_nodes_.empty() && !press_in_progress) {
            ImNodes::ClearNodeSelection();
            std::vector<int> present;
            for (int id : pending_show_nodes_) {
                if (!FindNodeById(id) || !cached_node_positions_.count(id)) continue;
                ImNodes::SelectNode(id);
                present.push_back(id);
            }
            FrameNodes(present);
            pending_show_nodes_.clear();
        }

        // Handle deferred ImNodes clear (must be inside BeginNodeEditor scope)
        // Note: We skip ImNodes::ClearNodeSelection/ClearLinkSelection because they may
        // crash if called when ImNodes has stale internal references to nodes that no
        // longer exist. Instead, we just reset our internal state and let ImNodes
        // naturally clear selection when it finds no valid selected nodes.
        if (pending_clear_imnodes_) {
            // Reset internal selection state only - don't call ImNodes functions
            // ImNodes will auto-clear selection when nodes aren't rendered
            pending_clear_imnodes_ = false;
        }

        // Render annotations first (appear behind everything)
        RenderAnnotations();

        // Render group backgrounds before nodes so they appear behind
        RenderGroups();

        // Render frames (visual organization boxes) before nodes
        RenderFrames();

        // Use one coherent read for the badge and tooltip in this frame.
        const auto progress = is_training_ ? cyxwiz::TrainingTraceCollector::Instance().LatestNodeProgress()
                                           : std::nullopt;
        const auto* active_node = progress ? &*progress : nullptr;
        RenderNodes(active_node);
        const auto frame_actions = detail::DrawExpandedSubgraphFrames(
            nodes_, subgraphs_, zoom_, GetGraphReplacementBlockReason(), frame_selected_subgraph_id_);

        // Handle mouse wheel zoom (skip if mouse is over minimap)
        if (ImGui::IsWindowHovered() && !mouse_in_minimap_bounds) {
            float wheel = ImGui::GetIO().MouseWheel;
            if (wheel != 0.0f) {
                // Real zoom implementation - adjust zoom factor
                float old_zoom = zoom_;
                zoom_ = std::clamp(zoom_ + wheel * cyxwiz::studio_toolbar::kZoomStep, cyxwiz::studio_toolbar::kZoomMin,
                                   cyxwiz::studio_toolbar::kZoomMax);

                // Zoom toward mouse position by adjusting panning
                if (zoom_ != old_zoom) {
                    // The grid point under the pointer stays under it.
                    const ImVec2 panning = ImNodes::EditorContextGetPanning();
                    const ImVec2 mouse_rel(mouse_pos.x - canvas_origin_.x - panning.x,
                                           mouse_pos.y - canvas_origin_.y - panning.y);

                    float zoom_factor = zoom_ / old_zoom;
                    ImNodes::EditorContextResetPanning(ImVec2(
                        panning.x - mouse_rel.x * (zoom_factor - 1.0f),
                        panning.y - mouse_rel.y * (zoom_factor - 1.0f)
                    ));
                }
            }
        }

        // Handle right-click context menu (skip if mouse is over minimap)
        bool right_click_detected = false;
        int right_clicked_note = -1;  // a note under the pointer; a node over it wins (after EndNodeEditor)
        if (ImNodes::IsEditorHovered() && !mouse_in_minimap_bounds && ImGui::IsMouseClicked(ImGuiMouseButton_Right)) {
            // Where a node added from the menu goes: the grid point clicked.
            context_menu_pos_ = GridAt(mouse_pos);
            right_click_detected = true;
            right_clicked_note = hovered_note_id_;
        }
        // A click on the canvas away from a note deselects the note (Delete
        // then removed a note clicked long before).
        if (ImNodes::IsEditorHovered() && hovered_note_id_ < 0 && ImGui::IsMouseClicked(ImGuiMouseButton_Left))
            selected_annotation_id_ = -1;

        // Cache node positions while still inside BeginNodeEditor/EndNodeEditor scope
        // This is needed because GetNodeGridSpacePos only works inside this scope
        cached_node_positions_.clear();
        placed_this_frame_.clear();
        for (const auto& node : nodes_) {
            if (!detail::IsExpandedSubgraph(node.id, subgraphs_)) {
                cached_node_positions_[node.id] = ImNodes::GetNodeGridSpacePos(node.id);
                placed_this_frame_.insert(node.id);
            }
        }

        training_flow_->BeforeEndNodeEditor(
            zoom_, canvas_origin_, ImVec2(canvas_origin_.x + canvas_size_.x, canvas_origin_.y + canvas_size_.y));
        ImNodes::EndNodeEditor();
        // What follows is menus, dialogs and tooltips: they read at the
        // normal size at any zoom (a popup takes this window's font scale).
        ImGui::SetWindowFontScale(1.0f);
        training_flow_->AfterEndNodeEditor();

        // Hover queries are only valid after EndNodeEditor. Query once and
        // reuse the result for tooltips and context-menu routing.
        int hovered_node_id = -1;
        const bool is_node_hovered =
            ImNodes::IsNodeHovered(&hovered_node_id);
        node_hovered_last_frame_ = is_node_hovered;

        // Pin hover tooltip for all nodes (after EndNodeEditor)
        int hovered_pin_id = -1;
        const bool is_pin_hovered = ImNodes::IsPinHovered(&hovered_pin_id);
        if (is_pin_hovered) {
            const MLNode* hovered_node = nullptr;
            const NodePin* hovered_pin = nullptr;
            bool hovered_is_input = false;

            // O(1) pin lookup using hash map
            auto it = pin_lookup_.find(hovered_pin_id);
            if (it != pin_lookup_.end()) {
                hovered_node = it->second.first;
                hovered_pin = it->second.second;
                hovered_is_input = hovered_pin->is_input;
            }

            if (hovered_node && hovered_pin) {
                ImGui::BeginTooltip();
                ImGui::Text("%s - %s", hovered_node->name.c_str(),
                            hovered_is_input ? "Input" : "Output");
                ImGui::Separator();
                ImGui::Text("Pin: %s", hovered_pin->name.c_str());
                ImGui::Text("Type: %s", PinTypeName(hovered_pin->type));
                int connections = GetConnectionCount(hovered_pin->id);
                if (connections > 0) {
                    ImGui::Text("Connections: %d", connections);
                } else {
                    ImGui::TextDisabled("Not connected");
                }
                // What the pin's hover adds for the settings upstream (a paired
                // speech Data Loader's durations: where they come from).
                std::string note;
                if (!hovered_is_input) {
                    const auto labels = cyxwiz::audio_input_view::CanvasPinLabels(*hovered_node, nodes_, links_);
                    for (size_t i = 0; i < labels.size() && i < hovered_node->outputs.size(); ++i)
                        if (hovered_node->outputs[i].id == hovered_pin->id) note = labels[i].hover_note;
                }
                if (!hovered_pin->description.empty() || !note.empty()) {
                    ImGui::Separator();
                    ImGui::PushTextWrapPos(ImGui::GetFontSize() * 24.0f);
                    if (!hovered_pin->description.empty()) ImGui::TextUnformatted(hovered_pin->description.c_str());
                    if (!note.empty()) ImGui::TextUnformatted(note.c_str());
                    ImGui::PopTextWrapPos();
                }
                ImGui::EndTooltip();
            }
        }

        // A pin tooltip is more specific than its parent node tooltip.
        if (is_node_hovered && !is_pin_hovered) {
            RenderHoveredNodeTooltip(hovered_node_id, active_node);
        }

        // Use the same configuration path as the node context menu. Complex
        // nodes open their registered dialog; simple nodes focus Properties.
        // A collapsed subgraph expands (TOFIX147).
        if (!ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
            node_under_press_ = is_node_hovered && !is_pin_hovered ? hovered_node_id : -1;
        }

        // Moving nodes is one undo step per drag: the graph as the press found
        // it goes on the undo stack when, on release, a node is elsewhere (and
        // the graph is still the same one: a load during the press is not undone).
        const bool press_on_canvas =
            ImGui::IsWindowHovered(ImGuiHoveredFlags_ChildWindows |
                                   ImGuiHoveredFlags_AllowWhenBlockedByActiveItem) &&  // a node's drag button
            ImGui::IsMouseHoveringRect(canvas_origin_, ImVec2(canvas_origin_.x + canvas_size_.x,
                                                              canvas_origin_.y + canvas_size_.y));
        if (ImGui::IsMouseClicked(ImGuiMouseButton_Left) && press_on_canvas) {
            press_snapshot_ = CaptureSnapshot();
            press_snapshot_generation_ = graph_generation_;
        }
        if (press_snapshot_ && ImGui::IsMouseReleased(ImGuiMouseButton_Left)) FinishCanvasPress();
        if (node_under_press_ >= 0 && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) {
            const int clicked = node_under_press_;
            node_under_press_ = -1;
            if (IsSubgraphNode(clicked)) {
                RequestSubgraphAction(clicked, SubgraphRequest::Expand);
            } else {
                ConfigureNode(clicked);
            }
        }

        // A link whose end has a compile error explains itself on hover
        // (TOFIX123): the compiler's own message, as in the Compile popup.
        // During a run, a line on what moves on it.
        int hovered_link_id = -1;
        if (ImNodes::IsLinkHovered(&hovered_link_id)) {
            for (const auto& link : links_) {
                if (!live_compile_ || link.id != hovered_link_id) continue;
                for (const int end : {link.to_node, link.from_node}) {
                    const std::string reason = live_compile_->NodeErrorMessage(end);
                    const MLNode* end_node = FindNodeById(end);
                    if (reason.empty() || !end_node) continue;
                    ImGui::BeginTooltip();
                    ImGui::TextColored(ui::CurrentTokens().caution, "%s: will not compile",
                                       end_node->name.c_str());
                    ImGui::PushTextWrapPos(ImGui::GetFontSize() * 28.0f);
                    ImGui::TextUnformatted(reason.c_str());
                    ImGui::PopTextWrapPos();
                    ImGui::EndTooltip();
                    break;
                }
                break;
            }
            training_flow_->LinkHoverTooltip(hovered_link_id);
        }

        // === Handle right-click context menu AFTER EndNodeEditor ===
        // IsNodeHovered() only works after EndNodeEditor() is called
        // Skip if right-click was on a frame (frame menu already shown)
        if (right_click_detected && !frame_right_clicked_ && !group_right_clicked_) {
            if (is_node_hovered && hovered_node_id >= 0) {
                // Right-click on node - show node-specific menu
                right_clicked_node_id_ = hovered_node_id;
                ImGui::OpenPopup("SingleNodeContextMenu");
            } else if (right_clicked_note >= 0) {
                // A note has its own menu (it opened Add Node before).
                note_menu_id_ = right_clicked_note;
                selected_annotation_id_ = right_clicked_note;
                open_note_menu_ = true;
            } else {
                // Right-click on canvas - show add node menu
                ImGui::OpenPopup("NodeContextMenu");
            }
        }

        // Node-specific context menu (right-click on node)
        if (ImGui::BeginPopup("SingleNodeContextMenu")) {
            ShowSingleNodeContextMenu();
            ImGui::EndPopup();
        }

        // Canvas context menu (right-click on empty space)
        if (ImGui::BeginPopup("NodeContextMenu")) {
            ShowContextMenu();
            ImGui::EndPopup();
        }

        // Node description edit popup
        ShowNodeDescriptionEditPopup();
        RenderFreezePopups();
        ShowRenamePopup();

        // === Handle drag-drop from Node Browser ===
        // Check if a NODE_TYPE payload is being dropped on the canvas
        if (ImGui::BeginDragDropTarget()) {
            if (const ImGuiPayload* payload = ImGui::AcceptDragDropPayload("NODE_TYPE")) {
                // Get the dropped node type
                cyxwiz::NodeType dropped_type = *(const cyxwiz::NodeType*)payload->Data;

                if (!CanAddNodeToGraph(dropped_type)) {
                    spdlog::warn(
                        "Blocked drag-drop graph add for unsupported node type {}",
                        static_cast<int>(dropped_type));
                } else {
                    // Get metadata to create proper node name
                    auto& registry = cyxwiz::NodeMetadataRegistry::Instance();
                    auto* metadata = registry.GetMetadata(dropped_type);
                    std::string node_name = metadata ? metadata->name : "Node";

                    const ImVec2 drop_pos = GridAt(mouse_pos);

                    // Queue node for addition
                    pending_nodes_.emplace_back(
                        static_cast<NodeType>(dropped_type), node_name, drop_pos);

                    spdlog::info("Drag-drop: Adding {} node at ({}, {})", node_name, drop_pos.x, drop_pos.y);
                }
            }

            // An extension node from the Node Browser carries its type id.
            if (const ImGuiPayload* payload = ImGui::AcceptDragDropPayload("EXTENSION_NODE")) {
                const std::string type_id(static_cast<const char*>(payload->Data),
                                          static_cast<size_t>(payload->DataSize));
                if (!CanAddNodeToGraph(NodeType::PluginCustom, type_id)) {
                    spdlog::warn("Blocked drag-drop graph add for extension node '{}'", type_id);
                } else {
                    const ImVec2 drop_pos = GridAt(mouse_pos);
                    pending_nodes_.emplace_back(NodeType::PluginCustom, type_id, drop_pos);
                    spdlog::info("Drag-drop: Adding extension node {} at ({}, {})",
                                 type_id, drop_pos.x, drop_pos.y);
                }
            }

            // Handle ANNOTATION drag-drop
            if (ImGui::AcceptDragDropPayload("ANNOTATION") != nullptr) {
                const ImVec2 drop_pos = GridAt(mouse_pos);

                // Add annotation at drop position
                AddAnnotationAt(drop_pos);
                spdlog::info("Drag-drop: Adding annotation at ({}, {})", drop_pos.x, drop_pos.y);
            }

            // Handle STUDIO_FRAME drag-drop
            if (ImGui::AcceptDragDropPayload("STUDIO_FRAME") != nullptr) {
                const ImVec2 drop_pos = GridAt(mouse_pos);

                // Add frame at drop position
                AddFrameAt(drop_pos);
                spdlog::info("Drag-drop: Adding frame at ({}, {})", drop_pos.x, drop_pos.y);
            }
            ImGui::EndDragDropTarget();
        }

        // Pop zoom style variables
        ImNodes::PopStyleVar(5);

        RenderCanvasFooter();
        if (nodes_.empty() && pending_nodes_.empty()) RenderEmptyCanvas();
        // Render minimap overlay in bottom-right corner, above the footer
        if (show_minimap_) {
            RenderMinimap();
        }
        RenderSavedPatternNotice();
        RenderLinkRefusalNotice();

        // Process any pending node additions (deferred to avoid modifying nodes_ during ImNodes rendering)
        if (!pending_nodes_.empty()) {
            SaveUndoState();  // Save state before adding nodes
        }
        std::vector<int> configure_ids;
        for (const auto& pending : pending_nodes_) {
            // The Nodes panel's Recent; extension nodes share one type.
            if (pending.type != NodeType::PluginCustom) cyxwiz::NodeMetadataRegistry::Instance().RecordUsage(pending.type);
            MLNode node = CreateNode(pending.type, pending.name);
            // Nothing feeds it yet: the graph it joins decides (a Normalize on audio starts at Per bin).
            cyxwiz::ApplyNewNodeGraphDefaults(node, nodes_, links_);
            ApplyUserNodeDefaults(node);
            for (const auto& [key, value] : pending.initial_parameters) node.parameters[key] = value;

            nodes_.push_back(node);

            ImVec2 position = pending.position;
            if (position.x == kPlaceInFreeSpot.x && position.y == kPlaceInFreeSpot.y) {
                // Now, after EndNodeEditor, with the nodes queued before it placed.
                position = FindEmptyPosition();
                RevealIfOffScreen(position, ImVec2(140.0f, 110.0f));
            }

            // Set node position; known at once, so the next node queued this
            // frame finds it taken (FindEmptyPosition).
            ImNodes::SetNodeGridSpacePos(node.id, position);
            cached_node_positions_[node.id] = position;

            // Select the newly created node so it's highlighted
            ImNodes::ClearNodeSelection();
            ImNodes::SelectNode(node.id);
            selected_node_id_ = node.id;

            spdlog::info("Added node: {} (ID: {}) at position ({}, {})",
                        pending.name, node.id, position.x, position.y);
            if (pending.open_configuration) configure_ids.push_back(node.id);

            // A node reading it, to its right (a kept test's Test Evaluation).
            if (pending.then_type && !node.outputs.empty()) {
                MLNode then = CreateNode(*pending.then_type, pending.then_name);
                cyxwiz::ApplyNewNodeGraphDefaults(then, nodes_, links_, node.id);
                ApplyUserNodeDefaults(then);
                if (!then.inputs.empty()) {
                    links_.push_back({next_link_id_++, node.id, node.outputs.front().id, then.id, then.inputs.front().id,
                                      LinkType::TensorFlow});
                    const int then_id = then.id;
                    nodes_.push_back(std::move(then));
                    ImNodes::SetNodeGridSpacePos(then_id, ImVec2(position.x + 260.0f, position.y));
                    ImNodes::ClearNodeSelection();
                    ImNodes::SelectNode(then_id);
                    selected_node_id_ = then_id;
                    spdlog::info("Added node: {} (ID: {}) reading node {}", pending.then_name, then_id, node.id);
                }
            }
        }
        if (!pending_nodes_.empty()) {
            RebuildPinLookup();  // Rebuild pin lookup after adding nodes
        }
        pending_nodes_.clear();
        for (int id : configure_ids) ConfigureNode(id);

        // Handle interactions AFTER EndNodeEditor() - this is when ImNodes processes them
        HandleInteractions();
        // Frame controls queue mutations until ImNodes has finished this frame.
        if (frame_actions.collapse >= 0) {
            frame_selected_subgraph_id_ = -1;
            CollapseSubgraph(frame_actions.collapse);
        }
        if (frame_actions.select >= 0) {
            // The wrapper of an expanded subgraph is not an ImNodes node, so
            // its selection lives here, beside ImNodes' selection.
            ImNodes::ClearNodeSelection();
            selected_node_ids_.clear();
            selected_node_id_ = -1;
            frame_selected_subgraph_id_ = frame_actions.select;
        } else if (frame_selected_subgraph_id_ >= 0 && ImGui::IsMouseClicked(ImGuiMouseButton_Left) &&
                   ImGui::IsWindowHovered(ImGuiHoveredFlags_ChildWindows) && !frame_actions.header_hovered) {
            // A click anywhere else on the canvas ends it (a node click then
            // selects that node below).
            frame_selected_subgraph_id_ = -1;
            if (properties_panel_) properties_panel_->ClearSelection();
        }

        // Handle keyboard shortcuts (Ctrl+Z, Ctrl+C, etc.)
        HandleKeyboardShortcuts();

        // Show search bar if visible (Ctrl+F to toggle)
        ShowSearchBar();

        // Show node add search (top-right search box for quick node creation)
        ShowNodeAddSearch();

        // Update properties panel with selected node
        const int num_selected = ImNodes::NumSelectedNodes();

        // Sync selected_node_ids_ with ImNodes' selection state
        if (num_selected > 0) {
            std::vector<int> imnodes_selection(num_selected);
            ImNodes::GetSelectedNodes(imnodes_selection.data());

            // Only update if selection changed
            bool selection_changed = (selected_node_ids_.size() != static_cast<size_t>(num_selected));
            if (!selection_changed) {
                for (int i = 0; i < num_selected; ++i) {
                    if (std::find(selected_node_ids_.begin(), selected_node_ids_.end(),
                                  imnodes_selection[i]) == selected_node_ids_.end()) {
                        selection_changed = true;
                        break;
                    }
                }
            }

            if (selection_changed) {
                selected_node_ids_ = std::move(imnodes_selection);
            }
        } else {
            selected_node_ids_.clear();
        }

        if (properties_panel_) {
            if (num_selected == 1 && !nodes_.empty()) {
                int selected_nodes[1];
                ImNodes::GetSelectedNodes(selected_nodes);
                int new_selected_id = selected_nodes[0];

                // Validate the node ID - skip if invalid (stale data after ClearGraph)
                if (new_selected_id <= 0) {
                    // Invalid node ID, treat as no selection
                    if (selected_node_id_ != -1) {
                        selected_node_id_ = -1;
                        properties_panel_->ClearSelection();
                    }
                } else if (new_selected_id != selected_node_id_) {
                    // Only log if selection changed
                    spdlog::debug("Node selection changed to ID: {}", new_selected_id);

                    // Find the selected node and pass it to the properties panel
                    MLNode* selected = nullptr;
                    for (auto& node : nodes_) {
                        if (node.id == new_selected_id) {
                            selected = &node;
                            spdlog::debug("Found selected node: id={}, type={}, name={}",
                                         node.id, static_cast<int>(node.type), node.name);
                            break;
                        }
                    }

                    if (selected) {
                        selected_node_id_ = new_selected_id;
                        spdlog::debug("About to call SetSelectedNode with node id={}", selected->id);
                        properties_panel_->SetSelectedNode(selected);
                        spdlog::debug("SetSelectedNode completed successfully");
                    } else {
                        // Not one of our nodes (an index ImNodes kept for a node it
                        // never drew): drop the selection so it is not read again
                        // every frame.
                        spdlog::debug("Selection ID {} not found in nodes vector; selection cleared", new_selected_id);
                        ImNodes::ClearNodeSelection();
                    }
                } else {
                    // Selection unchanged, update silently
                    MLNode* selected = nullptr;
                    for (auto& node : nodes_) {
                        if (node.id == selected_node_id_) {
                            selected = &node;
                            break;
                        }
                    }
                    if (selected) {
                        properties_panel_->SetSelectedNode(selected);
                    }
                }
            } else if (num_selected == 0 && selected_node_id_ != -1) {
                spdlog::debug("Node deselected");
                selected_node_id_ = -1;
                properties_panel_->ClearSelection();
            }
            if (num_selected > 0) frame_selected_subgraph_id_ = -1;
            if (frame_selected_subgraph_id_ >= 0) {
                // Re-resolved every frame, like a canvas selection; it ends when
                // the subgraph collapses or is gone.
                const SubgraphData* data = GetSubgraphData(frame_selected_subgraph_id_);
                MLNode* wrapper = data && data->expanded ? FindNodeById(frame_selected_subgraph_id_) : nullptr;
                if (wrapper) {
                    properties_panel_->SetSelectedNode(wrapper);
                } else {
                    frame_selected_subgraph_id_ = -1;
                    properties_panel_->ClearSelection();
                }
            }
        }
        // The Info panel follows the canvas selection, as it follows a click
        // in the Nodes panel: once per newly selected node, any node type.
        const int info_id = frame_selected_subgraph_id_ >= 0 ? frame_selected_subgraph_id_ : selected_node_id_;
        if (info_id != info_node_id_) {
            info_node_id_ = info_id;
            if (const MLNode* node = info_id > 0 ? FindNodeById(info_id) : nullptr; node && node_selected_callback_) {
                node_selected_callback_(node);
                info_shown_id_ = info_id;
                info_shown_type_ = node->type;
                info_shown_extension_ = node->extension_type_id;
            }
        }
        // A deselect keeps the node in the Info panel; a removed node leaves
        // it (a node of another type under the same id is another node).
        const MLNode* shown = info_shown_id_ > 0 ? FindNodeById(info_shown_id_) : nullptr;
        if (info_shown_id_ > 0 &&
            (!shown || shown->type != info_shown_type_ || shown->extension_type_id != info_shown_extension_)) {
            info_shown_id_ = -1;
            if (node_selected_callback_) node_selected_callback_(nullptr);
        }
    }
    ImGui::End();

    // Outside the Studio Begin/End body: inactive dock tabs skip that body.
    // Open in this render scope, not in the caller's asset-browser/menu scope.
    DrawStudioDialogs();

    // Plot nodes: result lane and their Plot windows (TOFIX134 P2).
    RenderPlotNodes();
}

void NodeEditor::FinishCanvasPress() {
    if (!press_snapshot_) return;
    bool moved = false;
    for (const auto& [id, pos] : cached_node_positions_) {
        const auto before = press_snapshot_->positions.find(id);
        if (before != press_snapshot_->positions.end() &&
            (std::abs(before->second.x - pos.x) > 0.5f || std::abs(before->second.y - pos.y) > 0.5f)) {
            moved = true;
            break;
        }
    }
    if (moved && press_snapshot_generation_ == graph_generation_) {
        PushUndoSnapshot(std::move(*press_snapshot_));
    }
    press_snapshot_.reset();
}

void NodeEditor::EndPressCanvasMissed() {
    // The drags that follow the pointer while the button is down: ImNodes'
    // own, a node's icon, a frame's header or corner, a note's title.
    editor_context_->ClickInteraction.Type = ImNodesClickInteractionType_None;
    dragging_knime_node_id_ = -1;
    dragging_frame_id_ = -1;
    resizing_frame_id_ = -1;
    if (dragging_annotation_id_ >= 0) {
        for (const auto& annotation : annotations_) {
            if (annotation.id != dragging_annotation_id_) continue;
            if (note_press_snapshot_ && (annotation.position.x != note_press_position_.x ||
                                         annotation.position.y != note_press_position_.y))
                PushUndoSnapshot(std::move(*note_press_snapshot_));
            break;
        }
        dragging_annotation_id_ = -1;
        note_press_snapshot_.reset();
    }
    // Where the nodes were when the canvas was last drawn is where the
    // press left them: a move before it hid is one undo step.
    FinishCanvasPress();
}

void NodeEditor::RenderEmptyCanvas() {
    namespace st = cyxwiz::studio_toolbar;
    const ui::Tokens& t = ui::CurrentTokens();
    if (canvas_size_.x < 240.0f || canvas_size_.y < 160.0f) return;
    if (!starter_graphs_found_) {
        starter_graphs_ = FindStarterGraphs();
        starter_graphs_found_ = true;
    }
    const st::EmptyCanvas text;
    // Two overlays of the canvas, in its centre, drawn and clipped with it (a
    // window of its own was drawn over windows floating above the Studio). The
    // words take no input (a node dropped on them, a right-click or the wheel
    // reach the canvas, as the hint says); only the buttons below them do.
    // Both are sized here, so they are centred in the frame they first show.
    const ImGuiStyle& style = ImGui::GetStyle();
    const float centre_x = canvas_origin_.x + canvas_size_.x * 0.5f;
    const ImGuiWindowFlags flags = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoBackground |
                                   ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoNav |
                                   ImGuiWindowFlags_NoMove;

    const float wrap = std::min(canvas_size_.x - 48.0f, ImGui::GetFontSize() * 26.0f);
    const float words_w = wrap + style.WindowPadding.x * 2.0f;
    const float words_h = style.WindowPadding.y * 2.0f + style.ItemSpacing.y * 2.0f +
                          ImGui::CalcTextSize(text.title, nullptr, false, wrap).y +
                          ImGui::CalcTextSize(text.hint, nullptr, false, wrap).y;

    const char* search = ICON_FA_MAGNIFYING_GLASS " Search nodes";
    const char* panel = ICON_FA_CUBES " Open the Nodes panel";
    const char* example = ICON_FA_DIAGRAM_PROJECT " Open an example graph " ICON_FA_CHEVRON_DOWN;
    std::vector<const char*> labels{search};
    if (open_nodes_panel_callback_) labels.push_back(panel);
    if (!starter_graphs_.empty()) labels.push_back(example);
    float row_w = 0.0f;
    float widest = 0.0f;
    for (const char* label : labels) {
        const float w = ui::ButtonWidth(label, ui::ButtonSize::Small);
        row_w += w;
        widest = std::max(widest, w);
    }
    row_w += style.ItemSpacing.x * static_cast<float>(labels.size() - 1);
    // One row when it fits the canvas, else one button per line, centred
    const bool one_row = row_w + style.WindowPadding.x * 2.0f <= canvas_size_.x - 24.0f;
    const float rows = one_row ? 1.0f : static_cast<float>(labels.size());
    const float actions_w = (one_row ? row_w : widest) + style.WindowPadding.x * 2.0f;
    const float actions_h = rows * ui::ButtonHeight(ui::ButtonSize::Small) + (rows - 1.0f) * style.ItemSpacing.y +
                            style.WindowPadding.y * 2.0f;

    // Shown whole or not at all: never cut by the canvas edges or the footer
    const float room_h = canvas_size_.y - kCanvasFooterHeight - 16.0f;
    if (words_h + actions_h > room_h || std::max(words_w, actions_w) > canvas_size_.x - 16.0f) return;
    const float top = canvas_origin_.y + 8.0f;
    const float words_y = std::clamp(canvas_origin_.y + canvas_size_.y * 0.40f - words_h * 0.5f, top,
                                     top + room_h - words_h - actions_h);

    if (::gui::BeginCanvasOverlay("##EmptyCanvas", centre_x - words_w * 0.5f, words_y, words_w, words_h,
                                  flags | ImGuiWindowFlags_NoInputs, true)) {
        const auto centred = [wrap](const char* line, const ImVec4& colour) {
            const float w = std::min(ImGui::CalcTextSize(line).x, wrap);
            ImGui::SetCursorPosX(ImGui::GetCursorPosX() + std::max(0.0f, (wrap - w) * 0.5f));
            ImGui::PushTextWrapPos(ImGui::GetCursorPosX() + wrap);
            ImGui::TextColored(colour, "%s", line);
            ImGui::PopTextWrapPos();
        };
        ImGui::Dummy(ImVec2(wrap, 0.0f));
        centred(text.title, t.text_bright);
        centred(text.hint, t.text_dim);
    }
    ::gui::EndCanvasOverlay();

    // Before each button: beside the last one, or centred on a line of its own
    const auto place = [&](const char* label, bool first) {
        if (one_row) {
            if (!first) ImGui::SameLine();
            return;
        }
        ImGui::SetCursorPosX(style.WindowPadding.x + (widest - ui::ButtonWidth(label, ui::ButtonSize::Small)) * 0.5f);
    };
    if (::gui::BeginCanvasOverlay("##EmptyCanvasActions", centre_x - actions_w * 0.5f, words_y + words_h, actions_w,
                                  actions_h, flags, true)) {
        place(search, true);
        if (ui::SecondaryButton(search)) {
            node_add_search_.just_activated = true;
            node_add_search_.is_active = true;
        }
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("The box at the top right of the canvas: type a node's name");
        if (open_nodes_panel_callback_) {
            place(panel, false);
            if (ui::SecondaryButton(panel)) open_nodes_panel_callback_();
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("Drag a node from it onto the canvas");
        }
        if (!starter_graphs_.empty()) {
            place(example, false);
            if (ui::SecondaryButton(example)) ImGui::OpenPopup("##example_graphs");
            if (ImGui::BeginPopup("##example_graphs")) {
                for (const auto& starter : starter_graphs_) {
                    const std::string label = starter.icon + "  " + starter.title;
                    if (ImGui::MenuItem(label.c_str())) pending_example_path_ = starter.path;
                    if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s\n%s", starter.description.c_str(), starter.path.c_str());
                }
                ImGui::EndPopup();
            }
        }
    }
    ::gui::EndCanvasOverlay();
}

// The Studio's notices and questions (TOFIX129 A3-8), on the shared dialog
// helpers: one look, Escape cancels, the action on the right.
void NodeEditor::DrawStudioDialogs() {
    if (graph_busy_dialog_pending_) {
        ImGui::OpenPopup("Graph busy##GraphReplacement");
        graph_busy_dialog_pending_ = false;
    }
    const std::string busy = graph_busy_message_ + "\n\nThe requested graph change was not applied.";
    ui::MessageDialog("Graph busy##GraphReplacement", busy.c_str());

    if (pipeline_notice_pending_) {
        ImGui::OpenPopup("Pipeline##PipelineNotice");
        pipeline_notice_pending_ = false;
    }
    ui::MessageDialog("Pipeline##PipelineNotice", pipeline_notice_.c_str());

    // Pending until it is dismissed: for a graph named on the command line the
    // panels take the focus in the first frames, which closes an open popup,
    // and the refusal was never seen. It waits while another popup is open.
    if (load_refusal_pending_ &&
        !ImGui::IsPopupOpen("", ImGuiPopupFlags_AnyPopupId | ImGuiPopupFlags_AnyPopupLevel))
        ImGui::OpenPopup("Graph not opened##LoadRefusal");
    if (ui::MessageDialog("Graph not opened##LoadRefusal", load_refusal_.c_str())) load_refusal_pending_ = false;

    if (save_refusal_pending_) {
        ImGui::OpenPopup("Nothing to save yet##SaveRefusal");
        save_refusal_pending_ = false;
    }
    ui::MessageDialog("Nothing to save yet##SaveRefusal", cyxwiz::studio_toolbar::SaveRefusal(0).c_str());
    DrawSavePatternDialog();

    // A 4-D output wired into a layer that takes (batch, features): offer a
    // Flatten between them. Cancel leaves the graph as it was.
    const MLNode* from = FindNodeById(pending_flatten_from_node_);
    const MLNode* to = FindNodeById(pending_flatten_to_node_);
    if (show_auto_insert_flatten_dialog_) {
        ImGui::OpenPopup("###insert_flatten");
        show_auto_insert_flatten_dialog_ = false;
    }
    const std::string to_name = to ? to->name : std::string("This layer");
    const std::string title = to_name + " needs a flat input###insert_flatten";
    const std::string message =
        (from ? from->name : std::string("The node before it")) +
        " gives a 4-D output (batch, height, width, channels); " + to_name +
        " takes a flat input (batch, features).\n\nInsert a Flatten between them? Ctrl+Z removes it.";
    if (ui::ConfirmDialog(title.c_str(), message.c_str(), "Insert Flatten") == ui::DialogResult::Primary) InsertFlatten();
}

void NodeEditor::InsertFlatten() {
    const MLNode* from_node = FindNodeById(pending_flatten_from_node_);
    const MLNode* to_node = FindNodeById(pending_flatten_to_node_);
    if (!from_node || !to_node) return;
    // The state before the change, so Undo removes the Flatten.
    SaveUndoState();
    const std::string from_name = from_node->name, to_name = to_node->name;
    MLNode flatten_node = CreateNode(NodeType::Flatten, "Flatten");

    // Midway between the two, from the positions cached while the canvas
    // was drawn (ImNodes' own are only valid inside its scope).
    const auto from_it = cached_node_positions_.find(pending_flatten_from_node_);
    const auto to_it = cached_node_positions_.find(pending_flatten_to_node_);
    const ImVec2 from_pos = from_it != cached_node_positions_.end() ? from_it->second : ImVec2(0, 0);
    const ImVec2 to_pos = to_it != cached_node_positions_.end() ? to_it->second : from_pos;
    const ImVec2 flatten_pos((from_pos.x + to_pos.x) / 2.0f, (from_pos.y + to_pos.y) / 2.0f);

    // from_node / to_node point into nodes_: not used after this.
    const int flatten_in = flatten_node.inputs[0].id;
    const int flatten_out = flatten_node.outputs[0].id;
    const int flatten_id = flatten_node.id;
    nodes_.push_back(std::move(flatten_node));
    pending_positions_[flatten_id] = flatten_pos;
    pending_positions_frames_ = 3;  // Apply position for 3 frames

    // from -> Flatten -> to
    CreateLink(pending_flatten_from_pin_, flatten_in, pending_flatten_from_node_, flatten_id);
    CreateLink(flatten_out, pending_flatten_to_pin_, flatten_id, pending_flatten_to_node_);
    RebuildPinLookup();
    spdlog::info("Inserted a Flatten node between {} and {} (Ctrl+Z removes it)", from_name, to_name);
}

// ShowToolbar: node_editor_toolbar.cpp (Studio nav, approved board 7).

void NodeEditor::RenderMinimap() {
    // Drawn whenever it is switched on; an empty canvas (new graph, Clear All)
    // shows an empty overview instead of hiding the minimap.
    const ui::Tokens& t = ui::CurrentTokens();

    // Get parent window position and size for calculating minimap position
    ImVec2 parent_window_pos = ImGui::GetWindowPos();
    // Get content region to properly account for toolbar/title bar
    ImVec2 content_min = ImGui::GetWindowContentRegionMin();
    ImVec2 content_max = ImGui::GetWindowContentRegionMax();
    // Additional offset for the toolbar and separator rendered before the node canvas
    float toolbar_offset = ImGui::GetFrameHeight() + ImGui::GetStyle().ItemSpacing.y + 10.0f;
    float content_top = parent_window_pos.y + content_min.y + toolbar_offset;
    float content_bottom = parent_window_pos.y + content_max.y - kCanvasFooterHeight;
    float content_left = parent_window_pos.x + content_min.x;
    float content_right = parent_window_pos.x + content_max.x;
    // A window of its own: on a canvas smaller than the minimap it drew over
    // the panels beside, so it waits until the canvas has room.
    if (content_right - content_left < minimap_size_.x + 20.0f ||
        content_bottom - content_top < minimap_size_.y + 20.0f)
        return;

    // Define corner positions
    const float padding = 10.0f;

    auto getCornerPos = [&](MinimapPosition pos) -> ImVec2 {
        switch (pos) {
            case MinimapPosition::TopLeft:
                return ImVec2(content_left + padding, content_top + padding);
            case MinimapPosition::TopRight:
                return ImVec2(content_right - minimap_size_.x - padding, content_top + padding);
            case MinimapPosition::BottomLeft:
                return ImVec2(content_left + padding, content_bottom - minimap_size_.y - padding);
            case MinimapPosition::BottomRight:
            default:
                return ImVec2(content_right - minimap_size_.x - padding, content_bottom - minimap_size_.y - padding);
        }
    };

    // Calculate minimap position (always use fixed corner position)
    ImVec2 minimap_pos = getCornerPos(minimap_position_);

    // A node under the minimap shows through it (TOFIX129 A4-6, owner
    // 2026-11-14): the minimap fades to a third while one is beneath it and
    // the mouse is not on it (on a short canvas it hid Dense 2 and its name).
    bool fade = false;
    {
        const ImVec2 mouse = ImGui::GetIO().MousePos;
        const bool hovered = mouse.x >= minimap_pos.x && mouse.x <= minimap_pos.x + minimap_size_.x &&
                             mouse.y >= minimap_pos.y && mouse.y <= minimap_pos.y + minimap_size_.y;
        const ImVec2 panning = ImNodes::EditorContextGetPanning();
        for (const auto& [id, at] : cached_node_positions_) {
            if (hovered) break;
            const ImVec2 lo(canvas_origin_.x + at.x * zoom_ + panning.x, canvas_origin_.y + at.y * zoom_ + panning.y - 22.0f * zoom_);
            const ImVec2 hi(lo.x + 140.0f * zoom_, lo.y + 132.0f * zoom_);  // the box, its name above, its pins
            if (lo.x < minimap_pos.x + minimap_size_.x && hi.x > minimap_pos.x &&
                lo.y < minimap_pos.y + minimap_size_.y && hi.y > minimap_pos.y) {
                fade = true;
                break;
            }
        }
    }

    // The minimap: an overlay on the canvas, with the Studio window
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0, 0));
    ImGui::PushStyleVar(ImGuiStyleVar_ChildRounding, 6.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_ChildBorderSize, 1.0f);
    ImGui::PushStyleColor(ImGuiCol_ChildBg,
                          ui::WithAlpha(t.bg_panel, 0.94f));
    ImGui::PushStyleColor(ImGuiCol_TitleBg, t.bg_bar);
    ImGui::PushStyleColor(ImGuiCol_TitleBgActive, t.bg_bar);
    ImGui::PushStyleColor(ImGuiCol_Border, t.border);

    ImGuiWindowFlags window_flags = ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize |
                                    ImGuiWindowFlags_NoScrollbar |
                                    ImGuiWindowFlags_NoScrollWithMouse | ImGuiWindowFlags_NoCollapse |
                                    ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoDocking |
                                    ImGuiWindowFlags_NoMove;  // We handle movement manually


    if (::gui::BeginCanvasOverlay("##MinimapWindow", minimap_pos.x, minimap_pos.y, minimap_size_.x, minimap_size_.y,
                                  window_flags, false, true)) {
        // Draw subtle grid pattern on background
        ImDrawList* bg_draw_list = ImGui::GetWindowDrawList();
        ImVec2 win_pos = ImGui::GetWindowPos();
        ImVec2 win_size = ImGui::GetWindowSize();
        const float grid_step = 20.0f;
        ImU32 grid_color = ImGui::GetColorU32(ui::WithAlpha(t.border, 0.35f));
        for (float x = win_pos.x; x < win_pos.x + win_size.x; x += grid_step) {
            bg_draw_list->AddLine(ImVec2(x, win_pos.y), ImVec2(x, win_pos.y + win_size.y), grid_color);
        }
        for (float y = win_pos.y; y < win_pos.y + win_size.y; y += grid_step) {
            bg_draw_list->AddLine(ImVec2(win_pos.x, y), ImVec2(win_pos.x + win_size.x, y), grid_color);
        }

        // Draw stats header bar at top
        const float header_height = 16.0f;
        bg_draw_list->AddRectFilled(
            win_pos,
            ImVec2(win_pos.x + win_size.x, win_pos.y + header_height),
            ImGui::GetColorU32(t.bg_bar), 6.0f, ImDrawFlags_RoundCornersTop
        );
        bg_draw_list->AddLine(
            ImVec2(win_pos.x, win_pos.y + header_height),
            ImVec2(win_pos.x + win_size.x, win_pos.y + header_height),
            ImGui::GetColorU32(t.border_soft)
        );

        // Stats (or an empty-canvas note) and a close button in the header.
        char stats_text[64];
        if (nodes_.empty()) {
            snprintf(stats_text, sizeof(stats_text), "Empty canvas");
        } else {
            snprintf(stats_text, sizeof(stats_text), "%zu nodes | %zu links", nodes_.size(), links_.size());
        }
        ImVec2 text_size = ImGui::CalcTextSize(stats_text);
        bg_draw_list->AddText(
            ImVec2(win_pos.x + (win_size.x - text_size.x) * 0.5f,
                   win_pos.y + (header_height - text_size.y) * 0.5f),
            ImGui::GetColorU32(t.text_dim),
            stats_text
        );
        {
            const char* close_icon = ICON_FA_XMARK;
            const ImVec2 close_size = ImGui::CalcTextSize(close_icon);
            const ImVec2 close_pos(win_pos.x + win_size.x - close_size.x - 6.0f,
                                   win_pos.y + (header_height - close_size.y) * 0.5f);
            const bool close_hovered = ImGui::IsMouseHoveringRect(
                ImVec2(close_pos.x - 3.0f, win_pos.y),
                ImVec2(win_pos.x + win_size.x, win_pos.y + header_height));
            bg_draw_list->AddText(close_pos,
                                  ImGui::GetColorU32(close_hovered ? t.text : t.text_faint),
                                  close_icon);
            if (close_hovered && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
                show_minimap_ = false;
            }
        }

        // Get the draw list for this window
        ImDrawList* draw_list = ImGui::GetWindowDrawList();
        ImVec2 window_pos = ImGui::GetWindowPos();
        ImVec2 window_size = ImGui::GetWindowSize();

        // Store screen-space bounds for input blocking in Render()
        minimap_screen_min_ = window_pos;
        minimap_screen_max_ = ImVec2(window_pos.x + window_size.x, window_pos.y + window_size.y);

        // Check if mouse is over minimap window (for external use)
        ImVec2 mouse_pos = ImGui::GetMousePos();
        mouse_over_minimap_ = ImGui::IsWindowHovered(ImGuiHoveredFlags_AllowWhenBlockedByActiveItem);

        // Add invisible button covering the entire window to capture all mouse input
        // This prevents mouse events from passing through to the node editor canvas
        ImGui::SetCursorPos(ImVec2(0, 0));
        ImGui::InvisibleButton("##MinimapInputCapture", window_size);

    // Calculate bounding box of all nodes in grid space
    float min_x = FLT_MAX, min_y = FLT_MAX;
    float max_x = -FLT_MAX, max_y = -FLT_MAX;

    for (const auto& node : nodes_) {
        if (detail::IsExpandedSubgraph(node.id, subgraphs_)) continue;
        // Only nodes ImNodes placed this frame: a node it has not seen (added
        // or loaded while the canvas drew) has no position yet, and asking
        // ImNodes for one read outside its node pool.
        if (!placed_this_frame_.count(node.id)) continue;
        ImVec2 node_pos = cached_node_positions_.at(node.id);
        ImVec2 node_dims = ImNodes::GetNodeDimensions(node.id);

        min_x = std::min(min_x, node_pos.x);
        min_y = std::min(min_y, node_pos.y);
        max_x = std::max(max_x, node_pos.x + node_dims.x);
        max_y = std::max(max_y, node_pos.y + node_dims.y);
    }

    if (min_x == FLT_MAX) {
        const ImVec2 view_pan = ImNodes::EditorContextGetPanning();
        const ImVec2 view_size = ImGui::GetContentRegionAvail();
        min_x = -view_pan.x;
        min_y = -view_pan.y;
        max_x = -view_pan.x + std::max(view_size.x, 200.0f);
        max_y = -view_pan.y + std::max(view_size.y, 120.0f);
    }

    // Add padding to bounds
    const float bounds_padding = 100.0f;
    min_x -= bounds_padding;
    min_y -= bounds_padding;
    max_x += bounds_padding;
    max_y += bounds_padding;

    float graph_width = max_x - min_x;
    float graph_height = max_y - min_y;

    // Calculate scale to fit graph in minimap
    float scale_x = (minimap_size_.x - 4.0f) / graph_width;
    float scale_y = (minimap_size_.y - 4.0f) / graph_height;
    float scale = std::min(scale_x, scale_y);

    // Center the graph in minimap content area
    float offset_x = (window_size.x - graph_width * scale) * 0.5f;
    float offset_y = (window_size.y - graph_height * scale) * 0.5f;

    // Lambda to convert grid space to minimap space
    auto gridToMinimap = [&](ImVec2 grid_pos) -> ImVec2 {
        return ImVec2(
            window_pos.x + offset_x + (grid_pos.x - min_x) * scale,
            window_pos.y + offset_y + (grid_pos.y - min_y) * scale
        );
    };


    // Draw links first (underneath nodes)
    for (const auto& saved_link : links_) {
        const auto display = detail::DisplaySubgraphLink(saved_link, nodes_, subgraphs_);
        if (!display) continue;
        const auto& link = *display;
        // Find source and destination nodes
        const MLNode* from_node = nullptr;
        const MLNode* to_node = nullptr;
        ImVec2 from_pos, to_pos;

        for (const auto& node : nodes_) {
            // Check output pins for source
            if (!placed_this_frame_.count(node.id)) continue;  // not placed yet
            for (const auto& pin : node.outputs) {
                if (pin.id == link.from_pin) {
                    from_node = &node;
                    ImVec2 node_pos = cached_node_positions_.at(node.id);
                    ImVec2 node_dims = ImNodes::GetNodeDimensions(node.id);
                    from_pos = ImVec2(node_pos.x + node_dims.x, node_pos.y + node_dims.y * 0.5f);
                    break;
                }
            }
            // Check input pins for destination
            for (const auto& pin : node.inputs) {
                if (pin.id == link.to_pin) {
                    to_node = &node;
                    ImVec2 node_pos = cached_node_positions_.at(node.id);
                    ImVec2 node_dims = ImNodes::GetNodeDimensions(node.id);
                    to_pos = ImVec2(node_pos.x, node_pos.y + node_dims.y * 0.5f);
                    break;
                }
            }
            if (from_node && to_node) break;
        }

        if (from_node && to_node) {
            ImVec2 mm_from = gridToMinimap(from_pos);
            ImVec2 mm_to = gridToMinimap(to_pos);
            // Use a gradient-like effect: brighter in middle
            ImU32 link_color = training_flow_->Shows() ?
                ui::ToU32(ui::WithAlpha(t.running, 180.0f / 255.0f)) :  // a model or RL run trains
                ui::ToU32(ui::WithAlpha(t.text_dim, 160.0f / 255.0f));
            draw_list->AddLine(mm_from, mm_to, link_color, 1.5f);
        }
    }

    // Draw nodes
    for (const auto& node : nodes_) {
        if (detail::IsExpandedSubgraph(node.id, subgraphs_)) continue;
        if (!placed_this_frame_.count(node.id)) continue;  // not placed yet
        ImVec2 node_pos = cached_node_positions_.at(node.id);
        ImVec2 node_dims = ImNodes::GetNodeDimensions(node.id);

        ImVec2 mm_pos = gridToMinimap(node_pos);
        ImVec2 mm_size = ImVec2(
            std::max(4.0f, node_dims.x * scale),
            std::max(3.0f, node_dims.y * scale)
        );

        // Get node color based on type
        unsigned int color = GetNodeColor(node.type);
        ImU32 fill_color = ui::ToU32(ui::WithAlpha(ImGui::ColorConvertU32ToFloat4(color), 200.0f / 255.0f));

        // Check if node is selected (support multi-selection)
        bool is_selected = ImNodes::IsNodeSelected(node.id);

        // Draw node with rounded corners
        draw_list->AddRectFilled(mm_pos, ImVec2(mm_pos.x + mm_size.x, mm_pos.y + mm_size.y), fill_color, 3.0f);

        // Draw subtle border for all nodes
        draw_list->AddRect(mm_pos, ImVec2(mm_pos.x + mm_size.x, mm_pos.y + mm_size.y),
            ui::ToU32(ui::WithAlpha(t.text, 40.0f / 255.0f)), 3.0f, 0, 1.0f);

        if (is_selected) {
            // Blue glow effect matching main editor
            for (int i = 2; i >= 0; --i) {
                float offset = (i + 1) * 1.5f;
                int alpha = 40 * (3 - i);  // 120, 80, 40
                draw_list->AddRect(
                    ImVec2(mm_pos.x - offset, mm_pos.y - offset),
                    ImVec2(mm_pos.x + mm_size.x + offset, mm_pos.y + mm_size.y + offset),
                    ui::ToU32(ui::WithAlpha(t.accent_text, alpha / 255.0f)), 3.0f, 0, 1.5f
                );
            }
            // Bright selection border
            draw_list->AddRect(mm_pos, ImVec2(mm_pos.x + mm_size.x, mm_pos.y + mm_size.y),
                ui::ToU32(t.accent_text), 3.0f, 0, 2.0f);
        }
    }

    // Draw viewport rectangle: the canvas in grid space (screen = grid * zoom + panning)
    ImVec2 panning = ImNodes::EditorContextGetPanning();
    ImVec2 viewport_min_grid = ImVec2(-panning.x / zoom_, -panning.y / zoom_);
    ImVec2 viewport_max_grid = ImVec2((-panning.x + canvas_size_.x) / zoom_, (-panning.y + canvas_size_.y) / zoom_);

    ImVec2 viewport_mm_min = gridToMinimap(viewport_min_grid);
    ImVec2 viewport_mm_max = gridToMinimap(viewport_max_grid);

    // Clamp viewport rect to minimap bounds
    viewport_mm_min.x = std::max(viewport_mm_min.x, window_pos.x);
    viewport_mm_min.y = std::max(viewport_mm_min.y, window_pos.y);
    viewport_mm_max.x = std::min(viewport_mm_max.x, window_pos.x + window_size.x);
    viewport_mm_max.y = std::min(viewport_mm_max.y, window_pos.y + window_size.y);

    // Draw semi-transparent viewport indicator with enhanced styling
    draw_list->AddRectFilled(viewport_mm_min, viewport_mm_max, ui::ToU32(ui::WithAlpha(t.accent, 35.0f / 255.0f)));

    // Draw viewport border with rounded corners
    draw_list->AddRect(viewport_mm_min, viewport_mm_max, ui::ToU32(ui::WithAlpha(t.accent_text, 220.0f / 255.0f)), 2.0f, 0, 2.0f);

    // Draw corner handles for visual emphasis
    const float handle_size = 4.0f;
    ImU32 handle_color = ui::ToU32(t.accent_text);

    // Top-left corner
    draw_list->AddRectFilled(
        ImVec2(viewport_mm_min.x - 1, viewport_mm_min.y - 1),
        ImVec2(viewport_mm_min.x + handle_size, viewport_mm_min.y + handle_size),
        handle_color
    );
    // Top-right corner
    draw_list->AddRectFilled(
        ImVec2(viewport_mm_max.x - handle_size, viewport_mm_min.y - 1),
        ImVec2(viewport_mm_max.x + 1, viewport_mm_min.y + handle_size),
        handle_color
    );
    // Bottom-left corner
    draw_list->AddRectFilled(
        ImVec2(viewport_mm_min.x - 1, viewport_mm_max.y - handle_size),
        ImVec2(viewport_mm_min.x + handle_size, viewport_mm_max.y + 1),
        handle_color
    );
    // Bottom-right corner
    draw_list->AddRectFilled(
        ImVec2(viewport_mm_max.x - handle_size, viewport_mm_max.y - handle_size),
        ImVec2(viewport_mm_max.x + 1, viewport_mm_max.y + 1),
        handle_color
    );

    // Handle mouse interaction with minimap using the window system
    // mouse_pos already declared above, just refresh it
    mouse_pos = ImGui::GetMousePos();
    bool mouse_in_minimap = ImGui::IsWindowHovered(ImGuiHoveredFlags_AllowWhenBlockedByActiveItem);

    // Handle ongoing navigation drag
    if (minimap_navigating_) {
        if (ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
            // Convert minimap position to grid position
            float rel_x = (mouse_pos.x - window_pos.x - offset_x) / scale + min_x;
            float rel_y = (mouse_pos.y - window_pos.y - offset_y) / scale + min_y;

            CenterViewOn(ImVec2(rel_x, rel_y));
            ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeAll);
        } else {
            minimap_navigating_ = false;
        }
    }

    // Handle interactions when mouse is in minimap window
    if (mouse_in_minimap && !minimap_navigating_) {
        ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeAll);

        // Draw crosshair at mouse position
        const float crosshair_size = 8.0f;
        ImU32 crosshair_color = ui::ToU32(ui::WithAlpha(t.text_bright, 200.0f / 255.0f));

        draw_list->AddLine(
            ImVec2(mouse_pos.x - crosshair_size, mouse_pos.y),
            ImVec2(mouse_pos.x + crosshair_size, mouse_pos.y),
            crosshair_color, 1.5f
        );
        draw_list->AddLine(
            ImVec2(mouse_pos.x, mouse_pos.y - crosshair_size),
            ImVec2(mouse_pos.x, mouse_pos.y + crosshair_size),
            crosshair_color, 1.5f
        );
        draw_list->AddCircleFilled(mouse_pos, 2.0f, crosshair_color);

        // Handle left-click for navigation
        if (ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
            minimap_navigating_ = true;

            // Convert minimap position to grid position
            float rel_x = (mouse_pos.x - window_pos.x - offset_x) / scale + min_x;
            float rel_y = (mouse_pos.y - window_pos.y - offset_y) / scale + min_y;

            CenterViewOn(ImVec2(rel_x, rel_y));
        }

        // Show tooltip
        if (!minimap_navigating_) {
            ImGui::BeginTooltip();
            ImGui::Text("Click to navigate | Right-click: options");
            ImGui::EndTooltip();
        }

        // Right-click context menu
        if (ImGui::IsMouseClicked(ImGuiMouseButton_Right)) {
            ImGui::OpenPopup("MinimapContextMenu");
        }
    }

    // Render minimap context menu
    if (ImGui::BeginPopup("MinimapContextMenu")) {
        ImGui::Text("Minimap Position");
        ImGui::Separator();

        if (ImGui::MenuItem("Top Left", nullptr, minimap_position_ == MinimapPosition::TopLeft)) {
            minimap_position_ = MinimapPosition::TopLeft;
        }
        if (ImGui::MenuItem("Top Right", nullptr, minimap_position_ == MinimapPosition::TopRight)) {
            minimap_position_ = MinimapPosition::TopRight;
        }
        if (ImGui::MenuItem("Bottom Left", nullptr, minimap_position_ == MinimapPosition::BottomLeft)) {
            minimap_position_ = MinimapPosition::BottomLeft;
        }
        if (ImGui::MenuItem("Bottom Right", nullptr, minimap_position_ == MinimapPosition::BottomRight)) {
            minimap_position_ = MinimapPosition::BottomRight;
        }

        ImGui::Separator();
        if (ImGui::MenuItem("Hide Minimap")) {
            show_minimap_ = false;
        }

        ImGui::EndPopup();
    }

    // Draw navigation arrows when not hovered (visual hint)
    if (!mouse_in_minimap) {
        const float arrow_size = 6.0f;
        const float arrow_padding = 6.0f;
        ImU32 arrow_color = ui::ToU32(ui::WithAlpha(t.text_dim, 150.0f / 255.0f));

        // Draw 4-way arrow icon at bottom right corner
        ImVec2 icon_pos = ImVec2(
            window_pos.x + window_size.x - arrow_padding - arrow_size,
            window_pos.y + window_size.y - arrow_padding - arrow_size
        );

        // Up arrow
        draw_list->AddTriangleFilled(
            ImVec2(icon_pos.x, icon_pos.y - arrow_size),
            ImVec2(icon_pos.x - 3.0f, icon_pos.y - 2.0f),
            ImVec2(icon_pos.x + 3.0f, icon_pos.y - 2.0f),
            arrow_color
        );
        // Down arrow
        draw_list->AddTriangleFilled(
            ImVec2(icon_pos.x, icon_pos.y + arrow_size),
            ImVec2(icon_pos.x - 3.0f, icon_pos.y + 2.0f),
            ImVec2(icon_pos.x + 3.0f, icon_pos.y + 2.0f),
            arrow_color
        );
        // Left arrow
        draw_list->AddTriangleFilled(
            ImVec2(icon_pos.x - arrow_size, icon_pos.y),
            ImVec2(icon_pos.x - 2.0f, icon_pos.y - 3.0f),
            ImVec2(icon_pos.x - 2.0f, icon_pos.y + 3.0f),
            arrow_color
        );
        // Right arrow
        draw_list->AddTriangleFilled(
            ImVec2(icon_pos.x + arrow_size, icon_pos.y),
            ImVec2(icon_pos.x + 2.0f, icon_pos.y - 3.0f),
            ImVec2(icon_pos.x + 2.0f, icon_pos.y + 3.0f),
            arrow_color
        );
    }
    if (fade) {
        // Every colour the minimap drew, at a third of its opacity.
        for (ImDrawVert& v : ImGui::GetWindowDrawList()->VtxBuffer) {
            const ImU32 alpha = ((v.col >> IM_COL32_A_SHIFT) & 0xFF) / 3;
            v.col = (v.col & ~IM_COL32_A_MASK) | (alpha << IM_COL32_A_SHIFT);
        }
    }
    }  // End the minimap overlay
    ::gui::EndCanvasOverlay();
    ImGui::PopStyleColor(4);
    ImGui::PopStyleVar(3);
}

// Unified Canvas Phase 6: Helper function to get pin type name as string
void NodeEditor::RebuildPinLookup() {
    pin_lookup_.clear();
    for (auto& node : nodes_) {
        for (auto& pin : node.inputs) {
            pin_lookup_[pin.id] = std::make_pair(&node, &pin);
        }
        for (auto& pin : node.outputs) {
            pin_lookup_[pin.id] = std::make_pair(&node, &pin);
        }
    }
}

void NodeEditor::RenderNodes(const cyxwiz::TrainingNodeProgress* active) {
    const ui::Tokens& t = ui::CurrentTokens();
    // Update execution pulse animation
    execution_pulse_time_ += ImGui::GetIO().DeltaTime;


    // Expanded wrappers are represented by frames, not separate canvas nodes.
    for (const auto& node : nodes_) {
        if (detail::IsExpandedSubgraph(node.id, subgraphs_)) continue;
        // Unified Canvas Phase 6: Check execution state for highlighting
        auto exec_state_it = node_execution_states_.find(node.id);
        bool has_exec_state = (exec_state_it != node_execution_states_.end());
        NodeExecutionState exec_state = has_exec_state ? exec_state_it->second : NodeExecutionState::Idle;

        // Set node color based on execution state OR type
        ImU32 title_color;
        if (exec_state == NodeExecutionState::Executing) {
            // Pulsing running colour for the executing node
            float pulse = 0.5f + 0.5f * std::sin(execution_pulse_time_ * 4.0f);
            const ImVec4 base = ui::Mix(t.running, t.bg_window, 0.35f);
            title_color = ui::ToU32(ui::Mix(base, t.running, pulse));
        } else if (exec_state == NodeExecutionState::Completed) {
            // Success colour for completed
            title_color = ui::ToU32(t.success);
        } else if (exec_state == NodeExecutionState::Error) {
            // Error colour for a failed node
            title_color = ui::ToU32(t.error);
        } else {
            // Normal color based on type
            title_color = GetNodeColor(node.type);
        }
        // Extension nodes: the colour the plugin declares, or the
        // not-installed look (TOFIX125, approved mockup).
        std::optional<cyxwiz::ExtensionCanvasStyle> extension_style;
        if (node.type == NodeType::PluginCustom) {
            const auto descriptor =
                cyxwiz::ExtensionNodeRegistry::Instance().Find(node.extension_type_id);
            extension_style = cyxwiz::BuildExtensionCanvasStyle(
                node, descriptor ? &*descriptor : nullptr, GetNodeColor(node.type));
            if (extension_style->missing) {
                // The not-installed look in theme colours: a raised box with
                // a caution outline and status line.
                extension_style->box_color = ui::ToU32(t.bg_raised);
                extension_style->outline_color = ui::ToU32(t.caution);
            }
            if (exec_state == NodeExecutionState::Idle) {
                title_color = extension_style->box_color;
            }
        }

        // ===== KNIME-STYLE RENDERING for ALL Nodes =====
        bool is_knime_style = true;  // Apply to all node types

        if (is_knime_style) {
            // Make ImNodes node completely invisible - we draw our own icon box
            ImU32 transparent = IM_COL32(0, 0, 0, 0);
            // Pins sit just outside the icon box: centred on its edge, the box
            // covered half of each and the rest was too small to hover (its
            // tooltip seemed missing). Radius as pushed above, plus a gap.
            ImNodes::PushStyleVar(ImNodesStyleVar_PinOffset, 4.0f * zoom_ + 1.0f);
            // Remove node padding so pins sit flush with the icon box
            ImNodes::PushStyleVar(ImNodesStyleVar_NodePadding, ImVec2(0.0f, 0.0f));
            ImNodes::PushColorStyle(ImNodesCol_TitleBar, transparent);
            ImNodes::PushColorStyle(ImNodesCol_TitleBarHovered, transparent);
            ImNodes::PushColorStyle(ImNodesCol_TitleBarSelected, transparent);
            ImNodes::PushColorStyle(ImNodesCol_NodeBackground, transparent);
            ImNodes::PushColorStyle(ImNodesCol_NodeBackgroundHovered, transparent);
            ImNodes::PushColorStyle(ImNodesCol_NodeBackgroundSelected, transparent);
            ImNodes::PushColorStyle(ImNodesCol_NodeOutline, transparent);
        } else {
            ImNodes::PushColorStyle(ImNodesCol_TitleBar, title_color);
            ImNodes::PushColorStyle(ImNodesCol_TitleBarHovered, title_color);
            ImNodes::PushColorStyle(ImNodesCol_TitleBarSelected, title_color);
        }

        ImNodes::BeginNode(node.id);

        if (is_knime_style) {
            // Disable default node drag for KNIME nodes; we drag via icon handle
            ImNodes::SetNodeDraggable(node.id, false);

            // Settings - match Node Browser exactly
            const float ICON_BOX_SIZE = 64.0f * zoom_;
            const float CORNER_RADIUS = 6.0f;
            // The row of one pin at 100 % (what the pins had before they followed the zoom)
            constexpr float kInputPinPitch = 16.0f;
            constexpr float kOutputPinPitch = 14.0f;
            // A task node is a box of rows, one per term, instead of an icon
            // (approved mockup); every other node keeps the square icon box.
            std::optional<task_node_canvas::Body> task_body;
            if (TaskNodeGroup(node.type) >= 0) task_body = task_node_canvas::Measure(nodes_, links_, node, zoom_);
            ImVec2 box = task_body ? task_body->size : ImVec2(ICON_BOX_SIZE, ICON_BOX_SIZE);
            // A node with named field pins (a paired speech Data Loader, mockup
            // M2) labels each output pin inside its box, right-aligned beside
            // the pin in a small font, and the box widens by the longest label;
            // the icon keeps the square on the left.
            const auto pin_labels = task_body ? std::vector<cyxwiz::audio_input_view::CanvasPinLabel>{}
                                              : cyxwiz::audio_input_view::CanvasPinLabels(node, nodes_, links_);
            const auto label_rows = cyxwiz::studio_toolbar::FitPins(node.outputs.size(), box.y, kOutputPinPitch * zoom_);
            const float label_size = (std::min)(label_rows.pitch, ImGui::GetFontSize() * 0.8f * zoom_);
            const float label_pad = 4.0f * zoom_;
            if (!pin_labels.empty()) {
                float widest = 0.0f;
                for (const auto& label : pin_labels)
                    widest = (std::max)(widest, ImGui::GetFont()->CalcTextSizeA(label_size, FLT_MAX, 0.0f,
                                                                                 label.text.c_str()).x);
                box.x += widest + 2.0f * label_pad;
            }

            bool show_name = true;
            auto show_name_it = node.parameters.find("show_name");
            if (show_name_it != node.parameters.end()) {
                show_name = (show_name_it->second == "true");
            }

            // Minimal invisible title bar (required by ImNodes)
            ImNodes::BeginNodeTitleBar();
            ImGui::Dummy(ImVec2(box.x, 1));
            ImNodes::EndNodeTitleBar();

            // Standard horizontal layout: [input] [icon] [output]
            // Using BeginGroup to keep everything on one line
            ImGui::BeginGroup();

            // Input pins (left side)
            if (!node.inputs.empty()) {
                ImGui::BeginGroup();
                // One row a pin, as high as the zoom makes it and no higher than
                // the box has room for: the pins follow the zoom and a node with
                // many pins keeps them all beside its box. No item spacing
                // between the rows (it does not follow the zoom).
                ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(0.0f, 0.0f));
                const auto pin_rows = cyxwiz::studio_toolbar::FitPins(node.inputs.size(), box.y, kInputPinPitch * zoom_);
                if (pin_rows.offset > 0) ImGui::Dummy(ImVec2(0, pin_rows.offset));
                for (const auto& pin : node.inputs) {
                    bool is_running = (exec_state == NodeExecutionState::Executing);
                    bool has_error = (exec_state == NodeExecutionState::Error);

                    // Pin color is driven by the node's compile/train state.
                    // Default = red hollow, CompileFailed = red solid,
                    // CompilePassed = green hollow, Trained = green solid.
                    ImU32 pin_color;
                    ImU32 pin_hover;
                    ImNodesPinShape pin_shape;
                    switch (GetNodePinState(node.id)) {
                        case NodePinState::CompileFailed:
                            pin_color = ui::ToU32(t.caution);
                            pin_hover = ui::ToU32(ui::Mix(t.caution, t.text_bright, 0.3f));
                            pin_shape = ImNodesPinShape_CircleFilled;
                            break;
                        case NodePinState::CompilePassed:
                            pin_color = ui::ToU32(t.success);
                            pin_hover = ui::ToU32(ui::Mix(t.success, t.text_bright, 0.3f));
                            pin_shape = ImNodesPinShape_Circle;
                            break;
                        case NodePinState::Trained:
                            pin_color = ui::ToU32(t.success);
                            pin_hover = ui::ToU32(ui::Mix(t.success, t.text_bright, 0.3f));
                            pin_shape = ImNodesPinShape_CircleFilled;
                            break;
                        case NodePinState::Default:
                        default:
                            pin_color = ui::ToU32(t.pending);
                            pin_hover = ui::ToU32(ui::Mix(t.pending, t.text_bright, 0.3f));
                            pin_shape = ImNodesPinShape_Circle;
                            break;
                    }

                    // Execution state takes highest priority
                    if (has_error) {
                        pin_color = ui::ToU32(t.error);
                        pin_hover = ui::ToU32(ui::Mix(t.error, t.text_bright, 0.3f));
                        pin_shape = ImNodesPinShape_CircleFilled;
                    } else if (is_running) {
                        pin_color = ui::ToU32(t.success);
                        pin_hover = ui::ToU32(ui::Mix(t.success, t.text_bright, 0.3f));
                        pin_shape = ImNodesPinShape_CircleFilled;
                    }

                    ImNodes::PushColorStyle(ImNodesCol_Pin, pin_color);
                    ImNodes::PushColorStyle(ImNodesCol_PinHovered, pin_hover);
                    ImNodes::BeginInputAttribute(pin.id, pin_shape);
                    ImGui::Dummy(ImVec2(0, pin_rows.pitch));
                    ImNodes::EndInputAttribute();
                    ImNodes::PopColorStyle();
                    ImNodes::PopColorStyle();
                }
                ImGui::PopStyleVar();
                ImGui::EndGroup();
                ImGui::SameLine(0, 0);  // Exactly at icon edge
            }

            // Icon box (center)
            ImVec2 icon_pos = ImGui::GetCursorScreenPos();
            ImGui::Dummy(box);
            training_flow_->NoteNodeBox(node.id, icon_pos, ImVec2(icon_pos.x + box.x, icon_pos.y + box.y));

            // Output pins (right side) - positioned outside icon for click detection
            if (!node.outputs.empty()) {
                ImGui::SameLine(0, 0);  // No gap so pin is tied to icon edge
                ImGui::BeginGroup();
                // Rows as on the input side. A task node's pin sits beside its
                // header, not half way down its rows.
                ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(0.0f, 0.0f));
                const auto pin_rows = cyxwiz::studio_toolbar::FitPins(
                    node.outputs.size(), task_body ? task_body->header_height : box.y, kOutputPinPitch * zoom_);
                if (pin_rows.offset > 0) ImGui::Dummy(ImVec2(0, pin_rows.offset));
                for (const auto& pin : node.outputs) {
                    bool is_running = (exec_state == NodeExecutionState::Executing);
                    bool has_error = (exec_state == NodeExecutionState::Error);

                    // Pin color from node compile/train state (see input pin block above).
                    ImU32 pin_color;
                    ImU32 pin_hover;
                    ImNodesPinShape pin_shape;
                    switch (GetNodePinState(node.id)) {
                        case NodePinState::CompileFailed:
                            pin_color = ui::ToU32(t.caution);
                            pin_hover = ui::ToU32(ui::Mix(t.caution, t.text_bright, 0.3f));
                            pin_shape = ImNodesPinShape_CircleFilled;
                            break;
                        case NodePinState::CompilePassed:
                            pin_color = ui::ToU32(t.success);
                            pin_hover = ui::ToU32(ui::Mix(t.success, t.text_bright, 0.3f));
                            pin_shape = ImNodesPinShape_Circle;
                            break;
                        case NodePinState::Trained:
                            pin_color = ui::ToU32(t.success);
                            pin_hover = ui::ToU32(ui::Mix(t.success, t.text_bright, 0.3f));
                            pin_shape = ImNodesPinShape_CircleFilled;
                            break;
                        case NodePinState::Default:
                        default:
                            pin_color = ui::ToU32(t.pending);
                            pin_hover = ui::ToU32(ui::Mix(t.pending, t.text_bright, 0.3f));
                            pin_shape = ImNodesPinShape_Circle;
                            break;
                    }

                    // Execution state takes highest priority
                    if (has_error) {
                        pin_color = ui::ToU32(t.error);
                        pin_hover = ui::ToU32(ui::Mix(t.error, t.text_bright, 0.3f));
                        pin_shape = ImNodesPinShape_CircleFilled;
                    } else if (is_running) {
                        pin_color = ui::ToU32(t.success);
                        pin_hover = ui::ToU32(ui::Mix(t.success, t.text_bright, 0.3f));
                        pin_shape = ImNodesPinShape_CircleFilled;
                    }

                    ImNodes::PushColorStyle(ImNodesCol_Pin, pin_color);
                    ImNodes::PushColorStyle(ImNodesCol_PinHovered, pin_hover);
                    ImNodes::BeginOutputAttribute(pin.id, pin_shape);
                    ImGui::Dummy(ImVec2(0, pin_rows.pitch));
                    ImNodes::EndOutputAttribute();
                    ImNodes::PopColorStyle();
                    ImNodes::PopColorStyle();
                }
                ImGui::PopStyleVar();
                ImGui::EndGroup();
            }

            ImGui::EndGroup();

            // Draw custom icon box
            ImDrawList* draw_list = ImGui::GetWindowDrawList();
            ImVec2 icon_max(icon_pos.x + box.x, icon_pos.y + box.y);

            ImU32 bg_color = title_color;
            if (task_body) {
                task_node_canvas::Draw(draw_list, icon_pos, *task_body, node, title_color, SelectedTaskTerm(node.id),
                                       ImNodes::IsNodeSelected(node.id), zoom_);
            } else {
                // Background with subtle border
                draw_list->AddRectFilled(icon_pos, icon_max, bg_color, CORNER_RADIUS);
                // Add rounded border around the icon box
                ImU32 border_color = ui::ToU32(ui::WithAlpha(t.border, 200.0f / 255.0f));
                draw_list->AddRect(icon_pos, icon_max, border_color, CORNER_RADIUS, 0, 1.5f);
            }

            // A missing extension: orange outline and "Not installed" under
            // the box, like the Subgraph role line below.
            if (extension_style && extension_style->missing) {
                draw_list->AddRect(icon_pos, icon_max, extension_style->outline_color,
                                   CORNER_RADIUS, 0, 2.5f);
                const char* status = extension_style->status_line.c_str();
                const ImVec2 status_size = ImGui::CalcTextSize(status);
                draw_list->AddText(
                    ImVec2(icon_pos.x + (box.x - status_size.x) * 0.5f, icon_max.y + 3.0f),
                    extension_style->outline_color, status);
            }

            // A Find match (Ctrl+F): a ring in the warning tone, stronger on
            // the current one, while the find bar is open.
            if (search_state_.search_visible && !search_state_.matching_node_ids.empty()) {
                const auto& ids = search_state_.matching_node_ids;
                const auto hit = std::find(ids.begin(), ids.end(), node.id);
                if (hit != ids.end()) {
                    const bool current = static_cast<int>(hit - ids.begin()) == search_state_.current_match_index;
                    const float pad = 3.0f * zoom_;
                    draw_list->AddRect(ImVec2(icon_pos.x - pad, icon_pos.y - pad), ImVec2(icon_max.x + pad, icon_max.y + pad),
                                       ui::ToU32(ui::WithAlpha(t.warning, current ? 1.0f : 0.55f)), CORNER_RADIUS + pad, 0,
                                       current ? 3.0f : 2.0f);
                }
            }

            // A recipe and a visual group look alike otherwise; say which it is.
            if (node.type == NodeType::Subgraph) {
                const bool recipe = IsPreparationRecipeNode(node.id);
                const char* role = recipe ? "Preparation Recipe" : "Visual group (does not run)";
                const ImU32 role_color = recipe ? ui::ToU32(t.success)
                                                : ui::ToU32(t.text_dim);
                if (recipe) {
                    draw_list->AddRect(icon_pos, icon_max, role_color, CORNER_RADIUS, 0, 2.5f);
                }
                const ImVec2 role_size = ImGui::CalcTextSize(role);
                draw_list->AddText(
                    ImVec2(icon_pos.x + (box.x - role_size.x) * 0.5f, icon_max.y + 3.0f),
                    role_color, role);
            }

            // Draw node name ABOVE the icon (a task node has it in its header)
            if (show_name && !task_body) {
                ImVec2 name_size = ImGui::CalcTextSize(node.name.c_str());
                float name_x = icon_pos.x + (box.x - name_size.x) * 0.5f;
                float name_y = icon_pos.y - name_size.y - 4.0f;
                draw_list->AddText(ImVec2(name_x, name_y), ui::ToU32(t.text), node.name.c_str());
            }

            // Draw centered icon (55% of box height, like Node Browser)
            const char* icon = GetNodeIcon(node.type);
            ImFont* font = NodeIconFont(static_cast<IconPack>(NodeIconPack()));
            if (!font) font = ImGui::GetFont();
            if (!task_body) {
                float scaled_icon_size = ICON_BOX_SIZE * 0.55f;
                ImVec2 icon_text_size = font->CalcTextSizeA(scaled_icon_size, FLT_MAX, 0.0f, icon);
                ImVec2 icon_text_pos(
                    icon_pos.x + (ICON_BOX_SIZE - icon_text_size.x) * 0.5f,
                    icon_pos.y + (ICON_BOX_SIZE - icon_text_size.y) * 0.5f
                );
                draw_list->AddText(font, scaled_icon_size, icon_text_pos,
                                   ui::ToU32(ui::ReadableOn(t, ImGui::ColorConvertU32ToFloat4(bg_color))), icon);
            }

            // The output pins' labels: against the box's right edge, each on
            // its pin's row, in the icon's colour: readable on the node's own
            // (paler for a pin that gives nothing in the chosen mode; the theme's dim
            // text cannot be read on it). The dots keep the node's colour.
            const ImVec4 label_color = ui::ReadableOn(t, ImGui::ColorConvertU32ToFloat4(bg_color));
            for (size_t i = 0; i < pin_labels.size() && i < node.outputs.size(); ++i) {
                const auto& label = pin_labels[i];
                const ImVec2 size = ImGui::GetFont()->CalcTextSizeA(label_size, FLT_MAX, 0.0f, label.text.c_str());
                const float row_top = icon_pos.y + label_rows.offset + label_rows.pitch * static_cast<float>(i);
                const bool disabled = label.tone == cyxwiz::audio_input_view::PinLabelTone::Disabled;
                draw_list->AddText(ImGui::GetFont(), label_size,
                                   ImVec2(icon_max.x - label_pad - size.x, row_top + (label_rows.pitch - size.y) * 0.5f),
                                   ui::ToU32(disabled ? ui::WithAlpha(label_color, 0.55f) : label_color), label.text.c_str());
            }

            // A frozen layer: the box is dimmed and carries a snowflake mark.
            if (cyxwiz::frozen::IsFrozen(node)) {
                draw_list->AddRectFilled(icon_pos, icon_max, ui::ToU32(ui::WithAlpha(t.bg_window, 0.5f)), CORNER_RADIUS);
                const float mark_size = ImGui::GetFontSize() * 0.85f;
                const ImVec2 mark_text = font->CalcTextSizeA(mark_size, FLT_MAX, 0.0f, ICON_FA_SNOWFLAKE);
                const float radius = mark_size * 0.72f;
                const ImVec2 mark_centre(icon_max.x - 2.0f, icon_pos.y + 2.0f);
                draw_list->AddCircleFilled(mark_centre, radius, ui::ToU32(t.bg_panel));
                draw_list->AddText(font, mark_size,
                                   ImVec2(mark_centre.x - mark_text.x * 0.5f, mark_centre.y - mark_text.y * 0.5f),
                                   ui::ToU32(t.info), ICON_FA_SNOWFLAKE);
            }

            // Drag handle: icon box only (keeps pin drag separate from node move)
            ImVec2 cursor_backup = ImGui::GetCursorScreenPos();
            ImGui::SetCursorScreenPos(icon_pos);
            std::string drag_id = "##knime_drag_" + std::to_string(node.id);
            ImGui::InvisibleButton(drag_id.c_str(), box);

            // Select node when clicked (InvisibleButton consumes click before ImNodes)
            if (ImGui::IsItemClicked(0)) {
                if (!ImGui::GetIO().KeyCtrl && !ImGui::GetIO().KeyShift) {
                    // Single click without modifier - select only this node
                    ImNodes::ClearNodeSelection();
                }
                ImNodes::SelectNode(node.id);
                selected_node_id_ = node.id;
                // A task node's row: Properties shows that term; "+ Add a term" opens its list of kinds
                task_add_pressed_node_ = -1;  // a press whose node was gone when the button came up
                if (task_body) {
                    const int row = task_node_canvas::RowAt(icon_pos, *task_body, ImGui::GetMousePos());
                    if (row >= 0) {
                        task_row_clicked_node_ = node.id;  // picked when the next frame starts
                        task_row_clicked_ = row;
                    } else if (row == task_node_canvas::kAddRow) {
                        task_add_pressed_node_ = node.id;
                    }
                }
            }
            // "+ Add a term" is a click, not the start of a drag: asked for when the button comes up
            // on the row it went down on, the node not moved
            if (task_body && task_add_pressed_node_ == node.id && ImGui::IsItemDeactivated()) {
                task_add_pressed_node_ = -1;
                if (!ImGui::IsMouseDragPastThreshold(ImGuiMouseButton_Left) &&
                    task_node_canvas::RowAt(icon_pos, *task_body, ImGui::GetMousePos()) == task_node_canvas::kAddRow) {
                    task_add_request_node_ = node.id;
                    task_add_request_frame_ = ImGui::GetFrameCount();
                }
            }

            if (ImGui::IsItemActivated()) {
                dragging_knime_node_id_ = node.id;
                ImVec2 mouse_pos = ImGui::GetMousePos();
                ImVec2 node_pos = ImNodes::GetNodeScreenSpacePos(node.id);
                knime_drag_offset_ = ImVec2(mouse_pos.x - node_pos.x, mouse_pos.y - node_pos.y);
            }
            if (dragging_knime_node_id_ == node.id && ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
                ImVec2 mouse_pos = ImGui::GetMousePos();
                ImVec2 new_pos(mouse_pos.x - knime_drag_offset_.x, mouse_pos.y - knime_drag_offset_.y);
                ImNodes::SetNodeScreenSpacePos(node.id, new_pos);
            }
            if (dragging_knime_node_id_ == node.id && ImGui::IsMouseReleased(ImGuiMouseButton_Left)) {
                dragging_knime_node_id_ = -1;
            }
            ImGui::SetCursorScreenPos(cursor_backup);

            // Pop styles (7 color + 2 vars for KNIME-style)
            ImNodes::PopStyleVar();    // NodePadding
            ImNodes::PopStyleVar();    // PinOffset
            ImNodes::PopColorStyle();  // NodeOutline
            ImNodes::PopColorStyle();  // NodeBackgroundSelected
            ImNodes::PopColorStyle();  // NodeBackgroundHovered
            ImNodes::PopColorStyle();  // NodeBackground
            ImNodes::PopColorStyle();  // TitleBarSelected
            ImNodes::PopColorStyle();  // TitleBarHovered
            ImNodes::PopColorStyle();  // TitleBar

        } else {
            // ===== STANDARD NODE RENDERING =====
            // Node title bar
            ImNodes::BeginNodeTitleBar();
            ImGui::TextUnformatted(node.name.c_str());
            if (node.type == NodeType::Subgraph) {
                if (IsPreparationRecipeNode(node.id)) {
                    ImGui::TextColored(t.success, "Preparation Recipe");
                } else {
                    ImGui::TextDisabled("Visual group (does not run)");
                }
            }
            ImNodes::EndNodeTitleBar();

            // Input pins
            for (const auto& pin : node.inputs) {
                ImU32 pin_color;
                ImU32 pin_hover;
                ImNodesPinShape pin_shape;
                switch (GetNodePinState(node.id)) {
                    case NodePinState::CompileFailed:
                        pin_color = ui::ToU32(t.caution);
                        pin_hover = ui::ToU32(ui::Mix(t.caution, t.text_bright, 0.3f));
                        pin_shape = ImNodesPinShape_CircleFilled;
                        break;
                    case NodePinState::CompilePassed:
                        pin_color = ui::ToU32(t.success);
                        pin_hover = ui::ToU32(ui::Mix(t.success, t.text_bright, 0.3f));
                        pin_shape = ImNodesPinShape_Circle;
                        break;
                    case NodePinState::Trained:
                        pin_color = ui::ToU32(t.success);
                        pin_hover = ui::ToU32(ui::Mix(t.success, t.text_bright, 0.3f));
                        pin_shape = ImNodesPinShape_CircleFilled;
                        break;
                    case NodePinState::Default:
                    default:
                        pin_color = ui::ToU32(t.pending);
                        pin_hover = ui::ToU32(ui::Mix(t.pending, t.text_bright, 0.3f));
                        pin_shape = ImNodesPinShape_Circle;
                        break;
                }

                ImNodes::PushColorStyle(ImNodesCol_Pin, pin_color);
                ImNodes::PushColorStyle(ImNodesCol_PinHovered, pin_hover);
                ImNodes::BeginInputAttribute(pin.id, pin_shape);
                ImGui::TextUnformatted(pin.name.c_str());
                ImNodes::EndInputAttribute();
                ImNodes::PopColorStyle();
                ImNodes::PopColorStyle();
        }

        // Display key parameter based on node type
        ImGui::Spacing();
        switch (node.type) {
            case NodeType::Dense: {
                auto it = node.parameters.find("units");
                if (it != node.parameters.end() && !it->second.empty()) {
                    ImGui::TextColored(t.accent_text, "Units: %s", it->second.c_str());
                }
                break;
            }
            case NodeType::Conv2D: {
                auto it = node.parameters.find("filters");
                if (it != node.parameters.end() && !it->second.empty()) {
                    ImGui::TextColored(t.accent_text, "Filters: %s", it->second.c_str());
                }
                break;
            }
            case NodeType::MaxPool2D:
            case NodeType::MaxPool1D:
            case NodeType::AvgPool1D: {
                auto it = node.parameters.find("pool_size");
                if (it != node.parameters.end() && !it->second.empty()) {
                    ImGui::TextColored(t.accent_text, "Pool: %s", it->second.c_str());
                }
                break;
            }
            case NodeType::Dropout: {
                auto it = node.parameters.find("rate");
                if (it != node.parameters.end() && !it->second.empty()) {
                    ImGui::TextColored(t.accent_text, "Rate: %s", it->second.c_str());
                }
                break;
            }
            case NodeType::BatchNorm: {
                auto it = node.parameters.find("momentum");
                if (it != node.parameters.end() && !it->second.empty()) {
                    ImGui::TextColored(t.accent_text, "Momentum: %s", it->second.c_str());
                }
                break;
            }
            case NodeType::Output: {
                auto it = node.parameters.find("num_classes");
                if (it != node.parameters.end() && !it->second.empty()) {
                    ImGui::TextColored(t.accent_text, "Classes: %s", it->second.c_str());
                }
                break;
            }

            // Data Pipeline Nodes
            case NodeType::DataLoader: {
                auto it = node.parameters.find("batch_size");
                if (it != node.parameters.end()) {
                    ImGui::TextColored(t.accent_text, "Batch: %s", it->second.c_str());
                }
                auto shuffle_it = node.parameters.find("shuffle");
                if (shuffle_it != node.parameters.end()) {
                    ImGui::TextColored(t.accent_text, "Shuffle: %s", shuffle_it->second.c_str());
                }
                break;
            }
            case NodeType::DataSplit: {
                auto train_it = node.parameters.find("train_ratio");
                auto val_it = node.parameters.find("val_ratio");
                auto test_it = node.parameters.find("test_ratio");
                if (train_it != node.parameters.end() && val_it != node.parameters.end() && test_it != node.parameters.end()) {
                    ImGui::TextColored(t.accent_text, "Split: %s/%s/%s",
                        train_it->second.c_str(), val_it->second.c_str(), test_it->second.c_str());
                }
                break;
            }
            case NodeType::Normalize: {
                auto mean_it = node.parameters.find("mean");
                auto std_it = node.parameters.find("std");
                auto stat_it = node.parameters.find("statistics");
                if (stat_it != node.parameters.end() && stat_it->second == "training") {
                    ImGui::TextColored(t.accent_text, "From the training rows");
                } else if (stat_it != node.parameters.end() && stat_it->second == "imagenet") {
                    ImGui::TextColored(t.accent_text, "ImageNet");
                } else if (stat_it != node.parameters.end() && stat_it->second == "per_channel") {
                    ImGui::TextColored(t.accent_text, "Per channel");
                } else if (stat_it != node.parameters.end() && stat_it->second == "per_bin") {
                    ImGui::TextColored(t.accent_text, "Per bin, fitted on Train");
                } else if (stat_it != node.parameters.end() && stat_it->second == "per_clip") {
                    ImGui::TextColored(t.accent_text, "Per clip");
                } else if (mean_it != node.parameters.end() && std_it != node.parameters.end()) {
                    ImGui::TextColored(t.accent_text, "Mean: %s", mean_it->second.c_str());
                    ImGui::TextColored(t.accent_text, "Std: %s", std_it->second.c_str());
                }
                break;
            }
            case NodeType::OneHotEncode: {
                auto it = node.parameters.find("num_classes");
                if (it != node.parameters.end()) {
                    ImGui::TextColored(t.accent_text, "Classes: %s", it->second.c_str());
                }
                break;
            }

            // Text Processing
            case NodeType::TextTokenizer: {
                const char* types[] = {"Whitespace", "Word", "Character", "Byte BPE"};
                auto type_it = node.parameters.find("tokenizer_type");
                int type_idx = 1;  // a value that is not a number shows no type (it is not a crash)
                if (type_it != node.parameters.end() && !properties_rules::TryParseIntStrict(type_it->second, type_idx)) type_idx = -1;
                if (type_idx >= 0 && type_idx < 4) {
                    ImGui::TextColored(t.accent_text, "Type: %s", types[type_idx]);
                }
                auto len_it = node.parameters.find("max_length");
                if (len_it != node.parameters.end()) {
                    ImGui::TextColored(t.accent_text, "Max Len: %s", len_it->second.c_str());
                }
                break;
            }
            case NodeType::TextVocabulary: {
                auto it = node.parameters.find("max_vocab_size");
                if (it != node.parameters.end()) {
                    ImGui::TextColored(t.accent_text, "Max Vocab: %s", it->second.c_str());
                }
                break;
            }
            case NodeType::TextPadding: {
                auto it = node.parameters.find("max_length");
                if (it != node.parameters.end()) {
                    ImGui::TextColored(t.accent_text, "Pad to: %s", it->second.c_str());
                }
                break;
            }

            // Upsampling
            case NodeType::ConvTranspose2D: {
                auto out_ch = node.parameters.find("out_channels");
                auto k = node.parameters.find("kernel_size");
                auto s = node.parameters.find("stride");
                if (out_ch != node.parameters.end()) {
                    ImGui::TextColored(t.accent_text, "Out: %s ch", out_ch->second.c_str());
                }
                if (k != node.parameters.end() && s != node.parameters.end()) {
                    ImGui::TextColored(t.accent_text, "K:%s S:%s", k->second.c_str(), s->second.c_str());
                }
                break;
            }
            case NodeType::Upsample: {
                const char* modes[] = {"Nearest", "Bilinear"};
                auto sf = node.parameters.find("scale_factor");
                auto mode = node.parameters.find("mode");
                if (sf != node.parameters.end()) {
                    ImGui::TextColored(t.accent_text, "Scale: %sx", sf->second.c_str());
                }
                int m = 0;
                if (mode != node.parameters.end() && !properties_rules::TryParseIntStrict(mode->second, m)) m = -1;
                if (m >= 0 && m < 2) {
                    ImGui::TextColored(t.accent_text, "Mode: %s", modes[m]);
                }
                break;
            }
            case NodeType::PixelShuffle: {
                auto it = node.parameters.find("upscale_factor");
                if (it != node.parameters.end()) {
                    ImGui::TextColored(t.accent_text, "Factor: %sx", it->second.c_str());
                }
                break;
            }

            // Time-Series
            case NodeType::TimeSeriesWindow: {
                auto iw = node.parameters.find("input_width");
                auto shift = node.parameters.find("shift");
                if (iw != node.parameters.end()) {
                    ImGui::TextColored(t.accent_text, "Width: %s", iw->second.c_str());
                }
                if (shift != node.parameters.end()) {
                    ImGui::TextColored(t.accent_text, "Shift: %s", shift->second.c_str());
                }
                break;
            }
            case NodeType::TimeSeriesFeatures: {
                auto lag = node.parameters.find("lag_values");
                if (lag != node.parameters.end()) {
                    ImGui::TextColored(t.accent_text, "Lags: %s", lag->second.c_str());
                }
                auto rolling = node.parameters.find("rolling_windows");
                if (rolling != node.parameters.end() && !rolling->second.empty()) {
                    ImGui::TextColored(t.accent_text, "Rolling: %s", rolling->second.c_str());
                }
                break;
            }
            case NodeType::TimeSeriesSplit: {
                auto tr = node.parameters.find("train_ratio");
                auto vr = node.parameters.find("val_ratio");
                if (tr != node.parameters.end() && vr != node.parameters.end()) {
                    ImGui::TextColored(t.accent_text, "Train: %s  Val: %s", tr->second.c_str(), vr->second.c_str());
                }
                break;
            }

            // Audio
            case NodeType::Spectrogram:
            case NodeType::MelSpectrogram: {
                auto nfft = node.parameters.find("n_fft");
                if (nfft != node.parameters.end()) {
                    ImGui::TextColored(t.accent_text, "FFT: %s", nfft->second.c_str());
                }
                auto mels = node.parameters.find("n_mels");
                if (mels != node.parameters.end()) {
                    ImGui::TextColored(t.accent_text, "Mels: %s", mels->second.c_str());
                }
                break;
            }
            case NodeType::MFCC: {
                auto n = node.parameters.find("n_mfcc");
                if (n != node.parameters.end()) {
                    ImGui::TextColored(t.accent_text, "MFCC: %s", n->second.c_str());
                }
                break;
            }
            case NodeType::AudioAugmentation: {
                ImGui::TextColored(t.accent_text, "Audio Augment");
                break;
            }

            // RL (TOFIX195 S4.3)
            case NodeType::RLEnvironment: {
                const auto env = node.parameters.find("environment");
                const auto copies = node.parameters.find("copies");
                if (env != node.parameters.end()) {
                    const size_t colon = env->second.find(':');
                    const std::string id = colon == std::string::npos ? env->second : env->second.substr(colon + 1);
                    ImGui::TextColored(t.accent_text, "%s x %s", id.c_str(),
                                       copies != node.parameters.end() ? copies->second.c_str() : "1");
                }
                break;
            }
            case NodeType::PPO:
            case NodeType::SAC:  // TOFIX216
            case NodeType::TD3:
            case NodeType::DQN: {
                const auto steps = node.parameters.find("total_timesteps");
                if (steps != node.parameters.end()) ImGui::TextColored(t.accent_text, "%s steps", steps->second.c_str());
                break;
            }

            default:
                // For activation layers and other nodes without parameters, show nothing
                break;
        }
        ImGui::Spacing();

        // Output pins
        for (const auto& pin : node.outputs) {
            ImU32 pin_color;
            ImU32 pin_hover;
            ImNodesPinShape pin_shape;
            switch (GetNodePinState(node.id)) {
                case NodePinState::CompileFailed:
                    pin_color = ui::ToU32(t.caution);
                    pin_hover = ui::ToU32(ui::Mix(t.caution, t.text_bright, 0.3f));
                    pin_shape = ImNodesPinShape_CircleFilled;
                    break;
                case NodePinState::CompilePassed:
                    pin_color = ui::ToU32(t.success);
                    pin_hover = ui::ToU32(ui::Mix(t.success, t.text_bright, 0.3f));
                    pin_shape = ImNodesPinShape_Circle;
                    break;
                case NodePinState::Trained:
                    pin_color = ui::ToU32(t.success);
                    pin_hover = ui::ToU32(ui::Mix(t.success, t.text_bright, 0.3f));
                    pin_shape = ImNodesPinShape_CircleFilled;
                    break;
                case NodePinState::Default:
                default:
                    pin_color = ui::ToU32(t.pending);
                    pin_hover = ui::ToU32(ui::Mix(t.pending, t.text_bright, 0.3f));
                    pin_shape = ImNodesPinShape_Circle;
                    break;
            }

            ImNodes::PushColorStyle(ImNodesCol_Pin, pin_color);
            ImNodes::PushColorStyle(ImNodesCol_PinHovered, pin_hover);
            ImNodes::BeginOutputAttribute(pin.id, pin_shape);
            const float text_width = ImGui::CalcTextSize(pin.name.c_str()).x;
            ImGui::Indent(120.0f + ImGui::CalcTextSize(pin.name.c_str()).x - text_width);
            ImGui::TextUnformatted(pin.name.c_str());
            ImNodes::EndOutputAttribute();
            ImNodes::PopColorStyle();
            ImNodes::PopColorStyle();
        }
        // Pop standard node title bar styles
            ImNodes::PopColorStyle();  // TitleBarSelected
            ImNodes::PopColorStyle();  // TitleBarHovered
            ImNodes::PopColorStyle();  // TitleBar
        } // End of standard node rendering else block

        ImNodes::EndNode();

        // Draw selection glow effect for selected nodes (skip for KNIME-style)
        bool skip_glow = true;  // All nodes are KNIME-style now
        if (!skip_glow && ImNodes::IsNodeSelected(node.id)) {
            ImVec2 node_pos = ImNodes::GetNodeScreenSpacePos(node.id);
            ImVec2 node_dims = ImNodes::GetNodeDimensions(node.id);
            ImDrawList* draw_list = ImGui::GetWindowDrawList();

            // Draw multi-layered glow effect (outer to inner)
            float glow_size = 8.0f * zoom_;

            for (int i = 3; i >= 0; --i) {
                float offset = glow_size * (i + 1) * 0.4f;
                int alpha = 15 * (4 - i);  // Fade out: 60, 45, 30, 15
                ImU32 glow_color = ui::ToU32(ui::WithAlpha(t.accent_text, alpha / 255.0f));
                draw_list->AddRect(
                    ImVec2(node_pos.x - offset, node_pos.y - offset),
                    ImVec2(node_pos.x + node_dims.x + offset, node_pos.y + node_dims.y + offset),
                    glow_color,
                    8.0f * zoom_,  // Corner rounding
                    0,
                    2.0f + i * 0.5f  // Thicker outer lines
                );
            }

            // Draw bright inner border
            draw_list->AddRect(
                ImVec2(node_pos.x - 1, node_pos.y - 1),
                ImVec2(node_pos.x + node_dims.x + 1, node_pos.y + node_dims.y + 1),
                ui::ToU32(ui::WithAlpha(t.accent_text, 180.0f / 255.0f)),
                6.0f * zoom_,
                0,
                2.0f
            );
        }

        // Plot nodes show their data status below the node (TOFIX134 P2).
        if (node.type == NodeType::Plot || node.type == NodeType::Dashboard) {
            DrawPlotNodeStatus(node);
        } else if (!node.description.empty()) {
        // KNIME-style: Draw node description below the node (bound to node, moves with it)
            ImVec2 node_pos = ImNodes::GetNodeScreenSpacePos(node.id);
            ImVec2 node_dims = ImNodes::GetNodeDimensions(node.id);
            ImDrawList* draw_list = ImGui::GetWindowDrawList();

            // Calculate description position (below node with spacing)
            float desc_y = node_pos.y + node_dims.y + 8.0f * zoom_;
            // Wider max width for better readability
            float max_width = std::max(node_dims.x * 1.5f, 220.0f * zoom_);

            // Use larger, more readable font size
            ImFont* font = ImGui::GetFont();
            float font_size = 14.0f * zoom_;
            const char* text_start = node.description.c_str();
            const char* text_end = text_start + node.description.size();

            // Word wrapping
            std::string wrapped;
            float line_width = 0.0f;
            const char* word_start = text_start;
            float space_width = font->CalcTextSizeA(font_size, FLT_MAX, 0.0f, " ").x;

            for (const char* p = text_start; p <= text_end; ++p) {
                if (*p == ' ' || *p == '\n' || p == text_end) {
                    std::string word(word_start, p);
                    if (!word.empty()) {
                        ImVec2 word_size = font->CalcTextSizeA(font_size, FLT_MAX, 0.0f, word.c_str());
                        if (line_width + word_size.x > max_width && line_width > 0) {
                            if (!wrapped.empty() && wrapped.back() == ' ') wrapped.pop_back();
                            wrapped += "\n";
                            line_width = 0.0f;
                        }
                        wrapped += word;
                        line_width += word_size.x;
                        if (*p == ' ') { wrapped += " "; line_width += space_width; }
                    }
                    if (*p == '\n') { wrapped += "\n"; line_width = 0.0f; }
                    word_start = p + 1;
                }
            }

            // Calculate text dimensions
            ImVec2 text_size = font->CalcTextSizeA(font_size, FLT_MAX, max_width, wrapped.c_str());
            float text_x = node_pos.x;
            float padding_x = 10.0f * zoom_;
            float padding_y = 8.0f * zoom_;

            // Draw background box
            ImVec2 box_min(text_x - padding_x, desc_y - padding_y);
            ImVec2 box_max(text_x + text_size.x + padding_x, desc_y + text_size.y + padding_y);

            draw_list->AddRectFilled(box_min, box_max, ui::ToU32(ui::WithAlpha(t.bg_panel, 245.0f / 255.0f)), 5.0f * zoom_);
            draw_list->AddRect(box_min, box_max, ui::ToU32(ui::WithAlpha(t.border, 220.0f / 255.0f)), 5.0f * zoom_, 0, 1.2f * zoom_);

            // Left accent line
            draw_list->AddRectFilled(
                ImVec2(box_min.x + 2.0f * zoom_, box_min.y + 3.0f * zoom_),
                ImVec2(box_min.x + 5.0f * zoom_, box_max.y - 3.0f * zoom_),
                ui::ToU32(t.accent)
            );

            // Draw text
            draw_list->AddText(font, font_size, ImVec2(text_x + 4.0f * zoom_, desc_y),
                ui::ToU32(t.text), wrapped.c_str());
        }

        // Apply any pending position AFTER the node has been created
        // (ImNodes needs the node to exist before SetNodeGridSpacePos works)
        // Keep applying positions while pending_positions_frames_ > 0 to ensure they stick
        auto pos_it = pending_positions_.find(node.id);
        if (pos_it != pending_positions_.end()) {
            ImNodes::SetNodeGridSpacePos(node.id, pos_it->second);
            // Only erase if we're done applying (frame counter reached 0)
            if (pending_positions_frames_ <= 0) {
                pending_positions_.erase(pos_it);
            }
        }

        // Render warning icon if node has warnings
        for (const auto& warning : validation_warnings_) {
            if (warning.node_id == node.id) {
                // Get node position and dimensions
                ImVec2 node_pos = ImNodes::GetNodeScreenSpacePos(node.id);
                ImVec2 node_dims = ImNodes::GetNodeDimensions(node.id);

                // Position warning icon in top-right corner of node
                ImVec2 icon_pos = ImVec2(node_pos.x + node_dims.x - 30, node_pos.y + 5);

                ImDrawList* draw_list = ImGui::GetWindowDrawList();

                // Draw warning icon (yellow triangle with exclamation mark)
                ImU32 warning_color = ui::ToU32(t.warning);
                draw_list->AddText(icon_pos, warning_color, ICON_FA_TRIANGLE_EXCLAMATION);

                // Show tooltip when hovering over icon area
                ImVec2 icon_size = ImGui::CalcTextSize(ICON_FA_TRIANGLE_EXCLAMATION);
                ImVec2 mouse_pos = ImGui::GetMousePos();
                bool is_hovering = (mouse_pos.x >= icon_pos.x && mouse_pos.x <= icon_pos.x + icon_size.x &&
                                  mouse_pos.y >= icon_pos.y && mouse_pos.y <= icon_pos.y + icon_size.y);

                if (is_hovering) {
                    ImGui::BeginTooltip();
                    ImGui::PushTextWrapPos(ImGui::GetFontSize() * 35.0f);

                    // Warning header
                    ImGui::TextColored(ui::CurrentTokens().warning,
                                     ICON_FA_TRIANGLE_EXCLAMATION " Shape Mismatch");
                    ImGui::Separator();

                    // Warning message
                    ImGui::TextWrapped("%s", warning.message.c_str());

                    // Suggested fix
                    if (warning.has_auto_fix && !warning.suggested_fix.empty()) {
                        ImGui::Spacing();
                        ImGui::TextColored(t.success,
                                         ICON_FA_LIGHTBULB " Suggestion:");
                        ImGui::TextWrapped("%s", warning.suggested_fix.c_str());
                        ImGui::TextColored(t.text_dim,
                                         "(Try connecting the nodes to see auto-fix dialog)");
                    }

                    ImGui::PopTextWrapPos();
                    ImGui::EndTooltip();
                }

                // Only show one warning per node
                break;
            }
        }

        // =====================================================================
        // KNIME-style traffic light status indicator below node
        // =====================================================================
        {
            ImVec2 node_pos = ImNodes::GetNodeScreenSpacePos(node.id);
            ImVec2 node_dims = ImNodes::GetNodeDimensions(node.id);
            ImDrawList* draw_list = ImGui::GetWindowDrawList();
            // A badge sits at the header's right edge.
            const float badge_right = node_pos.x + node_dims.x - 8.0f * zoom_;

            // Cyx Transformer Decoder: "×N" while its block repeats (TOFIX124 mockup).
            if (node.type == NodeType::CyxTransformerDecoder) {
                const auto repeat = node.parameters.find("repeat");
                const int passes = repeat == node.parameters.end() ? 1 : std::atoi(repeat->second.c_str());
                if (passes > 1) {
                    const std::string text = "\xC3\x97" + std::to_string(passes);  // U+00D7
                    const ImVec2 text_size = ImGui::CalcTextSize(text.c_str());
                    const float pad_x = 7.0f * zoom_;
                    const float pad_y = 2.0f * zoom_;
                    const ImVec2 repeat_min(badge_right - text_size.x - pad_x * 2.0f, node_pos.y + 6.0f * zoom_);
                    const ImVec2 repeat_max(badge_right, repeat_min.y + text_size.y + pad_y * 2.0f);
                    draw_list->AddRectFilled(repeat_min, repeat_max,
                                             ui::ToU32(ui::WithAlpha(t.bg_raised, 235.0f / 255.0f)),
                                             9.0f * zoom_);
                    draw_list->AddText(ImVec2(repeat_min.x + pad_x, repeat_min.y + pad_y),
                                       ui::ToU32(t.accent_text), text.c_str());
                }
            }

            float below_node = node_pos.y + node_dims.y;  // where the status dot starts
            // The node the run works in now: its stage under the node (the
            // canvas shows the rest of the run on the wires).
            if (active && node.id == active->node_id) {
                const float active_trace_progress = active->task_progress;
                std::string badge = "training";
                if (!active->stage.empty()) {
                    badge = active->stage;
                    if (active_trace_progress > 0.0f) {
                        badge += " ";
                        badge += std::to_string(static_cast<int>(
                            active_trace_progress * 100.0f));
                        badge += "%";
                    }
                }
                const char* badge_text = badge.c_str();
                ImVec2 text_size = ImGui::CalcTextSize(badge_text);
                const float pad_x = 7.0f * zoom_;
                const float pad_y = 3.0f * zoom_;
                const float badge_width = text_size.x + pad_x * 2.0f;
                ImVec2 badge_min(
                    node_pos.x + (node_dims.x - badge_width) * 0.5f,
                    node_pos.y + node_dims.y + 4.0f * zoom_);
                ImVec2 badge_max(
                    badge_min.x + badge_width,
                    badge_min.y + text_size.y + pad_y * 2.0f);
                const ImVec4 badge_fill = ui::WithAlpha(t.accent, 225.0f / 255.0f);
                draw_list->AddRectFilled(
                    badge_min,
                    badge_max,
                    ui::ToU32(badge_fill),
                    7.0f * zoom_);
                draw_list->AddText(
                    ImVec2(badge_min.x + pad_x, badge_min.y + pad_y),
                    ui::ToU32(ui::ReadableOn(t, badge_fill)),
                    badge_text);
                float badge_bottom = badge_max.y;

                if (active_trace_progress > 0.0f) {
                    const float clamped_progress =
                        std::max(0.0f, std::min(1.0f, active_trace_progress));
                    const float bar_height = 3.0f * zoom_;
                    ImVec2 bar_min(badge_min.x, badge_max.y + 2.0f * zoom_);
                    ImVec2 bar_max(badge_max.x, badge_max.y + 2.0f * zoom_ + bar_height);
                    ImVec2 fill_max(
                        bar_min.x + (bar_max.x - bar_min.x) * clamped_progress,
                        bar_max.y);
                    draw_list->AddRectFilled(
                        bar_min, bar_max, ui::ToU32(ui::WithAlpha(t.bg_input, 210.0f / 255.0f)),
                        2.0f * zoom_);
                    draw_list->AddRectFilled(
                        bar_min, fill_max, ui::ToU32(ui::WithAlpha(t.running, 240.0f / 255.0f)),
                        2.0f * zoom_);
                    badge_bottom = bar_max.y;
                }
                training_flow_->ReserveBelow(node.id, badge_bottom);
                below_node = badge_bottom;
            }

            // Position: centered below node, and below its training badge
            float indicator_radius = 5.0f * zoom_;
            ImVec2 indicator_pos = ImVec2(
                node_pos.x + node_dims.x / 2.0f,
                below_node + indicator_radius + 4.0f * zoom_
            );

            // Determine color and style based on execution state
            ImU32 indicator_color = 0;
            bool show_indicator = true;
            bool is_executing = false;

            switch (exec_state) {
                case NodeExecutionState::Completed:
                    indicator_color = ui::ToU32(t.success);
                    break;
                case NodeExecutionState::Pending:
                    indicator_color = ui::ToU32(t.pending);
                    break;
                case NodeExecutionState::Executing:
                    is_executing = true;
                    break;
                case NodeExecutionState::Error:
                    indicator_color = ui::ToU32(t.error);
                    break;
                default:
                    show_indicator = false;  // Idle - no indicator
                    break;
            }

            if (show_indicator) {
                if (is_executing) {
                    // Spinning progress ring for executing state
                    float angle = execution_pulse_time_ * 3.0f;  // Rotation speed
                    float arc_length = 2.5f;  // Radians (~143 degrees)

                    // Draw background circle (faded)
                    draw_list->AddCircle(indicator_pos, indicator_radius,
                                        ui::ToU32(ui::WithAlpha(t.running, 60.0f / 255.0f)), 0, 2.0f * zoom_);

                    // Draw spinning arc
                    draw_list->PathArcTo(indicator_pos, indicator_radius, angle, angle + arc_length, 12);
                    draw_list->PathStroke(ui::ToU32(t.running), false, 2.5f * zoom_);
                } else {
                    // Static filled circle for other states
                    draw_list->AddCircleFilled(indicator_pos, indicator_radius, indicator_color);
                    draw_list->AddCircle(indicator_pos, indicator_radius,
                                        ui::ToU32(ui::WithAlpha(t.bg_window, 80.0f / 255.0f)), 0, 1.0f * zoom_);

                    // Add X overlay for error state
                    if (exec_state == NodeExecutionState::Error) {
                        float x_size = indicator_radius * 0.5f;
                        ImU32 x_color = ui::ToU32(ui::ReadableOn(t, ImGui::ColorConvertU32ToFloat4(indicator_color)));
                        draw_list->AddLine(
                            ImVec2(indicator_pos.x - x_size, indicator_pos.y - x_size),
                            ImVec2(indicator_pos.x + x_size, indicator_pos.y + x_size),
                            x_color, 1.5f * zoom_
                        );
                        draw_list->AddLine(
                            ImVec2(indicator_pos.x + x_size, indicator_pos.y - x_size),
                            ImVec2(indicator_pos.x - x_size, indicator_pos.y + x_size),
                            x_color, 1.5f * zoom_
                        );
                    }

                    // Add checkmark for completed state
                    if (exec_state == NodeExecutionState::Completed) {
                        float check_size = indicator_radius * 0.5f;
                        ImU32 check_color = ui::ToU32(ui::ReadableOn(t, ImGui::ColorConvertU32ToFloat4(indicator_color)));
                        // Draw checkmark: short line down-left, then long line down-right
                        ImVec2 p1 = ImVec2(indicator_pos.x - check_size * 0.5f, indicator_pos.y);
                        ImVec2 p2 = ImVec2(indicator_pos.x - check_size * 0.1f, indicator_pos.y + check_size * 0.4f);
                        ImVec2 p3 = ImVec2(indicator_pos.x + check_size * 0.6f, indicator_pos.y - check_size * 0.4f);
                        draw_list->AddLine(p1, p2, check_color, 1.5f * zoom_);
                        draw_list->AddLine(p2, p3, check_color, 1.5f * zoom_);
                    }
                }
            }
        }
    }

    // Render all links with color based on link type; a training run's path
    // takes the canvas's training colours (training_flow_canvas).
    for (const auto& link : links_) {
        ImU32 link_color, link_hovered, link_selected;

        auto src_exec_it = node_execution_states_.find(link.from_node);
        auto dst_exec_it = node_execution_states_.find(link.to_node);
        const NodeExecutionState src_exec = src_exec_it == node_execution_states_.end()
            ? NodeExecutionState::Idle
            : src_exec_it->second;
        const NodeExecutionState dst_exec = dst_exec_it == node_execution_states_.end()
            ? NodeExecutionState::Idle
            : dst_exec_it->second;
        const bool pipeline_link_flowing = pipeline_execution_active_ &&
            src_exec == NodeExecutionState::Completed &&
            dst_exec == NodeExecutionState::Executing;
        const bool pipeline_link_completed =
            src_exec == NodeExecutionState::Completed &&
            dst_exec == NodeExecutionState::Completed;

        if (const auto flow = training_flow_->ColoursFor(link.id)) {
            link_color = flow->base;
            link_hovered = flow->hovered;
            link_selected = flow->selected;
        } else if (pipeline_link_flowing) {
            const float pulse =
                (std::sin(execution_pulse_time_ * 10.0f + link.id * 0.35f) + 1.0f) * 0.5f;
            link_color = ui::ToU32(ui::Mix(t.running, t.text_bright, 0.35f * pulse));
            link_hovered = ui::ToU32(ui::Mix(t.running, t.text_bright, 0.4f));
            link_selected = ui::ToU32(t.text_bright);
        } else if (pipeline_link_completed) {
            link_color = ui::ToU32(ui::WithAlpha(t.success, 240.0f / 255.0f));
            link_hovered = ui::ToU32(ui::Mix(t.success, t.text_bright, 0.3f));
            link_selected = ui::ToU32(t.text_bright);
        } else {
            // Standard data-flow links follow the latest compile (TOFIX123):
            // grey until compiled, orange when the node at either end has a
            // compile error (hover shows why), green if passed, solid green if
            // trained. Special link types keep their own distinctive colors.
            if (link.type == LinkType::TensorFlow) {
                NodePinState src_state = GetNodePinState(link.from_node);
                if (GetNodePinState(link.to_node) == NodePinState::CompileFailed) {
                    src_state = NodePinState::CompileFailed;
                }
                switch (src_state) {
                    case NodePinState::CompileFailed:
                        link_color   = ui::ToU32(t.caution);
                        link_hovered = ui::ToU32(ui::Mix(t.caution, t.text_bright, 0.3f));
                        break;
                    case NodePinState::CompilePassed:
                        link_color   = ui::ToU32(ui::WithAlpha(t.success, 200.0f / 255.0f));  // slightly translucent
                        link_hovered = ui::ToU32(ui::Mix(t.success, t.text_bright, 0.3f));
                        break;
                    case NodePinState::Trained:
                        link_color   = ui::ToU32(t.success);  // solid green
                        link_hovered = ui::ToU32(ui::Mix(t.success, t.text_bright, 0.3f));
                        break;
                    case NodePinState::Default:
                    default:
                        link_color   = ui::ToU32(ui::WithAlpha(t.pending, 170.0f / 255.0f));  // not compiled yet
                        link_hovered = ui::ToU32(ui::Mix(t.pending, t.text_bright, 0.3f));
                        break;
                }
            } else {
                link_color = GetLinkColor(link.type);
                link_hovered = GetLinkHoverColor(link.type);
            }
            link_selected = ui::ToU32(t.text_bright);
        }

        ImNodes::PushColorStyle(ImNodesCol_Link, link_color);
        ImNodes::PushColorStyle(ImNodesCol_LinkHovered, link_hovered);
        ImNodes::PushColorStyle(ImNodesCol_LinkSelected, link_selected);

        const auto display = detail::DisplaySubgraphLink(link, nodes_, subgraphs_);
        if (display) ImNodes::Link(display->id, display->from_pin, display->to_pin);

        ImNodes::PopColorStyle();
        ImNodes::PopColorStyle();
        ImNodes::PopColorStyle();
    }

    // Decrement pending positions frame counter after all nodes processed
    if (pending_positions_frames_ > 0) {
        pending_positions_frames_--;
        // Clear positions when we're done applying them
        if (pending_positions_frames_ == 0) {
            pending_positions_.clear();
        }
    }
}

void NodeEditor::RenderHoveredNodeTooltip(int hovered_node_id, const cyxwiz::TrainingNodeProgress* active) {
    const ui::Tokens& t = ui::CurrentTokens();
    const auto node_it = std::find_if(
        nodes_.begin(), nodes_.end(),
        [hovered_node_id](const MLNode& node) {
            return node.id == hovered_node_id;
        });
    if (node_it == nodes_.end()) {
        return;
    }

    const MLNode& node = *node_it;
    const auto exec_state_it = node_execution_states_.find(node.id);
    const bool has_exec_state = exec_state_it != node_execution_states_.end();
    const NodeExecutionState exec_state = has_exec_state
        ? exec_state_it->second
        : NodeExecutionState::Idle;

    if (has_exec_state && exec_state != NodeExecutionState::Idle) {
        ImGui::BeginTooltip();
        if (exec_state == NodeExecutionState::Executing) {
            ImGui::TextColored(t.running,
                               ICON_FA_SPINNER " Executing...");
        } else if (exec_state == NodeExecutionState::Completed) {
            ImGui::TextColored(t.success,
                               ICON_FA_CHECK " Completed");
        } else if (exec_state == NodeExecutionState::Error) {
            ImGui::TextColored(t.error,
                               ICON_FA_TIMES " Error");
            const auto error_it = node_execution_errors_.find(node.id);
            if (error_it != node_execution_errors_.end()) {
                ImGui::Separator();
                ImGui::TextWrapped("%s", error_it->second.c_str());
            }
        } else if (exec_state == NodeExecutionState::Pending) {
            ImGui::TextColored(t.pending,
                               ICON_FA_CLOCK " Pending...");
        }
        ImGui::Separator();
        ImGui::EndTooltip();
    }

    if (active && active->node_id == hovered_node_id) {
        ImGui::BeginTooltip();
        ImGui::TextColored(t.accent_text,
                           "Active training node");
        if (!active->task_name.empty()) {
            ImGui::Text("Task: %s", active->task_name.c_str());
        }
        const auto& stage = active->stage;
        if (!stage.empty()) {
            ImGui::Text("Stage: %s", stage.c_str());
        }
        if (!active->message.empty()) {
            ImGui::TextWrapped("%s", active->message.c_str());
        }
        if (active->task_progress > 0.0f) {
            ImGui::ProgressBar(active->task_progress,
                               ImVec2(220.0f, 0.0f));
        }
        if (active->total_items > 0) {
            ImGui::Text(
                "Items: %llu / %llu",
                static_cast<unsigned long long>(active->processed_items),
                static_cast<unsigned long long>(active->total_items));
        }
        if (active->estimated_memory_bytes > 0) {
            const double mib =
                static_cast<double>(active->estimated_memory_bytes) /
                (1024.0 * 1024.0);
            ImGui::Text("Estimated memory: %.1f MiB", mib);
        }
        ImGui::EndTooltip();
    }

    NodeDocumentationManager::Instance().RenderTooltip(node);
}

void NodeEditor::HandleInteractions() {
    // Handle new link creation
    // Use the extended version that provides both node IDs and pin IDs
    int from_node, from_pin, to_node, to_pin;
    if (ImNodes::IsLinkCreated(&from_node, &from_pin, &to_node, &to_pin)) {
        // Validate the link before creating it
        std::string error_message;
        const bool crosses_boundary = detail::CrossesExpandedSubgraphBoundary(from_node, to_node, subgraphs_);
        if (crosses_boundary) error_message = "Collapse the subgraph before changing external connections.";
        if (!crosses_boundary && ValidateLink(from_pin, to_pin, error_message)) {
            SaveUndoState();  // Save state before creating link

            NodeLink link;
            link.id = next_link_id_++;
            link.from_node = from_node;
            link.from_pin = from_pin;
            link.to_node = to_node;
            link.to_pin = to_pin;

            links_.push_back(link);
            spdlog::info("Created link {} from node {} pin {} to node {} pin {}",
                        link.id, from_node, from_pin, to_node, to_pin);
        } else {
            spdlog::warn("Link validation failed: {}", error_message);
            // Link creation blocked - dialog may have been triggered if shape mismatch
            if (!crosses_boundary && !StateLinkRefusalFor(from_pin, to_pin).empty()) {
                link_refusal_text_ = error_message;
                link_refusal_until_ = ImGui::GetTime() + 8.0;
            }
        }
    }
    TrackLinkDrag();

    // Handle link deletion
    int deleted_link_id;
    if (ImNodes::IsLinkDestroyed(&deleted_link_id)) {
        auto it = std::find_if(links_.begin(), links_.end(),
            [deleted_link_id](const NodeLink& link) {
                return link.id == deleted_link_id;
            });

        if (it != links_.end()) {
            SaveUndoState();  // Save state before deleting link
            ClearValidationState();  // Graph changed — stale compile results
            spdlog::info("Deleted link {}", deleted_link_id);
            links_.erase(it);
        }
    }

    // Handle node deletion (Delete key)
    const int num_selected_nodes = ImNodes::NumSelectedNodes();

    // Debug: Log selection count (only when it changes)
    static int last_selected_count = 0;
    if (num_selected_nodes != last_selected_count) {
        spdlog::debug("Selected nodes: {}", num_selected_nodes);
        last_selected_count = num_selected_nodes;
    }

    // Only when the canvas has the keyboard: Delete in another panel's text
    // field (or a field on a node) edits that text, not the graph.
    const bool canvas_has_keys = ImGui::IsWindowFocused(ImGuiFocusedFlags_RootAndChildWindows) &&
                                 !ImGui::GetIO().WantTextInput;
    if (num_selected_nodes == 0 && selected_annotation_id_ >= 0 && canvas_has_keys &&
        ImGui::IsKeyPressed(ImGuiKey_Delete, false)) {
        DeleteNote(selected_annotation_id_);  // a selected note (Delete did nothing)
    }
    if (num_selected_nodes > 0 && canvas_has_keys && ImGui::IsKeyPressed(ImGuiKey_Delete, false)) {
        SaveUndoState();  // Save state before deleting nodes

        std::vector<int> selected_nodes(num_selected_nodes);
        ImNodes::GetSelectedNodes(selected_nodes.data());

        spdlog::info("Deleting {} selected nodes", num_selected_nodes);
        for (int node_id : selected_nodes) {
            DeleteNode(node_id);
        }

        // Clear selection after deletion to prevent stale node IDs
        ImNodes::ClearNodeSelection();
        ImNodes::ClearLinkSelection();
        selected_node_id_ = -1;

        // Also clear properties panel
        if (properties_panel_) {
            properties_panel_->ClearSelection();
        }
    }
}

// ===== Search Functionality =====

ImVec2 NodeEditor::GridAt(ImVec2 screen) const {
    const ImVec2 panning = ImNodes::EditorContextGetPanning();
    return ImVec2((screen.x - canvas_origin_.x - panning.x) / zoom_, (screen.y - canvas_origin_.y - panning.y) / zoom_);
}

void NodeEditor::OpenFindBar() {
    search_state_.search_visible = true;
    search_focus_requested_ = true;
}

void NodeEditor::CloseFindBar() {
    search_state_.search_visible = false;
    search_state_.matching_node_ids.clear();
    search_state_.current_match_index = -1;
}

// Find in the graph (Ctrl+F, View > Find in the graph): a bar in the canvas's
// top-left corner (TOFIX129 A3-9). Matches have a ring on the canvas; Enter
// or F3 goes to the next, Shift+Enter or Shift+F3 to the previous, Esc
// closes, all while typing.
void NodeEditor::ShowSearchBar() {
    if (!search_state_.search_visible) return;
    const ui::Tokens& t = ui::CurrentTokens();

    // An overlay on the canvas: a child of the Studio window, so it is drawn
    // with it and never over another window
    ImGui::PushStyleColor(ImGuiCol_ChildBg, t.bg_raised);
    ImGui::PushStyleVar(ImGuiStyleVar_ChildRounding, 6.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(6.0f, 4.0f));
    const ImGuiWindowFlags flags = ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoMove |
                                   ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoSavedSettings;
    // Sized to its content (width and height 0)
    if (::gui::BeginCanvasOverlay("##NodeSearchBar", canvas_origin_.x + 12.0f, canvas_origin_.y + 12.0f, 0.0f, 0.0f,
                                  flags, true)) {
        const size_t matches = search_state_.matching_node_ids.size();
        ImGui::AlignTextToFramePadding();
        ImGui::TextColored(t.text_dim, ICON_FA_MAGNIFYING_GLASS);
        ImGui::SameLine();
        if (search_focus_requested_) {
            ImGui::SetKeyboardFocusHere();
            search_focus_requested_ = false;
        }
        ImGui::SetNextItemWidth(std::min(ImGui::GetFontSize() * 14.0f, std::max(80.0f, canvas_size_.x - 200.0f)));
        if (ImGui::InputTextWithHint("##SearchInput", "Find a node, type or setting", search_state_.search_buffer,
                                     sizeof(search_state_.search_buffer)))
            UpdateSearchResults();
        // The keys work while typing: the bar has the keyboard, not the canvas
        // (the bar's own focus, not the Studio window's around it).
        if (ImGui::IsWindowFocused(ImGuiFocusedFlags_ChildWindows)) {
            const bool shift = ImGui::GetIO().KeyShift;
            if (ImGui::IsKeyPressed(ImGuiKey_Escape, false)) {
                CloseFindBar();
            } else if (ImGui::IsKeyPressed(ImGuiKey_Enter) || ImGui::IsKeyPressed(ImGuiKey_KeypadEnter) ||
                       ImGui::IsKeyPressed(ImGuiKey_F3)) {
                NavigateToMatch(shift ? -1 : 1);
                search_focus_requested_ = true;  // Enter leaves the field: keep typing
            }
        }

        ImGui::SameLine();
        ImGui::AlignTextToFramePadding();
        if (matches > 0)
            ImGui::TextColored(t.text_dim, "%d of %zu", search_state_.current_match_index + 1, matches);
        else if (search_state_.search_buffer[0] != '\0')
            ImGui::TextColored(t.caution, "No match");
        const char* one = "Only one match";
        ImGui::SameLine();
        if (ui::GhostButton(ICON_FA_CHEVRON_UP "##find_prev", matches > 1, matches == 1 ? one : "No match")) NavigateToMatch(-1);
        if (matches > 1 && ImGui::IsItemHovered()) ImGui::SetTooltip("Previous (Shift+F3, Shift+Enter)");
        ImGui::SameLine(0.0f, 0.0f);
        if (ui::GhostButton(ICON_FA_CHEVRON_DOWN "##find_next", matches > 1, matches == 1 ? one : "No match")) NavigateToMatch(1);
        if (matches > 1 && ImGui::IsItemHovered()) ImGui::SetTooltip("Next (F3, Enter)");
        ImGui::SameLine(0.0f, 0.0f);
        if (ui::GhostButton(ICON_FA_XMARK "##find_close")) CloseFindBar();
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Close (Esc)");
    }
    ::gui::EndCanvasOverlay();
    ImGui::PopStyleVar(2);
    ImGui::PopStyleColor();
}

void NodeEditor::UpdateSearchResults() {
    search_state_.matching_node_ids.clear();
    search_state_.current_match_index = -1;

    std::string query = search_state_.search_buffer;
    if (query.empty()) return;

    // Convert query to lowercase for case-insensitive search
    std::transform(query.begin(), query.end(), query.begin(), ::tolower);

    for (const auto& node : nodes_) {
        bool matches = false;

        // Search node name
        std::string name_lower = node.name;
        std::transform(name_lower.begin(), name_lower.end(), name_lower.begin(), ::tolower);
        if (name_lower.find(query) != std::string::npos) {
            matches = true;
        }

        // Search node type name (category)
        if (!matches) {
            const char* category = NodeDocumentationManager::GetCategoryName(node.type);
            std::string category_lower = category;
            std::transform(category_lower.begin(), category_lower.end(), category_lower.begin(), ::tolower);
            if (category_lower.find(query) != std::string::npos) {
                matches = true;
            }
        }

        // Search parameter values
        if (!matches) {
            for (const auto& [key, value] : node.parameters) {
                std::string key_lower = key;
                std::string value_lower = value;
                std::transform(key_lower.begin(), key_lower.end(), key_lower.begin(), ::tolower);
                std::transform(value_lower.begin(), value_lower.end(), value_lower.begin(), ::tolower);

                if (key_lower.find(query) != std::string::npos ||
                    value_lower.find(query) != std::string::npos) {
                    matches = true;
                    break;
                }
            }
        }

        if (matches) {
            search_state_.matching_node_ids.push_back(node.id);
        }
    }

    // Select first match if any found
    if (!search_state_.matching_node_ids.empty()) {
        search_state_.current_match_index = 0;
        NavigateToMatch(0);  // Navigate to current (first) match
    }
}

void NodeEditor::NavigateToMatch(int direction) {
    if (search_state_.matching_node_ids.empty()) return;

    // Update index
    if (direction != 0) {
        search_state_.current_match_index += direction;

        // Wrap around
        if (search_state_.current_match_index < 0) {
            search_state_.current_match_index = static_cast<int>(search_state_.matching_node_ids.size()) - 1;
        } else if (search_state_.current_match_index >= static_cast<int>(search_state_.matching_node_ids.size())) {
            search_state_.current_match_index = 0;
        }
    }

    // Get the matched node ID
    int node_id = search_state_.matching_node_ids[search_state_.current_match_index];
    if (const auto* data = GetSubgraphData(node_id); data && data->expanded && !data->internal_nodes.empty()) {
        node_id = data->internal_nodes.front().id;
    }

    // Select the node
    ImNodes::ClearNodeSelection();
    ImNodes::SelectNode(node_id);
    selected_node_id_ = node_id;

    // Centre the match in the canvas at the zoom it is at.
    auto pos_it = cached_node_positions_.find(node_id);
    if (pos_it != cached_node_positions_.end()) {
        const ImVec2 size = ImNodes::GetNodeDimensions(node_id);
        CenterViewOn(ImVec2(pos_it->second.x + size.x * 0.5f / zoom_, pos_it->second.y + size.y * 0.5f / zoom_));
    }

    spdlog::debug("Navigated to match {}/{}: node {}",
                  search_state_.current_match_index + 1,
                  search_state_.matching_node_ids.size(),
                  node_id);
}

// ===== Alignment and Distribution Tools =====

void NodeEditor::AlignSelectedNodes(AlignmentType type) {
    if (selected_node_ids_.size() < 2) {
        spdlog::warn("Need at least 2 selected nodes to align");
        return;
    }

    SaveUndoState();  // Save before modification

    // Calculate the reference value based on alignment type
    float reference = 0.0f;
    bool first = true;

    for (int node_id : selected_node_ids_) {
        auto pos_it = cached_node_positions_.find(node_id);
        if (pos_it == cached_node_positions_.end()) continue;

        ImVec2 pos = pos_it->second;
        // Approximate node dimensions (ImNodes doesn't expose actual size)
        float node_width = 150.0f;
        float node_height = 100.0f;

        switch (type) {
            case AlignmentType::Left:
                if (first || pos.x < reference) reference = pos.x;
                break;
            case AlignmentType::Center:
                if (first) reference = pos.x + node_width * 0.5f;
                else reference = (reference + pos.x + node_width * 0.5f) / 2.0f;
                break;
            case AlignmentType::Right:
                if (first || pos.x + node_width > reference) reference = pos.x + node_width;
                break;
            case AlignmentType::Top:
                if (first || pos.y < reference) reference = pos.y;
                break;
            case AlignmentType::Middle:
                if (first) reference = pos.y + node_height * 0.5f;
                else reference = (reference + pos.y + node_height * 0.5f) / 2.0f;
                break;
            case AlignmentType::Bottom:
                if (first || pos.y + node_height > reference) reference = pos.y + node_height;
                break;
        }
        first = false;
    }

    // Apply alignment to all selected nodes
    for (int node_id : selected_node_ids_) {
        auto pos_it = cached_node_positions_.find(node_id);
        if (pos_it == cached_node_positions_.end()) continue;

        ImVec2 pos = pos_it->second;
        float node_width = 150.0f;
        float node_height = 100.0f;

        switch (type) {
            case AlignmentType::Left:
                pos.x = reference;
                break;
            case AlignmentType::Center:
                pos.x = reference - node_width * 0.5f;
                break;
            case AlignmentType::Right:
                pos.x = reference - node_width;
                break;
            case AlignmentType::Top:
                pos.y = reference;
                break;
            case AlignmentType::Middle:
                pos.y = reference - node_height * 0.5f;
                break;
            case AlignmentType::Bottom:
                pos.y = reference - node_height;
                break;
        }

        // Apply the new position
        pending_positions_[node_id] = pos;
        cached_node_positions_[node_id] = pos;
    }

    pending_positions_frames_ = 3;  // Apply for a few frames to ensure it sticks
    spdlog::info("Aligned {} nodes", selected_node_ids_.size());
}

void NodeEditor::DistributeSelectedNodes(DistributeType type) {
    if (selected_node_ids_.size() < 3) {
        spdlog::warn("Need at least 3 selected nodes to distribute");
        return;
    }

    SaveUndoState();  // Save before modification

    // Collect node positions and IDs, then sort by position
    struct NodePos {
        int id;
        ImVec2 pos;
    };
    std::vector<NodePos> nodes;

    for (int node_id : selected_node_ids_) {
        auto pos_it = cached_node_positions_.find(node_id);
        if (pos_it != cached_node_positions_.end()) {
            nodes.push_back({node_id, pos_it->second});
        }
    }

    if (nodes.size() < 3) return;

    // Sort nodes by the appropriate axis
    if (type == DistributeType::Horizontal) {
        std::sort(nodes.begin(), nodes.end(),
                  [](const NodePos& a, const NodePos& b) { return a.pos.x < b.pos.x; });
    } else {
        std::sort(nodes.begin(), nodes.end(),
                  [](const NodePos& a, const NodePos& b) { return a.pos.y < b.pos.y; });
    }

    // Calculate the total span and spacing
    float first_pos = (type == DistributeType::Horizontal) ? nodes.front().pos.x : nodes.front().pos.y;
    float last_pos = (type == DistributeType::Horizontal) ? nodes.back().pos.x : nodes.back().pos.y;
    float total_span = last_pos - first_pos;
    float spacing = total_span / (static_cast<float>(nodes.size()) - 1.0f);

    // Apply evenly distributed positions (keep first and last in place)
    for (size_t i = 1; i < nodes.size() - 1; ++i) {
        ImVec2 new_pos = nodes[i].pos;
        if (type == DistributeType::Horizontal) {
            new_pos.x = first_pos + spacing * static_cast<float>(i);
        } else {
            new_pos.y = first_pos + spacing * static_cast<float>(i);
        }
        pending_positions_[nodes[i].id] = new_pos;
        cached_node_positions_[nodes[i].id] = new_pos;
    }

    pending_positions_frames_ = 3;
    spdlog::info("Distributed {} nodes {}", nodes.size(),
                 type == DistributeType::Horizontal ? "horizontally" : "vertically");
}

void NodeEditor::AutoLayoutSelection() {
    if (selected_node_ids_.empty()) {
        spdlog::warn("No nodes selected for auto-layout");
        return;
    }

    SaveUndoState();  // Save before modification

    // Get bounding box of selected nodes
    float min_x = std::numeric_limits<float>::max();
    float min_y = std::numeric_limits<float>::max();

    for (int node_id : selected_node_ids_) {
        auto pos_it = cached_node_positions_.find(node_id);
        if (pos_it != cached_node_positions_.end()) {
            min_x = std::min(min_x, pos_it->second.x);
            min_y = std::min(min_y, pos_it->second.y);
        }
    }

    // Calculate grid dimensions
    size_t count = selected_node_ids_.size();
    int cols = static_cast<int>(std::ceil(std::sqrt(static_cast<double>(count))));
    float spacing_x = 200.0f;
    float spacing_y = 150.0f;

    // Arrange nodes in a grid
    int col = 0, row = 0;
    for (int node_id : selected_node_ids_) {
        ImVec2 new_pos = ImVec2(
            min_x + static_cast<float>(col) * spacing_x,
            min_y + static_cast<float>(row) * spacing_y
        );

        pending_positions_[node_id] = new_pos;
        cached_node_positions_[node_id] = new_pos;

        col++;
        if (col >= cols) {
            col = 0;
            row++;
        }
    }

    pending_positions_frames_ = 3;
    spdlog::info("Auto-arranged {} nodes in grid", count);
}

// ===== Node Grouping =====

void NodeEditor::CreateGroupFromSelection(const std::string& name) {
    if (selected_node_ids_.empty()) {
        spdlog::warn("No nodes selected to create group");
        return;
    }

    SaveUndoState();

    NodeGroup group;
    group.id = next_group_id_++;
    group.name = name.empty() ? "Group " + std::to_string(group.id) : name;
    group.node_ids = selected_node_ids_;
    group.color = ImVec4(create_group_color_[0], create_group_color_[1],
                         create_group_color_[2], create_group_color_[3]);
    group.collapsed = false;
    group.padding = 20.0f;

    groups_.push_back(group);
    spdlog::info("Created group '{}' with {} nodes", group.name, group.node_ids.size());
}

void NodeEditor::DeleteGroup(int group_id) {
    auto it = std::find_if(groups_.begin(), groups_.end(),
                           [group_id](const NodeGroup& g) { return g.id == group_id; });
    if (it != groups_.end()) {
        SaveUndoState();
        spdlog::info("Deleted group '{}'", it->name);
        groups_.erase(it);
    }
}

void NodeEditor::UngroupSelection() {
    if (selected_node_ids_.empty()) return;

    SaveUndoState();

    // Find and remove groups containing any selected node
    for (int node_id : selected_node_ids_) {
        groups_.erase(
            std::remove_if(groups_.begin(), groups_.end(),
                [node_id](const NodeGroup& g) {
                    return std::find(g.node_ids.begin(), g.node_ids.end(), node_id) != g.node_ids.end();
                }),
            groups_.end()
        );
    }

    spdlog::info("Ungrouped selected nodes");
}

NodeGroup* NodeEditor::FindGroupContainingNode(int node_id) {
    for (auto& group : groups_) {
        if (std::find(group.node_ids.begin(), group.node_ids.end(), node_id) != group.node_ids.end()) {
            return &group;
        }
    }
    return nullptr;
}

void NodeEditor::RenderAnnotations() {
    hovered_note_id_ = -1;
    if (annotations_.empty()) return;
    const ui::Tokens& t = ui::CurrentTokens();

    ImDrawList* draw_list = ImGui::GetWindowDrawList();
    ImVec2 panning = ImNodes::EditorContextGetPanning();
    ImVec2 mouse_pos = ImGui::GetMousePos();

    for (auto& annotation : annotations_) {
        // The note's grid point on screen, as a node's (canvas origin, panning, zoom)
        ImVec2 screen_pos(canvas_origin_.x + annotation.position.x * zoom_ + panning.x,
                          canvas_origin_.y + annotation.position.y * zoom_ + panning.y);

        float title_height = 24.0f * zoom_;
        float btn_size = 18.0f * zoom_;

        // Calculate actual size based on minimized state
        ImVec2 size;
        if (annotation.is_minimized) {
            size = ImVec2(annotation.size.x * zoom_, title_height);
        } else {
            size = ImVec2(annotation.size.x * zoom_, annotation.size.y * zoom_);
        }

        ImVec2 p_min = screen_pos;
        ImVec2 p_max(screen_pos.x + size.x, screen_pos.y + size.y);

        // Create invisible button to capture mouse input
        ImGui::SetCursorScreenPos(p_min);
        std::string btn_id = "##annotation_" + std::to_string(annotation.id);
        ImGui::InvisibleButton(btn_id.c_str(), size);

        bool is_hovered = ImGui::IsItemHovered();
        bool is_active = ImGui::IsItemActive();
        if (is_hovered) hovered_note_id_ = annotation.id;
        bool mouse_in_title = is_hovered && (mouse_pos.y >= p_min.y && mouse_pos.y <= p_min.y + title_height);

        // Minimize button bounds (right side of title bar)
        ImVec2 min_btn_min(p_max.x - btn_size - 4.0f * zoom_, p_min.y + 3.0f * zoom_);
        ImVec2 min_btn_max(p_max.x - 4.0f * zoom_, p_min.y + title_height - 3.0f * zoom_);
        bool mouse_on_min_btn = (mouse_pos.x >= min_btn_min.x && mouse_pos.x <= min_btn_max.x &&
                                  mouse_pos.y >= min_btn_min.y && mouse_pos.y <= min_btn_max.y);

        // Handle minimize button click
        if (mouse_on_min_btn && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
            SaveUndoState();  // one Undo step, like the note's other edits
            annotation.is_minimized = !annotation.is_minimized;
        }
        // Handle double-click to edit (not on minimize button)
        else if (is_hovered && !mouse_on_min_btn && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) {
            editing_annotation_ = true;
            editing_annotation_id_ = annotation.id;
        }
        // Handle click to select and drag
        else if (is_hovered && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
            selected_annotation_id_ = annotation.id;
            if (mouse_in_title && !mouse_on_min_btn) {
                dragging_annotation_id_ = annotation.id;
                note_press_snapshot_ = CaptureSnapshot();
                note_press_position_ = annotation.position;
                annotation_drag_offset_ = ImVec2(mouse_pos.x - screen_pos.x, mouse_pos.y - screen_pos.y);
            }
        }

        // Handle dragging
        if (dragging_annotation_id_ == annotation.id && ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
            ImVec2 new_screen_pos(mouse_pos.x - annotation_drag_offset_.x, mouse_pos.y - annotation_drag_offset_.y);
            annotation.position = GridAt(new_screen_pos);
            screen_pos = new_screen_pos;
            p_min = screen_pos;
            p_max = ImVec2(screen_pos.x + size.x, screen_pos.y + size.y);
            min_btn_min = ImVec2(p_max.x - btn_size - 4.0f * zoom_, p_min.y + 3.0f * zoom_);
            min_btn_max = ImVec2(p_max.x - 4.0f * zoom_, p_min.y + title_height - 3.0f * zoom_);
        }

        if (dragging_annotation_id_ == annotation.id && ImGui::IsMouseReleased(ImGuiMouseButton_Left)) {
            dragging_annotation_id_ = -1;
            if (note_press_snapshot_ && (annotation.position.x != note_press_position_.x ||
                                         annotation.position.y != note_press_position_.y))
                PushUndoSnapshot(std::move(*note_press_snapshot_));
            note_press_snapshot_.reset();
        }

        // Colors
        // The note colour is user data; ink and outlines are derived from it.
        ImU32 bg_color = annotation.color;
        const ImVec4 bg_vec = ImGui::ColorConvertU32ToFloat4(bg_color);
        const ImVec4 title_vec(bg_vec.x * 0.75f, bg_vec.y * 0.75f, bg_vec.z * 0.75f, 1.0f);
        ImU32 title_color = ui::ToU32(title_vec);
        const ImVec4 ink = ui::ReadableOn(t, bg_vec);

        // Draw title bar
        ImDrawFlags corners = annotation.is_minimized ? ImDrawFlags_RoundCornersAll : ImDrawFlags_RoundCornersTop;
        draw_list->AddRectFilled(p_min, ImVec2(p_max.x, p_min.y + title_height), title_color, 4.0f * zoom_, corners);

        // Draw content background (only if not minimized)
        if (!annotation.is_minimized) {
            draw_list->AddRectFilled(
                ImVec2(p_min.x, p_min.y + title_height), p_max,
                bg_color, 4.0f * zoom_, ImDrawFlags_RoundCornersBottom
            );
        }

        // Draw border
        ImU32 border_color = (is_hovered || is_active)
            ? ui::ToU32(ui::WithAlpha(ui::Mix(bg_vec, ink, 0.45f), 1.0f))
            : ui::ToU32(ui::WithAlpha(ui::Mix(bg_vec, ink, 0.3f), 200.0f / 255.0f));
        draw_list->AddRect(p_min, p_max, border_color, 4.0f * zoom_, 0, 1.5f * zoom_);

        // Draw minimize button
        const ImVec4 min_btn_vec = mouse_on_min_btn
            ? ui::WithAlpha(ui::Mix(title_vec, ink, 0.35f), 1.0f)
            : ui::WithAlpha(ui::Mix(title_vec, ink, 0.2f), 200.0f / 255.0f);
        ImU32 min_btn_color = ui::ToU32(min_btn_vec);
        const ImU32 min_btn_ink = ui::ToU32(ui::ReadableOn(t, min_btn_vec));
        draw_list->AddRectFilled(min_btn_min, min_btn_max, min_btn_color, 3.0f * zoom_);
        // Draw - or + symbol
        float sym_y = (min_btn_min.y + min_btn_max.y) * 0.5f;
        float sym_margin = 4.0f * zoom_;
        draw_list->AddLine(
            ImVec2(min_btn_min.x + sym_margin, sym_y),
            ImVec2(min_btn_max.x - sym_margin, sym_y),
            min_btn_ink, 2.0f * zoom_
        );
        if (annotation.is_minimized) {
            // Draw + (add vertical line)
            float sym_x = (min_btn_min.x + min_btn_max.x) * 0.5f;
            draw_list->AddLine(
                ImVec2(sym_x, min_btn_min.y + sym_margin),
                ImVec2(sym_x, min_btn_max.y - sym_margin),
                min_btn_ink, 2.0f * zoom_
            );
        }

        // Draw title text
        ImFont* font = ImGui::GetFont();
        float title_font_size = 13.0f * zoom_;
        std::string display_title = annotation.title.empty() ? "Note" : annotation.title;
        ImVec2 title_pos(p_min.x + 8.0f * zoom_, p_min.y + 5.0f * zoom_);
        draw_list->AddText(font, title_font_size, title_pos, ui::ToU32(ui::ReadableOn(t, title_vec)), display_title.c_str());

        // Draw content text (only if not minimized)
        if (!annotation.is_minimized && !annotation.content.empty()) {
            float content_font_size = 12.0f * zoom_;
            float content_x = p_min.x + 8.0f * zoom_;
            float content_y = p_min.y + title_height + 6.0f * zoom_;
            float max_width = size.x - 16.0f * zoom_;
            draw_list->AddText(font, content_font_size, ImVec2(content_x, content_y),
                ui::ToU32(ink), annotation.content.c_str(), nullptr, max_width);
        }

        // Placeholder text if empty and not minimized
        if (!annotation.is_minimized && annotation.content.empty()) {
            float content_font_size = 11.0f * zoom_;
            float content_x = p_min.x + 8.0f * zoom_;
            float content_y = p_min.y + title_height + 8.0f * zoom_;
            draw_list->AddText(font, content_font_size, ImVec2(content_x, content_y),
                ui::ToU32(ui::WithAlpha(ink, 180.0f / 255.0f)), "Double-click to edit...");
        }

        // Selection highlight
        if (selected_annotation_id_ == annotation.id) {
            draw_list->AddRect(
                ImVec2(p_min.x - 2, p_min.y - 2),
                ImVec2(p_max.x + 2, p_max.y + 2),
                ui::ToU32(ui::WithAlpha(t.accent_text, 200.0f / 255.0f)),
                6.0f * zoom_, 0, 2.0f * zoom_
            );
        }
    }

    RenderNoteMenu();
    RenderAnnotationEditPopup();
}




void NodeEditor::DeleteNote(int note_id) {
    const auto at = std::find_if(annotations_.begin(), annotations_.end(),
                                 [note_id](const CanvasAnnotation& a) { return a.id == note_id; });
    if (at == annotations_.end()) return;
    SaveUndoState();
    annotations_.erase(at);
    if (selected_annotation_id_ == note_id) selected_annotation_id_ = -1;
    if (editing_annotation_id_ == note_id) {
        editing_annotation_ = false;
        editing_annotation_id_ = -1;
    }
}

void NodeEditor::RenderNoteMenu() {
    if (open_note_menu_) {
        ImGui::OpenPopup("##note_menu");
        open_note_menu_ = false;
    }
    if (!BeginUnzoomedPopup("##note_menu")) return;
    CanvasAnnotation* note = nullptr;
    for (auto& a : annotations_)
        if (a.id == note_menu_id_) note = &a;
    if (!note) {
        ImGui::CloseCurrentPopup();
        ImGui::EndPopup();
        return;
    }
    ImGui::TextDisabled("%s", note->title.empty() ? "Note" : note->title.c_str());
    ImGui::Separator();
    if (ImGui::MenuItem(ICON_FA_PEN " Edit...")) {
        editing_annotation_ = true;
        editing_annotation_id_ = note->id;
    }
    if (ImGui::MenuItem(note->is_minimized ? ICON_FA_MAXIMIZE " Expand" : ICON_FA_MINUS " Minimise")) {
        SaveUndoState();
        note->is_minimized = !note->is_minimized;
    }
    ImGui::Separator();
    if (ImGui::MenuItem(ICON_FA_TRASH " Delete", "Del")) DeleteNote(note->id);
    ImGui::EndPopup();
}

// The note dialog (owner walk 2026-11-14: it was titled "EditAnnotationPopup",
// used default buttons and its Save / Cancel / Delete fell below the window,
// so a note could not be deleted). The window fits its content; colours are
// the theme's node families, softened toward the panel.
void NodeEditor::RenderAnnotationEditPopup() {
    if (!editing_annotation_) return;
    CanvasAnnotation* ann = nullptr;
    for (auto& a : annotations_)
        if (a.id == editing_annotation_id_) ann = &a;
    if (!ann) {
        editing_annotation_ = false;
        editing_annotation_id_ = -1;
        return;
    }
    const ui::Tokens& t = ui::CurrentTokens();
    static char title_buf[256];
    static char content_buf[4096];
    static ImU32 colour = 0;
    constexpr const char* kId = "Note###EditNote";
    if (!ImGui::IsPopupOpen(kId)) ImGui::OpenPopup(kId);
    ImGui::SetNextWindowSizeConstraints(ImVec2(440.0f, 0.0f), ImVec2(640.0f, FLT_MAX));
    // The dialog's own padding: the canvas pushes none for its overlays.
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(t.space_xl, t.space_lg));
    const bool open = ImGui::BeginPopupModal(kId, &editing_annotation_, ImGuiWindowFlags_AlwaysAutoResize);
    ImGui::PopStyleVar();
    if (open) {
        if (ImGui::IsWindowAppearing()) {
            std::snprintf(title_buf, sizeof(title_buf), "%s", ann->title.c_str());
            std::snprintf(content_buf, sizeof(content_buf), "%s", ann->content.c_str());
            colour = ann->color;
            ImGui::SetKeyboardFocusHere();
        }
        ui::FieldLabel("Title");
        ImGui::InputText("##note_title", title_buf, sizeof(title_buf));
        ui::FieldLabel("Text");
        ImGui::InputTextMultiline("##note_text", content_buf, sizeof(content_buf), ImVec2(-FLT_MIN, 150.0f),
                                  ImGuiInputTextFlags_AllowTabInput);
        ui::FieldLabel("Colour");
        std::vector<ImU32> swatches{DefaultAnnotationColour()};
        for (int i = 0; i < 12; ++i) swatches.push_back(ui::ToU32(ui::Mix(t.bg_panel, t.node[i], 0.45f)));
        const float swatch = ImGui::GetFrameHeight();
        for (size_t i = 0; i < swatches.size(); ++i) {
            if (i > 0) ImGui::SameLine(0.0f, 6.0f);
            ImGui::PushID(static_cast<int>(i));
            const ImVec4 value = ImGui::ColorConvertU32ToFloat4(swatches[i]);
            if (ImGui::ColorButton("##swatch", value, ImGuiColorEditFlags_NoTooltip, ImVec2(swatch, swatch)))
                colour = swatches[i];
            if (colour == swatches[i]) {
                ImGui::GetWindowDrawList()->AddRect(ImGui::GetItemRectMin(), ImGui::GetItemRectMax(),
                                                    ui::ToU32(t.accent_text), 3.0f, 0, 2.0f);
            }
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s", i == 0 ? "Note (default)" : "A node family's colour");
            ImGui::PopID();
        }
        ImGui::Spacing();
        ImGui::Spacing();
        bool close = false;
        if (ui::DangerButton(ICON_FA_TRASH " Delete")) {
            DeleteNote(ann->id);  // undoable
            close = true;
        }
        const float right = ui::ButtonWidth("Cancel", ui::ButtonSize::Regular) + ui::ButtonWidth("Save", ui::ButtonSize::Regular) + ImGui::GetStyle().ItemSpacing.x;
        ImGui::SameLine(ImGui::GetContentRegionMax().x - right);
        if (!close && ui::SecondaryButton("Cancel")) close = true;
        ImGui::SameLine();
        if (!close && ui::PrimaryButton("Save")) {
            SaveUndoState();  // an edit is undoable
            ann->title = title_buf;
            ann->content = content_buf;
            ann->color = colour;
            close = true;
        }
        if (close) {
            editing_annotation_ = false;
            ImGui::CloseCurrentPopup();
        }
        ImGui::EndPopup();
    }
    if (!editing_annotation_) editing_annotation_id_ = -1;
}

void NodeEditor::RenderGroups() {
    ImDrawList* draw_list = ImGui::GetWindowDrawList();
    group_right_clicked_ = false;
    int deleted_group = -1;
    const bool over_node = MouseOverNode();

    for (auto& group : groups_) {
        if (group.node_ids.empty()) continue;

        // Calculate bounding box of all nodes in the group
        float min_x = std::numeric_limits<float>::max();
        float min_y = std::numeric_limits<float>::max();
        float max_x = std::numeric_limits<float>::lowest();
        float max_y = std::numeric_limits<float>::lowest();

        bool any_valid = false;
        for (int node_id : group.node_ids) {
            auto pos_it = cached_node_positions_.find(node_id);
            if (pos_it != cached_node_positions_.end()) {
                ImVec2 pos = pos_it->second;
                // Approximate node size
                float node_w = 150.0f;
                float node_h = 100.0f;

                min_x = std::min(min_x, pos.x);
                min_y = std::min(min_y, pos.y);
                max_x = std::max(max_x, pos.x + node_w);
                max_y = std::max(max_y, pos.y + node_h);
                any_valid = true;
            }
        }

        if (!any_valid) continue;

        // Add padding
        min_x -= group.padding;
        min_y -= group.padding;
        max_x += group.padding;
        max_y += group.padding;

        // Convert to screen coordinates (grid positions scale with the zoom, as
        // the nodes and frames do)
        // The canvas origin, not the ImGui cursor: each group's name band and
        // each note move the cursor, so it is not the origin here.
        ImVec2 panning = ImNodes::EditorContextGetPanning();
        const ImVec2 origin = canvas_origin_;

        ImVec2 screen_min = ImVec2(origin.x + min_x * zoom_ + panning.x, origin.y + min_y * zoom_ + panning.y);
        ImVec2 screen_max = ImVec2(origin.x + max_x * zoom_ + panning.x, origin.y + max_y * zoom_ + panning.y);
        // A band above the padding for the group's name, so it never sits on
        // the top-left node's title
        screen_min.y -= ImGui::GetTextLineHeight() + 8.0f * zoom_;

        // Draw group background
        ImU32 fill_color = ImGui::ColorConvertFloat4ToU32(group.color);
        ImU32 border_color = ImGui::ColorConvertFloat4ToU32(
            ImVec4(group.color.x * 1.5f, group.color.y * 1.5f, group.color.z * 1.5f, 0.8f));

        draw_list->AddRectFilled(screen_min, screen_max, fill_color, 8.0f);
        draw_list->AddRect(screen_min, screen_max, border_color, 8.0f, 0, 2.0f);

        // Draw group label
        ImVec2 label_pos = ImVec2(screen_min.x + 8.0f, screen_min.y + 4.0f);
        draw_list->AddText(label_pos,
            ui::ToU32(ui::WithAlpha(ui::ReadableOn(ui::CurrentTokens(), group.color), 220.0f / 255.0f)),
            group.name.c_str());

        // The name band: double-click renames, right-click opens the group's menu.
        const float band = ImGui::GetTextLineHeight() + 8.0f;
        ImGui::SetCursorScreenPos(screen_min);
        ImGui::PushID(group.id);
        ImGui::InvisibleButton("##group_header", ImVec2(std::max(1.0f, screen_max.x - screen_min.x), band));
        if (ImGui::IsItemHovered() && !over_node) {
            ImGui::SetTooltip("%s \xC2\xB7 double-click to rename", group.name.c_str());
            if (ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) BeginRename(RenameTarget::Group, group.id, group.name);
        }
        if (ImGui::IsItemClicked(ImGuiMouseButton_Right) && !over_node) {
            group_right_clicked_ = true;
            ImGui::OpenPopup("GroupMenu");
        }
        if (BeginUnzoomedPopup("GroupMenu")) {
            if (ImGui::MenuItem(ICON_FA_PEN " Rename...")) BeginRename(RenameTarget::Group, group.id, group.name);
            if (ImGui::MenuItem(ICON_FA_OBJECT_UNGROUP " Ungroup")) deleted_group = group.id;
            ImGui::EndPopup();
        }
        ImGui::PopID();
    }
    if (deleted_group >= 0) DeleteGroup(deleted_group);
}

// ===== Canvas Frames (Visual Organization Boxes) =====

void NodeEditor::RenderFrames() {
    ImDrawList* draw_list = ImGui::GetWindowDrawList();
    const ui::Tokens& t = ui::CurrentTokens();

    // Reset frame right-click flag each frame
    frame_right_clicked_ = false;
    const bool over_node = MouseOverNode();

    const float HEADER_HEIGHT = 28.0f * zoom_;
    const float CORNER_RADIUS = 8.0f * zoom_;
    const float BORDER_WIDTH = 2.0f;
    const float RESIZE_HANDLE = 14.0f * zoom_;

    // The canvas origin, as GridAt places a dropped frame: the notes' and
    // groups' widgets drawn before the frames move the ImGui cursor.
    ImVec2 panning = ImNodes::EditorContextGetPanning();
    const ImVec2 origin = canvas_origin_;

    for (auto& frame : frames_) {
        // Convert to screen coordinates
        ImVec2 screen_min = ImVec2(
            origin.x + frame.position.x * zoom_ + panning.x,
            origin.y + frame.position.y * zoom_ + panning.y);
        ImVec2 screen_max = ImVec2(
            screen_min.x + frame.size.x * zoom_,
            screen_min.y + frame.size.y * zoom_);

        // Colors
        ImU32 header_color = ImGui::ColorConvertFloat4ToU32(
            ImVec4(frame.color.x * 0.9f, frame.color.y * 0.9f, frame.color.z * 0.9f, 0.95f));
        ImU32 body_color = ImGui::ColorConvertFloat4ToU32(
            ImVec4(frame.color.x * 0.2f, frame.color.y * 0.2f, frame.color.z * 0.2f, 0.15f));
        ImU32 border_color = ImGui::ColorConvertFloat4ToU32(
            ImVec4(frame.color.x, frame.color.y, frame.color.z, frame.is_selected ? 1.0f : 0.6f));
        ImU32 text_color = ui::ToU32(ui::WithAlpha(
            ui::ReadableOn(t, ImGui::ColorConvertU32ToFloat4(header_color)), 230.0f / 255.0f));
        ImU32 desc_color = ui::ToU32(ui::WithAlpha(t.text_dim, 180.0f / 255.0f));

        // Draw body background
        ImVec2 body_min = ImVec2(screen_min.x, screen_min.y + HEADER_HEIGHT);
        draw_list->AddRectFilled(body_min, screen_max, body_color, CORNER_RADIUS,
            ImDrawFlags_RoundCornersBottom);

        // Draw header background
        ImVec2 header_max = ImVec2(screen_max.x, screen_min.y + HEADER_HEIGHT);
        draw_list->AddRectFilled(screen_min, header_max, header_color, CORNER_RADIUS,
            ImDrawFlags_RoundCornersTop);

        // Draw border (thicker if selected)
        float border_thick = frame.is_selected ? 3.0f : BORDER_WIDTH;
        draw_list->AddRect(screen_min, screen_max, border_color, CORNER_RADIUS, 0, border_thick);

        // Draw header line
        draw_list->AddLine(
            ImVec2(screen_min.x, screen_min.y + HEADER_HEIGHT),
            ImVec2(screen_max.x, screen_min.y + HEADER_HEIGHT),
            border_color, 1.0f);

        // Draw title
        ImVec2 title_pos = ImVec2(screen_min.x + 10.0f * zoom_, screen_min.y + 6.0f * zoom_);
        draw_list->AddText(title_pos, text_color, frame.title.c_str());

        // Draw description (if present)
        if (!frame.description.empty()) {
            ImVec2 desc_pos = ImVec2(screen_min.x + 10.0f * zoom_, screen_min.y + HEADER_HEIGHT + 8.0f * zoom_);

            // Truncate if needed
            float max_width = (screen_max.x - screen_min.x) - 20.0f * zoom_;
            std::string display_desc = frame.description;
            if (ImGui::CalcTextSize(display_desc.c_str()).x > max_width) {
                while (!display_desc.empty() && ImGui::CalcTextSize((display_desc + "...").c_str()).x > max_width) {
                    display_desc.pop_back();
                }
                display_desc += "...";
            }
            draw_list->AddText(desc_pos, desc_color, display_desc.c_str());
        }

        // Draw resize handle (bottom-right corner)
        draw_list->AddTriangleFilled(
            ImVec2(screen_max.x, screen_max.y - RESIZE_HANDLE),
            ImVec2(screen_max.x - RESIZE_HANDLE, screen_max.y),
            screen_max,
            ui::ToU32(ui::WithAlpha(t.text_dim, 120.0f / 255.0f)));

        // Handle interactions - header for drag, resize corner for resize
        ImGui::SetCursorScreenPos(screen_min);
        std::string header_id = "##frame_header_" + std::to_string(frame.id);
        ImGui::InvisibleButton(header_id.c_str(), ImVec2(screen_max.x - screen_min.x, HEADER_HEIGHT));

        // A node over the frame keeps its own clicks and menu.
        bool header_hovered = ImGui::IsItemHovered() && !over_node;
        bool header_clicked = ImGui::IsItemClicked(0) && !over_node;
        bool header_right_clicked = ImGui::IsItemClicked(1) && !over_node;

        // Resize handle button
        ImVec2 resize_pos(screen_max.x - RESIZE_HANDLE, screen_max.y - RESIZE_HANDLE);
        ImGui::SetCursorScreenPos(resize_pos);
        std::string resize_id = "##frame_resize_" + std::to_string(frame.id);
        ImGui::InvisibleButton(resize_id.c_str(), ImVec2(RESIZE_HANDLE, RESIZE_HANDLE));

        bool resize_hovered = ImGui::IsItemHovered();
        bool resize_clicked = ImGui::IsItemClicked(0);

        // Change cursor on resize hover
        if (resize_hovered) {
            ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeNWSE);
        }

        // Check for right-click in body area
        ImVec2 mouse_pos = ImGui::GetMousePos();
        bool in_body = (mouse_pos.x >= screen_min.x && mouse_pos.x <= screen_max.x &&
                        mouse_pos.y > screen_min.y + HEADER_HEIGHT && mouse_pos.y <= screen_max.y);
        bool body_right_clicked = in_body && !over_node && ImGui::IsMouseClicked(1);

        // Selection
        if (header_clicked || resize_clicked) {
            for (auto& f : frames_) f.is_selected = false;
            frame.is_selected = true;
            selected_frame_id_ = frame.id;
        }

        // Start dragging (header only)
        if (header_clicked && dragging_frame_id_ == -1 && resizing_frame_id_ == -1) {
            dragging_frame_id_ = frame.id;
            frame_drag_offset_ = ImVec2(mouse_pos.x - screen_min.x, mouse_pos.y - screen_min.y);
        }

        // Start resizing (resize handle)
        if (resize_clicked && resizing_frame_id_ == -1 && dragging_frame_id_ == -1) {
            resizing_frame_id_ = frame.id;
        }

        // Double-click header to edit
        if (header_hovered && ImGui::IsMouseDoubleClicked(0)) {
            editing_frame_ = true;
            editing_frame_id_ = frame.id;
            strncpy(frame_edit_title_, frame.title.c_str(), sizeof(frame_edit_title_) - 1);
            strncpy(frame_edit_desc_, frame.description.c_str(), sizeof(frame_edit_desc_) - 1);
        }

        // Right-click menu (header or body)
        if (header_right_clicked || body_right_clicked) {
            frame_right_clicked_ = true;  // Prevent canvas context menu
            ImGui::OpenPopup(("FrameMenu_" + std::to_string(frame.id)).c_str());
        }

        if (BeginUnzoomedPopup(("FrameMenu_" + std::to_string(frame.id)).c_str())) {
            if (ImGui::MenuItem(ICON_FA_PEN " Edit Description")) {
                editing_frame_ = true;
                editing_frame_id_ = frame.id;
                strncpy(frame_edit_title_, frame.title.c_str(), sizeof(frame_edit_title_) - 1);
                strncpy(frame_edit_desc_, frame.description.c_str(), sizeof(frame_edit_desc_) - 1);
            }
            ImGui::Separator();
            if (ImGui::MenuItem(ICON_FA_COPY " Copy", "Ctrl+C")) {
                CopyFrame(frame.id);  // with the nodes inside; Ctrl+V pastes them laid out
            }
            if (ImGui::MenuItem(ICON_FA_SCISSORS " Cut", "Ctrl+X")) {
                CutFrame(frame.id);
                ImGui::EndPopup();
                break;  // List modified, exit loop
            }
            if (ImGui::MenuItem(ICON_FA_TRASH " Delete", "Del")) {
                SaveUndoState();
                DeleteFrame(frame.id);
                ImGui::EndPopup();
                break;  // List modified, exit loop
            }
            ImGui::Separator();
            if (ImGui::MenuItem(ICON_FA_OBJECT_GROUP " Group Nodes Inside")) {
                // Find all nodes inside this frame's bounds and group them
                const std::vector<int> nodes_inside = NodesInsideFrame(frame);
                if (nodes_inside.size() >= 2) {
                    // Select these nodes and create group
                    selected_node_ids_.clear();
                    for (int id : nodes_inside) {
                        selected_node_ids_.push_back(id);
                    }
                    CreateGroupFromSelection(frame.title);
                    spdlog::info("Grouped {} nodes inside frame '{}'", nodes_inside.size(), frame.title);
                } else {
                    spdlog::warn("Need at least 2 nodes inside frame to create a group");
                }
            }
            ImGui::EndPopup();
        }
    }

    // Handle dragging
    if (dragging_frame_id_ != -1) {
        if (ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
            ImVec2 mouse_pos = ImGui::GetMousePos();
            for (auto& frame : frames_) {
                if (frame.id == dragging_frame_id_) {
                    frame.position.x = (mouse_pos.x - origin.x - panning.x - frame_drag_offset_.x) / zoom_;
                    frame.position.y = (mouse_pos.y - origin.y - panning.y - frame_drag_offset_.y) / zoom_;
                    break;
                }
            }
        } else {
            dragging_frame_id_ = -1;
        }
    }

    // Handle resizing (bottom-right corner only)
    if (resizing_frame_id_ != -1) {
        if (ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
            ImVec2 mouse_pos = ImGui::GetMousePos();
            for (auto& frame : frames_) {
                if (frame.id == resizing_frame_id_) {
                    ImVec2 screen_min = ImVec2(
                        origin.x + frame.position.x * zoom_ + panning.x,
                        origin.y + frame.position.y * zoom_ + panning.y);
                    float new_w = (mouse_pos.x - screen_min.x) / zoom_;
                    float new_h = (mouse_pos.y - screen_min.y) / zoom_;
                    frame.size.x = std::max(100.0f, new_w);
                    frame.size.y = std::max(80.0f, new_h);
                    break;
                }
            }
        } else {
            resizing_frame_id_ = -1;
        }
    }

    // Frame edit popup
    if (editing_frame_) {
        ImGui::OpenPopup("Edit Frame");
        ImVec2 center = ImGui::GetMainViewport()->GetCenter();
        ImGui::SetNextWindowPos(center, ImGuiCond_Appearing, ImVec2(0.5f, 0.5f));
    }

    if (ImGui::BeginPopupModal("Edit Frame", &editing_frame_, ImGuiWindowFlags_AlwaysAutoResize)) {
        ImGui::Text("Title:");
        ImGui::SetNextItemWidth(300);
        ImGui::InputText("##frame_title", frame_edit_title_, sizeof(frame_edit_title_));

        ImGui::Text("Description:");
        ImGui::SetNextItemWidth(300);
        ImGui::InputTextMultiline("##frame_desc", frame_edit_desc_, sizeof(frame_edit_desc_),
            ImVec2(300, 80));

        ImGui::Spacing();
        if (ImGui::Button("Save", ImVec2(100, 0))) {
            SaveUndoState();
            for (auto& frame : frames_) {
                if (frame.id == editing_frame_id_) {
                    frame.title = frame_edit_title_;
                    frame.description = frame_edit_desc_;
                    break;
                }
            }
            editing_frame_ = false;
            ImGui::CloseCurrentPopup();
        }
        ImGui::SameLine();
        if (ImGui::Button("Cancel", ImVec2(100, 0))) {
            editing_frame_ = false;
            ImGui::CloseCurrentPopup();
        }
        ImGui::EndPopup();
    }
}

void NodeEditor::AddFrameAt(const ImVec2& canvas_position) {
    SaveUndoState();
    CanvasFrame frame;
    frame.id = next_frame_id_++;
    frame.title = "Frame " + std::to_string(frame.id);
    frame.position = canvas_position;
    frame.size = ImVec2(300, 200);
    frames_.push_back(frame);
    spdlog::info("Added frame {} at ({}, {})", frame.id, canvas_position.x, canvas_position.y);
}

void NodeEditor::DeleteFrame(int frame_id) {
    frames_.erase(
        std::remove_if(frames_.begin(), frames_.end(),
            [frame_id](const CanvasFrame& f) { return f.id == frame_id; }),
        frames_.end());
    if (selected_frame_id_ == frame_id) {
        selected_frame_id_ = -1;
    }
    spdlog::info("Deleted frame {}", frame_id);
}




// ========== Menu Operations Implementation ==========

void NodeEditor::AddNodeFromMenu(NodeType type, const std::string& name) {
    if (!CanAddNodeToGraph(type, name)) {
        spdlog::warn("Blocked toolbar graph add for unsupported node '{}' (type={})",
                     name, static_cast<int>(type));
        return;
    }

    // Queued (deferred to avoid modifying nodes_ during rendering); placed in
    // the free spot nearest the middle of the view when it is created.
    pending_nodes_.emplace_back(type, name, kPlaceInFreeSpot);
    spdlog::info("Menu: adding {} node", name);
}

void NodeEditor::AddDataInputFromAsset(const std::string& path) {
    PendingNode pending{NodeType::DataInput, "Data Input", kPlaceInFreeSpot};
    pending.initial_parameters["file_path"] = path;
    pending.initial_parameters["source_type"] = "file";
    pending.initial_parameters["configured"] = "false";
    pending.initial_parameters["data_loaded"] = "false";
    pending_nodes_.push_back(std::move(pending));
    spdlog::info("Asset Browser queued Data Input source {}", path);
}
void NodeEditor::AddDataInputFromCloud(const std::string& dataset_id, const std::string& dataset_name,
                                       const std::string& file_id, const std::string& file_name,
                                       uint64_t size_bytes) {
    PendingNode pending{NodeType::DataInput, file_name, kPlaceInFreeSpot};
    pending.initial_parameters["source_type"] = "cloud";
    pending.initial_parameters["cloud_dataset_id"] = dataset_id;
    pending.initial_parameters["cloud_dataset_name"] = dataset_name;
    pending.initial_parameters["cloud_file_id"] = file_id;
    pending.initial_parameters["cloud_file_name"] = file_name;
    pending.initial_parameters["cloud_size_bytes"] = std::to_string(size_bytes);
    pending.initial_parameters["configured"] = "false";
    pending.initial_parameters["data_loaded"] = "false";
    pending.open_configuration = true;
    pending_nodes_.push_back(std::move(pending));
    Show();
    spdlog::info("Cloud browser queued Data Input on CyxCloud file {} ({}) of dataset {}", file_name, file_id,
                 dataset_name);
}

void NodeEditor::AddKeptTest(const std::string& path, const std::string& name) {
    // Below the graph, at its left edge, clear of its nodes and links (an
    // empty graph: where FindEmptyPosition puts a node).
    ImVec2 position = kPlaceInFreeSpot;
    if (!cached_node_positions_.empty()) {
        float left = FLT_MAX, bottom = -FLT_MAX;
        for (const auto& [id, at] : cached_node_positions_) {
            left = std::min(left, at.x);
            bottom = std::max(bottom, at.y);
        }
        position = ImVec2(left, bottom + 200.0f);
    }
    PendingNode pending{NodeType::DataInput, name, position};
    pending.initial_parameters["file_path"] = path;
    pending.initial_parameters["source_type"] = "file";
    pending.initial_parameters["file_type"] = "parquet";
    pending.initial_parameters["configured"] = "false";
    pending.initial_parameters["data_loaded"] = "false";
    pending.then_type = NodeType::TestEvaluationNode;
    pending.then_name = "Test Evaluation";
    pending_nodes_.push_back(std::move(pending));
    spdlog::info("Keep as node: queued Data Input '{}' ({}) and a Test Evaluation node", name, path);
}

void NodeEditor::AddDataInputAndConfigure() {
    PendingNode pending{NodeType::DataInput, "Data Input", kPlaceInFreeSpot};
    pending.open_configuration = true;
    pending_nodes_.push_back(std::move(pending));
    Show();
}

void NodeEditor::DeleteSelectedNodes() {
    // Reuse existing DeleteSelected logic
    DeleteSelected();
}

void NodeEditor::DuplicateSelectedNodes() {
    // Reuse existing DuplicateSelection logic
    DuplicateSelection();
}

void NodeEditor::GroupSelectedNodes() {
    // Menu entry point: same action as Ctrl+G and the context menu.
    CreateGroupFromSelection("");
}

void NodeEditor::UngroupSelectedNodes() {
    // Menu entry point: same action as Ctrl+Shift+G and the context menu.
    UngroupSelection();
}

// ===== Graph Simulation =====

bool NodeEditor::HasSimulationNodes() const {
    for (const auto& node : nodes_) {
        if (cyxwiz::IsBuiltInSimulationRuntimeNode(node.type)) {
            return true;
        }
        // A plugin node its plugin runs in a graph simulation (ISimulationProvider).
        if (node.type == NodeType::PluginCustom &&
            cyxwiz::plugin::PluginSimulationRegistry::Instance().IsSimulationNode(node.extension_type_id)) {
            return true;
        }
    }
    return false;
}

void NodeEditor::OnRunSimulation() {
    if (simulation_session_.IsActive()) return;

    // The plugins with nodes in the graph check them and take what the run
    // needs (a physics model to step) before the first tick.
    std::string refused;
    auto lease = cyxwiz::plugin::PluginSimulationRegistry::Instance().BeginGraphRun(nodes_, refused);
    if (!lease) {
        simulation_session_.FailToStart(refused);
        return;
    }
    const auto panels = lease->Panels();
    auto plugins = lease->PluginIds();

    // Plugin nodes are evaluated by their plugin, found through ExtensionNodeRegistry.
    const bool started = simulation_session_.Start(nodes_, links_,
        [](const std::string& plugin_qualified_name,
           const cyxwiz::NodeEvalContext& ctx) -> cyxwiz::NodeEvalResult {

            // Convert to plugin types
            cyxwiz::plugin::PluginNodeEvalContext pctx;
            pctx.node_type_name = ctx.node_type_name;
            pctx.parameters = ctx.parameters;
            pctx.sim_time = ctx.sim_time;
            pctx.dt = ctx.dt;
            for (const auto& [name, val] : ctx.input_values) {
                if (std::holds_alternative<float>(val)) {
                    pctx.input_values[name] = std::get<float>(val);
                } else if (std::holds_alternative<std::vector<float>>(val)) {
                    pctx.input_values[name] = std::get<std::vector<float>>(val);
                } else if (std::holds_alternative<std::string>(val)) {
                    pctx.input_values[name] = std::get<std::string>(val);
                }
            }

            // Route to plugin via registry
            auto provider = cyxwiz::ExtensionNodeRegistry::Instance()
                                .SignalProvider(plugin_qualified_name);
            if (!provider) {
                cyxwiz::NodeEvalResult r;
                r.success = false;
                r.error_message = "No plugin provider for: " + plugin_qualified_name;
                return r;
            }

            auto presult = provider->EvaluateNode(pctx);

            // Convert back
            cyxwiz::NodeEvalResult result;
            result.success = presult.success;
            result.error_message = presult.error_message;
            for (const auto& [name, val] : presult.output_values) {
                if (std::holds_alternative<float>(val)) {
                    result.output_values[name] = std::get<float>(val);
                } else if (std::holds_alternative<std::vector<float>>(val)) {
                    result.output_values[name] = std::get<std::vector<float>>(val);
                } else if (std::holds_alternative<std::string>(val)) {
                    result.output_values[name] = std::get<std::string>(val);
                }
            }
            return result;
        },
        static_cast<float>(cyxwiz::core::EngineConfig::Instance().SimulationRateHz()), std::move(lease));
    if (!started) return;
    simulation_plugins_ = std::move(plugins);
    for (const auto& [plugin_id, panel_id] : panels) {
        cyxwiz::plugin::PluginPanelRegistry::Instance().ShowPanel(plugin_id, panel_id);
    }
    if (simulation_started_callback_) simulation_started_callback_();
}

void NodeEditor::OnStopSimulation() {
    simulation_session_.Stop();
    simulation_plugins_.clear();
}

std::vector<const MLNode*> NodeEditor::GetSignalScopes() const {
    std::vector<const MLNode*> scopes;
    for (const auto& node : nodes_)
        if (node.type == NodeType::SignalScope) scopes.push_back(&node);
    return scopes;
}

std::string NodeEditor::GetGraphStem() const {
    return current_file_path_.empty() ? std::string("Untitled")
                                      : std::filesystem::path(current_file_path_).stem().string();
}

cyxwiz::simulation::Commands NodeEditor::GetSimulationCommands() const {
    cyxwiz::simulation::CommandInputs in;
    in.simulation_graph = HasSimulationNodes();
    in.has_scopes = in.simulation_graph && !GetSignalScopes().empty();
    in.state = simulation_session_.GetState();
    in.rl_running = IsRLTrainingActive();
    return cyxwiz::simulation::BuildCommands(in);
}

void NodeEditor::RunSimulationCommand(cyxwiz::simulation::Command command) {
    using cyxwiz::simulation::Command;
    // The same checks as the buttons: a stale menu click does nothing
    const auto commands = GetSimulationCommands();
    switch (command) {
        case Command::Run:
            if (!commands.run.enabled) return;
            if (simulation_session_.GetState() == cyxwiz::SimulationState::Paused) simulation_session_.Resume();
            else OnRunSimulation();
            break;
        case Command::Pause:
            if (commands.pause.enabled) simulation_session_.Pause();
            break;
        case Command::Step:
            if (commands.step.enabled) simulation_session_.Step();
            break;
        case Command::Stop:
            if (commands.stop.enabled) OnStopSimulation();
            break;
        case Command::Clear:
            if (commands.clear.enabled) simulation_session_.ClearScopes();
            break;
    }
}

// ===== RL Training (TOFIX195 S4.3) =====

bool NodeEditor::StartRLTraining(std::shared_ptr<const cyxwiz::RLTrainingConfiguration> config, std::string& error) {
    if (!config) {
        error = "The graph is not a compiled RL graph.";
        return false;
    }
    if (!rl_run_) rl_run_ = std::make_unique<cyxwiz::rl::RLTrainingRun>();
    const auto& c = *config;
    const bool sac = c.algorithm == cyxwiz::RLAlgorithm::SAC;
    const std::string learner = cyxwiz::RLAlgorithmName(c.algorithm);
    if (!rl_run_->Start(config, GetGraphJson(), error)) return false;
    training_flow_->StartRLRun();
    rl_run_reported_ = false;
    rl_policy_from_run_ = false;
    rl_status_ = learner + " starting";
    rl_device_suffix_.clear();
    rl_device_tooltip_.clear();
    rl_device_shown_ = false;
    rl_run_device_ = {};
    rl_compute_path_.clear();
    rl_missing_provider_.clear();

    if (!rl_dashboard_) rl_dashboard_ = std::make_shared<cyxwiz::TrainingDashboardPanel>();
    cyxwiz::TrainingDashboardPanel::RunInfo info;
    info.learner = learner;
    info.environment = c.environment.id;
    info.copies = c.copies;
    info.continuous = !c.environment.discrete_actions;
    if (c.algorithm == cyxwiz::RLAlgorithm::DQN) {
        const auto& d = c.dqn;
        info.off_policy = true;
        info.dqn = true;
        info.total_timesteps = static_cast<long long>(d.total_timesteps);
        info.target_return = d.target_return;
        info.learning_starts = static_cast<long long>(d.learning_starts);
        info.report_every = static_cast<int>(d.report_every);
        info.updates_per_step = static_cast<double>(d.gradient_steps) /
                                (static_cast<double>(d.train_freq) * static_cast<double>(std::max(1, c.copies)));
        info.exploration_initial_eps = d.exploration_initial_eps;
        info.exploration_final_eps = d.exploration_final_eps;
        info.exploration_fraction = d.exploration_fraction;
    } else if (c.algorithm == cyxwiz::RLAlgorithm::TD3) {
        const auto& t = c.td3;
        info.off_policy = true;
        info.td3 = true;
        info.total_timesteps = static_cast<long long>(t.total_timesteps);
        info.target_return = t.target_return;
        info.learning_starts = static_cast<long long>(t.learning_starts);
        info.report_every = static_cast<int>(t.report_every);
        info.updates_per_step = static_cast<double>(t.gradient_steps) /
                                (static_cast<double>(t.train_freq) * static_cast<double>(std::max(1, c.copies)));
        info.action_noise = t.action_noise;
        info.action_noise_std = t.action_noise_std;
        info.target_policy_noise = t.target_policy_noise;
        info.target_noise_clip = t.target_noise_clip;
        info.policy_delay = t.policy_delay;
    } else if (sac) {
        info.off_policy = true;
        info.total_timesteps = static_cast<long long>(c.sac.total_timesteps);
        info.target_return = c.sac.target_return;
        info.learning_starts = static_cast<long long>(c.sac.learning_starts);
        info.report_every = static_cast<int>(c.sac.report_every);
        // gradient_steps every train_freq steps of all the copies
        info.updates_per_step = static_cast<double>(c.sac.gradient_steps) /
                                (static_cast<double>(c.sac.train_freq) * static_cast<double>(std::max(1, c.copies)));
        info.ent_coef_auto = c.sac.ent_coef_auto;
        info.ent_coef_start = c.sac.ent_coef;
        info.target_entropy = c.sac.target_entropy;
    } else {
        info.total_timesteps = static_cast<long long>(c.ppo.total_timesteps);
        info.target_return = c.ppo.target_return;
    }
    // The SB3 reference of the same settings, layers and copies, on the
    // environment as recorded (its defaults: a run with grounds, pushes or throws has none)
    info.reference = cyxwiz::rl::FindRLReference(c);
    auto* run = rl_run_.get();
    cyxwiz::TrainingDashboardPanel::RunControls controls;
    controls.pause = [run]() { run->Pause(); };
    controls.resume = [run]() { run->Resume(); };
    controls.stop = [run]() { run->Stop(); };
    controls.paused = [run]() { return run->Paused(); };
    controls.waiting = [run]() { return !run->Waiting().empty(); };
    // Only a policy this run trained: one kept from an earlier run or a file is not offered as its own
    controls.has_policy = [this]() { return rl_policy_ != nullptr && rl_policy_file_.empty() && rl_policy_from_run_; };
    controls.play = [this]() {
        std::string why;
        if (!PlayRLPolicy(why)) spdlog::error("Play policy: {}", why);
    };
    controls.save = [this]() {
        std::string why;
        if (!SaveRLPolicy(why) && !why.empty()) spdlog::error("Save policy: {}", why);
    };
    // Watch progress (TOFIX212 P5): PollRLTraining applies the choice every frame
    if (!rl_watch_) rl_watch_ = std::make_unique<cyxwiz::rl::TrainingWatch>();
    const std::string environment_key = c.environment_key;
    const std::string view_title = cyxwiz::PolicyPlaybackPanel::ViewTitle(environment_key);
    controls.watch = [this, has_view = !view_title.empty()](int watch, int every_updates) {
        rl_watch_mode_ = has_view ? watch : 0;
        rl_watch_every_ = every_updates;
    };
    controls.watch_now = [this]() { rl_watch_->TakeNow(); };
    const bool by_steps = cyxwiz::IsOffPolicy(c.algorithm);  // SAC, TD3 and DQN report by steps
    controls.watch_view = [this, view_title, by_steps]() {
        cyxwiz::TrainingDashboardPanel::RunControls::WatchView view;
        if (view_title.empty()) {
            view.unavailable = "This environment has no view to watch it in.";
            return view;
        }
        view.view_label = "Show the " + view_title;
        const auto s = rl_watch_->Get();
        view.preview_of = cyxwiz::rl_playback::PreviewOf(s.networks_update, s.networks_steps, by_steps);
        view.episodes = cyxwiz::rl_playback::PreviewEpisodes(s.episodes, s.has_last_return, s.last_return,
                                                             s.last_return_update, s.last_return_steps, by_steps);
        view.message = s.message;
        return view;
    };
    controls.show_view = [environment_key]() { cyxwiz::PolicyPlaybackPanel::ShowView(environment_key); };
    controls.show_term = [this](const cyxwiz::rl::FailedTerm& failed) {
        int index = 0;
        cyxwiz::rl::TaskTerm term;
        const int node = cyxwiz::rl_graph::FindGraphTerm(nodes_, links_, failed.group, failed.name, index, term);
        if (node < 0) return;  // renamed or removed since
        SelectTaskTerm(node, index);
        FocusNode(node);
    };
    controls.view_code = [this](const cyxwiz::rl::FailedTerm& failed) {
        int index = 0;
        cyxwiz::rl::TaskTerm term;
        cyxwiz::rl::EngineTermKind kind;
        if (cyxwiz::rl_graph::FindGraphTerm(nodes_, links_, failed.group, failed.name, index, term) < 0 ||
            !cyxwiz::rl::EngineTermRegistry::Instance().Find(term.kind, kind))
            return;
        if (const auto* bundle = cyxwiz::python_ui::FindBundle(kind.provider)) cyxwiz::python_ui::OpenCode(*bundle);
    };
    {
        const auto& prefs = cyxwiz::core::EngineConfig::Instance();
        rl_watch_mode_ = view_title.empty() ? 0 : prefs.WatchTrainingMode();
        rl_watch_every_ = prefs.WatchTrainingEvery();
    }
    rl_dashboard_->BeginRun(std::move(info), std::move(controls));
    spdlog::info("Train: {} on {} x {} started", learner, c.environment.id, c.copies);
    return true;
}

bool NodeEditor::IsRLTrainingActive() const { return rl_run_ && rl_run_->Active(); }

void NodeEditor::ShowRLDashboard() {
    if (!rl_dashboard_) rl_dashboard_ = std::make_shared<cyxwiz::TrainingDashboardPanel>();
    rl_dashboard_->SetVisible(true);
}

void NodeEditor::StopRLTraining() {
    if (rl_run_) rl_run_->Stop();
}

// The run's updates onto the dashboard, and its end
void NodeEditor::PollRLTraining() {
    if (!rl_run_ || !rl_dashboard_) return;
    const auto* config = rl_run_->Config();
    const std::string learner = config ? cyxwiz::RLAlgorithmName(config->algorithm) : "PPO";
    // The dashboard's note on how the networks compute: a missing provider,
    // or the small-network advice (the learner's two networks' widths)
    const auto note = [&]() {
        const auto [first, second] = cyxwiz::RLNetworkUnits(*config);
        return cyxwiz::rl_device::DashboardNote(rl_run_device_, first, second, rl_compute_path_,
                                                rl_missing_provider_);
    };
    // Another training run holds the GPU: the run waits and says so (TOFIX206 3.2 E)
    if (!rl_device_shown_) {
        const std::string waiting = rl_run_->Waiting();
        training_flow_->TakeRLWaiting(!waiting.empty());
        if (!waiting.empty() && rl_device_tooltip_ != waiting) {
            rl_status_ = learner + " waiting for the GPU";
            rl_device_tooltip_ = waiting;
            rl_dashboard_->SetRunWaiting(waiting);
        }
    }
    // The device the run trains on, once its preflight is done (TOFIX206)
    if (!rl_device_shown_ && config) {
        const auto context = rl_run_->Device();
        if (context.valid) {
            rl_device_shown_ = true;
            cyxwiz::rl_device::RunDevice device;
            device.valid = true;
            device.requested_backend = context.requested_backend;
            device.requested_device_id = context.requested_device_id;
            device.effective_backend = context.effective_backend;
            device.effective_device_id = context.effective_device_id;
            device.device_name = context.device_name;
            device.policy = context.ExecutionPolicyName();
            device.fallback = context.selection_fallback_applied;
            device.error = context.error;
            rl_run_device_ = device;
            rl_dashboard_->SetRunDevice(device, note());
            // Where a SAC or TD3 run's replay buffer lives (ArrayFire's CPU backend: the computer's memory)
            rl_dashboard_->SetRunMemoryPlace(cyxwiz::rl_device::BackendWord(device.effective_backend) == "CPU"
                                                 ? "the computer's memory"
                                                 : "the GPU");
            rl_device_suffix_ = cyxwiz::rl_device::ToolbarSuffix(device);
            rl_device_tooltip_ = cyxwiz::rl_device::DeviceRoute(device);
            if (rl_status_ == learner + " starting" || rl_status_ == learner + " waiting for the GPU")
                rl_status_ = learner + " starting" + rl_device_suffix_;
        }
    }
    // How the run computes, once known (or changed by a fallback): the note follows it
    const auto follow_path = [&](const std::string& path, const std::string& missing_provider) {
        if (path.empty() || path == rl_compute_path_) return;
        rl_compute_path_ = path;
        rl_missing_provider_ = missing_provider;
        rl_dashboard_->SetRunComputePath(path);
        if (rl_run_device_.valid && config) rl_dashboard_->SetRunNote(note());
    };
    // The run's record against its expected path follows its updates
    const auto follow_record = [&]() {
        rl_dashboard_->SetRunComputeRecord(cyxwiz::ComputePathRecordLine(rl_run_->ComputeRecord()));
    };
    for (const auto& m : rl_run_->TakeUpdates()) {
        rl_dashboard_->AddPpoUpdate(m);
        training_flow_->TakeRLReport(true, m.mean_episode_return);  // each update learns
        follow_path(m.compute_path, m.missing_provider);
        follow_record();
        rl_status_ = "PPO update " + std::to_string(m.update) + " \xC2\xB7 " +
                     cyxwiz::plot::Thousands(static_cast<long long>(m.timesteps)) + " steps" + rl_device_suffix_;
    }
    for (const auto& m : rl_run_->TakeOffPolicyReports()) {
        rl_dashboard_->AddOffPolicyReport(m);
        training_flow_->TakeRLReport(m.updates > 0, m.mean_episode_return);  // learns from its first gradient step
        follow_path(m.compute_path, m.missing_provider);
        follow_record();
        rl_status_ = learner + " " + cyxwiz::plot::Thousands(static_cast<long long>(m.timesteps)) + " steps" +
                     rl_device_suffix_;
    }
    // Watch progress: the preview starts once the run has copied its networks, and stops with the run
    if (rl_watch_)
        rl_watch_->Update(rl_run_.get(), static_cast<cyxwiz::rl::RLTrainingRun::Watch>(rl_watch_mode_), rl_watch_every_);
    if (rl_run_->Active()) cyxwiz::plugin::EnginePluginContext::KeepFullFrameRate();  // the dashboard moves
    if (rl_run_reported_ || rl_run_->Active()) return;
    const auto state = rl_run_->GetState();
    // A run that ended before it had a device (stopped while it waited for the GPU) no longer waits
    if (!rl_device_shown_) rl_device_tooltip_.clear();
    follow_record();  // the run's final record
    using RunState = cyxwiz::rl::RLTrainingRun::State;
    rl_dashboard_->EndRun(state == RunState::Failed    ? cyxwiz::rl_dashboard::End::Failed
                          : state == RunState::Stopped ? cyxwiz::rl_dashboard::End::Stopped
                                                       : cyxwiz::rl_dashboard::End::Finished,
                          rl_run_->Message());
    rl_run_reported_ = true;
    // The run's policy replaces the one kept (TOFIX195 S5)
    if (auto trained = rl_run_->Trained()) {
        rl_policy_ = std::move(trained);
        rl_policy_from_run_ = true;
        rl_policy_file_.clear();
        rl_policy_message_.clear();
        if (cyxwiz::core::EngineConfig::Instance().PlayPolicyAfterTraining()) {
            std::string why;
            if (!PlayRLPolicy(why)) spdlog::error("Play policy: {}", why);
        }
    }
}

std::string NodeEditor::RLPolicyLine() const {
    return cyxwiz::rl_playback::PolicyLine(rl_policy_ != nullptr, rl_policy_file_, rl_policy_ ? rl_policy_->steps : 0,
                                           rl_policy_ ? rl_policy_->mean_return : 0.0f);
}

bool* NodeEditor::GetPolicyPlaybackVisiblePtr() { return rl_playback_->VisiblePtr(); }

bool NodeEditor::PlayRLPolicy(std::string& error) {
    if (!rl_policy_) {
        error = "There is no trained policy yet: Train the RL graph, or load a saved policy.";
        return false;
    }
    if (!rl_playback_->Play(rl_policy_, rl_policy_file_, error)) return false;
    spdlog::info("Policy playback: {} started", rl_policy_->config.environment.id);
    return true;
}

bool NodeEditor::SaveRLPolicy(std::string& error) {
    error.clear();
    if (!rl_policy_) {
        error = "There is no trained policy to save.";
        rl_policy_message_ = error;
        return false;
    }
    const std::string suggested = cyxwiz::model_export::DefaultPath(cyxwiz::ProjectManager::Instance().GetProjectRoot(),
                                                                    current_file_path_, cyxwiz::ModelFormat::CyxModel);
    const auto path = cyxwiz::FileDialogs::SaveFile("Save policy", {{"CyxWiz Models", "cyxmodel"}},
                                                    suggested.empty() ? nullptr : suggested.c_str(),
                                                    "policy.cyxmodel");
    if (!path) return false;  // cancelled
    if (!cyxwiz::rl::SaveTrainedPolicy(*rl_policy_, *path, error)) {
        rl_policy_message_ = error;
        return false;
    }
    rl_policy_message_ = "Saved to " + *path;
    spdlog::info("Saved the {} policy to {}", cyxwiz::RLAlgorithmName(rl_policy_->config.algorithm), *path);
    return true;
}

bool NodeEditor::LoadRLPolicy(const std::string& path, std::string& error) {
    auto loaded = cyxwiz::rl::LoadTrainedPolicy(path, error);
    if (!loaded) {
        rl_policy_message_ = error;
        return false;
    }
    KeepLoadedRLPolicy(std::move(loaded), path);
    return true;
}

void NodeEditor::KeepLoadedRLPolicy(std::unique_ptr<cyxwiz::rl::TrainedPolicy> policy, const std::string& path) {
    rl_policy_ = std::shared_ptr<cyxwiz::rl::TrainedPolicy>(std::move(policy));
    rl_policy_file_ = std::filesystem::path(path).filename().string();
    rl_policy_message_ = "Loaded " + rl_policy_file_;
    spdlog::info("Loaded the {} policy {} ({})", cyxwiz::RLAlgorithmName(rl_policy_->config.algorithm), path,
                 rl_policy_->config.environment.id);
}

bool NodeEditor::ChooseRLPolicyForGraph(std::string& error) {
    error.clear();
    const auto path = cyxwiz::FileDialogs::OpenFile("Load policy", {{"CyxWiz Models", "cyxmodel"}});
    if (!path) return false;  // cancelled
    auto loaded = cyxwiz::rl::LoadTrainedPolicy(*path, error);
    if (!loaded) {
        rl_policy_message_ = error;
        return false;
    }
    // It must fit the open graph (its environment and layers)
    cyxwiz::GraphCompiler compiler;
    const auto compiled = compiler.Compile(nodes_, links_, true);
    if (!compiled.rl) {
        error = "The open graph does not compile, so the policy cannot be checked against it: " + compiled.error_message;
        rl_policy_message_ = error;
        return false;
    }
    error = cyxwiz::rl::PolicyMismatch(*loaded, *compiled.rl);
    if (!error.empty()) {
        rl_policy_message_ = error;
        return false;
    }
    KeepLoadedRLPolicy(std::move(loaded), *path);
    return true;
}

// Unified Canvas Phase 4.2: Execute data pipeline using DuckDB/Arrow
bool NodeEditor::ExecuteDataPipeline() {
    spdlog::info("Executing data transformation pipeline...");

    if (nodes_.empty()) {
        spdlog::warn("No nodes in graph - cannot execute pipeline");
        return false;
    }

    if (cyxwiz::IsPipelineExecutionTaskActive(pipeline_task_id_)) {
        spdlog::warn("Data transformation pipeline is already running (task ID: {})",
                     pipeline_task_id_);
        return false;
    }

    nlohmann::json pipeline_json;
    std::string error;
    if (!BuildDataPipelineJson(pipeline_json, &recipe_step_ids_, error)) {
        spdlog::error("Pipeline not started: {}", error);
        if (!subgraphs_.empty()) ShowPipelineNotice("The pipeline was not started.\n\n" + error);
        return false;
    }
    return SubmitDataPipelineJson(std::move(pipeline_json));
}

std::optional<std::string> NodeEditor::CurrentRunResult(int node_id) {
    if (!pipeline_executor_ || pipeline_executor_->IsExecuting()) return std::nullopt;
    nlohmann::json pipeline_json;
    std::map<int, std::vector<int>> recipe_steps;  // the editor's own map stays as the last run left it
    std::string error;
    if (!BuildDataPipelineJson(pipeline_json, &recipe_steps, error)) return std::nullopt;
    return pipeline_executor_->CurrentNodeResult(pipeline_json.dump(), node_id);
}

std::vector<std::string> NodeEditor::InputColumns(int node_id) const {
    const MLNode* node = FindNodeById(node_id);
    if (!node || node->inputs.empty()) return {};
    const MLNode* feeder = nullptr;
    for (const auto& link : links_)
        if (link.to_node == node_id && link.to_pin == node->inputs.front().id) feeder = FindNodeById(link.from_node);
    if (!feeder) return {};
    std::string dataset;
    if (feeder->type == NodeType::DataInput) {
        const auto name = feeder->parameters.find("dataset_name");
        if (name != feeder->parameters.end()) dataset = name->second;
    } else if (const auto result = LastRunResult(feeder->id)) {
        dataset = *result;
    }
    std::shared_ptr<arrow::Schema> schema;
    auto& registry = cyxwiz::DataRegistry::Instance();
    if (const auto memory = registry.GetArrowDataset(dataset)) schema = memory->GetSchema();
    else if (const auto disk = registry.GetParquetBackedDataset(dataset)) schema = disk->GetSchema();
    std::vector<std::string> columns;
    if (schema)
        for (const auto& field : schema->fields()) columns.push_back(field->name());
    return columns;
}

std::optional<std::string> NodeEditor::LastRunResult(int node_id) const {
    if (!pipeline_executor_ || pipeline_executor_->IsExecuting()) return std::nullopt;
    const auto& results = pipeline_executor_->NodeResults();
    const auto it = results.find(node_id);
    if (it == results.end() || it->second.empty()) return std::nullopt;
    auto& registry = cyxwiz::DataRegistry::Instance();
    if (!registry.GetArrowDataset(it->second) && !registry.GetParquetBackedDataset(it->second) &&
        !registry.IsSparseFeatureDataset(it->second))
        return std::nullopt;
    return it->second;
}

bool NodeEditor::ExecuteDataPipelineThrough(const std::vector<int>& node_ids, bool with_checks, bool include_step) {
    if (cyxwiz::IsPipelineExecutionTaskActive(pipeline_task_id_)) {
        spdlog::warn("Data transformation pipeline is already running (task ID: {})",
                     pipeline_task_id_);
        return false;
    }
    nlohmann::json pipeline_json;
    std::string error;
    if (!BuildDataPipelineJson(pipeline_json, &recipe_step_ids_, error)) {
        spdlog::error("Step not run: {}", error);
        ShowPipelineNotice("The step was not run.\n\n" + error);
        return false;
    }
    // Keep the step, everything upstream of it and, when asked, the Row
    // Count Checks chained right after it.
    std::map<int, std::vector<int>> upstream;
    std::map<int, std::vector<int>> downstream;
    for (const auto& link : pipeline_json.at("links")) {
        const int from = link.at("start_node").get<int>();
        const int to = link.at("end_node").get<int>();
        upstream[to].push_back(from);
        downstream[from].push_back(to);
    }
    std::map<int, std::string> types;
    for (const auto& node : pipeline_json.at("nodes")) {
        types[node.at("id").get<int>()] = node.at("type").get<std::string>();
    }
    if (node_ids.empty()) return false;
    for (int node_id : node_ids) {
        if (!types.count(node_id)) {
            ShowPipelineNotice("The step was not run.\n\nIt is not part of the data pipeline.");
            return false;
        }
    }
    std::set<int> keep;
    std::vector<int> pending = node_ids;
    while (!pending.empty()) {
        const int id = pending.back();
        pending.pop_back();
        if (!keep.insert(id).second) continue;
        for (int from : upstream[id]) pending.push_back(from);
    }
    if (!include_step) {
        for (int node_id : node_ids) keep.erase(node_id);
        if (keep.empty()) {
            ShowPipelineNotice("Nothing runs before this step.");
            return false;
        }
    }
    // A training graph's supplied Validation / Test inputs run with its
    // training input: their rows join it (TOFIX178 S0-g4).
    if (const auto split = pipeline_json.find("training_split"); split != pipeline_json.end()) {
        const auto policy = cyxwiz::TrainingSplitPolicyFromJson(pipeline_json);
        if (policy && policy->Supplies() && keep.count(policy->training_input)) {
            if (policy->validation_input >= 0) keep.insert(policy->validation_input);
            if (policy->test_input >= 0) keep.insert(policy->test_input);
        }
    }
    if (with_checks && include_step) {
        const auto is_check = [&](int id) {
            const auto found = types.find(id);
            return found != types.end() && found->second == "RowCountCheck";
        };
        std::vector<int> checks;
        for (int id : node_ids) {
            if (!cyxwiz::CollectRowCountChecks(id, downstream, is_check, checks)) {
                ShowPipelineNotice("The step was not run.\n\nRemove the loop in the Row Count Checks.");
                return false;
            }
            keep.insert(checks.begin(), checks.end());
        }
    }
    nlohmann::json nodes = nlohmann::json::array();
    for (auto& node : pipeline_json.at("nodes")) {
        if (keep.count(node.at("id").get<int>())) nodes.push_back(std::move(node));
    }
    nlohmann::json links = nlohmann::json::array();
    for (auto& link : pipeline_json.at("links")) {
        if (keep.count(link.at("start_node").get<int>()) && keep.count(link.at("end_node").get<int>())) {
            links.push_back(std::move(link));
        }
    }
    pipeline_json["nodes"] = std::move(nodes);
    pipeline_json["links"] = std::move(links);
    spdlog::info("Running {} ({} of the graph's steps{})",
                 node_ids.size() == 1 ? "step " + std::to_string(node_ids.front())
                                      : std::to_string(node_ids.size()) + " steps",
                 keep.size(), with_checks ? ", with their checks" : "");
    return SubmitDataPipelineJson(std::move(pipeline_json), &keep);
}

bool NodeEditor::BuildDataPipelineJson(nlohmann::json& pipeline_json,
                                       std::map<int, std::vector<int>>* recipe_steps,
                                       std::string& error) const {
    // Convert node graph to JSON for PipelineExecutor
    pipeline_json = nlohmann::json::object();
    pipeline_json["graph"] = current_file_path_;  // named in the lineage exports write
    pipeline_json["nodes"] = nlohmann::json::array();
    if (recipe_steps) recipe_steps->clear();

    if (!subgraphs_.empty()) {
        // Preparation Recipes run as their steps: lower the same saved-document
        // form that Save writes, so a reopened graph runs exactly like this one.
        nlohmann::json lowered;
        try {
            nlohmann::json document;
            gui::detail::WriteEditorGraphContent(document, nodes_, links_, subgraphs_, {});
            lowered = cyxwiz::LowerPreparationRecipes(document);
        } catch (const std::exception& e) {
            error = e.what();
            return false;
        }
        // Each step's recipe by name (the lineage an export writes names it).
        std::map<int, std::string> recipe_of_step;
        for (const auto& [step_id, recipe_id] : lowered.at("recipe_steps").items()) {
            if (recipe_steps) (*recipe_steps)[recipe_id.get<int>()].push_back(std::stoi(step_id));
            if (const MLNode* recipe = FindNodeById(recipe_id.get<int>())) recipe_of_step[std::stoi(step_id)] = recipe->name;
        }
        for (auto& node : lowered.at("nodes")) {
            nlohmann::json node_json;
            node_json["id"] = node.at("id");
            node_json["type"] = GetNodeTypeName(static_cast<NodeType>(node.at("type").get<int>()));
            node_json["name"] = std::move(node.at("name"));
            node_json["parameters"] = std::move(node.at("parameters"));
            if (const auto it = recipe_of_step.find(node.at("id").get<int>()); it != recipe_of_step.end()) node_json["recipe"] = it->second;
            pipeline_json["nodes"].push_back(std::move(node_json));
        }
        pipeline_json["links"] = nlohmann::json::array();
        for (const auto& link : lowered.at("links")) {
            pipeline_json["links"].push_back({
                {"start_node", link.at("from_node")},
                {"end_node", link.at("to_node")},
                {"start_pin_index", link.value("from_pin_index", 0)},
                {"end_pin_index", link.value("to_pin_index", 0)}});
        }
        if (const auto policy = cyxwiz::TrainingSplitPolicyOf(nodes_, links_))
            pipeline_json["training_split"] = cyxwiz::TrainingSplitPolicyJson(*policy);
        return true;
    }

    return cyxwiz::PipelineJsonFromGraph(nodes_, links_, pipeline_json, error);
}

std::vector<NodeEditor::DataLink> NodeEditor::GetDataPipelineLinks(std::string* error) const {
    std::vector<DataLink> links;
    nlohmann::json pipeline_json;
    std::string why;
    if (error) error->clear();
    if (subgraphs_.empty()) {
        links.reserve(links_.size());
        const auto append = [&](const MLNode& from, const MLNode& to, int, int input) {
            links.push_back({from.id, to.id, input});
        };
        if (!cyxwiz::training_input::NodeIndex(nodes_).VisitLinks(links_, append, why)) {
            if (error) *error = why;
            return {};
        }
        return links;
    }
    if (!BuildDataPipelineJson(pipeline_json, nullptr, why)) {
        if (error) *error = why;
        return links;
    }
    for (const auto& link : pipeline_json.at("links"))
        links.push_back({link.at("start_node").get<int>(), link.at("end_node").get<int>(), link.value("end_pin_index", 0)});
    return links;
}

NodeEditor::DataStepContext NodeEditor::GetDataStepContext(int node_id) const {
    DataStepContext context;
    if (subgraphs_.empty()) {
        // A plain canvas already has typed nodes. Read pins directly instead
        // of serializing the whole graph for a single inspector or preview.
        const cyxwiz::training_input::NodeIndex index(nodes_);
        std::map<int, std::vector<int>> downstream;
        const auto neighbour = [](const MLNode& node, int pin) {
            return DataStepNeighbour{node.id, pin, node.name, cyxwiz::PipelineTypeName(node.type), node.parameters};
        };
        const auto collect = [&](const MLNode& from, const MLNode& to, int, int input) {
            downstream[from.id].push_back(to.id);
            if (to.id == node_id) context.inputs.push_back(neighbour(from, input));
        };
        if (!index.VisitLinks(links_, collect, context.error)) {
            context.inputs.clear();
            return context;
        }
        std::sort(context.inputs.begin(), context.inputs.end(),
                  [](const DataStepNeighbour& a, const DataStepNeighbour& b) { return a.pin < b.pin; });
        std::vector<int> checks;
        const auto is_check = [&](int id) { return index.Find(id)->type == NodeType::RowCountCheck; };
        if (!cyxwiz::CollectRowCountChecks(node_id, downstream, is_check, checks)) {
            context.error = "Remove the loop in the Row Count Checks.";
            return context;
        }
        for (int id : checks) context.checks.push_back(neighbour(*index.Find(id), 0));
        return context;
    }
    nlohmann::json pipeline_json;
    std::map<int, std::vector<int>> recipe_steps;
    if (!BuildDataPipelineJson(pipeline_json, &recipe_steps, context.error)) return context;
    for (const auto& [recipe_id, steps] : recipe_steps) {
        if (std::find(steps.begin(), steps.end(), node_id) == steps.end()) continue;
        const MLNode* recipe = FindNodeById(recipe_id);
        context.recipe_name = recipe ? recipe->name : std::string("#") + std::to_string(recipe_id);
        context.recipe_steps = static_cast<int>(steps.size());
    }
    std::map<int, const nlohmann::json*> by_id;
    for (const auto& node : pipeline_json.at("nodes")) by_id[node.at("id").get<int>()] = &node;
    const auto neighbour = [&](int id, int pin) {
        DataStepNeighbour out;
        out.id = id;
        out.pin = pin;
        const auto it = by_id.find(id);
        if (it == by_id.end()) return out;
        out.name = it->second->value("name", std::string());
        out.type = it->second->value("type", std::string());
        for (const auto& [key, value] : it->second->at("parameters").items()) {
            if (value.is_string()) out.parameters[key] = value.get<std::string>();
        }
        return out;
    };
    std::map<int, std::vector<int>> downstream;
    for (const auto& link : pipeline_json.at("links")) {
        const int from = link.at("start_node").get<int>();
        const int to = link.at("end_node").get<int>();
        downstream[from].push_back(to);
        if (to == node_id) context.inputs.push_back(neighbour(from, link.value("end_pin_index", 0)));
    }
    std::sort(context.inputs.begin(), context.inputs.end(),
              [](const DataStepNeighbour& a, const DataStepNeighbour& b) { return a.pin < b.pin; });
    const auto is_check = [&](int id) {
        const auto it = by_id.find(id);
        return it != by_id.end() && it->second->value("type", std::string()) == "RowCountCheck";
    };
    std::vector<int> checks;
    if (!cyxwiz::CollectRowCountChecks(node_id, downstream, is_check, checks)) {
        context.error = "Remove the loop in the Row Count Checks.";
        return context;
    }
    for (int id : checks) context.checks.push_back(neighbour(id, 0));
    return context;
}

bool NodeEditor::NodeRunOutOfDate(int node_id) const {
    const auto it = run_settings_hash_.find(node_id);
    return it != run_settings_hash_.end() && it->second != cyxwiz::NodeRunSettingsHash(nodes_, links_, node_id);
}

bool NodeEditor::SubmitDataPipelineJson(nlohmann::json pipeline_json, const std::set<int>* only) {
    // Snapshot the graph on the UI thread, then execute through the shared
    // task system. The worker owns its PipelineExecutor, so it never reads
    // mutable editor state and remains safe if the editor closes mid-run.
    //
    // Each node in this run reads "not run" until the run gets to it. The
    // executor is kept between runs (lazy evaluation, TOFIX154): it reuses an
    // unchanged node's result, and drops the earlier result of each node it
    // runs again, so a node the run fails at leaves nothing stale.
    ApplyPendingRunRelease();
    // A run of part of the graph replaces files only the rest may name.
    KeepNamedStateFiles();
    // A training graph's data steps run; its Data Split, Data Loader, model,
    // loss and optimizer belong to training (the executor refused the whole
    // graph: "Node 'Split' has unsupported node type 'Unknown'").
    {
        std::set<int> training_only;
        nlohmann::json kept_nodes = nlohmann::json::array();
        for (auto& node : pipeline_json.at("nodes")) {
            const MLNode* editor_node = FindNodeById(node.at("id").get<int>());
            if (editor_node && cyxwiz::IsTrainingOnlyNode(editor_node->type)) {
                training_only.insert(editor_node->id);
                continue;
            }
            kept_nodes.push_back(std::move(node));
        }
        pipeline_json["nodes"] = std::move(kept_nodes);
        if (!training_only.empty()) {
            nlohmann::json kept_links = nlohmann::json::array();
            for (auto& link : pipeline_json.at("links")) {
                if (training_only.count(link.at("start_node").get<int>()) ||
                    training_only.count(link.at("end_node").get<int>()))
                    continue;
                kept_links.push_back(std::move(link));
            }
            pipeline_json["links"] = std::move(kept_links);
            spdlog::info("Pipeline: the data steps run; {} training node(s) are left to training", training_only.size());
        }
    }
    std::vector<int> submitted;
    submitted.reserve(pipeline_json.at("nodes").size());
    for (const auto& node : pipeline_json.at("nodes")) {
        const int id = node.at("id").get<int>();
        node_run_facts_.erase(id);
        submitted.push_back(id);
    }
    cyxwiz::SnapshotNodeRunSettings(nodes_, links_, submitted, run_settings_hash_);
    std::string pipeline_str = pipeline_json.dump();
    spdlog::debug("Pipeline JSON: {}", pipeline_str);
    if (pipeline_executor_ && pipeline_executor_->IsExecuting()) retired_executors_.push_back(pipeline_executor_);
    auto executor = pipeline_executor_ && !pipeline_executor_->IsExecuting()
        ? pipeline_executor_
        : std::make_shared<cyxwiz::PipelineExecutor>();
    executor->SetArtifactRoot(
        cyxwiz::ProjectManager::Instance().GetArtifactsPath());
    executor->SetExportRoot(
        cyxwiz::ProjectManager::Instance().GetExportsPath());
    executor->SetIngestionCacheRoot(
        cyxwiz::ProjectManager::Instance().GetIngestionCachePath());
    executor->SetProjectRoot(
        cyxwiz::ProjectManager::Instance().GetProjectRoot());
    auto submission = cyxwiz::SubmitPipelineExecutionTask(
        "Execute Data Pipeline", std::move(pipeline_str),
        std::move(executor), task_owner_token_);
    pipeline_task_id_ = submission.task_id;
    pipeline_execution_tracker_ = std::move(submission.tracker);
    pipeline_executor_ = std::move(submission.executor);
    pipeline_facts_final_ = false;
    figures_read_ = 0;
    figures_node_ = -1;
    figures_node_name_.clear();
    figures_ended_ = false;
    pipeline_execution_active_ = pipeline_task_id_ != 0;
    ClearExecutionStates();
    if (pipeline_execution_active_) {
        for (const auto& node : nodes_) {
            // A partial run (Run step) leaves the steps it does not run idle.
            if (only && !only->count(node.id)) continue;
            SetNodeExecutionState(node.id, NodeExecutionState::Pending);
        }
    }
    spdlog::debug("Data transformation pipeline queued as task ID: {}",
                 pipeline_task_id_);
    return pipeline_task_id_ != 0;
}

// Helper to get node type name as string for PipelineExecutor
std::string NodeEditor::GetNodeTypeName(NodeType type) const {
    // One table with the Plot node's result lane (core/pipeline_type_names).
    return cyxwiz::PipelineTypeName(type);
}

// ===== Unified Canvas Phase 6: Execution Visualization =====

void NodeEditor::SyncPipelineExecutionVisualization() {
    ApplyPendingRunRelease();  // releases asked for during a run
    // Consume the final snapshot once. Replaying it every frame can also
    // restore badges for nodes that have since been removed and replaced.
    if (pipeline_facts_final_ || pipeline_task_id_ == 0 || !pipeline_execution_tracker_) {
        pipeline_execution_active_ = false;
        return;
    }

    const auto task = cyxwiz::AsyncTaskManager::Instance().GetTask(pipeline_task_id_);
    if (!task) {
        pipeline_execution_active_ = false;
        return;
    }

    const auto task_info = task->GetInfo();
    pipeline_execution_active_ =
        task_info.state == cyxwiz::TaskState::Pending ||
        task_info.state == cyxwiz::TaskState::Running;
    const auto snapshot = pipeline_execution_tracker_->GetSnapshot();
    // Run facts for Properties (TOFIX146): copied while the run is live and
    // once more when it ends; earlier runs' facts stay for nodes not rerun.
    // A node this run meant to run but never reached (a step before it
    // failed) is still pending at the end: its earlier facts go, so it
    // reads "not run" instead of an old "pass".
    if (pipeline_executor_) {
        for (auto& [id, facts] : pipeline_executor_->GetNodeRunFacts()) node_run_facts_[id] = std::move(facts);
        pipeline_facts_final_ = !pipeline_execution_active_;
        if (pipeline_facts_final_) {
            for (const auto& [node_id, event] : snapshot.node_states)
                if (event == cyxwiz::PipelineNodeExecutionEvent::Pending) node_run_facts_.erase(node_id);
        }
    }

    FeedWordVectorRuns(task_info);

    for (const auto& [node_id, event] : snapshot.node_states) {
        switch (event) {
            case cyxwiz::PipelineNodeExecutionEvent::Pending:
                SetNodeExecutionState(node_id, NodeExecutionState::Pending);
                break;
            case cyxwiz::PipelineNodeExecutionEvent::Executing:
                SetNodeExecutionState(node_id, NodeExecutionState::Executing);
                break;
            case cyxwiz::PipelineNodeExecutionEvent::Completed:
                SetNodeExecutionState(node_id, NodeExecutionState::Completed);
                break;
            case cyxwiz::PipelineNodeExecutionEvent::Error: {
                const auto status_it = snapshot.node_status.find(node_id);
                SetNodeExecutionError(
                    node_id,
                    status_it == snapshot.node_status.end()
                        ? task_info.error_message
                        : status_it->second);
                break;
            }
        }
    }

    if (task_info.state == cyxwiz::TaskState::Failed) {
        for (auto& [node_id, state] : node_execution_states_) {
            if (state == NodeExecutionState::Executing) {
                SetNodeExecutionError(node_id, task_info.error_message);
            } else if (state == NodeExecutionState::Pending) {
                state = NodeExecutionState::Idle;
            }
        }
    } else if (task_info.state == cyxwiz::TaskState::Cancelled) {
        for (auto& [node_id, state] : node_execution_states_) {
            if (state == NodeExecutionState::Executing ||
                state == NodeExecutionState::Pending) {
                state = NodeExecutionState::Idle;
            }
        }
        currently_executing_node_id_ = -1;
    }
    RollUpRecipeExecutionStates();
}

// A Word Embeddings step's figures, live status and end, to the dashboard.
void NodeEditor::FeedWordVectorRuns(const cyxwiz::TaskInfo& task_info) {
    if (!word_vector_feed_.figures || figures_ended_) return;
    for (const auto& figures : pipeline_execution_tracker_->GetFigures(figures_read_)) {
        ++figures_read_;
        figures_node_ = figures.node_id;
        figures_node_name_ = figures.node_name;
        word_vector_feed_.figures(figures);
    }
    if (figures_node_ < 0) return;
    // The step's own share between its figures ("<node>: Counting word pairs (9%)").
    const std::string& status = task_info.status_message;
    if (pipeline_execution_active_ && word_vector_feed_.progress && status.rfind(figures_node_name_ + ": ", 0) == 0) {
        const float share = cyxwiz::StepShareFromStatus(status);
        if (share >= 0.0f) word_vector_feed_.progress(figures_node_, share, cyxwiz::StepMessageFromStatus(status));
    }
    if (task_info.state == cyxwiz::TaskState::Failed || task_info.state == cyxwiz::TaskState::Cancelled) {
        if (word_vector_feed_.ended) {
            word_vector_feed_.ended(figures_node_, task_info.state == cyxwiz::TaskState::Cancelled,
                                    task_info.error_message);
        }
        figures_ended_ = true;
    }
}

void NodeEditor::RollUpRecipeExecutionStates() {
    // A collapsed recipe runs as its steps; show their combined state on the
    // recipe node so it and its links reflect the run like any other node.
    for (const auto& [recipe_id, steps] : recipe_step_ids_) {
        bool any_error = false, any_running = false, any_pending = false;
        size_t completed = 0;
        std::string error;
        for (int step : steps) {
            const auto it = node_execution_states_.find(step);
            const auto state = it == node_execution_states_.end() ? NodeExecutionState::Idle : it->second;
            switch (state) {
            case NodeExecutionState::Error:
                any_error = true;
                if (error.empty()) {
                    const auto msg = node_execution_errors_.find(step);
                    error = msg == node_execution_errors_.end() ? std::string() : msg->second;
                }
                break;
            case NodeExecutionState::Executing: any_running = true; break;
            case NodeExecutionState::Pending: any_pending = true; break;
            case NodeExecutionState::Completed: ++completed; break;
            case NodeExecutionState::Idle: break;
            }
        }
        if (any_error) {
            SetNodeExecutionError(recipe_id, error.empty() ? "a recipe step failed" : error);
        } else if (any_running || (completed > 0 && completed < steps.size() && pipeline_execution_active_)) {
            SetNodeExecutionState(recipe_id, NodeExecutionState::Executing);
        } else if (!steps.empty() && completed == steps.size()) {
            SetNodeExecutionState(recipe_id, NodeExecutionState::Completed);
        } else if (any_pending) {
            SetNodeExecutionState(recipe_id, NodeExecutionState::Pending);
        }
    }
}

void NodeEditor::SetNodeExecutionState(int node_id, NodeExecutionState state) {
    node_execution_states_[node_id] = state;
    if (state == NodeExecutionState::Executing) {
        currently_executing_node_id_ = node_id;
    } else if (currently_executing_node_id_ == node_id) {
        currently_executing_node_id_ = -1;
    }
}

void NodeEditor::SetNodeExecutionError(int node_id, const std::string& error) {
    node_execution_errors_[node_id] = error;
    SetNodeExecutionState(node_id, NodeExecutionState::Error);
}

void NodeEditor::ClearExecutionStates() {
    node_execution_states_.clear();
    node_execution_errors_.clear();
    currently_executing_node_id_ = -1;
}

} // namespace gui
