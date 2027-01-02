#pragma once

#include "starter_graphs.h"
#include "../core/studio_canvas_detail.h"
#include "studio_node_buttons.h"
#include "studio_navigation.h"

#include <vector>
#include <string>
#include <map>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include "../core/rl_device_presentation.h"
#include <memory>
#include <optional>
#include <functional>
#include <atomic>
#include <cstdint>
#include <filesystem>
#include <thread>
#include <utility>
#include <imgui.h>
#include <nlohmann/json_fwd.hpp>

// Forward declarations from ImNodes
struct ImNodesEditorContext;

// Forward declarations
// Forward declare ScriptingEngine in global scripting namespace
#include "../core/code_export.h"
#include "../core/graph_model.h"
#include "../core/held_training_input.h"
#include "../core/graph_simulation_session.h"
#include "../core/simulation_commands.h"
#include "../core/studio_toolbar_presentation.h"
#include "../core/operator_figures.h"
#include "../core/pipeline_node_run_facts.h"

namespace scripting { class ScriptingEngine; }

namespace cyxwiz {
class ScriptEditorPanel;
class TrainingDashboardPanel;
class PolicyPlaybackPanel;
class PipelineExecutor;
class PipelineExecutionTracker;
class AsyncTask;
struct TaskInfo;
struct TrainingNodeProgress;
struct PinsChange;
namespace studio_hover { struct Evidence; }
namespace guided { struct CheckNode; }
}

namespace cyxwiz {
class LiveGraphCompile;
struct RLTrainingConfiguration;
struct ResumeRunList;
}  // namespace cyxwiz
namespace cyxwiz::rl_keeping {
struct CutOff;
}
namespace cyxwiz::rl {
class RLTrainingRun;
class TrainingWatch;
struct TrainedPolicy;
}

namespace cyxwiz::dashboard {
class DashboardWindow;
struct DashboardTarget;
struct WidgetSpec;
}
namespace cyxwiz::plot {
class PlotNodeLane;
class PlotWindow;
}  // namespace cyxwiz::plot

namespace gui {
class HubSourceSession;
class Properties;
class TrainingFlowCanvas;

// Icon pack selection for node icons
enum class IconPack {
    FontAwesome,    // Default - FontAwesome 6 icons (solid style)
    Tabler,         // Tabler Icons - clean 2px outline style
    Remix,          // Remix Icon - filled style icons
    Lucide,         // Lucide Icons - clean minimal stroke style
    Iconoir,        // Iconoir Icons - simple consistent stroke icons
    Phosphor        // Phosphor Icons - flexible icon family with multiple weights
};

// The canvas icon of a node type in an icon pack (the Studio's Icon pack choice).
// The pack in use is an appearance setting (appearance_settings NodeIconPack).
const char* NodeIconFor(IconPack pack, NodeType type);
// The codepoints NodeIconFor uses from a pack, as ImGui glyph ranges (pairs, 0
// at the end). The font atlas keeps only these from the extra packs instead
// of their whole ranges (thousands of icons at every size).
std::vector<ImWchar> NodeIconGlyphRanges(IconPack pack);
// The font a pack's node icons are drawn with. Each extra pack is a font of its
// own: merged into the interface font, its codepoints collided with Font
// Awesome's (the first glyph at a codepoint wins). Font Awesome and a pack whose
// font did not load give nullptr: draw with the current font.
void RegisterNodeIconFont(IconPack pack, ImFont* font);
ImFont* NodeIconFont(IconPack pack);
// Forget every pack font (the font atlas is about to be cleared).
void ClearNodeIconFonts();
// The font file of an extra pack in resources/fonts ("" for Font Awesome, which
// is merged into the interface fonts).
const char* NodeIconFontFile(IconPack pack);

struct DataBoundaryMigrationResult {
    bool success = false;
    int nodes_migrated = 0;
    int links_removed = 0;
    int links_rerouted = 0;
    std::string message;
};

// Graph snapshot for undo/redo

// Execution modes for the unified canvas (Unified Canvas Phase 2)
enum class ExecutionMode {
    CodeGeneration,   // Generate PyTorch/TF/Keras code (existing behavior)
    DuckDBPipeline,   // Execute data transforms with DuckDB/Arrow (new)
    LocalTraining     // Train models locally with cyxwiz-backend (existing)
};

// Search state for node search/filter feature (Ctrl+F to find existing nodes)
struct SearchState {
    char search_buffer[256] = "";
    std::vector<int> matching_node_ids;
    int current_match_index = -1;
    bool search_visible = false;
};

// Search state for adding nodes via search box (top-right of canvas)
struct NodeAddSearchState {
    char search_buffer[256] = "";
    bool is_active = false;           // Is the search box focused
    bool show_results = false;        // Show dropdown results
    int selected_index = 0;           // Currently selected result (keyboard navigation)
    bool just_activated = false;      // Set focus on next frame

    // Debouncing state
    float search_debounce_timer_ = 0.0f;      // Time remaining before search triggers
    std::string last_search_query_;           // Last processed query
    bool search_dirty_ = false;               // True if search needs to be updated

    // Palette curation (TOFIX157): matches that cannot run yet are counted
    // and listed only after "Show"; the dropdown's height as drawn.
    bool show_cant_run = false;
    int cant_run_matches = 0;
    float dropdown_height = 0.0f;
};

// Node implementation status for template/coming soon nodes
enum class NodeImplementationStatus {
    Implemented,    // Fully working node
    Template,       // Coming Soon - defined but not implemented
    Deprecated      // Being phased out
};

// Entry for searchable node
struct SearchableNode {
    NodeType type;
    std::string name;      // Display name (e.g., "Dense (512 units)")
    std::string category;  // Category (e.g., "Layers > Dense / Linear")
    std::string keywords;  // Additional keywords for search
    std::string extension_type_id;  // For PluginCustom: "provider_id:TypeName"
    NodeImplementationStatus status = NodeImplementationStatus::Implemented;  // Default to implemented
    std::string description;  // Brief description for info panel
    std::string tooltip;      // Tooltip text (for templates: why not available)
    bool support_blocked = false;  // Derived from NodeMetadata::support_axes
    std::string support_state;     // Compact central support state value
    std::string support_reason;    // Compact central support reason
    // Palette curation (TOFIX157, core/node_palette): a table step's group
    // under Advanced operations ("Rows", ...), or a node that cannot run yet.
    std::string advanced_group;
    bool cant_run = false;
};

// Alignment types for arranging selected nodes
enum class AlignmentType { Left, Center, Right, Top, Middle, Bottom };
enum class DistributeType { Horizontal, Vertical };

// Node group for visual organization
struct NodeGroup {
    int id;
    std::string name;
    std::string description;  // KNIME-style: bullet-point description shown in header
    std::vector<int> node_ids;
    ImVec4 color;           // RGBA color for group box
    bool collapsed = false;
    float padding = 20.0f;  // Padding around contained nodes
};

// Default colour of a new canvas annotation, from the active theme tokens
// (the colour itself is user data saved with the graph).
ImU32 DefaultAnnotationColour();

// The colour of a node category on the canvas, in the Node Browser and in
// the node documentation: one series colour of the theme tokens per category.
ImVec4 NodeCategoryColour(NodeCategory category);

// The colour of a pin data type (Node Info panel, pin legends): one series
// colour of the theme tokens per type.
ImVec4 PinTypeColour(PinType type);

// Canvas annotation (KNIME-style sticky note)
struct CanvasAnnotation {
    int id;
    std::string title;
    std::string content;
    ImVec2 position;
    ImVec2 size;
    ImU32 color;            // Background color
    bool is_minimized;

    CanvasAnnotation()
        : id(-1)
        , position(0, 0)
        , size(200, 100)
        , color(0)  // set by the creator: DefaultAnnotationColour() or the saved colour
        , is_minimized(false) {}
};

// Canvas Frame - visual organization box (drag from Node Browser)
struct CanvasFrame {
    int id;
    std::string title;
    std::string description;
    ImVec2 position;        // Canvas position (not screen)
    ImVec2 size;
    ImVec4 color;           // RGBA color
    bool is_selected = false;

    CanvasFrame()
        : id(-1)
        , title("Frame")
        , position(0, 0)
        , size(300, 200)
        , color(0.3f, 0.5f, 0.7f, 0.8f) {}  // Default blue
};

struct GraphSnapshot {
    std::vector<SubgraphData> subgraphs;
    std::map<int, ImVec2> positions;
    std::vector<MLNode> nodes;
    std::vector<NodeLink> links;
    int next_node_id;
    int next_pin_id;
    int next_link_id;
    std::vector<CanvasAnnotation> annotations;  // notes undo with the graph
    int next_annotation_id = 1;
    // Frames and groups undo with the graph too (a cut frame comes back).
    std::vector<CanvasFrame> frames;
    int next_frame_id = 1;
    std::vector<NodeGroup> groups;
    int next_group_id = 1;
};

// Clipboard data for copy/paste: the nodes, the links between them, where
// they sat (pasted with the same layout) and, for a frame's Copy / Cut, the
// frame around them.
struct ClipboardData {
    std::vector<MLNode> nodes;
    std::vector<NodeLink> links;  // Internal links only
    std::map<int, ImVec2> positions;  // grid positions by node id
    std::optional<CanvasFrame> frame;
    bool valid = false;
};

// Validation warning severity levels
enum class ValidationSeverity {
    Error,    // Blocking errors (prevent training)
    Warning,  // Non-blocking warnings (suggest improvements)
    Info      // Informational messages
};

// Validation warning for shape mismatches and other issues
struct ValidationWarning {
    int node_id;                      // Node with the issue
    ValidationSeverity severity;      // Warning severity
    std::string message;              // User-facing message
    std::string suggested_fix;        // Suggested action
    bool has_auto_fix = false;        // Whether auto-fix is available
    int from_node_id = -1;            // Source node (for connection issues)
    int to_node_id = -1;              // Target node (for connection issues)
};

// Execution context for unified canvas (Unified Canvas Phase 2)
struct ExecutionContext {
    ExecutionMode mode;
    std::map<int, std::string> node_results;  // Node ID -> dataset/tensor name in DuckDB or memory
    std::string input_dataset;                // Initial dataset name
    std::string output_dataset;               // Final result dataset name
};

// Unified Canvas Phase 6: Execution state for visualization
enum class NodeExecutionState {
    Idle,        // Not executing
    Pending,     // Waiting to execute
    Executing,   // Currently executing
    Completed,   // Successfully completed
    Error        // Failed with error
};

class NodeEditor {
    // tests/test_saved_graph_unsaved.cpp: the unsaved check without a frame loop.
    friend struct SavedGraphTestAccess;
    // tests/test_named_inputs.cpp: undo and a link drag without the whole window.
    friend struct NamedInputsTestAccess;
public:
    // The window's id. Its title ("CyxWiz Studio · mnist_mlp •") follows the
    // graph; everything that finds, docks or focuses the window uses this.
    static constexpr const char* kWindowId = "###CyxWiz Studio";

    NodeEditor();
    ~NodeEditor();
    StudioNavigation& Navigation() { return navigation_; }
    using HoverEvidence = std::function<void(const MLNode&, const NodePin*, cyxwiz::studio_hover::Evidence&)>;
    void SetHoverEvidence(HoverEvidence read) { hover_evidence_ = std::move(read); }

    // Cancels background work this editor owns (the data pipeline run) and
    // drops its pending UI delivery. Called on project close and destruction.
    void CancelOwnedBackgroundWork();

    void Render();

    // Set script editor for code output
    void SetScriptEditor(cyxwiz::ScriptEditorPanel* editor) { script_editor_ = editor; }

    // Set properties panel for node selection display
    void SetPropertiesPanel(Properties* properties) { properties_panel_ = properties; }
    // Pins that follow parameters (named inputs, a Data Loader's list of pins)
    // brought in line, every frame and when a dialog applies; a link on a
    // removed pin is removed, and each one is named in the log and returned
    // ("Removed the link ...").
    std::vector<std::string> SyncParameterDrivenPins();
    // A Data Loader's list of pins changed: each link follows its pin, one Undo
    // step. The links of a pin that is gone ("Removed the link ...").
    std::vector<std::string> ApplyPinsChange(int loader_id, const cyxwiz::PinsChange& change);
    // The links as node `node_id` has them: inside an expanded subgraph those on
    // the subgraph's own pins are on the pins they lead to, made in `room`.
    const std::vector<NodeLink>& LinksOn(int node_id, std::vector<NodeLink>& room) const;
    // One Undo step for a dialog's Apply that changes node `node_id`'s pins:
    // the graph as it is, with that node's parameters as they were before.
    void SaveUndoStateWithParameters(int node_id, const std::map<std::string, std::string>& parameters);
    // The inputs of a node that lets its user add, name and remove them
    // (core/named_inputs.h). Each is one Undo step and says why it was refused,
    // with nothing changed, or "". Removing an input takes its pin and the link
    // on it; the links of the other inputs stay on their names.
    std::string AddNamedInput(int node_id);
    std::string RenameNamedInput(int node_id, size_t index, const std::string& name);
    std::string RemoveNamedInput(int node_id, size_t index);
    // Data Studio's image recipe edits a step's settings with Properties' editor.
    Properties* GetPropertiesPanel() const { return properties_panel_; }
    // The background compile of this graph (TOFIX123): link tooltips show
    // the compiler's reason for a failed node. Owned by MainWindow.
    void SetLiveCompile(const cyxwiz::LiveGraphCompile* live_compile) { live_compile_ = live_compile; }
    const cyxwiz::LiveGraphCompile* GetLiveCompile() const { return live_compile_; }
    // The last Local Debug run against this graph, for the canvas bar
    // (TOFIX178 UI-1); MainWindow sets it every frame.
    void SetLocalDebugStatus(const cyxwiz::studio_toolbar::DebugInputs& status, bool require_debug) {
        local_debug_status_ = status;
        require_debug_before_train_ = require_debug;
    }
    void SetOpenDebuggerCallback(std::function<void()> callback) { open_debugger_callback_ = std::move(callback); }
    // Shows the Nodes panel (the empty canvas's "Open the Nodes panel").
    void SetOpenNodesPanelCallback(std::function<void()> callback) { open_nodes_panel_callback_ = std::move(callback); }

    // Visibility control for sidebar integration
    bool* GetVisiblePtr() { return &show_window_; }

    // Minimap visibility control
    void SetShowMinimap(bool show) { show_minimap_ = show; }
    bool GetShowMinimap() const { return show_minimap_; }
    bool* GetShowMinimapPtr() { return &show_minimap_; }
    // Policy Playback's window, for View > Panels (it says how to get a policy when none plays)
    bool* GetPolicyPlaybackVisiblePtr();

    // Access to graph data for compilation
    const std::vector<MLNode>& GetNodes() const { return nodes_; }
    const std::vector<SubgraphData>& GetSubgraphs() const { return subgraphs_; }
    // Configure a node as a double-click does (Properties "Open Dialog...").
    void OpenNodeConfiguration(int node_id) { ConfigureNode(node_id); }
    // A Plot node on images (TOFIX137), for Properties: whether it shows
    // pictures, a gallery (else before and after), and the images' dataset.
    struct PlotImageInfo {
        bool images = false;
        bool gallery = false;
        std::string dataset;  // "" while not loaded
    };
    PlotImageInfo PlotImageInfoOf(int node_id) const;
    // The Edit menu while the canvas has the focus: what the canvas's own keys do.
    enum class EditCommand { Undo, Redo, Cut, Copy, Paste, Delete, SelectAll, Find };
    void RunEditCommand(EditCommand command);
    // "Edit roles in Data Studio" in a Dashboard window (MainWindow opens the Profile tab).
    void SetOpenDataStudioProfileCallback(std::function<void(const std::string&)> cb) { open_data_studio_profile_ = std::move(cb); }
    // A Plot node's images (TOFIX137): Data Studio on the images, Prepare
    // (true: the image steps) or Explore > Samples.
    void SetOpenDataStudioImagesCallback(std::function<void(const std::string&, bool)> cb) {
        open_data_studio_images_ = std::move(cb);
    }
    // Shows a pattern in the Pattern Browser (the link after Save selection as pattern).
    void SetOpenPatternCallback(std::function<void(const std::string&)> cb) { open_pattern_ = std::move(cb); }
    // Add to Dashboard from Data Studio (TOFIX134 P3.11): the Dashboard nodes and
    // whether each shows `dataset`; the Data Input a new one would read; the add
    // itself is applied in the editor's next frame (node 0: a new Dashboard node).
    std::vector<cyxwiz::dashboard::DashboardTarget> DashboardTargets(const std::string& dataset);
    std::string DashboardSourceFor(const std::string& dataset) const;
    void QueueDashboardWidget(int node_id, const std::string& dataset, const cyxwiz::dashboard::WidgetSpec& widget);
    // A dashboard's "Open in Data Studio" / "Open in Query tab": dataset and SQL.
    void SetOpenDataStudioQueryCallback(std::function<void(const std::string&, const std::string&)> cb) { open_data_studio_query_ = std::move(cb); }
    // Word-vector runs on the Training Dashboard (TOFIX152): the running
    // pipeline's step figures, its live status and its end go to the
    // dashboard; a Word Embeddings dialog shows its node's run there.
    struct WordVectorFeed {
        std::function<void(const cyxwiz::OperatorFigures&)> figures;
        std::function<void(int node_id, float step_share, const std::string& message)> progress;
        std::function<void(int node_id, bool cancelled, const std::string& error)> ended;
        std::function<void(int node_id)> show_run;
        std::function<bool(int node_id)> has_run;
        std::function<std::string(int node_id)> run_line;
    };
    void SetWordVectorFeed(WordVectorFeed feed) { word_vector_feed_ = std::move(feed); }
    const WordVectorFeed& GetWordVectorFeed() const { return word_vector_feed_; }
    const std::vector<NodeLink>& GetLinks() const { return links_; }
    // The canvas groups (the Studio Debugger names layer sections by them).
    const std::vector<NodeGroup>& GetGroups() const { return groups_; }
    // Grid-space node positions from the last frame the canvas drew (empty
    // until it has drawn once).
    const std::map<int, ImVec2>& GetCachedNodePositions() const { return cached_node_positions_; }
    int GetSelectedNodeId() const { return selected_node_id_; }
    int GetSelectedNodeCount() const { return static_cast<int>(selected_node_ids_.size()); }
    // A task node's term that Properties shows: the row picked on the node
    // (0 until one is picked). SelectTaskTerm picks a row and leaves the
    // selection and the view alone (FocusNode shows a node).
    int SelectedTaskTerm(int node_id) const;
    void SelectTaskTerm(int node_id, int term);
    // "+ Add a term" was clicked on this task node in this frame or the one
    // before (Properties then opens its list of kinds); a click nobody took
    // is forgotten
    bool TakeTaskAddRequest(int node_id);
    // The graph as it is now becomes an undo step: for a panel about to change
    // a node in a way that loses work (a term removed from a task node)
    void RememberForUndo() { SaveUndoState(); }
    // A node to configure by id (e.g. the Properties panel opening another
    // node's dialog); nullptr when it no longer exists.
    MLNode* GetNodeForConfiguration(int node_id) { return FindNodeById(node_id); }
    const std::string& GetCurrentFilePath() const { return current_file_path_; }
    // Counts graph replacements (clear, new, open): a view drops what it
    // said about the graph before.
    uint64_t GraphGeneration() const { return graph_generation_; }
    // File > Save: writes the graph to its file, asking for one the first time.
    // An empty graph is nothing to save and returns true.
    bool SaveCurrentGraph();
    // The canvas holds changes not written to its file (an empty canvas never does)
    bool HasUnsavedGraph() const { return unsaved_ && !nodes_.empty(); }
    // "mnist_mlp.cyxgraph", or "Untitled graph" before its first save
    std::string GraphDisplayName() const;
    std::string GetNodeTypeDisplayName(NodeType type) const { return GetNodeTypeName(type); }

    // The graph simulation run: Properties reads Scope history and sends
    // live edits through it.
    cyxwiz::GraphSimulationSession& GetSimulationSession() { return simulation_session_; }
    bool IsGraphSimulationRunning() const { return simulation_session_.IsActive(); }
    // The graph has nodes a graph run steps (built-in signal nodes, or plugin
    // nodes their plugin runs in a simulation).
    bool HasSimulationNodes() const;
    // The graph's Signal Scopes, in canvas order.
    std::vector<const MLNode*> GetSignalScopes() const;
    // The open graph's name: its file name without the extension, or "Untitled".
    std::string GetGraphStem() const;
    // The run's commands for the toolbar, the Simulation menu and the
    // Simulation Monitor, and the one place they are carried out.
    cyxwiz::simulation::Commands GetSimulationCommands() const;
    void RunSimulationCommand(cyxwiz::simulation::Command command);
    // Called when a graph run has started (MainWindow shows the Simulation
    // Monitor when Preferences says so).
    void SetSimulationStartedCallback(std::function<void()> callback) { simulation_started_callback_ = std::move(callback); }

    // Training callback - set by MainWindow to trigger training from node graph
    using TrainCallback = std::function<void(const std::vector<MLNode>&, const std::vector<NodeLink>&)>;
    void SetTrainCallback(TrainCallback callback) { train_callback_ = callback; }
    // Run Test on the active model (a Plot of a network offers it).
    void SetRunTestCallback(TrainCallback callback) { run_test_callback_ = std::move(callback); }

    // Compile callback - set by MainWindow to dry-run the graph compilation (no training)
    using CompileCallback = std::function<void()>;
    void SetCompileCallback(CompileCallback callback) { compile_callback_ = callback; }

    // Local Debug callback - runs one forward + one backward pass on a
    // synthetic batch to catch shape / NaN / dead-subgraph bugs before
    // real training. Mirrors SetCompileCallback; triggered by the
    // toolbar "Local Debug" button or the F6 shortcut.
    using DebugCallback = std::function<void()>;
    void SetDebugCallback(DebugCallback callback) { debug_callback_ = callback; }

    // Make a Python node, from the Studio toolbar's More menu
    void SetOpenPythonNodeMakerCallback(std::function<void()> callback) { open_python_node_maker_callback_ = std::move(callback); }
    // The same window set to a term of a task group, from that node's list of kinds
    void SetMakePythonTermCallback(std::function<void(int group)> callback) { make_python_term_callback_ = std::move(callback); }
    bool CanMakePythonTerm() const { return static_cast<bool>(make_python_term_callback_); }
    void MakePythonTerm(int group) { if (make_python_term_callback_) make_python_term_callback_(group); }

    // Open Studio Debugger callback - opens the debugger panel from the Studio toolbar
    using OpenStudioDebuggerCallback = std::function<void()>;
    void SetOpenStudioDebuggerCallback(OpenStudioDebuggerCallback callback) { open_studio_debugger_callback_ = callback; }

    // Open the Plugin Manager (TOFIX125): used where an extension node is
    // missing or none is loaded.
    using OpenPluginManagerCallback = std::function<void()>;
    void SetOpenPluginManagerCallback(OpenPluginManagerCallback callback) { open_plugin_manager_callback_ = std::move(callback); }
    void OpenPluginManager() { if (open_plugin_manager_callback_) open_plugin_manager_callback_(); }

    // From a node's dialog: Preferences on a page ("Data sources"), and the
    // file dialog that opens a project. Opening one closes the asking dialog,
    // so both run before the next frame.
    void SetOpenPreferencesCallback(std::function<void(const std::string& page)> callback) { open_preferences_callback_ = std::move(callback); }
    void SetOpenProjectCallback(std::function<void()> callback) { open_project_callback_ = std::move(callback); }
    void OpenPreferences(const std::string& page) const;
    void OpenProject() const;

    // Explain Node callback - opens a node-scoped explanation in Studio Debugger.
    using ExplainNodeCallback = std::function<void(int)>;
    void SetExplainNodeCallback(ExplainNodeCallback callback) { explain_node_callback_ = std::move(callback); }

    // A node newly selected on the canvas (the Info panel shows it), or
    // nullptr when the node last sent is gone (deleted, undone, another graph).
    using NodeSelectedCallback = std::function<void(const MLNode*, studio_cards::PanelAction)>;
    void SetNodeSelectedCallback(NodeSelectedCallback callback) { node_selected_callback_ = std::move(callback); }

    // The table node `node_id` holds from the canvas runs when it and every step
    // before it are unchanged since (TOFIX178 S0-d: training uses it instead of
    // preparing the data again); nothing while a run executes.
    std::optional<std::string> CurrentRunResult(int node_id);
    // The table node `node_id` got in the last finished run, while it is
    // loaded: Train reads it after running the steps itself (TOFIX178 S0-e;
    // a step that writes a file always runs, so its result is never current).
    std::optional<std::string> LastRunResult(int node_id) const;
    // The columns of the table reaching `node_id`'s first input (what the
    // node feeding it gives, OutputColumns). Empty when not known yet.
    std::vector<std::string> InputColumns(int node_id) const;
    // The columns of the table node `node_id` gives: a Data Input's loaded
    // table, or a step's result in the last run. Empty when neither is known
    // yet.
    std::vector<std::string> OutputColumns(int node_id) const;

    // Check if graph is ready for training
    bool IsGraphValid() const;
    // Graph replacement admission is checked by all load/clear entry points.
    std::string GetGraphReplacementBlockReason() const;
    bool CanReplaceGraph(const char* operation);
    void SetTrainingDataLoadingCallback(std::function<bool()> callback) {
        training_data_loading_callback_ = std::move(callback);
    }
    void SetGraphPreparationBusyCallback(std::function<bool()> callback) {
        graph_preparation_busy_callback_ = std::move(callback);
    }


    // Training state control
    void SetTrainingActive(bool active) { is_training_ = active; }

    // Freezing layers (fine-tuning; node_editor_freeze.cpp). The commands of
    // the Freeze menu: "selected", "unselected", "loaded" (every layer the
    // Data Loader's weights file fills), "but_head", "but_last" (asks how
    // many), "unfreeze_all".
    void RunFreezeCommand(const std::string& command);
    // The user's saved defaults (Preferences) for a node just added from the
    // palette or a pattern; not for a node loaded, pasted or duplicated.
    void ApplyUserNodeDefaults(MLNode& node) const;
    bool HasLayersWithWeights() const;
    bool IsTrainingActive() const { return is_training_; }

    // Unified Canvas Phase 2: Execution mode control
    void SetExecutionMode(ExecutionMode mode) { execution_mode_ = mode; }
    ExecutionMode GetExecutionMode() const { return execution_mode_; }

    // Execute the current graph based on execution mode
    void ExecuteGraph();

    // Execute data pipeline using DuckDB (Phase 2)
    bool ExecuteDataPipeline();
    // Run only what `node_id` needs: its upstream steps and itself, plus the
    // Check nodes chained right after it when `with_checks` (TOFIX146
    // "Run step" / "Preview output"). `include_step` false runs only the
    // steps before it (the SQL Workbench's "Load inputs").
    bool ExecuteDataPipelineThrough(int node_id, bool with_checks, bool include_step = true) {
        return ExecuteDataPipelineThrough(std::vector<int>{node_id}, with_checks, include_step);
    }
    // Several steps in one run (Data Studio Validate's "Run checks").
    bool ExecuteDataPipelineThrough(const std::vector<int>& node_ids, bool with_checks, bool include_step = true);
    bool IsDataPipelineRunning() const { return pipeline_execution_active_; }
    // The Background Tasks task of the latest data run (0: none), for a dialog that
    // shows its progress or stops it.
    uint64_t GetDataPipelineTaskId() const;
    const std::shared_ptr<cyxwiz::AsyncTask>& GetDataPipelineTask() const { return pipeline_task_; }

    // A data step's neighbours in the executable graph (recipes lowered to
    // their steps): what feeds each input pin and the Check nodes that
    // follow it. `error` says why the graph could not be read.
    struct DataStepNeighbour {
        int id = -1;
        int pin = 0;  // the step's input pin it feeds (inputs only)
        std::string name;
        std::string type;  // pipeline type name, e.g. "DataInput"
        std::map<std::string, std::string> parameters;
    };
    struct DataStepContext {
        std::vector<DataStepNeighbour> inputs;
        std::vector<DataStepNeighbour> checks;
        std::string recipe_name;  // the Preparation Recipe the step belongs to, if any
        int recipe_steps = 0;
        std::string error;
    };
    DataStepContext GetDataStepContext(int node_id) const;
    // The executable graph's links (recipes lowered to their steps): which
    // node feeds which input pin of which node (Data Studio's Validate reads
    // what each check checks). Empty, with `error` saying why, when the
    // graph cannot be run.
    struct DataLink {
        int from = -1;
        int to = -1;
        int pin = 0;
    };
    std::vector<DataLink> GetDataPipelineLinks(std::string* error = nullptr) const;
    // Each node's latest run facts (rows, columns, time, outcome), kept
    // across runs in this session.
    const std::map<int, cyxwiz::PipelineNodeRunFacts>& GetNodeRunFacts() const { return node_run_facts_; }
    // The node, its inputs or a Data Split changed since its last run was
    // asked (NodeRunSettingsHash): its run facts describe older settings.
    bool NodeRunOutOfDate(int node_id) const;

    // Unified Canvas Phase 6: Execution visualization
    void SetNodeExecutionState(int node_id, NodeExecutionState state);
    void SetNodeExecutionError(int node_id, const std::string& error);
    void ClearExecutionStates();


    // Dynamic pins: rebuild a node's pins from plugin-provided data.
    // Called when a trigger parameter changes on a supports_dynamic_pins node.
    // record_undo false: an automatic check (a graph just opened, a model
    // looked for again), not an edit the user can undo
    void ResolveDynamicPins(int node_id, bool record_undo = true);

    // Where an inserted pattern goes: below the graph (a block, or an empty
    // canvas), to its right, or in place of it (one undo step brings the graph
    // back; its saved file is untouched until the next Save).
    enum class PatternPlacement { Below, Beside, Replace };
    // Pattern insertion - add multiple nodes and links from a pattern template
    // (fresh ids, so a pattern never shares an id with the canvas). Returns
    // why nothing was added (a run or a load is using the graph), or empty.
    std::string InsertPattern(const std::vector<MLNode>& nodes, const std::vector<NodeLink>& links,
                              PatternPlacement placement = PatternPlacement::Below);
    // Replace the graph with an edited copy of it (Neural Architecture
    // Search): unchanged nodes keep their id, place and group; new or retyped
    // nodes are built for their type and placed between their neighbours.
    // `places`: where a node goes (grid space, by its id in the edited copy):
    // a new one instead of between its neighbours, a kept one instead of
    // where it is. `what`: the action as the
    // refusal names it ("... cannot apply the architecture").
    void ReplaceWithEditedGraph(const std::vector<MLNode>& nodes, const std::vector<NodeLink>& links,
                                const std::map<int, ImVec2>& places = {}, const char* what = "apply the architecture");
    // The same at the start of the next frame: for a panel that is drawing one
    // of the graph's nodes (Properties) and so cannot replace the graph now.
    void ReplaceWithEditedGraphNextFrame(std::vector<MLNode> nodes, std::vector<NodeLink> links,
                                         std::map<int, ImVec2> places, std::string what);

    // ID getters for pattern library to generate unique IDs
    int GetNextNodeId() const { return next_node_id_; }
    int GetNextPinId() const { return next_pin_id_; }
    int GetNextLinkId() const { return next_link_id_; }

    // Load graph from file (for Asset Browser integration)
    // Supports both regular graph format and pattern template format.
    // False also while the question about unsaved changes is open
    // (ConfirmReplaceUnsaved): the answer loads it then.
    bool LoadGraph(const std::string& filepath);
    // Interactive open. Reading and JSON parsing run on a worker. Recheck the
    // live canvas before applying, and call opened only on a successful swap.
    bool RequestGraphOpen(const std::string& filepath, std::function<void()> opened = {});

    // Load graph from JSON string (for import from .cyxmodel); false also
    // while the question about unsaved changes is open, as LoadGraph.
    bool LoadGraphFromString(const std::string& json_string);

    // Replacing the canvas's graph (opening another graph, a model file's
    // graph, an example) while it has unsaved changes asks first: "Save
    // changes to e7_linear?" with Save, Don't save and Keep working. True:
    // go on now (nothing unsaved; a busy graph, whose replacement is then
    // refused with its own reason; or the retry of an answered question).
    // False: the question is open, and `retry` runs once after Save (when
    // the graph saved) or Don't save, never after Keep working. The caller
    // reports nothing then: it is neither done nor failed. `opening` names
    // what replaces the graph ("survival.cyxgraph"). A newer request
    // replaces an open question's. The answer's retry does not ask again.
    bool ConfirmReplaceUnsaved(const std::string& opening, std::function<void()> retry);
    // The question's buttons (DrawReplaceQuestion).
    void AnswerReplaceQuestion(cyxwiz::studio_toolbar::ReplaceAnswer answer);

    // The graph on the canvas no longer belongs to a file: Save asks for a
    // name (a starter or template opened from the Engine's own files must not
    // be overwritten).
    void DetachFromFile();
    // An example opened to work on: DetachFromFile, and each Data Input's
    // relative data path (examples/datasets/..., found from the example's
    // folder) points at the file it found, so the copy still finds its data
    // after Save As anywhere (project-relative inside the open project).
    void DetachFromExample();
    // The generated code for a framework, synchronously and without the
    // script editor (headless export: cyxwiz-engine --export-code; TOFIX112
    // export harness). Empty with a log line when the graph cannot be sorted.
    std::string GenerateCodeText(cyxwiz::CodeFramework framework);

    // Opens a pattern template file as a new graph, through the pattern
    // library's instantiation (as the Pattern Browser inserts it).
    bool LoadPatternAsGraph(const std::string& filepath, const std::string* contents = nullptr);

    // Legacy Data Input/Split/Loader graphs retain their original pin layout
    // until the user explicitly requests this migration.
    bool HasLegacyDataBoundary() const;
    DataBoundaryMigrationResult MigrateLegacyDataBoundary();

    // Get current graph as JSON string (for export to .cyxmodel)
    std::string GetGraphJson() const;

    // Show the node editor window
    void Show() { show_window_ = true; }
    // Show and bring the CyxWiz Studio tab to the front (gui::BringToFront).
    void Raise();

    // ===== Skip/Residual Connection Helpers =====

    // Add a residual (additive) skip connection between two nodes
    // If target is not an Add node, automatically inserts one
    // Returns the Add node ID (existing or newly created)
    int AddResidualConnection(int from_node_id, int to_node_id);

    // Add a dense (concatenative) skip connection between two nodes
    // If target is not a Concatenate node, automatically inserts one
    // Returns the Concatenate node ID (existing or newly created)
    int AddDenseConnection(int from_node_id, int to_node_id);

    // Wrap selected nodes with a residual block
    // Creates Add node after selection and connects input to Add's second input
    void WrapSelectionWithResidual();

    // Get all skip connections in the graph
    std::vector<NodeLink> GetSkipConnections() const;

    // Check if a link is a skip connection (bypasses multiple layers)
    bool IsSkipConnection(const NodeLink& link) const;

    // Auto-detect and mark skip connections based on graph topology
    void DetectSkipConnections();

    // Node factory - creates a node with proper pins for the given type
    // Made public so PatternBrowser can use it via callback
    MLNode CreateNode(NodeType type, const std::string& name);

    // Deterministic node factory used by CreateNode and registry contract
    // gates. Keeping the ID cursors explicit lets non-GUI callers exercise
    // the exact production dispatch without constructing ImGui/ImNodes state.
    static MLNode CreateNodeWithIds(NodeType type,
                                    const std::string& name,
                                    int& next_node_id,
                                    int& next_pin_id);

    // Unified Canvas Phase 1: Get category for a node type

    // ===== Menu Operations (Public API for Toolbar) =====

    // Add a node at the center of the visible area. For NodeType::PluginCustom
    // `name` is the extension type id.
    void AddNodeFromMenu(NodeType type, const std::string& name);
    // `settings` of the new node replace the ones this gives it. Without
    // `select` the selection and the view stay as they are: nobody asked for
    // the node by itself.
    void AddDataInputFromAsset(const std::string& path,
                               const std::vector<std::pair<std::string, std::string>>& settings = {}, bool select = true);
    // The Kaggle and Hugging Face source of a Data Input: it lists and
    // downloads on while the node's dialog is closed, until the node or the
    // graph is gone. Made on the first call; FindHubSource gives null before it.
    std::shared_ptr<HubSourceSession> HubSourceOf(int node_id);
    std::shared_ptr<HubSourceSession> FindHubSource(int node_id) const;
    // Cloud browser "Use for Training" (TOFIX164): a Data Input on a file in
    // CyxCloud, with its dialog open on the Source tab.
    void AddDataInputFromCloud(const std::string& dataset_id, const std::string& dataset_name,
                               const std::string& file_id, const std::string& file_name, uint64_t size_bytes);
    // Data > Import Dataset: a new Data Input node with its dialog open (data
    // enters the Engine only through Data Input nodes).
    void AddDataInputAndConfigure();
    // Keep as node (Data Studio > Results, TOFIX157): a Data Input named
    // `name` reading the kept test's Parquet file and a Test Evaluation node
    // after it, in free space; the run loads the file.
    void AddKeptTest(const std::string& path, const std::string& name);

    // Delete currently selected nodes
    void DeleteSelectedNodes();

    // Duplicate currently selected nodes
    void DuplicateSelectedNodes();

    // Group selected nodes with auto-generated name
    void GroupSelectedNodes();

    // Ungroup selected nodes
    void UngroupSelectedNodes();

    // ===== Canvas Annotations (KNIME-style sticky notes) =====

    // Add a new annotation at the center of the visible area
    void AddAnnotation();

    // Add annotation at specific position
    void AddAnnotationAt(const ImVec2& position);

    // Delete annotation by ID
    void DeleteAnnotation(int annotation_id);

    // Delete currently selected annotation
    void DeleteSelectedAnnotation();

    // Get annotations for serialization
    const std::vector<CanvasAnnotation>& GetAnnotations() const { return annotations_; }

    // Set annotations (for loading)
    void SetAnnotations(const std::vector<CanvasAnnotation>& annotations);

    // ===== Workflow Description =====

    // Get workflow description buffer for UI editing
    char* GetWorkflowDescriptionBuffer() { return workflow_description_; }
    size_t GetWorkflowDescriptionBufferSize() const { return sizeof(workflow_description_); }

    // Get/set workflow description as string
    std::string GetWorkflowDescription() const { return workflow_description_; }
    void SetWorkflowDescription(const std::string& desc);

    // ===== Pin / Node State =====
    // Drives pin colors in the node editor. The state machine is:
    //   Default        → red hollow  (graph never compiled, or just edited)
    //   CompileFailed  → red solid   (last Compile flagged this node)
    //   CompilePassed  → green hollow (last Compile validated this node)
    //   Trained        → green solid (training run completed successfully)
    // Cleared on any graph modification so stale state is never shown.

    enum class NodePinState {
        Default,
        CompileFailed,
        CompilePassed,
        Trained
    };

    void SetNodePinState(int node_id, NodePinState state);
    void SetAllNodesPinState(NodePinState state);
    void ClearValidationState();
    // Counts ClearValidationState calls: the live compile colours the pins
    // again when they were cleared and its latest compile is of this graph.
    uint64_t ValidationClears() const { return validation_clears_; }
    NodePinState GetNodePinState(int node_id) const;
    bool HasValidationState() const { return !node_pin_state_.empty(); }

    // Select a node in the canvas and frame it into view; `raise` brings
    // CyxWiz Studio forward (false: framed when it next shows).
    void FocusNode(int node_id, bool raise = true);
    // The model fingerprint of `nodes` / `links` with their Preparation
    // Recipes lowered to their steps (subgraph_document.h
    // EditorModelFingerprint): what training keeps with a model and what a
    // checkpoint load, Run Test, the Plot node and the Model window compare it
    // with. `editor_graph`: the graph is this editor's (or a copy of it), whose
    // recipes are this editor's; false for a graph that is not (an
    // architecture search's), fingerprinted without them, never lowered
    // against the canvas's recipes.
    std::string ModelFingerprint(const std::vector<MLNode>& nodes, const std::vector<NodeLink>& links,
                                 bool editor_graph) const;
    // Model window > Decision boundary's "Put it on the canvas as a Plot
    // node" (TOFIX134 S3): a Plot drawing `spec_json`, reading the canvas
    // graph's output layer beside what already reads it (undoable), selected
    // with CyxWiz Studio brought forward; a Plot already reading that layer
    // is selected instead. Refused when the canvas graph is not the one the
    // model (`model_fingerprint`) was trained on. `message` says what was
    // done or why not; false when nothing was done.
    bool AddDecisionBoundaryPlot(const std::string& spec_json, const std::string& model_fingerprint, std::string& message);
    // The graph the Plot and Dashboard nodes read (TOFIX148), and the Model
    // window's Decision boundary: Preparation Recipes lowered to their steps,
    // as the Data Pipeline runs them, so a plot can read a recipe's result.
    // `fresh` rebuilds it now (a user action); otherwise at most twice a
    // second (polling).
    struct PlotLaneGraph {
        std::vector<MLNode> nodes;
        std::vector<NodeLink> links;
        double built_at = -1.0;
    };
    const PlotLaneGraph& PlotGraph(bool fresh = true);
    // Select these nodes and frame them all into view (Data Studio's Show on
    // canvas); applied in the canvas's next frame, like FocusNode.
    void ShowNodes(std::vector<int> node_ids);

    // A Subgraph as its Properties view shows it (TOFIX146 D5): its role and
    // its steps in run order (the live canvas copies while it is expanded).
    struct SubgraphStep {
        int id = -1;
        NodeType type{};
        std::string name;
    };
    struct SubgraphSummary {
        bool found = false;
        bool expanded = false;
        bool recipe = false;            // a Preparation Recipe, not a visual group
        std::string recipe_contract;    // recipe_contract_version, when a recipe
        std::vector<SubgraphStep> steps;
        size_t inputs = 0;
        size_t outputs = 0;
    };
    SubgraphSummary GetSubgraphSummary(int node_id) const;
    // Applied at the start of the next canvas frame, so a Properties button
    // never changes the node list while Properties is drawing one of its nodes.
    // OpenStep is ShowStep, then the step's dialog opens in the frame the step
    // is focused, so the dialog ends up in front of the canvas.
    enum class SubgraphRequest { Expand, Collapse, MakeRecipe, MakeGroup, ShowStep, OpenStep };
    void RequestSubgraphAction(int subgraph_id, SubgraphRequest request, int step_id = -1);
    // Adds a node of `type` after a step (TOFIX147 item 3; Data Studio
    // Prepare's "Add a step", TOFIX148): it takes over the step's outgoing
    // links (and its place as a recipe's output), joins the step's recipe,
    // goes to the step's right (the nodes after it move right to make room)
    // and is selected (CyxWiz Studio is not brought forward). Applied, like
    // RequestSubgraphAction, at the start of the next canvas frame, in the
    // order requested. `name` and `parameters`
    // (optional) replace the node's defaults (a guided step's checks become
    // Check nodes this way).
    // It reads the step's first output, or the one with pin id `output` (a
    // Data Loader has several), and takes over what read that.
    void RequestStepAfter(int step_id, NodeType type, std::string name = {}, std::map<std::string, std::string> parameters = {},
                          int output = -1) {
        PendingStepAfter request{step_id, type, false, std::move(name), {}, std::move(parameters)};
        request.output = output;
        pending_steps_after_.push_back(std::move(request));
    }
    // Replaces a step with a node of `type` in its place, with its links and
    // `parameters` over the new node's defaults; its name goes with it unless
    // it was the old type's default; one undo point (Data Studio Prepare's
    // method switch, TOFIX129 D2). A recipe's step is not replaced (fitted
    // steps sit outside recipes). Applied, like RequestStepAfter, at the start
    // of the next canvas frame; ReplacedBy then names the new node.
    void RequestReplaceStep(int step_id, NodeType type, std::map<std::string, std::string> parameters = {}) {
        pending_replacements_.push_back({step_id, type, std::move(parameters)});
    }
    // Takes a step out of its chain (Data Studio Prepare's Remove, TOFIX178
    // 1.6): what fed it now feeds what read it, the node goes, and the
    // chain's later nodes close the gap; one undo point. Applied, like
    // RequestStepAfter, at the start of the next canvas frame.
    void RequestRemoveStep(int step_id) { pending_step_moves_.push_back({step_id, kRemoveStep}); }
    // Moves a step to just after `after_id` (Prepare's drag): taken out as
    // RequestRemoveStep does and put back as RequestStepAfter does; the
    // chain's nodes keep their places on the canvas in the new order. One
    // undo point; applied at the start of the next canvas frame.
    void RequestMoveStep(int step_id, int after_id, int output = -1) { pending_step_moves_.push_back({step_id, after_id, output}); }
    // The node the last RequestStepAfter / RequestBranchAfter added (-1: none
    // yet); Data Studio's Prepare picks it once it is on the canvas.
    int LastAddedStep() const { return last_added_step_; }
    // Step inserts, replacements or moves still waiting for the next canvas frame.
    bool HasPendingStepRequests() const {
        return !pending_steps_after_.empty() || !pending_replacements_.empty() || !pending_step_moves_.empty();
    }
    int ReplacedBy(int old_id) const {
        const auto it = replaced_by_.find(old_id);
        return it == replaced_by_.end() ? -1 : it->second;
    }
    // A Text Tokenizer after the Data Input `input_id`, reading its text and
    // label columns (the node's, unless given), opened once it is on the
    // canvas (Compile's and Data Input's "Add a Text Tokenizer", TOFIX129 B-8).
    void AddTextTokenizerAfter(int input_id, const std::string& text_column = {},
                               const std::string& label_column = {});
    // A node of `type` where the data of the Data Input `input_id` enters the
    // model: after the Data Loader reading it (its data output; the labels
    // keep their link), else after the input; opened once added (Resize and
    // audio feature nodes, TOFIX129 B-9). `column`: after the Data Loader's pin
    // that reads this column, when it has one.
    void AddModelInputStepAfter(int input_id, NodeType type, const std::string& column = {});
    // Opens the node's dialog at the start of the next canvas frame. A node
    // dialog uses this to open another node's: opening it at once replaces
    // the dialog that is still drawing (Properties keeps one).
    void RequestOpenNode(int node_id) { pending_open_node_id_ = node_id; }
    // A node of `type` reading the step's result beside what already reads
    // it, below the step (Data Studio's Data Validator: its output is an
    // issues table, not the rows, so it must not take over the step's links).
    // It never joins a recipe (each recipe step must lead to the recipe's
    // output): after a step inside one it reads the recipe's result
    // (BranchSource). Data Studio's Keep as Plot node adds Plots this way.
    void RequestBranchAfter(int step_id, NodeType type, std::map<std::string, std::string> parameters = {},
                            std::string name = {}) {
        PendingStepAfter request{step_id, type, false, std::move(name), {}, std::move(parameters)};
        request.branch = true;
        pending_steps_after_.push_back(std::move(request));
    }
    // As RequestStepAfter (`branch` false) or RequestBranchAfter, and the
    // result of `second_id` into the new node's second input (Linear Solve's
    // b, Linear Projection's Matrix; Tools > Linear Algebra, TOFIX129 D9).
    void RequestNodeAfter(int step_id, NodeType type, std::map<std::string, std::string> parameters, std::string name, bool branch,
                          int second_id) {
        PendingStepAfter request{step_id, type, false, std::move(name), {}, std::move(parameters)};
        request.branch = branch;
        request.second_source = second_id;
        pending_steps_after_.push_back(std::move(request));
    }
    // A guided step's checks as Check nodes right after it, in order (TOFIX148
    // D4; Prepare, the SQL Workbench and Properties): a collapsed recipe
    // holding the step opens first, since they are placed on the canvas.
    void RequestChecksAfter(int step_id, const std::vector<cyxwiz::guided::CheckNode>& checks);
    // The same with an empty guided SQL step.
    void RequestGuidedStepAfter(int step_id) { pending_steps_after_.push_back({step_id, NodeType::SQLQuery, true, {}, {}, {}}); }
    // The same with an SQL step running `query` (Data Studio's "Turn into SQL
    // step"), named `name`.
    void RequestSqlStepAfter(int step_id, std::string name, std::string query) {
        pending_steps_after_.push_back({step_id, NodeType::SQLQuery, false, std::move(name), std::move(query), {}});
    }
    // What a branch from `step_id` reads: the step, or, for a step inside a
    // recipe or group, its result: the subgraph node while collapsed, its
    // last step while expanded.
    int BranchSource(int step_id) const;
    // A node by id, also a step inside a collapsed recipe (its stored copy;
    // the canvas copy while expanded). Null when the graph has none.
    const MLNode* FindStep(int node_id) const;
    // Sets (and erases) parameters of a node or a collapsed recipe's step
    // (Data Studio's Prepare saves an SQL step's query this way), and renames
    // it when `name` is not empty, with an undo point. False when the graph
    // has no such node.
    bool SetStepParameters(int node_id, const std::map<std::string, std::string>& values,
                           const std::vector<std::string>& erase = {}, const std::string& name = {});

    // What pipeline runs registered for these nodes (their copies of the
    // data, their results): released now, or when the run in flight ends
    // (TOFIX160 P2; a Data Input's Unload uses it too).
    void ReleaseRunData(const std::set<int>& node_ids);

private:
    void ShowToolbar();
    // Studio nav (node_editor_toolbar.cpp, approved board 7): the graph menu,
    // the clear confirmation, and whether the graph changed since it was
    // saved or loaded.
    void DrawGraphMenu();
    void DrawClearConfirm();
    void UpdateUnsavedState();
    // Every State file the graph names, recipes' steps included, is kept
    // from deletion (KeepNamedFittedStateFiles): a run of part of the graph
    // does not see the node that names it.
    void KeepNamedStateFiles() const;
    nlohmann::json GraphDocumentJson();
    // The text of a saved-graph document as the unsaved check compares it
    // (same text settings for save and check), without what a data load
    // notes about this session; the fingerprint is its hash.
    static std::string ComparableText(nlohmann::json document);
    // The current graph's comparable text and fingerprint, or nullopt when it
    // cannot be captured (logged once per message).
    std::optional<std::string> GraphComparableText();
    std::optional<size_t> GraphFingerprint();
    std::string fingerprint_error_;
    size_t saved_fingerprint_ = 0;
    // The last save's or load's comparable text: when the mark appears, the
    // log names what differs from it (GraphDocumentChanges), so a change
    // nobody typed can be traced to what made it.
    std::string saved_text_;
    int fingerprint_baseline_frames_ = 2;  // take the baseline once a load settles
    double fingerprint_checked_at_ = -1.0;
    // The unsaved check runs only when something may have changed the graph.
    static bool UserInputEnded();
    bool unsaved_check_due_ = true;
    uint64_t unsaved_seen_revision_ = 0;
    uint64_t unsaved_seen_generation_ = 0;
    bool unsaved_ = false;
    uint64_t graph_generation_ = 0;
    bool clear_confirm_requested_ = false;
    void RenderNodes(cyxwiz::studio_canvas::Detail level, const cyxwiz::TrainingNodeProgress* active);
    HoverEvidence hover_evidence_;
    void RenderCanvasTooltip(const MLNode&, const NodePin*, const cyxwiz::TrainingNodeProgress*);
    void SyncPipelineExecutionVisualization();
    void RenderMinimap();
    // The strip along the canvas bottom: the counts, the selection and what
    // the canvas is doing (graph locked, the mode); TOFIX178 UI-1.
    struct CanvasFooter {
        std::string counts, selection, frozen, status;
        float height = 0.0f;
        bool stacked = false;
        bool locked = false;
    };
    CanvasFooter MeasureCanvasFooter(ImVec2 room) const;
    void RenderCanvasFooter(const CanvasFooter& footer);
    void FreezeSelectedNodes(bool freeze);
    void FreezeAllButLastLayers(size_t keep);
    void FreezeLayersLoadedFromFile();
    void UnfreezeAllLayers();
    void ApplyFreeze(const std::function<size_t(std::vector<MLNode>&)>& action, const std::string& what,
                     const std::string& nothing);
    void RenderFreezeMenuItems();
    void RenderFreezePopups();
    std::string FrozenTotalsText() const;
    bool freeze_last_popup_ = false;
    int freeze_keep_layers_ = 1;
    std::string freeze_message_;
    int toolbar_fold_level_ = -1;  // the bar's last fold, logged when it changes
    void CarryDockFromOldName();
    bool dock_carried_ = false;
    void DrawStudioDialogs();
    // "Save changes to e7_linear?" while a replacement waits (ConfirmReplaceUnsaved).
    void DrawReplaceQuestion();
    struct ReplaceQuestionState {
        std::string opening;
        std::function<void()> retry;
        std::string error;  // why the last Save did not save
    };
    std::optional<ReplaceQuestionState> replace_question_;
    bool replace_answered_ = false;  // an answered question's retry runs: it does not ask again
    // Actions > Save selection as pattern... (TOFIX178 4e): the dialog, and the
    // notice on the canvas after a save.
    void OpenSavePatternDialog();
    void DrawSavePatternDialog();
    void RenderSavedPatternNotice(float footer_height);
    // An empty canvas says how to start (TOFIX129 A3-3).
    void RenderEmptyCanvas(float footer_height);
    std::function<void()> open_nodes_panel_callback_;
    std::vector<StarterGraph> starter_graphs_;  // found once, on the first empty canvas
    // An example picked on the empty canvas, opened at the start of the next
    // frame: opening it while the canvas draws put nodes ImNodes had not seen
    // in front of the minimap, which crashed the Engine.
    std::string pending_example_path_;
    bool starter_graphs_found_ = false;
    void InsertFlatten();
    // Save and Save As from the Studio on an empty canvas say why nothing was written.
    bool save_refusal_pending_ = false;
    // The bar's menus (TOFIX129 A3): drawn from the bar, or as sections of
    // More when they fold into it.
    void DrawEditItems(int selected);
    void DrawViewItems();
    void DrawCodeItems();
    void DrawStepItems(bool compile, bool debug);
    void DrawFrameworkItems();
    // Zoom by one step around the canvas centre, so the view stays where it is.
    void ZoomAroundCentre(int direction);
    void SetModeFromBar(int mode);  // the mode chosen on the bar or in More
    // The line under the bar after Generate or Save as .py (A3-4).
    std::string code_result_;
    bool code_result_ok_ = false;
    void HandleInteractions();
    void ShowContextMenu();
    void ConfigureNode(int node_id);
    void ShowSingleNodeContextMenu();  // Node-specific context menu
    void ShowNodeDescriptionEditPopup();  // KNIME-style node description editor
    // Names a node or a canvas group (the node menu's Rename..., a group
    // header's double-click or Rename...).
    void ShowRenamePopup();

    // Helper functions
    unsigned int GetNodeColor(NodeType type);
    const char* GetNodeIcon(NodeType type);

    // Node management
    void AddNode(NodeType type, const std::string& name);
    // For NodeType::PluginCustom, `name` is the extension type id: the node can
    // be added while its extension is registered.
    bool CanAddNodeToGraph(NodeType type, const std::string& name = {}) const;
    // Compound edits (cut frame, move or replace step) already saved their own undo entry.
    void DeleteNodes(const std::set<int>& selected, bool save_undo);
    void ClearGraph();

    // Link management
    void CreateLink(int from_pin, int to_pin, int from_node, int to_node,
                    LinkType type = LinkType::TensorFlow);

    // Get visual color for a link based on its type
    ImU32 GetLinkColor(LinkType type) const;
    ImU32 GetLinkHoverColor(LinkType type) const;


    // Connection tracking for variadic pins
    int GetConnectionCount(int pin_id) const;
    std::vector<int> GetConnectedPins(int pin_id) const;
    bool IsPinFull(int pin_id) const;
    bool IsPinFull(const NodePin& pin) const;
    bool IsPinConnected(int pin_id) const;
    bool CanAcceptConnection(int pin_id) const;
    std::vector<NodeLink> GetLinksToPin(int pin_id) const;
    std::vector<NodeLink> GetLinksFromPin(int pin_id) const;
    const NodePin* FindPinById(int pin_id) const;
    // The pin and the node it is on; both null for an unknown id.
    std::pair<const MLNode*, const NodePin*> FindPinAndNode(int pin_id) const;
    // For a drop: also asks to insert a Flatten when that is what is missing.
    bool ValidateLink(int from_pin, int to_pin, std::string& error) const;
    // Every rule a new link has to keep: why it may not be made, or "". Only
    // looks, so a drag can ask it each frame. `to` can be a copy with an input
    // the graph does not have yet.
    std::string LinkRefusal(const MLNode& from, const NodePin& source, const MLNode& to, const NodePin& target) const;
    // The words when a link from output `from_pin` to input `to_pin` breaks
    // the State rules (fitted values reach only the State input of the same
    // kind of node, TOFIX253); "" when it keeps them.
    std::string StateLinkRefusalFor(int from_pin, int to_pin) const;
    // While a link is dragged: the refusal over a pin it cannot reach. After
    // a refused drop: the words on the canvas for a few seconds.
    void TrackLinkDrag();
    void RenderLinkRefusalNotice();
    int link_drag_pin_ = -1;            // the pin a link drag started at
    std::string link_refusal_text_;
    double link_refusal_until_ = 0.0;   // ImGui time the notice goes away

    // The free pin after the last named input, while the node can take one
    // more: drawn, never stored (its id: cyxwiz::FreeInputPinId).
    static bool ShowsFreeInputPin(const MLNode& node);
    static void RenderFreeInputPin(int node_id, float row_height);
    // What a link dropped on it gives: the node with one more input, or why the
    // link is refused. Only looks: a drag over the free pin shows the refusal.
    struct NewNamedInput {
        MLNode node;
        int next_pin_id = 0;
        std::string refusal;
    };
    NewNamedInput NewNamedInputFor(int from_pin, int to_node) const;
    // A link dropped on it: one more input with this link on its pin, as one
    // Undo step. Returns why it was refused, with nothing changed, or "".
    std::string LinkToNewNamedInput(int from_node, int from_pin, int to_node);
    void NamedInputsChanged();

    // Pin lookup optimization
    void RebuildPinLookup();
    void RebuildDataBoundaryPins(MLNode& node, bool legacy_contract);

    // File operations
    bool SaveGraph(const std::string& filepath);
    bool LoadGraphJson(const nlohmann::json& graph_json,
                       const std::string& source_description);
    void ShowSaveDialog();
    void ShowLoadDialog();
    // The Studio's Save / Save As (bar, graph menu, Ctrl+S): on an empty canvas
    // they say why nothing was written (File > Save saves the project quietly).
    void SaveFromStudio();
    void SaveAsFromStudio();
    // Writes a copy of the graph file where the user picks; the open file stays.
    void ExportGraphCopy();

    // Code generation (the bar's Code menu): into a Script Editor tab, or a
    // .py file the user picks; either way the line under the bar says what
    // was written where.
    void GenerateCodeIntoEditor();
    void SaveCodeAsPython();
    // Why the graph cannot be turned into code now; empty when it can.
    std::string CodeProblem();
    bool ValidateGraph(std::string& error_message);

    // Unified Canvas Phase 4.2: Helper for node type names
    std::string GetNodeTypeName(NodeType type) const;

    // Shape validation (non-blocking warnings)
    std::vector<ValidationWarning> ValidateShapes();
    bool Is4DOutputNode(NodeType type) const;
    // Of those, the ones that give a sequence, [batch, steps, channels].
    static bool GivesSteps(NodeType type);
    bool Expects2DInput(NodeType type) const;

    // Graph validation helpers
    bool HasCycle();
    bool AllNodesReachable();
    bool HasInputNode();
    bool HasOutputNode();

    // Undo/Redo system
    void SaveUndoState();
    GraphSnapshot CaptureSnapshot() const;
    void CaptureGraphContents(GraphSnapshot& snapshot) const;
    void ExchangeHistory(std::vector<GraphSnapshot>& from, std::vector<GraphSnapshot>& to);
    void PushUndoSnapshot(GraphSnapshot snapshot);
    // Undo / Redo: put back a snapshot's frames and groups, and end any
    // frame drag, resize or edit that pointed at the replaced ones.
    void SwapFramesAndGroups(GraphSnapshot& snapshot);
    // A loaded graph starts its own history: undo never brings back the graph
    // that was on the canvas before, under the new graph's file name.
    void ForgetUndoHistory() {
        undo_stack_.clear();
        redo_stack_.clear();
    }
    void Undo();
    void Redo();
    bool CanUndo() const { return !undo_stack_.empty(); }
    bool CanRedo() const { return !redo_stack_.empty(); }

    // Clipboard operations
    void SelectAll();
    void ClearSelection();
    void DeleteSelected();
    void CopySelection();
    void CutSelection();
    void PasteClipboard();
    // These nodes (and the links between them) to the clipboard; false when
    // they cannot be copied (a subgraph).
    bool CopyNodes(const std::vector<int>& node_ids);
    // A frame with the nodes inside it; Cut also removes them.
    void CopyFrame(int frame_id);
    void CutFrame(int frame_id);
    std::vector<int> NodesInsideFrame(const CanvasFrame& frame) const;
    void DuplicateSelection(int context_node = -1);

    // The free spot nearest the middle of the view for something of `size`
    // (grid units); the default is a node's box with its labels and pins.
    static constexpr ImVec2 kNodeFootprint{140.0f, 110.0f};
    static constexpr ImVec2 kNoteSize{200.0f, 100.0f};
    ImVec2 FindEmptyPosition(ImVec2 size = kNodeFootprint);

    // Keyboard shortcuts
    void HandleKeyboardShortcuts();
    void FrameSelected();
    void FrameAll();
    // Pans (and for FrameNodes zooms, at most to 100%) so grid-space points
    // sit in the middle of the canvas at the current zoom.
    void CenterViewOn(ImVec2 grid_point);
    // Centres the view on a box (grid space) that is not fully on screen: a node
    // or note placed in a free spot off the visible area stays in sight.
    void RevealIfOffScreen(ImVec2 grid_min, ImVec2 size);
    void FrameNodes(const std::vector<int>& node_ids);

    // Search functionality
    void ShowSearchBar();
    void UpdateSearchResults();
    void NavigateToMatch(int direction);  // +1 = next, -1 = previous
    void OpenFindBar();
    void CloseFindBar();
    bool search_focus_requested_ = false;  // the find field takes the keyboard next frame
    // The grid point under a screen point (from the canvas origin, its panning and the zoom).
    ImVec2 GridAt(ImVec2 screen) const;

    // Node add search (top-right search box for quick node creation)
    void ShowNodeAddSearch(float canvas_footer_height);
    void InitializeSearchableNodes();
    void UpdateNodeAddSearchResults();
    static int FuzzyMatch(const std::string& pattern, const std::string& str);  // Returns match score (0 = no match)

    // Alignment and distribution tools
    void AlignSelectedNodes(AlignmentType type);
    void DistributeSelectedNodes(DistributeType type);
    void AutoLayoutSelection();

    // Node grouping
    void CreateGroupFromSelection(const std::string& name);
    void DeleteGroup(int group_id);
    void UngroupSelection();
    void RenderGroups();
    void RenderFrames();
    NodeGroup* FindGroupContainingNode(int node_id);

    // Frame management
    void AddFrameAt(const ImVec2& canvas_position);
    void DeleteFrame(int frame_id);
    // The mouse is over a node (ImNodes' hover at the end of the previous
    // frame): frames and group headers drawn under the nodes leave its
    // clicks to the node.
    bool MouseOverNode() const { return node_hovered_last_frame_; }
    const std::vector<CanvasFrame>& GetFrames() const { return frames_; }

    // Annotation rendering and interaction
    void RenderAnnotations();
    void RenderAnnotationEditPopup();
    void RenderNoteMenu();          // right-click on a note: Edit, Minimise, Delete
    void DeleteNote(int note_id);   // undoable
    void HandleAnnotationInteraction();
    void ShowAnnotationContextMenu(int annotation_id);
    void ShowAnnotationEditPopup();

    // Subgraph encapsulation
    void CreateSubgraphFromSelection(const std::string& name);
    void ExpandSubgraph(int node_id);
    void CollapseSubgraph(int node_id);
    void ToggleSubgraphExpansion(int node_id);
    bool IsSubgraphNode(int node_id) const;
    SubgraphData* GetSubgraphData(int node_id);
    bool IsPreparationRecipeNode(int node_id) const;
    // Marks a subgraph as a Preparation Recipe after validating the recipe
    // contract, or turns it back into a visual group. Returns false and shows
    // the reason when the subgraph does not qualify.
    bool SetSubgraphPreparationRecipe(int node_id, bool recipe);
    bool IsSubgraphMember(int node_id) const;
    void DropGoneBoundaryPins(std::vector<std::string>& removed_links);  // adds those it removed

    const MLNode* FindNodeById(int node_id) const;
    MLNode* FindNodeById(int node_id);  // Non-const version

    // Helper for code generation with variadic inputs
    std::vector<int> GetInputNodeIds(int node_id) const;
    bool IsMergeNode(NodeType type) const;
    bool HasMergeNodes() const;

    bool show_window_;

    // Node graph state
    std::vector<MLNode> nodes_;
    std::vector<NodeLink> links_;
    int next_node_id_;
    int next_pin_id_;
    int next_link_id_;

    // Pin lookup optimization - O(1) pin ID -> (node*, pin*) mapping
    std::unordered_map<int, std::pair<MLNode*, NodePin*>> pin_lookup_;

    // Pin state (node_id → NodePinState). Set by Compile/Train, cleared on graph change.
    std::unordered_map<int, NodePinState> node_pin_state_;
    uint64_t validation_clears_ = 0;

    // UI state
    bool show_context_menu_;
    int context_menu_node_id_;  // -1 if clicking on canvas
    int selected_node_id_;  // Currently selected node for properties panel (-1 = none)
    cyxwiz::CodeFramework selected_framework_;  // Current code generation framework
    ExecutionMode execution_mode_;      // Unified Canvas Phase 2: Current execution mode

    // ImNodes editor context
    ImNodesEditorContext* editor_context_;

    // Script editor for code output
    cyxwiz::ScriptEditorPanel* script_editor_;

    // Properties panel for node selection display
    Properties* properties_panel_;

    // Current file path for save/load
    std::string current_file_path_;
    const cyxwiz::LiveGraphCompile* live_compile_ = nullptr;
    cyxwiz::studio_toolbar::DebugInputs local_debug_status_;
    bool require_debug_before_train_ = false;
    std::function<void()> open_debugger_callback_;

    // Deferred node addition (to avoid modifying nodes_ while ImNodes is rendering)
    // A queued node's position meaning "the free spot nearest the middle of
    // the view", found when it is created (FindEmptyPosition).
    static constexpr ImVec2 kPlaceInFreeSpot{-99999.0f, -99999.0f};
    struct PendingNode {
        PendingNode(
            NodeType type_value,
            std::string name_value,
            ImVec2 position_value,
            std::unordered_map<std::string, std::string>
                initial_parameters_value = {})
            : type(type_value),
              name(std::move(name_value)),
              position(position_value),
              initial_parameters(std::move(initial_parameters_value)) {}

        NodeType type;
        std::string name;
        ImVec2 position;  // Grid space position where node should be created
        std::unordered_map<std::string, std::string> initial_parameters;
        bool select = true;               // and show it, when it is off the screen
        bool open_configuration = false;  // open the node's dialog once it exists
        // A node of this type reading it, added to its right and linked.
        std::optional<NodeType> then_type;
        std::string then_name;
    };
    std::vector<PendingNode> pending_nodes_;
    ImVec2 context_menu_pos_;  // Mouse position when context menu was opened (grid space)

    // Training callback
    TrainCallback train_callback_;
    TrainCallback run_test_callback_;

    // Compile callback (dry-run GraphCompiler::Compile and show result popup)
    CompileCallback compile_callback_;

    // Local Debug callback (runs one forward + backward pass on synthetic data)
    DebugCallback debug_callback_;

    // Opens Make a Python node
    std::function<void()> open_python_node_maker_callback_;
    std::function<void(int group)> make_python_term_callback_;
    OpenPluginManagerCallback open_plugin_manager_callback_;
    std::function<void(const std::string& page)> open_preferences_callback_;
    std::function<void()> open_project_callback_;

    // Of the Data Inputs whose dialog looked at Kaggle or Hugging Face, by node id
    std::map<int, std::shared_ptr<HubSourceSession>> hub_sources_;

    // Open Studio Debugger callback (opens StudioDebuggerPanel)
    OpenStudioDebuggerCallback open_studio_debugger_callback_;

    // Explain selected node in Studio Debugger.
    ExplainNodeCallback explain_node_callback_;
    void PublishNodeSelection(const MLNode* node, studio_cards::PanelAction action);
    NodeSelectedCallback node_selected_callback_;
    int info_node_id_ = -1;   // the selection last seen
    int info_shown_id_ = -1;  // the node last sent to node_selected_callback_
    NodeType info_shown_type_ = NodeType::Dense;  // and its type: a loaded graph reuses ids
    std::string info_shown_extension_;

    // Deferred focus request so sidebar actions never touch ImNodes outside
    // the live editor render scope.
    int pending_focus_node_id_ = -1;
    std::vector<int> pending_show_nodes_;  // ShowNodes, applied in the next canvas frame
    // An expanded subgraph selected by its frame header (TOFIX147): shown in
    // Properties while no canvas node is selected.
    int frame_selected_subgraph_id_ = -1;
    // The node under the pointer before the left button went down. ImNodes
    // reports no hovered node in the press frame (the press activates an
    // item), so a double-click is matched against this one.
    int node_under_press_ = -1;
    int open_on_release_ = -1;   // double-clicked: opens when the button comes up, unless it was dragged
    int right_press_node_ = -1;  // the right button went down on it: dragged, or its menu on release
    // Only the layout is captured on press. Fill the graph contents on a move.
    std::optional<GraphSnapshot> press_snapshot_;
    uint64_t press_snapshot_generation_ = 0;
    // The last frame the canvas was drawn: after a gap a press begun before
    // it is over (its release was not seen).
    int canvas_drawn_frame_ = -1;
    // A left press on the canvas has ended: a node move it made is one undo step.
    void FinishCanvasPress();
    // The canvas was hidden during a press: every drag it began ends where
    // it is, as on a release, and a move it made stays one undo step.
    void EndPressCanvasMissed();
    struct PendingSubgraphRequest {
        int subgraph_id = -1;
        SubgraphRequest request = SubgraphRequest::Expand;
        int step_id = -1;
        int frames_to_wait = 0;  // newly expanded steps are drawn before they can be selected
        bool raise = true;       // ShowStep brings CyxWiz Studio forward
    };
    PendingSubgraphRequest pending_subgraph_request_;
    // Nodes an Expand moved right to make room for the frame, by subgraph;
    // Collapse moves them back when they are still where Expand put them.
    struct RoomMove {
        int id = -1;
        ImVec2 from, to;
    };
    std::map<int, std::vector<RoomMove>> room_made_;
    void ApplySubgraphRequest();
    struct PendingStepAfter {
        int after = -1;  // the step it follows
        NodeType type = NodeType::SQLQuery;
        bool guided = false;  // SQL: an empty guided step, else `query`
        std::string name;     // "" : the default name
        std::string query;    // SQL: its query
        std::map<std::string, std::string> parameters;  // over the node's defaults
        bool branch = false;  // RequestBranchAfter: a new reader, the step's links stay
        bool open_dialog = false;  // open the new node's dialog once it is added
        int second_source = -1;    // the node whose result goes into the new node's second input
        int output = -1;           // the output pin of `after` it reads; -1: the first
    };
    // The link from `request.second_source`'s result into `step`'s second input (none when unset).
    void LinkSecondInput(const PendingStepAfter& request, const MLNode& step);
    std::vector<PendingStepAfter> pending_steps_after_;
    static constexpr int kRemoveStep = -2;
    struct PendingStepMove {
        int step = -1;
        int after = kRemoveStep;  // the step it goes after; kRemoveStep: taken out
        int output = -1;          // the output pin of `after` it reads; -1: the first
    };
    std::vector<PendingStepMove> pending_step_moves_;
    void MoveOrRemoveStep(const PendingStepMove& move);
    struct PendingReplacement {
        int step = -1;
        NodeType type = NodeType::SQLQuery;
        std::map<std::string, std::string> parameters;
    };
    std::vector<PendingReplacement> pending_replacements_;
    std::map<int, int> replaced_by_;  // old node -> the node that replaced it
    int last_added_step_ = -1;
    void ReplaceStep(const PendingReplacement& request);
    void ApplyStepAfterInsert();
    int pending_open_node_id_ = -1;
    void InsertStepAfter(const PendingStepAfter& request);
    // A node to select once ImNodes has drawn it (a new node is dropped from
    // the selection before its first frame).
    struct DeferredFocus {
        int node_id = -1;
        int frames = 0;
    };
    DeferredFocus deferred_focus_;

    // A training run: the canvas shows it (training_flow_canvas)
    std::atomic<bool> is_training_{false};
    std::function<bool()> graph_preparation_busy_callback_;
    std::function<bool()> training_data_loading_callback_;

    std::unique_ptr<TrainingFlowCanvas> training_flow_;
    // The run and the graph onto the canvas, once a frame before it draws
    // (defined in training_flow_canvas.cpp)
    void UpdateTrainingFlow();

    // Zoom state
    float zoom_ = 1.0f;
    ImVec2 canvas_size_ = ImVec2(800.0f, 600.0f);  // the node canvas, read each frame
    ImVec2 canvas_origin_ = ImVec2(0.0f, 0.0f);    // its top-left corner on the screen

    // Minimap state
    bool show_minimap_ = true;
    ImVec2 minimap_size_ = ImVec2(180.0f, 140.0f);  // Size of minimap in pixels
    bool minimap_navigating_ = false;  // Is user dragging to navigate within minimap
    ImVec2 minimap_screen_min_;        // Screen-space bounds of minimap (for input blocking)
    ImVec2 minimap_screen_max_;        // Screen-space bounds of minimap (for input blocking)
    bool mouse_over_minimap_ = false;  // True when mouse is over minimap window

    // Minimap position options
    enum class MinimapPosition { TopLeft, TopRight, BottomLeft, BottomRight };
    MinimapPosition minimap_position_ = MinimapPosition::BottomRight;

    // Undo/Redo state
    std::vector<GraphSnapshot> undo_stack_;
    std::vector<GraphSnapshot> redo_stack_;
    static constexpr size_t MAX_UNDO_LEVELS = 50;

    // Clipboard state
    ClipboardData clipboard_;
    std::vector<int> selected_node_ids_;  // Multi-selection support
    ImVec2 paste_offset_ = ImVec2(50.0f, 50.0f);  // Offset for pasted nodes

    // Adds nodes and the links between them under new node, pin and link ids
    // (positions keyed by the old node id); returns old id -> new id.
    std::map<int, int> AddWithFreshIds(const std::vector<MLNode>& nodes, const std::vector<NodeLink>& links,
                                       const std::map<int, ImVec2>& positions);
    // Empties the canvas (nodes, links, groups, notes, the data they
    // registered); the caller has checked CanReplaceGraph and saved undo.
    void ResetGraphContents();

    // Deferred position setting (for nodes created outside render context)
    std::map<int, ImVec2> pending_positions_;  // node_id -> position
    int pending_positions_frames_ = 0;  // Number of frames to keep applying positions (needed for ImNodes)

    // Cached node positions (updated each frame inside BeginNodeEditor/EndNodeEditor scope)
    // Used by FindEmptyPosition() which may be called outside the editor scope
    std::map<int, ImVec2> cached_node_positions_;
    // The nodes ImNodes drew this frame (filled with the cache inside the
    // editor scope; Undo / Redo also write the cache, for nodes ImNodes has
    // not seen yet). The minimap asks ImNodes only about these.
    std::unordered_set<int> placed_this_frame_;

    // Auto-insert Flatten dialog state
    bool show_auto_insert_flatten_dialog_ = false;
    int pending_flatten_from_node_ = -1;
    int pending_flatten_to_node_ = -1;
    int pending_flatten_from_pin_ = -1;
    int pending_flatten_to_pin_ = -1;

    // Shape inference engine and validation warnings
    std::vector<ValidationWarning> validation_warnings_;

    // Deferred clear flag (to call ImNodes clear inside BeginNodeEditor scope)
    bool pending_clear_imnodes_ = false;

    // Flag to recreate ImNodes editor context (full reset)
    bool pending_context_reset_ = false;
    // Undo and Redo keep the canvas where it was across that reset; a cleared
    // or loaded graph starts from the origin.
    bool pending_context_keep_view_ = false;

    // UI-owned rejection feedback, rendered even when the Studio tab is hidden.
    bool graph_busy_dialog_pending_ = false;
    std::string graph_busy_message_;
    // Why a pipeline or recipe action could not proceed (same rendering rule).
    bool pipeline_notice_pending_ = false;
    std::string pipeline_notice_;
    void ShowPipelineNotice(std::string message);
    // Why a graph file was not opened (a retired node, a damaged file): the
    // load paths below record it, LoadGraph(path) shows it (it was only a
    // Console line).
    std::string load_error_;
    bool load_refusal_pending_ = false;
    std::string load_refusal_;
    struct GraphFile;
    uint64_t graph_open_request_ = 0;
    std::weak_ptr<cyxwiz::AsyncTask> graph_read_task_;
    bool ApplyGraphFile(const GraphFile& file);
    bool RefuseGraphOpen(const std::string& filepath, const std::string& reason);
    // `only` (optional): the node ids this run executes, for a partial run.
    bool SubmitDataPipelineJson(nlohmann::json pipeline_json, const std::set<int>* only = nullptr);
    // The executable pipeline document for this graph (recipes lowered, Plot
    // nodes left out); `recipe_steps` receives recipe -> step ids when given.
    bool BuildDataPipelineJson(nlohmann::json& out, std::map<int, std::vector<int>>* recipe_steps,
                               std::string& error) const;
    // Recipe node -> its step node ids for the pipeline run in flight; the
    // executor reports step states, the recipe node shows their roll-up.
    std::map<int, std::vector<int>> recipe_step_ids_;
    void RollUpRecipeExecutionStates();

    // Search state (Ctrl+F for existing nodes)
    SearchState search_state_;

    // Node add search state (top-right search box)
    NodeAddSearchState node_add_search_;
    std::vector<SearchableNode> all_searchable_nodes_;       // All available nodes for search
    std::vector<std::pair<int, SearchableNode*>> filtered_nodes_;  // Filtered results with scores
    bool searchable_nodes_initialized_ = false;
    // Extension registry generation the list was built from; a plugin loaded
    // or unloaded later rebuilds it.
    uint64_t searchable_nodes_extension_generation_ = 0;

    // Unified Canvas Phase 3: Context menu search filter
    char context_menu_search_[256] = "";
    std::map<NodeCategory, std::vector<std::pair<NodeType, std::string>>> nodes_by_category_;
    bool nodes_by_category_initialized_ = false;

    // Node groups
    std::vector<NodeGroup> groups_;
    int next_group_id_ = 1;

    float create_group_color_[4] = {0.2f, 0.5f, 0.8f, 0.3f};
    bool group_right_clicked_ = false;  // Prevents canvas menu when a group header is right-clicked
    bool node_hovered_last_frame_ = false;

    // Rename popup: a node or a group, by id
    enum class RenameTarget { None, Node, Group };
    RenameTarget rename_target_ = RenameTarget::None;
    int rename_id_ = -1;
    char rename_buffer_[256] = "";
    void BeginRename(RenameTarget target, int id, const std::string& current);

    // Canvas annotations (KNIME-style sticky notes)
    std::vector<CanvasAnnotation> annotations_;
    int next_annotation_id_ = 1;
    int selected_annotation_id_ = -1;
    int hovered_note_id_ = -1;   // the note under the mouse this frame (RenderAnnotations)
    int note_menu_id_ = -1;      // the note a right-click opened the note menu on
    bool open_note_menu_ = false;
    void FinishNotePress();
    ImVec2 note_press_position_{0.0f, 0.0f};
    int dragging_annotation_id_ = -1;
    ImVec2 annotation_drag_offset_ = ImVec2(0, 0);
    bool editing_annotation_ = false;
    int editing_annotation_id_ = -1;
    char annotation_edit_title_[256] = "";
    char annotation_edit_content_[2048] = "";

    // Canvas frames (visual organization boxes - drag from Node Browser)
    std::vector<CanvasFrame> frames_;
    int next_frame_id_ = 1;
    int selected_frame_id_ = -1;
    int dragging_frame_id_ = -1;
    int resizing_frame_id_ = -1;
    ImVec2 frame_drag_offset_ = ImVec2(0, 0);
    bool editing_frame_ = false;
    int editing_frame_id_ = -1;
    char frame_edit_title_[256] = "";
    char frame_edit_desc_[1024] = "";
    bool frame_right_clicked_ = false;  // Prevents canvas menu when frame is right-clicked

    // KNIME-style node dragging (icon-only drag to avoid pin-drag moving the node)
    int dragging_knime_node_id_ = -1;
    ImGuiMouseButton node_drag_button_ = ImGuiMouseButton_Left;
    // Task nodes: the term picked on each (by node id). A row clicked on the
    // canvas is picked when the next frame starts: Properties, drawn after the
    // canvas, still shows the term it had in this frame, so a number typed
    // there and not yet entered is kept and not dropped with its field.
    std::map<int, int> task_term_selected_;
    int task_row_clicked_node_ = -1;
    int task_row_clicked_ = -1;
    // "+ Add a term": the node the row was pressed on, and the node it was
    // released on without a drag (with the frame, so the request can lapse)
    int task_add_pressed_node_ = -1;
    int task_add_request_node_ = -1;
    int task_add_request_frame_ = 0;
    // ReplaceWithEditedGraphNextFrame: the graph to put in place when the next frame starts
    struct PendingEditedGraph {
        std::vector<MLNode> nodes;
        std::vector<NodeLink> links;
        std::map<int, ImVec2> places;
        std::string what;
    };
    std::optional<PendingEditedGraph> pending_edited_graph_;
    ImVec2 knime_drag_offset_ = ImVec2(0, 0);

    // KNIME-style: Node description editing
    bool editing_node_description_ = false;
    int editing_node_id_ = -1;
    char node_description_buffer_[1024] = "";
    int right_clicked_node_id_ = -1;  // Node that was right-clicked

    // KNIME-style: Per-node display options (stored in node parameters)
    // show_name: "true" or "false" - whether to show name below node
    // show_description: "true" or "false" - whether to show description below node
    // Use GetNodeDisplayOption() and SetNodeDisplayOption() to access

    // Workflow description (shown in CyxWiz Studio section)
    char workflow_description_[2048] = "";

    // Subgraph data storage
    std::vector<SubgraphData> subgraphs_;

    // ===== Graph Simulation State =====
    cyxwiz::GraphSimulationSession simulation_session_;
    // The plugins whose nodes the current run evaluates: stopping one of
    // them stops the run first.
    std::set<std::string> simulation_plugins_;
    std::function<void()> simulation_started_callback_;

    void OnRunSimulation();
    void OnStopSimulation();

    // ===== RL Training State =====
    std::shared_ptr<cyxwiz::TrainingDashboardPanel> rl_dashboard_;
    int rl_rules_node_ = -1;  // the Environment node whose rules were asked for; -1: the one trained on
    void EnsureRLDashboard();

    // Plot nodes (TOFIX134 P2): the result lane and one Plot window per
    // opened Plot node (node_editor_plot.cpp).
    std::shared_ptr<cyxwiz::plot::PlotNodeLane> plot_lane_;
    std::map<int, std::shared_ptr<cyxwiz::plot::PlotWindow>> plot_windows_;
    std::map<int, uint64_t> plot_window_data_versions_;
    // The Plot window that stepped aside for a node's dialog it opened; it
    // comes back when the dialog closes (-1: none).
    int plot_waiting_for_dialog_ = -1;
    void OpenPlotNode(int node_id);
    void RenderPlotNodes();
    void DrawPlotNodeStatus(const MLNode& node);
    void DrawPlotNodeHeader(int node_id);
    void PlotNodeInput(int plot_id, int source_id);
    PlotLaneGraph plot_lane_graph_;  // PlotGraph
    // Dashboard nodes (TOFIX134 P3): the same lane, one Dashboard window each.
    std::map<int, std::shared_ptr<cyxwiz::dashboard::DashboardWindow>> dashboard_windows_;
    std::map<int, uint64_t> dashboard_data_versions_;
    std::function<void(const std::string&)> open_data_studio_profile_;
    std::function<void(const std::string&, bool)> open_data_studio_images_;
    std::function<void(const std::string&)> open_pattern_;
    struct SavePatternState {
        bool open_request = false;
        std::vector<int> selected;     // the nodes chosen when the dialog opened
        char name[128] = "";
        char description[1024] = "";
        int category = 0;              // index into the dialog's category list
        std::string error;             // why the last Save failed
        std::string saved_id;          // the notice after a save
        std::string saved_text;
        double saved_until = 0.0;      // ImGui time the notice goes away
    } save_pattern_;
    std::function<void(const std::string&, const std::string&)> open_data_studio_query_;
    void OpenDashboardNode(int node_id);
    // The Data Input node whose dataset this is (its ds_datainput_<id> or dataset_name), or -1.
    int DataInputOf(const std::string& dataset) const;
    struct PendingDashboardWidget {
        int node_id = 0;
        std::string dataset;
        std::shared_ptr<cyxwiz::dashboard::WidgetSpec> widget;
    };
    std::vector<PendingDashboardWidget> pending_dashboard_widgets_;
    void ApplyPendingDashboardWidgets();
    void RenderDashboardWindows();
    void LeaveDashboards();  // what a Samples widget plays stops
    // The Engine's PPO run of an RL graph (TOFIX195 S4.3), started by Train
    std::unique_ptr<cyxwiz::rl::RLTrainingRun> rl_run_;
    // Watching the run while it trains (TOFIX212 P5): the dashboard's choice.
    // Declared after rl_run_, so it stops before the run goes.
    std::unique_ptr<cyxwiz::rl::TrainingWatch> rl_watch_;
    int rl_watch_mode_ = 0;
    int rl_watch_every_ = 20;
    bool rl_run_reported_ = true;  // its end is on the dashboard
    std::string rl_status_ = "PPO starting";  // the toolbar's line while it runs ("SAC ..." for SAC)
    cyxwiz::rl_device::RunDevice rl_run_device_;  // the run's device, once its preflight is done
    std::string rl_compute_path_;                  // how the run computes, as its updates report it
    std::string rl_missing_provider_;              // the provider whose absence put it on ArrayFire, with its fix
    std::string rl_device_suffix_;   // " · CPU" once the run's device is known
    std::string rl_device_tooltip_;  // its full route, on hover
    bool rl_device_shown_ = false;
    void PollRLTraining();
    // The dashboard was told that the training ended, while the run still
    // compares its best policy with its last one
    bool rl_run_end_shown_ = false;
    // What a run keeps on disk (TOFIX262 RL-3): where the graph's runs are
    // written, and the graph's last run when that was cut off (the dashboard's card)
    std::filesystem::path RLRunsFolder() const;
    std::unique_ptr<cyxwiz::rl_keeping::CutOff> rl_cut_off_;
    std::string rl_cut_off_message_;              // why the card's last action did not work
    std::filesystem::path rl_cut_off_dismissed_;  // "Not now": that run is not offered again until a graph is opened
    uint64_t rl_cut_off_generation_ = 0;          // the graph (graph_generation_) it was last looked for
    bool rl_cut_off_waits_ = false;               // the graph did not compile at the last look (a plugin still to load)
    uint64_t rl_cut_off_environments_ = 0;        // the environment registry's changes at the last look
    void RefreshRLCutOff(bool show);
    // The run's policy (the one it kept, or the one chosen since) is the one to play, save and evaluate
    void TakeRLRunPolicy(bool play);
    std::function<void(const std::filesystem::path&)> resume_rl_run_callback_;
    std::function<void()> open_resume_runs_callback_;
    std::function<std::string()> training_blocker_callback_;
    // The trained policy (TOFIX195 S5): of the last run, or loaded from a
    // .cyxmodel (rl_policy_file_: its file name; empty for the run's)
    std::shared_ptr<cyxwiz::rl::TrainedPolicy> rl_policy_;
    std::string rl_policy_file_;
    std::filesystem::path rl_policy_path_;  // the whole path of rl_policy_file_
    bool rl_policy_from_run_ = false;  // the policy is the last run's (not an earlier run's or a file's)
    std::string rl_policy_message_;  // the last Save / Load outcome, for Properties
    std::unique_ptr<cyxwiz::PolicyPlaybackPanel> rl_playback_;

    // ===== Unified Canvas Phase 2: Data Pipeline Execution =====
    std::shared_ptr<cyxwiz::AsyncTask> pipeline_task_;
    std::shared_ptr<cyxwiz::PipelineExecutionTracker> pipeline_execution_tracker_;
    // The executor of the run in flight or last run; its facts are copied
    // into node_run_facts_ while it runs and once when it ends.
    std::shared_ptr<cyxwiz::PipelineExecutor> pipeline_executor_;
    // What the runs registered for nodes that left the graph (TOFIX160 P2):
    // released now, or when the run in flight ends (ReleaseRunData, public).
    void ReleaseAllRunData();
    void ApplyPendingRunRelease();
    // After undo / redo swapped the graph (TOFIX160 P3): datasets no Data
    // Input names any more are unregistered (with their run data), and a
    // restored Data Input whose data is gone reads Not loaded.
    void SyncDataAfterSwap(const std::vector<MLNode>& before, const std::vector<SubgraphData>& collapsed = {});
    // After nodes left the graph: the next node can take the id of one that is
    // gone, but not its Kaggle or Hugging Face source. A download that runs
    // goes on.
    void ForgetGoneHubSources();
    std::set<int> pending_run_release_;
    bool pending_run_release_all_ = false;
    // Executors replaced while their run was in flight (a new run started):
    // when each ends, what it registered goes, except the names the current
    // executor also owns (the same node ids).
    std::vector<std::shared_ptr<cyxwiz::PipelineExecutor>> retired_executors_;
    bool pipeline_facts_final_ = true;
    // What the last canvas run's training table was made from, taken when it
    // was submitted (held_training_input.h).
    cyxwiz::TrainingInputRunStart pipeline_run_start_;
    // The run's step figures read so far, and the step that sent them.
    WordVectorFeed word_vector_feed_;
    size_t figures_read_ = 0;
    int figures_node_ = -1;
    std::string figures_node_name_;
    bool figures_ended_ = false;
    void FeedWordVectorRuns(const cyxwiz::TaskInfo& task_info);
    std::map<int, cyxwiz::PipelineNodeRunFacts> node_run_facts_;
    std::map<int, uint64_t> run_settings_hash_;  // each run node's NodeRunSettingsHash when its run was asked
    // Lifetime token for background work this editor owns; destroying the
    // editor cancels that work and discards its pending UI delivery.
    std::shared_ptr<const void> task_owner_token_ = std::make_shared<int>(0);
    bool pipeline_execution_active_ = false;
    ExecutionContext execution_context_;

    // ===== Unified Canvas Phase 6: Execution Visualization =====
    std::map<int, NodeExecutionState> node_execution_states_;  // Node ID -> execution state
    std::map<int, std::string> node_execution_errors_;         // Node ID -> error message
    int currently_executing_node_id_ = -1;                     // Node currently being executed
    float execution_pulse_time_ = 0.0f;                        // Animation time for pulsing effect

    // Scripting engine: RL metrics scripts report (pycyxwiz.rl_update_metric)
    scripting::ScriptingEngine* scripting_engine_ = nullptr;
public:
    void SetScriptingEngine(scripting::ScriptingEngine* engine) { scripting_engine_ = engine; }

    // Train on an RL graph: the Engine's PPO on a worker, metrics on the RL
    // Training Dashboard. False with the reason while one runs. `resume`: the
    // folder of a run to go on with (Train > Resume a run..., or the
    // dashboard's card of a run that was cut off); empty: a new run.
    bool StartRLTraining(std::shared_ptr<const cyxwiz::RLTrainingConfiguration> config, std::string& error,
                         const std::filesystem::path& resume = {});
    bool IsRLTrainingActive() const;
    // Why no training may start while the canvas's RL run is active: it
    // trains, or it compares its two policies. Empty when it is not active.
    std::string RLTrainingBusyReason() const;
    // The canvas holds an RL learner (PPO, SAC, TD3 or DQN): Train > Resume a run... lists RL runs
    bool HasRLLearner() const;
    // The RL runs the graph's checkpoints folder holds, against the graph on the canvas now
    cyxwiz::ResumeRunList RLRunsToResume();
    // The dashboard's card of a run that was cut off goes through the window
    // that owns Train: Resume (with the run's folder) and Other runs...
    void SetResumeRLRunCallback(std::function<void(const std::filesystem::path& run_folder)> callback) {
        resume_rl_run_callback_ = std::move(callback);
    }
    void SetOpenResumeRunsCallback(std::function<void()> callback) { open_resume_runs_callback_ = std::move(callback); }
    // Why that window would not start a training now (another runs, a test, a search), as a sentence;
    // empty when it would. The card's Resume says it.
    void SetTrainingBlockerCallback(std::function<std::string()> callback) {
        training_blocker_callback_ = std::move(callback);
    }
    // Train > RL Training Dashboard: shows the dashboard (with no run it says how to start one)
    void ShowRLDashboard();
    // Its Task rules tab, for this Environment node
    void ShowRLTaskRules(int environment_node_id);
    void StopRLTraining();
    // The canvas's RL run as the Train menu's entries see it, and what Pause
    // Training and Resume Training do to it (nothing while it compares its
    // two policies: only Stop ends that)
    struct RLRunState {
        bool active = false;
        bool paused = false;
        bool waiting = false;            // for its GPU: it has not started, so Stop only
        bool comparing = false;
        bool keeps_checkpoints = false;  // its Stop saves a resume checkpoint
        bool off_policy = false;         // SAC, TD3 or DQN: it stops after a step, PPO after an update
    };
    RLRunState RLRun() const;
    void PauseRLTraining();
    void ResumeRLTraining();

    // The trained RL policy (TOFIX195 S5): play it, save it, load one.
    bool HasRLPolicy() const { return rl_policy_ != nullptr; }
    std::string RLPolicyLine() const;
    const std::string& RLPolicyMessage() const { return rl_policy_message_; }
    bool PlayRLPolicy(std::string& error);
    // Asks where (a file dialog). False with an empty error when cancelled.
    bool SaveRLPolicy(std::string& error);
    // Loads a saved policy to play (Open Model File).
    bool LoadRLPolicy(const std::string& path, std::string& error);
    // A file dialog, then the policy, which must fit the open graph
    // (the learner node's Load policy...).
    bool ChooseRLPolicyForGraph(std::string& error);

private:
    studio_cards::PanelButtons node_buttons_;
    friend class StudioNavigation;
    StudioNavigation navigation_;

    // Keeps a loaded policy as the one to play and save, and says so
    void KeepLoadedRLPolicy(std::unique_ptr<cyxwiz::rl::TrainedPolicy> policy, const std::string& path);
};

} // namespace gui

