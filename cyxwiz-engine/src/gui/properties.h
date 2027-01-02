#pragma once

#include <chrono>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <vector>
#include "../core/node_metadata.h"
#include "../core/fitted_state_presentation.h"
#include "../core/node_presets.h"
#include "../core/properties_presentation.h"
#include "data_loader_run_hooks.h"
#include "node_config_dialog.h"
#include "properties_node_editors.h"
#include "properties_truth.h"

namespace cyxwiz {
class LiveGraphCompile;
struct ActiveModelInfo;
class DataLoaderFacts;
struct NormalizeRunView;
}  // namespace cyxwiz

namespace gui {

// Forward declarations
enum class NodeType;
struct MLNode;
struct NodeLink;
class NodeEditor;

// The Properties panel (TOFIX129 A7): draws a PropertiesView
// (core/properties_presentation) that is rebuilt only when the selected
// node, the graph, the compile result or an edit changes.
class Properties {
public:
    // Its configuration dialog is loading (a Data Input's Apply): the graph
    // must not be replaced under it (TOFIX160 P6).
    bool IsDialogBusy() const { return active_dialog_ && active_dialog_->IsBusy(); }
    // A node's configuration dialog is open.
    bool HasOpenDialog() const { return active_dialog_ && active_dialog_->IsOpen(); }
    bool DialogReadsLiveCompile() const { return HasOpenDialog() && active_dialog_->ReadsLiveCompile(); }
    Properties();
    ~Properties();

    void Render();

    // Set the currently selected node to display properties for
    void SetSelectedNode(MLNode* node);
    int SelectedNodeId() const { return selected_node_id_; }  // -1 without one
    // Select the node and open its dedicated dialog when one is registered.
    // Returns true when a dialog was opened; false means Properties is the
    // configuration surface for this node type.
    bool ConfigureNode(MLNode* node);
    void ClearSelection();
    void ClearNodeReferences();

    // Set the node editor reference for graph access
    void SetNodeEditor(NodeEditor* editor) { node_editor_ = editor; }

    // Visibility control for sidebar integration
    bool* GetVisiblePtr() { return &show_window_; }

    // A node's settings rows as Properties shows them, for another screen
    // (Data Studio's image recipe, TOFIX178 1.6): the same typed fields,
    // ranges, Reset and status, written to the node the same way. Keep
    // `settings` in place once built (its rows point into its metadata) and
    // build it again after the node changes.
    struct SettingsRows {
        std::optional<cyxwiz::NodeMetadata> metadata;
        cyxwiz::properties_view::View view;
    };
    void BuildSettingsRows(MLNode& node, SettingsRows& settings);
    void RenderSettingsRows(MLNode& node, const SettingsRows& settings);

    // An editor changed the node: the view is rebuilt on the next frame.
    void NotifyEdited() { ++edit_serial_; }

    // The background compile of the canvas (TOFIX123); the AS COMPILED card
    // reads it. Owned by MainWindow.
    void SetLiveCompile(const cyxwiz::LiveGraphCompile* live_compile) { live_compile_ = live_compile; }

    // Opens a registered dataset (a step's output) in the Table Viewer
    // (TOFIX146 "Open in Table Viewer"); `title` names the tab.
    using OpenTableCallback = std::function<void(const std::string& dataset_name, const std::string& title)>;
    void SetOpenTableCallback(OpenTableCallback callback) { open_table_ = std::move(callback); }
    // Opens Data Studio's Profile of a dataset (Normalize: "Measure again in
    // Data Studio").
    using OpenProfileCallback = std::function<void(const std::string& dataset_name)>;
    void SetOpenProfileCallback(OpenProfileCallback callback) { open_profile_ = std::move(callback); }
    // Opens Data Studio's ML readiness (the Data Split card's "Show the split").
    void SetOpenReadinessCallback(std::function<void()> callback) { open_readiness_ = std::move(callback); }

    // What the Data Loader's dialog asks a run's side for (data_loader_run_hooks.h).
    void SetDataLoaderRunHooks(DataLoaderRunHooks hooks) { loader_hooks_ = std::move(hooks); }

    void SetBackendPlacementFacts(
        std::vector<properties_truth::BackendPlacementTruthFact> facts);
    void ClearBackendPlacementFacts();

private:
    using View = cyxwiz::properties_view::View;

    // Rebuilds view_ when its key changed (properties.cpp).
    void RefreshView(MLNode& node);
    void BuildView(MLNode& node, std::optional<cyxwiz::NodeMetadata>& metadata, View& view);
    void RefreshDatasetFacts();
    // A Data Loader (properties_data_loader.cpp): what is known of its data,
    // its pins above its settings, and how a run ends in one row.
    void RefreshLoaderFacts(const MLNode& node);
    void RenderLoaderPins(MLNode& node);
    void RenderStopAfter(MLNode& node, const cyxwiz::properties_view::Setting& row);

    void RenderEmpty();
    void RenderHeader(MLNode& node);
    void RenderActionsMenu(MLNode& node);
    void RenderSettings(MLNode& node);
    // Normalize per channel (TOFIX178 1.4): a typed row per image channel.
    void RenderChannelRows(MLNode& node, const cyxwiz::properties_view::Setting& row);
    // A typed kernel (Image Edges' custom kernel): size, grid of cells, sum
    // (properties_kernel_grid.cpp).
    void RenderKernelRows(MLNode& node, const cyxwiz::properties_view::Setting& row);
    size_t NormalizeChannels(const MLNode& node) const;
    void RenderNormalizeRun(const MLNode& node);
    void RenderMetadataRows(MLNode& node, const View& view);
    // A node that fits values (TOFIX253): where they come from, what they
    // were fitted on, who uses them; `group` holds its state file row.
    void RenderFittedState(MLNode& node, const cyxwiz::properties_view::SettingGroup* group);
    void RenderMetadataRow(MLNode& node, const cyxwiz::properties_view::Setting& row);
    void RenderLooseTruths(MLNode& node);
    void RenderViewSettings(MLNode& node);  // Plot / Dashboard nodes: saved settings in words
    void RenderNodeProperties(MLNode& node);  // the custom and fallback editors
    void RenderAdvanced(MLNode& node);
    // The cards (properties_compiled_card.cpp, properties_sequence_fusion.cpp).
    void RenderInsideLayer();
    void RenderWhatItDoes(MLNode& node);
    // The node's latest pipeline run: its summary (a Cox Model's C-index of
    // each part) and its other output tables, each opened in the Table Viewer.
    void RenderLastRun(const MLNode& node);
    void RenderNormalizeStatistics(MLNode& node, std::string& value, bool& changed);
    void RenderCompiledCard(MLNode& node);
    void RenderFusionCard(MLNode& node);
    // Node executor integration (K-Means)

    bool show_window_;
    MLNode* selected_node_ = nullptr;
    // Its own copy: a node added to the graph can move the list that the
    // pointer leads into, until the editor names the node anew
    int selected_node_id_ = -1;
    NodeEditor* node_editor_ = nullptr;
    const cyxwiz::LiveGraphCompile* live_compile_ = nullptr;

    // The view and what it was built from.
    View view_;
    std::optional<cyxwiz::NodeMetadata> view_metadata_;  // the view's rows point into it
    cyxwiz::properties_view::Key view_key_;
    bool view_valid_ = false;
    uint64_t edit_serial_ = 0;
    // Kernel settings shown as text, not as a grid: "<node id>:<setting>".
    std::set<std::string> kernel_as_text_;
    // What each state file holds, read once per file (a run writes a new
    // file, never changes one); a file that cannot be read yet is tried
    // again a second later. Started afresh past kStateSummariesKept.
    struct StateSummaryRead {
        std::optional<cyxwiz::fitted_state_view::StateSummary> summary;
        double read_at = 0.0;  // ImGui time of the read
    };
    std::map<std::string, StateSummaryRead> state_summaries_;
    // Dataset facts of the Data Input nodes (registry probes), refreshed
    // at most once a second.
    std::vector<properties_truth::DatasetTruthFact> dataset_facts_;
    uint64_t facts_serial_ = 0;
    uint64_t voice_activity_serial_ = 0;  // cyxwiz::KnownVoiceActivitySerial() when last looked
    std::chrono::steady_clock::time_point facts_time_{};
    std::vector<properties_truth::BackendPlacementTruthFact> backend_placement_facts_;
    // Of the selected Data Loader, as the dataset facts are refreshed.
    std::unique_ptr<cyxwiz::DataLoaderFacts> loader_facts_;
    int loader_facts_node_ = -1;
    std::chrono::steady_clock::time_point loader_facts_time_{};
    DataLoaderRunHooks loader_hooks_;

    // Per-frame: the truths drawn on a row (the rest is listed read-only).
    std::set<std::string> shown_truth_keys_;

    // Section and disclosure state
    bool section_settings_open_ = true;
    bool section_advanced_open_ = false;
    bool section_inside_open_ = true;
    bool section_what_open_ = true;
    bool section_last_run_open_ = true;
    std::set<int> settings_details_open_;   // node ids with the rows' provenance shown
    std::set<int> fusion_details_open_;     // Concatenate ids with Details shown
    std::set<int> compiled_details_open_;   // node ids with AS COMPILED Details shown
    char name_buffer_[128] = {};
    cyxwiz::properties_view::NameField name_field_;  // what name_buffer_ was copied from
    char preset_name_buffer_[64] = {};
    // Saved presets (core/node_presets), read from the user's file on first use.
    cyxwiz::node_presets::Store presets_;
    bool presets_loaded_ = false;
    std::string presets_error_;
    const cyxwiz::node_presets::Store& Presets();

    // KNIME-style configuration dialogs
    std::unique_ptr<NodeConfigDialog> active_dialog_;
    int dialog_node_id_ = -1;

    // Header, settings, AS COMPILED, fusion, Advanced and executor: the panel
    // for every node without a view of its own, and the SQL step's Details.
    void RenderGenericSections(MLNode& node);
    void RenderPreferenceSetup(const MLNode& node);
    int preference_tokenizer_ = -1;

    // SQL step (TOFIX146 board 1, gui/properties_sql_step.cpp): replaces the
    // generic sections for SQLQuery nodes; they stay under its Details.
    struct SqlStepView;
    std::unique_ptr<SqlStepView> sql_view_;
    OpenTableCallback open_table_;
    OpenProfileCallback open_profile_;
    std::function<void()> open_readiness_;
    void RenderSqlStep(MLNode& node, const cyxwiz::NodeMetadata* metadata);
    void RenderSqlStepDetails(MLNode& node, const cyxwiz::NodeMetadata* metadata);

    // Subgraph (TOFIX146 D5, gui/properties_subgraph.cpp): role, steps in run
    // order, Expand / Collapse and the role switch, in place of the generic
    // sections.
    std::set<int> subgraph_details_open_;
    // Normalize from the training rows: the last run's values, built once per
    // active model, node and kind of data (a table's thousands of columns are
    // not rebuilt each frame), and the nodes whose every row is open. The
    // model is only watched: Properties never keeps a replaced model alive.
    struct NormalizeRunCache {
        std::weak_ptr<const cyxwiz::ActiveModelInfo> model;
        int node = -1;
        bool images = false;
        std::shared_ptr<const cyxwiz::NormalizeRunView> view;
    };
    NormalizeRunCache normalize_run_;
    std::set<int> normalize_rows_open_;
    void RenderSubgraph(MLNode& node, const cyxwiz::NodeMetadata* metadata);
};

} // namespace gui
