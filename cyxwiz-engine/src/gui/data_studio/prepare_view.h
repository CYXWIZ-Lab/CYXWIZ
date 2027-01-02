#pragma once

// Data Studio > Prepare (TOFIX148 step 3, approved mockup v8, D1): the
// graph's Preparation Recipe as a step list; an SQL step opens in the SQL
// Workbench's editor pane in place (Save to step writes the node, with an undo
// point, also inside a collapsed recipe); Run step runs the Data Pipeline
// through the step and its checks; its result shows in the table grid with
// the rows each part of the query keeps. A guided (form) step is edited in
// place in Guided mode with the Workbench's guided editor (D3: the guided
// operations stay the form UI; none of them has a canonical operator to
// lower to, checks aside, which D4 moves to Check nodes). Other steps
// show their settings and open in their dialog.

#include "../../core/data_studio_presentation.h"
#include "../../core/prepare_drafts.h"
#include "../guided_editor.h"
#include "../sql_editor_pane.h"
#include "../table_grid.h"
#include "recipe_view.h"
#include "transform_step_view.h"

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace gui {
class NodeEditor;
struct SavedGraphTestAccess;
}

namespace cyxwiz {

class AudioPlayer;
class SoundRecipe;
class SqlPreviewWorker;

class PrepareView {
public:
    PrepareView();
    ~PrepareView();

    // The graph as Data Studio last read it (twice a second).
    void SetGraph(::gui::NodeEditor* editor, const studio::GraphSnapshot& snapshot, const std::vector<int>& prepare_nodes);
    void Render();
    // Shows this step (a rail double-click, the node strip).
    void Select(int step_id);
    // Adds a node of `type` after `after` (Data > Transform), picks it once it
    // is on the canvas, and opens Compare methods on it when `compare`.
    void AddAfter(int after, ::gui::NodeType type, std::map<std::string, std::string> parameters, bool compare);
    // Says why nothing was added (no data to add a step after).
    void Notice(std::string text) {
        message_ = std::move(text);
        message_error_ = true;
    }

    // What the recipe of recordings plays with; and it stops when the page is
    // not drawn.
    void SetPlayer(AudioPlayer* player);
    void Leave() { recipe_view_.Leave(); }
    // The recipe opens with a step for what a check found (Profile's "Fix in Prepare").
    void ProposeFor(const std::string& check, size_t count);

    std::function<void()> raise_canvas;              // brings CyxWiz Studio forward
    std::function<void(const std::vector<int>&)> show_on_canvas;

private:
    friend struct ::gui::SavedGraphTestAccess;
    struct PartCounts;  // the background count of rows per part

    void RenderSteps(float height);
    void RenderSqlStep(const studio::GraphNode& node, float height);
    void RenderGuided(float height);
    void RenderOtherStep(const studio::GraphNode& node);
    void RenderResult(const studio::GraphNode& node);
    void LoadStep(int step_id);
    void RefreshInputs();
    bool SaveDraft();
    bool Dirty() const { return pane_.Text() != saved_.query || guided_.Edited(); }
    void RunStep(int step_id);
    void OpenInDialog(int step_id);
    // Adds a node after a step (on the canvas): an SQL step (guided or not) or another step node.
    void AddStepAfter(int step_id, ::gui::NodeType type, bool guided = false);
    void RenderAddStepMenu(int step_id);  // the "Add a step" menu's items
    void RenderEmpty();                   // no steps yet: what to do, Add a step after a Data Input
    void PickWhenAdded(bool compare);     // picks the next step the canvas adds
    void StartPartCounts(const studio::GraphNode& node);
    void OnGuidedChanged();  // the operations' SQL into the editor (read-only)
    const studio::GraphNode* NodeById(int id) const;
    void RefreshSteps();

    ::gui::NodeEditor* editor_ = nullptr;
    uint64_t graph_generation_ = 0;
    studio::GraphSnapshot snapshot_;
    std::vector<int> recipes_;       // Preparation Recipe nodes
    std::vector<int> loose_;         // Prepare's nodes outside any recipe
    int recipe_ = -1;                // the recipe shown (-1: the loose steps)
    std::vector<studio::StepRow> steps_;
    int selected_ = -1;
    int pick_after_ = -2;            // PickWhenAdded: the canvas's last added step before it (-2: none wanted)
    bool pick_compare_ = false;
    float list_width_ = 270.0f;

    ::gui::SqlEditorPane pane_{"data_studio_prepare"};
    int loaded_ = -1;                // the step in the editor
    studio::StepSource saved_;
    studio::PrepareDrafts drafts_;
    bool inputs_due_ = false;
    ::gui::GuidedEditor guided_;     // Active(): a guided step, its SQL written from its operations
    int mode_ = 1;                   // 0 Guided, 1 SQL
    bool confirm_start_guided_ = false;
    bool confirm_edit_as_sql_ = false;
    std::string reads_;              // the step's inputs ("Tier 1 books (ZIP text)")
    size_t checks_after_ = 0;        // Check nodes after the step
    std::string message_;
    bool message_error_ = false;

    TransformStepView transform_;    // a scale, power or log step (TOFIX129 D2)
    RecipeView recipe_view_;         // a graph of pictures or recordings (TOFIX178 1.6, TOFIX137)
    SoundRecipe* sounds_ = nullptr;  // its kind for recordings
    bool show_sounds_ = false;       // of a table graph, the steps on the recordings that a column names
    TableGrid grid_;
    std::string grid_key_;           // node, dataset and completion shown
    std::shared_ptr<PartCounts> parts_;
    std::unique_ptr<SqlPreviewWorker> count_worker_;
};

}  // namespace cyxwiz
