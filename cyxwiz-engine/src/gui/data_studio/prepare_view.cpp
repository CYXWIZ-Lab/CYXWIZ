#include "prepare_view.h"

#include "../../core/arrow_dataset.h"
#include "../../core/data_registry.h"
#include "../../core/guided_sql.h"
#include "../../core/live_graph_compile.h"
#include "../../core/node_metadata_registry.h"
#include "../../core/sql_step_presentation.h"
#include "../../core/sql_preview_worker.h"
#include "../../data/arrow_data_table.h"
#include "../icons.h"
#include "../node_editor.h"
#include "../sql_workbench_ui.h"
#include "../ui_buttons.h"
#include "../ui_tokens.h"
#include "picture_recipe.h"
#include "sound_recipe.h"

#include <imgui.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <atomic>
#include <set>

namespace cyxwiz {

namespace {

constexpr int64_t kGridRows = 1000;

ImVec4 ToneColour(studio::Tone tone) {
    const ui::Tokens& t = ui::CurrentTokens();
    switch (tone) {
        case studio::Tone::Ok: return t.success;
        case studio::Tone::Warn: return t.warning;
        case studio::Tone::Error: return t.error;
        default: return t.text_dim;
    }
}


// A tinted pill naming what a step is ("SQL Query node"), no outline.
void KindChip(const std::string& text) {
    const ui::Tokens& t = ui::CurrentTokens();
    const ImVec2 ts = ImGui::CalcTextSize(text.c_str());
    const ImVec2 size(ts.x + 16.0f, ImGui::GetFrameHeight() - 4.0f);
    const ImVec2 at = ImGui::GetCursorScreenPos();
    ImGui::Dummy(size);
    ImGui::GetWindowDrawList()->AddRectFilled(at, ImVec2(at.x + size.x, at.y + size.y), ui::ToU32(ui::Mix(t.bg_window, t.info, 0.18f)),
                                              size.y * 0.5f);
    ImGui::GetWindowDrawList()->AddText(ImVec2(at.x + 8.0f, at.y + (size.y - ts.y) * 0.5f), ui::ToU32(t.info), text.c_str());
}

// Reuse the context that supplied the input names and checks.
std::vector<::gui::GuidedEditor::Input> StepInputs(const ::gui::NodeEditor& editor, int step_id,
                                                 const ::gui::NodeEditor::DataStepContext& context) {
    std::vector<::gui::GuidedEditor::Input> inputs;
    const ::gui::MLNode* step = editor.FindStep(step_id);
    if (!step) return inputs;
    const auto names = sqlstep::InputNames(step->parameters);
    const auto& facts = editor.GetNodeRunFacts();
    inputs.reserve(context.inputs.size());
    for (const auto& input : context.inputs) {
        ::gui::GuidedEditor::Input entry;
        entry.alias = input.pin >= 0 && static_cast<size_t>(input.pin) < names.size()
                          ? names[static_cast<size_t>(input.pin)]
                          : "input";
        const auto it = facts.find(input.id);
        if (it != facts.end() && !it->second.stale && !it->second.output_dataset.empty()) {
            const auto source = SqlInputForDataset(entry.alias, it->second.output_dataset);
            if (source.table) {
                entry.table = source.table;
                entry.rows = source.table->num_rows();
            } else if (!source.parquet_path.empty()) {
                // A table kept on disk: its columns here, its rows read by DuckDB.
                entry.parquet_path = source.parquet_path;
                entry.table = arrow::Table::MakeEmpty(source.schema).ValueOr(nullptr);
                const auto ref = DataRegistry::Instance().GetTableRef(it->second.output_dataset);
                entry.rows = ref ? ref->rows : 0;
            }
        }
        inputs.push_back(std::move(entry));
    }
    return inputs;
}

std::string ResultKey(const studio::GraphNode& node) {
    return std::to_string(node.id) + ":" + node.output_dataset + "@" + node.ResultStamp();
}

}  // namespace

// Rows per part of the step's query, counted on its inputs off the UI thread
// (the Workbench's Parts count, SqlTransform on the inputs in memory).
struct PrepareView::PartCounts {
    std::string key;
    std::string query;  // the query counted
    std::atomic<bool> done{false};
    std::vector<std::pair<std::string, int64_t>> counts;  // in the query's order
    std::map<std::string, int64_t> by_part;               // the same, by part name (guided cards)
    std::string error;
};

PrepareView::PrepareView() {
    grid_.options.data_bars = false;
    grid_.options.rows_per_page = 200;
    guided_.on_changed = [this] { OnGuidedChanged(); };
    recipe_view_.Add(std::make_unique<PictureRecipe>());
    auto sounds = std::make_unique<SoundRecipe>();
    sounds_ = sounds.get();
    recipe_view_.Add(std::move(sounds));
}

PrepareView::~PrepareView() = default;

void PrepareView::SetPlayer(AudioPlayer* player) { sounds_->SetPlayer(player); }

void PrepareView::ProposeFor(const std::string& check, size_t count) {
    show_sounds_ = true;  // of a table graph; another has no other page
    recipe_view_.Proposes([this, check, count](const recipe::Recipe& recipe) {
        return sound_recipe::ProposalFor(check, count, recipe, editor_->GetNodes());
    });
}

const studio::GraphNode* PrepareView::NodeById(int id) const {
    return snapshot_.Find(id);
}

void PrepareView::SetGraph(::gui::NodeEditor* editor, const studio::GraphSnapshot& snapshot, const std::vector<int>& prepare_nodes) {
    const auto generation = editor ? editor->GraphGeneration() : 0;
    const bool replaced = editor_ != editor || graph_generation_ != generation;
    drafts_.Refresh(snapshot, replaced);
    if (replaced) {
        // IDs can be reused by a different project. Never offer to save the
        // previous query into the new graph or show its results here.
        graph_generation_ = generation;
        show_sounds_ = false;
        recipe_ = selected_ = loaded_ = -1;
        pick_after_ = -2;
        message_.clear();
        grid_key_.clear();
        grid_.SetTable(nullptr);
        if (count_worker_) count_worker_->Cancel();
        parts_.reset();
        guided_.Load({});
    }
    editor_ = editor;
    snapshot_ = snapshot;
    recipes_.clear();
    loose_.clear();
    for (const auto& n : snapshot_.Nodes())
        if (n.recipe && editor_) recipes_.push_back(n.id);
    for (int id : prepare_nodes) {
        const auto* node = NodeById(id);
        // A step on pictures or recordings belongs to their recipe; the pipeline cannot run it.
        if (node && !node->recipe && snapshot_.RecipeOf(id) < 0 && !studio::IsImageStepType(node->type) && !studio::IsSoundStepType(node->type))
            loose_.push_back(id);
    }
    if (recipe_ >= 0 && std::find(recipes_.begin(), recipes_.end(), recipe_) == recipes_.end()) recipe_ = -1;
    if (recipe_ < 0 && !recipes_.empty() && loose_.empty()) recipe_ = recipes_.front();
    const auto* loaded = NodeById(loaded_);
    if (loaded_ >= 0 && (!loaded || loaded->type != ::gui::NodeType::SQLQuery)) {
        loaded_ = -1;
        guided_.Load({});
    }
    // Rebuild the input context only if Prepare renders this SQL step.
    // Other tabs should not lower the entire recipe graph twice a second.
    inputs_due_ = true;
    // A step just added (Add a step, Data > Transform) is picked once it is on the canvas.
    if (pick_after_ != -2 && editor_ && editor_->LastAddedStep() != pick_after_ && NodeById(editor_->LastAddedStep())) {
        selected_ = editor_->LastAddedStep();
        recipe_ = snapshot_.RecipeOf(selected_);
        if (pick_compare_) transform_.CompareOn(selected_);
        pick_after_ = -2;
    }
    // A step replaced (a method switch) stays picked as its new node.
    if (selected_ >= 0 && !NodeById(selected_) && editor_ && editor_->ReplacedBy(selected_) >= 0) selected_ = editor_->ReplacedBy(selected_);
    RefreshSteps();
}

void PrepareView::RefreshSteps() {
    const auto* recipe = recipe_ >= 0 ? NodeById(recipe_) : nullptr;
    const auto& ids = recipe ? recipe->recipe_steps : loose_;
    steps_.clear();
    steps_.reserve(ids.size());
    for (const int id : ids)
        if (const auto* node = NodeById(id)) steps_.push_back(studio::StepRowOf(*node));
    const bool still_there = std::any_of(steps_.begin(), steps_.end(), [&](const studio::StepRow& r) { return r.id == selected_; });
    if (!still_there) {
        selected_ = -1;
        for (const auto& r : steps_)
            if (r.sql) {
                selected_ = r.id;
                break;
            }
        if (selected_ < 0 && !steps_.empty()) selected_ = steps_.front().id;
    }
    // The step can disappear while Prepare is hidden or displaying an empty graph.
    if (parts_) {
        const auto* selected = NodeById(selected_);
        if (!selected || !selected->ran || !selected->error.empty() || parts_->key != ResultKey(*selected)) {
            if (count_worker_) count_worker_->Cancel();
            parts_.reset();
            grid_key_.clear();
            grid_.SetTable(nullptr);
        }
    }
}

void PrepareView::Select(int step_id) {
    selected_ = step_id;
    recipe_ = snapshot_.RecipeOf(step_id);
    RefreshSteps();
}

void PrepareView::LoadStep(int step_id) {
    // Reloading the same step is an explicit Reset or a clean external edit.
    // Stash only changes when switching to a different SQL step.
    if (loaded_ >= 0 && loaded_ != step_id) {
        pane_.Refresh();
        if (Dirty()) {
            drafts_.Put(loaded_, {std::move(saved_),
                                  {pane_.Text(), guided_.Active() ? guided_.Json() : std::string()}, mode_});
        }
    }
    loaded_ = step_id;
    message_.clear();
    if (step_id < 0) {
        guided_.Load({});
        return;
    }
    const auto* node = editor_ ? editor_->FindStep(step_id) : nullptr;
    auto draft = drafts_.Take(step_id);
    saved_ = draft ? std::move(draft->original) : node ? studio::StepSource::Read(*node) : studio::StepSource{};
    pane_.Editor().SetReadOnly(false);
    pane_.Editor().SetText(draft ? draft->edited.query : saved_.query);
    std::string error;
    if (!guided_.Load(saved_.operations, &error)) {
        message_ = "The guided operations could not be read (" + error + "). The step opens as SQL.";
        message_error_ = true;
    }
    if (draft && !guided_.RestoreDraft(draft->edited.operations, &error)) {
        message_ = "Could not restore the guided operations (" + error + "). The SQL draft is available.";
        message_error_ = true;
    }
    mode_ = draft ? draft->mode : guided_.Active() ? 0 : 1;
    confirm_start_guided_ = confirm_edit_as_sql_ = false;
    pane_.Editor().SetReadOnly(guided_.Active());
    pane_.Refresh();
    RefreshInputs();
}

void PrepareView::RefreshInputs() {
    inputs_due_ = false;
    reads_.clear();
    checks_after_ = 0;
    if (!editor_) return;
    const auto context = editor_->GetDataStepContext(loaded_);
    for (const auto& input : context.inputs) reads_ += (reads_.empty() ? "" : ", ") + input.name;
    checks_after_ = context.checks.size();
    bool columns_changed = false;
    const bool regenerated = guided_.SetInputs(StepInputs(*editor_, loaded_, context), &columns_changed);
    if (columns_changed) {
        std::vector<std::string> columns;
        for (const auto& input : guided_.Inputs())
            if (input.table)
                for (const auto& field : input.table->schema()->fields()) columns.push_back(field->name());
        pane_.SetCompletionColumns(std::move(columns));
    }
    if (regenerated && guided_.Generated().sql != saved_.query && message_.empty()) {
        message_ = "The operations write a different query for the inputs as they are now. Save to step keeps it.";
        message_error_ = false;
    }
}

void PrepareView::OnGuidedChanged() {
    pane_.Editor().SetReadOnly(false);
    pane_.Editor().SetText(guided_.Generated().sql);
    pane_.Editor().SetReadOnly(true);
    pane_.Refresh();
}

bool PrepareView::SaveDraft() {
    if (!editor_ || loaded_ < 0 || editor_->GraphGeneration() != graph_generation_ ||
        !saved_.Matches(editor_->FindStep(loaded_))) {
        message_ = "The step changed outside Prepare. Copy your edits before resetting to the current step.";
        message_error_ = true;
        return false;
    }
    if (guided_.Active() && !guided_.Generated().ok) {
        message_ = "Fix the operations marked in red first.";
        message_error_ = true;
        return false;
    }
    // Its "Add checks" become Check nodes after the step (TOFIX148 D4).
    const auto checks = guided_.TakeChecks();
    pane_.Refresh();
    const auto& text = pane_.Text();
    std::map<std::string, std::string> values{{"query", text}};
    std::vector<std::string> erase;
    // A guided step keeps its operations next to the query they wrote; an
    // SQL step keeps none (Edit as SQL).
    if (guided_.Active()) values[guided::kGuidedOpsParameter] = guided_.Json();
    else erase.push_back(guided::kGuidedOpsParameter);
    if (!editor_->SetStepParameters(loaded_, values, erase)) {
        message_ = "The step is no longer in the graph.";
        message_error_ = true;
        return false;
    }
    saved_ = {text, guided_.Active() ? guided_.Json() : std::string()};
    guided_.MarkSaved();
    message_ = guided_.Active() ? "Saved the operations and their query to the step (Ctrl+Z on the canvas undoes it)."
                                : "Saved to the step (Ctrl+Z on the canvas undoes it).";
    message_error_ = false;
    if (!checks.empty()) {
        editor_->RequestChecksAfter(loaded_, checks);
        message_ = "Saved; its " + std::to_string(checks.size()) + " check(s) became Check nodes after the step (Ctrl+Z on the canvas undoes it).";
    }
    return true;
}

void PrepareView::RunStep(int step_id) {
    if (!editor_) return;
    if (step_id == loaded_) {
        pane_.Refresh();
        if (Dirty() && !SaveDraft()) return;
    }
    if (!editor_->ExecuteDataPipelineThrough(step_id, true)) {
        message_ = "A pipeline run is in progress; run again when it ends.";
        message_error_ = true;
        return;
    }
    message_.clear();  // the result line below says it is running, then what it made
}

void PrepareView::OpenInDialog(int step_id) {
    if (!editor_) return;
    if (raise_canvas) raise_canvas();
    if (editor_->GetNodeForConfiguration(step_id)) {
        editor_->OpenNodeConfiguration(step_id);
        return;
    }
    // Inside a collapsed recipe: the canvas expands it, shows the step, then opens it.
    const int recipe = snapshot_.RecipeOf(step_id);
    if (recipe >= 0) editor_->RequestSubgraphAction(recipe, ::gui::NodeEditor::SubgraphRequest::OpenStep, step_id);
}

void PrepareView::PickWhenAdded(bool compare) {
    pick_after_ = editor_ ? editor_->LastAddedStep() : -2;
    pick_compare_ = compare;
}

void PrepareView::AddAfter(int after, ::gui::NodeType type, std::map<std::string, std::string> parameters, bool compare) {
    if (!editor_) return;
    PickWhenAdded(compare);
    editor_->RequestStepAfter(after, type, {}, std::move(parameters));
    const auto* meta = NodeMetadataRegistry::Instance().GetMetadata(type);
    const auto* from = NodeById(after);
    message_ = "Added " + (meta ? meta->name : std::string("a step")) + " after " +
               (from ? from->name : std::string("the data")) + " (Ctrl+Z on the canvas undoes it).";
    message_error_ = false;
}

void PrepareView::AddStepAfter(int step_id, ::gui::NodeType type, bool guided) {
    if (!editor_) return;
    PickWhenAdded(false);
    // A step is added on the canvas: a collapsed recipe opens first.
    if (!editor_->GetNodeForConfiguration(step_id)) {
        const int recipe = snapshot_.RecipeOf(step_id);
        if (recipe >= 0) editor_->RequestSubgraphAction(recipe, ::gui::NodeEditor::SubgraphRequest::Expand);
    }
    if (type != ::gui::NodeType::SQLQuery) {
        editor_->RequestStepAfter(step_id, type);
        const auto* meta = NodeMetadataRegistry::Instance().GetMetadata(type);
        message_ = "Added " + (meta ? meta->name : std::string("a step")) + " after this one (Ctrl+Z on the canvas undoes it).";
    } else if (guided) {
        editor_->RequestGuidedStepAfter(step_id);
        message_ = "Added a guided step after this one; add its operations.";
    } else {
        editor_->RequestSqlStepAfter(step_id, "SQL step", "SELECT *\nFROM input");
        message_ = "Added an SQL step after this one; write its query.";
    }
    // It joins the step list here; the canvas shows it when you go there.
    message_error_ = false;
}

void PrepareView::RenderAddStepMenu(int step_id) {
    using ::gui::NodeType;
    if (ImGui::MenuItem("SQL step")) AddStepAfter(step_id, NodeType::SQLQuery);
    if (ImGui::MenuItem("Guided step")) AddStepAfter(step_id, NodeType::SQLQuery, true);
    ImGui::Separator();
    const auto& registry = NodeMetadataRegistry::Instance();
    const auto item = [&](const NodeMetadata& meta) {
        if (ImGui::MenuItem((meta.icon + "  " + meta.name).c_str())) AddStepAfter(step_id, meta.type);
        if (ImGui::IsItemHovered() && !meta.brief_description.empty()) ImGui::SetTooltip("%s", meta.brief_description.c_str());
    };
    // The step nodes used most, then every other preparation node.
    static const NodeType kCommon[] = {NodeType::FilterRows, NodeType::JoinTables, NodeType::GroupByAggregate, NodeType::TextCleanNode};
    for (const NodeType type : kCommon)
        if (const auto* meta = registry.GetMetadata(type)) item(*meta);
    // Scaling and shape (TOFIX129 D2): a Scale step's view switches between the scalers.
    if (ImGui::BeginMenu("Scale and transform")) {
        if (ImGui::MenuItem("Scale (Z-score, Min-Max, Robust, Max-Abs, Quantile)")) AddStepAfter(step_id, NodeType::StandardScaler);
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Adds a Z-score step; its Method switch picks another scaler");
        if (ImGui::MenuItem("Log transform")) AddStepAfter(step_id, NodeType::LogTransform);
        if (ImGui::MenuItem("Power transform (Box-Cox, Yeo-Johnson)")) AddStepAfter(step_id, NodeType::PowerTransform);
        ImGui::EndMenu();
    }
    if (ImGui::BeginMenu("More nodes")) {
        std::vector<const NodeMetadata*> more;
        for (const auto* meta : registry.GetAllMetadata()) {
            studio::Job job;
            if (!meta || meta->status != NodeImplementationStatus::Implemented || !studio::JobOf(meta->type, job) ||
                job != studio::Job::Prepare || meta->type == NodeType::SQLQuery || meta->type == NodeType::Subgraph ||
                transform_step::KindOf(meta->type) != transform_step::Kind::None ||
                std::find(std::begin(kCommon), std::end(kCommon), meta->type) != std::end(kCommon))
                continue;
            more.push_back(meta);
        }
        std::sort(more.begin(), more.end(), [](const NodeMetadata* a, const NodeMetadata* b) { return a->name < b->name; });
        for (const auto* meta : more) item(*meta);
        ImGui::EndMenu();
    }
}

void PrepareView::StartPartCounts(const studio::GraphNode& node) {
    const ::gui::MLNode* step = editor_ ? editor_->FindStep(node.id) : nullptr;
    if (!step) return;
    const auto& query = studio::StepSource::Parameter(*step, "query");
    const auto outline = sqlstep::OutlineSqlQuery(query);
    std::string counts_sql = sqlstep::PartCountsQuery(query, outline);
    auto job = std::make_shared<PartCounts>();
    job->key = ResultKey(node);
    job->query = query;
    parts_ = job;
    if (counts_sql.empty() || outline.parts.size() < 2) {
        job->done = true;
        return;
    }
    std::vector<SqlTransformInput> inputs;
    // RenderSqlStep already resolved this selection's inputs for completion.
    for (const auto& input : guided_.Inputs()) {
        if (!input.table) {
            job->error = "its input (" + input.alias + " in the query) is not in memory";
            job->done = true;
            return;
        }
        SqlTransformInput source;
        source.alias = input.alias;
        if (input.parquet_path.empty()) {
            source.table = input.table;
        } else {
            source.parquet_path = input.parquet_path;
            source.schema = input.table->schema();
        }
        inputs.push_back(std::move(source));
    }
    std::vector<std::string> order;
    for (const auto& part : outline.parts) order.push_back(part.name);
    if (!count_worker_) count_worker_ = std::make_unique<SqlPreviewWorker>();
    count_worker_->Submit([job, counts_sql = std::move(counts_sql), inputs = std::move(inputs),
                          order = std::move(order)](SqlTransform& transform) noexcept {
        try {
            const SqlTransformResult r = transform.Run(counts_sql, inputs);
            if (!r.ok || !r.table) {
                job->error = r.cancelled ? std::string() : r.error;
            } else {
                auto& by_part = job->by_part;
                const auto parts = r.table->GetColumnByName("part");
                const auto rows = r.table->GetColumnByName("row_count");
                for (int64_t i = 0; parts && rows && i < r.table->num_rows(); ++i) {
                    auto p = parts->GetScalar(i);
                    auto n = rows->GetScalar(i);
                    if (!p.ok() || !n.ok() || !(*p)->is_valid || !(*n)->is_valid) continue;
                    const std::string name = std::static_pointer_cast<arrow::StringScalar>(*p)->ToString();
                    by_part[name] = std::stoll((*n)->ToString());
                }
                for (const auto& name : order)
                    if (const auto it = by_part.find(name); it != by_part.end()) job->counts.emplace_back(name, it->second);
            }
        } catch (const std::exception& e) {
            job->error = e.what();
        } catch (...) {
            job->error = "Unknown error while counting query parts";
        }
        job->done = true;
    });
}

void PrepareView::Render() {
    const ui::Tokens& t = ui::CurrentTokens();
    if (!editor_) {
        ImGui::TextColored(t.text_dim, "No graph is open.");
        return;
    }
    if (editor_->GraphGeneration() != graph_generation_) return;  // wait for the next panel refresh
    // A table whose column names recordings has steps of its own, and those on
    // the recordings behind the Data Loader's pin.
    const auto* live = editor_->GetLiveCompile();
    const std::string column = live && live->Config() ? sounds_->TableColumn(*live->Config()) : std::string();
    if (!column.empty()) {
        const std::string recordings = "Recordings of '" + column + "'";
        const char* const of[] = {"Table steps", recordings.c_str()};
        int shown = show_sounds_;
        if (ui::SegmentedControl("##prepare_of", of, 2, &shown)) {
            show_sounds_ = shown == 1;
            recipe_view_.Leave();
        }
        ImGui::Spacing();
    }
    sounds_->ShowTable(show_sounds_);
    // A graph of pictures or recordings prepares those: its recipe, not table steps.
    if (recipe_view_.Shows(editor_)) {
        recipe_view_.show_on_canvas = show_on_canvas;
        ImGui::BeginChild("##recipe", ImVec2(0.0f, 0.0f));
        recipe_view_.Render(editor_);
        ImGui::EndChild();
        return;
    }
    if (recipes_.empty() && loose_.empty()) {
        RenderEmpty();
        return;
    }
    const float height = ImGui::GetContentRegionAvail().y;
    RenderSteps(height);
    ImGui::SameLine(0.0f, 14.0f);
    ImGui::BeginChild("##prepare_step", ImVec2(0.0f, height));
    const studio::GraphNode* node = NodeById(selected_);
    if (!node) {
        ImGui::TextColored(t.text_dim, "Pick a step on the left.");
    } else {
        ImGui::PushID(node->id);
        if (node->type == ::gui::NodeType::SQLQuery) RenderSqlStep(*node, height);
        else RenderOtherStep(*node);
        ImGui::PopID();
    }
    ImGui::EndChild();
}

// No steps yet: Add a step after a Data Input (found while drawing the D2
// mockup: before, Prepare said so and offered nothing).
void PrepareView::RenderEmpty() {
    const ui::Tokens& t = ui::CurrentTokens();
    ImGui::TextColored(t.text_dim, "This graph has no preparation steps yet.");
    std::vector<const studio::GraphNode*> inputs;
    for (const auto& n : snapshot_.Nodes())
        if (n.type == ::gui::NodeType::DataInput) inputs.push_back(&n);
    if (inputs.empty()) {
        ImGui::TextColored(t.text_faint, "Bring in data first: a Data Input node (Bring in).");
    } else {
        const std::string label = inputs.size() == 1 ? "Add a step after " + inputs.front()->name + " " ICON_FA_CARET_DOWN
                                                     : std::string("Add a step after " ICON_FA_CARET_DOWN);
        if (ui::SecondaryButton(label.c_str())) ImGui::OpenPopup("##add_first_step");
        if (ImGui::BeginPopup("##add_first_step")) {
            if (inputs.size() == 1) {
                RenderAddStepMenu(inputs.front()->id);
            } else {
                for (const auto* input : inputs) {
                    ImGui::PushID(input->id);
                    if (ImGui::BeginMenu(input->name.c_str())) {
                        RenderAddStepMenu(input->id);
                        ImGui::EndMenu();
                    }
                    ImGui::PopID();
                }
            }
            ImGui::EndPopup();
        }
    }
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextColored(t.text_faint, "or Explore > Query's \"Turn into SQL step\". On the canvas, an SQL Query node after a "
                                     "Data Input, grouped as a Preparation Recipe, is a recipe.");
    if (!message_.empty()) ImGui::TextColored(message_error_ ? t.error : t.text_dim, "%s", message_.c_str());
    ImGui::PopTextWrapPos();
}

void PrepareView::RenderSteps(float height) {
    const ui::Tokens& t = ui::CurrentTokens();
    ImGui::PushStyleColor(ImGuiCol_ChildBg, ui::Mix(t.bg_window, t.text, 0.03f));
    ImGui::PushStyleVar(ImGuiStyleVar_ChildRounding, 8.0f);
    ImGui::BeginChild("##prepare_steps", ImVec2(list_width_, height), ImGuiChildFlags_AlwaysUseWindowPadding);
    const bool current_dirty = loaded_ >= 0 && Dirty();
    // Which recipe (or the steps outside one), when there is a choice.
    if (recipes_.size() + (loose_.empty() ? 0 : 1) > 1) {
        for (size_t i = 0; i <= recipes_.size(); ++i) {
            const bool loose = i == recipes_.size();
            if (loose && loose_.empty()) continue;
            const int id = loose ? -1 : recipes_[i];
            const studio::GraphNode* r = loose ? nullptr : NodeById(id);
            std::string label = loose ? "Steps outside a recipe" : r ? r->name : "recipe";
            const bool draft = (current_dirty && snapshot_.RecipeOf(loaded_) == id) ||
                               drafts_.HasAny(r ? r->recipe_steps : loose_);
            if (draft) label += "  *";
            ImGui::PushID(id);
            ui::PushListRowColours();
            if (ImGui::Selectable(label.c_str(), recipe_ == id) && recipe_ != id) {
                recipe_ = id;
                RefreshSteps();
            }
            ui::PopListRowColours();
            if (draft && ImGui::IsItemHovered())
                ImGui::SetTooltip("Unsaved edits stay in Prepare until you close the graph. Use Save to step to keep them.");
            ImGui::PopID();
        }
        ImGui::Spacing();
    }
    ImGui::TextColored(t.text_dim, recipe_ >= 0 ? "RECIPE STEPS (NODES)" : "STEPS (NODES)");
    for (const auto& row : steps_) {
        ImGui::PushID(row.id);
        const ImVec2 at = ImGui::GetCursorScreenPos();
        const float w = ImGui::GetContentRegionAvail().x;
        const float line = ImGui::GetTextLineHeight();
        ui::PushListRowColours();
        if (ImGui::Selectable("##step", row.id == selected_, ImGuiSelectableFlags_AllowDoubleClick, ImVec2(w, line * 2.0f + 4.0f))) {
            selected_ = row.id;
            if (ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left) && show_on_canvas) show_on_canvas({row.id});
        }
        ui::PopListRowColours();
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) {
            const std::string tip = row.kind + (row.tip.empty() ? "" : "\n" + row.tip) + "\nDouble-click: show it on the canvas.";
            ImGui::SetTooltip("%s", tip.c_str());
        }
        ImDrawList* dl = ImGui::GetWindowDrawList();
        const char* icon = row.sql ? ICON_FA_CODE : row.kind == "Check" ? ICON_FA_CIRCLE_CHECK : ICON_FA_GEAR;
        dl->AddText(ImVec2(at.x + 4.0f, at.y + 2.0f), ui::ToU32(row.sql ? t.accent_text : t.text_faint), icon);
        const ImVec4 clip(at.x, at.y, at.x + w - 4.0f, at.y + line * 2.0f + 4.0f);
        dl->AddText(nullptr, 0.0f, ImVec2(at.x + 26.0f, at.y + 2.0f), ui::ToU32(t.text_bright), row.name.c_str(), nullptr, 0.0f, &clip);
        const bool draft = (row.id == loaded_ && current_dirty) || drafts_.Has(row.id);
        const std::string meta = (draft ? "Draft - " : "") + row.kind + " \xC2\xB7 " + row.meta;
        dl->AddText(nullptr, 0.0f, ImVec2(at.x + 26.0f, at.y + line + 3.0f),
                    ui::ToU32(row.tone == studio::Tone::Plain ? t.text_dim : ToneColour(row.tone)), meta.c_str(), nullptr, 0.0f, &clip);
        ImGui::PopID();
    }
    // Add a step after the one selected (the mockup's "Add a step").
    if (selected_ >= 0) {
        ImGui::Spacing();
        if (ui::SecondaryButton(ICON_FA_PLUS " Add a step " ICON_FA_CARET_DOWN)) ImGui::OpenPopup("##add_step");
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Adds an SQL step, a guided step or a step node after the selected step");
        if (ImGui::BeginPopup("##add_step")) {
            RenderAddStepMenu(selected_);
            ImGui::EndPopup();
        }
    }
    ImGui::Spacing();
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextColored(t.text_faint, recipe_ >= 0 ? "The recipe is the Preparation Recipe node on the canvas; its steps run in this order."
                                                  : "These nodes prepare data outside a Preparation Recipe.");
    ImGui::PopTextWrapPos();
    ImGui::EndChild();
    ImGui::PopStyleVar();
    ImGui::PopStyleColor();
}

void PrepareView::RenderSqlStep(const studio::GraphNode& node, float height) {
    const ui::Tokens& t = ui::CurrentTokens();
    if (loaded_ != node.id) LoadStep(node.id);
    pane_.Refresh();
    const auto* live = editor_->FindStep(node.id);
    if (!live || live->type != ::gui::NodeType::SQLQuery) {
        ImGui::TextColored(t.warning, "This SQL step is no longer available.");
        return;
    }
    const bool changed = !saved_.Matches(live);
    const bool conflict = changed && Dirty();
    if (changed && !conflict) LoadStep(node.id);
    if (inputs_due_) RefreshInputs();
    const bool dirty = Dirty();
    const bool running = editor_->IsDataPipelineRunning();
    const bool ready = !conflict && (!guided_.Active() || guided_.Generated().ok);
    const char* blocked = conflict ? "Reset to the latest step first" : "Fix the operations marked in red";
    guided_.busy = running;

    // Header: the step, what it is, what it reads.
    ImGui::AlignTextToFramePadding();
    ImGui::TextColored(t.text_bright, "%s", node.name.c_str());
    ImGui::SameLine(0.0f, 10.0f);
    KindChip(guided_.Active() ? "SQL Query node \xC2\xB7 guided" : "SQL Query node");
    if (!reads_.empty()) {
        ImGui::SameLine(0.0f, 10.0f);
        ImGui::AlignTextToFramePadding();
        ImGui::TextColored(t.text_dim, "reads %s", reads_.c_str());
    }
    if (dirty) {
        ImGui::SameLine(0.0f, 10.0f);
        ImGui::AlignTextToFramePadding();
        ImGui::TextColored(t.warning, "not saved");
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Switching steps keeps this draft. Save it to the step before closing the graph.");
    }
    if (conflict)
        ImGui::TextWrapped("This step changed outside Prepare. Copy your draft before using Reset to load the latest version.");
    // How the step is edited: from operations (Guided) or as its query (SQL).
    static const char* const kModes[] = {"Guided", "SQL"};
    ui::SegmentedControl("##prepare_mode", kModes, 2, &mode_);
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("Guided: build the step from operations. SQL: the query itself.");
    if (mode_ == 0) {
        RenderGuided(std::clamp(height * 0.46f, 240.0f, 480.0f));
    } else {
        if (guided_.Active()) {
            // SQL mode on a guided step: the query is read-only.
            ImGui::SameLine(0.0f, 12.0f);
            ImGui::AlignTextToFramePadding();
            if (!confirm_edit_as_sql_) {
                ImGui::TextColored(t.info, ICON_FA_CIRCLE_INFO " Written from the operations (read-only).");
                ImGui::SameLine();
                if (ui::LinkButton("Edit as SQL")) confirm_edit_as_sql_ = true;
            } else {
                ImGui::TextColored(t.warning, "The operations go when you save.");
                ImGui::SameLine();
                if (ui::LinkButton("Edit as SQL")) {
                    confirm_edit_as_sql_ = false;
                    guided_.Stop();
                    pane_.Editor().SetReadOnly(false);
                    message_ = "The query is yours to edit; Save to step keeps it as an SQL step (Reset undoes this).";
                    message_error_ = false;
                }
                ImGui::SameLine();
                if (ui::LinkButton("Cancel")) confirm_edit_as_sql_ = false;
            }
        }
        pane_.Render(std::clamp(height * 0.38f, 140.0f, 360.0f));
        // Ctrl+Enter runs the step, as in the Workbench.
        if (pane_.Editor().IsFocused() && ImGui::GetIO().KeyCtrl && ImGui::IsKeyPressed(ImGuiKey_Enter, false) && !running && ready)
            RunStep(node.id);
    }

    if (ui::PrimaryButton(ICON_FA_PLAY " Run step", !running && ready, running ? "The Data Pipeline is running" : blocked,
                          ui::ButtonSize::Small))
        RunStep(node.id);
    if (ImGui::IsItemHovered())
        ImGui::SetTooltip("Saves the step, then runs the Data Pipeline through it and its checks (Ctrl+Enter in the query).");
    ImGui::SameLine();
    if (ui::SecondaryButton("Save to step", dirty && ready, !dirty ? "No changes to save" : blocked)) SaveDraft();
    if (dirty) {
        ImGui::SameLine();
        if (ui::LinkButton("Reset")) LoadStep(node.id);
    }
    ImGui::SameLine();
    if (ui::SecondaryButton("Open in Workbench")) OpenInDialog(node.id);
    ImGui::SameLine();
    if (ui::SecondaryButton("Add a step after " ICON_FA_CARET_DOWN)) ImGui::OpenPopup("##add_after");
    if (ImGui::BeginPopup("##add_after")) {
        RenderAddStepMenu(node.id);
        ImGui::EndPopup();
    }
    if (!message_.empty()) {
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextColored(message_error_ ? t.error : t.text_dim, "%s", message_.c_str());
        ImGui::PopTextWrapPos();
    }
    if (dirty && node.ran) ImGui::TextColored(t.text_dim, "Previous run (before these edits)");
    RenderResult(node);
}

// Guided mode: the operations as cards and the picked one's fields (the
// Workbench's guided editor); the library is a menu, the screen being narrower.
void PrepareView::RenderGuided(float height) {
    const ui::Tokens& t = ui::CurrentTokens();
    if (!guided_.Active()) {
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextColored(t.text_dim, "This step is written in SQL. A guided step builds it from operations instead; it replaces "
                                       "the query when you save (Reset brings the query back until then).");
        ImGui::PopTextWrapPos();
        if (ui::SecondaryButton("Start a guided step instead")) confirm_start_guided_ = true;
        if (confirm_start_guided_) {
            ImGui::SameLine();
            ImGui::AlignTextToFramePadding();
            ImGui::TextColored(t.warning, "Replace the query with operations?");
            ImGui::SameLine();
            if (ui::LinkButton("Yes, start")) {
                confirm_start_guided_ = false;
                guided_.Start();
            }
            ImGui::SameLine();
            if (ui::LinkButton("Cancel")) confirm_start_guided_ = false;
        }
        ImGui::Spacing();
        return;
    }
    // The tools beside Guided | SQL, or on the next line when they do not fit.
    const float tools = ui::ButtonWidth(ICON_FA_PLUS " Add an operation " ICON_FA_CHEVRON_DOWN, ui::ButtonSize::Small) +
                        ui::ButtonWidth("Start from a template " ICON_FA_CHEVRON_DOWN, ui::ButtonSize::Small) +
                        ui::ButtonWidth("Undo", ui::ButtonSize::Small) + ui::ButtonWidth("Redo", ui::ButtonSize::Small) +
                        ImGui::GetStyle().ItemSpacing.x * 3.0f;
    ImGui::SameLine(0.0f, 12.0f);
    if (ImGui::GetContentRegionAvail().x < tools) ImGui::NewLine();
    guided_.RenderAddMenu(ui::ButtonSize::Small);
    ImGui::SameLine();
    guided_.RenderTemplateButton(ui::ButtonSize::Small);
    ImGui::SameLine();
    if (ui::GhostButton("Undo", guided_.CanUndo(), "Nothing to undo")) guided_.Undo();
    ImGui::SameLine();
    if (ui::GhostButton("Redo", guided_.CanRedo(), "Nothing to redo")) guided_.Redo();

    // Rows after each operation: the last run's count per part, while the
    // operations still write that query.
    ::gui::GuidedEditor::CardFacts facts;
    const auto* loaded = NodeById(loaded_);
    if (parts_ && loaded && loaded->ran && loaded->error.empty() && parts_->done && parts_->error.empty() &&
        parts_->key == ResultKey(*loaded) && parts_->query == pane_.Text())
        facts.rows = &parts_->by_part;
    if (!guided_.Inputs().empty() && guided_.Inputs().front().table) facts.input_rows = guided_.Inputs().front().rows;
    facts.checks_after = checks_after_;

    const float width = ImGui::GetContentRegionAvail().x;
    const float spacing = ImGui::GetStyle().ItemSpacing.y;
    if (width >= 760.0f) {
        guided_.RenderCards(ImVec2(std::clamp(width * 0.4f, 300.0f, 420.0f), height), facts);
        ImGui::SameLine();
        if (::gui::sqlwb::BeginPanel("##prepare_guided_fields", ImVec2(0.0f, height), t.bg_panel)) guided_.RenderEditor();
        ::gui::sqlwb::EndPanel();
    } else {
        // Narrow (Properties docked beside): the fields below the cards.
        const float cards_h = std::floor(height * 0.45f);
        guided_.RenderCards(ImVec2(0.0f, cards_h), facts);
        if (::gui::sqlwb::BeginPanel("##prepare_guided_fields", ImVec2(0.0f, height - cards_h - spacing), t.bg_panel))
            guided_.RenderEditor();
        ::gui::sqlwb::EndPanel();
    }
}

void PrepareView::RenderOtherStep(const studio::GraphNode& node) {
    // Park SQL drafts before the non-SQL step can run or refresh the graph.
    if (loaded_ >= 0) LoadStep(-1);
    const ui::Tokens& t = ui::CurrentTokens();
    const ::gui::MLNode* step = editor_->FindStep(node.id);
    ImGui::AlignTextToFramePadding();
    ImGui::TextColored(t.text_bright, "%s", node.name.c_str());
    for (const auto& row : steps_)
        if (row.id == node.id) {
            ImGui::SameLine(0.0f, 10.0f);
            KindChip(row.kind == "step node" ? "step node" : row.kind + " node");
            if (!row.tip.empty()) {
                ImGui::PushTextWrapPos(0.0f);
                ImGui::TextColored(ToneColour(row.tone), "%s", row.tip.c_str());
                ImGui::PopTextWrapPos();
            }
        }
    const bool running = editor_->IsDataPipelineRunning();
    if (ui::PrimaryButton(ICON_FA_PLAY " Run step", !running, "The Data Pipeline is running", ui::ButtonSize::Small)) RunStep(node.id);
    ImGui::SameLine();
    if (ui::SecondaryButton("Open dialog")) OpenInDialog(node.id);
    ImGui::SameLine();
    if (ui::LinkButton("Show on canvas") && show_on_canvas) show_on_canvas({node.id});
    if (!message_.empty()) {
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextColored(message_error_ ? t.error : t.text_dim, "%s", message_.c_str());
        ImGui::PopTextWrapPos();
    }
    // A scale, power or log step: its own view (settings, before / after).
    if (transform_step::KindOf(node.type) != transform_step::Kind::None) {
        const auto context = editor_->GetDataStepContext(node.id);
        const studio::GraphNode* input = context.inputs.empty() ? nullptr : NodeById(context.inputs.front().id);
        transform_.Render(editor_, node, input);
        RenderResult(node);
        return;
    }
    // Its settings, as saved in the graph.
    if (step && !step->parameters.empty() &&
        ImGui::BeginTable("##settings", 2, ImGuiTableFlags_SizingStretchProp | ImGuiTableFlags_RowBg | ImGuiTableFlags_NoSavedSettings)) {
        ImGui::TableSetupColumn("setting", ImGuiTableColumnFlags_WidthStretch, 1.0f);
        ImGui::TableSetupColumn("value", ImGuiTableColumnFlags_WidthStretch, 2.4f);
        for (const auto& [key, value] : step->parameters) {
            if (value.empty()) continue;
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            ImGui::TextColored(t.text_dim, "%s", key.c_str());
            ImGui::TableNextColumn();
            const std::string shown = value.size() > 160 ? value.substr(0, 157) + "..." : value;
            ImGui::TextUnformatted(shown.c_str());
        }
        ImGui::EndTable();
    }
    ImGui::TextColored(t.text_faint, "Settings are changed in the node's dialog.");
    RenderResult(node);
}

void PrepareView::RenderResult(const studio::GraphNode& node) {
    const ui::Tokens& t = ui::CurrentTokens();
    ImGui::Spacing();
    if (editor_->IsDataPipelineRunning()) {
        ImGui::TextColored(t.info, ICON_FA_SPINNER " Running (Background Tasks shows the steps)");
        return;
    }
    if (node.stale) {
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextColored(t.warning, "An input changed. Run this step again to refresh its result.");
        ImGui::PopTextWrapPos();
        return;
    }
    if (!node.error.empty()) {
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextColored(t.error, ICON_FA_CIRCLE_XMARK " %s", node.error.c_str());
        ImGui::PopTextWrapPos();
        return;
    }
    if (!node.ran || node.output_dataset.empty()) {
        ImGui::TextColored(t.text_dim, "Not run in this session: Run step shows its rows here.");
        return;
    }
    const std::string key = ResultKey(node);
    if (key != grid_key_) {
        grid_key_ = key;
        grid_.SetTable(nullptr);
        if (auto table = DataRegistry::Instance().ReadTablePreview(node.output_dataset, kGridRows))
            grid_.SetTable(DataTableFromArrow(*table, node.name, kGridRows));
        if (count_worker_) count_worker_->Cancel();
        if (node.type == ::gui::NodeType::SQLQuery) StartPartCounts(node);
        else parts_.reset();
    }
    ImGui::TextColored(t.success, ICON_FA_CIRCLE_CHECK " %s rows", studio::Thousands(node.rows).c_str());
    ImGui::SameLine(0.0f, 8.0f);
    ImGui::TextColored(t.text_dim, "%lld columns \xC2\xB7 at %s%s", static_cast<long long>(node.columns), node.finished_at.c_str(),
                       node.rows > kGridRows ? " \xC2\xB7 the first 1,000 rows below" : "");
    // Rows each part of the query keeps.
    if (parts_ && parts_->key == key) {
        if (!parts_->done) {
            ImGui::TextColored(t.text_faint, "Counting the rows per part...");
        } else if (!parts_->error.empty()) {
            ImGui::TextColored(t.text_faint, "Rows per part not counted: %s", parts_->error.c_str());
        } else if (!parts_->counts.empty()) {
            std::string line = "rows per part: ";
            for (size_t i = 0; i < parts_->counts.size(); ++i)
                line += (i ? " " ICON_FA_ANGLE_RIGHT " " : "") + parts_->counts[i].first + " " + studio::Thousands(parts_->counts[i].second);
            ImGui::PushTextWrapPos(0.0f);
            ImGui::TextColored(t.text_dim, "%s", line.c_str());
            ImGui::PopTextWrapPos();
        }
    }
    if (grid_.HasData()) grid_.Render("##prepare_grid", ImVec2(0.0f, std::max(120.0f, ImGui::GetContentRegionAvail().y)));
}

}  // namespace cyxwiz
