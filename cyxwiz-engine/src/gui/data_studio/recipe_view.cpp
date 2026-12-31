#include "recipe_view.h"

#include "../icons.h"
#include "../node_editor.h"
#include "../ui_buttons.h"
#include "../ui_tokens.h"
#include "../ui_widgets.h"
#include "../../core/live_graph_compile.h"
#include "../../core/node_metadata_registry.h"

#include <algorithm>

namespace cyxwiz {

namespace {

using ::gui::NodeType;
using recipe::Group;

const char* kRowPayload = "CYXWIZ_RECIPE_ROW";
constexpr Group kGroups[] = {Group::First, Group::Once, Group::PerBatch, Group::Last};

float HandleWidth() { return ui::ButtonWidth(ICON_FA_GRIP_VERTICAL, ui::ButtonSize::Small); }

void Dimmed(const ImVec4& colour, const std::string& text) {
    if (text.empty()) return;
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextColored(colour, "%s", text.c_str());
    ImGui::PopTextWrapPos();
}

std::string LabelOf(const recipe::Addition& addition) {
    if (!addition.label.empty()) return addition.label;
    const auto* meta = NodeMetadataRegistry::Instance().GetMetadata(addition.type);
    return meta ? meta->name : std::string();
}

}  // namespace

RecipeKind* RecipeView::KindOf(const ::gui::NodeEditor* editor) const {
    if (!editor) return nullptr;
    const auto* live = editor->GetLiveCompile();
    const TrainingConfiguration* config = live ? live->Config() : nullptr;
    for (const auto& kind : kinds_)
        if (kind->Shows(*editor, config)) return kind.get();
    return nullptr;
}

void RecipeView::AddStep(::gui::NodeEditor* editor, const recipe::Recipe& recipe, const recipe::Addition& addition) {
    added_before_ = editor->LastAddedStep();
    open_added_ = addition.opens_dialog;
    editor->RequestStepAfter(addition.after, addition.type, addition.name, addition.parameters, recipe.Type().OutputOf(addition.after));
    Say("Added " + (addition.name.empty() ? LabelOf(addition) : addition.name) + " (Ctrl+Z on the canvas undoes it).");
}

void RecipeView::RenderAddMenu(::gui::NodeEditor* editor, const recipe::Recipe& recipe, const std::vector<recipe::Addition>& additions) {
    const auto& registry = NodeMetadataRegistry::Instance();
    const auto item = [&](const recipe::Addition& addition) {
        const auto* meta = registry.GetMetadata(addition.type);
        if (!meta || meta->status != NodeImplementationStatus::Implemented) return;
        ImGui::PushID(static_cast<int>(&addition - additions.data()));
        if (ImGui::MenuItem((meta->icon + "  " + LabelOf(addition)).c_str(), nullptr, false, addition.refusal.empty()))
            AddStep(editor, recipe, addition);
        const std::string& tip = !addition.refusal.empty() ? addition.refusal
                                 : !addition.tip.empty()   ? addition.tip
                                                           : meta->brief_description;
        if (!tip.empty() && ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) ImGui::SetTooltip("%s", tip.c_str());
        ImGui::PopID();
    };
    // The steps on their own first, then a submenu per heading, in their order.
    std::vector<std::string> headings;
    for (const auto& addition : additions) {
        if (addition.heading.empty()) item(addition);
        else if (std::find(headings.begin(), headings.end(), addition.heading) == headings.end()) headings.push_back(addition.heading);
    }
    if (!headings.empty() && std::any_of(additions.begin(), additions.end(), [](const auto& a) { return a.heading.empty(); }))
        ImGui::Separator();
    for (const std::string& heading : headings) {
        if (!ImGui::BeginMenu(heading.c_str())) continue;
        for (const auto& addition : additions)
            if (addition.heading == heading) item(addition);
        ImGui::EndMenu();
    }
}

void RecipeView::DropTarget(::gui::NodeEditor* editor, const recipe::Recipe& recipe, size_t index) {
    const ImVec2 lo = ImGui::GetItemRectMin(), hi = ImGui::GetItemRectMax();
    if (!ImGui::BeginDragDropTarget()) return;
    const auto& rows = recipe.Rows();
    if (const ImGuiPayload* payload = ImGui::AcceptDragDropPayload(
            kRowPayload, ImGuiDragDropFlags_AcceptBeforeDelivery | ImGuiDragDropFlags_AcceptNoDrawDefaultRect)) {
        const int node = *static_cast<const int*>(payload->Data);
        const auto dragged = std::find_if(rows.begin(), rows.end(), [node](const recipe::Row& r) { return r.node_id == node; });
        if (dragged == rows.end()) {
            ImGui::EndDragDropTarget();
            return;
        }
        const auto from = static_cast<size_t>(dragged - rows.begin());
        // The upper half puts it before this row (after the one above), the
        // lower half after it, where the row takes both.
        const recipe::Drop drop = rows[index].drop;
        const bool before = drop == recipe::Drop::Before ||
                            (drop != recipe::Drop::After && ImGui::GetMousePos().y < (lo.y + hi.y) * 0.5f);
        const long long after = static_cast<long long>(index) - (before ? 1 : 0);
        const std::string refusal = recipe.MoveRefusal(from, after);
        const bool same = refusal.empty() && recipe.MoveChangesNothing(from, after);
        if (!refusal.empty()) {
            ImGui::SetTooltip("%s", refusal.c_str());
        } else if (!same) {
            // Where it lands: a wash on this row and a mark on the side it goes.
            const ui::Tokens& t = ui::CurrentTokens();
            ImDrawList* dl = ImGui::GetWindowDrawList();
            dl->AddRectFilled(lo, hi, ui::ToU32(t.hover), 4.0f);
            const float y = before ? lo.y - 3.0f : hi.y + 1.0f;
            dl->AddRectFilled(ImVec2(lo.x, y), ImVec2(hi.x, y + 2.0f), ui::ToU32(t.accent), 1.0f);
        }
        if (payload->IsDelivery() && !same) {
            const int target = refusal.empty() ? recipe.NodeBefore(from, after) : -1;
            if (target >= 0) {
                editor->RequestMoveStep(node, target, recipe.Type().OutputOf(target));
                Say("Moved " + rows[from].name + " (Ctrl+Z on the canvas undoes it).");
            } else if (!refusal.empty()) {
                Say(refusal, true);
            }
        }
    }
    ImGui::EndDragDropTarget();
}

void RecipeView::RenderRow(::gui::NodeEditor* editor, const recipe::Recipe& recipe, size_t index) {
    const ui::Tokens& t = ui::CurrentTokens();
    const recipe::Row& row = recipe.Rows()[index];
    ImGui::PushID(row.node_id >= 0 ? row.node_id : static_cast<int>(index) + 100000);
    ImGui::BeginGroup();
    // The handle: drag the row to move its node.
    if (row.can_move) {
        ui::GhostButton(ICON_FA_GRIP_VERTICAL "##drag");
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Drag to move this step; its node moves on the canvas");
        if (ImGui::BeginDragDropSource()) {
            ImGui::SetDragDropPayload(kRowPayload, &row.node_id, sizeof(row.node_id));
            ImGui::TextUnformatted(row.name.c_str());
            ImGui::EndDragDropSource();
        }
    } else {
        ImGui::Dummy(ImVec2(HandleWidth(), ImGui::GetFrameHeight()));
    }
    ImGui::SameLine();
    const ImVec2 picture = kind_->PictureSize();
    kind_->Picture(row);
    ImGui::SameLine(0.0f, 12.0f);
    // Window-local x of the panel's right edge: nothing runs past it.
    const float right = ImGui::GetCursorPosX() + ImGui::GetContentRegionAvail().x;
    ImGui::BeginGroup();
    const float text_x = ImGui::GetCursorPosX();
    ImGui::PushTextWrapPos(std::max(right, text_x + 1.0f));
    ImGui::TextUnformatted(row.name.c_str());
    ImGui::PopTextWrapPos();
    ImGui::PushTextWrapPos(std::max(std::min(text_x + 320.0f, right), text_x + 1.0f));
    if (row.output.empty()) ImGui::TextColored(t.text_dim, "%s", row.what.c_str());
    else ImGui::TextColored(t.text_dim, "%s \xC2\xB7 %s", row.what.c_str(), row.output.c_str());
    if (const auto* live = editor->GetLiveCompile(); live && row.node_id >= 0)
        if (const std::string error = live->NodeErrorMessage(row.node_id); !error.empty()) ImGui::TextColored(t.error, "%s", error.c_str());
    ImGui::PopTextWrapPos();
    ImGui::EndGroup();
    kind_->More(row, right, HandleWidth() + picture.x + 20.0f);
    // Actions, right aligned (on the next row when there is no room).
    const char* settings_label = open_settings_ == row.node_id ? "Hide settings" : "Settings";
    const float actions_w = ui::ButtonWidth(settings_label, ui::ButtonSize::Small) +
                            ui::ButtonWidth("Open dialog", ui::ButtonSize::Small) + ImGui::CalcTextSize("Show on canvas").x +
                            (row.can_remove ? ui::ButtonWidth("Remove", ui::ButtonSize::Small) : 0.0f) +
                            4.0f * ImGui::GetStyle().ItemSpacing.x + 16.0f;
    ui::SameLineRight(actions_w);
    if (row.node_id >= 0) {
        if (ui::LinkButton("Show on canvas") && show_on_canvas) show_on_canvas({row.node_id});
        ImGui::SameLine();
        if (ui::SecondaryButton(settings_label)) open_settings_ = open_settings_ == row.node_id ? -1 : row.node_id;
        ImGui::SameLine();
        if (ui::SecondaryButton("Open dialog")) editor->RequestOpenNode(row.node_id);
        if (row.can_remove) {
            ImGui::SameLine();
            if (ui::DangerButton("Remove")) {
                editor->RequestRemoveStep(row.node_id);
                Say("Removed " + row.name + " (Ctrl+Z on the canvas undoes it).");
                if (open_settings_ == row.node_id) open_settings_ = -1;
            }
        }
    }
    ImGui::EndGroup();
    // Dropping a row here puts it before or after this one.
    DropTarget(editor, recipe, index);

    // Its settings, with Properties' own editor.
    if (open_settings_ == row.node_id && row.node_id >= 0) {
        ::gui::MLNode* node = editor->GetNodeForConfiguration(row.node_id);
        ::gui::Properties* properties = editor->GetPropertiesPanel();
        if (node && properties) {
            std::string key = std::to_string(node->id);
            for (const auto& [k, v] : node->parameters) key += "|" + k + "=" + v;
            if (key != settings_key_) {
                properties->BuildSettingsRows(*node, settings_);
                settings_key_ = key;
            }
            const float indent = HandleWidth() + picture.x + 24.0f;
            ImGui::Indent(indent);
            properties->RenderSettingsRows(*node, settings_);
            ImGui::Unindent(indent);
        } else {
            ImGui::TextColored(t.text_dim, "Open the node's recipe on the canvas to change its settings.");
        }
    }
    ImGui::PopID();
}

void RecipeView::RenderGroup(::gui::NodeEditor* editor, const recipe::Recipe& recipe, Group group) {
    const recipe::Steps::Words words = recipe.Type().GroupWords(group);
    if (words.title.empty()) return;
    const ui::Tokens& t = ui::CurrentTokens();
    const auto& rows = recipe.Rows();
    const bool has_rows = std::any_of(rows.begin(), rows.end(), [group](const recipe::Row& row) { return row.group == group; });
    const auto additions = recipe.Additions(group);
    if (!has_rows && additions.empty() && words.none.empty()) return;
    ImGui::PushID(static_cast<int>(group));
    ui::BeginCard("recipe_group");
    ImGui::TextColored(t.text_bright, "%s", words.title.c_str());
    Dimmed(t.text_dim, words.note);
    if (!has_rows) Dimmed(t.text_dim, words.none);
    for (size_t i = 0; i < rows.size(); ++i)
        if (rows[i].group == group) RenderRow(editor, recipe, i);
    if (!additions.empty()) {
        const bool filters_only = std::all_of(additions.begin(), additions.end(),
                                              [](const auto& a) { return a.type == NodeType::FilterRows; });
        const char* add = group == Group::PerBatch ? "+ Add an augmentation" : filters_only ? "+ Add a filter" : "+ Add a step";
        if (ui::SecondaryButton(add)) ImGui::OpenPopup("##add_menu");
        if (ImGui::BeginPopup("##add_menu")) {
            RenderAddMenu(editor, recipe, additions);
            ImGui::EndPopup();
        }
    }
    ui::EndCard();
    ImGui::PopID();
}

void RecipeView::RenderHeader(const recipe::Recipe& recipe) {
    const ui::Tokens& t = ui::CurrentTokens();
    ImGui::TextColored(t.text_bright, "Recipe");
    Dimmed(t.text_dim, recipe.Type().Subtitle());
    const std::string sample = kind_->SampleText();
    if (sample.empty()) {
        Dimmed(t.text_faint, kind_->NoSampleText());
        return;
    }
    const float width = ImGui::CalcTextSize(sample.c_str()).x + ui::ButtonWidth("Next sample", ui::ButtonSize::Small) + 24.0f;
    if (width <= ImGui::GetContentRegionAvail().x) {
        ui::SameLineRight(width);
        ImGui::AlignTextToFramePadding();
        ImGui::TextColored(t.text_dim, "%s", sample.c_str());
        ImGui::SameLine();
    } else {
        Dimmed(t.text_dim, sample);
    }
    if (ui::SecondaryButton("Next sample")) kind_->NextSample();
}

// A step for what Profile found: shown, not added by itself.
void RecipeView::RenderProposal(::gui::NodeEditor* editor, const recipe::Recipe& recipe) {
    const ui::Tokens& t = ui::CurrentTokens();
    const recipe::Proposal proposal = propose_(recipe);
    bool done = false;
    ui::BeginCard("recipe_proposal");
    ImGui::TextColored(t.text_bright, "To fix");
    Dimmed(t.text, proposal.why);
    if (proposal.present >= 0) {
        Dimmed(t.text_dim, proposal.present_text);
        if (ui::SecondaryButton("Show its settings")) {
            open_settings_ = proposal.present;
            done = true;
        }
        ui::NextInRow("Close", ui::ButtonSize::Small);
    } else {
        for (size_t i = 0; i < proposal.additions.size(); ++i) {
            const recipe::Addition& addition = proposal.additions[i];
            const auto* meta = NodeMetadataRegistry::Instance().GetMetadata(addition.type);
            const std::string label = addition.label.empty() ? "Add " + LabelOf(addition) : addition.label;
            ImGui::PushID(static_cast<int>(i));
            if (i > 0) ui::NextInRow(label.c_str(), ui::ButtonSize::Small);
            const bool can = addition.refusal.empty();
            if (i == 0 ? ui::PrimaryButton(label.c_str(), can, addition.refusal.c_str(), ui::ButtonSize::Small)
                       : ui::SecondaryButton(label.c_str(), can, addition.refusal.c_str())) {
                AddStep(editor, recipe, addition);
                done = true;
            }
            if (can) ui::Tooltip(!addition.tip.empty() || !meta ? addition.tip.c_str() : meta->brief_description.c_str());
            ImGui::PopID();
        }
        if (!proposal.additions.empty()) ui::NextInRow("Close", ui::ButtonSize::Small);
    }
    if (ui::GhostButton("Close")) done = true;
    ui::EndCard();
    if (done) propose_ = nullptr;
}

void RecipeView::Render(::gui::NodeEditor* editor) {
    const ui::Tokens& t = ui::CurrentTokens();
    if (!editor) return;
    RecipeKind* kind = KindOf(editor);
    if (kind != kind_) {
        Leave();
        kind_ = kind;
    }
    if (!kind_) return;
    const auto* live = editor->GetLiveCompile();
    const TrainingConfiguration* config = live ? live->Config() : nullptr;
    if (graph_ != editor->GraphGeneration()) {
        message_.clear();
        open_settings_ = -1;
        settings_key_.clear();
        open_added_ = false;
        kind_->Restart();
        graph_ = editor->GraphGeneration();
    }
    if (proposed_in_.value_or(graph_) != graph_) propose_ = nullptr;
    proposed_in_ = graph_;
    // A step added a frame ago whose dialog opens with it.
    if (open_added_ && !editor->HasPendingStepRequests()) {
        open_added_ = false;
        if (const int added = editor->LastAddedStep(); added >= 0 && added != added_before_) editor->RequestOpenNode(added);
    }
    int input_id = -1;
    for (const auto& node : editor->GetNodes())
        if (node.type == NodeType::DataInput && (input_id < 0 || (config && node.id == config->data_source_node_id))) input_id = node.id;
    // Not each frame: a filter can name a hundred thousand files.
    const auto read = std::tuple(input_id, live ? live->GraphRevision() : 0, live ? live->ResultSerial() : 0);
    if (!live || read != filters_read_) {
        filters_ = recipe::FiltersOf(input_id, editor->GetNodes(), editor->GetLinks(), config);
        filters_read_ = read;
    }
    const recipe::Recipe recipe(input_id, filters_, kind_->Steps(*editor, config));
    if (!recipe.Type().Reason().empty() || !config) {
        ImGui::TextColored(t.text_bright, "Recipe");
        Dimmed(t.text_dim, recipe.Type().Reason());
        return;
    }
    kind_->Refresh(*config);

    RenderHeader(recipe);
    Dimmed(message_error_ ? t.caution : t.text_dim, message_);
    ImGui::Spacing();
    const float gap = ImGui::GetStyle().ItemSpacing.x * 2.0f, side = kind_->SideWidth();
    const bool beside = side > 0.0f && ImGui::GetContentRegionAvail().x >= side + gap + 560.0f;
    if (beside) ImGui::BeginChild("##recipe_steps", ImVec2(ImGui::GetContentRegionAvail().x - side - gap, 0.0f), ImGuiChildFlags_AutoResizeY);
    if (propose_) RenderProposal(editor, recipe);
    for (const Group group : kGroups) RenderGroup(editor, recipe, group);
    Dimmed(t.text_faint, "Drag a row by its handle to move its step; the canvas follows, and a move that cannot work says why. "
                         "Settings change the node itself.");
    if (beside) {
        ImGui::EndChild();
        ImGui::SameLine(0.0f, gap);
        ImGui::BeginChild("##recipe_side", ImVec2(side, 0.0f), ImGuiChildFlags_AutoResizeY);
    }
    if (side > 0.0f) kind_->RenderSide();
    if (beside) ImGui::EndChild();
}

}  // namespace cyxwiz
