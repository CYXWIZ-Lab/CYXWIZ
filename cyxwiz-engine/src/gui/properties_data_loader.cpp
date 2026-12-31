// A Data Loader in the Properties panel: its pins, above its settings, and how
// a run ends, one row over two settings (core/data_loader_presentation.h).

#include "properties.h"

#include "../core/data_loader_facts.h"
#include "../core/live_graph_compile.h"
#include "data_loader_widgets.h"
#include "icons.h"
#include "node_editor.h"
#include "properties_rows.h"
#include "ui_buttons.h"
#include "ui_tokens.h"
#include "ui_widgets.h"

#include <imgui.h>

namespace gui {

namespace view = cyxwiz::loader_view;

void Properties::RefreshLoaderFacts(const MLNode& node) {
    if (node.type != NodeType::DataLoader || !node_editor_) return;
    const auto now = std::chrono::steady_clock::now();
    if (loader_facts_node_ == node.id && now - loader_facts_time_ < std::chrono::seconds(1)) return;
    loader_facts_node_ = node.id;
    loader_facts_time_ = now;
    if (!loader_facts_) loader_facts_ = std::make_unique<cyxwiz::DataLoaderFacts>();
    std::vector<NodeLink> links;
    if (loader_facts_->Refresh(node, {node_editor_->GetNodes(), node_editor_->LinksOn(node.id, links), live_compile_ ? live_compile_->CleanConfig() : nullptr,
                                      live_compile_ ? live_compile_->Config() : nullptr,
                                      [this](int id) { return node_editor_->LastRunResult(id).value_or(std::string()); }}))
        ++facts_serial_;
}

void Properties::RenderLoaderPins(MLNode& node) {
    if (!view_.loader_pins || !node_editor_) return;
    if (!ImGui::TreeNodeEx("Pins", ImGuiTreeNodeFlags_DefaultOpen)) return;
    const auto& t = cyxwiz::ui::CurrentTokens();
    const auto wrapped = [](const ImVec4& colour, const std::string& text) {
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextColored(colour, "%s", text.c_str());
        ImGui::PopTextWrapPos();
    };
    const auto& pins = *view_.loader_pins;
    if (!pins.view.note.empty()) wrapped(t.text_dim, pins.view.note);
    if (!pins.node.problem.empty()) wrapped(t.warning, pins.node.problem);

    int removed = -1;
    if (ImGui::BeginTable("##pins", 4, ImGuiTableFlags_SizingFixedFit)) {
        ImGui::TableSetupColumn("use");
        ImGui::TableSetupColumn("name", ImGuiTableColumnFlags_WidthStretch, 1.0f);
        ImGui::TableSetupColumn("type");
        ImGui::TableSetupColumn("wired", ImGuiTableColumnFlags_WidthStretch, 1.2f);
        for (const view::PinRow& row : pins.view.rows) {
            ImGui::PushID(static_cast<int>(row.at));
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            bool used = true;
            const char* kept = data_loader_ui::WhyPinStays(pins.node, pins.view.rows.size());
            ImGui::BeginDisabled(kept != nullptr);
            if (ImGui::Checkbox("##use", &used)) removed = static_cast<int>(row.at);
            ImGui::EndDisabled();
            cyxwiz::ui::Tooltip(kept        ? kept
                                : row.wired ? "Remove this pin, and its wires with it. Undo brings both back."
                                            : "Remove this pin. Its column is then not used.");
            ImGui::TableNextColumn();
            ImGui::AlignTextToFramePadding();
            ImGui::TextUnformatted(row.name.c_str());
            cyxwiz::ui::Tooltip((row.name + ": " + row.reads + "\nIn a batch: " + row.in_a_batch + "\nShorter rows: " + row.shorter_rows).c_str());
            ImGui::TableNextColumn();
            data_loader_ui::TypeWord(row.type, row.type_place);
            ImGui::TableNextColumn();
            ImGui::AlignTextToFramePadding();
            ImGui::PushTextWrapPos(0.0f);
            ImGui::TextColored(!row.problem.empty() || !row.wired ? t.warning : t.text_dim, ICON_FA_ARROW_RIGHT " %s", row.wired_to.c_str());
            ImGui::PopTextWrapPos();
            if (!row.wires.empty()) cyxwiz::ui::Tooltip(row.wires.c_str());
            ImGui::PopID();
        }
        ImGui::EndTable();
    }
    for (const view::PinRow& row : pins.view.rows)
        if (!row.problem.empty()) wrapped(t.warning, row.problem);
    if (loader_facts_ && loader_facts_->Facts().looking) ImGui::TextColored(t.running, "Finding the types of the columns...");
    const bool open = !pins.view.unused_line.empty() && cyxwiz::ui::LinkButton(pins.view.unused_line.c_str());
    if (!pins.view.unused_line.empty()) cyxwiz::ui::Tooltip("Open the Data Loader's dialog, where a column gets a pin of its own");
    ImGui::TreePop();

    if (removed >= 0) {
        node_editor_->ApplyPinsChange(node.id, cyxwiz::RemovePin(pins.node.pins, static_cast<size_t>(removed)));
        NotifyEdited();
    } else if (open) {
        ConfigureNode(&node);
    }
}

void Properties::RenderStopAfter(MLNode& node, const cyxwiz::properties_view::Setting& row) {
    const std::string tip = "End the run after this many optimizer steps, or minutes of training, with its last validation "
                            "and checkpoint. All epochs: no limit";
    properties_rows::Label(row.label.c_str(), false, tip.c_str());
    view::Settings settings(node.parameters);
    if (data_loader_ui::StopAfterEditor(settings, ImGui::GetContentRegionAvail().x)) {
        settings.WriteTo(node.parameters);
        NotifyEdited();
    }
    properties_rows::Status(row.key.c_str());
    if (const std::string also = view::AlsoStopsAfter(settings); !also.empty()) properties_rows::Note(also.c_str());
}

}  // namespace gui
