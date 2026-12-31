// The Data Loader's dialog: the Pins tab. Every change is made to the list the
// dialog holds; the node, and its wires, follow at Apply.

#include "../core/data_parts.h"
#include "../core/data_types.h"
#include "data_loader_dialog.h"
#include "data_loader_widgets.h"
#include "icons.h"
#include "node_editor.h"
#include "ui_buttons.h"
#include "ui_tokens.h"
#include "ui_widgets.h"

#include <algorithm>
#include <climits>

namespace gui {

namespace view = cyxwiz::loader_view;
namespace ui = cyxwiz::ui;

namespace {

void Wrapped(const ImVec4& colour, const std::string& text) {
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextColored(colour, "%s", text.c_str());
    ImGui::PopTextWrapPos();
}

void Cell(const std::string& text) {
    ImGui::TableNextColumn();
    ImGui::AlignTextToFramePadding();
    ImGui::TextColored(ui::CurrentTokens().text_dim, "%s", text.c_str());
    if (ImGui::GetItemRectSize().x > ImGui::GetColumnWidth()) ui::Tooltip(text.c_str());
}

}  // namespace

void DataLoaderDialog::BuildPinsView() {
    std::vector<NodeLink> links;
    if (node_editor_)
        pins_view_ = view::BuildPins(pins_.Pins(), pins_.Before(), *node_, node_editor_->GetNodes(), node_editor_->LinksOn(node_->id, links),
                                     Facts(), settings_.Int("batch_size"));
}

void DataLoaderDialog::RenderPinRow(const view::PinRow& row) {
    const auto& t = ui::CurrentTokens();
    const auto& pins = pins_.Pins();
    const cyxwiz::DataPin& pin = pins[row.at];
    const auto type = cyxwiz::TypesOfData::Instance().Find(pin.type);
    const auto edited = [&](cyxwiz::DataPin now) {
        cyxwiz::PinsChange change;
        change.pins = pins;
        change.pins[row.at] = std::move(now);
        change_ = std::move(change);
    };
    ImGui::PushID(static_cast<int>(row.at));
    ImGui::TableNextRow();

    ImGui::TableNextColumn();
    bool used = true;
    const char* kept = data_loader_ui::WhyPinStays(node_pins_, pins.size());
    ImGui::BeginDisabled(kept != nullptr);
    if (ImGui::Checkbox("##use", &used)) change_ = cyxwiz::RemovePin(pins, row.at);
    ImGui::EndDisabled();
    ui::Tooltip(kept ? kept : row.wired ? "Remove this pin; Apply then takes its wires away too" : "Remove this pin. Its column is then not used.");

    ImGui::BeginDisabled(node_pins_.fixed);
    ImGui::TableNextColumn();
    std::string name = pin.name;
    if (ui::TextField("##name", &name)) {
        cyxwiz::DataPin now = pin;
        now.name = view::CheckedPinName(pins, row.at, name, name_problem_);
        if (name_problem_.empty() && now.name != pin.name) edited(std::move(now));
    }

    ImGui::TableNextColumn();
    data_loader_ui::TypeDot(row.type_place);
    ImGui::SetNextItemWidth(-FLT_MIN);
    if (ImGui::BeginCombo("##type", row.type.c_str())) {
        for (const view::TypeChoiceRow& choice : view::TypeChoices(pin, Facts())) {
            ImGui::BeginDisabled(!choice.problem.empty());
            data_loader_ui::TypeDot(choice.place);
            if (ImGui::Selectable(choice.word.c_str(), choice.id == pin.type)) edited(view::WithType(pin, choice.id));
            ImGui::EndDisabled();
            if (!choice.problem.empty()) ui::Tooltip(choice.problem.c_str());
        }
        ImGui::EndCombo();
    }

    ImGui::TableNextColumn();
    ImGui::SetNextItemWidth(-FLT_MIN);
    if (ImGui::BeginCombo("##column", row.reads.c_str())) {
        const auto choices = view::ColumnChoices(pins, row.at, Facts());
        ImGuiListClipper clipper;
        clipper.Begin(static_cast<int>(choices.size()));
        while (clipper.Step()) {
            for (int i = clipper.DisplayStart; i < clipper.DisplayEnd; ++i) {
                const view::ColumnChoice& choice = choices[static_cast<size_t>(i)];
                ImGui::PushID(i);
                if (ImGui::Selectable(choice.words.c_str(), choice.chosen)) edited(view::WithColumn(pin, choice, Facts()));
                if (!choice.note.empty()) {
                    ImGui::SameLine();
                    ImGui::TextDisabled("%s", choice.note.c_str());
                }
                ImGui::PopID();
            }
        }
        ImGui::EndCombo();
    } else {
        ui::Tooltip(row.reads.c_str());
    }

    ImGui::TableNextColumn();
    if (type && type->stored_as.size() > 1) {
        ImGui::SetNextItemWidth(-FLT_MIN);
        if (ImGui::BeginCombo("##stored", row.stored_as.c_str())) {
            for (size_t i = 0; i < type->stored_as.size(); ++i) {
                const char* word = cyxwiz::StoredTypeId(type->stored_as[i]);
                if (!ImGui::Selectable(word, row.stored_as == word)) continue;
                cyxwiz::DataPin now = pin;
                now.stored_as.reset();  // the type's first is what a pin without the setting has
                if (i > 0) now.stored_as = type->stored_as[i];
                edited(std::move(now));
            }
            ImGui::EndCombo();
        }
    } else {
        ImGui::AlignTextToFramePadding();
        ImGui::TextColored(t.text_dim, "%s", row.stored_as.c_str());
    }

    Cell(row.in_a_batch);

    ImGui::TableNextColumn();
    if (type && type->join == cyxwiz::TypeOfData::Join::Fill && type->shorter_rows.size() > 1) {
        ImGui::SetNextItemWidth(-FLT_MIN);
        if (ImGui::BeginCombo("##shorter", row.shorter_rows.c_str())) {
            for (size_t i = 0; i < type->shorter_rows.size(); ++i) {
                const cyxwiz::ShorterRows& way = type->shorter_rows[i];
                if (!ImGui::Selectable(way.words.c_str(), way.words == row.shorter_rows)) continue;
                cyxwiz::DataPin now = pin;
                now.shorter_rows = i > 0 ? way.id : std::string();
                edited(std::move(now));
            }
            ImGui::EndCombo();
        }
    } else {
        ImGui::AlignTextToFramePadding();
        ImGui::TextColored(t.text_dim, "%s", row.shorter_rows.c_str());
    }

    ImGui::TableNextColumn();
    if (row.can_cut) {
        const std::string shown = pin.cut_after > 0 ? std::to_string(pin.cut_after) : "never";
        ImGui::SetNextItemWidth(-FLT_MIN);
        if (ImGui::BeginCombo("##cut", shown.c_str())) {
            cyxwiz::DataPin now = pin;
            if (ImGui::Selectable("never", pin.cut_after == 0)) {
                now.cut_after = 0;
                edited(std::move(now));
            } else {
                int steps = static_cast<int>(std::clamp<int64_t>(pin.cut_after, 0, INT_MAX));
                ImGui::AlignTextToFramePadding();
                ImGui::TextUnformatted("after");
                ImGui::SameLine();
                if (ui::NumberField("##steps", &steps, 1, INT_MAX, 0, 80.0f, "Longer rows lose what comes after")) {
                    now.cut_after = steps;
                    edited(std::move(now));
                }
                ImGui::SameLine();
                ImGui::TextUnformatted(row.cut_unit.c_str());
            }
            ImGui::EndCombo();
        }
    }
    ImGui::EndDisabled();

    ImGui::TableNextColumn();
    ImGui::AlignTextToFramePadding();
    ImGui::TextColored(!row.wired || !row.problem.empty() ? t.warning : t.text, "%s", row.nodes.c_str());
    if (!row.wires.empty()) ui::Tooltip(row.wires.c_str());

    ImGui::TableNextColumn();
    const char* fixed = node_pins_.fixed ? view::kFixedPinsNote : nullptr;
    if (ui::GhostButton(ICON_FA_CARET_UP "##up", !fixed && row.at > 0, fixed ? fixed : "It is the first"))
        change_ = cyxwiz::MovePin(pins, row.at, row.at - 1);
    ImGui::SameLine(0.0f, 2.0f);
    if (ui::GhostButton(ICON_FA_CARET_DOWN "##down", !fixed && row.at + 1 < pins.size(), fixed ? fixed : "It is the last"))
        change_ = cyxwiz::MovePin(pins, row.at, row.at + 1);
    ImGui::PopID();
}

// The columns no pin reads, below the pins: their tick gives them one.
void DataLoaderDialog::RenderUnusedColumns() {
    const auto& t = ui::CurrentTokens();
    const auto& unused = pins_view_.unused;
    ImGuiListClipper clipper;
    clipper.Begin(static_cast<int>(unused.size()));
    while (clipper.Step()) {
        for (int i = clipper.DisplayStart; i < clipper.DisplayEnd; ++i) {
            const view::UnusedColumn& column = unused[static_cast<size_t>(i)];
            const char* why = node_pins_.fixed ? view::kFixedPinsNote : column.note.empty() ? nullptr : column.note.c_str();
            ImGui::PushID(1000000 + i);
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            bool used = false;
            ImGui::BeginDisabled(why != nullptr);
            if (ImGui::Checkbox("##use", &used) && column.column < Facts().set.size())
                change_ = cyxwiz::AddPin(pins_.Pins(), view::PinFor(Facts().set[column.column]));
            ImGui::EndDisabled();
            ui::Tooltip(why ? why : "Give this column a pin");
            ImGui::TableNextColumn();
            ImGui::TableNextColumn();
            if (column.type.empty()) {
                ImGui::AlignTextToFramePadding();
                ImGui::TextColored(t.text_faint, "-");
            } else {
                data_loader_ui::TypeDot(column.type_place);
                ImGui::TextColored(t.text_dim, "%s", column.type.c_str());
            }
            Cell(column.name);
            ImGui::TableSetColumnIndex(8);
            ImGui::AlignTextToFramePadding();
            ImGui::TextColored(t.text_faint, "not used");
            if (why) ui::Tooltip(why);
            ImGui::PopID();
        }
    }
}

void DataLoaderDialog::RenderMatch() {
    const auto& t = ui::CurrentTokens();
    ui::BeginCard("##match");
    // It can say what is wrong and have nothing to change.
    const bool changes = match_->change.pins != pins_.Pins();
    ImGui::TextUnformatted(changes                 ? "Matching the pins to the data would do this:"
                           : match_->lines.empty() ? "The pins fit the data: nothing would change."
                                                   : "The pins would stay as they are:");
    for (const std::string& line : match_->lines) Wrapped(t.text, line);
    if (!changes) {
        if (ui::SecondaryButton("Close##match")) match_.reset();
    } else {
        ImGui::TextColored(t.text_dim, "The wires of the pins that stay are kept. Apply writes it into the graph.");
        const bool match = ui::SecondaryButton("Match them");
        ImGui::SameLine();
        const bool leave = ui::SecondaryButton("Leave them as they are");
        if (match) {
            change_ = std::move(match_->change);
            match_taken_ = true;
        }
        if (match || leave) match_.reset();
    }
    ui::EndCard();
}

void DataLoaderDialog::RenderPins() {
    const auto& t = ui::CurrentTokens();
    Wrapped(t.text_dim, "One pin for each column you use. The type comes from the data; change it here if it was read wrong. "
                        "Pins are saved with the graph, so a wire never moves.");
    if (node_pins_.fixed) Wrapped(t.text_dim, view::kFixedPinsNote);
    if (!node_pins_.problem.empty() && !pins_.Changed()) Wrapped(t.warning, node_pins_.problem);
    if (!pins_view_.note.empty()) Wrapped(t.warning, pins_view_.note);

    change_.reset();
    const ImGuiTableFlags flags = ImGuiTableFlags_SizingStretchProp | ImGuiTableFlags_ScrollY | ImGuiTableFlags_RowBg;
    const float line = ImGui::GetFrameHeightWithSpacing();
    const float rows = static_cast<float>(pins_view_.rows.size() + pins_view_.unused.size()) + 1.5f;
    const float height = std::min(rows * line, std::max(6.0f * line, ImGui::GetContentRegionAvail().y - 8.0f * line));
    if (ImGui::BeginTable("##pins", 10, flags, ImVec2(0.0f, height))) {
        const auto fixed = ImGuiTableColumnFlags_WidthFixed;
        const auto stretch = ImGuiTableColumnFlags_WidthStretch;
        ImGui::TableSetupScrollFreeze(0, 1);
        ImGui::TableSetupColumn("use", fixed, 34.0f);
        ImGui::TableSetupColumn("pin", stretch, 1.0f);
        ImGui::TableSetupColumn("type", stretch, 1.2f);
        ImGui::TableSetupColumn("column", stretch, 1.3f);
        ImGui::TableSetupColumn("stored as", fixed, 84.0f);
        ImGui::TableSetupColumn("in a batch", stretch, 1.0f);
        ImGui::TableSetupColumn("shorter rows", stretch, 1.7f);
        ImGui::TableSetupColumn("cut after", fixed, 84.0f);
        ImGui::TableSetupColumn("wired to", stretch, 1.1f);
        ImGui::TableSetupColumn("##order", fixed, 56.0f);
        ImGui::TableHeadersRow();
        for (const view::PinRow& row : pins_view_.rows) RenderPinRow(row);
        RenderUnusedColumns();
        ImGui::EndTable();
    }
    if (!name_problem_.empty()) ImGui::TextColored(t.warning, "%s", name_problem_.c_str());
    for (const view::PinRow& row : pins_view_.rows)
        if (!row.problem.empty()) Wrapped(t.warning, row.problem);
    if (Facts().looking) ImGui::TextColored(t.running, "Finding the types of the columns...");

    if (ui::SecondaryButton("Add a pin", !node_pins_.fixed, view::kFixedPinsNote)) {
        cyxwiz::DataPin pin;
        pin.name = "pin";
        pin.type = cyxwiz::kNumbersType;
        change_ = cyxwiz::AddPin(pins_.Pins(), std::move(pin));
    }
    ImGui::SameLine();
    const char* why = node_pins_.fixed ? view::kFixedPinsNote
                      : !Facts().loaded ? "The data is not loaded: load it on the Data Input first"
                      : Facts().looking ? "The types of the columns are being found"
                                        : nullptr;
    if (ui::SecondaryButton("Match to the data again", why == nullptr, why)) {
        std::vector<bool> wired;
        for (const view::PinRow& row : pins_view_.rows) wired.push_back(row.wired);
        Match match{cyxwiz::MatchPins(pins_.Pins(), Facts().set, wired), {}};
        match.lines = view::MatchLines(pins_.Pins(), match.change);
        match_ = std::move(match);
    }
    if (match_) RenderMatch();
    ImGui::Spacing();
    const bool sounds = std::any_of(pins_.Pins().begin(), pins_.Pins().end(), [](const cyxwiz::DataPin& pin) {
        const auto type = cyxwiz::TypesOfData::Instance().Find(pin.type);
        return type && type->preview == cyxwiz::TypeOfData::Preview::Sound;
    });
    if (sounds) Wrapped(t.text_dim, "A sound has its size after the feature node it is wired to, a Mel Spectrogram for example: its bands, "
                                    "and as many steps as the longest recording needs.");
    Wrapped(t.text_dim, "A pin that nothing reads is not prepared. A wired pin is never removed by itself: if its column is gone, Compile says so. "
                        "Which layers read the lengths of the rows is known after Compile.");
    if (change_) {
        pins_.Take(*change_);
        change_.reset();
        match_.reset();
        BuildPinsView();
    }
}

}  // namespace gui
