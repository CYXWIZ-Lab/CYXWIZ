// Draws the Cloud Browser. What it says and what each row offers comes from
// core/cloud_datasets_presentation.h, what the buttons do from cloud_browser.cpp.
#include "cloud_browser.h"

#include "../icons.h"
#include "../ui_buttons.h"
#include "../ui_fonts.h"
#include "../ui_platform.h"
#include "../ui_tokens.h"
#include "../ui_widgets.h"

#include <imgui.h>
#include <imgui_stdlib.h>

#include <algorithm>
#include <cfloat>
#include <ctime>
#include <initializer_list>
#include <utility>

namespace gui {

namespace ui = cyxwiz::ui;
namespace view = cyxwiz::cloud_datasets_view;
using network::CloudDatasetInfo;

namespace {

ImVec4 Colour(view::Tone tone) {
    const ui::Tokens& t = ui::CurrentTokens();
    switch (tone) {
        case view::Tone::Normal: return t.text;
        case view::Tone::Dim: return t.text_dim;
        case view::Tone::Good: return t.success;
        case view::Tone::Info: return t.info;
        case view::Tone::Accent: return t.accent_text;
        case view::Tone::Warning: return t.warning;
        case view::Tone::Bad: return t.error;
    }
    return t.text;
}

float SmallWidth(const char* label) { return ui::ButtonWidth(label, ui::ButtonSize::Small); }

// An item of `height` in the middle of a row that is `row` high.
void CentreInRow(float height, float row) {
    ImGui::SetCursorPosY(ImGui::GetCursorPosY() + std::max(0.0f, (row - height) * 0.5f));
}

// The room the header keeps for its sort arrow; the numbers under it end where
// its words end.
float SortArrow() { return ImGui::GetFontSize() * 0.65f + ImGui::GetStyle().FramePadding.x; }

void AlignRight(const char* text) {
    const float room = ImGui::GetContentRegionAvail().x - ImGui::CalcTextSize(text).x - SortArrow();
    if (room > 0.0f) ImGui::SetCursorPosX(ImGui::GetCursorPosX() + room);
}

void CellText(int column, const view::Cell& cell, float row, bool number = false) {
    ImGui::TableSetColumnIndex(column);
    CentreInRow(ImGui::GetTextLineHeight(), row);
    if (number) AlignRight(cell.text.c_str());
    ImGui::TextColored(Colour(cell.tone), "%s", cell.text.c_str());
    ui::Tooltip(cell.help.c_str());
}

struct TableColumn {
    const char* name;
    const char* widest;  // null: takes the room that is left
    bool number = false;
};

// A table without lines whose last column holds a row's buttons. In a narrow
// window it scrolls sideways, so nothing is cut off.
bool BeginRows(const char* id, std::initializer_list<TableColumn> columns, float buttons, bool sortable) {
    const float padding = ImGui::GetStyle().CellPadding.x * 2.0f;
    const float name_width = ImGui::GetFontSize() * 14.0f;
    std::vector<float> widths;
    float needed = buttons + padding + ImGui::GetStyle().ScrollbarSize;
    for (const TableColumn& column : columns) {
        const float text = column.widest ? std::max(ImGui::CalcTextSize(column.widest).x,
                                                    ImGui::CalcTextSize(column.name).x + SortArrow())
                                         : name_width;
        widths.push_back(text + (column.number ? SortArrow() : 0.0f));
        needed += widths.back() + padding;
    }
    const ImGuiTableFlags flags = ImGuiTableFlags_RowBg | ImGuiTableFlags_Resizable | ImGuiTableFlags_ScrollX |
                                  ImGuiTableFlags_ScrollY | ImGuiTableFlags_NoBordersInBody |
                                  (sortable ? ImGuiTableFlags_Sortable | ImGuiTableFlags_SortTristate : 0);
    const float room = ImGui::GetContentRegionAvail().x;
    // The columns stay resizable; the lines ImGui marks that with do not show.
    for (const ImGuiCol line : {ImGuiCol_TableBorderStrong, ImGuiCol_TableBorderLight})
        ImGui::PushStyleColor(line, ui::WithAlpha(ui::CurrentTokens().text, 0.0f));
    const bool open = ImGui::BeginTable(id, static_cast<int>(columns.size()) + 1, flags, ImVec2(0.0f, 0.0f),
                                        needed > room ? needed : 0.0f);
    ImGui::PopStyleColor(2);
    if (!open) return false;
    ImGui::TableSetupScrollFreeze(0, 1);
    size_t at = 0;
    for (const TableColumn& column : columns) {
        ImGui::TableSetupColumn(column.name,
                                column.widest ? ImGuiTableColumnFlags_WidthFixed : ImGuiTableColumnFlags_WidthStretch,
                                column.widest ? widths[at] : 0.0f);
        ++at;
    }
    ImGui::TableSetupColumn("##buttons",
                            ImGuiTableColumnFlags_WidthFixed | ImGuiTableColumnFlags_NoSort | ImGuiTableColumnFlags_NoResize,
                            buttons);
    ImGui::TableNextRow(ImGuiTableRowFlags_Headers);
    int index = 0;
    for (const TableColumn& column : columns) {
        ImGui::TableSetColumnIndex(index++);
        if (column.number) AlignRight(column.name);
        ImGui::TableHeader(column.name);
    }
    ImGui::TableSetColumnIndex(index);
    ImGui::TableHeader("##buttons");
    return true;
}

// `text` in one line of the cell; all of it on hover when it does not fit.
void OneLine(const std::string& text, const ImVec4& colour, float width = 0.0f) {
    if (width <= 0.0f) width = ImGui::GetContentRegionAvail().x;
    std::string shown = text;
    if (ImGui::CalcTextSize(text.c_str()).x > width) {
        const char* rest = text.c_str();
        ImGui::GetFont()->CalcTextSizeA(ImGui::GetFontSize(), std::max(1.0f, width - ImGui::CalcTextSize("...").x), 0.0f,
                                        text.c_str(), nullptr, &rest);
        shown = text.substr(0, static_cast<size_t>(rest - text.c_str())) + "...";
    }
    ImGui::TextColored(colour, "%s", shown.c_str());
    if (shown != text) ui::Tooltip(text.c_str());
}

// One answer to "Who can see it?": the whole row is the button.
bool Answer(const char* title, const std::string& hint, bool chosen) {
    const ui::Tokens& t = ui::CurrentTokens();
    const float line = ImGui::GetTextLineHeightWithSpacing();
    const float left = 38.0f;
    const float width = ImGui::GetContentRegionAvail().x;
    const float wrap = std::max(60.0f, width - left - t.space_md);
    const float height = line + ImGui::CalcTextSize(hint.c_str(), nullptr, false, wrap).y + t.space_md * 2.0f;
    const ImVec2 at = ImGui::GetCursorScreenPos();
    const bool clicked = ImGui::InvisibleButton(title, ImVec2(width, height), ImGuiButtonFlags_EnableNav);
    const bool hovered = ImGui::IsItemHovered();
    ImDrawList* draw = ImGui::GetWindowDrawList();
    const ImVec2 end(at.x + width, at.y + height);
    if (chosen) draw->AddRectFilled(at, end, ImGui::GetColorU32(ui::WithAlpha(t.accent, 0.18f)), t.rounding_field);
    else if (hovered) draw->AddRectFilled(at, end, ImGui::GetColorU32(t.hover), t.rounding_field);
    const ImVec2 dot(at.x + 19.0f, at.y + t.space_md + ImGui::GetTextLineHeight() * 0.5f);
    draw->AddCircleFilled(dot, 8.0f, ImGui::GetColorU32(chosen ? t.accent : ui::WithAlpha(t.text_dim, 0.45f)));
    if (chosen) draw->AddCircleFilled(dot, 3.5f, ImGui::GetColorU32(t.on_accent));
    {
        ui::FontScope medium(ui::Font::Medium);
        draw->AddText(ImVec2(at.x + left, at.y + t.space_md), ImGui::GetColorU32(t.text_bright), title);
    }
    draw->AddText(ImGui::GetFont(), ImGui::GetFontSize(), ImVec2(at.x + left, at.y + t.space_md + line),
                  ImGui::GetColorU32(t.text_dim), hint.c_str(), nullptr, wrap);
    if (hovered) ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
    return clicked;
}

// A check box whose text wraps; the text ticks it too.
void WrappedCheckbox(const char* id, const char* text, bool* on) {
    ImGui::Checkbox(id, on);
    ImGui::SameLine();
    ImGui::AlignTextToFramePadding();
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextUnformatted(text);
    ImGui::PopTextWrapPos();
    if (ImGui::IsItemClicked()) *on = !*on;
}

void Facts(const char* id, const std::vector<view::Fact>& facts) {
    std::vector<ui::KeyValue> rows;
    for (const auto& fact : facts) rows.push_back({fact.key, fact.value});
    ui::FactsTable(id, rows);
}

ui::DialogOptions DialogSize(float width, float height) {
    ui::DialogOptions options;
    options.size = ImVec2(width, height);
    return options;
}

// The dialog's title bar is one line: a long name gives way in its middle.
std::string DialogTitle(const std::string& title, const char* id) { return ui::FitInMiddle(title, 420.0f) + id; }

constexpr const char* kStillAnswering = "CyxCloud is still answering.";

} // namespace

void CloudBrowserPanel::Render() {
    Update();
    if (!visible_) return;

    ImGui::SetNextWindowSize(ImVec2(1000, 560), ImGuiCond_FirstUseEver);
    if (ImGui::Begin(ICON_FA_CLOUD " Cloud Browser###CloudBrowser", &visible_)) {
        focused_ = ImGui::IsWindowFocused();

        const view::Cell storage = account_.signed_in ? view::StorageCell(storage_)
                                                      : view::Cell{"Not signed in", {}, view::Tone::Dim};
        {
            ui::FontScope heading(ui::Font::Heading);
            ImGui::TextColored(ui::CurrentTokens().text_bright, "Cloud datasets");
        }
        if (!storage.text.empty()) {
            const float heading_height = ImGui::GetItemRectSize().y;
            ImGui::SameLine(0.0f, ui::CurrentTokens().space_lg);
            ImGui::SetCursorPosY(ImGui::GetCursorPosY() + (heading_height - ImGui::GetTextLineHeight()) * 0.75f);
            ImGui::TextColored(Colour(storage.tone), "%s", storage.text.c_str());
            ui::Tooltip(storage.help.c_str());
        }

        if (std::exchange(rows_changed_, false)) {
            filter_.text = search_;
            mine_rows_ = view::Pick(mine_, filter_);
            public_rows_ = view::PickPublic(public_, public_answered_ == typed_ ? std::string() : typed_);
            public_details_ = std::any_of(public_rows_.begin(), public_rows_.end(), [this](size_t i) {
                const view::PublicRow row = view::MakePublicRow(public_[i], account_.username, false);
                return !row.facts.empty() || !row.links.empty();
            });
        }
        if (ImGui::BeginTabBar("##CloudBrowserTabs", ImGuiTabBarFlags_DrawSelectedOverline)) {
            for (const bool is_public : {false, true}) {
                if (!ImGui::BeginTabItem(is_public ? "Public Datasets" : "My Datasets")) continue;
                if (public_tab_ != is_public) Say({});
                public_tab_ = is_public;
                if (account_.signed_in && connected_) DrawToolbar(is_public);
                ImGui::Spacing();
                const std::string cut = is_public ? view::CutPublicText(public_.size(), public_answered_)
                                                  : view::CutListText(mine_.size(), mine_left_out_);
                if (!cut.empty()) ui::NoticeLine(cut, ui::CurrentTokens().warning);
                if (const auto message = view::InsteadOfRows(StateOf(is_public))) DrawInstead(*message);
                else if (is_public) DrawPublic();
                else DrawMine();
                ImGui::EndTabItem();
            }
            ImGui::EndTabBar();
        }
        DrawDialog();
    }
    ImGui::End();
}

void CloudBrowserPanel::DrawToolbar(bool is_public) {
    const ui::Tokens& t = ui::CurrentTokens();
    ImGui::Spacing();
    ui::FlowRow row;
    row.Next(ui::ButtonWidth("Refresh", ui::ButtonSize::Regular));
    if (ui::SecondaryButton("Refresh", running_ == 0, kStillAnswering, ui::ButtonSize::Regular)) {
        Say({});
        RefreshMine();
        RefreshPublic();
    }
    if (!is_public) {
        row.Next(ui::ButtonWidth("Upload", ui::ButtonSize::Regular));
        ui::PrimaryButton("Upload", false, "The Engine cannot upload yet. Use the command: cyxcloud dataset put");
    }
    // The fields as high as the buttons beside them.
    ImGui::PushStyleVar(ImGuiStyleVar_FramePadding,
                        ImVec2(ImGui::GetStyle().FramePadding.x,
                               (ui::ButtonHeight(ui::ButtonSize::Regular) - ImGui::GetTextLineHeight()) * 0.5f));
    row.Next(220.0f);
    rows_changed_ |= ui::SearchField("##search", search_, sizeof(search_), "Search datasets...", 220.0f,
                                     ImGuiInputTextFlags_EscapeClearsAll);
    if (!is_public) {
        const float width = ImGui::CalcTextSize("Any trust level").x + ImGui::GetFrameHeight() +
                            ImGui::GetStyle().FramePadding.x * 2.0f;
        row.Next(width);
        ImGui::SetNextItemWidth(width);
        const std::string chosen = filter_.trust ? view::TrustCell(*filter_.trust).text : "Any trust level";
        const bool open = ImGui::BeginCombo("##trust", chosen.c_str());
        if (!open) ui::Tooltip("Show only datasets with this trust level.");
        if (open) {
            if (ImGui::Selectable("Any trust level", !filter_.trust)) {
                filter_.trust.reset();
                rows_changed_ = true;
            }
            for (const auto level : {network::TrustLevel::Self, network::TrustLevel::Signed, network::TrustLevel::Verified,
                                     network::TrustLevel::Attested, network::TrustLevel::Untrusted}) {
                const view::Cell cell = view::TrustCell(level);
                if (ImGui::Selectable(cell.text.c_str(), filter_.trust == level)) {
                    filter_.trust = level;
                    rows_changed_ = true;
                }
                ui::Tooltip(cell.help.c_str());
            }
            ImGui::EndCombo();
        }
        row.Next(ImGui::GetFrameHeight() + ImGui::GetStyle().ItemInnerSpacing.x + ImGui::CalcTextSize("Show shared").x);
        rows_changed_ |= ImGui::Checkbox("Show shared", &filter_.shared);
        ui::Tooltip("Also list what other people share with you.");
    }
    ImGui::PopStyleVar();

    const std::string text = !notice_.empty() ? notice_ : running_ > 0 ? "Asking CyxCloud..." : "";
    if (text.empty()) return;
    ui::SameLineRight(ImGui::CalcTextSize(text.c_str()).x);
    ImGui::PushStyleColor(ImGuiCol_Text, notice_.empty() ? t.text_dim : notice_bad_ ? t.error : t.accent_text);
    ImGui::TextWrapped("%s", text.c_str());
    ImGui::PopStyleColor();
}

void CloudBrowserPanel::DrawInstead(const view::Message& message) {
    ui::EmptyState("", message.title.c_str(), message.hint.c_str());
    if (!message.offer_sign_in && !message.offer_retry) return;
    const char* label = message.offer_sign_in ? "Sign in" : "Try again";
    ImGui::Spacing();
    ImGui::SetCursorPosX(std::max(0.0f, (ImGui::GetWindowContentRegionMax().x -
                                         ui::ButtonWidth(label, ui::ButtonSize::Regular)) * 0.5f));
    if (message.offer_sign_in) {
        if (ui::PrimaryButton(label) && on_sign_in_) on_sign_in_();
    } else if (ui::SecondaryButton(label, running_ == 0, kStillAnswering, ui::ButtonSize::Regular)) {
        connect_failed_ = false;  // connects again in the next frame
        if (connected_) {
            RefreshMine();
            RefreshPublic();
        }
    }
}

void CloudBrowserPanel::DrawMine() {
    const float gap = ImGui::GetStyle().ItemSpacing.x;
    if (!BeginRows("##mine",
                   {{"Name", nullptr},
                    {"Who can see it", "Everyone, undo for 24 hours"},
                    {"Trust", "Unknown source"},
                    {"Size", "999 MB", true},
                    {"Files", "999,999", true},
                    {"Created", "28 Mar 2026"}},
                   SmallWidth("Use") + gap + SmallWidth("Actions"), true))
        return;
    if (ImGuiTableSortSpecs* sort = ImGui::TableGetSortSpecs(); sort && sort->SpecsDirty) {
        filter_.sort.reset();
        if (sort->SpecsCount > 0) {
            filter_.sort = static_cast<view::Column>(sort->Specs[0].ColumnIndex);
            filter_.ascending = sort->Specs[0].SortDirection != ImGuiSortDirection_Descending;
        }
        sort->SpecsDirty = false;
        rows_changed_ = true;
    }
    const int64_t now = std::time(nullptr);
    const float height = ui::ButtonHeight(ui::ButtonSize::Small);
    ImGuiListClipper clipper;
    clipper.Begin(static_cast<int>(mine_rows_.size()));
    while (clipper.Step()) {
        for (int i = clipper.DisplayStart; i < clipper.DisplayEnd; ++i) {
            const CloudDatasetInfo& dataset = mine_[mine_rows_[static_cast<size_t>(i)]];
            const view::Row row = view::MakeRow(dataset, now);
            ImGui::TableNextRow();
            ImGui::PushID(row.id.c_str());

            ImGui::TableSetColumnIndex(0);
            const ImVec2 at = ImGui::GetCursorPos();
            if (ImGui::Selectable("##row", selected_id_ == row.id,
                                  ImGuiSelectableFlags_SpanAllColumns | ImGuiSelectableFlags_AllowOverlap |
                                      ImGuiSelectableFlags_AllowDoubleClick,
                                  ImVec2(0.0f, height))) {
                selected_id_ = row.id;
                if (ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) UseForTraining(row.id, row.name);
            }
            ImGui::OpenPopupOnItemClick("##menu", ImGuiPopupFlags_MouseButtonRight);
            ImGui::SetCursorPos(at);
            CentreInRow(ImGui::GetTextLineHeight(), height);
            {
                ui::FontScope medium(ui::Font::Medium);
                OneLine(row.name, ui::CurrentTokens().text);
            }
            ui::Tooltip(row.about.c_str());
            CellText(1, row.who, height);
            CellText(2, row.trust, height);
            CellText(3, {row.size, {}}, height, true);
            CellText(4, {row.files, {}}, height, true);
            CellText(5, {row.created, {}}, height);

            ImGui::TableSetColumnIndex(6);
            if (ui::SecondaryButton("Use")) UseForTraining(row.id, row.name);
            ui::Tooltip("Adds a Data Input for this dataset to the graph. A server node trains from it.");
            ImGui::SameLine();
            if (ui::SecondaryButton("Actions")) {
                selected_id_ = row.id;
                ImGui::OpenPopup("##menu");
            }
            DrawRowMenu(dataset, row);
            ImGui::PopID();
        }
    }
    ImGui::EndTable();
}

void CloudBrowserPanel::DrawRowMenu(const CloudDatasetInfo& dataset, const view::Row& row) {
    if (!ImGui::BeginPopup("##menu")) return;
    const ui::Tokens& t = ui::CurrentTokens();
    ImGui::TextColored(t.text_dim, "%s", ui::FitInMiddle(row.name, 260.0f).c_str());
    ImGui::Spacing();
    if (ImGui::MenuItem("Use for training")) UseForTraining(row.id, row.name);
    if (ImGui::MenuItem("View details")) ShowDetails(dataset);
    if (ImGui::MenuItem("Verify integrity")) Verify(dataset);
    ui::Tooltip("Compares the file list and every file with what CyxCloud recorded at the upload. The data itself is "
                "checked each time it is read.");
    {
        ui::FontScope medium(ui::Font::Medium);
        if (row.can_change_who && ImGui::MenuItem("Who can see it...")) AskWhoCanSee(dataset);
        if (row.can_make_private && ImGui::MenuItem("Make private again")) MakePrivateAgain(dataset);
    }
    if (row.can_remove) {
        ImGui::PushStyleColor(ImGuiCol_Text, t.error);
        if (ImGui::MenuItem(row.remove_label.c_str())) AskRemove(dataset);
        ImGui::PopStyleColor();
    }
    ImGui::EndPopup();
}

void CloudBrowserPanel::DrawPublic() {
    const ui::Tokens& t = ui::CurrentTokens();
    const float gap = ImGui::GetStyle().ItemSpacing.x;
    if (!BeginRows("##public",
                   {{"Name", nullptr},
                    {"Version", "Version"},
                    {"License", "CC BY-NC 4.0"},
                    {"Shared by", "a-longer-username"},
                    {"Size", "999 MB", true}},
                   SmallWidth("Use for training") + gap + SmallWidth("Reported") +
                       (public_details_ ? SmallWidth("Details") + gap : 0.0f),
                   false))
        return;
    // Every row is two lines high, also without a description: the clipper needs one height.
    const float button = ui::ButtonHeight(ui::ButtonSize::Small);
    const float two_lines = ImGui::GetTextLineHeightWithSpacing() + ImGui::GetTextLineHeight();
    const float inside = std::max(button, two_lines);
    const float height = inside + ImGui::GetStyle().CellPadding.y * 2.0f;
    ImGuiListClipper clipper;
    clipper.Begin(static_cast<int>(public_rows_.size()), height);
    while (clipper.Step()) {
        for (int i = clipper.DisplayStart; i < clipper.DisplayEnd; ++i) {
            const network::PublicDatasetInfo& dataset = public_[public_rows_[static_cast<size_t>(i)]];
            const view::PublicRow row =
                view::MakePublicRow(dataset, account_.username, own_ids_.count(dataset.id) > 0);
            ImGui::TableNextRow(ImGuiTableRowFlags_None, height);
            ImGui::PushID(row.id.c_str());

            ImGui::TableSetColumnIndex(0);
            CentreInRow(row.about.empty() ? ImGui::GetTextLineHeight() : two_lines, inside);
            {
                ui::FontScope medium(ui::Font::Medium);
                OneLine(row.name, t.text);
            }
            if (!row.about.empty()) OneLine(row.about, t.text_dim);
            CellText(1, {row.version, {}}, inside);
            CellText(2, {row.license, {}}, inside);
            CellText(3, row.by, inside);
            CellText(4, row.size, inside, true);

            ImGui::TableSetColumnIndex(5);
            CentreInRow(button, inside);
            if (ui::SecondaryButton(row.use_label.c_str(), row.usable, row.use_help.c_str()))
                UseForTraining(dataset.cached_dataset_id, row.name);
            if (row.usable) ui::Tooltip(row.use_help.c_str());
            if (!row.facts.empty() || !row.links.empty()) {
                ImGui::SameLine();
                if (ui::SecondaryButton("Details")) ImGui::OpenPopup("##details");
                if (ImGui::BeginPopup("##details")) {
                    ImGui::TextColored(t.text_dim, "%s", ui::FitInMiddle(row.name, 320.0f).c_str());
                    ImGui::Spacing();
                    Facts("##facts", row.facts);
                    for (const view::Link& link : row.links) {
                        if (ui::LinkButton(link.label.c_str())) ui::OpenUrl(link.url.c_str());
                        ui::Tooltip(link.url.c_str());
                    }
                    ImGui::EndPopup();
                }
            }
            if (row.can_report) {
                ImGui::SameLine();
                const bool reported = reported_.count(row.id) > 0;
                if (ui::LinkButton(reported ? "Reported" : "Report", !reported)) Report(row.id, row.name);
                ui::Tooltip(reported ? "CYXWIZ will look at it."
                                     : "Tell CYXWIZ that this data should not be public.");
            }
            ImGui::PopID();
        }
    }
    ImGui::EndTable();
}

// ---- Dialogs

void CloudBrowserPanel::DrawDialog() {
    switch (dialog_.kind) {
        case DialogKind::None: return;
        case DialogKind::Details: return DrawDetails();
        case DialogKind::Verify: return DrawVerify();
        case DialogKind::Access: return DrawAccess();
        case DialogKind::Removal: return DrawRemoval();
    }
}

void CloudBrowserPanel::DrawRemoval() {
    const std::string title = DialogTitle(dialog_.removal.title, "###cloud_removal");
    if (std::exchange(dialog_.ask, false)) ImGui::OpenPopup(title.c_str());
    if (dialog_.close) {  // the account changed, or its own button has closed it
        if (ImGui::BeginPopupModal(title.c_str())) {
            ImGui::CloseCurrentPopup();
            ImGui::EndPopup();
        }
        return DialogClosed();
    }
    switch (ui::ConfirmDialog(title.c_str(), dialog_.removal.text.c_str(), dialog_.removal.button.c_str(), true)) {
        case ui::DialogResult::Primary: return Remove();
        case ui::DialogResult::Secondary: return DialogClosed();
        default: return;
    }
}

void CloudBrowserPanel::DrawDetails() {
    const ui::Tokens& t = ui::CurrentTokens();
    const std::string title = DialogTitle(dialog_.dataset.name, "###cloud_details");
    if (std::exchange(dialog_.ask, false)) ImGui::OpenPopup(title.c_str());
    if (!ui::BeginDialog(title.c_str(), DialogSize(560.0f, 480.0f))) {
        if (!ImGui::IsPopupOpen(title.c_str())) DialogClosed();
        return;
    }
    if (dialog_.close) ImGui::CloseCurrentPopup();
    Facts("##facts", view::DetailFacts(dialog_.dataset, std::time(nullptr)));
    ImGui::Spacing();
    if (dialog_.busy) {
        ImGui::TextColored(t.text_dim, "Loading the files...");
    } else if (!dialog_.error.empty()) {
        ui::NoticeLine(dialog_.error, t.error);
    } else {
        ui::BeginInsetList("##files", std::max(120.0f, ImGui::GetContentRegionAvail().y));
        ImGuiListClipper clipper;
        clipper.Begin(static_cast<int>(dialog_.files.size()));
        while (clipper.Step()) {
            for (int i = clipper.DisplayStart; i < clipper.DisplayEnd; ++i) {
                const network::CloudFileInfo& file = dialog_.files[static_cast<size_t>(i)];
                const std::string size = view::SizeText(file.size_bytes);
                const float size_width = ImGui::CalcTextSize(size.c_str()).x;
                const std::string path =
                    ui::FitInMiddle(file.path, ImGui::GetContentRegionAvail().x - size_width - t.space_lg);
                ImGui::TextUnformatted(path.c_str());
                if (path != file.path) ui::Tooltip(file.path.c_str());
                ImGui::SameLine(ImGui::GetWindowContentRegionMax().x - size_width);
                ImGui::TextColored(t.text_dim, "%s", size.c_str());
            }
        }
        ui::EndInsetList();
    }
    const ui::DialogResult answer = ui::EndDialog("Use for training", "Close");
    if (!dialog_.close && answer == ui::DialogResult::None) return;
    const std::string id = dialog_.dataset.id, name = dialog_.dataset.name;
    DialogClosed();
    if (answer == ui::DialogResult::Primary) UseForTraining(id, name);
}

void CloudBrowserPanel::DrawVerify() {
    const ui::Tokens& t = ui::CurrentTokens();
    const std::string title = DialogTitle("Verify " + dialog_.dataset.name, "###cloud_verify");
    if (std::exchange(dialog_.ask, false)) ImGui::OpenPopup(title.c_str());
    if (!ui::BeginDialog(title.c_str(), DialogSize(500.0f, 320.0f))) {
        if (!ImGui::IsPopupOpen(title.c_str())) DialogClosed();
        return;
    }
    if (dialog_.close) ImGui::CloseCurrentPopup();
    if (dialog_.verified) {
        ui::NoticeLine(dialog_.verified->headline, dialog_.verified->passed ? t.success : t.error);
        ImGui::Spacing();
        Facts("##facts", dialog_.verified->facts);
    } else if (!dialog_.error.empty()) {
        ui::NoticeLine(dialog_.error, t.error);
    } else {
        ImGui::TextWrapped("CyxCloud compares every file with its record. Closing this window stops the check.");
    }
    const ui::DialogResult answer = ui::EndDialog(dialog_.busy ? "Stop" : "Close", nullptr);
    if (dialog_.close || answer != ui::DialogResult::None) DialogClosed();
}

void CloudBrowserPanel::DrawAccess() {
    const ui::Tokens& t = ui::CurrentTokens();
    const view::AccessView access =
        view::MakeAccess(dialog_.dataset, dialog_.form, dialog_.shares.size(), account_.email);
    const std::string title = DialogTitle(access.title, "###cloud_access");
    if (std::exchange(dialog_.ask, false)) ImGui::OpenPopup(title.c_str());
    if (!ui::BeginDialog(title.c_str(), DialogSize(520.0f, 540.0f))) {
        if (!ImGui::IsPopupOpen(title.c_str())) DialogClosed();
        return;
    }
    if (dialog_.close) ImGui::CloseCurrentPopup();
    view::AccessForm& form = dialog_.form;
    if (Answer("Only me", access.only_me_hint, form.who == view::Who::OnlyMe)) form.who = view::Who::OnlyMe;
    if (Answer("One person I choose", access.one_person_hint, form.who == view::Who::OnePerson))
        form.who = view::Who::OnePerson;
    if (Answer("Everyone with an account", access.everyone_hint, form.who == view::Who::Everyone))
        form.who = view::Who::Everyone;
    ImGui::Spacing();
    if (form.who == view::Who::OnePerson) DrawAccessPerson();
    if (form.who == view::Who::Everyone) DrawAccessEveryone();
    if (!dialog_.error.empty()) {
        ImGui::Spacing();
        ui::NoticeLine(dialog_.error, t.error);
    }
    const std::string reason = dialog_.busy ? kStillAnswering : access.blocked_reason;
    const ui::DialogResult answer =
        ui::EndDialog(access.save_label.c_str(), "Cancel", access.can_save && !dialog_.busy, reason.c_str(), false, false);
    if (dialog_.close || answer == ui::DialogResult::Secondary) DialogClosed();
    else if (answer == ui::DialogResult::Primary) SaveWhoCanSee();
}

void CloudBrowserPanel::DrawAccessPerson() {
    const ui::Tokens& t = ui::CurrentTokens();
    view::AccessForm& form = dialog_.form;
    ui::FieldLabel("Their account email");
    ImGui::SetNextItemWidth(-FLT_MIN);
    ImGui::InputTextWithHint("##email", "name@example.com", &form.email);
    ImGui::Checkbox("Download it", &form.download);
    ui::Tooltip("They can save the files to their own computer.");
    ImGui::SameLine(0.0f, t.space_lg);
    ImGui::Checkbox("Train on it", &form.train);
    ui::Tooltip("Their training jobs can read the data.");

    if (dialog_.shares.empty()) return;
    ImGui::Spacing();
    ui::FieldLabel("Shared with now");
    const float stop = SmallWidth("Stop sharing");
    std::optional<network::DatasetShare> stopped;
    for (const network::DatasetShare& share : dialog_.shares) {
        const view::ShareRow row = view::MakeShareRow(share);
        ImGui::PushID(row.id.c_str());
        ImGui::BeginGroup();
        OneLine(row.who, t.text, ImGui::GetContentRegionAvail().x - stop - t.space_lg);
        ImGui::TextColored(t.text_dim, "%s", row.what.c_str());
        ImGui::EndGroup();
        ui::SameLineRight(stop);
        if (ui::SecondaryButton("Stop sharing", !dialog_.busy, kStillAnswering)) stopped = share;
        ImGui::PopID();
    }
    if (stopped) StopSharing(*stopped);
}

void CloudBrowserPanel::DrawAccessEveryone() {
    const ui::Tokens& t = ui::CurrentTokens();
    view::AccessForm& form = dialog_.form;
    ui::FieldLabel("What is it?");
    const ImVec2 at = ImGui::GetCursorScreenPos();
    const ImVec2 padding = ImGui::GetStyle().FramePadding;
    ImGui::InputTextMultiline("##about", &form.about,
                              ImVec2(-FLT_MIN, ImGui::GetTextLineHeight() * 3.0f + padding.y * 2.0f));
    if (form.about.empty() && !ImGui::IsItemActive())
        ImGui::GetWindowDrawList()->AddText(ImVec2(at.x + padding.x, at.y + padding.y), ImGui::GetColorU32(t.text_faint),
                                            "One or two sentences for other people");
    ui::FieldLabel("License");
    ImGui::SetNextItemWidth(-FLT_MIN);
    if (ImGui::BeginCombo("##license", form.license.empty() ? "Choose one" : form.license.c_str())) {
        for (const char* license : view::Licenses())
            if (ImGui::Selectable(license, form.license == license)) form.license = license;
        ImGui::EndCombo();
    }
    ui::Tooltip("What other people may do with your data.");
    ImGui::Spacing();
    WrappedCheckbox("##rights", "I have the right to share this data, and it holds no private details about people.",
                    &form.rights);
}

} // namespace gui
