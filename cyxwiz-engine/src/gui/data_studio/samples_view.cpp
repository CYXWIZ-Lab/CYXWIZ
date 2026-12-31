#include "samples_view.h"

#include "leave_out_action.h"
#include "../icons.h"
#include "../ui_buttons.h"
#include "../ui_platform.h"
#include "../ui_tokens.h"
#include "../ui_widgets.h"
#include "../../core/data_registry.h"

#include <imgui_internal.h>  // SetKeyOwner

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <utility>

namespace cyxwiz {

namespace {

constexpr int kMinTile = 64, kMaxTile = 256, kTileStep = 16;
constexpr float kDetailWidth = 300.0f;
constexpr size_t kMaxPerPage = 200;  // within the kinds' caches of pictures

// The next `width` px on this row when it fits before `right_edge`, else
// on the next row: nothing runs off a narrow panel.
void Flow(float width, float right_edge, float gap) {
    ImGui::SameLine(0.0f, gap);
    if (ImGui::GetCursorScreenPos().x + width > right_edge) ImGui::NewLine();
}

// "Speaker" for "speaker".
std::string Title(std::string name) {
    if (!name.empty() && name[0] >= 'a' && name[0] <= 'z') name[0] = static_cast<char>(name[0] - 'a' + 'A');
    return name;
}

float ComboWidth(const std::string& shown) {
    return std::max(72.0f, ImGui::CalcTextSize(shown.c_str()).x + ImGui::GetFrameHeight() + 2.0f * ImGui::GetStyle().FramePadding.x);
}

// "Name [shown v]"; true while its list is open (close it with EndCombo).
bool BeginChoice(const char* id, const std::string& name, const std::string& shown, float right_edge, bool first) {
    const float label = ImGui::CalcTextSize(name.c_str()).x + ImGui::GetStyle().ItemSpacing.x;
    if (!first) Flow(label + ComboWidth(shown), right_edge, 12.0f);
    ImGui::AlignTextToFramePadding();
    ImGui::TextColored(ui::CurrentTokens().text_dim, "%s", name.c_str());
    ImGui::SameLine();
    ImGui::SetNextItemWidth(ComboWidth(shown));
    ImGui::SetNextWindowSizeConstraints(ImVec2(160.0f, 0.0f), ImVec2(420.0f, 420.0f));
    return ImGui::BeginCombo(id, shown.c_str());
}

}  // namespace

void RenderIndexWaiting(const char* many, const ImageIndexStatus& status, const std::function<void()>& build,
                        const std::function<void()>& stop) {
    const ui::Tokens& t = ui::CurrentTokens();
    using State = ImageIndexStatus::State;
    if (status.state == State::Building) {
        ImGui::TextColored(t.running, ICON_FA_SPINNER " Indexing %s: %zu of %zu read", many, status.done, status.total);
        ui::ProgressLine(status.total ? static_cast<float>(status.done) / static_cast<float>(status.total) : 0.0f, t.running,
                         std::min(420.0f, ImGui::GetContentRegionAvail().x), 4.0f);
        if (stop && ui::SecondaryButton("Stop")) stop();
        return;
    }
    if (status.state == State::Ready) return;  // the page reads it in the next frame
    ImGui::PushTextWrapPos(0.0f);
    if (status.state == State::Failed) ImGui::TextColored(t.error, "The index could not be built: %s", status.error.c_str());
    else ImGui::TextColored(t.text_dim, "The %s show once their index is built: each file is read once.", many);
    ImGui::PopTextWrapPos();
    if (ui::SecondaryButton(status.state == State::Failed ? "Build it again" : "Build the index")) build();
}

SampleKind* SamplesView::KindOf(const std::string& dataset) const {
    if (dataset.empty()) return nullptr;
    for (const auto& kind : kinds_)
        if (kind->Shows(dataset)) return kind.get();
    return nullptr;
}

void SamplesView::SetDataset(const std::string& dataset) {
    SampleKind* kind = KindOf(dataset);
    if (dataset == dataset_ && kind == kind_) return;
    Leave();
    dataset_ = dataset;
    kind_ = kind;
    input_ = {};
    with_.clear();
    view_key_.clear();
    search_[0] = '\0';
    layout_ = Layout::Grid;
    if (kind_) kind_->SetDataset(dataset_);
}

void SamplesView::ShowCheck(const std::string& check) {
    input_.picks.clear();
    input_.search.clear();
    search_[0] = '\0';
    input_.check = check;
    input_.page = 0;
    input_.selected = -1;
    with_.clear();
    if (layout_ == Layout::Viewer) layout_ = Layout::List;
}

const samples::View& SamplesView::CurrentView() {
    std::string key = std::to_string(samples_seen_) + '|' + input_.check + '|' + input_.search + '\n' + input_.sort + '|' +
                      (input_.descending ? "d" : "a");
    for (const samples::Pick& pick : input_.picks) key += '\n' + pick.category + '=' + pick.value;
    const Turned turned{input_.page, input_.per_page, input_.selected};
    if (key != view_key_) {
        view_ = samples::Build(input_);
        view_key_ = std::move(key);
    } else if (turned != turned_) {
        samples::Turn(input_, view_);
    }
    turned_ = turned;
    return view_;
}

// Picks `row` and turns to the page that shows it.
void SamplesView::Pick(const samples::View& view, long long row) {
    if (row < 0) return;
    input_.selected = row;
    with_.clear();
    const auto it = std::find(view.matches.begin(), view.matches.end(), static_cast<uint32_t>(row));
    if (it != view.matches.end())
        input_.page = static_cast<size_t>(it - view.matches.begin()) / std::max<size_t>(1, input_.per_page);
}

void SamplesView::Click(size_t row) {
    const auto clicked = static_cast<uint32_t>(row);
    if (!ImGui::GetIO().KeyCtrl || input_.selected < 0) {
        with_.clear();
    } else if (static_cast<long long>(row) == input_.selected) {
        // The one shown leaves: another of them is shown.
        if (with_.empty()) return;
        input_.selected = *with_.begin();
        with_.erase(with_.begin());
        return;
    } else if (with_.erase(clicked) > 0) {
        return;
    } else {
        with_.insert(static_cast<uint32_t>(input_.selected));
    }
    input_.selected = static_cast<long long>(row);
}

void SamplesView::Open(Layout from) {
    before_viewer_ = from;
    layout_ = Layout::Viewer;
}

void SamplesView::SetPick(const std::string& category, const std::string& value) {
    std::erase_if(input_.picks, [&](const samples::Pick& pick) { return pick.category == category; });
    if (!value.empty()) input_.picks.push_back({category, value});
    input_.page = 0;
}

// Arrow keys move the pick (Up / Down a row in the grid), Enter opens it in
// the viewer, Esc goes back, the space bar is the kind's; only while Data
// Studio has focus and no field is being typed in. The page owns those keys
// then, so keyboard navigation (on in the Engine) does not also move its focus
// or press the widget it is on: ImGui's navigation reads only keys nobody
// owns, and an owner set this frame holds for the next.
void SamplesView::HandleKeys(const samples::View& view) {
    if (!ImGui::IsWindowFocused(ImGuiFocusedFlags_RootAndChildWindows) || ImGui::GetIO().WantTextInput) return;
    if (view.matches.empty() || ImGui::IsPopupOpen("", ImGuiPopupFlags_AnyPopupId | ImGuiPopupFlags_AnyPopupLevel)) return;
    const ImGuiID owner = ImGui::GetID("##samples_keys");
    for (const ImGuiKey key : {ImGuiKey_LeftArrow, ImGuiKey_RightArrow, ImGuiKey_UpArrow, ImGuiKey_DownArrow,
                               ImGuiKey_Enter, ImGuiKey_KeypadEnter, ImGuiKey_Escape})
        ImGui::SetKeyOwner(key, owner);
    const auto pressed = [&](ImGuiKey key) { return ImGui::IsKeyPressed(key, ImGuiInputFlags_Repeat, owner); };
    if (kind_->SpaceHint() && view.selected >= 0) {
        ImGui::SetKeyOwner(ImGuiKey_Space, owner);
        if (ImGui::IsKeyPressed(ImGuiKey_Space, ImGuiInputFlags_None, owner)) kind_->PressSpace(static_cast<size_t>(view.selected));
    }
    if (layout_ == Layout::Viewer && pressed(ImGuiKey_Escape)) {
        layout_ = before_viewer_;
        return;
    }
    if (view.selected >= 0 && layout_ != Layout::Viewer && (pressed(ImGuiKey_Enter) || pressed(ImGuiKey_KeypadEnter))) {
        Open(layout_);
        return;
    }
    const long long row_step = layout_ == Layout::Grid ? std::max(1, columns_) : 1;
    long long move = 0;
    if (pressed(ImGuiKey_RightArrow)) move = 1;
    if (pressed(ImGuiKey_LeftArrow)) move = -1;
    if (layout_ != Layout::Viewer && pressed(ImGuiKey_DownArrow)) move = row_step;
    if (layout_ != Layout::Viewer && pressed(ImGuiKey_UpArrow)) move = -row_step;
    if (move == 0) return;
    const auto at = view.selected < 0 ? view.matches.end()
                                      : std::find(view.matches.begin(), view.matches.end(), static_cast<uint32_t>(view.selected));
    const long long last = static_cast<long long>(view.matches.size()) - 1;
    const long long next = at == view.matches.end() ? 0 : std::clamp((at - view.matches.begin()) + move, 0LL, last);
    Pick(view, static_cast<long long>(view.matches[static_cast<size_t>(next)]));
}

void SamplesView::RenderToolbar(const samples::View& view) {
    const ui::Tokens& t = ui::CurrentTokens();
    const ImGuiStyle& style = ImGui::GetStyle();
    static const char* kLayouts[] = {ICON_FA_LIST " List", ICON_FA_TH " Grid", ICON_FA_IMAGE " Viewer"};
    int layout = static_cast<int>(layout_);
    if (ui::SegmentedControl("##samples_layout", kLayouts, 3, &layout) && layout != static_cast<int>(layout_)) {
        if (static_cast<Layout>(layout) == Layout::Viewer) {
            before_viewer_ = layout_;
            if (view.selected < 0 && !view.matches.empty()) Pick(view, static_cast<long long>(view.matches.front()));
        }
        layout_ = static_cast<Layout>(layout);
    }
    const float right_edge = ImGui::GetCursorScreenPos().x + ImGui::GetContentRegionAvail().x;
    const char* one = input_.source->One();
    if (layout_ == Layout::Viewer) {
        const std::string first = std::string("This is the first ") + one, last = std::string("This is the last ") + one;
        ImGui::SameLine(0.0f, 16.0f);
        if (ui::SecondaryButton(ICON_FA_CHEVRON_LEFT "##viewer_previous", view.previous >= 0, first.c_str())) Pick(view, view.previous);
        ImGui::SameLine();
        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted(view.detail_title.c_str());
        ImGui::SameLine();
        ImGui::TextColored(t.text_dim, "\xC2\xB7 %s", view.position.c_str());
        ImGui::SameLine();
        if (ui::SecondaryButton(ICON_FA_CHEVRON_RIGHT "##viewer_next", view.next >= 0, last.c_str())) Pick(view, view.next);
        // Right aligned; on the next row when there is no room.
        ui::SameLineRight(kind_->ViewerControlsWidth());
        kind_->RenderViewerControls();
        return;
    }

    for (size_t c = 0; c < view.choices.size(); ++c) {
        const samples::Choice& choice = view.choices[c];
        if (choice.options.empty()) continue;  // images without a class
        ImGui::PushID(static_cast<int>(c));
        if (BeginChoice("##choice", Title(choice.category), choice.shown, right_edge, false)) {
            if (ImGui::Selectable(("All " + std::to_string(choice.options.size())).c_str(), choice.chosen < 0)) SetPick(choice.category, "");
            ImGuiListClipper clipper;
            clipper.Begin(static_cast<int>(choice.options.size()));
            while (clipper.Step()) {
                for (int i = clipper.DisplayStart; i < clipper.DisplayEnd; ++i) {
                    const auto& option = choice.options[static_cast<size_t>(i)];
                    ImGui::PushID(i);
                    if (ImGui::Selectable("##option", choice.chosen == i)) SetPick(choice.category, option.value);
                    ImGui::SameLine(0.0f, 0.0f);
                    ImGui::TextUnformatted(option.value.c_str());
                    ImGui::SameLine();
                    ImGui::TextColored(t.text_faint, "%s", option.count_text.c_str());
                    ImGui::PopID();
                }
            }
            ImGui::EndCombo();
        }
        ImGui::PopID();
    }
    const auto& orders = input_.source->Orders();
    const std::string sorted = view.order >= 0 ? orders[static_cast<size_t>(view.order)].label : "By column";
    if (BeginChoice("##sort", "Sort", sorted, right_edge, false)) {
        for (size_t i = 0; i < orders.size(); ++i) {
            if (!ImGui::Selectable(orders[i].label.c_str(), static_cast<int>(i) == view.order)) continue;
            input_.sort = orders[i].sort;
            input_.descending = orders[i].descending;
            input_.page = 0;
            sorted_by_header_ = false;
        }
        ImGui::EndCombo();
    }

    const float pager_w = ImGui::CalcTextSize(view.showing.c_str()).x + 2.0f * ui::ButtonWidth(ICON_FA_CHEVRON_LEFT, ui::ButtonSize::Small) +
                          2.0f * style.ItemSpacing.x;
    if (!ui::SameLineRight(pager_w)) Flow(pager_w, right_edge, 16.0f);
    ImGui::AlignTextToFramePadding();
    ImGui::TextColored(t.text_dim, "%s", view.showing.c_str());
    ImGui::SameLine();
    if (ui::SecondaryButton(ICON_FA_CHEVRON_LEFT "##previous", view.has_previous, "This is the first page", ui::ButtonSize::Small))
        input_.page = view.page - 1;
    ImGui::SameLine();
    if (ui::SecondaryButton(ICON_FA_CHEVRON_RIGHT "##next", view.has_next, "This is the last page", ui::ButtonSize::Small))
        input_.page = view.page + 1;
}

void SamplesView::RenderFilters(const samples::View& view) {
    const ui::Tokens& t = ui::CurrentTokens();
    const ImGuiStyle& style = ImGui::GetStyle();
    const float right_edge = ImGui::GetCursorScreenPos().x + ImGui::GetContentRegionAvail().x;
    std::string hint = "Search file";
    for (const samples::Choice& choice : view.choices)
        if (!choice.options.empty()) hint += ", " + choice.category;
    if (ui::SearchField("##samples_search", search_, sizeof(search_), hint.c_str(),
                        std::min(240.0f, ImGui::GetContentRegionAvail().x))) {
        input_.search = search_;
        input_.page = 0;
    }
    for (const samples::Chip& chip : view.chips) {
        Flow(ui::FilterChipWidth(chip.label.c_str(), chip.count_text.c_str()), right_edge, style.ItemSpacing.x);
        if (ui::FilterChip(("##check_" + chip.key).c_str(), chip.label.c_str(), chip.count_text.c_str(), chip.on)) {
            input_.check = chip.key;
            input_.page = 0;
        }
        if (!chip.tip.empty()) ui::Tooltip(chip.tip.c_str());
    }
    Flow(ImGui::CalcTextSize(view.matching_text.c_str()).x, right_edge, 12.0f);
    ImGui::AlignTextToFramePadding();
    ImGui::TextColored(t.text_dim, "%s", view.matching_text.c_str());

    if (layout_ != Layout::Grid) {
        ImGui::TextColored(t.text_faint, "Select a column name to sort by it. Double-click a row to open it in the viewer.");
        return;
    }
    const auto next = [&](float width) { Flow(width, right_edge, 12.0f); };
    ImGui::AlignTextToFramePadding();
    ImGui::TextColored(t.text_dim, "Tile");
    ImGui::SameLine();
    ui::NumberField("##tile_size", &tile_, kMinTile, kMaxTile, kTileStep, 52.0f, "Tile size in pixels");
    kind_->RenderTileOptions(next);
    const bool grouped = !view.choices.empty() && !view.choices.front().options.empty();
    const std::string tag = grouped ? Title(view.choices.front().category) : std::string();
    next(ImGui::CalcTextSize("Show").x + style.ItemSpacing.x + ui::FilterChipWidth("Name", ""));
    ImGui::AlignTextToFramePadding();
    ImGui::TextColored(t.text_dim, "Show");
    const std::pair<const char*, bool*> toggles[] = {
        {tag.c_str(), &show_tag_}, {"Name", &show_name_}, {"Size", &show_size_}, {"Flags", &show_flags_}};
    for (size_t i = 0; i < std::size(toggles); ++i) {
        const auto& [label, on] = toggles[i];
        if (!*label) continue;  // a set without categories has no tag to show
        Flow(ui::FilterChipWidth(label, ""), right_edge, style.ItemSpacing.x);
        if (ui::FilterChip(("##show_" + std::to_string(i)).c_str(), label, "", *on)) *on = !*on;
    }
}

void SamplesView::RenderGrid(const samples::View& view, float width, float height) {
    ImGui::BeginChild("##samples_grid", ImVec2(width, height), ImGuiChildFlags_None);
    const float gap = ImGui::GetStyle().ItemSpacing.x;
    const float step = static_cast<float>(tile_) + gap;
    const float avail = ImGui::GetContentRegionAvail().x;
    columns_ = std::max(1, static_cast<int>((avail + gap) / step));
    // The tiles stretch to fill the row exactly.
    // At least a pixel: a zero-size button asserts in a very narrow panel.
    const float across = std::max(1.0f, std::floor((avail - gap * static_cast<float>(columns_ - 1)) / static_cast<float>(columns_)));
    const ImVec2 size(across, std::max(1.0f, std::floor(kind_->TileHeight(across))));
    for (size_t k = 0; k < view.shown.size(); ++k) {
        const size_t row = view.shown[k];
        if (k % static_cast<size_t>(columns_) != 0) ImGui::SameLine();
        // Room only for a tile out of sight: its picture is not asked for.
        if (!ImGui::IsRectVisible(size)) {
            ImGui::Dummy(size);
            continue;
        }
        ImGui::PushID(static_cast<int>(row));
        SampleTileText text;
        text.tag = show_tag_ ? &view.tags[k] : nullptr;
        text.name = show_name_ ? &view.files[k] : nullptr;
        text.size = show_size_ ? &view.sizes[k] : nullptr;
        text.flag = show_flags_ ? &view.flags[k] : nullptr;
        bool opened = false;
        const bool clicked = kind_->Tile(row, size, text, Picked(view, row), &opened);
        if (clicked || opened) Click(row);
        if (opened) Open(Layout::Grid);
        ImGui::PopID();
    }
    if (view.shown.empty()) ImGui::TextColored(ui::CurrentTokens().text_dim, "%s", view.showing.c_str());
    if (view.selected >= 0) {
        ImGui::Spacing();
        kind_->RenderUnderGrid(static_cast<size_t>(view.selected));
    }
    ImGui::EndChild();
}

void SamplesView::RenderList(const samples::View& view, float width, float height) {
    const ui::Tokens& t = ui::CurrentTokens();
    const samples::Source& source = *input_.source;
    const auto& categories = source.Categories();
    const auto& columns = source.Columns();
    const ImVec2 picture = kind_->ListPictureSize();
    const ImGuiTableFlags flags = ImGuiTableFlags_Sortable | ImGuiTableFlags_SortTristate | ImGuiTableFlags_RowBg |
                                  ImGuiTableFlags_ScrollY | ImGuiTableFlags_SizingStretchProp | ImGuiTableFlags_Resizable;
    // Its columns' widths are kept by name: another number of columns is another table.
    const int count = static_cast<int>(2 + categories.size() + columns.size());
    const std::string id = "##samples_list_" + std::string(source.Many()) + std::to_string(count);
    if (!ImGui::BeginTable(id.c_str(), count, flags, ImVec2(width, height))) return;
    ImGui::TableSetupScrollFreeze(0, 1);
    ImGui::TableSetupColumn("##picture", ImGuiTableColumnFlags_WidthFixed | ImGuiTableColumnFlags_NoSort, picture.x);
    ImGui::TableSetupColumn("file", ImGuiTableColumnFlags_WidthStretch, 2.0f);
    for (const samples::Category& category : categories)
        ImGui::TableSetupColumn(category.name.c_str(), ImGuiTableColumnFlags_WidthStretch, 0.7f);
    for (const samples::Column& column : columns)
        ImGui::TableSetupColumn(column.label.c_str(),
                                ImGuiTableColumnFlags_WidthStretch | (column.sortable ? 0 : ImGuiTableColumnFlags_NoSort) |
                                    (column.largest_first ? ImGuiTableColumnFlags_PreferSortDescending : 0),
                                column.weight);
    ImGui::TableHeadersRow();
    ImGuiTableSortSpecs* specs = ImGui::TableGetSortSpecs();
    // A table shown for the first time has no order of its own: the toolbar's stays.
    if (specs && specs->SpecsDirty && specs->SpecsCount == 0 && !sorted_by_header_) specs->SpecsDirty = false;
    if (specs && specs->SpecsDirty) {
        sorted_by_header_ = specs->SpecsCount > 0;
        const auto at = specs->SpecsCount == 0 ? 0 : static_cast<size_t>(specs->Specs[0].ColumnIndex);
        input_.sort = at == 0                       ? std::string()
                      : at == 1                     ? "file"
                      : at < 2 + categories.size() ? "category:" + categories[at - 2].name
                                                    : columns[at - 2 - categories.size()].key;
        input_.descending = at != 0 && specs->Specs[0].SortDirection == ImGuiSortDirection_Descending;
        input_.page = 0;
        specs->SpecsDirty = false;
    }
    ImGuiListClipper clipper;
    clipper.Begin(static_cast<int>(view.shown.size()));
    while (clipper.Step()) {
        for (int k = clipper.DisplayStart; k < clipper.DisplayEnd; ++k) {
            const auto at = static_cast<size_t>(k);
            const size_t row = view.shown[at];
            ImGui::PushID(static_cast<int>(row));
            ImGui::TableNextRow(ImGuiTableRowFlags_None, picture.y + 4.0f);
            ImGui::TableNextColumn();
            if (ImGui::Selectable("##row", Picked(view, row),
                                  ImGuiSelectableFlags_SpanAllColumns | ImGuiSelectableFlags_AllowDoubleClick |
                                      ImGuiSelectableFlags_AllowOverlap,
                                  ImVec2(0.0f, picture.y))) {
                Click(row);
                if (ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) Open(Layout::List);
            }
            ImGui::SameLine(0.0f, 0.0f);
            if (kind_->ListPicture(row, picture)) Click(row);
            const auto cell = [&](const std::string& text, const ImVec4& colour) {
                ImGui::TableNextColumn();
                ImGui::SetCursorPosY(ImGui::GetCursorPosY() + (picture.y - ImGui::GetTextLineHeight()) * 0.5f);
                ImGui::TextColored(colour, "%s", text.c_str());
            };
            cell(view.files[at], t.text);
            for (const std::string& group : view.groups[at]) cell(group, t.text);
            for (size_t c = 0; c < columns.size(); ++c)
                cell(view.cells[at][c], !columns[c].verdict ? t.text : view.flags[at].empty() ? t.text_dim : t.caution);
            ImGui::PopID();
        }
    }
    ImGui::EndTable();
}

// What the open graph does with the picked samples, and with all the page's
// filter shows.
void SamplesView::RenderLeaveOut(const samples::View& view, size_t row) {
    const samples::Source& source = *input_.source;
    std::vector<std::string> paths{source.Path(row)};
    for (const uint32_t other : with_)
        if (other != row && other < source.Count()) paths.push_back(source.Path(other));
    leave_out_.Render(dataset_, paths, source.One(), source.Many());
    const bool filtered = !input_.check.empty() || !input_.search.empty() || !input_.picks.empty();
    if (!filtered || !with_.empty() || view.matches.size() < 2) return;
    ImGui::PushID("matching");
    if (ui::LinkButton(("Pick all " + std::to_string(view.matches.size()) + " shown by the filter").c_str()))
        with_ = {view.matches.begin(), view.matches.end()};
    ImGui::PopID();
}

void SamplesView::RenderDetails(const samples::View& view, float width) {
    const ui::Tokens& t = ui::CurrentTokens();
    const std::string one = input_.source->One();
    const std::string article = std::string("aeiou").find(one[0]) == std::string::npos ? "a " : "an ";
    std::string keys = "Arrow keys move the pick; Enter opens it in the viewer";
    if (const char* space = kind_->SpaceHint()) keys += std::string("; ") + space;
    keys += ". Ctrl+click picks several to leave out together.";
    ImGui::BeginGroup();
    ImGui::PushTextWrapPos(ImGui::GetCursorPosX() + width);
    if (view.selected < 0) {
        ImGui::TextColored(t.text_dim, "Click %s%s for its details. %s", article.c_str(), one.c_str(), keys.c_str());
        ImGui::PopTextWrapPos();
        ImGui::EndGroup();
        return;
    }
    const auto row = static_cast<size_t>(view.selected);
    kind_->RenderPreview(row, width);
    ImGui::TextUnformatted(view.detail_title.c_str());
    ImGui::PopTextWrapPos();
    if (ImGui::BeginTable("##sample_detail", 2, ImGuiTableFlags_SizingStretchProp, ImVec2(width, 0.0f))) {
        float label_w = 0.0f;  // the longest label ("Brightness")
        for (const auto& item : view.detail) label_w = std::max(label_w, ImGui::CalcTextSize(item.first.c_str()).x);
        ImGui::TableSetupColumn("what", ImGuiTableColumnFlags_WidthFixed, label_w + 8.0f);
        ImGui::TableSetupColumn("value", ImGuiTableColumnFlags_WidthStretch);
        for (const auto& [what, value] : view.detail) {
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            ImGui::TextColored(t.text_dim, "%s", what.c_str());
            ImGui::TableNextColumn();
            ImGui::PushTextWrapPos(0.0f);
            ImGui::TextUnformatted(value.c_str());
            ImGui::PopTextWrapPos();
        }
        ImGui::EndTable();
    }
    if (ui::SecondaryButton("Open in viewer")) Open(layout_);
    RenderLeaveOut(view, row);
    if (ui::LinkButton("Show in folder")) ui::ShowInFileManager(input_.source->Path(row));
    if (on_open_index) {
        ImGui::SameLine(0.0f, 12.0f);
        if (ui::LinkButton("Open the index table")) on_open_index(DataRegistry::ImageIndexName(dataset_));
    }
    ImGui::PushTextWrapPos(ImGui::GetCursorPosX() + width);
    ImGui::TextColored(t.text_faint, "%s", keys.c_str());
    ImGui::PopTextWrapPos();
    ImGui::EndGroup();
}

void SamplesView::RenderViewer(const samples::View& view) {
    if (view.selected < 0) {
        ImGui::TextColored(ui::CurrentTokens().text_dim, "%s", view.showing.c_str());
        return;
    }
    const ImVec2 size = kind_->StripTileSize();
    const auto strip = [&] {
        for (size_t k = 0; k < view.strip.size(); ++k) {
            if (k > 0) ImGui::SameLine();
            const size_t row = view.strip[k];
            ImGui::PushID(static_cast<int>(row));
            if (kind_->Tile(row, size, {}, static_cast<long long>(row) == view.selected, nullptr))
                Pick(view, static_cast<long long>(row));
            ImGui::PopID();
        }
    };
    kind_->RenderViewer(static_cast<size_t>(view.selected), view.detail, size.y + 8.0f, strip);
}

void SamplesView::Render() {
    SetDataset(dataset_);  // it may have been loaded since
    if (!kind_) return;
    const uint64_t samples = kind_->Refresh();
    input_.source = kind_->Source();
    if (!input_.source) {
        kind_->RenderWaiting();
        return;
    }
    samples_seen_ = samples;

    // The page fills the grid's height twice over (it scrolls), within the
    // kind's cache of pictures.
    const ImGuiStyle& style = ImGui::GetStyle();
    const bool side = ImGui::GetContentRegionAvail().x >= 760.0f;
    const float grid_w = side ? ImGui::GetContentRegionAvail().x - kDetailWidth - style.ItemSpacing.x * 2.0f
                              : ImGui::GetContentRegionAvail().x;
    if (layout_ == Layout::Grid) {
        const float across = static_cast<float>(tile_) + style.ItemSpacing.x;
        const float down = kind_->TileHeight(static_cast<float>(tile_)) + style.ItemSpacing.y;
        const auto columns = static_cast<size_t>(std::max(1, static_cast<int>((grid_w + style.ItemSpacing.x) / across)));
        const auto rows = static_cast<size_t>(std::max(1.0f, std::ceil(ImGui::GetContentRegionAvail().y / down))) * 2;
        input_.per_page = std::max(columns, std::min(kMaxPerPage / columns * columns, columns * rows));
    } else if (layout_ == Layout::List) {
        input_.per_page = 100;
    }
    const samples::View* view = &CurrentView();
    // What the set no longer has is let go of.
    input_.check.clear();
    for (const samples::Chip& chip : view->chips)
        if (chip.on) input_.check = chip.key;
    std::erase_if(input_.picks, [&](const samples::Pick& pick) {
        return std::none_of(view->choices.begin(), view->choices.end(), [&](const samples::Choice& choice) {
            return choice.category == pick.category && choice.chosen >= 0;
        });
    });
    input_.page = view->page;
    HandleKeys(*view);

    ui::BeginCard("samples_toolbar");
    RenderToolbar(CurrentView());
    ui::EndCard();
    if (layout_ == Layout::Viewer) {
        RenderViewer(CurrentView());  // a pick or layout change this frame
        return;
    }
    RenderFilters(CurrentView());
    ImGui::Spacing();

    // Beside the details when wide; above them when narrow, leaving them room.
    const float height = side ? ImGui::GetContentRegionAvail().y : std::max(200.0f, ImGui::GetContentRegionAvail().y * 0.6f);
    if (layout_ == Layout::Grid) RenderGrid(CurrentView(), grid_w, height);
    else RenderList(CurrentView(), grid_w, height);
    view = &CurrentView();  // a click this frame
    if (side) {
        ImGui::SameLine(0.0f, style.ItemSpacing.x * 2.0f);
        ImGui::BeginChild("##samples_details", ImVec2(kDetailWidth, height), ImGuiChildFlags_None);
        RenderDetails(*view, kDetailWidth - style.ScrollbarSize);
    } else {
        // At least a preview and its facts; the panel scrolls to it when short.
        ImGui::BeginChild("##samples_details", ImVec2(0.0f, std::max(ImGui::GetContentRegionAvail().y, 300.0f)),
                          ImGuiChildFlags_None);
        RenderDetails(*view, ImGui::GetContentRegionAvail().x - style.ScrollbarSize);
    }
    ImGui::EndChild();
}

}  // namespace cyxwiz
