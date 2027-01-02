#include "row_errors_view.h"

#include "../../core/compiled_node_presentation.h"
#include "../../core/file_dialogs.h"
#include "../../core/path_text.h"
#include "../../core/test_regression_rows.h"
#include "../../core/test_results_export.h"
#include "../../core/test_results_presentation.h"
#include "../../core/test_rows_table.h"
#include "../icons.h"
#include "../model_images.h"
#include "../ui_buttons.h"
#include "../ui_tokens.h"
#include "../ui_widgets.h"

#include <imgui.h>
#include <imgui_internal.h>  // a key's owner

#include <algorithm>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <span>

namespace cyxwiz {

namespace {

using row_errors::Order;
using row_errors::Ranking;
using row_errors::RowPictures;

constexpr size_t kSmallSide = 160, kLargeSide = 512;     // the longer side of a card's picture and of the chosen row's, in pixels
constexpr size_t kPagesKept = 8, kBytesKept = 96 << 20;  // the page shown always stays
constexpr const char* kSavedTable = "test_largest_errors";

// A length for text of 15 px, in the text's size of the screen.
float Px(float length) { return length * ImGui::GetFontSize() / 15.0f; }

void Wrapped(const ImVec4& colour, const std::string& text) {
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextColored(colour, "%s", text.c_str());
    ImGui::PopTextWrapPos();
}

void RightText(const ImVec4& colour, const std::string& text) {
    const float left = ImGui::GetContentRegionAvail().x - ImGui::CalcTextSize(text.c_str()).x;
    if (left > 0.0f) ImGui::SetCursorPosX(ImGui::GetCursorPosX() + left);
    ImGui::TextColored(colour, "%s", text.c_str());
}

std::string RowCount(size_t rows) { return FormatCompiledCount(static_cast<long long>(rows)) + (rows == 1 ? " row" : " rows"); }

// "row 6706", counted from 1 as the data's other views count it, or its place
// in a test that does not know its rows.
std::string RowName(const TestingMetrics& m, int row) {
    const auto at = static_cast<size_t>(row);
    return m.row_ids.size() == m.row_errors.size() ? "row " + std::to_string(DatasetRowNumber(m.row_ids[at])) : "test row " + std::to_string(at + 1);
}

const std::string* RowFile(const TestingMetrics& m, int row) {
    return m.row_files.size() == m.row_errors.size() ? &m.row_files[static_cast<size_t>(row)] : nullptr;
}

ImVec4 ErrorColour(double error, double limit) {
    const ui::Tokens& t = ui::CurrentTokens();
    return row_errors::IsAbove(error, limit) ? t.accent_text : t.text;
}

// How far two pixels are apart, 0 .. 1: the surface, the accent, then light.
ImVec4 ApartColour(float v) {
    const ui::Tokens& t = ui::CurrentTokens();
    constexpr float kAccentAt = 0.6f;
    return v < kAccentAt ? ui::Mix(t.bg_window, t.accent, v / kAccentAt) : ui::Mix(t.accent, t.text_bright, (v - kAccentAt) / (1.0f - kAccentAt));
}

std::array<model_images::Rgba, 3> Drawn(const RowPictures& p, size_t side) {
    const int scale = static_cast<int>(std::max<size_t>(1, side / std::max<size_t>(1, std::max(p.height, p.width))));
    const auto as_it_is = [&p](const std::vector<uint8_t>& values) {
        return [&values, channels = p.channels](size_t pixel) {
            const uint8_t* at = values.data() + pixel * channels;
            return ImVec4(at[0] / 255.0f, at[channels > 1 ? 1 : 0] / 255.0f, at[channels > 1 ? 2 : 0] / 255.0f, 1.0f);
        };
    };
    return {model_images::Picture(p.height, p.width, scale, as_it_is(p.row)), model_images::Picture(p.height, p.width, scale, as_it_is(p.model)),
            model_images::Picture(p.height, p.width, scale, [&p](size_t pixel) { return ApartColour(p.apart[pixel] / 255.0f); })};
}

std::array<unsigned int, 3> Uploaded(const RowPictures& pictures, size_t side) {
    std::array<unsigned int, 3> textures{};
    if (pictures.row.empty()) return textures;
    const auto drawn = Drawn(pictures, side);
    for (size_t i = 0; i < drawn.size(); ++i) textures[i] = model_images::Upload(drawn[i]);
    return textures;
}

// Changes with the theme: the textures hold its colours.
std::string Colours() {
    const ui::Tokens& t = ui::CurrentTokens();
    return std::to_string(ui::ToU32(t.bg_window)) + "/" + std::to_string(ui::ToU32(t.accent)) + "/" + std::to_string(ui::ToU32(t.text_bright));
}

// The space a picture of height x width takes in `width` px: in its shape, and
// no taller than half as much again.
struct Frame {
    ImVec2 box, picture;
};
Frame FrameOf(size_t height, size_t width, float room) {
    const float shape = width > 0 ? static_cast<float>(height) / static_cast<float>(width) : 1.0f;
    const float tall = std::min(shape, 1.5f);
    return {ImVec2(room, room * tall), shape > tall ? ImVec2(room * tall / shape, room * tall) : ImVec2(room, room * shape)};
}

void DrawPicture(ImDrawList* draw, unsigned int texture, const ImVec2& at, const Frame& frame) {
    const ui::Tokens& t = ui::CurrentTokens();
    if (texture == 0) {
        draw->AddRectFilled(at, ImVec2(at.x + frame.box.x, at.y + frame.box.y), ui::ToU32(t.bg_input), 3.0f);
        return;
    }
    const ImVec2 from(at.x + (frame.box.x - frame.picture.x) * 0.5f, at.y);
    draw->AddImage(static_cast<ImTextureID>(static_cast<intptr_t>(texture)), from, ImVec2(from.x + frame.picture.x, from.y + frame.picture.y));
}

}  // namespace

size_t RowErrorsView::Page::Bytes() const {
    size_t bytes = 0;
    for (const auto& row : read.rows) bytes += row.pictures.Bytes() + row.furthest.size() * sizeof(row_errors::Difference);
    for (const auto* sizes : {&on_cards, &in_large})
        for (const RowPictures& pictures : *sizes) bytes += pictures.Bytes();
    return bytes;
}

// --- The test and its pages ---------------------------------------------------

void RowErrorsView::StartTest(const Shown& shown, const Ranking& ranking) {
    Leave();
    version_ = shown.version;
    rows_ = shown.rows;
    form_ = rows_ ? rows_->Form() : row_errors::RowForm{};
    spread_ = row_errors::SpreadOf(shown.metrics.row_errors);
    limit_ = ranking.StartLimit();
    place_ = 0;
    message_.clear();
    row_message_.clear();
    const TestingMetrics& m = shown.metrics;
    const bool can_read = rows_ && m.row_ids.size() == m.row_errors.size();
    const bool pictures = can_read && form_.pictures;
    values_kept_ = !pictures && test_report::KeptRegressionRows(m).count == m.row_errors.size();
    kind_ = pictures ? Kind::Pictures : values_kept_ || can_read ? Kind::Numbers : Kind::Errors;
}

void RowErrorsView::Leave() {
    if (asked_.empty()) return;  // nothing was shown since
    ReleaseTextures();
    job_.Reset();
    asked_.clear();
    pages_.clear();
    if (rows_) rows_->Close();
}

// A page of rows whose values the test kept.
RowErrorsView::Page RowErrorsView::KeptPage(const TestingMetrics& m, const std::vector<int>& rows) const {
    Page page;
    page.read.form = form_;
    page.read.width = static_cast<size_t>(m.regression_width);
    for (const int row : rows) {
        const size_t from = static_cast<size_t>(row) * page.read.width;
        RowsReadAgain::Row read;
        read.furthest = row_errors::FurthestOff(&m.regression_truth[from], &m.regression_predictions[from], page.read.width, form_.units, page.read.width);
        page.read.rows.push_back(std::move(read));
    }
    return page;
}

const RowErrorsView::Page* RowErrorsView::Keep(Page page) {
    for (const auto& row : page.read.rows) page.words.push_back(row.problem.empty() ? row_errors::FurthestWords(row.furthest, page.read.form, page.read.width) : row.problem);
    pages_.push_front(std::move(page));
    size_t bytes = 0, kept = 0;
    for (auto at = pages_.begin(); at != pages_.end();) {
        bytes += at->Bytes();
        if (++kept > 1 && (kept > kPagesKept || bytes > kBytesKept)) {
            pages_.erase(at, pages_.end());
            break;
        }
        ++at;
    }
    return &pages_.front();
}

// The page that holds the chosen row; null, with `problem_` or a job on its way,
// when it is not there.
const RowErrorsView::Page* RowErrorsView::FindPage(const Shown& shown, const Ranking& ranking) {
    problem_.clear();
    if (kind_ == Kind::Errors) {
        problem_ = rows_ ? "The test does not know which rows of the data it read, so they cannot be read again." : shown.not_kept;
        return nullptr;
    }
    const size_t start = row_errors::PageStart(place_, OnAPage());
    const std::string key = std::to_string(order_) + "/" + std::to_string(start);
    if (asked_ != key) {  // the page on its way is no longer wanted
        job_.Reset();
        asked_ = key;
    }
    if (const auto found = std::find_if(pages_.begin(), pages_.end(), [&](const Page& page) { return page.key == key; }); found != pages_.end()) {
        pages_.splice(pages_.begin(), pages_, found);
        return &pages_.front();
    }
    const TestingMetrics& m = shown.metrics;
    std::vector<int> rows;
    for (size_t place = start; place < std::min(start + OnAPage(), ranking.Rows()); ++place) rows.push_back(ranking.At(place, static_cast<Order>(order_)));
    if (values_kept_) {
        Page page = KeptPage(m, rows);
        page.key = key;
        return Keep(std::move(page));
    }
    if (auto read = job_.TakeAnswer(key)) {
        if (!read->read.busy) return Keep(std::move(*read));
        job_.Reset();  // a job took the model first: asked again below, once it is free
    }
    if (job_.Running()) return nullptr;
    if (problem_ = job_.Error(); !problem_.empty()) return nullptr;
    if (problem_ = rows_->Waits(); !problem_.empty()) return nullptr;
    std::vector<int64_t> ids;
    std::vector<float> errors;
    for (const int row : rows) {
        ids.push_back(m.row_ids[static_cast<size_t>(row)]);
        errors.push_back(m.row_errors[static_cast<size_t>(row)]);
    }
    job_.Ask("Reading rows of the test", key, [tested = rows_, key, ids = std::move(ids), errors = std::move(errors)](LambdaTask& task) {
        Page page;
        page.key = key;
        page.read = tested->Read(ids, errors, [&task] { return task.ShouldStop(); });
        page.error = page.read.error;
        for (const auto& row : page.read.rows) {
            page.in_large.push_back(row_errors::Shrunk(row.pictures, kLargeSide));
            page.on_cards.push_back(row_errors::Shrunk(page.in_large.back(), kSmallSide));
        }
        return page;
    });
    return nullptr;
}

void RowErrorsView::ReleaseTextures() {
    for (Textures& textures : small_)
        for (unsigned int& texture : textures) model_images::ReleaseTexture(texture);
    for (unsigned int& texture : large_) model_images::ReleaseTexture(texture);
    small_.clear();
    textures_of_.clear();
    large_of_.clear();
}

void RowErrorsView::Choose(size_t place, bool scroll) {
    if (place != place_) row_message_.clear();
    place_ = place;
    scroll_to_row_ = scroll;
}

// --- The screen -----------------------------------------------------------------

void RowErrorsView::Render(const Shown& shown) {
    const ui::Tokens& t = ui::CurrentTokens();
    const Ranking ranking(shown.metrics.row_errors, shown.largest_first);
    if (version_ != shown.version) StartTest(shown, ranking);
    HandleKeys(ranking.Rows());

    // The chosen row beside the others, or under them in a narrow window.
    const ImVec2 room = ImGui::GetContentRegionAvail();
    const bool beside = room.x >= Px(760.0f);
    const float side = std::clamp(room.x * 0.32f, Px(300.0f), Px(420.0f));
    if (beside) ImGui::BeginChild("##rows_by_error", ImVec2(room.x - side - t.space_lg, room.y));
    RenderSpread(shown, ranking);
    RenderOrder(ranking);
    const Page* page = FindPage(shown, ranking);  // of the order and place chosen just now
    if (!problem_.empty()) Wrapped(kind_ == Kind::Errors ? t.text_dim : t.warning, problem_);
    if (kind_ == Kind::Pictures) RenderCards(shown, ranking, page);
    else RenderLines(shown, ranking, page);
    if (beside) {
        ImGui::EndChild();
        ImGui::SameLine(0.0f, t.space_lg);
        ImGui::BeginChild("##chosen_row", ImVec2(0.0f, room.y));
    } else {
        ImGui::Spacing();
    }
    RenderRow(shown, ranking, page);
    if (beside) ImGui::EndChild();
    scroll_to_row_ = false;
}

void RowErrorsView::RenderSpread(const Shown& shown, const Ranking& ranking) {
    const ui::Tokens& t = ui::CurrentTokens();
    ui::BeginCard("row_error_spread");
    ImGui::TextColored(t.text_dim, "How many rows have which error");
    const float controls = Px(264.0f), room = ImGui::GetContentRegionAvail().x;
    const bool beside = room >= controls + Px(240.0f);
    RenderBars(beside ? room - controls - t.space_xl : room);
    if (beside) ImGui::SameLine(0.0f, t.space_xl);
    ImGui::BeginGroup();
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted("Error above");
    ImGui::SameLine();
    ui::NumberFieldOptions options;
    options.min = 0.0;
    options.format = "%.9g";
    options.width = Px(76.0f);
    options.hint = "Rows with a larger error are marked, counted and saved. A row's error is the root of the mean squared "
                   "difference of its values, in the scale the loss saw.";
    if (ui::NumberField("##error_above", &limit_, options)) message_.clear();
    const size_t above = ranking.Above(limit_);
    const std::string words = row_errors::AboveWords(above, ranking.Rows());
    ImGui::SameLine();
    if (ImGui::GetContentRegionAvail().x < ImGui::CalcTextSize(words.c_str()).x) ImGui::NewLine();
    ImGui::TextColored(t.accent_text, "%s", words.c_str());
    if (ui::SecondaryButton((row_errors::SaveLabel(above) + "###save_rows").c_str(), above > 0, "No row has an error above this one.", ui::ButtonSize::Small,
                            std::min(controls, ImGui::GetContentRegionAvail().x))) {
        const std::string failed = SaveTestRows(shown.metrics, std::span(shown.largest_first).first(above), kSavedTable);
        message_ = !failed.empty() ? failed
                                   : "Saved " + RowCount(above) + " with an error above " + row_errors::ErrorText(limit_) + " as the session table '" + kSavedTable +
                                         "' (Data Studio lists it).";
    }
    ImGui::EndGroup();
    if (spread_.not_numbers > 0)
        Wrapped(t.warning, RowCount(spread_.not_numbers) + (spread_.not_numbers == 1 ? " has" : " have") +
                               " no error: a value of the row or of the model's answer is not a number. They come last in the list.");
    if (!message_.empty()) Wrapped(t.text_dim, message_);
    ui::EndCard();
    ImGui::Spacing();
}

void RowErrorsView::RenderBars(float width) {
    const ui::Tokens& t = ui::CurrentTokens();
    const float height = Px(58.0f), line = ImGui::GetTextLineHeight(), step = width / static_cast<float>(row_errors::Spread::kBars);
    const ImVec2 at = ImGui::GetCursorScreenPos();
    ImGui::Dummy(ImVec2(width, height + 2.0f + line));
    ImDrawList* draw = ImGui::GetWindowDrawList();
    for (size_t bar = 0; bar < spread_.bars.size(); ++bar) {
        const size_t rows = spread_.bars[bar];
        if (rows == 0) continue;
        const float tall = std::max(2.0f, height * static_cast<float>(rows) / static_cast<float>(spread_.highest)), x = at.x + step * static_cast<float>(bar);
        draw->AddRectFilled(ImVec2(x, at.y + height - tall), ImVec2(x + step - 1.5f, at.y + height), ui::ToU32(spread_.IsAbove(bar, limit_) ? t.accent : t.text_faint));
    }
    const float limit_x = at.x + width * (spread_.top > 0.0 ? static_cast<float>(std::clamp(limit_ / spread_.top, 0.0, 1.0)) : 0.0f);
    draw->AddLine(ImVec2(limit_x, at.y), ImVec2(limit_x, at.y + height), ui::ToU32(t.accent_text), 1.5f);
    const std::string top = row_errors::ErrorText(spread_.top);
    draw->AddText(ImVec2(at.x, at.y + height + 2.0f), ui::ToU32(t.text_dim), "0");
    if (spread_.top > 0.0) draw->AddText(ImVec2(at.x + width - ImGui::CalcTextSize(top.c_str()).x, at.y + height + 2.0f), ui::ToU32(t.text_dim), top.c_str());
    const float x = ImGui::GetMousePos().x - at.x;
    if (ImGui::IsItemHovered() && x >= 0.0f && x < width) {
        const size_t bar = std::min(static_cast<size_t>(x / step), spread_.bars.size() - 1);
        ImGui::SetTooltip("An error of %s to %s: %s", row_errors::ErrorText(spread_.From(bar)).c_str(), row_errors::ErrorText(spread_.From(bar + 1)).c_str(),
                          RowCount(spread_.bars[bar]).c_str());
    }
}

void RowErrorsView::RenderOrder(const Ranking& ranking) {
    const ui::Tokens& t = ui::CurrentTokens();
    const char* const orders[] = {"Largest errors first", "Smallest first"};
    if (ui::SegmentedControl("##row_error_order", orders, 2, &order_)) {
        Choose(0);
        row_message_.clear();  // another row's, though its place may be the same
    }
    const size_t a_page = OnAPage(), start = row_errors::PageStart(place_, a_page);
    const std::string page = row_errors::PageWords(start, a_page, ranking.Rows());
    const float pager = ImGui::CalcTextSize(page.c_str()).x + 2.0f * ui::ButtonWidth(ICON_FA_CHEVRON_LEFT, ui::ButtonSize::Small) +
                        2.0f * ImGui::GetStyle().ItemSpacing.x;
    const char* words = kind_ != Kind::Errors && job_.Running() ? "Reading the rows..."
                        : kind_ == Kind::Pictures               ? "Each: the row, what the model gave back, where they differ"
                                                                : nullptr;
    if (words) {
        ImGui::SameLine(0.0f, t.space_lg);
        const bool fits = ImGui::GetContentRegionAvail().x >= ImGui::CalcTextSize(words).x + pager + t.space_lg;
        if (!fits) ImGui::NewLine();
        ImGui::AlignTextToFramePadding();
        ImGui::TextColored(t.text_dim, "%s", words);
    }
    ui::SameLineRight(pager);
    ImGui::AlignTextToFramePadding();
    ImGui::TextColored(t.text_dim, "%s", page.c_str());
    ImGui::SameLine();
    if (ui::SecondaryButton(ICON_FA_CHEVRON_LEFT "##previous", start > 0, "This is the first page", ui::ButtonSize::Small)) Choose(start - a_page);
    ImGui::SameLine();
    if (ui::SecondaryButton(ICON_FA_CHEVRON_RIGHT "##next", start + a_page < ranking.Rows(), "This is the last page", ui::ButtonSize::Small)) Choose(start + a_page);
    ImGui::Spacing();
}

void RowErrorsView::RenderCards(const Shown& shown, const Ranking& ranking, const Page* page) {
    const ui::Tokens& t = ui::CurrentTokens();
    const size_t start = row_errors::PageStart(place_, OnAPage()), end = std::min(start + OnAPage(), ranking.Rows());
    if (page) {
        if (const std::string of = page->key + "/" + Colours(); textures_of_ != of) {
            ReleaseTextures();
            for (const RowPictures& pictures : page->on_cards) small_.push_back(Uploaded(pictures, kSmallSide));
            textures_of_ = of;
        }
        form_ = page->read.form;  // the pictures' size, for the cards of a page on its way
    }
    const float gap = t.space_md, pad = Px(7.0f), between = Px(5.0f), room = ImGui::GetContentRegionAvail().x;
    columns_ = std::clamp(static_cast<int>((room + gap) / (Px(190.0f) + gap)), 1, 3);
    const float width = std::min((room - gap * static_cast<float>(columns_ - 1)) / static_cast<float>(columns_), Px(380.0f));
    const Frame frame = FrameOf(form_.height, form_.width, std::max(1.0f, (width - 2.0f * pad - 2.0f * between) / 3.0f));
    const ImVec2 size(width, frame.box.y + ImGui::GetTextLineHeight() + 2.0f * pad + between);
    for (size_t place = start; place < end; ++place) {
        const int row = ranking.At(place, static_cast<Order>(order_));
        const size_t at = place - start;
        if (at % static_cast<size_t>(columns_) != 0) ImGui::SameLine(0.0f, gap);
        ImGui::PushID(static_cast<int>(at));
        const ImVec2 from = ImGui::GetCursorScreenPos(), to(from.x + size.x, from.y + size.y);
        if (ImGui::InvisibleButton("##card", size)) Choose(place, false);
        const bool hovered = ImGui::IsItemHovered();
        if (place == place_ && scroll_to_row_ && !ImGui::IsItemVisible()) ImGui::SetScrollHereY();
        const RowsReadAgain::Row* read = page && at < page->read.rows.size() ? &page->read.rows[at] : nullptr;
        ImDrawList* draw = ImGui::GetWindowDrawList();
        draw->AddRectFilled(from, to, ui::ToU32(t.bg_panel), t.rounding_field);
        if (place == place_ || hovered) draw->AddRectFilled(from, to, ui::ToU32(place == place_ ? t.selection : t.hover), t.rounding_field);
        for (size_t i = 0; i < 3; ++i)
            DrawPicture(draw, page && at < small_.size() ? small_[at][i] : 0, ImVec2(from.x + pad + static_cast<float>(i) * (frame.box.x + between), from.y + pad), frame);
        if (read && !read->problem.empty()) {
            const ImVec2 mark = ImGui::CalcTextSize(ICON_FA_TRIANGLE_EXCLAMATION);
            draw->AddText(ImVec2(from.x + (size.x - mark.x) * 0.5f, from.y + pad + (frame.box.y - mark.y) * 0.5f), ui::ToU32(t.warning), ICON_FA_TRIANGLE_EXCLAMATION);
        }
        const float line = to.y - pad - ImGui::GetTextLineHeight();
        const double error = shown.metrics.row_errors[static_cast<size_t>(row)];
        const std::string name = RowName(shown.metrics, row), off = row_errors::ErrorText(error);
        draw->AddText(ImVec2(from.x + pad, line), ui::ToU32(t.text), name.c_str());
        draw->AddText(ImVec2(to.x - pad - ImGui::CalcTextSize(off.c_str()).x, line), ui::ToU32(ErrorColour(error, limit_)), off.c_str());
        if (hovered && read && !read->problem.empty()) ui::Tooltip(read->problem.c_str());
        else if (const std::string* file = RowFile(shown.metrics, row); hovered && file) ui::Tooltip(file->c_str());
        ImGui::PopID();
    }
}

void RowErrorsView::RenderLines(const Shown& shown, const Ranking& ranking, const Page* page) {
    const ui::Tokens& t = ui::CurrentTokens();
    columns_ = 1;
    const size_t start = row_errors::PageStart(place_, OnAPage()), end = std::min(start + OnAPage(), ranking.Rows());
    const bool words = kind_ != Kind::Errors;
    if (!ImGui::BeginTable("##rows_by_error", words ? 3 : 2, ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingStretchProp)) return;
    ImGui::TableSetupColumn("Row", 0, 0.16f);
    ImGui::TableSetupColumn("Row error", 0, 0.16f);
    if (words) ImGui::TableSetupColumn("Furthest off", 0, 0.68f);
    ImGui::TableHeadersRow();
    for (size_t place = start; place < end; ++place) {
        const int row = ranking.At(place, static_cast<Order>(order_));
        const double error = shown.metrics.row_errors[static_cast<size_t>(row)];
        ImGui::TableNextRow();
        ImGui::TableNextColumn();
        ImGui::PushID(static_cast<int>(place - start));
        ui::PushListRowColours();
        if (ImGui::Selectable("##row", place == place_, ImGuiSelectableFlags_SpanAllColumns)) Choose(place, false);
        const bool hovered = ImGui::IsItemHovered();
        ui::PopListRowColours();
        if (place == place_ && scroll_to_row_ && !ImGui::IsItemVisible()) ImGui::SetScrollHereY();
        ImGui::PopID();
        ImGui::SameLine(0.0f, 0.0f);
        ImGui::TextUnformatted(RowName(shown.metrics, row).c_str());
        ImGui::TableNextColumn();
        ImGui::TextColored(ErrorColour(error, limit_), "%s", row_errors::ErrorText(error).c_str());
        if (!words) continue;
        ImGui::TableNextColumn();
        if (!page || place - start >= page->words.size()) continue;
        const std::string& off = page->words[place - start];
        const bool cut = ImGui::GetContentRegionAvail().x < ImGui::CalcTextSize(off.c_str()).x;
        ImGui::TextColored(page->read.rows[place - start].problem.empty() ? t.text : t.warning, "%s", off.c_str());
        if (hovered && cut) ImGui::SetTooltip("%s", off.c_str());
    }
    ImGui::EndTable();
}

// --- The chosen row ---------------------------------------------------------------

void RowErrorsView::RenderRow(const Shown& shown, const Ranking& ranking, const Page* page) {
    const ui::Tokens& t = ui::CurrentTokens();
    const int row = ranking.At(place_, static_cast<Order>(order_));
    const double error = shown.metrics.row_errors[static_cast<size_t>(row)];
    const size_t at = place_ - row_errors::PageStart(place_, OnAPage());
    const RowsReadAgain::Row* read = page && at < page->read.rows.size() ? &page->read.rows[at] : nullptr;
    const bool there = read && read->problem.empty();

    ui::BeginCard("chosen_row");
    std::string name = RowName(shown.metrics, row);
    name.front() = static_cast<char>(std::toupper(static_cast<unsigned char>(name.front())));
    ui::CardTitle(name.c_str());
    const std::string off = "error " + row_errors::ErrorText(error);
    ui::SameLineRight(ImGui::CalcTextSize(off.c_str()).x);
    ImGui::TextColored(ErrorColour(error, limit_), "%s", off.c_str());
    if (const std::string* file = RowFile(shown.metrics, row)) {
        ImGui::TextColored(t.text_dim, "%s", ui::FitInMiddle(PathText(PathFromText(*file).filename()), ImGui::GetContentRegionAvail().x).c_str());
        if (ImGui::IsItemHovered()) ui::Tooltip(file->c_str());
    }
    ImGui::Spacing();
    if (read && !there) Wrapped(t.warning, read->problem);
    if (kind_ == Kind::Pictures && page && there) RenderRowPictures(*page, at);
    if (kind_ == Kind::Numbers && page && there) RenderRowColumns(*page, at, error);
    if (!page && job_.Running()) ImGui::TextColored(t.text_dim, "Reading the row...");
    ImGui::Spacing();
    Wrapped(t.text, row_errors::FurtherOffWords(error, ranking));
    ImGui::Spacing();
    if (ui::SecondaryButton("Show in the table", static_cast<bool>(show_in_table))) show_in_table(row);
    if (kind_ == Kind::Pictures) {
        ui::NextInRow("Save the pictures...", ui::ButtonSize::Small);
        if (ui::SecondaryButton("Save the pictures...", there, "The row's pictures are not there.")) SavePictures(shown, row, read->pictures);
        if (!row_message_.empty()) Wrapped(t.text_dim, row_message_);
    }
    ui::EndCard();
}

void RowErrorsView::RenderRowPictures(const Page& page, size_t at) {
    const ui::Tokens& t = ui::CurrentTokens();
    if (const std::string of = page.key + "/" + std::to_string(at) + "/" + Colours(); large_of_ != of) {
        for (unsigned int& texture : large_) model_images::ReleaseTexture(texture);
        large_ = Uploaded(page.in_large[at], kLargeSide);
        large_of_ = of;
    }
    const float gap = t.space_lg, room = ImGui::GetContentRegionAvail().x;
    const bool beside = room >= Px(220.0f);
    const Frame frame = FrameOf(page.in_large[at].height, page.in_large[at].width, beside ? (room - gap) * 0.5f : room);
    const auto picture = [&](size_t i, const char* words) {
        ImGui::BeginGroup();
        const ImVec2 from = ImGui::GetCursorScreenPos();
        ImGui::Dummy(frame.box);
        DrawPicture(ImGui::GetWindowDrawList(), large_[i], from, frame);
        ImGui::PushTextWrapPos(ImGui::GetCursorPosX() + frame.box.x);
        ImGui::TextColored(t.text_dim, "%s", words);
        ImGui::PopTextWrapPos();
        ImGui::EndGroup();
    };
    picture(0, "The row");
    if (beside) ImGui::SameLine(0.0f, gap);
    picture(1, "What the model gave back");
    picture(2, "Where they differ");
    if (beside) ImGui::SameLine(0.0f, gap);
    // The scale of the third.
    ImGui::BeginGroup();
    const float width = beside ? frame.box.x : room, left = ImGui::GetCursorPosX();
    ImGui::PushTextWrapPos(left + width);
    ImGui::TextColored(t.text_dim, "Difference, 0 to 1");
    const ImVec2 from = ImGui::GetCursorScreenPos();
    const float tall = Px(9.0f);
    ImGui::Dummy(ImVec2(width, tall));
    ImDrawList* draw = ImGui::GetWindowDrawList();
    const float middle = from.x + width * 0.6f;
    const ImU32 none = ui::ToU32(ApartColour(0.0f)), accent = ui::ToU32(ApartColour(0.6f)), all = ui::ToU32(ApartColour(1.0f));
    draw->AddRectFilledMultiColor(from, ImVec2(middle, from.y + tall), none, accent, accent, none);
    draw->AddRectFilledMultiColor(ImVec2(middle, from.y), ImVec2(from.x + width, from.y + tall), accent, all, all, accent);
    ImGui::TextColored(t.text_dim, "none");
    ImGui::SameLine();
    ImGui::SetCursorPosX(left + width - ImGui::CalcTextSize("all").x);
    ImGui::TextColored(t.text_dim, "all");
    ImGui::TextColored(t.text_dim, "The same scale for every picture, so two of them can be compared.");
    ImGui::PopTextWrapPos();
    ImGui::EndGroup();
    if (const std::string note = row_errors::ChannelsNote(page.read.form.channels); !note.empty()) Wrapped(t.text_dim, note);
}

void RowErrorsView::RenderRowColumns(const Page& page, size_t at, double error) {
    const ui::Tokens& t = ui::CurrentTokens();
    const std::vector<row_errors::Difference>& furthest = page.read.rows[at].furthest;
    const row_errors::BarScale bars = row_errors::BarsOf(furthest, page.read.form, error);
    // Many columns scroll in a list of their own, above the words and the button.
    constexpr size_t kInPlace = 16;
    const bool scrolls = furthest.size() > kInPlace;
    const float line = ImGui::GetTextLineHeightWithSpacing() + 2.0f;
    const float tall = scrolls ? std::max(line * 8.0f, std::min(line * static_cast<float>(furthest.size() + 1), ImGui::GetWindowViewport()->WorkSize.y * 0.45f)) : 0.0f;
    if (ImGui::BeginTable("##columns_by_difference", 4, ImGuiTableFlags_SizingStretchProp | (scrolls ? ImGuiTableFlags_ScrollY : 0), ImVec2(0.0f, tall))) {
        if (scrolls) ImGui::TableSetupScrollFreeze(0, 1);
        ImGui::TableSetupColumn("Column", 0, 1.2f);
        ImGui::TableSetupColumn("Row", 0, 0.8f);
        ImGui::TableSetupColumn("Model", 0, 0.8f);
        ImGui::TableSetupColumn("Difference", 0, 1.4f);
        ImGui::TableHeadersRow();
        const auto number = [](double value) { return std::isnan(value) ? std::string("NaN") : row_errors::ErrorText(value); };
        ImGuiListClipper clipper;
        clipper.Begin(static_cast<int>(furthest.size()));
        while (clipper.Step()) {
            for (int i = clipper.DisplayStart; i < clipper.DisplayEnd; ++i) {
                const row_errors::Difference& of = furthest[static_cast<size_t>(i)];
                const std::string name = page.read.form.ColumnName(of.column, page.read.width);
                ImGui::TableNextRow();
                ImGui::TableNextColumn();
                ImGui::TextUnformatted(ui::FitInMiddle(name, ImGui::GetContentRegionAvail().x).c_str());
                if (ImGui::IsItemHovered()) ui::Tooltip(name.c_str());
                ImGui::TableNextColumn();
                RightText(t.text, number(of.row));
                ImGui::TableNextColumn();
                RightText(t.text, number(of.model));
                ImGui::TableNextColumn();
                const ImVec2 from = ImGui::GetCursorScreenPos();
                const float width = ImGui::GetContentRegionAvail().x, height = ImGui::GetTextLineHeight(), middle = from.x + width * 0.5f;
                ImGui::Dummy(ImVec2(width, height));
                ImDrawList* draw = ImGui::GetWindowDrawList();
                draw->AddRectFilled(ImVec2(from.x, from.y + 1.0f), ImVec2(from.x + width, from.y + height - 1.0f), ui::ToU32(t.bg_raised), 2.0f);
                const float length = bars.Fill(of.off) * (width * 0.5f - 2.0f) * (of.off < 0.0 ? -1.0f : 1.0f);
                draw->AddRectFilled(ImVec2(std::min(middle, middle + length), from.y + 3.0f), ImVec2(std::max(middle, middle + length), from.y + height - 3.0f),
                                    ui::ToU32(std::abs(of.off) > bars.marked || std::isnan(of.off) ? t.accent : t.text_faint));
                draw->AddLine(ImVec2(middle, from.y), ImVec2(middle, from.y + height), ui::ToU32(t.text_dim));
                if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s is off by %s in the scale the loss saw", name.c_str(), number(of.off).c_str());
            }
        }
        ImGui::EndTable();
    }
    Wrapped(t.text_dim, row_errors::ColumnsNote(page.read.form, furthest.size(), page.read.width));
}

void RowErrorsView::SavePictures(const Shown& shown, int row, const RowPictures& pictures) {
    std::string name = RowName(shown.metrics, row) + " error.png";
    std::replace(name.begin(), name.end(), ' ', '_');
    const auto path = FileDialogs::SaveFile("Save the pictures", {{"PNG", "png"}}, nullptr, name.c_str());
    if (!path) return;
    const auto drawn = Drawn(pictures, kLargeSide);
    const bool saved = model_images::SavePng(model_images::SideBySide(drawn, 12, ui::CurrentTokens().bg_window), PathFromText(*path));
    row_message_ = saved ? "Saved " + *path + ": the row, what the model gave back, where they differ." : "Could not write " + *path + ".";
}

// The arrows move the chosen row, Page Up and Page Down a page, while the window
// has the focus and no field is typed in; the keys are this view's then, as in
// Explore > Samples.
void RowErrorsView::HandleKeys(size_t rows) {
    if (rows == 0 || !ImGui::IsWindowFocused(ImGuiFocusedFlags_RootAndChildWindows) || ImGui::GetIO().WantTextInput) return;
    if (ImGui::IsPopupOpen("", ImGuiPopupFlags_AnyPopupId | ImGuiPopupFlags_AnyPopupLevel)) return;
    const ImGuiID owner = ImGui::GetID("##row_errors_keys");
    const auto across = static_cast<long long>(columns_), a_page = static_cast<long long>(OnAPage());
    const std::pair<ImGuiKey, long long> moves[] = {{ImGuiKey_RightArrow, 1}, {ImGuiKey_LeftArrow, -1}, {ImGuiKey_DownArrow, across}, {ImGuiKey_UpArrow, -across}, {ImGuiKey_PageDown, a_page}, {ImGuiKey_PageUp, -a_page}};
    for (const auto& [key, move] : moves) {
        ImGui::SetKeyOwner(key, owner);
        if (ImGui::IsKeyPressed(key, ImGuiInputFlags_Repeat, owner))
            Choose(static_cast<size_t>(std::clamp(static_cast<long long>(place_) + move, 0LL, static_cast<long long>(rows) - 1)));
    }
}

}  // namespace cyxwiz
