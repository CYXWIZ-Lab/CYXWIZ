#include "samples_card.h"

#include "../../core/audio_player.h"
#include "../../core/display_text.h"
#include "../../core/path_text.h"
#include "../../core/project_manager.h"
#include "../../core/sound_index_service.h"
#include "../icons.h"
#include "../sound_view.h"
#include "../ui_buttons.h"
#include "../ui_tokens.h"
#include "../ui_widgets.h"
#include "dashboard_links.h"

#include <algorithm>
#include <cmath>
#include <utility>

namespace cyxwiz::dashboard {

namespace {

using Preview = TypeOfData::Preview;

constexpr float kRowHeight = 38.0f;    // a sound's
constexpr float kPlaySide = 28.0f;
constexpr float kSmallestPicture = 64.0f, kLargestPicture = 192.0f;
constexpr int kWordLines = 3;          // of a text or a row's values

std::string Shown(const std::string& text) { return core::DisplayText(text); }

// Play, or Stop while it plays or is read for it: a round button. True when pressed.
bool PlayCircle(bool playing, bool reading, const std::string& why_not) {
    const ui::Tokens& t = ui::CurrentTokens();
    const ImVec2 at = ImGui::GetCursorScreenPos(), middle(at.x + kPlaySide * 0.5f, at.y + kPlaySide * 0.5f);
    ImGui::BeginDisabled(!why_not.empty());
    const bool pressed = ImGui::InvisibleButton("##play", ImVec2(kPlaySide, kPlaySide));
    ImGui::EndDisabled();
    const bool hovered = why_not.empty() && ImGui::IsItemHovered();
    if (hovered) ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
    ImDrawList* draw = ImGui::GetWindowDrawList();
    const ImVec4 fill = playing ? (hovered ? t.accent_hover : t.accent) : t.bg_raised;
    draw->AddCircleFilled(middle, kPlaySide * 0.5f, ui::ToU32(fill));
    if (hovered && !playing) draw->AddCircleFilled(middle, kPlaySide * 0.5f, ui::ToU32(t.hover));
    const char* icon = playing ? ICON_FA_STOP : reading ? ICON_FA_SPINNER : ICON_FA_PLAY;
    const ImVec2 size = ImGui::CalcTextSize(icon);
    // A triangle looks centred a little to the right of its middle.
    draw->AddText(ImVec2(middle.x - size.x * 0.5f + (playing || reading ? 0.0f : 1.0f), middle.y - size.y * 0.5f),
                  ui::ToU32(playing ? t.on_accent : why_not.empty() ? t.text : t.text_faint), icon);
    ui::Tooltip(!why_not.empty() ? why_not.c_str() : playing || reading ? "Stop" : "Play");
    return pressed && why_not.empty();
}

// A sample's title in one line of at most `width` px: its values, of which a
// click on one that names a class, a category or a group filters the other
// widgets. True when it changed `filters`.
bool Title(const Sample& sample, float width, const std::string& widget_id, FilterState& filters) {
    const ui::Tokens& t = ui::CurrentTokens();
    const float line = ImGui::GetTextLineHeight();
    const ImVec2 start = ImGui::GetCursorScreenPos();
    ImDrawList* draw = ImGui::GetWindowDrawList();
    if (sample.titles.empty()) {
        draw->AddText(start, ui::ToU32(t.text), ui::FitInMiddle(Shown(sample.name), width).c_str());
        ImGui::Dummy(ImVec2(width, line));
        if (!sample.path.empty()) ui::Tooltip(sample.path.c_str());
        return false;
    }
    bool changed = false;
    float x = start.x;
    const float end = start.x + width, comma = ImGui::CalcTextSize(", ").x;
    for (size_t i = 0; i < sample.titles.size(); ++i) {
        const Sample::Value& value = sample.titles[i];
        if (i > 0) {
            if (end - x < comma + 24.0f) break;  // no room for a word of the next
            draw->AddText(ImVec2(x, start.y), ui::ToU32(t.text_dim), ", ");
            x += comma;
        }
        const std::string text = ui::FitInMiddle(Shown(value.text), end - x);
        const float w = std::min(end - x, ImGui::CalcTextSize(text.c_str()).x);
        ImGui::SetCursorScreenPos(ImVec2(x, start.y));
        ImGui::PushID(static_cast<int>(i));
        const bool picked = value.picks && IsPicked(filters, widget_id, value);
        std::string about = value.column + ": " + value.text;
        if (!value.picks) {
            ImGui::Dummy(ImVec2(std::max(1.0f, w), line));
        } else {
            if (ImGui::InvisibleButton("##value", ImVec2(std::max(1.0f, w), line))) {
                PickValue(filters, widget_id, value);
                changed = true;
            }
            if (ImGui::IsItemHovered()) {
                ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
                draw->AddRectFilled(ImVec2(x, start.y + line), ImVec2(x + w, start.y + line + 1.0f), ui::ToU32(t.accent_text));
            }
            about += picked ? "\nClick to remove its filter from the other widgets." : "\nClick to show only its rows in the other widgets.";
        }
        ui::Tooltip(about.c_str());
        draw->AddText(ImVec2(x, start.y), ui::ToU32(picked ? t.accent_text : t.text), text.c_str());
        ImGui::PopID();
        x += w;
    }
    // One item as wide as asked for, whatever its words take.
    ImGui::SetCursorScreenPos(start);
    ImGui::Dummy(ImVec2(width, line));
    return changed;
}

// Why a sample is not shown, where it would be.
void Problem(const std::string& why, const ImVec2& at, const ImVec2& size) {
    const ui::Tokens& t = ui::CurrentTokens();
    const std::string text = ICON_FA_TRIANGLE_EXCLAMATION "  " + why;
    ImGui::GetWindowDrawList()->AddText(ImVec2(at.x + 8.0f, at.y + (size.y - ImGui::GetTextLineHeight()) * 0.5f), ui::ToU32(t.caution),
                                        ui::FitInMiddle(text, size.x - 16.0f).c_str());
}

}  // namespace

void SamplesCard::Leave() {
    play_when_read_ = false;
    if (playing_.empty()) return;
    if (const auto player = player_.lock(); player && player->Playing(playing_)) player->Stop();
    playing_.clear();
}

void SamplesCard::PlayOrStop(const Sample& sample) {
    const auto player = player_.lock();
    if (!player) return;
    const std::string id = SoundId(sample);
    if (player->Playing(id)) {
        player->Stop();
        return;
    }
    if (play_when_read_ && reading_ == sample.path) {
        play_when_read_ = false;
        return;
    }
    Leave();
    refused_.clear();
    const auto play = [this, id, name = sample.name] {
        const std::shared_ptr<const clip::Sound>& sound = reader_.Sound();
        const auto out = player_.lock();
        if (!sound || !out) return;
        if (!sound->error.empty() || !out->Play(sound->samples, sound->sample_rate, id))
            refused_ = name + ": " + (sound->error.empty() ? out->Error(id) : sound->error);
        else
            playing_ = id;
    };
    if (reading_ == sample.path && reader_.Sound()) {
        play();
        return;
    }
    reading_ = sample.path;
    play_when_read_ = true;
    reader_.Read(PathFromText(sample.path), [this, play] {
        if (std::exchange(play_when_read_, false)) play();
    });
}

void SamplesCard::MakePage(const std::string& folder, const WidgetResult& result, const Data& data) {
    preview_ = Preview::Value;
    for (const ColumnLook& look : data.looks)
        if (look.column == result.samples.show) preview_ = look.preview;
    std::string from = std::to_string(result.version) + '\n' + std::to_string(static_cast<int>(preview_)) + '\n' + folder + '\n' + data.source;
    for (const std::string& title : result.samples.titles)  // whether a click on it filters follows its role
        if (const ColumnContract* column = data.contract.Find(title)) from += '\n' + std::to_string(static_cast<int>(column->role));
    if (from == made_from_) return;
    made_from_ = std::move(from);
    SamplesSpec shown = result.samples;
    shown.folder = folder;
    page_ = SamplesOf(shown, *result.table, preview_, data.contract,
                      FilesOf(shown, data.table, data.source, ProjectManager::Instance().GetProjectRoot()));
    std::vector<std::string> files;
    for (const Sample& sample : page_.samples)
        if (!sample.path.empty() && sample.problem.empty()) files.push_back(sample.path);
    if (files != files_ || files.empty()) {
        Leave();
        refused_.clear();
    }
    if (preview_ == Preview::Sound) waves_.Show(files, data.set.empty() ? nullptr : GetSoundIndex(data.set));
    files_ = std::move(files);
}

bool SamplesCard::Draw(WidgetSpec& widget, const WidgetResult& result, const Data& data, const ImVec2& size, FilterState& filters) {
    drawn_at_ = ImGui::GetFrameCount();
    if (!result.table) return false;
    if (player_.expired()) player_ = DashboardLinks().player;
    if (std::exchange(read_again_, false)) {
        made_from_.clear();
        waves_.Forget();
        pictures_.reset();
        reading_.clear();
    }
    MakePage(widget.samples.folder, result, data);
    waves_.Take();
    if (pictures_) pictures_->Pump();
    const ui::Tokens& t = ui::CurrentTokens();
    const float footer = ui::ButtonHeight(ui::ButtonSize::Small) + ImGui::GetStyle().ItemSpacing.y;
    bool changed = false;
    if (ImGui::BeginChild("##page", ImVec2(size.x, std::max(1.0f, size.y - footer)), ImGuiChildFlags_None, ImGuiWindowFlags_NoBackground)) {
        const float width = ImGui::GetContentRegionAvail().x;
        if (std::exchange(turned_to_, result.samples.page) != result.samples.page) ImGui::SetScrollY(0.0f);
        if (page_.samples.empty()) ImGui::TextColored(t.text_dim, "No rows under these filters.");
        if (preview_ == Preview::Picture) {
            // As large as lets the whole page be seen.
            const float gap = ImGui::GetStyle().ItemSpacing.x, below = ImGui::GetTextLineHeight() + 2.0f * ImGui::GetStyle().ItemSpacing.y;
            const int count = static_cast<int>(page_.samples.size());
            float side = kSmallestPicture;
            for (int columns = 1; columns <= count; ++columns) {
                const float rows = std::ceil(static_cast<float>(count) / static_cast<float>(columns));
                side = std::max(side, std::min((width - gap * static_cast<float>(columns - 1)) / static_cast<float>(columns),
                                               ImGui::GetContentRegionAvail().y / rows - below));
            }
            side = std::floor(std::min({side, kLargestPicture, width}));
            const int columns = std::max(1, static_cast<int>((width + gap) / (side + gap)));
            for (int i = 0; i < count; ++i) {
                if (i % columns != 0) ImGui::SameLine(0.0f, gap);
                ImGui::PushID(i);
                ImGui::BeginGroup();
                changed = Picture(page_.samples[static_cast<size_t>(i)], side, widget.id, filters) || changed;
                ImGui::EndGroup();
                ImGui::PopID();
            }
        } else {
            // The names of a page take one column.
            float title = 0.0f;
            if (preview_ == Preview::Sound)
                for (const Sample& sample : page_.samples) title = std::max(title, ImGui::CalcTextSize(Shown(TitleText(sample)).c_str()).x);
            title = std::min(title + 1.0f, width * 0.4f);
            for (size_t i = 0; i < page_.samples.size(); ++i) {
                ImGui::PushID(static_cast<int>(i));
                changed = (preview_ == Preview::Sound ? Sound(page_.samples[i], width, title, data.for_picture, widget.id, filters)
                                                      : Words(page_.samples[i], width, widget.id, filters)) ||
                          changed;
                ImGui::PopID();
            }
        }
    }
    ImGui::EndChild();
    Footer(widget, result.samples, size.x, data.for_picture);
    return changed;
}

bool SamplesCard::Sound(const Sample& sample, float width, float title, bool for_picture, const std::string& widget_id, FilterState& filters) {
    const ui::Tokens& t = ui::CurrentTokens();
    const float gap = 10.0f;
    const ImVec2 at = ImGui::GetCursorScreenPos();
    const SoundFacts* facts = sample.problem.empty() ? waves_.Find(sample.path) : nullptr;
    const std::string& problem = facts ? facts->error : sample.problem;
    const auto player = player_.lock();
    const std::string id = SoundId(sample);
    const bool playing = player && player->Playing(id);
    float x = at.x;
    if (!for_picture) {
        ImGui::SetCursorScreenPos(ImVec2(x, at.y + (kRowHeight - kPlaySide) * 0.5f));
        const std::string why_not = !problem.empty() ? problem : player ? std::string() : std::string("Sounds cannot be played here");
        if (PlayCircle(playing, play_when_read_ && reading_ == sample.path, why_not)) PlayOrStop(sample);
        x += kPlaySide + gap;
    }
    ImGui::SetCursorScreenPos(ImVec2(x, at.y + (kRowHeight - ImGui::GetTextLineHeight()) * 0.5f));
    const bool changed = Title(sample, title, widget_id, filters);
    x += title + gap;
    const ImVec2 wave(std::max(1.0f, at.x + width - x), kRowHeight);
    ImGui::SetCursorScreenPos(ImVec2(x, at.y));
    ImGui::Dummy(wave);
    ui::Tooltip((problem.empty() ? sample.path : sample.path + "\n" + problem).c_str());
    ImGui::GetWindowDrawList()->AddRectFilled(ImVec2(x, at.y), ImVec2(x + wave.x, at.y + wave.y), ui::ToU32(t.bg_input), 4.0f);
    const ImVec2 inside(std::max(1.0f, wave.x - 8.0f), wave.y - 4.0f);
    if (!problem.empty()) Problem(problem, ImVec2(x, at.y), wave);
    else if (facts) DrawSmallWave(*facts, ImVec2(x + 4.0f, at.y + 2.0f), inside, playing ? player->Position() : -1.0);
    return changed;
}

bool SamplesCard::Picture(const Sample& sample, float side, const std::string& widget_id, FilterState& filters) {
    // As many as two pages of the most a page holds.
    if (!pictures_) pictures_ = std::make_unique<::gui::ImageThumbnails>(static_cast<int>(kLargestPicture), 2 * SamplesSpec::kMostPerPage);
    image_gallery::Row picture;
    if (sample.problem.empty()) picture.path = sample.path;
    picture.file = sample.name;
    std::string about = sample.path.empty() ? sample.problem : sample.path;
    if (!sample.problem.empty() || pictures_->Get(picture.path).failed) {
        picture.readable = false;
        about = sample.problem.empty() ? about + "\nIt is not there, or it is not a picture the Engine reads." : sample.problem;
    }
    ::gui::ThumbnailText text;
    text.tooltip = &about;
    ::gui::ThumbnailTile(*pictures_, picture, side, true, text, false);
    return Title(sample, side, widget_id, filters);
}

// A text under its title, or a row's values: a few lines, all of it on hover.
bool SamplesCard::Words(const Sample& sample, float width, const std::string& widget_id, FilterState& filters) {
    const ui::Tokens& t = ui::CurrentTokens();
    bool changed = false;
    if (!sample.titles.empty()) changed = Title(sample, width, widget_id, filters);
    std::string words = sample.words;
    if (preview_ == Preview::Value && !sample.values.empty()) {
        words.clear();
        for (const Sample::Value& value : sample.values)
            words += (words.empty() ? "" : "   ") + value.column + ": " + (value.text.empty() ? "(missing)" : value.text);
    } else if (words.empty()) {
        words = sample.titles.empty() ? "(empty)" : "";
    }
    if (!words.empty()) {
        const std::string text = Shown(words);
        const ImVec2 at = ImGui::GetCursorScreenPos();
        const float all = ImGui::CalcTextSize(text.c_str(), nullptr, false, width).y;
        const float height = std::min(all, static_cast<float>(kWordLines) * ImGui::GetTextLineHeight());
        ImGui::Dummy(ImVec2(width, height));
        if (all > height) ui::Tooltip(text.c_str());
        const ImVec4 room(at.x, at.y, at.x + width, at.y + height);
        ImGui::GetWindowDrawList()->AddText(ImGui::GetFont(), ImGui::GetFontSize(), at, ui::ToU32(sample.titles.empty() ? t.text : t.text_dim),
                                            text.c_str(), nullptr, width, &room);
    }
    ImGui::Dummy(ImVec2(1.0f, 2.0f));
    return changed;
}

void SamplesCard::Footer(WidgetSpec& widget, const SamplesSpec& shown, float width, bool for_picture) {
    const ui::Tokens& t = ui::CurrentTokens();
    SamplesSpec& s = widget.samples;
    ImGui::AlignTextToFramePadding();
    ImGui::TextColored(t.text_dim, "%s", PageText(shown, page_.matching, page_.samples.size()).c_str());
    const float buttons = 2.0f * ui::ButtonWidth(ICON_FA_CHEVRON_LEFT, ui::ButtonSize::Small) + ImGui::GetStyle().ItemSpacing.x;
    // Why nothing plays, else the order, in the room before the buttons.
    const std::string beside = !refused_.empty()    ? refused_
                               : shown.sort.empty() ? std::string()
                                                    : "by " + Shown(shown.sort) + (shown.descending ? ", highest first" : "");
    if (!beside.empty()) {
        ImGui::SameLine();
        const float room = width - buttons - (ImGui::GetCursorPosX() - ImGui::GetWindowContentRegionMin().x) - 12.0f;
        ImGui::TextColored(refused_.empty() ? t.text_faint : t.caution, "%s", room > 24.0f ? ui::FitInMiddle(beside, room).c_str() : "");
        ui::Tooltip(beside.c_str());
    }
    if (for_picture) return;
    if (!ui::SameLineRight(buttons, 0.0f)) ImGui::SameLine();
    if (ui::SecondaryButton(ICON_FA_CHEVRON_LEFT "##previous", s.page > 0, "This is the first page", ui::ButtonSize::Small)) --s.page;
    ImGui::SameLine();
    if (ui::SecondaryButton(ICON_FA_CHEVRON_RIGHT "##next", s.page + 1 < PagesOf(s, page_.matching), "This is the last page", ui::ButtonSize::Small))
        ++s.page;
}

}  // namespace cyxwiz::dashboard
