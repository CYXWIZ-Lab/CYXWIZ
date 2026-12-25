#include "compare_panel.h"

#include "../../core/path_text.h"
#include "../icons.h"
#include "../pair_scores_view.h"
#include "../ui_buttons.h"
#include "../ui_fonts.h"
#include "../ui_tokens.h"
#include "../ui_widgets.h"

#include <imgui.h>

#include <algorithm>
#include <limits>
#include <utility>

namespace cyxwiz {
namespace {

constexpr float kWaveformHeight = 56.0f;
constexpr float kChartHeight = 150.0f;
// Two lists side by side need this much each; else one is under the other.
constexpr float kListWidth = 230.0f;

}  // namespace

ComparePanel::ComparePanel(AudioPlayer& player)
    : ModelWindow("Compare Voices",
                  {"No speaker model loaded", "A speaker model's checkpoint or run folder",
                   "Choose the folder of a run, or of one of its checkpoints, that trained a graph to tell people "
                   "apart: a Pair Metrics node reads the layer before its class outputs.",
                   "Comparing"},
                  ImVec2(1080.0f, 700.0f)),
      player_(player) {}

ComparePanel::~ComparePanel() { StopPlaying(); }

double ComparePanel::Row::Seconds() const {
    const auto& read = sound.Sound();
    // The file's own length; of a file whose header does not say it, what was read.
    if (recording.Seconds() >= 0.0 || !read || read->cut) return recording.Seconds();
    return read->Seconds();
}

void ComparePanel::StopPlaying() {
    for (const Rows* rows : {&voice1_, &voice2_})
        for (const auto& row : *rows)
            if (player_.Playing(row->id)) player_.Stop();
}

std::vector<compare::Listed> ComparePanel::ListOf(const Rows& rows) {
    std::vector<compare::Listed> list;
    for (const auto& row : rows) list.push_back({&row->recording, row->Seconds()});
    return list;
}

void ComparePanel::Closed() {
    // The recordings stay for the next opening; what the model said of them goes with it.
    StopPlaying();
    now_ = {};
    facts_.reset();
    result_.reset();
    threshold_.reset();
    refused_.clear();
    answer_ = {};
    chart_ = {};
}

ModelWindowSession::State ComparePanel::Follow() {
    now_ = session_.Now();
    const bool other_model = now_.facts != facts_;
    if (other_model) {
        facts_ = now_.facts;
        refused_.clear();
        if (facts_) {
            ShowModel(compare::Describe(*facts_, now_.device));
            sample_rate_ = compare::SampleRateText(*facts_);
            better_ = compare::BetterAnswersTexts(*facts_);
            threshold_ = compare::TestThreshold(*facts_);
            typed_ = threshold_.value_or(std::numeric_limits<double>::quiet_NaN());
        }
    }
    if (other_model || now_.result != result_) {
        result_ = now_.result;
        Judge();
    }
    busy_ = now_.job != CompareSession::Job::None ? std::string() : CompareSession::DeviceBusy();
    // What was wrong with recordings that are gone from the lists.
    if (!(asked_ == voices_)) now_.run_error.clear();
    return now_;
}

void ComparePanel::Judge() {
    if (!facts_) return;
    threshold_texts_ = compare::ThresholdTexts(*facts_, threshold_);
    how_sure_ = compare::HowSureTexts(*facts_, threshold_);
    answer_ = compare::AnswerOf(result_.get(), voices_, *facts_, threshold_);
    chart_ = compare::ChartOf(*facts_, threshold_, answer_, result_ ? result_->score : 0.0);
}

void ComparePanel::ListsChanged() {
    voices_ = {};
    for (const auto& row : voice1_) voices_.voice1.push_back(row->recording.file);
    for (const auto& row : voice2_) voices_.voice2.push_back(row->recording.file);
    refused_.clear();
    Judge();
}

void ComparePanel::Take(int voice, bool replace) {
    const auto files = ChooseRecordings(voice == 1 ? "Add recordings of Voice 1" : "Choose recordings for Voice 2");
    if (files.empty()) return;
    Rows& rows = voice == 1 ? voice1_ : voice2_;
    TwoVoices held = voices_;
    auto& own = voice == 1 ? held.voice1 : held.voice2;
    if (replace) own.clear();
    Rows taken;
    std::string& not_taken = not_taken_[voice - 1];
    not_taken.clear();
    for (const auto& file : files) {
        if (const std::string why = compare::NotTaken(held, voice, file); !why.empty()) {
            not_taken += (not_taken.empty() ? "" : " ") + why;
            continue;
        }
        own.push_back(file);
        auto row = std::make_unique<Row>();
        row->recording = clip::ReadRecording(file);
        row->id = "compare_voices/" + std::to_string(next_row_++);
        if (row->recording.error.empty()) {
            SoundView* view = &row->view;  // lives as long as the reader beside it
            row->sound.Read(file, [view] { view->SoundChanged(); });
        }
        taken.push_back(std::move(row));
    }
    if (taken.empty()) return;  // what is there stays
    if (replace) {
        for (const auto& row : rows)
            if (player_.Playing(row->id)) player_.Stop();
        rows.clear();
    }
    for (auto& row : taken) rows.push_back(std::move(row));
    ListsChanged();
}

void ComparePanel::RenderMain() {
    const auto& t = ui::CurrentTokens();
    const float gap = t.space_lg;
    const float room = ImGui::GetContentRegionAvail().x;
    const bool beside = room >= 2.0f * kListWidth + gap;
    const float width = beside ? (room - gap) * 0.5f : room;
    for (const int voice : {1, 2}) {
        if (voice == 2 && beside) ImGui::SameLine(0.0f, gap);
        ImGui::PushID(voice);
        ImGui::BeginChild("##voice", ImVec2(width, 0.0f), ImGuiChildFlags_AutoResizeY);
        RenderVoice(voice);
        ImGui::EndChild();
        ImGui::PopID();
    }
    ImGui::Spacing();
    const auto voice1 = ListOf(voice1_), voice2 = ListOf(voice2_);
    if (RunButton("Compare", compare::CompareBlocker(now_, voice1, voice2, busy_))) {
        asked_ = voices_;
        refused_ = session_.Compare(asked_);
    }
    if (!refused_.empty()) Wrapped(t.warning, refused_);
    if (const std::string note = compare::ShortRecordingsNote(voice1, voice2); !note.empty())
        Wrapped(t.text_dim, note);
    ImGui::Spacing();
    RenderRun();
    RenderAnswer();
}

void ComparePanel::RenderVoice(int voice) {
    const auto& t = ui::CurrentTokens();
    ImGui::AlignTextToFramePadding();
    ImGui::TextColored(t.text_bright, "Voice %d", voice);
    // Voice 1 gathers recordings of a person, Voice 2 is what is asked about.
    const char* button = voice == 1 ? "Add..." : "Choose...";
    ui::SameLineRight(ui::ButtonWidth(button, ui::ButtonSize::Regular));
    if (ui::SecondaryButton(button, true, nullptr, ui::ButtonSize::Regular)) Take(voice, voice == 2);
    ui::Tooltip(voice == 1 ? "One or more recordings of the person you know. Each is added to the list."
                           : "The recording to compare with Voice 1, or several of one person. They take the place of "
                             "what is there.");
    if (const std::string& why = not_taken_[voice - 1]; !why.empty()) Wrapped(t.warning, why);
    Rows& rows = voice == 1 ? voice1_ : voice2_;
    if (rows.empty())
        Wrapped(t.text_faint, voice == 1 ? "Recordings of the person you know." : "The recording you ask about.");
    for (size_t i = 0; i < rows.size(); ++i) {
        ImGui::PushID(rows[i]->id.c_str());
        const bool stays = RenderRow(*rows[i]);
        ImGui::PopID();
        if (stays) continue;
        if (player_.Playing(rows[i]->id)) player_.Stop();
        rows.erase(rows.begin() + static_cast<std::ptrdiff_t>(i));
        not_taken_[voice - 1].clear();
        ListsChanged();
        break;  // the rest is drawn in the next frame
    }
}

bool ComparePanel::RenderRow(Row& row) {
    const auto& t = ui::CurrentTokens();
    const std::shared_ptr<const clip::Sound> sound = row.sound.Sound();
    const bool heard = sound && sound->error.empty();
    SoundView::PlayButton(player_, row.id, heard ? sound->samples : nullptr, heard ? sound->sample_rate : 0, true);
    ImGui::SameLine();
    // The name takes what the length and the cross leave, cut off when it is longer.
    const std::string length = row.Seconds() >= 0.0 ? SoundLengthText(row.Seconds()) : std::string();
    const float spacing = ImGui::GetStyle().ItemSpacing.x;
    const float right = ImGui::CalcTextSize(length.c_str()).x +
                        ui::ButtonWidth(ICON_FA_XMARK, ui::ButtonSize::Small) + 2.0f * spacing;
    const float width = std::max(30.0f, ImGui::GetContentRegionAvail().x - right);
    const float height = ImGui::GetFrameHeight();
    const ImVec2 at = ImGui::GetCursorScreenPos();
    ImGui::Dummy(ImVec2(width, height));
    std::string about = PathText(row.recording.file);
    if (!row.recording.facts.empty()) about += "\n" + row.recording.facts;
    if (sound && sound->cut) about += "\nThe first " + std::to_string(clip::kShownSeconds) + " seconds are shown and played.";
    ui::Tooltip(about.c_str());
    const float line = at.y + (height - ImGui::GetTextLineHeight()) * 0.5f;
    ImDrawList* draw = ImGui::GetWindowDrawList();
    draw->PushClipRect(at, ImVec2(at.x + width, at.y + height), true);
    draw->AddText(ImVec2(at.x, line), ui::ToU32(t.text), row.recording.name.c_str());
    draw->PopClipRect();
    if (!length.empty()) {
        ImGui::SameLine();
        ImGui::AlignTextToFramePadding();
        ImGui::TextColored(t.text_dim, "%s", length.c_str());
    }
    ImGui::SameLine();
    const bool out = ui::GhostButton(ICON_FA_XMARK);
    ui::Tooltip("Take it out of the list. The file stays.");
    const std::string& error = !row.recording.error.empty() || !sound ? row.recording.error : sound->error;
    if (!error.empty()) {
        Wrapped(t.warning, error);
    } else if (sound) {
        row.view.Waveform(sound->peaks, sound->Seconds(), player_.Playing(row.id) ? player_.Position() : -1.0,
                          kWaveformHeight, false);
        if (const std::string failed = player_.Error(row.id); !failed.empty()) Wrapped(t.error, failed);
    } else {
        // The picture's room, so nothing below moves when it comes.
        const ImVec2 p = ImGui::GetCursorScreenPos();
        const ImVec2 size(std::max(ImGui::GetContentRegionAvail().x, 1.0f), kWaveformHeight);
        ImGui::Dummy(size);
        draw->AddRectFilled(p, ImVec2(p.x + size.x, p.y + size.y), ui::ToU32(t.plot_bg), 4.0f);
    }
    return !out;
}

void ComparePanel::RenderAnswer() {
    const auto& t = ui::CurrentTokens();
    using Kind = compare::Answer::Kind;
    if (answer_.kind != Kind::Nothing) {
        float headline = 0.0f;
        {
            ui::FontScope big(ui::Font::Heading);
            headline = ImGui::GetTextLineHeight();
            ImGui::TextColored(answer_.kind == Kind::Same        ? t.success
                               : answer_.kind == Kind::Different ? t.caution
                                                                 : t.text_bright,
                               "%s", answer_.headline.c_str());
        }
        ui::FlowRow row;
        row.first = false;
        if (!row.Next(ImGui::CalcTextSize(answer_.line.c_str()).x))
            ImGui::SetCursorPosY(ImGui::GetCursorPosY() + (headline - ImGui::GetTextLineHeight()) * 0.5f);
        ImGui::TextColored(t.text_dim, "%s", answer_.line.c_str());
        ImGui::Spacing();
    } else if (!answer_.outdated.empty() && now_.job == CompareSession::Job::None) {
        Wrapped(t.warning, answer_.outdated);
    } else if (now_.job == CompareSession::Job::None) {
        Wrapped(t.text_faint, "The answer appears here: the same person or different people, and how alike the two are.");
    }
    if (chart_.Empty()) return;
    pair_scores_view::Plot("##test_pairs", chart_, kChartHeight);
    pair_scores_view::Key(chart_);
}

void ComparePanel::RenderSide() {
    const auto& t = ui::CurrentTokens();
    ImGui::TextColored(t.text_bright, "Settings");
    ui::FieldLabel("Threshold");
    ui::NumberFieldOptions field;
    field.min = facts_->cosine ? -1.0 : 0.0;
    field.max = facts_->cosine ? 1.0 : 1e6;
    field.step = 0.01;
    field.format = facts_->cosine ? "%.2f" : "%.3g";
    field.hint = facts_->cosine ? "Two voices that score this or more are one person"
                                : "Two voices that are this far apart or less are one person";
    if (ui::NumberField("##threshold", &typed_, field)) {
        threshold_ = typed_;
        Judge();
    }
    if (const auto own = compare::TestThreshold(*facts_); own && threshold_ != own) {
        ImGui::SameLine();
        const std::string back = "Back to " + compare::ScoreText(*own, facts_->cosine);
        if (ui::LinkButton(back.c_str())) {
            threshold_ = own;
            typed_ = *own;
            Judge();
        }
        ui::Tooltip("The threshold of the model's Test");
    }
    const auto paragraphs = [&](const std::vector<std::string>& texts) {
        for (const std::string& text : texts) Wrapped(t.text_faint, text);
        ImGui::Spacing();
    };
    paragraphs(threshold_texts_);
    ui::SettingsSection("How sure");
    paragraphs(how_sure_);
    ui::SettingsSection("Better answers");
    paragraphs(better_);
    ui::SettingsSection("Sample rate");
    paragraphs({sample_rate_});
}

}  // namespace cyxwiz
