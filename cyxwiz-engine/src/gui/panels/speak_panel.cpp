#include "speak_panel.h"

#include "../../core/async_task_manager.h"
#include "../../core/file_dialogs.h"
#include "../../core/path_text.h"
#include "../../core/project_manager.h"
#include "../../core/training_manager.h"
#include "../icons.h"
#include "../ui_buttons.h"
#include "../ui_tokens.h"
#include "../ui_widgets.h"

#include <imgui.h>
#include <imgui_stdlib.h>

#include <algorithm>
#include <utility>

namespace cyxwiz {
namespace {

constexpr const char* kSoundId = "speak";  // the window's sound, to the player
constexpr const char* kDot = " \xC2\xB7 ";

// A block one tone away from the window, without an outline.
void BeginBlock(const char* id, ImVec2 size = ImVec2(0.0f, 0.0f)) {
    ImGui::PushStyleColor(ImGuiCol_ChildBg, ui::CurrentTokens().bg_window);
    ImGui::BeginChild(id, size,
                      size.y > 0.0f ? ImGuiChildFlags_AlwaysUseWindowPadding
                                    : ImGuiChildFlags_AutoResizeY | ImGuiChildFlags_AlwaysUseWindowPadding);
    ImGui::PopStyleColor();
}

void Wrapped(const ImVec4& colour, const std::string& text) {
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextColored(colour, "%s", text.c_str());
    ImGui::PopTextWrapPos();
}

}  // namespace

SpeakPanel::SpeakPanel(AudioPlayer& player) : Panel("Speak", false), player_(player) {}

SpeakPanel::~SpeakPanel() {
    if (player_.Playing(kSoundId)) player_.Stop();
}

void SpeakPanel::Open() {
    visible_ = true;
    TakeSessionModel();
    if (wanted_.empty() && !now_.facts) wanted_ = last_;
}

void SpeakPanel::TakeSessionModel() {
    const auto model = TrainingManager::Instance().GetActiveModelSnapshot().info;
    if (model && model->serial != seen_serial_) {
        seen_serial_ = model->serial;
        if (!model->checkpoint_path.empty()) {
            wanted_ = PathFromText(model->checkpoint_path);
            origin_ = model->origin == ActiveModelOrigin::TrainedInSession ? "trained in this session"
                                                                           : "loaded in this session";
        }
    }
}

void SpeakPanel::Leave() {
    if (player_.Playing(kSoundId)) player_.Stop();
    wanted_.clear();
    session_.Close();
    now_ = {};
    facts_.reset();
    result_.reset();
    samples_.reset();
    view_.SoundChanged();
    view_.MelChanged();
}

void SpeakPanel::ChooseModel() {
    std::string folder;
    if (ProjectManager::Instance().HasActiveProject()) folder = ProjectManager::Instance().GetCheckpointsPath();
    if (const auto chosen = FileDialogs::SelectFolder("A speech model's checkpoint or run folder",
                                                      folder.empty() ? nullptr : folder.c_str())) {
        wanted_ = PathFromText(*chosen);
        origin_.clear();
    }
}

void SpeakPanel::Follow() {
    // Left open and empty, it takes the model a training makes meanwhile.
    if (!now_.facts && wanted_.empty() && now_.job == SpeakSession::Job::None) TakeSessionModel();
    // Refused while Train or another job runs; then it is asked again.
    if (!wanted_.empty() && now_.job == SpeakSession::Job::None && session_.Load(wanted_).empty()) {
        last_ = std::exchange(wanted_, {});
        refused_.clear();
    }
    now_ = session_.Now();
    if (now_.facts != facts_) {
        facts_ = now_.facts;
        if (facts_) {
            name_ = speak::NameOf(facts_->checkpoint);
            facts_line_ = speak::FactsLine(*facts_) + kDot + "loaded, 2 checks passed";
            details_ = speak::Details(*facts_, now_.device);
            vocabulary_ = speak::VocabularyOf(*facts_);
            options_ = facts_->start;
            speaker_ = 0;
            speaker_filter_.clear();
        }
        CheckText();
    }
    if (now_.result != result_) {
        if (player_.Playing(kSoundId)) player_.Stop();
        result_ = now_.result;
        saved_.clear();
        if (result_) {
            samples_ = std::shared_ptr<const std::vector<float>>(result_, &result_->audio.samples);
            result_line_ = speak::ResultLine(result_->audio, result_->speaker);
            mel_caption_ = speak::MelCaption(result_->audio, facts_ ? facts_->mel.scale : audio::FeatureScale::Decibel);
        } else {
            samples_.reset();
        }
        view_.SoundChanged();
        view_.MelChanged();
    }
}

void SpeakPanel::CheckText() {
    check_ = facts_ ? speak::CheckText(text_, *facts_, vocabulary_) : speak::TextCheck{};
}

void SpeakPanel::Render() {
    if (!visible_) {
        if (std::exchange(open_, false)) Leave();
        return;
    }
    if (!std::exchange(open_, true) && wanted_.empty() && !now_.facts) Open();  // shown by a saved layout
    ImGui::SetNextWindowSize(ImVec2(1080.0f, 760.0f), ImGuiCond_FirstUseEver);
    if (ImGui::Begin(GetName(), &visible_)) {
        Follow();
        if (!facts_) {
            RenderEmpty();
        } else {
            RenderModelBar();
            if (details_open_) RenderDetails();
            // The settings beside the text and its sound; under them in a narrow window.
            const ImVec2 room = ImGui::GetContentRegionAvail();
            const float gap = ImGui::GetStyle().ItemSpacing.x;
            const float rail = std::clamp(room.x * 0.32f, 260.0f, 340.0f);
            const bool beside = room.x >= 620.0f;
            if (beside) ImGui::BeginChild("##speak_main", ImVec2(room.x - rail - gap, room.y));
            RenderText();
            if (now_.job == SpeakSession::Job::Speaking) RenderBusy();
            else if (!now_.speak_error.empty()) Wrapped(ui::CurrentTokens().error, now_.speak_error);
            RenderResult();
            if (beside) {
                ImGui::EndChild();
                ImGui::SameLine();
            }
            BeginBlock("##speak_settings", beside ? ImVec2(0.0f, room.y) : ImVec2(0.0f, 0.0f));
            RenderSettings();
            ImGui::EndChild();
        }
    }
    ImGui::End();
}

void SpeakPanel::RenderEmpty() {
    const auto& t = ui::CurrentTokens();
    const bool loading = now_.job == SpeakSession::Job::Loading;
    const float width = std::min(520.0f, ImGui::GetContentRegionAvail().x);
    ImGui::Dummy(ImVec2(0.0f, ImGui::GetContentRegionAvail().y * 0.25f));
    ImGui::SetCursorPosX(ImGui::GetCursorPosX() + std::max(0.0f, (ImGui::GetContentRegionAvail().x - width) * 0.5f));
    BeginBlock("##speak_empty", ImVec2(width, 0.0f));
    if (loading) {
        const auto stage = speak::StageOf(now_);
        ImGui::TextColored(t.text_bright, "Loading %s", speak::NameOf(now_.path).name.c_str());
        Wrapped(t.text_dim, stage.text);
        ui::ProgressLine(stage.fraction, t.running);
        ImGui::Spacing();
        if (ui::SecondaryButton("Cancel", !now_.stopping, "Stopping")) session_.Cancel();
    } else {
        ImGui::TextColored(t.text_bright, "No speech model loaded");
        if (!wanted_.empty()) {
            const std::string busy = SpeakSession::DeviceBusy();
            Wrapped(t.text_dim, speak::NameOf(wanted_).name + " loads when the device is free" +
                                    (busy.empty() ? "." : ": " + busy + "."));
        } else if (!now_.load_error.empty()) {
            Wrapped(t.warning, speak::NameOf(now_.path).name + ": " + now_.load_error);
        }
        Wrapped(t.text_dim,
                "Choose the folder of a run, or of one of its checkpoints, that trained a text to speech graph "
                "with a Length Regulator on Predicted durations.");
        ImGui::Spacing();
        if (ui::PrimaryButton("Choose a model...")) ChooseModel();
    }
    ImGui::EndChild();
}

void SpeakPanel::RenderModelBar() {
    const auto& t = ui::CurrentTokens();
    BeginBlock("##speak_bar");
    ImGui::TextColored(t.text_bright, "%s", name_.name.c_str());
    std::string from = origin_;
    if (!name_.kind.empty()) from += (from.empty() ? "" : kDot) + name_.kind;
    if (!from.empty()) {
        ui::FlowRow row;
        row.first = false;
        row.Next(ImGui::CalcTextSize(from.c_str()).x);
        ImGui::TextColored(t.text_dim, "%s", from.c_str());
    }
    const bool busy = now_.job != SpeakSession::Job::None;
    const std::string status =
        busy ? std::string(now_.stopping ? "Stopping" : "Generating") : "Ready on " + now_.device;
    const char* change = "Change model...";
    const char* details = details_open_ ? "Hide details" : "Details";
    ui::SameLineRight(ui::ChipWidth(status.c_str()) + ui::ButtonWidth(change, ui::ButtonSize::Small) +
                      ImGui::CalcTextSize(details).x + 24.0f);
    ui::Chip(status.c_str(), busy ? t.running : t.success);
    ImGui::SameLine(0.0f, 12.0f);
    if (ui::SecondaryButton(change, !busy, "Generating; Cancel first")) ChooseModel();
    ImGui::SameLine(0.0f, 12.0f);
    if (ui::LinkButton(details)) details_open_ = !details_open_;
    Wrapped(t.text_dim, facts_line_);
    if (!wanted_.empty()) {
        const std::string blocked = SpeakSession::DeviceBusy();
        Wrapped(t.warning, speak::NameOf(wanted_).name + " loads when the device is free" +
                               (blocked.empty() ? "." : ": " + blocked + "."));
    }
    ImGui::EndChild();
    ImGui::Spacing();
}

void SpeakPanel::RenderDetails() {
    const auto& t = ui::CurrentTokens();
    BeginBlock("##speak_details");
    std::vector<ui::KeyValue> rows;
    for (const auto& fact : details_) rows.push_back({fact.key, fact.value});
    ui::KeyValueTable("##speak_facts", rows, 2, true);
    for (const char* check :
         {"The stored weights fit the stored graph", "The Mel's settings can be turned back into sound"}) {
        ImGui::TextColored(t.success, ICON_FA_CIRCLE_CHECK);
        ImGui::SameLine();
        ImGui::TextUnformatted(check);
    }
    const std::string folder = PathText(facts_->checkpoint);
    ui::TextWrapAnywhere(folder, t.text_dim);
    if (ui::LinkButton("Copy path")) ImGui::SetClipboardText(folder.c_str());
    ImGui::Spacing();
    ui::FieldLabel("Griffin-Lim momentum");
    ui::NumberFieldOptions momentum;
    momentum.min = 0.0;
    momentum.max = 0.999;
    momentum.step = 0.01;
    momentum.format = "%.3f";
    momentum.hint =
        "How much of each step carries into the next. Higher settles in fewer iterations; 0 is the plain method.";
    ui::NumberField("##momentum", &options_.momentum, momentum);
    ui::FieldLabel("Mel refinement steps");
    ui::NumberField("##refine", &options_.refine_steps, 0, 1000, 10, 80.0f,
                    "Steps that fit a full spectrum to the Mel before Griffin-Lim. 0 keeps the first estimate.");
    ImGui::EndChild();
    ImGui::Spacing();
}

void SpeakPanel::RenderText() {
    const auto& t = ui::CurrentTokens();
    BeginBlock("##speak_text");
    ImGui::TextColored(t.text_dim, "Text to speak");
    if (ImGui::InputTextMultiline("##text", &text_, ImVec2(-1.0f, ImGui::GetTextLineHeight() * 3.6f))) CheckText();
    const bool wrong = check_.characters > facts_->max_characters || !check_.unknown.empty();
    Wrapped(wrong ? t.warning : t.text_faint,
            check_.line.empty() ? "A character the model does not know is named here before Generate, not skipped."
                                : check_.line);
    ImGui::Spacing();
    if (!facts_->speakers.empty()) RenderSpeakers();

    const char* generate = "Generate";
    const bool speaking = now_.job == SpeakSession::Job::Speaking;
    const float width = std::max(ui::ButtonWidth(generate, ui::ButtonSize::Regular),
                                 ui::ButtonWidth("Cancel", ui::ButtonSize::Regular));
    if (!facts_->speakers.empty()) ui::SameLineRight(width);
    if (speaking) {
        if (ui::SecondaryButton("Cancel", !now_.stopping, "Stopping", ui::ButtonSize::Regular, width))
            session_.Cancel();
    } else {
        const std::string blocker = speak::GenerateBlocker(now_, check_, SpeakSession::DeviceBusy());
        if (ui::PrimaryButton(generate, blocker.empty(), blocker.c_str(), ui::ButtonSize::Regular, width)) {
            const std::string speaker = facts_->speakers.empty() ? std::string() : facts_->speakers.at(speaker_);
            refused_ = session_.Speak(text_, speaker, options_);
        }
    }
    if (!refused_.empty()) Wrapped(t.warning, refused_);
    ImGui::EndChild();
    ImGui::Spacing();
}

void SpeakPanel::RenderSpeakers() {
    const auto& t = ui::CurrentTokens();
    const auto& speakers = facts_->speakers;
    ImGui::AlignTextToFramePadding();
    ImGui::TextColored(t.text_dim, "Speaker");
    ImGui::SameLine();
    if (speakers.size() <= speak::kSpeakersSideBySide) {
        std::vector<const char*> labels;
        for (const auto& speaker : speakers) labels.push_back(speaker.c_str());
        ui::SegmentedControl("##speaker", labels.data(), static_cast<int>(labels.size()), &speaker_);
    } else {
        ImGui::SetNextItemWidth(220.0f);
        if (ImGui::BeginCombo("##speaker", speakers.at(speaker_).c_str())) {
            if (ImGui::IsWindowAppearing()) {
                speaker_filter_.clear();
                ImGui::SetKeyboardFocusHere();
            }
            ImGui::SetNextItemWidth(-1.0f);
            ImGui::InputTextWithHint("##filter", "Search", &speaker_filter_);
            const ImGuiTextFilter filter(speaker_filter_.c_str());
            for (size_t i = 0; i < speakers.size(); ++i) {
                if (!filter.PassFilter(speakers[i].c_str())) continue;
                ImGui::PushID(static_cast<int>(i));
                if (ImGui::Selectable(speakers[i].c_str(), speaker_ == static_cast<int>(i)))
                    speaker_ = static_cast<int>(i);
                ImGui::PopID();
            }
            ImGui::EndCombo();
        }
    }
    ui::Tooltip("The speakers the model was trained on, from its checkpoint.");
}

void SpeakPanel::RenderBusy() {
    const auto& t = ui::CurrentTokens();
    const auto stage = speak::StageOf(now_);
    BeginBlock("##speak_busy");
    ImGui::TextUnformatted(stage.text.c_str());
    ui::ProgressLine(stage.fraction, t.running);
    Wrapped(t.text_faint, "The Engine stays usable meanwhile; Cancel stops it.");
    ImGui::EndChild();
    ImGui::Spacing();
}

void SpeakPanel::RenderResult() {
    const auto& t = ui::CurrentTokens();
    if (!result_) {
        if (now_.job == SpeakSession::Job::None)
            Wrapped(t.text_faint, "The speech appears here: its waveform, its Mel spectrogram, Play and Save WAV.");
        return;
    }
    SoundView::PlayRow(player_, kSoundId, samples_, result_->audio.sample_rate);
    const char* save = "Save WAV...";
    ui::FlowRow row;
    row.first = false;
    row.Next(ImGui::CalcTextSize(result_line_.c_str()).x);
    Wrapped(t.text, result_line_);
    ui::SameLineRight(ui::ButtonWidth(save, ui::ButtonSize::Regular));
    if (ui::SecondaryButton(save, !saving_, "Saving", ui::ButtonSize::Regular)) SaveWav();
    if (!saved_.empty()) Wrapped(saved_wrong_ ? t.error : t.text_dim, saved_);
    ImGui::Spacing();
    const double length = static_cast<double>(result_->audio.samples.size()) / result_->audio.sample_rate;
    ui::CardTitle("Waveform", "scaled to its peak");
    view_.Waveform(result_->peaks, length, player_.Playing(kSoundId) ? player_.Position() : -1.0, 130.0f);
    ImGui::Spacing();
    ui::CardTitle("Mel spectrogram the model made", mel_caption_.c_str());
    view_.MelImage(result_->mel, 150.0f);
}

void SpeakPanel::RenderSettings() {
    const auto& t = ui::CurrentTokens();
    ImGui::TextColored(t.text_bright, "Settings");
    Wrapped(t.text_faint, "Read from the model's checkpoint; a change here is for this window only.");
    ImGui::Spacing();
    ui::FieldLabel("Speed");
    ui::NumberFieldOptions speed;
    speed.min = facts_->min_speed;
    speed.max = facts_->max_speed;
    speed.step = 0.1;
    speed.hint = "Divides the durations the model predicts: 2 is twice as fast, 0.5 half as fast.";
    ui::NumberField("##speed", &options_.speed, speed);
    if (facts_->predicts_pitch) {
        ui::FieldLabel("Pitch (semitones)");
        ui::NumberFieldOptions pitch;
        pitch.min = -kMaxPitchShift;
        pitch.max = kMaxPitchShift;
        pitch.step = 1.0;
        pitch.format = "%g";
        pitch.hint = "Moves the voice up or down.\n12 is one octave; 0 is the voice as the model speaks it.\n"
                     "Far from 0 it sounds less natural: the model never heard those pitches.";
        ui::NumberField("##pitch", &options_.pitch_semitones, pitch);
    }
    ImGui::Spacing();
    ui::SettingsSection("Sound from the Mel");
    Wrapped(t.text, "Griffin-Lim" + std::string(kDot) + Counted(options_.griffin_lim_steps, "iteration"));
    Wrapped(t.text_faint, "Built in, no extra model. Clear but buzzy.");
    ui::FieldLabel("Iterations");
    ui::NumberField("##iterations", &options_.griffin_lim_steps, 0, 1000, 8, 80.0f,
                    "More iterations sound cleaner and take longer.");
    ImGui::Spacing();
    ui::SettingsSection("Repeat");
    Wrapped(t.text_faint,
            "The same text, speaker and settings give the same sound: Griffin-Lim starts from a fixed phase.");
    ImGui::Spacing();
    Wrapped(t.text_faint, "Nothing is saved unless you press Save WAV.");
}

void SpeakPanel::SaveWav() {
    // The system's dialog asks before a file that exists is chosen.
    const auto chosen = FileDialogs::SaveFile("Save the speech", {{"WAV audio", "wav"}}, nullptr, "speech.wav");
    if (!chosen) return;
    saving_ = true;
    auto written = std::make_shared<AudioWriteResult>();
    const std::filesystem::path file = PathFromText(*chosen);
    AsyncTaskManager::Instance().RunAsync(
        "Saving a WAV file",
        [written, file, spoken = result_](LambdaTask& task) {
            *written = AudioProcessing::WriteAudioFile(file, spoken->audio.samples, spoken->audio.sample_rate);
            if (!written->valid) task.MarkFailed(written->error_message);
        },
        nullptr,
        [this, written, file](bool, const std::string&) {
            saving_ = false;
            saved_wrong_ = !written->valid;
            saved_ = speak::SavedText(*written, file);
        },
        alive_);
}

}  // namespace cyxwiz
