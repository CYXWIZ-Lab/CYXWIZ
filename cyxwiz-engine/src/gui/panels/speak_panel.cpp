#include "speak_panel.h"

#include "../ui_buttons.h"
#include "../ui_tokens.h"
#include "../ui_widgets.h"

#include <imgui.h>
#include <imgui_stdlib.h>

#include <algorithm>
#include <vector>

namespace cyxwiz {
namespace {

constexpr const char* kSoundId = "speak";  // the window's sound, to the player
constexpr const char* kDot = " \xC2\xB7 ";

}  // namespace

SpeakPanel::SpeakPanel(AudioPlayer& player)
    : ModelWindow("Speak",
                  {"No speech model loaded", "A speech model's checkpoint or run folder",
                   "Choose the folder of a run, or of one of its checkpoints, that trained a text to speech graph "
                   "with a Length Regulator on Predicted durations.",
                   "Generating"},
                  ImVec2(1080.0f, 760.0f)),
      player_(player) {}

SpeakPanel::~SpeakPanel() {
    if (player_.Playing(kSoundId)) player_.Stop();
}

void SpeakPanel::Closed() {
    if (player_.Playing(kSoundId)) player_.Stop();
    now_ = {};
    facts_.reset();
    result_.reset();
    samples_.reset();
    view_.SoundChanged();
    view_.MelChanged();
}

ModelWindowSession::State SpeakPanel::Follow() {
    now_ = session_.Now();
    if (now_.facts != facts_) {
        facts_ = now_.facts;
        refused_.clear();
        if (facts_) {
            ShowModel(speak::Describe(*facts_, now_.device));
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
        saver_.Clear();
        if (result_) {
            samples_ = SoundView::Samples(result_, &result_->audio.samples);
            result_line_ = speak::ResultLine(result_->audio, result_->speaker);
            mel_caption_ = speak::MelCaption(result_->audio, facts_ ? facts_->mel.scale : audio::FeatureScale::Decibel);
        } else {
            samples_.reset();
        }
        view_.SoundChanged();
        view_.MelChanged();
    }
    return now_;
}

void SpeakPanel::CheckText() {
    check_ = facts_ ? speak::CheckText(text_, *facts_, vocabulary_) : speak::TextCheck{};
}

void SpeakPanel::RenderMain() {
    RenderText();
    RenderRun();
    RenderResult();
}

void SpeakPanel::RenderMoreDetails() {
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
    if (!facts_->speakers.empty()) ui::SameLineRight(RunButtonWidth(generate));
    if (RunButton(generate, speak::GenerateBlocker(now_, check_, SpeakSession::DeviceBusy()))) {
        const std::string speaker = facts_->speakers.empty() ? std::string() : facts_->speakers.at(speaker_);
        refused_ = session_.Speak(text_, speaker, options_);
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

void SpeakPanel::RenderResult() {
    const auto& t = ui::CurrentTokens();
    if (!result_) {
        if (now_.job == SpeakSession::Job::None)
            Wrapped(t.text_faint, "The speech appears here: its waveform, its Mel spectrogram, Play and Save WAV.");
        return;
    }
    SoundView::PlayRow(player_, kSoundId, samples_, result_->audio.sample_rate);
    ui::FlowRow row;
    row.first = false;
    row.Next(ImGui::CalcTextSize(result_line_.c_str()).x);
    Wrapped(t.text, result_line_);
    saver_.Button("Save the speech", "speech.wav", samples_, result_->audio.sample_rate);
    saver_.RenderResult();
    ImGui::Spacing();
    const double length = static_cast<double>(result_->audio.samples.size()) / result_->audio.sample_rate;
    ui::CardTitle("Waveform", "scaled to its peak");
    view_.Waveform(result_->peaks, length, player_.Playing(kSoundId) ? player_.Position() : -1.0, 130.0f);
    ImGui::Spacing();
    ui::CardTitle("Mel spectrogram the model made", mel_caption_.c_str());
    view_.MelImage(result_->mel, 150.0f);
}

void SpeakPanel::RenderSide() {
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

}  // namespace cyxwiz
