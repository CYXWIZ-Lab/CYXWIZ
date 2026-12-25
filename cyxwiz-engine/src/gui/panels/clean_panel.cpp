#include "clean_panel.h"

#include "../../core/path_text.h"
#include "../ui_buttons.h"
#include "../ui_tokens.h"
#include "../ui_widgets.h"

#include <imgui.h>

#include <algorithm>
#include <utility>

namespace cyxwiz {
namespace {

constexpr const char* kSoundId = "clean";  // the window's sound, to the player
constexpr float kWaveformHeight = 84.0f;
constexpr float kSpectrumHeight = 100.0f;
// A changed wish is usually over before it could be read: only one that takes
// longer than this shows its progress.
constexpr double kQuietSeconds = 0.4;

// A chosen file and its facts on the tone of a field, and the button after it.
// True when the button is pressed.
bool FileRow(const char* label, const clip::Recording* recording, const char* button) {
    const auto& t = ui::CurrentTokens();
    ImGui::TextColored(t.text_dim, "%s", label);
    const float height = ImGui::GetFrameHeight(), pad = ImGui::GetStyle().FramePadding.x;
    const float width = std::max(80.0f, ImGui::GetContentRegionAvail().x - ImGui::GetStyle().ItemSpacing.x -
                                            ui::ButtonWidth(button, ui::ButtonSize::Regular));
    const ImVec2 p = ImGui::GetCursorScreenPos(), end(p.x + width, p.y + height);
    ImGui::Dummy(ImVec2(width, height));
    ImDrawList* draw = ImGui::GetWindowDrawList();
    draw->AddRectFilled(p, end, ui::ToU32(t.bg_input), ImGui::GetStyle().FrameRounding);
    draw->PushClipRect(ImVec2(p.x + pad, p.y), ImVec2(end.x - pad, end.y), true);
    const float y = p.y + (height - ImGui::GetTextLineHeight()) * 0.5f;
    // Its facts are read whole: a long name gives way.
    const float facts = recording ? ImGui::CalcTextSize(recording->facts.c_str()).x + 12.0f : 0.0f;
    const std::string name =
        recording ? ui::FitInMiddle(recording->name, std::max(60.0f, width - 2.0f * pad - facts)) : "None";
    draw->AddText(ImVec2(p.x + pad, y), ui::ToU32(recording ? t.text_bright : t.text_faint), name.c_str());
    if (recording)
        draw->AddText(ImVec2(p.x + pad + ImGui::CalcTextSize(name.c_str()).x + 12.0f, y), ui::ToU32(t.text_dim),
                      recording->facts.c_str());
    draw->PopClipRect();
    if (recording) ui::Tooltip(PathText(recording->file).c_str());
    ImGui::SameLine();
    ImGui::PushID(label);
    const bool pressed = ui::SecondaryButton(button, true, nullptr, ui::ButtonSize::Regular);
    ImGui::PopID();
    if (recording && !recording->error.empty()) {
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextColored(t.warning, "%s", recording->error.c_str());
        ImGui::PopTextWrapPos();
    }
    return pressed;
}

}  // namespace

CleanPanel::CleanPanel(AudioPlayer& player)
    : ModelWindow("Clean a Recording",
                  {"No noise removal model loaded", "A noise removal model's checkpoint or run folder",
                   "Choose the folder of a run, or of one of its checkpoints, that trained a noise removal graph: a "
                   "loss compares the sound it gives with the clean clip.",
                   "Cleaning"},
                  ImVec2(1080.0f, 830.0f)),
      player_(player) {}

CleanPanel::~CleanPanel() {
    if (player_.Playing(kSoundId)) player_.Stop();
}

void CleanPanel::Closed() {
    now_ = {};
    working_ = changing_ = clean_pressed_ = false;
    facts_.reset();
    TakeResult();
}

CleanWish CleanPanel::Wish() const {
    CleanWish wish;
    wish.noise_left = noise_left_;
    if (clean_ && clean_->error.empty()) wish.clean_recording = clean_->file;
    return wish;
}

ModelWindowSession::State CleanPanel::Follow() {
    now_ = session_.Now();
    if (now_.facts != facts_) {
        facts_ = now_.facts;
        refused_.clear();
        if (facts_) {
            ShowModel(clean::Describe(*facts_, now_.device));
            long_recordings_ = clean::LongRecordingsText(*facts_);
        }
    }
    if (now_.result != result_) TakeResult();
    const bool worked = std::exchange(working_, now_.job != CleanSession::Job::None);
    if (!working_) changing_ = false;
    if (worked && !working_) refused_.clear();
    // Another noise level or clean recording for what is shown. Refused while
    // Train or another job runs; then it is asked again.
    const bool shown = result_ && recording_ && result_->recording->file == recording_->file;
    if (const CleanWish wish = Wish(); shown && !working_ && !(wish == asked_) && session_.Change(wish).empty()) {
        asked_ = wish;
        working_ = changing_ = true;
        changed_at_ = ImGui::GetTime();
    }
    busy_ = working_ ? std::string() : CleanSession::DeviceBusy();
    if (changing_ && ImGui::GetTime() - changed_at_ < kQuietSeconds) now_.job = CleanSession::Job::None;
    return now_;
}

void CleanPanel::TakeResult() {
    const bool same = result_ && now_.result && result_->recording == now_.result->recording;
    const bool playing = player_.Playing(kSoundId);
    const double at = playing ? player_.Position() : 0.0;
    result_ = now_.result;
    saver_.Clear();
    before_view_.SoundChanged();
    before_view_.MelChanged();
    after_view_.SoundChanged();
    after_view_.MelChanged();
    if (result_) {
        asked_ = result_->wish;
        compared_ = clean::Compared(*result_);
        before_caption_ = clean::WaveformCaption(*result_);
        after_caption_ = clean::AfterCaption(*result_);
        spectrum_caption_ = clean::SpectrumCaption(result_->recording->sample_rate);
        before_peaks_ = result_->recording->before_peaks;
        after_peaks_ = result_->after_peaks;
        before_peaks_.peak = after_peaks_.peak = clean::DrawnPeak(*result_);
    }
    if (!playing) return;
    // The same recording with another noise level goes on where it is.
    if (!same) player_.Stop();
    else if (static_cast<clean::Heard>(heard_) == clean::Heard::After) Hear(at);
}

void CleanPanel::Hear(double from) {
    const bool after = static_cast<clean::Heard>(heard_) == clean::Heard::After;
    player_.Play(after ? result_->after : result_->recording->before, result_->recording->sample_rate, kSoundId, from);
}

void CleanPanel::RenderMain() {
    RenderRecordings();
    RenderRun();
    RenderResult();
}

void CleanPanel::RenderRecordings() {
    const auto& t = ui::CurrentTokens();
    if (FileRow("Recording", recording_ ? &*recording_ : nullptr, "Choose..."))
        if (auto chosen = ChooseRecording("Choose a recording to clean")) recording_ = std::move(chosen);
    if (FileRow("Clean recording to compare with (optional)", clean_ ? &*clean_ : nullptr,
                clean_ ? "Remove" : "Choose...")) {
        if (clean_) clean_.reset();
        else clean_ = ChooseRecording("Choose a clean recording of the same moment");
    }
    ImGui::Spacing();
    if (RunButton("Clean", clean::CleanBlocker(now_, recording_ ? &*recording_ : nullptr, busy_))) clean_pressed_ = true;
    if (now_.stopping) clean_pressed_ = false;
    // Pressed while another noise level is mixed: when that is over.
    if (clean_pressed_ && !working_) {
        clean_pressed_ = false;
        refused_ = session_.Clean(recording_->file, Wish());
    }
    if (!refused_.empty()) Wrapped(t.warning, refused_);
    ImGui::Spacing();
}

void CleanPanel::RenderResult() {
    const auto& t = ui::CurrentTokens();
    if (!result_) {
        if (!working_)
            Wrapped(t.text_faint, "The cleaned sound appears here: both waveforms, both spectra, Play and Save WAV.");
        return;
    }
    if (const std::string outdated =
            clean::OutdatedText(*result_, recording_ ? recording_->file : std::filesystem::path(), Wish(), working_,
                                busy_);
        !outdated.empty())
        Wrapped(t.warning, outdated);

    const auto heard = static_cast<clean::Heard>(heard_);
    const int rate = result_->recording->sample_rate;
    const SoundView::Samples& sound = heard == clean::Heard::After ? result_->after : result_->recording->before;
    SoundView::PlayButton(player_, kSoundId, sound, rate);
    const char* sounds[] = {"After", "Before"};  // clean::Heard
    ui::FlowRow row;
    row.first = false;
    row.Next(ui::SegmentedControlWidth(sounds, 2));
    if (ui::SegmentedControl("##heard", sounds, 2, &heard_) && player_.Playing(kSoundId)) Hear(player_.Position());
    row.Next(ImGui::CalcTextSize("0000.00 / 0000.00 s").x);
    SoundView::PlayTime(player_, kSoundId, sound, rate);
    const char* playing = clean::PlayingText(static_cast<clean::Heard>(heard_));
    row.Next(ImGui::CalcTextSize(playing).x);
    ImGui::AlignTextToFramePadding();
    ImGui::TextColored(t.text_dim, "%s", playing);
    saver_.Button("Save the cleaned recording", clean::SuggestedName(result_->recording->file), result_->after, rate,
                  [this](const std::filesystem::path& file) { return clean::ReplaceQuestion(file, *result_); });
    saver_.RenderResult();
    ImGui::Spacing();

    const double length = result_->recording->Seconds();
    const double position = player_.Playing(kSoundId) ? player_.Position() : -1.0;
    ui::CardTitle("Before", before_caption_.c_str());
    before_view_.Waveform(before_peaks_, length, position, kWaveformHeight);
    ui::CardTitle("After", after_caption_.c_str());
    after_view_.Waveform(after_peaks_, length, position, kWaveformHeight);
    ImGui::Spacing();
    ui::CardTitle("Spectrum before", spectrum_caption_.c_str());
    before_view_.MelImage(result_->recording->before_spectrum, kSpectrumHeight);
    ui::CardTitle("Spectrum after");
    after_view_.MelImage(result_->after_spectrum, kSpectrumHeight);
}

void CleanPanel::RenderSide() {
    const auto& t = ui::CurrentTokens();
    ImGui::TextColored(t.text_bright, "Settings");
    Wrapped(t.text_faint, "A change here is for this window only: the model and its checkpoint stay as they are.");
    ImGui::Spacing();
    ui::FieldLabel("Noise left in (%)");
    ui::NumberFieldOptions noise;
    noise.min = 0.0;
    noise.max = 100.0;
    noise.step = 5.0;
    noise.format = "%g";
    noise.hint = "How much of what the model took out is put back: 100 is the recording as it was.\n"
                 "Heard, drawn and saved at once; the model does not run again.";
    ui::NumberField("##noise_left", &noise_left_, noise);
    Wrapped(t.text_faint, "0 = as clean as the model can. A little left in often sounds more natural.");
    ImGui::Spacing();
    if (clean_ && clean_->error.empty()) RenderComparison();
    if (recording_ && recording_->error.empty()) {
        ui::SettingsSection("Sample rate");
        Wrapped(t.text_faint, clean::SampleRateText(recording_->header.sample_rate, recording_->header.channels,
                                                    facts_->sample_rate));
        ImGui::Spacing();
    }
    ui::SettingsSection("Long recordings");
    Wrapped(t.text_faint, long_recordings_);
    ImGui::Spacing();
    ui::SettingsSection("Files");
    Wrapped(t.text_faint, clean::kFilesText);
}

void CleanPanel::RenderComparison() {
    const auto& t = ui::CurrentTokens();
    ui::SettingsSection("Against the clean recording");
    const bool measured = result_ && result_->comparison && recording_ && result_->recording->file == recording_->file &&
                          result_->wish.clean_recording == clean_->file;
    if (!measured) {
        Wrapped(t.text_faint, "Clean measures how much closer to it the sound comes.");
        ImGui::Spacing();
        return;
    }
    const auto figure = [](const char* name, const std::string& value, const ImVec4& name_colour,
                           const ImVec4& value_colour) {
        ImGui::TextColored(name_colour, "%s", name);
        ui::SameLineRight(ImGui::CalcTextSize(value.c_str()).x);
        ImGui::TextColored(value_colour, "%s", value.c_str());
    };
    if (!compared_.gain.empty()) {
        figure("SI-SDR before", compared_.before, t.text_dim, t.text_bright);
        ui::Tooltip("How close the recording is to the clean one, whatever its loudness. Higher is closer.");
        figure("SI-SDR after", compared_.after, t.text_dim, t.text_bright);
        ui::Tooltip("The same for the sound Play plays as After, with the noise you left in.");
        figure("Gain", compared_.gain, t.text_bright, compared_.better ? t.success : t.warning);
    }
    for (const std::string& note : compared_.notes) Wrapped(compared_.wrong ? t.warning : t.text_faint, note);
    ImGui::Spacing();
}

}  // namespace cyxwiz
