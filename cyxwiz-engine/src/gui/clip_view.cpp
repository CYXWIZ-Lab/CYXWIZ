#include "clip_view.h"

#include "../core/async_task_manager.h"
#include "../core/path_text.h"
#include "icons.h"
#include "ui_buttons.h"
#include "ui_widgets.h"

#include <cyxwiz/device.h>
#include <imgui.h>

#include <algorithm>
#include <utility>

namespace cyxwiz {

void ClipView::Close() {
    if (path_.empty()) return;
    if (player_ && player_->Playing(path_)) player_->Stop();
    for (uint64_t* task : {&sound_task_, &mel_task_})
        if (*task) AsyncTaskManager::Instance().Cancel(std::exchange(*task, 0));
    sound_wanted_.reset();
    mel_wanted_.reset();
    sound_.reset();
    mel_.reset();
    mel_key_.clear();
    path_.clear();
    play_when_read_ = false;
}

void ClipView::Show(const std::string& path) {
    Close();
    path_ = path;
    sound_wanted_ = std::make_shared<int>();
    auto read = std::make_shared<std::shared_ptr<const clip::Sound>>();
    sound_task_ = AsyncTaskManager::Instance().RunAsync(
        "Reading a recording",
        [path, read](LambdaTask&) { *read = std::make_shared<const clip::Sound>(clip::ReadSound(PathFromText(path))); },
        nullptr,
        [this, read](bool, const std::string& error) {
            sound_task_ = 0;
            sound_ = *read;
            if (!sound_) {  // stopped from Tasks
                clip::Sound none;
                none.error = error.empty() ? "The recording was not read." : error;
                sound_ = std::make_shared<const clip::Sound>(std::move(none));
            }
            view_.SoundChanged();
        },
        sound_wanted_);
}

void ClipView::ReadMel() {
    const clip::GraphMel* graph = graph_mel_ ? graph_mel_() : nullptr;
    const bool finer = finer_ || !graph;
    const std::string key = finer ? "finer" : "graph\n" + graph->key;
    if (key == mel_key_) return;
    mel_key_ = key;
    mel_.reset();
    if (mel_task_) AsyncTaskManager::Instance().Cancel(std::exchange(mel_task_, 0));
    mel_wanted_ = std::make_shared<int>();
    auto made = std::make_shared<clip::Mel>();
    made->error = "The Mel was not computed.";
    mel_task_ = AsyncTaskManager::Instance().RunAsync(
        "Computing a Mel preview",
        [sound = sound_, made, wanted = finer ? std::nullopt : std::optional(*graph)](LambdaTask&) {
            Device::ActivateProcessDeviceOnThisThread();
            *made = wanted ? clip::MelOfGraph(*sound, *wanted) : clip::FinerMel(*sound);
        },
        nullptr,
        [this, made](bool, const std::string&) {
            mel_task_ = 0;
            mel_ = std::move(*made);
            view_.MelChanged();
        },
        mel_wanted_);
}

void ClipView::RenderFacts() const {
    const auto& t = ui::CurrentTokens();
    const std::pair<const char*, const std::string*> facts[] = {
        {"Length", &sound_->length}, {"Format", &sound_->format}, {"Level", &sound_->level}};
    // Side by side where they fit, else one under another.
    float widest = 0.0f;
    for (const auto& [name, value] : facts) widest = std::max(widest, ImGui::CalcTextSize(value->c_str()).x);
    const float gap = ImGui::GetStyle().ItemSpacing.x;
    const float tile = widest + ImGui::GetStyle().WindowPadding.x * 2.0f;
    const float avail = ImGui::GetContentRegionAvail().x;
    const bool beside = tile * 3.0f + gap * 2.0f <= avail;
    const float width = beside ? (avail - gap * 2.0f) / 3.0f : avail;
    for (const auto& [name, value] : facts) {
        if (beside && name != facts[0].first) ImGui::SameLine();
        ImGui::PushStyleColor(ImGuiCol_ChildBg, t.bg_window);
        ImGui::BeginChild(name, ImVec2(width, 0.0f),
                          ImGuiChildFlags_AutoResizeY | ImGuiChildFlags_AlwaysUseWindowPadding);
        ImGui::PopStyleColor();
        ImGui::TextColored(t.text_dim, "%s", name);
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextUnformatted(value->c_str());
        ImGui::PopTextWrapPos();
        ImGui::EndChild();
    }
}

void ClipView::RenderMel(float height) {
    const auto& t = ui::CurrentTokens();
    ReadMel();
    ui::CardTitle("Mel spectrogram");
    if (graph_mel_ && graph_mel_()) {
        const std::string finer = "Finer: hop " + std::to_string(clip::FinerSpec(sound_->sample_rate).HopLength());
        const char* choices[] = {"As the graph's Mel node", finer.c_str()};
        int chosen = finer_ ? 1 : 0;
        if (ui::SegmentedControl("##mel_choice", choices, 2, &chosen)) finer_ = chosen == 1;
    }
    if (!mel_) {
        // The picture's room, so nothing below moves when it comes.
        const ImVec2 p = ImGui::GetCursorScreenPos();
        const ImVec2 size(std::max(ImGui::GetContentRegionAvail().x, 1.0f), height);
        ImGui::Dummy(size);
        ImGui::GetWindowDrawList()->AddRectFilled(p, ImVec2(p.x + size.x, p.y + size.y), ui::ToU32(t.plot_bg), 4.0f);
        ImGui::GetWindowDrawList()->AddText(ImVec2(p.x + 10.0f, p.y + 8.0f), ui::ToU32(t.text_dim),
                                            "Computing the Mel...");
        return;
    }
    ImGui::PushTextWrapPos(0.0f);
    if (mel_->error.empty()) view_.MelImage(mel_->picture, height);
    else ImGui::TextColored(t.warning, "%s", mel_->error.c_str());
    ImGui::TextColored(t.text_faint, "%s", mel_->caption.c_str());
    if (!graph_mel_ || !graph_mel_())
        ImGui::TextColored(t.text_faint, "The open graph has no Mel Spectrogram after a Data Input to compare with.");
    ImGui::PopTextWrapPos();
}

void ClipView::Render() {
    const auto& t = ui::CurrentTokens();
    if (!player_ || path_.empty()) return;
    if (!sound_) {
        ImGui::TextDisabled("Reading the recording...");
        return;
    }
    if (!sound_->error.empty()) {
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextColored(t.warning, "%s", sound_->error.c_str());
        ImGui::PopTextWrapPos();
        return;
    }
    if (std::exchange(play_when_read_, false)) player_->Play(sound_->samples, sound_->sample_rate, path_);
    SoundView::PlayRow(*player_, path_, sound_->samples, sound_->sample_rate);
    if (sound_->cut) {
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextColored(t.text_dim, "The first %d seconds are shown and played; the file is longer.",
                           clip::kShownSeconds);
        ImGui::PopTextWrapPos();
    }
    ImGui::Spacing();
    RenderFacts();
    ImGui::Spacing();
    // The two pictures share the height left, within bounds; the area scrolls.
    const float rest = ImGui::GetContentRegionAvail().y - ImGui::GetFrameHeightWithSpacing() * 8.0f;
    const float height = std::clamp(rest * 0.5f, 80.0f, 180.0f);
    ui::CardTitle("Waveform", "scaled to its peak");
    view_.Waveform(sound_->peaks, sound_->Seconds(), player_->Playing(path_) ? player_->Position() : -1.0, height);
    ImGui::Spacing();
    RenderMel(height);
}

}  // namespace cyxwiz
