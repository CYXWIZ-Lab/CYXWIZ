#include "sound_view.h"

#include "../core/sound_index.h"
#include "../core/texture_manager.h"
#include "icons.h"
#include "model_images.h"
#include "ui_buttons.h"
#include "ui_widgets.h"

#include <imgui.h>

#include <algorithm>
#include <cstring>

namespace cyxwiz {

void DrawSmallWave(const SoundFacts& facts, const ImVec2& at, const ImVec2& size, double playing_at) {
    const ui::Tokens& t = ui::CurrentTokens();
    ImDrawList* draw = ImGui::GetWindowDrawList();
    const float middle = at.y + size.y * 0.5f;
    if (!facts.error.empty()) {
        const ImVec2 icon = ImGui::CalcTextSize(ICON_FA_TRIANGLE_EXCLAMATION);
        draw->AddText(ImVec2(at.x + (size.x - icon.x) * 0.5f, middle - icon.y * 0.5f), ui::ToU32(t.caution), ICON_FA_TRIANGLE_EXCLAMATION);
        return;
    }
    const auto columns = static_cast<size_t>(std::clamp<int64_t>(facts.frames, 1, kSoundWaveColumns));
    const float step = size.x / static_cast<float>(columns);
    const float scale = facts.peak * size.y * 0.5f / 127.0f;
    const ImU32 colour = ui::ToU32(t.series[1]);
    for (size_t c = 0; c < columns; ++c) {
        const float top = middle - static_cast<float>(facts.wave[2 * c + 1]) * scale;
        const float bottom = middle - static_cast<float>(facts.wave[2 * c]) * scale;
        const float x = at.x + step * static_cast<float>(c);
        draw->AddRectFilled(ImVec2(x, top), ImVec2(x + std::max(1.0f, step - (step > 3.0f ? 1.0f : 0.0f)), std::max(bottom, top + 1.0f)), colour);
    }
    if (playing_at >= 0.0 && facts.Seconds() > 0.0) {
        const float x = at.x + size.x * static_cast<float>(std::min(1.0, playing_at / facts.Seconds()));
        draw->AddRectFilled(ImVec2(x - 1.0f, at.y), ImVec2(x + 1.0f, at.y + size.y), ui::ToU32(t.accent));
    }
}

SoundView::~SoundView() { ReleaseMel(); }

void SoundView::ReleaseMel() {
    if (mel_texture_) TextureManager::Instance().DeleteTexture(mel_texture_);
    mel_texture_ = 0;
}

void SoundView::PlayButton(AudioPlayer& player, const std::string& id, const Samples& samples, int sample_rate,
                           bool icon_only) {
    const bool playing = player.Playing(id);
    const bool any = samples && !samples->empty() && sample_rate > 0;
    const char* why_not = "There is no sound to play";
    bool pressed = false;
    ImGui::PushID("play");
    ImGui::PushID(id.c_str());
    if (icon_only) {
        pressed = ui::GhostButton(playing ? ICON_FA_STOP : ICON_FA_PLAY, any, why_not);
    } else {
        const char* play = ICON_FA_PLAY " Play";
        const char* stop = ICON_FA_STOP " Stop";
        // One width for both, so what follows does not move.
        const float width = std::max(ui::ButtonWidth(play, ui::ButtonSize::Regular),
                                     ui::ButtonWidth(stop, ui::ButtonSize::Regular));
        pressed = ui::PrimaryButton(playing ? stop : play, any, why_not, ui::ButtonSize::Regular, width);
    }
    ImGui::PopID();
    ImGui::PopID();
    if (!pressed) return;
    if (playing) player.Stop();
    else player.Play(samples, sample_rate, id);
}

void SoundView::PlayTime(const AudioPlayer& player, const std::string& id, const Samples& samples, int sample_rate) {
    const auto& t = ui::CurrentTokens();
    const double length =
        samples && sample_rate > 0 ? static_cast<double>(samples->size()) / sample_rate : 0.0;
    ImGui::AlignTextToFramePadding();
    ImGui::TextColored(t.text_dim, "%s",
                       SoundPositionText(player.Playing(id) ? player.Position() : 0.0, length).c_str());
    if (const std::string error = player.Error(id); !error.empty()) {
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextColored(t.error, "%s", error.c_str());
        ImGui::PopTextWrapPos();
    }
}

void SoundView::PlayRow(AudioPlayer& player, const std::string& id, const Samples& samples, int sample_rate) {
    PlayButton(player, id, samples, sample_rate);
    ImGui::SameLine();
    PlayTime(player, id, samples, sample_rate);
}

void SoundView::Waveform(const WaveformPeaks& peaks, double length, double position, float height, bool times) {
    const auto& t = ui::CurrentTokens();
    const ImVec2 p = ImGui::GetCursorScreenPos();
    const float width = std::max(ImGui::GetContentRegionAvail().x, 1.0f);
    ImGui::Dummy(ImVec2(width, height));
    if (!ImGui::IsItemVisible()) return;
    if (fitted_.low.empty() || fitted_width_ != width) {
        fitted_ = FitPeaks(peaks, static_cast<size_t>(width));
        fitted_width_ = width;
    }
    ImDrawList* draw = ImGui::GetWindowDrawList();
    const float middle = p.y + height * 0.5f;
    draw->AddRectFilled(p, ImVec2(p.x + width, p.y + height), ui::ToU32(t.plot_bg), 4.0f);
    draw->AddRectFilled(ImVec2(p.x, middle), ImVec2(p.x + width, middle + 1.0f), ui::ToU32(t.plot_grid));
    const size_t columns = fitted_.low.size();
    if (columns > 0 && fitted_.peak > 0.0f) {
        const float scale = (height * 0.5f - 4.0f) / fitted_.peak;
        const float step = width / static_cast<float>(columns);
        const ImU32 colour = ui::ToU32(t.series[1]);
        for (size_t c = 0; c < columns; ++c) {
            const float x = p.x + step * static_cast<float>(c);
            const float top = middle - fitted_.high[c] * scale, bottom = middle - fitted_.low[c] * scale;
            draw->AddRectFilled(ImVec2(x, top), ImVec2(x + std::max(step, 1.0f), std::max(bottom, top + 1.0f)), colour);
        }
    }
    if (position >= 0.0 && length > 0.0) {
        const float x = p.x + width * static_cast<float>(std::min(position / length, 1.0));
        draw->AddRectFilled(ImVec2(x - 1.0f, p.y), ImVec2(x + 1.0f, p.y + height), ui::ToU32(t.accent));
    }

    if (!times) return;
    // The times, each under its place, kept inside the picture's width.
    const float line = ImGui::GetTextLineHeight();
    const ImVec2 under = ImGui::GetCursorScreenPos();
    ImGui::Dummy(ImVec2(width, line));
    for (const TimeMark& mark : TimeMarksOf(length, static_cast<size_t>(std::clamp(width / 70.0f, 2.0f, 9.0f)))) {
        const float text = ImGui::CalcTextSize(mark.label.c_str()).x;
        const float x = p.x + width * static_cast<float>(mark.seconds / length) - text * 0.5f;
        draw->AddText(ImVec2(std::clamp(x, p.x, std::max(p.x, p.x + width - text)), under.y), ui::ToU32(t.text_faint),
                      mark.label.c_str());
    }
}

void SoundView::MelImage(const MelPicture& mel, float height, float from, float to) {
    const auto& t = ui::CurrentTokens();
    if (mel.width == 0 || mel.height == 0) return;
    // Made before it is drawn, so a texture given up is in no draw list.
    if (mel_stale_ || std::memcmp(mel_scale_, t.scale_sequential, sizeof(mel_scale_)) != 0) {
        ReleaseMel();
        const auto picture = model_images::Picture(mel.height, mel.width, 1,
                                                   [&](size_t i) { return ui::SequentialAt(t, mel.values[i]); });
        // Each value a block, not blurred into its neighbours.
        mel_texture_ = TextureManager::Instance().CreateTextureFromUint8Data(picture.pixels.data(), picture.width,
                                                                             picture.height, 4);
        std::memcpy(mel_scale_, t.scale_sequential, sizeof(mel_scale_));
        mel_stale_ = false;
    }
    if (mel_texture_)
        ImGui::Image(static_cast<ImTextureID>(static_cast<intptr_t>(mel_texture_)),
                     ImVec2(std::max(ImGui::GetContentRegionAvail().x, 1.0f), height), ImVec2(from, 0.0f), ImVec2(to, 1.0f));
}

}  // namespace cyxwiz
