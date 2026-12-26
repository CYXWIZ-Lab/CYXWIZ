#pragma once

// Tools > Speak: a trained speech model says a typed text. The work is
// core/speak_session.h's, the words core/speak_presentation.h's, and what it
// shares with the other windows that run a model gui/model_window.h's.

#include "../model_window.h"
#include "../sound_view.h"
#include "../../core/speak_presentation.h"
#include "../../core/speak_session.h"

#include <memory>
#include <string>

namespace cyxwiz {

class SpeakPanel : public ModelWindow {
public:
    // The player outlives the panel.
    explicit SpeakPanel(AudioPlayer& player);
    ~SpeakPanel() override;

    const char* GetIcon() const override { return "SP"; }

private:
    ModelWindowSession& Session() override { return session_; }
    ModelWindowSession::State Follow() override;  // another model, another sound
    void RenderMain() override;
    void RenderSide() override;
    void RenderMoreDetails() override;
    void Closed() override;
    void CheckText();
    void RenderText();
    void RenderSpeakers();
    void RenderResult();

    AudioPlayer& player_;
    SpeakSession session_;
    SpeakSession::Status now_;  // this frame's

    // Of the loaded model; worked out when it changes.
    std::shared_ptr<const SpeakModel::Facts> facts_;
    CharacterVocabulary vocabulary_;

    std::string text_;
    speak::TextCheck check_;
    int speaker_ = 0;
    std::string speaker_filter_;
    SpeakOptions options_;
    std::string refused_;  // why the last Generate did not start

    std::shared_ptr<const Spoken> result_;
    SoundView::Samples samples_;  // result_'s, for the player
    std::string result_line_, mel_caption_;
    SoundView view_;
    WavSaver saver_;
};

}  // namespace cyxwiz
