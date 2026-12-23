#pragma once

// Tools > Speak: a trained speech model says a typed text. The work is
// core/speak_session.h's, the words core/speak_presentation.h's.

#include "../panel.h"
#include "../sound_view.h"
#include "../../core/speak_presentation.h"
#include "../../core/speak_session.h"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>

namespace cyxwiz {

class SpeakPanel : public Panel {
public:
    // The player outlives the panel.
    explicit SpeakPanel(AudioPlayer& player);
    ~SpeakPanel() override;

    // Shows the window with the session's last trained model, unless that one
    // or a model chosen since is there already.
    void Open();
    void Render() override;
    const char* GetIcon() const override { return "SP"; }

private:
    void Follow();  // the session's news: another model, another sound
    void Leave();   // the window was closed
    void CheckText();
    // The session's active model, when it is one this window has not seen.
    void TakeSessionModel();
    void ChooseModel();
    void RenderEmpty();
    void RenderModelBar();
    void RenderDetails();
    void RenderText();
    void RenderSpeakers();
    void RenderBusy();
    void RenderResult();
    void RenderSettings();
    void SaveWav();

    AudioPlayer& player_;
    SpeakSession session_;
    SpeakSession::Status now_;  // this frame's
    bool open_ = false;         // the window was visible last frame

    std::filesystem::path wanted_;  // loads as soon as nothing blocks it
    std::filesystem::path last_;    // what was loaded last, for the next opening
    uint64_t seen_serial_ = 0;      // the session's model when the window opened last

    // Of the loaded model; worked out when it changes.
    std::shared_ptr<const SpeakModel::Facts> facts_;
    speak::ModelName name_;
    std::string origin_;  // "trained in this session", ...
    std::string facts_line_;
    std::vector<speak::Fact> details_;
    CharacterVocabulary vocabulary_;
    bool details_open_ = false;

    std::string text_;
    speak::TextCheck check_;
    int speaker_ = 0;
    std::string speaker_filter_;
    SpeakOptions options_;
    std::string refused_;  // why the last Generate did not start

    std::shared_ptr<const SpeakSession::Spoken> result_;
    std::shared_ptr<const std::vector<float>> samples_;  // result_'s, for the player
    std::string result_line_, mel_caption_;
    SoundView view_;
    bool saving_ = false, saved_wrong_ = false;
    std::string saved_;
    std::shared_ptr<int> alive_ = std::make_shared<int>();
};

}  // namespace cyxwiz
