#pragma once

// The Speak window's work: loads a trained speech model and speaks with it on
// a worker (model_window_session.h).

#include "model_window_session.h"
#include "sound_presentation.h"
#include "speak_model.h"

#include <string>

namespace cyxwiz {

// A sound with its pictures, made on the worker too.
struct Spoken {
    SpokenAudio audio;
    std::string speaker;
    WaveformPeaks peaks;
    MelPicture mel;
};

class SpeakSession : public ModelSession<SpeakModel, Spoken> {
public:
    explicit SpeakSession(ModelProgress watch = {});
    // Speaks with the loaded model. "" when it started, else why not. The last
    // result stays until this one is there.
    std::string Speak(const std::string& text, const std::string& speaker, const SpeakOptions& options);
};

}  // namespace cyxwiz
