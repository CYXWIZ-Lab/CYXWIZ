#include "speak_session.h"

#include <memory>
#include <utility>

namespace cyxwiz {

SpeakSession::SpeakSession(ModelProgress watch) : ModelSession({"Speak", "a speech model"}, std::move(watch)) {}

std::string SpeakSession::Speak(const std::string& text, const std::string& speaker, const SpeakOptions& options) {
    return Run("Generating speech", [text, speaker, options](SpeakModel& model, const ModelCancel& cancel,
                                                             const ModelProgress& progress) {
        auto spoken = std::make_shared<Spoken>();
        spoken->audio = model.Speak(text, speaker, options, cancel, progress);
        if (spoken->audio.cancelled) return std::shared_ptr<const Spoken>();
        spoken->speaker = speaker;
        spoken->peaks = PeaksOf(spoken->audio.samples);
        spoken->mel = MelPictureOf(spoken->audio.mel, spoken->audio.frames, spoken->audio.bins);
        return std::shared_ptr<const Spoken>(std::move(spoken));
    });
}

}  // namespace cyxwiz
