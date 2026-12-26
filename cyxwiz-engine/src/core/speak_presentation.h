#pragma once

// What the Speak window says besides model_window_presentation.h: the model's
// facts, the text as the model will read it, why Generate is off and the
// result. Pure: no ImGui, no device, no model.

#include "model_window_presentation.h"
#include "speak_model.h"
#include "speak_session.h"

#include <string>

namespace cyxwiz::speak {

// Its line: "40 mel bins · hop 64 · 8000 Hz · 15 characters · 4 speakers".
model_window::Description Describe(const SpeakModel::Facts& facts, const std::string& device);

// The typed text as the model reads it.
struct TextCheck {
    size_t characters = 0;             // after training's own trimming and casing
    SpeechUnknownCharacters unknown;   // the ones the model never saw
    std::string line;                  // for under the field
    std::string refusal;               // why it cannot be spoken; "" when it can
};
CharacterVocabulary VocabularyOf(const SpeakModel::Facts& facts);
TextCheck CheckText(const std::string& text, const SpeakModel::Facts& facts, const CharacterVocabulary& vocabulary);

// Up to this many speakers are shown side by side; more are a list to search.
inline constexpr size_t kSpeakersSideBySide = 6;

// Why Generate is off, "" when it can be pressed. `device_busy`: DeviceBusy's.
std::string GenerateBlocker(const SpeakSession::Status& now, const TextCheck& text, const std::string& device_busy);

// "“a red cat” · ann · 0.80 s · 101 frames".
std::string ResultLine(const SpokenAudio& spoken, const std::string& speaker);
// "40 bins × 101 frames · dB".
std::string MelCaption(const SpokenAudio& spoken, audio::FeatureScale scale);

}  // namespace cyxwiz::speak
