#pragma once

// What the Speak window says: the model's facts, the text as the model will
// read it, why Generate is off, the job's stage and the result. Pure: no
// ImGui, no device, no model.

#include "speak_model.h"
#include "speak_session.h"

#include <cyxwiz/audio_processing.h>

#include <filesystem>
#include <string>
#include <vector>

namespace cyxwiz::speak {

// The model's name: its run's folder; a checkpoint folder of another name is
// its own name. `kind`: "best checkpoint, epoch 12", "" when the folder's
// name does not say.
struct ModelName {
    std::string name, kind;
};
ModelName NameOf(const std::filesystem::path& checkpoint);

// "40 mel bins · hop 64 · 8000 Hz · 15 characters · 4 speakers".
std::string FactsLine(const SpeakModel::Facts& facts);
// The Details block, without the folder.
struct Fact {
    std::string key, value;
};
std::vector<Fact> Details(const SpeakModel::Facts& facts, const std::string& device);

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

// The running job: its stage in words and how far it is, 0 to 1.
struct Stage {
    std::string text;
    float fraction = 0.0f;
};
Stage StageOf(const SpeakSession::Status& now);

// "“a red cat” · ann · 0.80 s · 101 frames".
std::string ResultLine(const SpokenAudio& spoken, const std::string& speaker);
// "40 bins × 101 frames · dB".
std::string MelCaption(const SpokenAudio& spoken, audio::FeatureScale scale);

// What Save WAV did: "Saved speech.wav", or why there is no file.
std::string SavedText(const AudioWriteResult& written, const std::filesystem::path& file);

}  // namespace cyxwiz::speak
