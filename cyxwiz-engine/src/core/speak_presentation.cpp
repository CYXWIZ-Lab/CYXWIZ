#include "speak_presentation.h"

#include "path_text.h"
#include "sound_presentation.h"

#include <algorithm>
#include <utility>
#include <vector>

namespace cyxwiz::speak {

namespace {

constexpr const char* kDot = " \xC2\xB7 ";

std::string Joined(const std::vector<std::string>& items) {
    std::string text;
    for (const auto& item : items) text += (text.empty() ? "" : ", ") + item;
    return text;
}

// "'4' x2, 'é'": the most frequent first, five at most.
std::string UnknownText(const SpeechUnknownCharacters& unknown) {
    std::vector<std::pair<std::string, size_t>> most(unknown.begin(), unknown.end());
    std::stable_sort(most.begin(), most.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
    std::string text;
    for (size_t i = 0; i < most.size() && i < 5; ++i)
        text +=
            (i ? ", '" : "'") + most[i].first + "'" + (most[i].second > 1 ? " x" + std::to_string(most[i].second) : "");
    return text + (most.size() > 5 ? ", ..." : "");
}

}  // namespace

model_window::Description Describe(const SpeakModel::Facts& facts, const std::string& device) {
    model_window::Description model;
    model.checkpoint = facts.checkpoint;
    model.line = std::to_string(facts.mel.n_mels) + " mel bins" + kDot + "hop " +
                 std::to_string(facts.mel.HopLength()) + kDot + std::to_string(facts.mel.sample_rate) + " Hz" + kDot +
                 Counted(static_cast<int64_t>(facts.characters.size()), "character");
    if (!facts.speakers.empty())
        model.line += kDot + Counted(static_cast<int64_t>(facts.speakers.size()), "speaker");
    std::vector<std::string> characters = facts.characters;
    for (auto& c : characters)
        if (c == " ") c = "space";
    model.details = {{"Mel", MelSettingsText(facts.mel)},
                     {"Mel made by", facts.mel_output},
                     {"Device", device},
                     {"Letter case", facts.lowercase ? "lowered, as in training" : "kept, as in training"},
                     {"Characters", Joined(characters)},
                     {"Speakers", facts.speakers.empty() ? "the model reads none" : Joined(facts.speakers)},
                     {"Longest text", Counted(static_cast<int64_t>(facts.max_characters), "character")},
                     {"Longest sound", Counted(static_cast<int64_t>(facts.max_frames), "Mel frame")}};
    model.checks = {"The stored weights fit the stored graph", "The Mel's settings can be turned back into sound"};
    return model;
}

CharacterVocabulary VocabularyOf(const SpeakModel::Facts& facts) {
    CharacterVocabulary vocabulary;
    vocabulary.tokens = {"[PAD]", "[UNK]", "[BOS]", "[EOS]"};
    vocabulary.tokens.insert(vocabulary.tokens.end(), facts.characters.begin(), facts.characters.end());
    vocabulary.lowercase = facts.lowercase;
    return vocabulary;
}

TextCheck CheckText(const std::string& text, const SpeakModel::Facts& facts, const CharacterVocabulary& vocabulary) {
    TextCheck check;
    if (!IsUtf8(text)) {
        check.refusal = check.line = "The text is not valid UTF-8";
        return check;
    }
    const std::string read = NormalizeSpeechText(text, facts.lowercase);
    check.characters = SpeechCharacterCount(read);
    if (check.characters == 0) {
        check.refusal = "Type the text to speak";
        return check;
    }
    EncodeSpeechText({read}, vocabulary, &check.unknown);
    check.line = Counted(static_cast<int64_t>(check.characters), "character");
    if (check.characters > facts.max_characters) {
        check.refusal = "The text is too long: this model speaks at most " +
                        Counted(static_cast<int64_t>(facts.max_characters), "character") + " at once";
        check.line +=
            "; this model speaks at most " + GroupedCount(static_cast<int64_t>(facts.max_characters)) + " at once";
    } else if (check.unknown.empty()) {
        check.line += kDot + std::string("all in the model's vocabulary");
    } else {
        check.line += kDot + std::string("the model never saw ") + UnknownText(check.unknown) +
                      ": spoken as unknown, not skipped";
    }
    return check;
}

std::string GenerateBlocker(const SpeakSession::Status& now, const TextCheck& text, const std::string& device_busy) {
    return model_window::RunBlocker(now, "a speech model", text.refusal, device_busy, "generate");
}

std::string ResultLine(const SpokenAudio& spoken, const std::string& speaker) {
    const double seconds =
        spoken.sample_rate > 0 ? static_cast<double>(spoken.samples.size()) / spoken.sample_rate : 0.0;
    return "\xE2\x80\x9C" + spoken.text + "\xE2\x80\x9D" + (speaker.empty() ? "" : kDot + speaker) + kDot +
           SoundLengthText(seconds) + kDot + Counted(static_cast<int64_t>(spoken.frames), "frame");
}

std::string MelCaption(const SpokenAudio& spoken, audio::FeatureScale scale) {
    return Counted(static_cast<int64_t>(spoken.bins), "bin") + " \xC3\x97 " +
           Counted(static_cast<int64_t>(spoken.frames), "frame") + kDot + ScaleWord(scale);
}

}  // namespace cyxwiz::speak
