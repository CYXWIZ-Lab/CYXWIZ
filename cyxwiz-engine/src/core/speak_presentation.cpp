#include "speak_presentation.h"

#include "path_text.h"
#include "sound_presentation.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <utility>

namespace cyxwiz::speak {

namespace {

constexpr const char* kDot = " \xC2\xB7 ";

std::string Number(double value) {
    char text[32];
    std::snprintf(text, sizeof(text), "%g", value);
    return text;
}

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

ModelName NameOf(const std::filesystem::path& checkpoint) {
    const std::filesystem::path folder =
        checkpoint.has_filename() ? checkpoint : checkpoint.parent_path();  // "run/best-0012/"
    ModelName model;
    model.name = PathText(folder.filename());
    for (const auto& [prefix, kind] :
         {std::pair{"best-", "best checkpoint, epoch "}, {"resume-", "checkpoint, epoch "}}) {
        const std::string start = prefix;
        if (model.name.rfind(start, 0) != 0) continue;
        std::string epoch;
        for (size_t i = start.size(); i < model.name.size() && std::isdigit(static_cast<unsigned char>(model.name[i]));
             ++i)
            epoch += model.name[i];
        if (epoch.empty()) break;
        epoch.erase(0, std::min(epoch.find_first_not_of('0'), epoch.size() - 1));
        model.kind = kind + epoch;
        if (const auto run = PathText(folder.parent_path().filename()); !run.empty()) model.name = run;
        break;
    }
    return model;
}

std::string FactsLine(const SpeakModel::Facts& facts) {
    std::string text = std::to_string(facts.mel.n_mels) + " mel bins" + kDot + "hop " +
                       std::to_string(facts.mel.HopLength()) + kDot + std::to_string(facts.mel.sample_rate) + " Hz" +
                       kDot + Counted(static_cast<int64_t>(facts.characters.size()), "character");
    if (!facts.speakers.empty()) text += kDot + Counted(static_cast<int64_t>(facts.speakers.size()), "speaker");
    return text;
}

std::vector<Fact> Details(const SpeakModel::Facts& facts, const std::string& device) {
    std::vector<std::string> characters = facts.characters;
    for (auto& c : characters)
        if (c == " ") c = "space";
    return {{"Mel", MelSettingsText(facts.mel)},
            {"Mel made by", facts.mel_output},
            {"Device", device},
            {"Letter case", facts.lowercase ? "lowered, as in training" : "kept, as in training"},
            {"Characters", Joined(characters)},
            {"Speakers", facts.speakers.empty() ? "the model reads none" : Joined(facts.speakers)},
            {"Longest text", Counted(static_cast<int64_t>(facts.max_characters), "character")},
            {"Longest sound", Counted(static_cast<int64_t>(facts.max_frames), "Mel frame")}};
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
    using Job = SpeakSession::Job;
    if (now.stopping) return "Stopping";
    if (now.job == Job::Loading) return "The model is loading";
    if (now.job != Job::None) return "Already working";
    if (!now.facts) return "Load a speech model first";
    if (!text.refusal.empty()) return text.refusal;
    if (!device_busy.empty()) return device_busy + "; generate when it ends";
    return {};
}

Stage StageOf(const SpeakSession::Status& now) {
    using Job = SpeakSession::Job;
    Stage stage;
    if (now.job == Job::None || now.job == Job::Closing) return stage;
    if (now.stopping) {
        stage.text = "Stopping";
    } else if (now.stage.empty()) {
        stage.text = "Starting";
    } else {
        stage.text = now.stage;
        // Steps are counted only where there are many (Griffin-Lim's).
        if (now.job == Job::Speaking && now.steps > 1)
            stage.text += ", " + std::to_string(now.step) + " of " + std::to_string(now.steps);
    }
    if (now.steps > 0) stage.fraction = std::clamp(static_cast<float>(now.step) / now.steps, 0.0f, 1.0f);
    return stage;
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

std::string SavedText(const AudioWriteResult& written, const std::filesystem::path& file) {
    const std::string name = PathText(file.filename());
    if (!written.valid) return name + " was not saved: " + written.error_message;
    std::string text = "Saved " + name;
    if (written.clipped > 0)
        text += kDot + Counted(written.clipped, "sample") + " beyond full scale, written at full scale";
    return text;
}

}  // namespace cyxwiz::speak
