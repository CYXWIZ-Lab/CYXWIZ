#include "paired_speech_text.h"

#include "audio_manifest.h"
#include "datasets/class_order.h"

#include <cyxwiz/audio_dsp.h>
#include <cyxwiz/text_processing.h>
#include <cyxwiz/tokenizer.h>

#include <algorithm>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <utility>

namespace cyxwiz {

std::string NormalizeSpeechText(std::string_view cell, bool lowercase) {
    const auto first = cell.find_first_not_of(" \t\r\n");
    if (first == std::string_view::npos) return {};
    std::string text(cell.substr(first, cell.find_last_not_of(" \t\r\n") - first + 1));
    return lowercase ? TextProcessing::ToLowercase(text) : text;
}

std::optional<std::vector<int32_t>> ParseSpeechDurations(std::string_view cell) {
    std::vector<int32_t> durations;
    size_t i = 0;
    while (i < cell.size()) {
        if (cell[i] == ' ' || cell[i] == '\t') {
            ++i;
            continue;
        }
        int64_t value = 0;
        size_t digits = 0;
        while (i < cell.size() && cell[i] != ' ' && cell[i] != '\t') {
            if (cell[i] < '0' || cell[i] > '9') return std::nullopt;
            value = value * 10 + (cell[i] - '0');
            if (value > std::numeric_limits<int32_t>::max()) return std::nullopt;
            ++digits;
            ++i;
        }
        if (digits == 0) return std::nullopt;
        durations.push_back(static_cast<int32_t>(value));
    }
    return durations;
}

std::string SpeechDurationsText(const std::vector<int32_t>& durations) {
    std::string text;
    for (const int32_t d : durations) text += (text.empty() ? "" : " ") + std::to_string(d);
    return text;
}

namespace {

constexpr double kStepVersion = 1.0;
constexpr size_t kSpecialTokens = 4;  // [PAD] [UNK] [BOS] [EOS]: ids 0-3

// The step's version, checked: a later Engine's step is refused by name, not misread.
void CheckStep(const FittedStep& step, const char* kind, const char* what) {
    if (step.kind != kind) throw std::runtime_error(std::string("the fitted step '") + step.kind + "' is not the " + what);
    const auto version = step.state.find("version");
    if (version == step.state.end() || version->second.size() != 1 || version->second.front() != kStepVersion)
        throw std::runtime_error(std::string("the model's ") + what +
                                 " was made by another version of the Engine; train again with this one");
}

const std::vector<std::string>& TextList(const FittedStep& step, const char* name, const char* what) {
    const auto found = step.text.find(name);
    if (found == step.text.end()) throw std::runtime_error(std::string("the model's ") + what + " has no " + name);
    return found->second;
}

// The backend's Character tokenizer reading `vocabulary`: no BOS / EOS, no
// padding, no cut.
Tokenizer CharacterTokenizer(const CharacterVocabulary& vocabulary) {
    Tokenizer tokenizer(TokenizerType::Character);
    tokenizer.SetLowercase(vocabulary.lowercase);
    tokenizer.SetPadding(false);
    tokenizer.SetTruncation(false);
    if (vocabulary.tokens.size() < kSpecialTokens)
        throw std::runtime_error("the character vocabulary has no [PAD] [UNK] [BOS] [EOS]");
    Vocabulary words;
    words.SetVocabulary({vocabulary.tokens.begin() + kSpecialTokens, vocabulary.tokens.end()});
    if (words.GetWords() != vocabulary.tokens)
        throw std::runtime_error("the model's character vocabulary lists a character twice");
    tokenizer.SetVocabulary(words);
    return tokenizer;
}

}  // namespace

FittedStep FitCharacterVocabulary(const AudioManifest& manifest, const std::vector<size_t>& train_rows, bool lowercase,
                                  const std::string& node) {
    std::vector<std::string> texts;
    texts.reserve(train_rows.size());
    for (const size_t row : train_rows) texts.push_back(NormalizeSpeechText(manifest.rows.at(row).text, false));
    Tokenizer tokenizer(TokenizerType::Character);
    tokenizer.SetLowercase(lowercase);  // the case lowered as NormalizeSpeechText lowers it
    tokenizer.Train(texts, 1, -1);
    FittedStep step;
    step.kind = kTextCharacters;
    step.node = node;
    step.fitted_on = train_rows.size();
    step.state = {{"version", {kStepVersion}}, {"lowercase", {lowercase ? 1.0 : 0.0}}};
    step.text = {{"tokens", tokenizer.GetVocabulary().GetWords()}};
    return step;
}

CharacterVocabulary CharacterVocabularyOf(const FittedStep& step) {
    CheckStep(step, kTextCharacters, "character vocabulary");
    CharacterVocabulary vocabulary;
    vocabulary.tokens = TextList(step, "tokens", "character vocabulary");
    static const std::vector<std::string> kSpecials = {"[PAD]", "[UNK]", "[BOS]", "[EOS]"};
    if (vocabulary.tokens.size() < kSpecialTokens ||
        !std::equal(kSpecials.begin(), kSpecials.end(), vocabulary.tokens.begin()))
        throw std::runtime_error("the model's character vocabulary does not start with [PAD] [UNK] [BOS] [EOS]");
    const auto lowercase = step.state.find("lowercase");
    if (lowercase == step.state.end() || lowercase->second.size() != 1)
        throw std::runtime_error("the model's character vocabulary does not say whether the case was lowered");
    vocabulary.lowercase = lowercase->second.front() != 0.0;
    return vocabulary;
}

std::string SpeechLowercaseChange(const CharacterVocabulary& vocabulary, bool lowercase) {
    if (vocabulary.lowercase == lowercase) return {};
    return vocabulary.lowercase
               ? "the model's characters were fitted on texts in lower case, and the Data Input now keeps the case: "
                 "turn Lower case back on, or train again"
               : "the model's characters were fitted on texts as written, and the Data Input now lowers the case: "
                 "turn Lower case off, or train again";
}

SpeechTokenIds EncodeSpeechText(const AudioManifest& manifest, const std::vector<size_t>& rows,
                                const CharacterVocabulary& vocabulary, SpeechUnknownCharacters* unknown) {
    const Tokenizer tokenizer = CharacterTokenizer(vocabulary);
    const int unknown_id = tokenizer.GetVocabulary().UnkIndex();
    SpeechTokenIds out;
    out.offsets.reserve(rows.size() + 1);
    out.offsets.push_back(0);
    for (const size_t row : rows) {
        const TokenizedText tokens = tokenizer.Tokenize(NormalizeSpeechText(manifest.rows.at(row).text, false));
        for (size_t i = 0; i < tokens.token_ids.size(); ++i) {
            out.ids.push_back(static_cast<int32_t>(tokens.token_ids[i]));
            if (unknown && tokens.token_ids[i] == unknown_id) ++(*unknown)[tokens.tokens[i]];
        }
        if (out.ids.size() > static_cast<size_t>(std::numeric_limits<int32_t>::max()))
            throw std::runtime_error("the texts hold more than 2^31 characters");
        out.offsets.push_back(static_cast<int32_t>(out.ids.size()));
    }
    return out;
}

std::string SpeechUnknownCharactersText(const std::string& part, const SpeechUnknownCharacters& unknown) {
    if (unknown.empty()) return {};
    std::vector<std::pair<std::string, size_t>> most(unknown.begin(), unknown.end());
    std::stable_sort(most.begin(), most.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
    size_t total = 0;
    for (const auto& [character, count] : most) total += count;
    std::string text = part + ": " + std::to_string(total) + " character" + (total == 1 ? "" : "s") +
                       " the Train rows do not have (";
    for (size_t i = 0; i < most.size() && i < 5; ++i)
        text += (i ? ", '" : "'") + most[i].first + "' x" + std::to_string(most[i].second);
    return text + (most.size() > 5 ? ", ...)" : ")") + ", read as unknown";
}

FittedStep FitSpeakerMap(const AudioManifest& manifest, const std::vector<size_t>& train_rows, const std::string& node) {
    std::vector<std::string> speakers;
    for (const size_t row : train_rows)
        if (!manifest.rows.at(row).speaker.empty()) speakers.push_back(manifest.rows[row].speaker);
    std::sort(speakers.begin(), speakers.end());
    speakers.erase(std::unique(speakers.begin(), speakers.end()), speakers.end());
    SortClassNames(speakers);  // by name, not by row: the same map whatever the file's order
    FittedStep step;
    step.kind = kSpeakerMap;
    step.node = node;
    step.fitted_on = train_rows.size();
    step.state = {{"version", {kStepVersion}}};
    step.text = {{"speakers", std::move(speakers)}};
    return step;
}

std::vector<std::string> SpeakerMapOf(const FittedStep& step) {
    CheckStep(step, kSpeakerMap, "speaker map");
    return TextList(step, "speakers", "speaker map");
}

std::vector<int32_t> SpeakerIds(const AudioManifest& manifest, const std::vector<size_t>& rows,
                                const std::vector<std::string>& speakers) {
    std::map<std::string, int32_t> id_of;
    for (size_t i = 0; i < speakers.size(); ++i) id_of.emplace(speakers[i], static_cast<int32_t>(i));
    std::vector<int32_t> ids;
    ids.reserve(rows.size());
    for (const size_t row : rows) {
        const auto found = id_of.find(manifest.rows.at(row).speaker);
        ids.push_back(found == id_of.end() ? -1 : found->second);
    }
    return ids;
}

std::vector<size_t> UnseenSpeakerRows(const AudioManifest& manifest, const std::vector<size_t>& rows,
                                      const std::vector<std::string>& speakers) {
    const std::vector<int32_t> ids = SpeakerIds(manifest, rows, speakers);
    std::vector<size_t> unseen;
    for (size_t i = 0; i < rows.size(); ++i)
        if (ids[i] < 0) unseen.push_back(rows[i]);
    return unseen;
}

std::optional<std::vector<int32_t>> FitSpeechDurations(std::vector<int32_t> durations, int64_t frames) {
    int64_t sum = 0;
    for (const int32_t d : durations) sum += d;
    const int64_t difference = frames - sum;
    if (std::llabs(difference) > kSpeechDurationsTolerance) return std::nullopt;
    if (difference == 0) return durations;
    if (durations.empty()) return std::nullopt;  // no token to give the difference to
    if (difference > 0) {
        durations.back() += static_cast<int32_t>(difference);
        return durations;
    }
    int64_t excess = -difference;
    for (auto it = durations.rbegin(); it != durations.rend() && excess > 0; ++it) {
        const int64_t taken = std::min<int64_t>(excess, *it);
        *it -= static_cast<int32_t>(taken);
        excess -= taken;
    }
    return durations;  // excess is 0: the sum was larger than frames
}

std::string SpeechDurationsRefusal(const AudioManifest& manifest, const std::vector<size_t>& rows,
                                   const std::vector<int64_t>& frames_of, const audio::AudioFeatureSpec& spec, int rate) {
    if (frames_of.size() != rows.size())
        throw std::invalid_argument("SpeechDurationsRefusal: " + std::to_string(frames_of.size()) + " frame counts for " +
                                    std::to_string(rows.size()) + " rows");
    size_t off = 0;
    std::string examples;
    for (size_t i = 0; i < rows.size(); ++i) {
        const AudioManifestRow& row = manifest.rows.at(rows[i]);
        if (row.durations.empty()) continue;
        const int64_t frames = frames_of[i];
        if (FitSpeechDurations(row.durations, frames)) continue;
        int64_t sum = 0;
        for (const int32_t d : row.durations) sum += d;
        if (++off <= 3)
            examples += (examples.empty() ? "" : "; ") + std::string("line ") + std::to_string(row.line) + " ('" +
                        row.path + "'): " + std::to_string(sum) + " frames of durations for " + std::to_string(frames);
    }
    if (off == 0) return {};
    return std::to_string(off) + (off == 1 ? " recording has" : " recordings have") + " durations more than " + std::to_string(kSpeechDurationsTolerance) +
           " frames from their Mel frames (hop " + std::to_string(spec.HopLength()) + " samples at " +
           std::to_string(rate) + " Hz), e.g. " + examples +
           ". The durations were made with another hop or centring: make them with this Mel node's settings, or "
           "let the Engine align them";
}

}  // namespace cyxwiz
