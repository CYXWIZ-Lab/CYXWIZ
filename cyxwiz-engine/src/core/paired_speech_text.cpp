#include "paired_speech_text.h"

#include "audio_manifest.h"

#include <cyxwiz/audio_dsp.h>
#include <cyxwiz/text_processing.h>
#include <cyxwiz/tokenizer.h>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace cyxwiz {

namespace {

// The characters of `text` one after another as the Character tokenizer tells
// them apart (a byte that starts no UTF-8 sequence is one of its own), each by
// its bytes, which are at most 4: one number.
template <typename Function>
void ForEachCharacter(std::string_view text, Function&& f) {
    for (size_t i = 0; i < text.size();) {
        uint32_t character = static_cast<unsigned char>(text[i]);
        size_t length = character < 0xC0 || character >= 0xF8 ? 1 : character < 0xE0 ? 2 : character < 0xF0 ? 3 : 4;
        if (i + length > text.size()) length = 1;
        for (size_t k = 1; k < length; ++k)
            if ((text[i + k] & 0xC0) != 0x80) length = 1;
        for (size_t k = 1; k < length; ++k) character = character << 8 | static_cast<unsigned char>(text[i + k]);
        f(character, text.substr(i, length));
        i += length;
    }
}

}  // namespace

std::string_view TrimmedSpeechText(std::string_view cell) {
    const auto first = cell.find_first_not_of(" \t\r\n");
    return first == std::string_view::npos ? std::string_view() : cell.substr(first, cell.find_last_not_of(" \t\r\n") - first + 1);
}

std::string NormalizeSpeechText(std::string_view cell, bool lowercase) {
    const std::string text(TrimmedSpeechText(cell));
    return lowercase ? TextProcessing::ToLowercase(text) : text;
}

std::optional<std::vector<double>> ParseSpeechDurations(std::string_view cell, AudioDurationsUnit unit) {
    const bool decimals = unit == AudioDurationsUnit::Seconds || unit == AudioDurationsUnit::Milliseconds;
    const auto blank = [](char c) { return c == ' ' || c == '\t'; };
    std::vector<double> durations;
    size_t i = 0;
    while (i < cell.size()) {
        if (blank(cell[i])) {
            ++i;
            continue;
        }
        const size_t start = i;
        bool digit = false, point = false;
        for (; i < cell.size() && !blank(cell[i]); ++i) {
            if (cell[i] >= '0' && cell[i] <= '9') digit = true;
            else if (decimals && cell[i] == '.' && !point) point = true;
            else return std::nullopt;
        }
        if (!digit) return std::nullopt;
        // strtod, not from_chars: Apple's libc++ has no floating from_chars.
        // Only digits and a point are here, so it reads the whole number.
        const double value = std::strtod(std::string(cell.substr(start, i - start)).c_str(), nullptr);
        if (value > std::numeric_limits<int32_t>::max()) return std::nullopt;
        durations.push_back(value);
    }
    return durations;
}

std::string SpeechDurationsText(const std::vector<double>& durations) {
    std::string text;
    for (const double d : durations) {
        // Fixed, so 100000 stays 100000 (the manifest's fingerprint is made of it).
        char digits[400];
        const auto written = std::to_chars(digits, digits + sizeof(digits), d, std::chars_format::fixed);
        if (!text.empty()) text += ' ';
        text.append(digits, written.ptr);
    }
    return text;
}

std::string SpeechDurationsText(const std::vector<int32_t>& durations) {
    return SpeechDurationsText(std::vector<double>(durations.begin(), durations.end()));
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
    CharacterCounts characters;
    for (const size_t row : train_rows) characters.Add(manifest.rows.at(row).text);
    return characters.Fit(lowercase, node);
}

void CharacterCounts::Add(std::string_view text) {
    ++texts_;
    ForEachCharacter(TrimmedSpeechText(text), [this](uint32_t character, std::string_view bytes) {
        if (character < ascii_.size()) {
            ++ascii_[character];
            return;
        }
        const auto [found, first] = others_.try_emplace(character);
        if (first) found->second.bytes = bytes;
        ++found->second.count;
    });
}

FittedStep CharacterCounts::Fit(bool lowercase, const std::string& node) const {
    std::unordered_map<std::string, int64_t> tokens;
    const auto add = [&](const std::string& character, int64_t count) {
        tokens[lowercase ? TextProcessing::ToLowercase(character) : character] += count;
    };
    for (size_t c = 0; c < ascii_.size(); ++c)
        if (ascii_[c] > 0) add(std::string(1, static_cast<char>(c)), ascii_[c]);
    for (const auto& [character, counted] : others_) add(counted.bytes, counted.count);
    Tokenizer tokenizer(TokenizerType::Character);
    tokenizer.TrainFromCounts(tokens, 1, -1);
    FittedStep step;
    step.kind = kTextCharacters;
    step.node = node;
    step.fitted_on = texts_;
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

std::function<void(std::string_view, std::vector<int32_t>&)> CharacterEncoder(const CharacterVocabulary& vocabulary,
                                                                              SpeechUnknownCharacters* unknown) {
    auto tokenizer = std::make_shared<const Tokenizer>(CharacterTokenizer(vocabulary));
    const int unknown_id = tokenizer->GetVocabulary().UnkIndex();
    // The tokenizer is asked once for each character: a set has few, and they come again.
    std::array<int32_t, 128> ascii;
    for (size_t c = 0; c < ascii.size(); ++c) ascii[c] = tokenizer->Encode(std::string(1, static_cast<char>(c))).at(0);
    return [tokenizer = std::move(tokenizer), lowercase = vocabulary.lowercase, unknown_id, unknown, ascii, others = std::unordered_map<uint32_t, int32_t>()](
               std::string_view text, std::vector<int32_t>& ids) mutable {
        ForEachCharacter(TrimmedSpeechText(text), [&](uint32_t character, std::string_view bytes) {
            int32_t id;
            if (character < ascii.size()) {
                id = ascii[character];
            } else {
                const auto [found, first] = others.try_emplace(character);
                if (first) found->second = tokenizer->Encode(std::string(bytes)).at(0);
                id = found->second;
            }
            ids.push_back(id);
            if (unknown && id == unknown_id) ++(*unknown)[lowercase ? TextProcessing::ToLowercase(std::string(bytes)) : std::string(bytes)];
        });
    };
}

SpeechTokenIds EncodeSpeechText(const std::vector<std::string>& texts, const CharacterVocabulary& vocabulary,
                                SpeechUnknownCharacters* unknown) {
    const auto encode = CharacterEncoder(vocabulary, unknown);
    SpeechTokenIds out;
    out.offsets.reserve(texts.size() + 1);
    out.offsets.push_back(0);
    for (const std::string& text : texts) {
        encode(text, out.ids);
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

namespace {

// `sum` of a row's numbers in seconds; not asked for Mel frames.
double DurationSeconds(double sum, const AudioDurationsCount& count) {
    switch (count.unit) {
        case AudioDurationsUnit::Frames: return sum * count.hop / count.rate;
        case AudioDurationsUnit::Milliseconds: return sum / 1000.0;
        case AudioDurationsUnit::Seconds:
        case AudioDurationsUnit::MelFrames: break;
    }
    return sum;
}

// The Mel frame `sum` ends at: halves to even, as NumPy's round.
int64_t MelFrameOf(double sum, const AudioDurationsCount& count, int hop, int rate) {
    return static_cast<int64_t>(std::nearbyint(DurationSeconds(sum, count) * rate / hop));
}

}  // namespace

std::vector<int32_t> SpeechDurationsToMelFrames(std::span<const double> durations, const AudioDurationsCount& count,
                                                int hop, int rate) {
    if (hop < 1 || rate < 1 || (count.unit == AudioDurationsUnit::Frames && (count.hop < 1 || count.rate < 1)))
        throw std::invalid_argument("durations are converted between hops and sample rates of 1 or more");
    std::vector<int32_t> frames;
    frames.reserve(durations.size());
    if (count.unit == AudioDurationsUnit::MelFrames) {
        for (const double d : durations) frames.push_back(static_cast<int32_t>(d));
        return frames;
    }
    double sum = 0.0;
    int64_t from = 0;
    for (const double d : durations) {
        sum += d;
        const int64_t to = MelFrameOf(sum, count, hop, rate);
        // A number no recording is as long as: its row is refused all the same.
        frames.push_back(static_cast<int32_t>(std::min<int64_t>(to - from, std::numeric_limits<int32_t>::max())));
        from = to;
    }
    return frames;
}

std::string AudioDurationsCountText(const AudioDurationsCount& count) {
    switch (count.unit) {
        case AudioDurationsUnit::Frames:
            return std::to_string(count.hop) + "-sample frames at " + std::to_string(count.rate) + " Hz";
        case AudioDurationsUnit::Seconds: return "seconds";
        case AudioDurationsUnit::Milliseconds: return "milliseconds";
        case AudioDurationsUnit::MelFrames: break;
    }
    return "Mel frames";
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

namespace {

CountedLists ListsOf(const AudioManifest& manifest, const std::vector<size_t>& rows, const std::vector<int64_t>& frames) {
    if (frames.size() != rows.size())
        throw std::invalid_argument(std::to_string(frames.size()) + " frame counts for the durations of " + std::to_string(rows.size()) + " rows");
    CountedLists lists;
    for (size_t i = 0; i < rows.size(); ++i) lists.Add(rows[i], manifest.rows.at(rows[i]).durations, frames[i]);
    return lists;
}

}  // namespace

SpeechDurationsCheck CheckSpeechDurations(const AudioManifest& manifest, const std::vector<size_t>& rows,
                                          const std::vector<int64_t>& frames, const AudioDurationsCount& count,
                                          int hop, int rate) {
    return CheckSpeechDurations(ListsOf(manifest, rows, frames), count, hop, rate);
}

SpeechDurationsCheck CheckSpeechDurations(const CountedLists& lists, const AudioDurationsCount& count, int hop, int rate) {
    SpeechDurationsCheck check;
    for (size_t i = 0; i < lists.rows.size(); ++i) {
        const std::span<const double> given = lists.Of(i);
        if (given.empty()) continue;
        ++check.checked;
        const std::vector<int32_t> durations = SpeechDurationsToMelFrames(given, count, hop, rate);
        int64_t sum = 0;
        for (const int32_t d : durations) sum += d;
        const auto fitted = FitSpeechDurations(durations, lists.frames[i]);
        if (!fitted) {
            check.off.push_back({lists.rows[i], sum, lists.frames[i]});
            continue;
        }
        if (sum != lists.frames[i]) ++check.moved;
        for (size_t c = 0; c < given.size(); ++c)
            if (given[c] > 0.0 && (*fitted)[c] == 0) ++check.emptied;
    }
    return check;
}

std::string SpeechDurationsRefusal(const CountedLists& lists, const AudioDurationsCount& count, int hop, int rate,
                                   const RowName& name) {
    const SpeechDurationsCheck check = CheckSpeechDurations(lists, count, hop, rate);
    const size_t off = check.off.size();
    if (off == 0) return {};
    std::string examples;
    for (size_t i = 0; i < off && i < 3; ++i) {
        const auto& at = check.off[i];
        examples += (examples.empty() ? "" : "; ") + name(at.row) + ": " + std::to_string(at.sum) + " frames of durations for " +
                    std::to_string(at.frames);
    }
    const bool mel = count.unit == AudioDurationsUnit::MelFrames;
    return std::to_string(off) + (off == 1 ? " recording has" : " recordings have") + " durations" +
           (mel ? std::string() : ", read as " + AudioDurationsCountText(count) + ",") + " more than " +
           std::to_string(kSpeechDurationsTolerance) + " frames from their Mel frames (hop " +
           std::to_string(hop) + " samples at " + std::to_string(rate) + " Hz), e.g. " + examples +
           (mel ? ". The durations were made with another hop, sample rate or centring: on the Data Input, say what "
                  "they are counted in, or turn their column off and let a Monotonic Alignment node find them"
                : ". They are counted in something else, or were made from other recordings: on the Data Input, "
                  "change what they are counted in, or turn their column off and let a Monotonic Alignment node find them");
}

std::optional<AudioDurationsCount> SuggestSpeechDurationsCount(const AudioManifest& manifest,
                                                               const std::vector<size_t>& rows,
                                                               const std::vector<int64_t>& frames,
                                                               int hop, int rate) {
    return SuggestSpeechDurationsCount(ListsOf(manifest, rows, frames), hop, rate);
}

std::optional<AudioDurationsCount> SuggestSpeechDurationsCount(const CountedLists& lists, int hop, int rate) {
    // Only a row's sum says whether it adds up: its last character ends there.
    std::vector<std::pair<double, int64_t>> sums;
    for (size_t i = 0; i < lists.rows.size(); ++i) {
        const std::span<const double> given = lists.Of(i);
        if (given.empty()) continue;
        double sum = 0.0;
        for (const double d : given) {
            if (d != std::floor(d)) return std::nullopt;
            sum += d;
        }
        sums.emplace_back(sum, lists.frames[i]);
    }
    if (sums.empty()) return std::nullopt;
    // The usual speech settings first: of two that fit alike (256 at 22050 is
    // 512 at 44100), the first is named.
    static constexpr int kRates[] = {22050, 24000, 16000, 44100, 48000, 8000};
    static constexpr int kHops[] = {256, 300, 200, 160, 128, 512, 240, 320, 275, 441, 480, 1024, 64, 80};
    std::optional<AudioDurationsCount> best;
    int64_t best_off = 0;
    for (const int source_rate : kRates) {
        for (const int source_hop : kHops) {
            const AudioDurationsCount count{AudioDurationsUnit::Frames, source_hop, source_rate};
            int64_t total = 0;
            bool fits = true;
            for (const auto& [sum, have] : sums) {
                const int64_t off = std::llabs(have - MelFrameOf(sum, count, hop, rate));
                fits = off <= kSpeechDurationsTolerance;
                if (!fits) break;
                total += off;
            }
            if (fits && (!best || total < best_off)) {
                best = count;
                best_off = total;
            }
        }
    }
    return best;
}

}  // namespace cyxwiz
