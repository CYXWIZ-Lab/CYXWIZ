#include "paired_speech_text.h"

#include "audio_manifest.h"
#include "datasets/class_order.h"
#include "sample_split.h"

#include <cyxwiz/audio_dsp.h>
#include <cyxwiz/text_processing.h>
#include <cyxwiz/tokenizer.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>
#include <unordered_map>
#include <utility>

#include <spdlog/spdlog.h>

namespace cyxwiz {

namespace {

std::string_view Trimmed(std::string_view cell) {
    const auto first = cell.find_first_not_of(" \t\r\n");
    return first == std::string_view::npos ? std::string_view() : cell.substr(first, cell.find_last_not_of(" \t\r\n") - first + 1);
}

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

std::string NormalizeSpeechText(std::string_view cell, bool lowercase) {
    const std::string text(Trimmed(cell));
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
    ForEachCharacter(Trimmed(text), [this](uint32_t character, std::string_view bytes) {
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
        ForEachCharacter(Trimmed(text), [&](uint32_t character, std::string_view bytes) {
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

std::vector<std::string> SpeakerNames(const AudioManifest& manifest, const std::vector<size_t>& rows) {
    std::vector<std::string> speakers;
    for (const size_t row : rows)
        if (!manifest.rows.at(row).speaker.empty()) speakers.push_back(manifest.rows[row].speaker);
    std::sort(speakers.begin(), speakers.end());
    speakers.erase(std::unique(speakers.begin(), speakers.end()), speakers.end());
    SortClassNames(speakers);  // by name, not by row: the same ids whatever the file's order
    return speakers;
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

std::string UnseenSpeakersRefusal(size_t validation, size_t test) {
    if (validation + test == 0) return {};
    std::string counts;
    if (validation > 0) counts = std::to_string(validation) + " Validation";
    if (test > 0) counts += (counts.empty() ? "" : " and ") + std::to_string(test) + " Test";
    return counts + (validation + test == 1 ? " recording has a speaker" : " recordings have speakers") +
           " with no Train rows (id -1). The speaker pin needs every speaker in Train: split by another column than "
           "the speaker, or leave the speaker pin unwired.";
}

namespace {

std::mutex g_set_facts_mutex;
std::map<std::string, PairedSpeechSetFacts> g_set_facts;  // by SetFactsKey
size_t g_set_facts_worked_out = 0;
// A few sets at once (a project's speech sets); past it the kept facts start over.
constexpr size_t kKeptSetFacts = 8;

// The fingerprint, which rows are usable, every split setting (the shares
// exactly, as %a) and lowercase. The fingerprint covers the listing only: the
// rows a load leaves out (a file that does not decode, a rate the loader
// cannot resample to) come after it, so the same files applied at another
// sample rate can have other usable rows. Their indices are hashed (FNV-1a,
// no text read) with their count.
std::string SetFactsKey(const AudioManifest& manifest, const SampleSplitSettings& split, bool lowercase) {
    uint64_t usable_hash = 14695981039346656037ull;
    size_t usable = 0;
    for (size_t row = 0; row < manifest.rows.size(); ++row) {
        if (!manifest.rows[row].Usable()) continue;
        ++usable;
        for (size_t byte = 0; byte < sizeof(row); ++byte) {
            usable_hash ^= (static_cast<uint64_t>(row) >> (8 * byte)) & 0xFFu;
            usable_hash *= 1099511628211ull;
        }
    }
    char settings[200];
    std::snprintf(settings, sizeof(settings), "|%zu:%016llx|%a|%a|%a|%d|%u|%d|%d", usable,
                  static_cast<unsigned long long>(usable_hash), static_cast<double>(split.train),
                  static_cast<double>(split.val), static_cast<double>(split.test), split.stratified ? 1 : 0,
                  static_cast<unsigned>(split.seed), split.shuffle ? 1 : 0, lowercase ? 1 : 0);
    return manifest.fingerprint + settings;
}

PairedSpeechSetFacts WorkOutSetFacts(const AudioManifest& manifest, const SampleSplitSettings& split, bool lowercase,
                                     const std::string& node) {
    PairedSpeechSetFacts facts;
    const std::vector<size_t> usable = manifest.UsableRows();
    for (const size_t row : usable) {
        const AudioManifestRow& r = manifest.rows[row];
        facts.longest_text = std::max(facts.longest_text, SpeechCharacterCount(NormalizeSpeechText(r.text, lowercase)));
        facts.has_speakers = facts.has_speakers || !r.speaker.empty();
    }
    const SampleSplitParts parts = SplitSamples(usable, manifest.Labels(), split, manifest.Groups());
    facts.rows = {parts.train.size(), parts.val.size(), parts.test.size()};
    try {
        facts.vocabulary =
            CharacterVocabularyOf(FitCharacterVocabulary(manifest, parts.train, lowercase, node)).tokens.size();
    } catch (const std::exception& error) {
        spdlog::debug("paired speech: '{}' Train rows not fitted at compile: {}", node, error.what());
    }
    if (facts.has_speakers) {
        const std::vector<std::string> speakers = SpeakerNames(manifest, parts.train);
        const auto unseen = [&](const std::vector<size_t>& rows) {
            const std::vector<int32_t> ids = SpeakerIds(manifest, rows, speakers);
            return static_cast<size_t>(std::count(ids.begin(), ids.end(), -1));
        };
        facts.speakers = speakers.size();
        facts.unseen_validation = unseen(parts.val);
        facts.unseen_test = unseen(parts.test);
    }
    return facts;
}

}  // namespace

PairedSpeechSetFacts PairedSpeechSetFactsOf(const AudioManifest& manifest, const SampleSplitSettings& split,
                                            bool lowercase, const std::string& node) {
    const bool keep = !manifest.fingerprint.empty();
    const std::string key = keep ? SetFactsKey(manifest, split, lowercase) : std::string();
    {
        std::lock_guard<std::mutex> lock(g_set_facts_mutex);
        if (keep)
            if (const auto it = g_set_facts.find(key); it != g_set_facts.end()) return it->second;
        ++g_set_facts_worked_out;
    }
    PairedSpeechSetFacts facts = WorkOutSetFacts(manifest, split, lowercase, node);
    if (keep) {
        std::lock_guard<std::mutex> lock(g_set_facts_mutex);
        if (g_set_facts.size() >= kKeptSetFacts && !g_set_facts.count(key)) g_set_facts.clear();
        g_set_facts[key] = facts;
    }
    return facts;
}

size_t PairedSpeechSetFactsWorkedOut() {
    std::lock_guard<std::mutex> lock(g_set_facts_mutex);
    return g_set_facts_worked_out;
}

std::string PairedSpeechFeaturesRefusal(bool has_feature_node, bool has_augmentation) {
    if (!has_feature_node)
        return "paired speech counts its frames with a feature node: link the Data Loader's audio pin to a Mel "
               "Spectrogram (or another feature node), whose frames count the durations. When the model does not "
               "read the audio, its output can stay unlinked; the raw waveform is not read for paired speech";
    if (has_augmentation)
        return "the Audio Augmentation is not read for paired speech: its gain, noise and masks would change the Mel "
               "frames a speech model learns to make";
    return {};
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

std::string SpeechDurationsRefusal(const AudioManifest& manifest, const std::vector<size_t>& rows,
                                   const std::vector<int64_t>& frames, const AudioDurationsCount& count,
                                   int hop, int rate) {
    return SpeechDurationsRefusal(ListsOf(manifest, rows, frames), count, hop, rate, [&manifest](size_t row) {
        return "line " + std::to_string(manifest.rows[row].line) + " ('" + manifest.rows[row].path + "')";
    });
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

std::string SpeechAlignRefusal(const AudioManifest& manifest, const std::vector<size_t>& rows,
                               const std::vector<int64_t>& frames_of, bool lowercase) {
    if (frames_of.size() != rows.size())
        throw std::invalid_argument("SpeechAlignRefusal: " + std::to_string(frames_of.size()) + " frame counts for " +
                                    std::to_string(rows.size()) + " rows");
    for (size_t i = 0; i < rows.size(); ++i) {
        const AudioManifestRow& row = manifest.rows.at(rows[i]);
        const size_t characters = SpeechCharacterCount(NormalizeSpeechText(row.text, lowercase));
        if (static_cast<int64_t>(characters) <= frames_of[i]) continue;
        return "line " + std::to_string(row.line) + " ('" + row.path + "') has " + std::to_string(characters) +
               " characters and " + std::to_string(frames_of[i]) +
               " Mel frames: Align gives every character at least one frame, so a recording needs at least as many "
               "frames as characters. Use a smaller hop length on the Mel node, or leave the row out.";
    }
    return {};
}

}  // namespace cyxwiz
