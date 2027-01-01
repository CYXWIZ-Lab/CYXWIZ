#pragma once

// The texts of a table read one character at a time, and the numbers counted for
// each of them (TOFIX251 251.11). What the Engine does to a text is only this: trim its ends and, when asked, lower its
// case code point by code point (no locale, no Unicode normalisation, no
// number spelling), so what the user wrote is what is counted. One token per
// Unicode code point.
//
// Fitted on the Train rows and kept with the model (fitted_step.h): the
// character vocabulary (kTextCharacters). Its reader refuses a step of another
// version by name.

#include "audio_clip_mode.h"
#include "data_parts.h"
#include "fitted_step.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace cyxwiz {

struct AudioManifest;

// The recording's pitch on the audio's frames, for a graph with a Pitch node.
inline constexpr const char* kSpeechPitchField = "pitch";
inline constexpr const char* kSpeechVoicedField = "voiced";
// The text's id after each row's characters: [PAD], the vocabulary's first
// token. The PyTorch export counts each row's characters from it (TOFIX251
// 251.13).
inline constexpr int64_t kSpeechTextPadId = 0;

inline constexpr const char* kTextCharacters = "text_characters";
// Why Normalize Per clip and speech do not meet: refused for the batches, and
// for a checkpoint asked to speak.
inline constexpr const char* kSpeechPerClipRefusal =
    "Normalize Per clip is not read behind a pin of sounds: a generated clip has no statistics of its own to undo it with. "
    "Use Per bin or Same";
// Mel frames a row's durations may be off from its clip's and still be read:
// the difference goes to the last token (TOFIX251 251.11, the lead's ruling).
inline constexpr int64_t kSpeechDurationsTolerance = 2;

// The cell without the spaces, tabs and line ends around its text: what a model
// reads of it.
std::string_view TrimmedSpeechText(std::string_view cell);

// The cell trimmed and, with `lowercase`, lowered
// one code point to one code point (TextProcessing::ToLowercase), so the
// character count never changes with the case.
std::string NormalizeSpeechText(std::string_view cell, bool lowercase);

// The Unicode code points of UTF-8 text: its character tokens.
inline size_t SpeechCharacterCount(std::string_view text) {
    size_t count = 0;
    for (const char c : text)
        if ((static_cast<unsigned char>(c) & 0xC0) != 0x80) ++count;  // not a continuation byte
    return count;
}

// A durations cell: numbers of 0 or more separated by spaces, as the file has
// them (SpeechDurationsToMelFrames makes them Mel frames). Counted in frames
// they are whole; in seconds or milliseconds they may have decimals (0.081).
// nullopt when a part is not one (a sign, an exponent, a letter, a fraction of
// a frame) or is larger than an int32 holds. Empty cell: an empty list.
std::optional<std::vector<double>> ParseSpeechDurations(std::string_view cell,
                                                        AudioDurationsUnit unit = AudioDurationsUnit::MelFrames);

// Durations as a cell holds them, one space between, each with the fewest
// digits that read back the same: what ParseSpeechDurations reads.
std::string SpeechDurationsText(const std::vector<double>& durations);
std::string SpeechDurationsText(const std::vector<int32_t>& durations);

// --- The character vocabulary -------------------------------------------

struct CharacterVocabulary {
    std::vector<std::string> tokens;  // by id: [PAD] [UNK] [BOS] [EOS], then the characters
    bool lowercase = true;            // the texts' case was lowered before the fit
};

// The characters of the Train rows' texts (normalised with `lowercase`): the
// backend's Character tokenizer, every character kept, by count (most first),
// then by the character's bytes; the four special tokens first. `node` names
// the step in messages.
FittedStep FitCharacterVocabulary(const AudioManifest& manifest, const std::vector<size_t>& train_rows, bool lowercase,
                                  const std::string& node);
// The same of the Train rows' cells themselves, given one after another.
class CharacterCounts {
public:
    void Add(std::string_view text);
    size_t Texts() const { return texts_; }
    FittedStep Fit(bool lowercase, const std::string& node) const;

private:
    struct Counted {
        std::string bytes;
        int64_t count = 0;
    };
    size_t texts_ = 0;
    std::array<int64_t, 128> ascii_{};
    std::unordered_map<uint32_t, Counted> others_;
};
// Throws when the step is not a version 1 character vocabulary.
CharacterVocabulary CharacterVocabularyOf(const FittedStep& step);
// Why texts read with `lowercase` cannot use the model's vocabulary; empty
// when they can.
std::string SpeechLowercaseChange(const CharacterVocabulary& vocabulary, bool lowercase);

// Each row's ids in one buffer, Arrow list<int32> layout: rows.size() + 1
// offsets into `ids`.
struct SpeechTokenIds {
    std::vector<int32_t> offsets;
    std::vector<int32_t> ids;
};
// Characters the vocabulary does not have, by character: how often each was read as [UNK].
using SpeechUnknownCharacters = std::map<std::string, size_t>;
// A text's ids (no BOS / EOS, no padding) appended to `ids`; a character
// `vocabulary` does not have is [UNK] and counted in `unknown` (may be null).
std::function<void(std::string_view text, std::vector<int32_t>& ids)> CharacterEncoder(
    const CharacterVocabulary& vocabulary, SpeechUnknownCharacters* unknown);

// `texts` as ids of `vocabulary`, one token a character (a Unicode code point;
// no BOS / EOS, no padding); one it does not have is [UNK] and counted in
// `unknown` (may be null).
SpeechTokenIds EncodeSpeechText(const std::vector<std::string>& texts, const CharacterVocabulary& vocabulary,
                                SpeechUnknownCharacters* unknown);
// "Validation: 3 characters the Train rows do not have ('é' x2, 'ç' x1), read
// as unknown"; empty when there are none.
std::string SpeechUnknownCharactersText(const std::string& part, const SpeechUnknownCharacters& unknown);

// Why a Voice Activity node cannot run on a set whose durations are read from a
// column (TOFIX251 251.21b): Compile's words and the batcher's.
inline constexpr char kSpeechSilenceDurationsRefusal[] =
    "the durations are read from a column, and they count the frames of whole recordings: with the silence left out they "
    "would no longer fit. Turn their column off and let a Monotonic Alignment node find them, or remove the Voice Activity node";

// --- Durations against the Mel frames -----------------------------------

// `durations`, counted as `count` says, in frames of `hop` samples at `rate`
// (the Mel node's): each character ends at the running sum of the numbers
// before it, rounded to a frame, round(seconds x rate / hop) with halves to
// even, and lasts from the end before it to its own, so rounding does not add
// up over a long row (TOFIX251 251.16b; FastSpeech 2's preparation rounds
// interval ends the same way). Mel frames are taken as they are.
std::vector<int32_t> SpeechDurationsToMelFrames(std::span<const double> durations, const AudioDurationsCount& count,
                                                int hop, int rate);
inline std::vector<int32_t> SpeechDurationsToMelFrames(const std::vector<double>& durations,
                                                       const AudioDurationsCount& count, int hop, int rate) {
    return SpeechDurationsToMelFrames(std::span<const double>(durations), count, hop, rate);
}
// "256-sample frames at 22050 Hz", "seconds", "milliseconds", "Mel frames".
std::string AudioDurationsCountText(const AudioDurationsCount& count);
// The durations made to add up to `frames`: within kSpeechDurationsTolerance,
// the difference goes to the last token, and what it cannot give (a token is
// never below 0) is taken from the ones before it. nullopt when further off.
std::optional<std::vector<int32_t>> FitSpeechDurations(std::vector<int32_t> durations, int64_t frames);
// The lists of numbers of some rows one after another, each beside the frames
// of its row's sound that it is counted for.
struct CountedLists {
    std::vector<uint32_t> rows;     // in the set, ascending
    std::vector<int64_t> frames;    // one a row: a run's prepared set's, where the batch's frames come from
    std::vector<size_t> starts{0};  // list i is [starts[i], starts[i + 1]) of `numbers`
    std::vector<double> numbers;

    std::span<const double> Of(size_t i) const { return std::span(numbers).subspan(starts[i], starts[i + 1] - starts[i]); }
    void Add(size_t row, std::span<const double> list, int64_t of_frames) {
        rows.push_back(static_cast<uint32_t>(row));
        frames.push_back(of_frames);
        numbers.insert(numbers.end(), list.begin(), list.end());
        starts.push_back(numbers.size());
    }
};
// How a message names row `row`: "row 12 ('wavs/u012.wav')".
using RowName = std::function<std::string(size_t row)>;

// The lists, counted as `count` says, against their rows' frames, `hop`
// samples apart at `rate` (AudioFeatureHop). Empty lists are not checked.
struct SpeechDurationsCheck {
    struct Off {
        size_t row = 0;  // in the set
        int64_t sum = 0, frames = 0;
    };
    size_t checked = 0;     // rows with durations
    size_t moved = 0;       // of them, 1 or 2 frames off: fitted
    size_t emptied = 0;     // characters the file gives a length and the fitted rows give 0 frames
    std::vector<Off> off;   // further off than kSpeechDurationsTolerance, in the lists' order
};
SpeechDurationsCheck CheckSpeechDurations(const CountedLists& lists, const AudioDurationsCount& count, int hop, int rate);
SpeechDurationsCheck CheckSpeechDurations(const AudioManifest& manifest, const std::vector<size_t>& rows,
                                          const std::vector<int64_t>& frames, const AudioDurationsCount& count,
                                          int hop, int rate);
// Why they cannot be read: how many rows are further off, the first three by
// name with both numbers, `hop` and `rate`; empty when they can.
std::string SpeechDurationsRefusal(const CountedLists& lists, const AudioDurationsCount& count, int hop, int rate,
                                   const RowName& name);
// A common hop and sample rate at which the whole numbers of every row add up
// to its Mel frames, the closest one in all; nullopt when there is none, or a
// number is not whole. A guess to offer, never to use unasked.
std::optional<AudioDurationsCount> SuggestSpeechDurationsCount(const CountedLists& lists, int hop, int rate);
std::optional<AudioDurationsCount> SuggestSpeechDurationsCount(const AudioManifest& manifest,
                                                               const std::vector<size_t>& rows,
                                                               const std::vector<int64_t>& frames,
                                                               int hop, int rate);

}  // namespace cyxwiz
