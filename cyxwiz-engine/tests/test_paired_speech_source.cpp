// Recordings with their texts (TOFIX251 251.11): what is fitted on the texts and
// the numbers counted for them (paired_speech_text.h): the character vocabulary
// (count, then character; the four special tokens first), ids that read back as the normalised text,
// characters it lacks read as [UNK] and counted; a lower case that maps each
// character to one; durations within 2 frames fitted on the last token and the
// ones before it, never below 0; further off refused naming the row, both
// numbers and the hop.
//
// Against Python (fixtures/data_parity_speech.json,
// computation_truth/reference/generate_speech_parity_fixtures.py): a pipe file
// of 12 recordings of 4 speakers loaded as a table, read as the csv module
// reads it, the split with each speaker's rows in one part, the vocabulary,
// every row's ids and the characters each part lacks, the speaker map, and the
// Mel of each recording as a run prepares it against torchaudio's
// MelSpectrogram and AmplitudeToDB. Then a run's batches (TOFIX251 251.12) of
// the same table, durations from its column and Normalize per bin: the per-bin
// statistics, and every batch of Train epochs 1-2 (the order from the epoch's
// seed), Validation and Test field by field against Python's: rows, `last`,
// text ids padded with 0 and their lengths, the durations fitted to each row's
// frames padded with 0, each row's own frames and the scaled Mel padded with 0.
// Twice: batches of 4 (Train ends in a batch of 2), and with drop-last (the
// batch of 2 left out, the batch count one less, the batch before it the last).
// Runs on the device CYXWIZ_TEST_ARRAYFIRE_BACKEND asks for.

#include "audio_file_test_util.h"
#include "oracle/oracle_test.h"
#include "recordings_run_test_util.h"
#include "table_file_test_util.h"

#include "../src/core/audio_clip_list.h"
#include "../src/core/audio_clip_policy.h"
#include "../src/core/audio_dataset_batcher.h"
#include "../src/core/audio_manifest.h"
#include "../src/core/data_registry.h"
#include "../src/core/fitted_step.h"
#include "../src/core/paired_speech_text.h"
#include "../src/core/prepared_audio_set.h"
#include "../src/core/project_cache_dir.h"
#include "../src/core/sample_split.h"
#include "../src/core/sha256_digest.h"
#include "../src/core/sound_reader.h"

#include <cyxwiz/audio_dsp.h>
#include <cyxwiz/tokenizer.h>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using cyxwiz::test::kWav;
using cyxwiz::test::Tone;
using cyxwiz::test::WriteAudio;

namespace {

int failures = 0;

void Check(bool condition, const std::string& message) {
    std::printf("  %s %s\n", condition ? "ok  " : "FAIL", message.c_str());
    if (!condition) ++failures;
}

std::string ThrownBy(const std::function<void()>& call) {
    try {
        call();
    } catch (const std::exception& e) {
        return e.what();
    }
    return {};
}

bool Has(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

// The file's bytes as written: no newline translation.
void WriteBytes(const fs::path& path, const std::string& bytes) {
    fs::create_directories(path.parent_path());
    std::ofstream out(path, std::ios::binary);
    out << bytes;
}

std::string Lines(const std::vector<std::string>& lines, const char* end) {
    std::string text;
    for (const auto& line : lines) text += line + end;
    return text;
}

void WriteClip(const fs::path& path, int n) { WriteAudio(path, kWav, 8000, Tone(800 + 40 * n, 300.0 + 50.0 * n, 8000)); }

std::string Digest(const std::string& text) {
    cyxwiz::Sha256Hasher hasher;
    std::string digest, error;
    if (!hasher.Update(text, error) || !hasher.Finish(digest, error)) throw std::runtime_error(error);
    return digest;
}

// The text a set without a group column always hashed.
std::string PlainFingerprint(const cyxwiz::AudioClipList& list) {
    std::string text = "audio_manifest_v1\n";
    for (const auto& name : list.class_names) text += "class|" + name + '\n';
    for (const auto& clip : list.clips)
        text += clip.name + '|' + std::to_string(clip.label) + '|' + std::to_string(clip.bytes) + '|' +
                std::to_string(clip.modified) + '|' + clip.unusable + '\n';
    return Digest(text);
}

// Class folders keep the fingerprint they always had (the labels CSV's is
// pinned in test_audio_manifest): their kept checks and prepared sets stay.
void TestOtherSetsKeepTheirFingerprint(const fs::path& root) {
    std::cout << "class folders keep their fingerprint\n";
    const fs::path folder = root / "classes";
    for (int i = 0; i < 4; ++i) WriteClip(folder / (i % 2 ? "dog" : "cat") / ("c" + std::to_string(i) + ".wav"), i);
    cyxwiz::DataRegistry::AudioDatasetEntry entry;
    entry.folder_path = folder;
    entry.target_sr = 8000;
    entry.max_duration = 0.25f;
    cyxwiz::LoadAudioManifest(entry);
    Check(entry.manifest->fingerprint == PlainFingerprint(cyxwiz::ListAudioClips(entry)),
          "class folders: the fingerprint is the one sets always had");
}

void TestDurationsCell() {
    std::cout << "a cell of numbers\n";
    using D = std::vector<double>;
    Check(cyxwiz::ParseSpeechDurations("4  5") == D{4, 5} && cyxwiz::SpeechDurationsText(D{1, 2, 3}) == "1 2 3" &&
              !cyxwiz::ParseSpeechDurations("1 x") && !cyxwiz::ParseSpeechDurations("1 -2") &&
              cyxwiz::ParseSpeechDurations("")->empty() && !cyxwiz::ParseSpeechDurations("99999999999"),
          "written back as read; letters, signs and numbers past int32 refused");
    const auto seconds = [](const char* cell) { return cyxwiz::ParseSpeechDurations(cell, cyxwiz::AudioDurationsUnit::Seconds); };
    Check(seconds("0.081 .5\t2. 0") == D{0.081, 0.5, 2, 0} && !seconds("1.2.3") && !seconds(".") && !seconds("+1") &&
              !seconds("1e2") && !seconds("0,5") && !seconds("nan") && !seconds("inf") && !seconds("0x1"),
          "a decimal cell: digits and one point only");
    Check(!cyxwiz::ParseSpeechDurations("1.0", cyxwiz::AudioDurationsUnit::Frames), "a fraction of a frame is refused");
    Check(cyxwiz::SpeechDurationsText(D{0.081, 100000, 2147483647, 0}) == "0.081 100000 2147483647 0",
          "written back with the fewest digits, never with an exponent");
}

cyxwiz::CharacterVocabulary Fitted(const std::vector<std::string>& texts, bool lowercase) {
    cyxwiz::CharacterCounts counts;
    for (const auto& text : texts) counts.Add(text);
    return cyxwiz::CharacterVocabularyOf(counts.Fit(lowercase, "text"));
}

std::string Decoded(const cyxwiz::SpeechTokenIds& ids, size_t row, const std::vector<std::string>& tokens) {
    std::string text;
    for (int32_t i = ids.offsets.at(row); i < ids.offsets.at(row + 1); ++i) text += tokens.at(static_cast<size_t>(ids.ids[i]));
    return text;
}

void TestVocabulary() {
    std::cout << "the character vocabulary, fitted on the Train rows\n";
    // The test text has characters that the Train rows' do not.
    const std::vector<std::string> train = {"Abba", "bad", "  Cab "}, test = {"D\xC3\xA9\xE2\x82\xAC"};
    cyxwiz::CharacterCounts counts;
    for (const auto& text : train) counts.Add(text);
    const cyxwiz::FittedStep step = counts.Fit(true, "Speech");
    const std::vector<std::string> want = {"[PAD]", "[UNK]", "[BOS]", "[EOS]", "a", "b", "c", "d"};
    Check(step.kind == cyxwiz::kTextCharacters && step.node == "Speech" && step.fitted_on == 3 &&
              step.text.at("tokens") == want && step.state.at("version") == std::vector<double>{1.0} &&
              step.state.at("lowercase") == std::vector<double>{1.0},
          "the Train rows' characters by count, then by character, after the four special tokens");
    const cyxwiz::CharacterVocabulary vocabulary = cyxwiz::CharacterVocabularyOf(step);
    const auto train_ids = cyxwiz::EncodeSpeechText(train, vocabulary, nullptr);
    Check(train_ids.offsets == std::vector<int32_t>{0, 4, 7, 10} &&
              std::vector<int32_t>(train_ids.ids.begin(), train_ids.ids.begin() + 4) == std::vector<int32_t>{4, 5, 5, 4} &&
              Decoded(train_ids, 0, vocabulary.tokens) == "abba" && Decoded(train_ids, 1, vocabulary.tokens) == "bad" &&
              Decoded(train_ids, 2, vocabulary.tokens) == "cab",
          "ids in one buffer with offsets; they read back as the normalised Train texts");
    cyxwiz::SpeechUnknownCharacters unknown;
    const auto test_ids = cyxwiz::EncodeSpeechText(test, vocabulary, &unknown);
    Check(test_ids.ids == std::vector<int32_t>{7, 1, 1} &&
              unknown == cyxwiz::SpeechUnknownCharacters{{"\xC3\xA9", 1}, {"\xE2\x82\xAC", 1}},
          "a character the Train rows do not have is [UNK] (1), counted");
    const std::string said = cyxwiz::SpeechUnknownCharactersText("Test", unknown);
    Check(said == "Test: 2 characters the Train rows do not have ('\xC3\xA9' x1, '\xE2\x82\xAC' x1), read as unknown" &&
              cyxwiz::SpeechUnknownCharactersText("Validation", {}).empty(),
          "and said by part: " + said);

    // Case kept: another vocabulary; a changed setting is refused by name.
    const auto kept = Fitted(train, false);
    Check(!kept.lowercase && std::find(kept.tokens.begin(), kept.tokens.end(), "A") != kept.tokens.end() &&
              Has(cyxwiz::SpeechLowercaseChange(vocabulary, false), "turn Lower case back on") &&
              Has(cyxwiz::SpeechLowercaseChange(kept, true), "turn Lower case off") &&
              cyxwiz::SpeechLowercaseChange(vocabulary, true).empty(),
          "the case kept is another vocabulary; reading with the other setting is refused");

    // One character to one: the counts the durations follow do not change.
    const std::string dotted = cyxwiz::NormalizeSpeechText("\xC4\xB0", true), sharp = cyxwiz::NormalizeSpeechText("\xC3\x9F", true);
    Check(dotted == "\xC4\xB1" && sharp == "\xC3\x9F" && cyxwiz::SpeechCharacterCount(dotted) == 1 &&
              cyxwiz::NormalizeSpeechText(" \xC3\x80\xC3\x89x\t", true) == "\xC3\xA0\xC3\xA9x",
          "lower case: dotted capital I to dotless i, sharp s kept, one character each");

    // Another version, or a vocabulary without its setting, is refused by name.
    auto later = step;
    later.state["version"] = {2.0};
    Check(Has(ThrownBy([&] { (void)cyxwiz::CharacterVocabularyOf(later); }), "another version of the Engine"),
          "a later Engine's vocabulary is refused");
    auto unsaid = step;
    unsaid.state.erase("lowercase");
    Check(Has(ThrownBy([&] { (void)cyxwiz::CharacterVocabularyOf(unsaid); }), "whether the case was lowered"),
          "a vocabulary that does not say its case is refused");
}

// The vocabulary and the ids are the backend's Character tokenizer's, for
// texts of every length of character, and for bytes that are not UTF-8.
void TestAsTheTokenizer() {
    const std::vector<std::string> pieces = {"a", "B", "z", " ", "\t", "7", ".", std::string(1, '\0'), "\xC3\xA9", "\xC3\x89", "\xC4\xB0", "\xCE\xA9", "\xE2\x82\xAC",
                                             "\xE2\x84\xAA", "\xE4\xBD\xA0", "\xF0\x9F\x98\x80", "\xC3", "\xA9", "\xE2\x82", "\xF0\x9F", "\xFF", "\xC0\x80", "\xF8\x80", "\xED\xA0\x80"};
    uint32_t state = 7;
    const auto below = [&state](size_t n) { return static_cast<size_t>((state = state * 1664525u + 1013904223u) >> 8) % n; };
    size_t right = 0;
    constexpr size_t kSets = 200;
    for (size_t set = 0; set < kSets; ++set) {
        const bool lowercase = set % 2 == 0;
        std::vector<std::string> texts(40), trimmed;
        for (size_t t = 0; t < texts.size(); ++t) {
            const size_t known = t < 20 ? 3 + below(pieces.size() - 3) : pieces.size();  // the later texts have characters the first do not
            for (size_t n = below(12); n > 0; --n) texts[t] += pieces[below(known)];
            trimmed.push_back(cyxwiz::NormalizeSpeechText(texts[t], false));
        }
        cyxwiz::Tokenizer tokenizer(cyxwiz::TokenizerType::Character);
        tokenizer.SetLowercase(lowercase);
        tokenizer.SetPadding(false);
        tokenizer.SetTruncation(false);
        tokenizer.Train({trimmed.begin(), trimmed.begin() + 20}, 1, -1);

        cyxwiz::CharacterCounts counts;
        for (size_t t = 0; t < 20; ++t) counts.Add(texts[t]);
        const auto step = counts.Fit(lowercase, "t");
        const auto vocabulary = cyxwiz::CharacterVocabularyOf(step);
        cyxwiz::SpeechUnknownCharacters unknown, expected_unknown;
        const auto ids = cyxwiz::EncodeSpeechText(texts, vocabulary, &unknown);
        bool same = vocabulary.tokens == tokenizer.GetVocabulary().GetWords() && step.fitted_on == 20;
        for (size_t t = 0; t < texts.size(); ++t) {
            const auto tokens = tokenizer.Tokenize(trimmed[t]);
            same = same && std::equal(ids.ids.begin() + ids.offsets[t], ids.ids.begin() + ids.offsets[t + 1], tokens.token_ids.begin(), tokens.token_ids.end());
            for (size_t i = 0; i < tokens.token_ids.size(); ++i)
                if (tokens.token_ids[i] == tokenizer.GetUnkId()) ++expected_unknown[tokens.tokens[i]];
        }
        right += same && unknown == expected_unknown;
    }
    Check(right == kSets, "random texts have the vocabulary, the ids and the unknown characters of the tokenizer: " + std::to_string(right) + " of " + std::to_string(kSets));
}

// The numbers of rows 0, 1, ..., beside the frames of their recordings.
cyxwiz::CountedLists Lists(const std::vector<std::vector<double>>& numbers, const std::vector<int64_t>& frames) {
    cyxwiz::CountedLists lists;
    for (size_t row = 0; row < numbers.size(); ++row) lists.Add(row, numbers[row], frames[row]);
    return lists;
}
std::string NameOf(size_t row) { return "row " + std::to_string(row + 1); }

void TestDurationsSum() {
    std::cout << "durations against the Mel frames\n";
    using V = std::vector<int32_t>;
    Check(cyxwiz::FitSpeechDurations({3, 4, 1}, 6) == V{3, 3, 0},
          "2 too many, the last token 1: it goes to 0 and the one before gives the rest");
    Check(cyxwiz::FitSpeechDurations({1, 0, 0}, 0) == V{0, 0, 0}, "past tokens of 0 to the first; never below 0");
    Check(cyxwiz::FitSpeechDurations({3, 4, 5}, 14) == V{3, 4, 7}, "2 too few: the last token takes them");
    Check(cyxwiz::FitSpeechDurations({3, 4, 5}, 11) == V{3, 4, 4}, "1 too many: from the last token");
    Check(cyxwiz::FitSpeechDurations({3, 4, 5}, 12) == V{3, 4, 5}, "the same sum: unchanged");
    Check(!cyxwiz::FitSpeechDurations({3, 4, 5}, 15) && !cyxwiz::FitSpeechDurations({3, 4, 5}, 9),
          "3 frames off either way: not fitted");

    cyxwiz::audio::AudioFeatureSpec spec;
    spec.sample_rate = 8000;
    spec.n_fft = 256;
    spec.hop_length = 64;
    const int64_t frames = cyxwiz::audio::FrameCount(spec, 8000);  // 1 s at 8 kHz
    const std::vector<double> fits = {60, static_cast<double>(frames - 61)};  // 1 frame short: fitted
    const std::vector<double> off = {60, static_cast<double>(frames - 57)};   // 3 too many
    Check(frames == 126 && cyxwiz::SpeechDurationsRefusal(Lists({fits, {}}, {frames, frames}), {}, spec.HopLength(), 8000, NameOf).empty(),
          "1 frame off and a row without durations: read");
    const std::string refused =
        cyxwiz::SpeechDurationsRefusal(Lists({fits, off, {}}, {frames, frames, frames}), {}, spec.HopLength(), 8000, NameOf);
    Check(Has(refused, "1 recording has durations more than 2 frames from their Mel frames (hop 64 samples at 8000 Hz)") &&
              Has(refused, "row 2: 129 frames of durations for 126"),
          "3 off: refused naming the row, both numbers and the hop: " + refused);
    // The frames are the caller's (a run's prepared sounds), not worked out
    // again from the recording.
    Check(cyxwiz::SpeechDurationsRefusal(Lists({off}, {frames + 3}), {}, spec.HopLength(), 8000, NameOf).empty(),
          "the frames given are the ones the durations are held against");
}

void TestDurationsCount() {
    std::cout << "durations in another unit, against NumPy\n";
    using Unit = cyxwiz::AudioDurationsUnit;
    const fs::path file = fs::path(CYXWIZ_SOURCE_ROOT) / "cyxwiz-engine" / "tests" / "computation_truth" / "fixtures" /
                          "speech_durations_numpy.json";
    std::ifstream in(file);
    Check(in.good(), "the fixture speech_durations_numpy.json is there");
    if (!in.good()) return;
    const nlohmann::json f = nlohmann::json::parse(in);
    std::cout << "    " << f.at("summary").get<std::string>() << "\n";
    std::map<std::string, size_t> cells;
    std::string fault;
    for (const auto& c : f.at("cases")) {
        cyxwiz::AudioDurationsCount count;
        const std::string unit = c.at("unit").get<std::string>();
        if (!cyxwiz::ReadAudioDurationsUnit(unit, count.unit)) fault = "no unit " + unit;
        if (count.unit == Unit::Frames) {
            count.hop = c.at("hop").get<int>();
            count.rate = c.at("rate").get<int>();
        }
        const auto read = cyxwiz::ParseSpeechDurations(c.at("cell").get<std::string>(), count.unit);
        if (!read || cyxwiz::SpeechDurationsToMelFrames(*read, count, c.at("mel_hop").get<int>(), c.at("mel_rate").get<int>()) !=
                         c.at("mel_frames").get<std::vector<int32_t>>())
            fault = unit + ", hop " + c.at("mel_hop").dump() + ": " + c.at("cell").get<std::string>().substr(0, 60);
        ++cells[unit];
    }
    Check(fault.empty() && cells["frames"] > 0 && cells["seconds"] > 0 && cells["milliseconds"] > 0,
          "every cell gives NumPy's Mel frames" + (fault.empty() ? std::string() : " (" + fault + ")"));

    using V = std::vector<int32_t>;
    Check(cyxwiz::SpeechDurationsToMelFrames({3, 0, 2147483647}, {}, 64, 8000) == V{3, 0, 2147483647},
          "Mel frames are taken as they are");
    Check(cyxwiz::SpeechDurationsToMelFrames({2147483647, 1}, {Unit::Seconds}, 1, 384000).front() == 2147483647,
          "a number no recording is as long as stays a number (its row is refused)");
    Check(!ThrownBy([] { (void)cyxwiz::SpeechDurationsToMelFrames({1}, {Unit::Frames, 0, 22050}, 64, 8000); }).empty(),
          "a hop of 0 is an error");

    // Three rows whose durations were made at 256 samples and 22050 Hz, for a
    // Mel of 128 samples at 8000 Hz.
    cyxwiz::audio::AudioFeatureSpec spec;
    spec.sample_rate = 8000;
    spec.n_fft = 256;
    spec.hop_length = 128;
    std::vector<std::vector<double>> numbers = {{40, 30, 17},   // 87 -> 63.13
                                                {50, 37}, {60, 1, 26}};  // ends at 43.54 and 44.26: the second has 0 frames
    const std::vector<int64_t> frames = {63, 64, 63};
    const cyxwiz::AudioDurationsCount source{Unit::Frames, 256, 22050};
    const auto lists = Lists(numbers, frames);
    const auto check = cyxwiz::CheckSpeechDurations(lists, source, spec.HopLength(), 8000);
    Check(check.checked == 3 && check.off.empty() && check.moved == 1 && check.emptied == 1,
          "read as they were made: 3 add up, 1 moved, 1 character left with 0 frames (" + std::to_string(check.moved) + ", " +
              std::to_string(check.emptied) + ")");
    const auto wrong = cyxwiz::CheckSpeechDurations(lists, {}, spec.HopLength(), 8000);
    Check(wrong.off.size() == 3 && wrong.off[0].sum == 87 && wrong.off[0].frames == 63 && wrong.moved == 0,
          "read as Mel frames: all three are off");
    const std::string as_mel = cyxwiz::SpeechDurationsRefusal(lists, {}, spec.HopLength(), 8000, NameOf);
    Check(Has(as_mel, "3 recordings have durations more than 2 frames") && Has(as_mel, "87 frames of durations for 63") &&
              Has(as_mel, "say what they are counted in"),
          "refused, and where to say it: " + as_mel);
    const std::string as_ms = cyxwiz::SpeechDurationsRefusal(lists, {Unit::Milliseconds}, spec.HopLength(), 8000, NameOf);
    Check(Has(as_ms, "durations, read as milliseconds, more than 2 frames"), "the unit they were read in: " + as_ms);
    Check(Has(cyxwiz::SpeechDurationsRefusal(lists, {Unit::Frames, 64, 16000}, spec.HopLength(), 8000, NameOf),
              "read as 64-sample frames at 16000 Hz,"),
          "the hop and rate they were read at");
    const auto suggested = cyxwiz::SuggestSpeechDurationsCount(lists, spec.HopLength(), 8000);
    Check(suggested && *suggested == source, "the common hop and rate at which every row adds up is found: " +
                                                 (suggested ? cyxwiz::AudioDurationsCountText(*suggested) : "none"));
    numbers[1] = {500, 37};
    Check(!cyxwiz::SuggestSpeechDurationsCount(Lists(numbers, frames), spec.HopLength(), 8000), "one row that fits none: no hint");
    numbers[1] = {50.5, 36.5};
    Check(!cyxwiz::SuggestSpeechDurationsCount(Lists(numbers, frames), spec.HopLength(), 8000), "numbers that are not whole: no hint");
}

// The start of a file of recordings, and the columns an old graph's roles are
// found in.
void TestHead(const fs::path& root) {
    std::cout << "the start of a file of recordings\n";
    const fs::path folder = root / "head";
    using R = cyxwiz::PairedSpeechRole;
    // LJSpeech's shape: pipes, no header, a quote character inside a text.
    WriteBytes(folder / "metadata.csv", Lines({"LJ001-0001|Printing, in the \"only\" sense|printing in the only sense",
                                               "LJ001-0002|in being comparatively modern.|in being comparatively modern."},
                                              "\n"));
    const auto plain = cyxwiz::ReadPairedSpeechHead(folder / "metadata.csv", '\0', true, '"', 5);
    Check(plain.error.empty() && plain.delimiter == '|' && plain.columns.size() == 3 && plain.rows.size() == 1 &&
              plain.first_line.rfind("LJ001-0001|Printing", 0) == 0,
          "the pipe is found; read with a header, its first line is the header: " + std::string(1, plain.delimiter));
    const auto lj = cyxwiz::ReadPairedSpeechHead(folder / "metadata.csv", '|', false, '\0', 5);
    Check(lj.error.empty() && lj.columns == std::vector<std::string>{"column 1", "column 2", "column 3"} &&
              lj.rows.size() == 2 && lj.rows[0].size() == 3 && lj.rows[0][1] == "Printing, in the \"only\" sense",
          "no header, no quote: columns 1 to 3, the first line a row, a quote kept as text");
    Check(cyxwiz::FindPairedSpeechColumn(lj.columns, R::Audio, {}) == 0 &&
              cyxwiz::FindPairedSpeechColumn(lj.columns, R::Text, {}) == -1 &&
              cyxwiz::FindPairedSpeechColumn(lj.columns, R::Text, "column 3") == 2,
          "no header: the audio from column 1, the text only when picked");
    const auto two = cyxwiz::ReadPairedSpeechHead(folder / "metadata.csv", '|', false, '\0', 1);
    Check(two.rows.size() == 1, "rows: at most the count asked");

    WriteBytes(folder / "named.csv", Lines({"Speaker_ID,Transcription,Path,notes", "ann,hello,wavs/0.wav,x"}, "\r\n"));
    const auto named = cyxwiz::ReadPairedSpeechHead(folder / "named.csv", '\0', true, '"', 5);
    Check(named.delimiter == ',' && named.columns == std::vector<std::string>{"Speaker_ID", "Transcription", "Path", "notes"},
          "a header's names, as written");
    Check(cyxwiz::FindPairedSpeechColumn(named.columns, R::Audio, {}) == 2 &&
              cyxwiz::FindPairedSpeechColumn(named.columns, R::Text, {}) == 1 &&
              cyxwiz::FindPairedSpeechColumn(named.columns, R::Speaker, {}) == 0 &&
              cyxwiz::FindPairedSpeechColumn(named.columns, R::Durations, {}) == -1 &&
              cyxwiz::FindPairedSpeechColumn(named.columns, R::Group, {}) == -1,
          "found by name in any case: path, transcription, speaker_id; no durations; a group only when picked");
    Check(cyxwiz::FindPairedSpeechColumn(named.columns, R::Text, "sentence") == -1 &&
              cyxwiz::FindPairedSpeechColumn(named.columns, R::Group, "notes") == 3,
          "a picked name: its column, or -1 when the file has none");

    WriteBytes(folder / "wide.csv", std::string("\xFF\xFE" "f\0i\0l\0e\0", 10));
    Check(Has(cyxwiz::ReadPairedSpeechHead(folder / "wide.csv", '\0', true, '"', 5).error, "UTF-16"),
          "a UTF-16 file: the reason, as the listing says it");
    Check(Has(cyxwiz::ReadPairedSpeechHead(folder / "none.csv", '\0', true, '"', 5).error, "cannot be opened"),
          "a file that is not there: the reason");
}

// The fixture's file as a table with its recordings, each speaker's rows in one
// part of the split.
cyxwiz::test::Recordings FixtureTable(const nlohmann::json& f) {
    const fs::path file = fs::path(CYXWIZ_SOURCE_ROOT) / "cyxwiz-engine" / "tests" / "computation_truth" / "fixtures" / "data_parity" /
                          f.at("csv").get<std::string>();
    cyxwiz::test::Recordings set;
    set.folder = file.parent_path();
    set.rate = f.at("sample_rate").get<int>();
    set.lowercase = f.at("lowercase").get<bool>();
    set.group = f.at("group_column").get<std::string>();
    set.table = cyxwiz::test::LoadTable(file, "parity", '|');
    return set;
}

// The split and the Mel Spectrogram the fixture was made with.
cyxwiz::test::RecordingsRun FixtureRun(const nlohmann::json& f) {
    cyxwiz::test::RecordingsRun run;
    cyxwiz::AudioPreprocessingConfig& mel = run.features;
    mel.has_feature_node = true;
    mel.feature_type = cyxwiz::AudioFeatureType::MelSpectrogram;
    mel.spec.sample_rate = f.at("sample_rate").get<int>();
    mel.spec.n_fft = f.at("n_fft").get<int>();
    mel.spec.hop_length = f.at("hop").get<int>();
    mel.spec.n_mels = f.at("n_mels").get<int>();
    mel.spec.power = 2.0f;
    mel.spec.scale = cyxwiz::audio::FeatureScale::Decibel;
    mel.spec.top_db = f.at("top_db").get<float>();
    const nlohmann::json& s = f.at("split");
    run.split = {s.at("train").get<float>(), s.at("val").get<float>(), s.at("test").get<float>(), false, s.at("seed").get<uint32_t>()};
    run.split.shuffle = s.at("shuffle").get<bool>();
    const nlohmann::json& batching = f.at("batching");
    run.batch_size = batching.at("batch_size").get<int>();
    run.seed = batching.at("loader_seed").get<uint32_t>();
    // No Validation row has a speaker of Train's, so that pin can only stay unwired.
    run.wired = {cyxwiz::kSpeechTextField, cyxwiz::kSpeechAudioField, cyxwiz::kSpeechDurationsField};
    return run;
}

std::optional<nlohmann::json> Fixture() {
    std::ifstream in(fs::path(CYXWIZ_SOURCE_ROOT) / "cyxwiz-engine" / "tests" / "computation_truth" / "fixtures" / "data_parity_speech.json");
    Check(in.good(), "data_parity_speech.json is readable");
    return in.good() ? std::optional(nlohmann::json::parse(in)) : std::nullopt;
}

template <typename T>
std::vector<T> Read(const cyxwiz::Tensor& t) {
    const T* data = t.ReadData<T>();
    return std::vector<T>(data, data + t.NumElements());
}

// The fixture's file as the Engine reads it, against Python on the same file.
void TestAgainstPython(const nlohmann::json& f) {
    std::cout << "against Python: " << f.at("summary").get<std::string>() << " (torch "
              << f.at("torch_version").get<std::string>() << ")\n";
    const cyxwiz::test::Recordings recordings = FixtureTable(f);
    const auto batcher = cyxwiz::test::RecordingsOf(recordings, FixtureRun(f));
    std::vector<int64_t> every(static_cast<size_t>(recordings.table->num_rows()));
    std::iota(every.begin(), every.end(), 0);
    const auto cells = [&](const char* column) {
        std::vector<std::string> read;
        std::string error;
        (void)batcher->ColumnTextAtRows(column, every, read, error);
        for (auto& text : read) text = cyxwiz::NormalizeSpeechText(text, false);
        return read;
    };
    const auto files = f.at("files").get<std::vector<std::string>>();
    const auto texts = f.at("texts").get<std::vector<std::string>>();
    Check(cells("file") == files && cells("text") == texts && cells("speaker") == f.at("speakers").get<std::vector<std::string>>(),
          "the rows, texts (a quoted one with quotes and spaces) and speakers are the csv module's");

    std::vector<int> partition;
    std::vector<size_t> parts[3];
    for (size_t row = 0; row < files.size(); ++row) {
        const auto part = batcher->SourceSamplePart(row);
        partition.push_back(part ? static_cast<int>(*part) : -1);
        if (part) parts[static_cast<size_t>(*part)].push_back(row);
    }
    Check(partition == f.at("partition").get<std::vector<int>>(), "the split keeps each speaker's rows in one part, as Python's");

    const auto steps = batcher->PrepareFittedSteps({}, true);
    const auto learned = cyxwiz::test::LearnedBy(steps);
    Check(learned.vocabulary && learned.vocabulary->tokens == f.at("tokens").get<std::vector<std::string>>(),
          "the vocabulary is Python's Counter of the Train texts, by count then character");
    if (!learned.vocabulary) return;
    const auto ids = cyxwiz::EncodeSpeechText(texts, *learned.vocabulary, nullptr);
    Check(ids.offsets == f.at("offsets").get<std::vector<int32_t>>() && ids.ids == f.at("ids").get<std::vector<int32_t>>(),
          "every row's ids and offsets are Python's");
    size_t place = 0;
    for (const char* part : {"train", "val", "test"}) {
        std::vector<std::string> of;
        for (const size_t row : parts[place++]) of.push_back(texts[row]);
        cyxwiz::SpeechUnknownCharacters unknown;
        (void)cyxwiz::EncodeSpeechText(of, *learned.vocabulary, &unknown);
        Check(unknown == f.at("unknown").at(part).get<cyxwiz::SpeechUnknownCharacters>(),
              std::string(part) + ": the characters read as unknown are Python's");
    }

    // The speakers, of a run on the Train rows alone: another part's have no number.
    const std::vector<size_t>& train = parts[0];
    cyxwiz::test::Recordings of_train = recordings;
    of_train.group.clear();
    of_train.table = recordings.table->Slice(static_cast<int64_t>(train.front()), static_cast<int64_t>(train.size()));
    cyxwiz::test::RecordingsRun speakers = FixtureRun(f);
    speakers.split = {1.0f, 0.0f, 0.0f};
    speakers.split.shuffle = false;
    speakers.shuffle = false;
    speakers.batch_size = static_cast<int>(train.size());
    speakers.wired = {cyxwiz::kSpeechTextField, cyxwiz::kSpeechSpeakerField};
    const auto spoken = cyxwiz::test::RecordingsOf(of_train, speakers);
    const auto map = cyxwiz::test::LearnedBy(spoken->PrepareFittedSteps({}, true)).speakers;
    spoken->SetPhase(cyxwiz::BatcherPhase::Train);
    const cyxwiz::Batch together = spoken->GetNextBatch();
    const auto* number = together.FindField(cyxwiz::kSpeechSpeakerField);
    std::vector<int64_t> numbers;
    for (const size_t row : train) numbers.push_back(f.at("speaker_ids").at(row).get<int64_t>());
    Check(train.back() - train.front() + 1 == train.size() && map == f.at("speaker_map").get<std::vector<std::string>>() && number &&
              Read<int64_t>(number->values) == numbers,
          "the speaker map and every Train row's speaker id are Python's");

    // The Mel Spectrogram of each recording, as a run prepares it.
    const cyxwiz::PreparedAudioSet* set = cyxwiz::PreparedSoundsOf(batcher->Find(cyxwiz::kSpeechAudioField));
    Check(set != nullptr, "the Mel set is prepared");
    if (!set) return;
    const auto sounds = recordings.Sounds();
    const auto frames = f.at("frames").get<std::vector<int32_t>>();
    bool shapes = set->Count() == files.size() && set->Bins() == f.at("n_mels").get<size_t>() && set->FixedFrames() == 0;
    double worst = 0.0;
    for (size_t row = 0; shapes && row < files.size(); ++row) {
        const int64_t i = set->RowOf(sounds->of_row.at(row));
        shapes = i >= 0 && set->Length(static_cast<size_t>(i)) == frames[row];
        if (!shapes) break;
        const auto& want = f.at("mel").at(std::to_string(row));
        const float* got = set->Values(static_cast<size_t>(i));
        shapes = want.size() == static_cast<size_t>(frames[row]) * set->Bins();
        for (size_t k = 0; shapes && k < want.size(); ++k)
            worst = std::max(worst, std::fabs(static_cast<double>(got[k]) - want[k].get<double>()));
    }
    const double tolerance = f.at("mel_tolerance").get<double>();
    std::cout << "    Mel dB: worst difference from torchaudio " << worst << " (tolerance " << tolerance << ")\n";
    Check(shapes, "each recording's own frames, [frames, mels], as torchaudio's (list rows, not padded to the longest)");
    Check(shapes && worst <= tolerance, "the Mel set's values are torchaudio's");
}

template <typename T>
std::vector<T> Flat(const nlohmann::json& rows) {
    std::vector<T> out;
    for (const auto& row : rows)
        for (const auto& v : row) out.push_back(v.get<T>());
    return out;
}

// One batch against Python's: the first difference, empty when there is none.
// The Mel is compared in feature units (x = z * std + mean, Python's
// statistics): the Engine's Mel is within `tolerance` of torchaudio's, and so
// are its fitted mean and std, so a scaled value is within
// (2 + |z|) * tolerance of Python's.
std::string BatchFault(const cyxwiz::Batch& b, const nlohmann::json& want, const nlohmann::json& f,
                       const std::vector<double>& mean, const std::vector<double>& deviation, double tolerance,
                       double& worst) {
    const auto rows = want.at("rows").get<std::vector<int64_t>>();
    const size_t n = rows.size();
    if (b.row_ids != rows) return "the rows";
    if (b.last != want.at("last").get<bool>()) return "last";
    const auto* text = b.FindField(cyxwiz::kSpeechTextField);
    const auto* speaker = b.FindField(cyxwiz::kSpeechSpeakerField);
    const auto* durations = b.FindField(cyxwiz::kSpeechDurationsField);
    const auto* audio = b.FindField(cyxwiz::kSpeechAudioField);
    if (!text || !durations || !audio) return "a field is missing";
    if (speaker) return "a part for the pin that is not wired";
    const auto text_lengths = want.at("text_lengths").get<std::vector<int32_t>>();
    const size_t width = want.at("text").at(0).size();
    if (text->values.Shape() != std::vector<size_t>({n, width}) || Read<int64_t>(text->values) != Flat<int64_t>(want.at("text")))
        return "the text ids";
    if (Read<int32_t>(text->lengths) != text_lengths) return "the text lengths";
    if (durations->values.Shape() != std::vector<size_t>({n, width}) ||
        Read<int32_t>(durations->values) != Flat<int32_t>(want.at("durations")))
        return "the durations";
    if (Read<int32_t>(durations->lengths) != text_lengths) return "the durations' lengths";
    const auto audio_lengths = want.at("audio_lengths").get<std::vector<int32_t>>();
    if (Read<int32_t>(audio->lengths) != audio_lengths) return "the audio lengths";
    const size_t frames = static_cast<size_t>(*std::max_element(audio_lengths.begin(), audio_lengths.end()));
    const size_t bins = mean.size();
    if (audio->values.Shape() != std::vector<size_t>({n, frames, bins})) return "the audio's shape";
    const auto values = Read<float>(audio->values);
    for (size_t i = 0; i < n; ++i) {
        const auto& mel = f.at("mel").at(std::to_string(rows[i]));
        for (size_t t = 0; t < frames; ++t)
            for (size_t k = 0; k < bins; ++k) {
                const float got = values[(i * frames + t) * bins + k];
                if (static_cast<int32_t>(t) >= audio_lengths[i]) {
                    if (got != 0.0f) return "row " + std::to_string(rows[i]) + ": the audio padding is not 0";
                    continue;
                }
                const double z = (mel[t * bins + k].get<double>() - mean[k]) / deviation[k];
                const double off = std::fabs(static_cast<double>(got) - z) * deviation[k] / ((2.0 + std::fabs(z)) * tolerance);
                worst = std::max(worst, off);
                if (!(off <= 1.0)) return "row " + std::to_string(rows[i]) + ": a scaled Mel value";
            }
    }
    return {};
}

// A run's batches of the fixture's file, against the ones Python works out.
void TestBatchesAgainstPython(const nlohmann::json& f) {
    std::cout << "batches against Python\n";
    const cyxwiz::test::Recordings recordings = FixtureTable(f);
    const nlohmann::json& batching = f.at("batching");
    const auto loader_seed = batching.at("loader_seed").get<uint64_t>();
    const double tolerance = f.at("mel_tolerance").get<double>();
    const auto mean = f.at("per_bin").at("mean").get<std::vector<double>>();
    const auto deviation = f.at("per_bin").at("std").get<std::vector<double>>();

    for (const auto& [name, c] : batching.at("cases").items()) {
        const bool drop_last = c.at("drop_last").get<bool>();
        cyxwiz::test::RecordingsRun run = FixtureRun(f);
        run.normalize = "per_bin";
        cyxwiz::test::RecordingsRun with_speakers = run;
        with_speakers.wired.push_back(cyxwiz::kSpeechSpeakerField);
        const std::string unseen = ThrownBy([&] { (void)cyxwiz::test::RecordingsOf(recordings, with_speakers)->PrepareFittedSteps({}, true); });
        Check(Has(unseen, "'speaker'") && Has(unseen, "hold values the Train rows do not have"),
              "the speaker pin wired is refused, naming the first one: " + unseen);
        const auto made = cyxwiz::test::RecordingsOf(recordings, run);
        cyxwiz::PinsBatcher& batcher = *made;
        batcher.SetDropLast(drop_last);
        const auto steps = batcher.PrepareFittedSteps({}, true);
        if (!drop_last) {
            const cyxwiz::AudioBinStatistics fitted = cyxwiz::AudioBinStatisticsOf(*cyxwiz::FindFittedStep(steps, cyxwiz::kAudioBinStatistics));
            double off = 0.0;
            bool same_size = fitted.mean.size() == mean.size() && fitted.std.size() == deviation.size();
            for (size_t k = 0; same_size && k < mean.size(); ++k)
                off = std::max({off, std::fabs(fitted.mean[k] - mean[k]), std::fabs(fitted.std[k] - deviation[k])});
            std::cout << "    per-bin statistics: worst difference from Python " << off << " (tolerance " << tolerance
                      << ")\n";
            Check(same_size && off <= tolerance && fitted.frames == f.at("per_bin").at("frames").get<size_t>(),
                  "the per-bin statistics are the mean and std of the Train rows' real frames, as Python's");
        }
        double worst = 0.0;
        std::string fault;
        size_t compared = 0;
        const auto pass = [&](const nlohmann::json& want, const std::string& what) {
            const size_t batches = batcher.GetNumBatches();
            size_t served = 0;
            while (!batcher.IsEpochComplete() && fault.empty()) {
                const cyxwiz::Batch b = batcher.GetNextBatch();
                if (b.size == 0) break;
                if (served >= want.size()) {
                    fault = what + ": a batch more than Python's";
                    break;
                }
                const std::string why = BatchFault(b, want.at(served), f, mean, deviation, tolerance, worst);
                if (!why.empty()) fault = what + ", batch " + std::to_string(served + 1) + ": " + why;
                ++served;
                ++compared;
            }
            if (fault.empty() && (served != want.size() || batches != want.size()))
                fault = what + ": " + std::to_string(served) + " batches served and " + std::to_string(batches) +
                        " counted, Python's " + std::to_string(want.size());
        };
        batcher.SetPhase(cyxwiz::BatcherPhase::Train);
        for (int epoch = 1; epoch <= batching.at("epochs").get<int>(); ++epoch) {
            batcher.BeginEpoch(cyxwiz::TrainingEpochSeed(loader_seed, epoch));
            pass(c.at("train").at(static_cast<size_t>(epoch - 1)), "Train epoch " + std::to_string(epoch));
        }
        for (const auto& [phase, part] : {std::pair{cyxwiz::BatcherPhase::Val, "val"}, std::pair{cyxwiz::BatcherPhase::Test, "test"}}) {
            batcher.SetPhase(phase);
            batcher.Reset();
            pass(c.at(part), part);
        }
        std::cout << "    " << name << ": " << compared << " batches, the Mel's worst difference " << worst
                  << " of the tolerance\n";
        Check(fault.empty(), name + ": every batch of Train epochs 1-2, Validation and Test is Python's, field by field" +
                                 (fault.empty() ? std::string() : " (" + fault + ")"));
    }
}

}  // namespace

int main() {
    if (!cyxwiz::test::BeginOracleTest("test_paired_speech_source")) return 1;
    const fs::path root = fs::temp_directory_path() / ("cyxwiz_paired_speech_" +
                                                       std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(root);
    cyxwiz::SetProjectCacheRoot(root / "project");
    cyxwiz::TypesOfData::Instance().SetReader(cyxwiz::kSoundType, cyxwiz::MakeSoundReader);
    try {
        TestOtherSetsKeepTheirFingerprint(root);
        TestDurationsCell();
        TestHead(root);
        TestVocabulary();
        TestAsTheTokenizer();
        TestDurationsSum();
        TestDurationsCount();
        if (const auto fixture = Fixture()) {
            TestAgainstPython(*fixture);
            TestBatchesAgainstPython(*fixture);
        }
    } catch (const std::exception& e) {
        std::cout << std::flush;
        std::cerr << "FAIL: " << e.what() << '\n';
        ++failures;
    }
    std::error_code ec;
    fs::remove_all(root, ec);
    std::cout << (failures ? "FAILED: " + std::to_string(failures) + " checks\n" : std::string("all checks passed\n"));
    return failures ? 1 : 0;
}
