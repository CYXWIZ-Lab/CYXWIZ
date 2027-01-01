// The batches of a table of recordings and what is said in them (TOFIX251
// 251.12, TOFIX222): text, speaker, audio and durations, each filled up at the
// end to the batch's longest row with its own lengths, and the batch's
// one-input parts (data, labels, lengths) left empty. Checked row by row
// against what the parts give on their own: the text ids are
// EncodeSpeechText's in the vocabulary fitted on the Train rows, [PAD] after
// them; the speaker ids number the Train rows' names; the durations are the
// column's fitted to the row's own frames in the prepared set (which are the
// frames counted from the recording), 0 after them; the audio is the prepared
// set's Mel frames, as they are or scaled per bin by statistics fitted on the
// Train rows only, 0 after each row's own frames. Only the wired pins are read.
//
// The order: the split with each speaker's rows in one part, Train shuffled
// from the epoch's seed alone, a resumed epoch skipped by place (no row read)
// and then as the straight run. The fitted steps in order (characters, speaker
// names, per-bin statistics), given back to a batcher that may not fit, and
// refused when missing or of another case. Refused by name: no feature node, the
// Audio Augmentation, Normalize per clip, durations more than 2 frames off (the
// first rows by number), and with the speaker pin wired, a Validation or Test
// speaker the Train rows lack.
//
// With pitch (TOFIX251 251.20b): the two fields on the audio's frames, scaled
// by the voiced frames of the Train rows, each speaker's or the whole set's,
// an unseen speaker by the whole set's; a pitch file of its own, so the Mel's
// key does not move and a run without pitch makes and reads none.
// Runs on the device CYXWIZ_TEST_ARRAYFIRE_BACKEND asks for.

#include "audio_file_test_util.h"
#include "oracle/oracle_test.h"
#include "recordings_run_test_util.h"

#include "../src/core/audio_clip_policy.h"
#include "../src/core/audio_features.h"
#include "../src/core/audio_manifest.h"
#include "../src/core/counted_list_reader.h"
#include "../src/core/data_types.h"
#include "../src/core/fitted_step.h"
#include "../src/core/paired_speech_text.h"
#include "../src/core/prepared_audio_set.h"
#include "../src/core/project_cache_dir.h"
#include "../src/core/training_trace_collector.h"
#include <cyxwiz/audio_dsp.h>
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
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using Batcher = std::shared_ptr<cyxwiz::PinsBatcher>;
using cyxwiz::test::BatchesOf;
using cyxwiz::test::LearnedBy;
using cyxwiz::test::LearnedOfRecordings;
using cyxwiz::test::Recordings;
using cyxwiz::test::RecordingsOf;
using cyxwiz::test::RecordingsRun;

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

constexpr int kRate = 8000;
constexpr size_t kBins = 16;  // of the Mel
const std::vector<std::string> kTexts = {"The cat", "a dog",    "Hello there", "ok",      "bird song", "Sea",
                                         "go home", "red",      "Blue sky",    "x y z",   "Mind",      "fin"};
const std::vector<std::string> kSpeakers = {"ann", "bob", "cid", "dee"};

cyxwiz::AudioPreprocessingConfig Mel() {
    cyxwiz::AudioPreprocessingConfig mel;
    mel.has_feature_node = true;
    mel.feature_type = cyxwiz::AudioFeatureType::MelSpectrogram;
    mel.spec.sample_rate = kRate;
    mel.spec.n_fft = 256;
    mel.spec.hop_length = 64;
    mel.spec.n_mels = static_cast<int>(kBins);
    mel.spec.power = 2.0f;
    mel.spec.scale = cyxwiz::audio::FeatureScale::Decibel;
    mel.spec.top_db = 80.0f;
    return mel;
}

double ToneHz(size_t row) { return 300.0 + 70.0 * static_cast<double>(row); }

// The Mel and the pitch of the tones above.
cyxwiz::AudioPreprocessingConfig MelAndPitch(bool per_speaker = true) {
    cyxwiz::AudioPreprocessingConfig config = Mel();
    config.pitch.emplace();
    config.pitch->spec.f_min = 250.0f;
    config.pitch->spec.f_max = 2000.0f;
    config.pitch->per_speaker = per_speaker;
    return config;
}

size_t Samples(size_t row) { return 2000 + 400 * row; }

int64_t Frames(size_t row) {
    cyxwiz::audio::AudioFeatureSpec spec = Mel().spec;
    return cyxwiz::audio::FrameCount(spec, static_cast<int64_t>(Samples(row)));
}

// Frames per character, the remainder on the last, then `off` more on it.
std::vector<int32_t> Durations(size_t row, int off) {
    const size_t characters = kTexts[row].size();
    const int64_t frames = Frames(row);
    std::vector<int32_t> d(characters, static_cast<int32_t>(frames / static_cast<int64_t>(characters)));
    d.back() += static_cast<int32_t>(frames % static_cast<int64_t>(characters)) + off;
    return d;
}

struct SetShape {
    bool speakers = true;
    bool durations = true;
    std::map<size_t, int> off;  // row -> frames its durations are off by (default: row 1 one short, row 2 two over)
    std::map<std::string, std::string> counted = {{"counted_in", "mel_frames"}};  // what the column's numbers count
    int per_frame = 1;                                                            // of them in a Mel frame
    double sounding = 1.0;              // the part of each recording that sounds; the rest is silence
    size_t times = 1;                   // each text this many times over, and four times this many samples past 1
};

// Twelve tones at 8 kHz of 0.25 to 0.8 s with their texts, four speakers
// (row r has speaker r % 4), whose rows stay together.
Recordings WriteSet(const fs::path& folder, const SetShape& shape) {
    Recordings set;
    set.folder = folder;
    set.rate = kRate;
    set.counted = shape.counted;
    for (size_t r = 0; r < kTexts.size(); ++r) {
        set.files.push_back("wavs/r" + std::to_string(r) + ".wav");
        std::vector<float> sound = cyxwiz::test::Tone(Samples(r) * (shape.times > 1 ? 4 * shape.times : 1), ToneHz(r), kRate,
                                                      0.1 + 0.05 * static_cast<double>(r % 5));
        std::fill(sound.begin() + static_cast<std::ptrdiff_t>(shape.sounding * static_cast<double>(sound.size())), sound.end(), 0.0f);
        cyxwiz::test::WriteAudio(folder / set.files.back(), cyxwiz::test::kWav, kRate, sound);
        std::string said;
        for (size_t i = 0; i < shape.times; ++i) said += kTexts[r];
        set.texts.push_back(said);
        if (shape.speakers) set.speakers.push_back(kSpeakers[r % kSpeakers.size()]);
        if (shape.durations) {
            const auto found = shape.off.find(r);
            const int off = found != shape.off.end() ? found->second : r == 1 ? -1 : r == 2 ? 2 : 0;
            std::vector<int32_t> cell = Durations(r, off);
            for (int32_t& d : cell) d *= shape.per_frame;
            set.durations.push_back(cyxwiz::SpeechDurationsText(cell));
        }
    }
    if (shape.speakers) set.group = "speaker";
    return cyxwiz::test::Filled(std::move(set));
}

const cyxwiz::SampleSplitSettings kSplit{0.5f, 0.25f, 0.25f, false, 5};

// The split keeps each speaker's rows in one part, so no run that numbers the
// speakers can read it; its speaker pin is not wired.
const std::vector<std::string> kNoSpeaker = {cyxwiz::kSpeechTextField, cyxwiz::kSpeechAudioField, cyxwiz::kSpeechDurationsField};

RecordingsRun Run(const cyxwiz::AudioPreprocessingConfig& features, int batch_size = 4, uint32_t seed = 7) {
    RecordingsRun run;
    run.features = features;
    run.batch_size = batch_size;
    run.split = kSplit;
    run.seed = seed;
    run.wired = kNoSpeaker;
    return run;
}
RecordingsRun Scaled(const std::string& normalize) {
    RecordingsRun run = Run(Mel());
    run.normalize = normalize;
    return run;
}

std::vector<std::string> Kinds(const std::vector<cyxwiz::FittedStep>& steps) {
    std::vector<std::string> kinds;
    for (const auto& step : steps) kinds.push_back(step.kind);
    return kinds;
}

std::string Joined(const std::vector<std::string>& words) {
    std::string all;
    for (const std::string& word : words) all += (all.empty() ? "" : ", ") + word;
    return all;
}

template <typename T>
std::vector<T> Read(const cyxwiz::Tensor& t) {
    const T* data = t.ReadData<T>();
    return std::vector<T>(data, data + t.NumElements());
}

std::vector<std::string> Names(const cyxwiz::Batch& b) {
    std::vector<std::string> names;
    for (const auto& field : b.fields) names.push_back(field.name);
    return names;
}

// A batch's width: its longest row, in a set with a row longer than `above`
// rounded up to `multiple` and at most the set's longest.
size_t Width(size_t longest_row, size_t longest, size_t multiple, size_t above) {
    if (longest <= above) return longest_row;
    while (longest_row % multiple != 0) ++longest_row;
    return std::min(longest_row, longest);
}

// The texts of `rows` as the model reads them.
cyxwiz::SpeechTokenIds Encoded(const Recordings& set, const std::vector<size_t>& rows, const cyxwiz::CharacterVocabulary& vocabulary,
                               cyxwiz::SpeechUnknownCharacters* unknown = nullptr) {
    std::vector<std::string> texts = set.TextsOf(rows);
    for (std::string& text : texts) text = cyxwiz::NormalizeSpeechText(text, set.lowercase);
    return cyxwiz::EncodeSpeechText(texts, vocabulary, unknown);
}

std::vector<size_t> EveryRow() {
    std::vector<size_t> rows(kTexts.size());
    std::iota(rows.begin(), rows.end(), size_t{0});
    return rows;
}

// The rows' speakers by their place in `names`; -1: it is not there.
std::vector<int32_t> SpeakerIds(const Recordings& set, const std::vector<size_t>& rows, const std::vector<std::string>& names) {
    std::vector<int32_t> ids;
    for (const size_t row : rows) {
        const auto at = std::find(names.begin(), names.end(), set.speakers.empty() ? std::string() : set.speakers[row]);
        ids.push_back(at == names.end() ? -1 : static_cast<int32_t>(at - names.begin()));
    }
    return ids;
}

const cyxwiz::PreparedAudioSet& SoundsIn(const cyxwiz::PinsBatcher& batcher) { return *cyxwiz::PreparedSoundsOf(batcher.Find(cyxwiz::kSpeechAudioField)); }
const cyxwiz::PreparedAudioSet& PitchIn(const cyxwiz::PinsBatcher& batcher) { return *cyxwiz::PreparedPitchOf(batcher.Find(cyxwiz::kSpeechAudioField)); }
// Where the prepared set has a row's recording.
size_t Place(const cyxwiz::PreparedAudioSet& prepared, const Recordings& set, size_t row) {
    return static_cast<size_t>(prepared.RowOf(set.Sounds()->of_row.at(row)));
}

// Every field of `b` against what its rows give on their own, by what the run
// learned; `scale`: the per-bin statistics the audio was scaled by (null: as
// prepared). Returns the first fault, empty when there is none.
std::string Fault(const cyxwiz::Batch& b, const cyxwiz::PinsBatcher& batcher, const LearnedOfRecordings& learned,
                  const Recordings& recordings, const cyxwiz::AudioBinStatistics* scale) {
    const size_t n = b.size;
    if (n == 0 || b.row_ids.size() != n) return "no rows";
    if (!b.data.Shape().empty() || !b.labels.Shape().empty() || b.HasLengths()) return "the one-input parts are not empty";
    std::vector<std::string> expected = {cyxwiz::kSpeechTextField};
    const bool speakers = batcher.Find(cyxwiz::kSpeechSpeakerField), timed = batcher.Find(cyxwiz::kSpeechDurationsField);
    if (speakers) expected.push_back(cyxwiz::kSpeechSpeakerField);
    expected.push_back(cyxwiz::kSpeechAudioField);
    if (timed) expected.push_back(cyxwiz::kSpeechDurationsField);
    if (learned.pitch) {
        expected.push_back(cyxwiz::kSpeechPitchField);
        expected.push_back(cyxwiz::kSpeechVoicedField);
    }
    if (Names(b) != expected) return "the fields are not the wired pins, then pitch and voiced, in order";

    const auto* text = b.FindField(cyxwiz::kSpeechTextField);
    const auto* audio = b.FindField(cyxwiz::kSpeechAudioField);
    std::vector<size_t> rows(b.row_ids.begin(), b.row_ids.end());
    const auto ids = Encoded(recordings, rows, *learned.vocabulary);
    size_t width = 0;
    for (size_t i = 0; i < n; ++i) width = std::max<size_t>(width, static_cast<size_t>(ids.offsets[i + 1] - ids.offsets[i]));
    size_t longest_text = 0;
    const auto all = Encoded(recordings, EveryRow(), *learned.vocabulary);
    for (size_t i = 0; i < recordings.texts.size(); ++i)
        longest_text = std::max<size_t>(longest_text, static_cast<size_t>(all.offsets[i + 1] - all.offsets[i]));
    width = Width(width, longest_text, 16, 64);
    if (text->values.Shape() != std::vector<size_t>({n, width}) || text->values.GetDataType() != cyxwiz::DataType::Int64)
        return "text is not Int64 [rows, longest text]";
    const auto text_values = Read<int64_t>(text->values);
    const auto text_lengths = Read<int32_t>(text->lengths);
    for (size_t i = 0; i < n; ++i) {
        const int32_t own = ids.offsets[i + 1] - ids.offsets[i];
        if (text_lengths[i] != own) return "row " + std::to_string(rows[i]) + ": text length";
        for (size_t t = 0; t < width; ++t) {
            const int64_t want = static_cast<int32_t>(t) < own ? ids.ids[ids.offsets[i] + t] : 0;
            if (text_values[i * width + t] != want) return "row " + std::to_string(rows[i]) + ": text id " + std::to_string(t);
        }
    }
    if (speakers) {
        const auto* speaker = b.FindField(cyxwiz::kSpeechSpeakerField);
        if (speaker->values.Shape() != std::vector<size_t>({n}) || speaker->HasLengths() ||
            speaker->values.GetDataType() != cyxwiz::DataType::Int64)
            return "speaker is not Int64 [rows] without lengths";
        const auto want = SpeakerIds(recordings, rows, learned.speakers);
        const auto got = Read<int64_t>(speaker->values);
        for (size_t i = 0; i < n; ++i)
            if (got[i] != want[i]) return "row " + std::to_string(rows[i]) + ": speaker id";
    }

    const cyxwiz::PreparedAudioSet& set = SoundsIn(batcher);
    const size_t bins = kBins;
    std::vector<int32_t> own_frames(n);
    size_t frames = 0;
    for (size_t i = 0; i < n; ++i) {
        own_frames[i] = set.Length(Place(set, recordings, rows[i]));
        frames = std::max<size_t>(frames, static_cast<size_t>(own_frames[i]));
    }
    size_t longest_frames = 0;
    for (size_t i = 0; i < set.Count(); ++i) longest_frames = std::max<size_t>(longest_frames, static_cast<size_t>(set.Length(i)));
    frames = Width(frames, longest_frames, 32, 256);
    if (timed) {
        const auto* durations = b.FindField(cyxwiz::kSpeechDurationsField);
        if (durations->values.Shape() != std::vector<size_t>({n, width}) ||
            durations->values.GetDataType() != cyxwiz::DataType::Int32 || Read<int32_t>(durations->lengths) != text_lengths)
            return "durations are not Int32 [rows, longest text] with the text's lengths";
        const auto got = Read<int32_t>(durations->values);
        cyxwiz::AudioDurationsCount count;
        (void)cyxwiz::CountsInASound(recordings.counted, count);
        for (size_t i = 0; i < n; ++i) {
            const auto want = cyxwiz::FitSpeechDurations(
                cyxwiz::SpeechDurationsToMelFrames(*cyxwiz::ParseSpeechDurations(recordings.durations[rows[i]], count.unit), count,
                                                   Mel().spec.HopLength(), kRate),
                own_frames[i]);
            int64_t sum = 0;
            for (size_t t = 0; t < width; ++t) {
                const int32_t w = t < want->size() ? (*want)[t] : 0;
                if (got[i * width + t] != w) return "row " + std::to_string(rows[i]) + ": duration " + std::to_string(t);
                sum += got[i * width + t];
            }
            if (sum != own_frames[i]) return "row " + std::to_string(rows[i]) + ": the durations do not add up to its frames";
        }
    }
    if (audio->values.Shape() != std::vector<size_t>({n, frames, bins}) ||
        audio->values.GetDataType() != cyxwiz::DataType::Float32 || Read<int32_t>(audio->lengths) != own_frames)
        return "audio is not Float32 [rows, longest frames, bins] with each row's own frames";
    const auto values = Read<float>(audio->values);
    for (size_t i = 0; i < n; ++i) {
        const float* stored = set.Values(Place(set, recordings, rows[i]));
        for (size_t f = 0; f < frames; ++f)
            for (size_t k = 0; k < bins; ++k) {
                const float got = values[(i * frames + f) * bins + k];
                if (static_cast<int32_t>(f) >= own_frames[i]) {
                    if (got != 0.0f) return "row " + std::to_string(rows[i]) + ": padding is not 0";
                    continue;
                }
                const float x = stored[f * bins + k];
                if (!scale) {
                    if (got != x) return "row " + std::to_string(rows[i]) + ": audio value";
                    continue;
                }
                const double want = (x - scale->mean[k]) / scale->std[k];
                if (std::abs(got - want) > 1e-4 * std::max(1.0, std::abs(want)))
                    return "row " + std::to_string(rows[i]) + ": scaled audio value";
            }
    }
    if (learned.pitch) {
        const auto* pitch = b.FindField(cyxwiz::kSpeechPitchField);
        const auto* voiced = b.FindField(cyxwiz::kSpeechVoicedField);
        for (const auto* field : {pitch, voiced})
            if (field->values.Shape() != std::vector<size_t>({n, frames, 1}) ||
                field->values.GetDataType() != cyxwiz::DataType::Float32 || Read<int32_t>(field->lengths) != own_frames)
                return field->name + " is not Float32 [rows, the audio's frames, 1] with the audio's lengths";
        const auto z = Read<float>(pitch->values), has = Read<float>(voiced->values);
        const cyxwiz::PreparedAudioSet& hertz = PitchIn(batcher);
        const auto speaker = SpeakerIds(recordings, rows, learned.scaled_speakers);
        for (size_t i = 0; i < n; ++i) {
            const float* stored = hertz.Values(Place(hertz, recordings, rows[i]));
            const auto& scaled_by = learned.pitch->Of(speaker[i]);
            for (size_t f = 0; f < frames; ++f) {
                const float hz = static_cast<int32_t>(f) < own_frames[i] ? stored[f] : 0.0f;
                const double want = hz > 0.0f ? (std::log(static_cast<double>(hz)) - scaled_by.mean) / scaled_by.std : 0.0;
                if (has[i * frames + f] != (hz > 0.0f ? 1.0f : 0.0f)) return "row " + std::to_string(rows[i]) + ": voiced";
                if (std::abs(z[i * frames + f] - want) > 1e-4 * std::max(1.0, std::abs(want)))
                    return "row " + std::to_string(rows[i]) + ": pitch";
            }
        }
    }
    return {};
}

struct Pass {
    std::vector<std::vector<int64_t>> rows;
    std::vector<std::vector<int64_t>> text;
    std::vector<std::vector<float>> audio;
    std::vector<bool> last;
    std::string fault;
    bool operator==(const Pass& o) const { return rows == o.rows && text == o.text && audio == o.audio; }
};

Pass Drain(cyxwiz::PinsBatcher& batcher, const LearnedOfRecordings& learned, const Recordings& entry,
           const cyxwiz::AudioBinStatistics* scale = nullptr) {
    Pass pass;
    while (!batcher.IsEpochComplete()) {
        const cyxwiz::Batch b = batcher.GetNextBatch();
        if (b.size == 0) break;
        if (pass.fault.empty()) pass.fault = Fault(b, batcher, learned, entry, scale);
        pass.rows.push_back(b.row_ids);
        pass.text.push_back(Read<int64_t>(b.FindField(cyxwiz::kSpeechTextField)->values));
        pass.audio.push_back(Read<float>(b.FindField(cyxwiz::kSpeechAudioField)->values));
        pass.last.push_back(b.last);
    }
    return pass;
}

std::set<int64_t> RowsOf(const Pass& pass) {
    std::set<int64_t> rows;
    for (const auto& batch : pass.rows) rows.insert(batch.begin(), batch.end());
    return rows;
}

void TestFields(const fs::path& root) {
    std::cout << "the fields, row by row\n";
    const Recordings entry = WriteSet(root / "fields", {});
    const Batcher made = RecordingsOf(entry, Run(Mel()));
    cyxwiz::PinsBatcher& batcher = *made;
    const auto steps = batcher.PrepareFittedSteps({}, true);
    const LearnedOfRecordings learned = LearnedBy(steps);
    Check(Kinds(steps) == std::vector<std::string>({cyxwiz::kTextCharacters}) && steps[0].node == "text",
          "one step, the text pin's characters: the speakers' pin is not wired, so nobody numbers them");
    const auto& train_rows = batcher.Part(cyxwiz::BatcherPhase::Train);
    const auto& val_rows = batcher.Part(cyxwiz::BatcherPhase::Val);
    Check(train_rows.size() == 6 && val_rows.size() == 3 && batcher.Part(cyxwiz::BatcherPhase::Test).size() == 3,
          "the split keeps each speaker's three rows in one part: 6 / 3 / 3");
    bool lowered = true;
    for (const auto& token : learned.vocabulary->tokens) lowered = lowered && token != "T" && token != "H";
    Check(lowered && learned.vocabulary->lowercase, "the vocabulary is of the lowered texts");
    // Fitted on the Train rows only: a Validation row has a character they lack.
    cyxwiz::SpeechUnknownCharacters unknown;
    (void)Encoded(entry, val_rows, *learned.vocabulary, &unknown);
    cyxwiz::CharacterCounts counts;
    for (const std::string& text : entry.TextsOf(train_rows)) counts.Add(cyxwiz::NormalizeSpeechText(text, true));
    Check(learned.vocabulary->tokens == cyxwiz::CharacterVocabularyOf(counts.Fit(true, {})).tokens && !unknown.empty(),
          "the vocabulary is the Train rows' (a Validation row has a character they lack)");

    batcher.SetPhase(cyxwiz::BatcherPhase::Train);
    batcher.BeginEpoch(3);
    const Pass train = Drain(batcher, learned, entry);
    Check(train.fault.empty(), "every Train batch's fields are its rows' (" + train.fault + ")");
    Check(train.rows.size() == 2 && train.rows[0].size() == 4 && RowsOf(train) == std::set<int64_t>(train_rows.begin(), train_rows.end()) &&
              train.last == std::vector<bool>({false, true}),
          "two batches, every Train row once, the last one marked last");
    for (const auto phase : {cyxwiz::BatcherPhase::Val, cyxwiz::BatcherPhase::Test}) {
        batcher.SetPhase(phase);
        batcher.Reset();
        const Pass held_out = Drain(batcher, learned, entry);
        Check(held_out.fault.empty() && held_out.rows.size() == 1, "and so are the held out rows' (" + held_out.fault + ")");
    }

    // Every speaker in Train: their ids by name.
    Recordings mixed = entry;
    mixed.group.clear();
    RecordingsRun all = Run(Mel());
    all.wired.push_back(cyxwiz::kSpeechSpeakerField);
    all.split = {0.75f, 0.25f, 0.0f, false, 5};
    const Batcher named = RecordingsOf(mixed, all);
    const auto numbered = named->PrepareFittedSteps({}, true);
    const Pass speaking = Drain(*named, LearnedBy(numbered), mixed);
    Check(Kinds(numbered) == std::vector<std::string>({cyxwiz::kTextCharacters, cyxwiz::kCategoryValues}) &&
              LearnedBy(numbered).speakers == kSpeakers,
          "the speaker pin wired: the characters, then the Train rows' speakers by name");
    Check(speaking.fault.empty() && speaking.rows.size() == 3, "every part of a batch is of its rows (" + speaking.fault + ")");

    // Only what is wired is read.
    RecordingsRun few = Run(Mel());
    few.wired = {cyxwiz::kSpeechTextField};
    const Batcher texts = RecordingsOf(entry, few);
    (void)texts->PrepareFittedSteps({}, true);
    Check(Names(texts->GetNextBatch()) == std::vector<std::string>({cyxwiz::kSpeechTextField}) && !texts->Find(cyxwiz::kSpeechAudioField),
          "a model of the texts alone opens no recording");

    // The frames the durations are held against are the frames counted from
    // the recording: the prepared set's own frames are FrameCount's.
    const cyxwiz::PreparedAudioSet& set = SoundsIn(batcher);
    const auto spec = cyxwiz::AudioFeatureSpecOf(Mel(), kRate);
    bool same = true;
    for (const size_t row : EveryRow())
        same = same && set.Length(Place(set, entry, row)) == cyxwiz::audio::FrameCount(spec, cyxwiz::RecordingSamples(*entry.Sounds()->Of(row), kRate));
    Check(same, "each row's frames in the set are the frames counted from its recording");

    // By number, as Validation reads them.
    const auto picked = batcher.GetSourceSamples({5, 0});
    Check(picked && picked->row_ids == std::vector<int64_t>({5, 0}) && Fault(*picked, batcher, learned, entry, nullptr).empty(),
          "rows by number, in the order asked");
    Check(Has(ThrownBy([&] { (void)batcher.GetSourceSamples({12}); }), "outside the 12 rows"),
          "a row past the set is refused");
    Check(batcher.SourceSamplePart(train_rows[0]) == cyxwiz::BatcherPhase::Train && batcher.SourceSampleName(3) == "r3.wav",
          "a row's part and name");
}

// Long recordings and texts: a few batch widths, not one per length; every
// row's own steps and values as before, zeros after them.
void TestLongRowsRoundedUp(const fs::path& root) {
    SetShape shape;
    shape.durations = false;
    shape.times = 9;
    const Recordings entry = WriteSet(root / "long", shape);
    const Batcher made = RecordingsOf(entry, Run(Mel(), 2, 3));
    cyxwiz::PinsBatcher& batcher = *made;
    const LearnedOfRecordings learned = LearnedBy(batcher.PrepareFittedSteps({}, true));
    std::set<size_t> frames, characters;
    std::string fault;
    size_t rounded = 0;
    for (const cyxwiz::BatcherPhase phase : {cyxwiz::BatcherPhase::Train, cyxwiz::BatcherPhase::Val, cyxwiz::BatcherPhase::Test}) {
        batcher.SetPhase(phase);
        batcher.Reset();
        while (!batcher.IsEpochComplete()) {
            const cyxwiz::Batch b = batcher.GetNextBatch();
            if (fault.empty()) fault = Fault(b, batcher, learned, entry, nullptr);
            const auto* audio = b.FindField(cyxwiz::kSpeechAudioField);
            frames.insert(audio->values.Shape()[1]);
            characters.insert(b.FindField(cyxwiz::kSpeechTextField)->values.Shape()[1]);
            const auto own = Read<int32_t>(audio->lengths);
            rounded += static_cast<size_t>(*std::max_element(own.begin(), own.end())) < audio->values.Shape()[1];
        }
    }
    Check(fault.empty(), "long rows: every field is its rows', the rounded-up steps 0 (" + fault + ")");
    Check(rounded > 0, "long rows: some batch is wider than its longest recording");
    size_t longest = 0;
    for (size_t i = 0; i < SoundsIn(batcher).Count(); ++i) longest = std::max(longest, static_cast<size_t>(SoundsIn(batcher).Length(i)));
    bool few = *frames.rbegin() <= longest;
    for (const size_t f : frames) few = few && (f % 32 == 0 || f == longest);
    for (const size_t c : characters) few = few && (c % 16 == 0 || c == *characters.rbegin());
    Check(few, "long rows: the widths are multiples, never past the set's longest recording");
}

double SecondsOf(const Recordings& set, int64_t row) { return set.Sounds()->Of(static_cast<size_t>(row))->Seconds(); }

void TestOrderAndResume(const fs::path& root) {
    std::cout << "the order from the epoch's seed; a resumed epoch\n";
    const Recordings entry = WriteSet(root / "order", {});
    LearnedOfRecordings learned;
    const auto make = [&] {
        Batcher b = RecordingsOf(entry, Run(Mel()));
        learned = LearnedBy(b->PrepareFittedSteps({}, true));
        b->SetPhase(cyxwiz::BatcherPhase::Train);
        return b;
    };
    auto straight = make();
    straight->BeginEpoch(11);
    const Pass first = Drain(*straight, learned, entry);
    straight->BeginEpoch(12);
    (void)Drain(*straight, learned, entry);
    straight->BeginEpoch(11);
    const Pass again = Drain(*straight, learned, entry);
    Check(first == again && !first.rows.empty(), "the same epoch seed gives the same batches, value for value");

    auto resumed = make();
    resumed->BeginEpoch(11);
    resumed->SkipBatches(1);
    const Pass rest = Drain(*resumed, learned, entry);
    Check(rest.rows.size() + 1 == first.rows.size() && std::equal(rest.rows.begin(), rest.rows.end(), first.rows.begin() + 1) &&
              std::equal(rest.text.begin(), rest.text.end(), first.text.begin() + 1) &&
              std::equal(rest.audio.begin(), rest.audio.end(), first.audio.begin() + 1),
          "the rest of the epoch is the straight run's, value for value");
    // The same when what the pins learn is prepared after the epoch was begun.
    const Batcher late = RecordingsOf(entry, Run(Mel()));
    late->BeginEpoch(11);
    late->SkipBatches(1);
    (void)late->PrepareFittedSteps({}, true);
    Check(Drain(*late, learned, entry).rows == rest.rows, "and prepared after its place was taken, it keeps the place");

    auto dropped = make();
    dropped->SetDropLast(true);
    dropped->BeginEpoch(11);
    const Pass whole_batches = Drain(*dropped, learned, entry);
    Check(whole_batches.rows.size() == 1 && dropped->GetNumBatches() == 1, "drop-last leaves the Train remainder out");

    // Two rows of a speaker in a batch: the speakers' pin is not wired, and
    // Validation has speakers the Train rows lack.
    const RecordingsRun by_speaker = Run(Mel());
    cyxwiz::TrainingConfiguration config = cyxwiz::test::RecordingsConfig(entry, by_speaker);
    config.loader.rows_per_class = 2;
    const Batcher paired = BatchesOf(entry, config);
    const auto steps = paired->PrepareFittedSteps({}, true);
    paired->SetPhase(cyxwiz::BatcherPhase::Train);
    paired->BeginEpoch(11);
    std::map<std::string, int> spoken;
    for (const int64_t row : paired->GetNextBatch().row_ids) ++spoken[entry.speakers[static_cast<size_t>(row)]];
    Check(spoken.size() == 2 && spoken.begin()->second == 2 && spoken.rbegin()->second == 2 &&
              Kinds(steps) == std::vector<std::string>({cyxwiz::kTextCharacters, cyxwiz::kCategoryValues}) && steps.back().node == "speaker",
          "Rows per class takes rows of each speaker, and how it numbers them is kept for a run that goes on: " + Joined(Kinds(steps)));

    // The recordings' seconds are their lengths: a batch of similar ones goes
    // from the shortest to the longest, or back.
    const auto sorted_batches = [&](bool similar) {
        cyxwiz::TrainingConfiguration by_length = cyxwiz::test::RecordingsConfig(entry, by_speaker);
        by_length.loader.similar_lengths = similar;
        const Batcher batcher = BatchesOf(entry, by_length);
        (void)batcher->PrepareFittedSteps({}, true);
        batcher->SetPhase(cyxwiz::BatcherPhase::Train);
        int sorted = 0;
        for (uint64_t seed = 1; seed <= 20; ++seed) {
            batcher->BeginEpoch(seed);
            std::vector<double> seconds;
            for (const int64_t row : batcher->GetNextBatch().row_ids) seconds.push_back(SecondsOf(entry, row));
            sorted += std::is_sorted(seconds.begin(), seconds.end()) || std::is_sorted(seconds.rbegin(), seconds.rend());
        }
        return sorted;
    };
    const int alone = sorted_batches(false), together = sorted_batches(true);
    Check(together == 20 && alone < 15, "Similar lengths together puts the recordings in the order of their seconds: " + std::to_string(together) +
                                            " of 20 batches, without it " + std::to_string(alone));

    // Each recording counts as long as it is, not as another one.
    double longest = 0.0;
    for (const size_t row : EveryRow()) longest = std::max(longest, SecondsOf(entry, static_cast<int64_t>(row)));
    cyxwiz::TrainingConfiguration by_seconds = cyxwiz::test::RecordingsConfig(entry, by_speaker);
    by_seconds.loader.batch_by = cyxwiz::LoaderSettings::CountBy::Length;
    by_seconds.loader.batch_length = 2.0 * longest;
    const Batcher counted = BatchesOf(entry, by_seconds);
    (void)counted->PrepareFittedSteps({}, true);
    counted->SetPhase(cyxwiz::BatcherPhase::Train);
    double fullest = 0.0;
    size_t most_rows = 0;
    for (uint64_t seed = 1; seed <= 20; ++seed) {
        counted->BeginEpoch(seed);
        while (!counted->IsEpochComplete()) {
            const cyxwiz::Batch batch = counted->GetNextBatch();
            double of_batch = 0.0;
            for (const int64_t row : batch.row_ids) of_batch = std::max(of_batch, SecondsOf(entry, row));
            fullest = std::max(fullest, of_batch * static_cast<double>(batch.size));
            most_rows = std::max(most_rows, batch.size);
        }
    }
    Check(fullest <= 2.0 * longest + 1e-6 && most_rows > 2, "counted by Length no batch passes its seconds: " + std::to_string(fullest) + " of " +
                                                                std::to_string(2.0 * longest) + ", up to " + std::to_string(most_rows) + " recordings");
}

// What a Train epoch uploads, by the loader's name: every host part once a
// batch, with its lengths.
void TestUploads(const fs::path& root) {
    std::cout << "a batch's uploads\n";
    const Recordings entry = WriteSet(root / "uploads", {});
    const Batcher made = RecordingsOf(entry, Run(Mel()));
    cyxwiz::PinsBatcher& batcher = *made;
    const LearnedOfRecordings learned = LearnedBy(batcher.PrepareFittedSteps({}, true));
    auto& trace = cyxwiz::TrainingTraceCollector::Instance();
    trace.StartRun("recordings batcher uploads");
    batcher.SetPhase(cyxwiz::BatcherPhase::Train);
    batcher.BeginEpoch(3);
    const Pass train = Drain(batcher, learned, entry);
    std::map<std::string, uint64_t> events;
    for (const auto& group : trace.Snapshot().host_upload_groups)
        if (group.category == "DataLoader") events[group.operation] += group.event_count;
    trace.FinishRun("completed");
    const uint64_t batches = train.rows.size();
    bool once = batches == 2 && events.size() == 6;
    for (const char* what : {"text", "text lengths", "durations", "durations lengths", "audio lengths", "audio items"}) once = once && events[what] == batches;
    Check(once, "the texts, the durations, every length and which sound a row has go up once per batch each");
}

void TestNormalize(const fs::path& root) {
    std::cout << "Normalize: per bin on the Train rows' real frames, same, per clip refused\n";
    const Recordings entry = WriteSet(root / "normalize", {});
    const Batcher made = RecordingsOf(entry, Scaled("per_bin"));
    cyxwiz::PinsBatcher& batcher = *made;
    const auto steps = batcher.PrepareFittedSteps({}, true);
    const cyxwiz::FittedStep* const scaled = cyxwiz::FindFittedStep(steps, cyxwiz::kAudioBinStatistics);
    Check(steps.size() == 2 && cyxwiz::FindFittedStep(steps, cyxwiz::kTextCharacters, "text") && scaled && scaled->node.empty(),
          "the steps: the text pin's characters, and per-bin statistics the run names after its Normalize node: " + Joined(Kinds(steps)));
    if (!scaled) return;
    const cyxwiz::AudioBinStatistics statistics = cyxwiz::AudioBinStatisticsOf(*scaled);
    // Fitted on the Train rows' own frames only, here in double.
    const cyxwiz::PreparedAudioSet& set = SoundsIn(batcher);
    const size_t bins = kBins;
    std::vector<double> sum(bins, 0.0);
    double count = 0.0;
    for (const size_t row : batcher.Part(cyxwiz::BatcherPhase::Train)) {
        const size_t position = Place(set, entry, row);
        const float* values = set.Values(position);
        for (int32_t f = 0; f < set.Length(position); ++f)
            for (size_t k = 0; k < bins; ++k) sum[k] += values[static_cast<size_t>(f) * bins + k];
        count += set.Length(position);
    }
    double worst = 0.0;
    for (size_t k = 0; k < bins; ++k) worst = std::max(worst, std::abs(sum[k] / count - statistics.mean[k]));
    Check(statistics.frames == static_cast<size_t>(count) && worst < 1e-3,
          "the per-bin means are the Train rows' own frames' (" + std::to_string(worst) + " off at most)");
    batcher.SetPhase(cyxwiz::BatcherPhase::Train);
    batcher.BeginEpoch(3);
    const Pass train = Drain(batcher, LearnedBy(steps), entry, &statistics);
    Check(train.fault.empty(), "the audio is scaled per bin, 0 after each row's own frames (" + train.fault + ")");

    Check(ThrownBy([&] { (void)RecordingsOf(entry, Scaled("same")); }).empty(), "Normalize Same is read");
    const std::string per_clip = ThrownBy([&] { (void)RecordingsOf(entry, Scaled("per_clip")); });
    Check(Has(per_clip, "Normalize Per clip is not read behind a pin of sounds") && Has(per_clip, "Use Per bin or Same"),
          "Normalize Per clip is refused, saying what to use: " + per_clip);
}

void TestStepsGiven(const fs::path& root) {
    std::cout << "the fitted steps, given back\n";
    const Recordings entry = WriteSet(root / "steps", {});
    const Batcher trained = RecordingsOf(entry, Scaled("per_bin"));
    const auto steps = trained->PrepareFittedSteps({}, true);

    const Batcher tested = RecordingsOf(entry, Scaled("per_bin"));
    const auto taken = tested->PrepareFittedSteps(steps, false);
    Check(Kinds(taken) == Kinds(steps) && LearnedBy(taken).vocabulary->tokens == LearnedBy(steps).vocabulary->tokens &&
              taken.back().state == steps.back().state,
          "a batcher that may not fit reads the steps given");

    const std::string missing = ThrownBy([&] { (void)RecordingsOf(entry, Run(Mel()))->PrepareFittedSteps({}, false); });
    Check(Has(missing, "Pin 'text'") && Has(missing, "Train it again"), "without them it refuses: " + missing);

    Recordings upper = entry;
    upper.lowercase = false;
    const std::string changed = ThrownBy([&] { (void)RecordingsOf(upper, Run(Mel()))->PrepareFittedSteps(steps, false); });
    Check(!changed.empty() && changed == cyxwiz::SpeechLowercaseChange(*LearnedBy(steps).vocabulary, false),
          "texts read in another case than the vocabulary's are refused: " + changed);
}

// ln Hz of the voiced frames of `rows`, in double.
cyxwiz::PitchStatistics::Part VoicedPart(const cyxwiz::PreparedAudioSet& hertz, const Recordings& set, const std::vector<size_t>& rows) {
    std::vector<double> logs;
    for (const size_t row : rows) {
        const size_t position = Place(hertz, set, row);
        for (int32_t f = 0; f < hertz.Length(position); ++f)
            if (hertz.Values(position)[f] > 0.0f) logs.push_back(std::log(static_cast<double>(hertz.Values(position)[f])));
    }
    cyxwiz::PitchStatistics::Part part;
    part.frames = logs.size();
    if (logs.empty()) return part;
    for (const double x : logs) part.mean += x / static_cast<double>(logs.size());
    double squares = 0.0;
    for (const double x : logs) squares += (x - part.mean) * (x - part.mean);
    part.std = std::sqrt(squares / static_cast<double>(logs.size()));
    return part;
}

bool Near(const cyxwiz::PitchStatistics::Part& a, const cyxwiz::PitchStatistics::Part& b) {
    return a.frames == b.frames && std::abs(a.mean - b.mean) < 1e-5 && std::abs(a.std - b.std) < 1e-5;
}

void TestPitch(const fs::path& root) {
    std::cout << "the pitch and voiced fields\n";
    SetShape shape;
    shape.sounding = 0.6;
    const Recordings entry = WriteSet(root / "pitch", shape);

    // A run without pitch first: its Mel file, and nothing else.
    const Batcher unpitched = RecordingsOf(entry, Run(Mel()));
    cyxwiz::PinsBatcher& plain = *unpitched;
    const LearnedOfRecordings without_pitch = LearnedBy(plain.PrepareFittedSteps({}, true));
    const auto files = [] {
        std::set<std::string> names;
        for (const auto& file : fs::directory_iterator(cyxwiz::ProjectCacheDir("audio")))
            if (file.path().extension() == ".arrow") names.insert(file.path().filename().string());
        return names;
    };
    const auto before = files();
    Check(!cyxwiz::PreparedPitchOf(plain.Find(cyxwiz::kSpeechAudioField)) && !without_pitch.pitch, "without pitch none is measured");

    const Batcher made = RecordingsOf(entry, Run(MelAndPitch()));
    cyxwiz::PinsBatcher& batcher = *made;
    const auto steps = batcher.PrepareFittedSteps({}, true);
    const LearnedOfRecordings learned = LearnedBy(steps);
    Check(Kinds(steps) == std::vector<std::string>({cyxwiz::kTextCharacters, cyxwiz::kCategoryValues, cyxwiz::kAudioPitchStatistics}) &&
              steps[1].node == "pitch" && steps[2].node == "pitch",
          "the steps: the characters, the speakers the pitch is scaled by, its statistics");
    const cyxwiz::PreparedAudioSet& hertz = PitchIn(batcher);
    Check(files().size() == before.size() + 1 && SoundsIn(batcher).Key() == SoundsIn(plain).Key(),
          "pitch is one more file, and the Mel's is the one the run without pitch made");

    // The pitch itself: each row's tone where it sounds, none in the silence.
    std::string wrong;
    for (const size_t row : EveryRow()) {
        const size_t at = Place(hertz, entry, row);
        const int32_t own = hertz.Length(at);
        const float middle = hertz.Values(at)[own * 3 / 10], end = hertz.Values(at)[own * 9 / 10];
        if (own != SoundsIn(batcher).Length(Place(SoundsIn(batcher), entry, row)) ||
            std::abs(middle - ToneHz(row)) > 0.02 * ToneHz(row) || end != 0.0f)
            wrong += " " + std::to_string(row) + ":" + std::to_string(middle) + "/" + std::to_string(end);
    }
    Check(wrong.empty(), "every row's tone is its pitch, the silence after it has none (wrong:" + wrong + ")");

    // The statistics: the Train rows' voiced frames, here in double.
    const auto& train = batcher.Part(cyxwiz::BatcherPhase::Train);
    const auto& scale = *learned.pitch;
    const auto ids = SpeakerIds(entry, train, learned.scaled_speakers);
    bool each = scale.speakers.size() == learned.scaled_speakers.size() && scale.speakers.size() == 2;
    for (size_t s = 0; each && s < scale.speakers.size(); ++s) {
        std::vector<size_t> own;
        for (size_t i = 0; i < train.size(); ++i)
            if (ids[i] == static_cast<int32_t>(s)) own.push_back(train[i]);
        each = Near(scale.speakers[s], VoicedPart(hertz, entry, own));
    }
    Check(each, "each Train speaker's mean and std are over their own voiced frames");
    const auto whole = VoicedPart(hertz, entry, train);
    Check(Near(scale.whole, whole) && !Near(scale.whole, VoicedPart(hertz, entry, EveryRow())),
          "the whole set's are over the Train rows' voiced frames only");

    // Every batch, the unseen Validation speakers by the whole set's.
    std::string fault;
    for (const auto phase : {cyxwiz::BatcherPhase::Train, cyxwiz::BatcherPhase::Val, cyxwiz::BatcherPhase::Test}) {
        batcher.SetPhase(phase);
        batcher.Reset();
        const Pass pass = Drain(batcher, learned, entry);
        if (fault.empty()) fault = pass.fault;
    }
    Check(fault.empty() && scale.Of(-1) == scale.whole, "every batch's pitch and voiced are its rows' (" + fault + ")");

    // Another threshold: another pitch file, the same Mel; the first again: read, not measured.
    auto strict = MelAndPitch();
    strict.pitch->spec.threshold = 0.2f;
    const Batcher other = RecordingsOf(entry, Run(strict)), again = RecordingsOf(entry, Run(MelAndPitch()));
    (void)other->PrepareFittedSteps({}, true);
    (void)again->PrepareFittedSteps({}, true);
    Check(PitchIn(*other).Key() != hertz.Key() && SoundsIn(*other).Key() == SoundsIn(plain).Key() && PitchIn(*again).Key() == hertz.Key() && files().size() == before.size() + 2,
          "another threshold is another pitch file and the same Mel file");
    std::set<std::string> keys{hertz.Key(), PitchIn(*other).Key()};
    for (const bool lowest : {true, false}) {
        auto range = MelAndPitch();
        (lowest ? range.pitch->spec.f_min : range.pitch->spec.f_max) = lowest ? 220.0f : 1900.0f;
        const Batcher ranged = RecordingsOf(entry, Run(range));
        (void)ranged->PrepareFittedSteps({}, true);
        keys.insert(PitchIn(*ranged).Key());
    }
    Check(keys.size() == 4, "so is another lowest or highest pitch (" + std::to_string(keys.size()) + " files of 4)");

    // The model's own scale, given back.
    const auto taken = RecordingsOf(entry, Run(MelAndPitch()))->PrepareFittedSteps(steps, false);
    Check(LearnedBy(taken).pitch->speakers == scale.speakers, "a batcher that may not fit reads the scale given");
    const std::vector<cyxwiz::FittedStep> without(steps.begin(), steps.end() - 1);
    const std::string missing = ThrownBy([&] { (void)RecordingsOf(entry, Run(MelAndPitch()))->PrepareFittedSteps(without, false); });
    Check(Has(missing, "pitch scale was not kept with it: train again"), "without it, it refuses: " + missing);
    const std::string mixed = ThrownBy([&] { (void)RecordingsOf(entry, Run(MelAndPitch(false)))->PrepareFittedSteps(steps, false); });
    Check(Has(mixed, "is for 2 speakers, and this run scales the whole set"), "another scaling is refused: " + mixed);
    const LearnedOfRecordings together = LearnedBy(RecordingsOf(entry, Run(MelAndPitch(false)))->PrepareFittedSteps({}, true));
    Check(together.pitch->speakers.empty() && Near(together.pitch->whole, whole), "Whole set: one mean and std for every speaker");

    // Long recordings: the audio's rounded-up width, not the longest row's.
    SetShape lengthy = shape;
    lengthy.durations = false;
    lengthy.times = 9;
    const Recordings long_rows = WriteSet(root / "pitch_long", lengthy);
    const Batcher rounded = RecordingsOf(long_rows, Run(MelAndPitch(), 2, 3));
    const LearnedOfRecordings of_long = LearnedBy(rounded->PrepareFittedSteps({}, true));
    rounded->SetPhase(cyxwiz::BatcherPhase::Train);
    rounded->Reset();
    const Pass wide = Drain(*rounded, of_long, long_rows);
    Check(wide.fault.empty(), "long recordings: pitch and voiced are as wide as the audio (" + wide.fault + ")");

    SetShape silent;
    silent.sounding = 0.0;
    const Recordings mute = WriteSet(root / "pitch_silent", silent);
    const std::string none = ThrownBy([&] { (void)RecordingsOf(mute, Run(MelAndPitch()))->PrepareFittedSteps({}, true); });
    Check(Has(none, "No Train recording has a voiced frame between 250 and 2000 Hz: check the pitch range."),
          "no voiced frame in the Train rows refuses the run: " + none);
}

void TestColumns(const fs::path& root) {
    std::cout << "without a speaker or durations column; durations further off\n";
    SetShape plain;
    plain.speakers = false;
    plain.durations = false;
    const Recordings entry = WriteSet(root / "plain", plain);
    RecordingsRun every = Run(Mel());
    every.wired.push_back(cyxwiz::kSpeechSpeakerField);
    const Batcher made = RecordingsOf(entry, every);
    cyxwiz::PinsBatcher& batcher = *made;
    const auto steps = batcher.PrepareFittedSteps({}, true);
    batcher.SetPhase(cyxwiz::BatcherPhase::Train);
    batcher.BeginEpoch(3);
    const cyxwiz::Batch b = batcher.GetNextBatch();
    Check(Kinds(steps) == std::vector<std::string>({cyxwiz::kTextCharacters}) &&
              Names(b) == std::vector<std::string>({cyxwiz::kSpeechTextField, cyxwiz::kSpeechAudioField}) &&
              Fault(b, batcher, LearnedBy(steps), entry, nullptr).empty(),
          "no speaker and no durations column: text and audio only, no speakers");

    SetShape off;
    off.off = {{4, 3}, {7, -3}};
    const Recordings shifted = WriteSet(root / "off", off);
    const std::string why = ThrownBy([&] { (void)RecordingsOf(shifted, Run(Mel()))->PrepareFittedSteps({}, true); });
    Check(Has(why, "2 recordings have durations more than 2 frames from their Mel frames (hop 64 samples at 8000 Hz)") &&
              Has(why, "row 4 ('r4.wav'): " + std::to_string(Frames(4) + 3) + " frames of durations for " +
                           std::to_string(Frames(4))) &&
              Has(why, "row 7 ('r7.wav')"),
          "durations 3 frames off refuse the run, naming the rows by number: " + why);
    RecordingsRun untimed = Run(Mel());
    untimed.wired = {cyxwiz::kSpeechTextField, cyxwiz::kSpeechAudioField};
    Check(ThrownBy([&] { (void)RecordingsOf(shifted, untimed)->PrepareFittedSteps({}, true); }).empty(),
          "and nothing is refused for them when their pin is not wired");

    // The same durations counted otherwise (a Mel frame is 64 samples at
    // 8000 Hz, 8 ms): every batch carries the same frames (TOFIX251 251.16b).
    const auto batches = [](const Recordings& set) {
        const Batcher made = RecordingsOf(set, Run(Mel()));
        cyxwiz::PinsBatcher& batcher = *made;
        (void)batcher.PrepareFittedSteps({}, true);
        std::vector<std::vector<int32_t>> read;
        for (const auto phase : {cyxwiz::BatcherPhase::Train, cyxwiz::BatcherPhase::Val, cyxwiz::BatcherPhase::Test}) {
            batcher.SetPhase(phase);
            batcher.Reset();
            while (!batcher.IsEpochComplete())
                read.push_back(Read<int32_t>(batcher.GetNextBatch().FindField(cyxwiz::kSpeechDurationsField)->values));
        }
        return read;
    };
    const auto as_mel = batches(WriteSet(root / "in_mel", {}));
    SetShape ms, frames;
    ms.counted = {{"counted_in", "milliseconds"}};
    ms.per_frame = 8;
    frames.counted = {{"counted_in", "frames"}, {"hop", "32"}, {"rate", "8000"}};
    frames.per_frame = 2;
    const Recordings in_ms = WriteSet(root / "in_ms", ms);
    Check(as_mel.size() >= 3 && batches(in_ms) == as_mel, "milliseconds: the same durations in every batch as Mel frames");
    Check(batches(WriteSet(root / "in_frames", frames)) == as_mel, "frames of another hop: the same durations in every batch");
    Recordings misread = in_ms;
    misread.counted = {{"counted_in", "mel_frames"}};
    Check(Has(ThrownBy([&] { (void)batches(misread); }), "12 recordings have durations more than 2 frames"),
          "milliseconds read as Mel frames refuse the run");
}

void TestRefusals(const fs::path& root) {
    std::cout << "refused by name\n";
    const Recordings entry = WriteSet(root / "refusals", {});
    const auto refusal = [&](const cyxwiz::AudioPreprocessingConfig& config) {
        return ThrownBy([&] { (void)RecordingsOf(entry, Run(config)); });
    };
    cyxwiz::AudioPreprocessingConfig waveform;
    Check(Has(refusal(waveform), "link the pin to a Mel Spectrogram (or another feature node)"), "no feature node");
    cyxwiz::AudioPreprocessingConfig augmented = Mel();
    augmented.has_augmentation = true;
    Check(Has(refusal(augmented), "Audio Augmentation"), "the Audio Augmentation");
    Check(refusal(Mel()).empty(), "and the table as the Data Input writes it is read");

    // The run's own settings: Normalize from its graph, and Drop last.
    cyxwiz::TrainingConfiguration config = cyxwiz::test::RecordingsConfig(entry, Scaled("per_bin"));
    config.drop_last = true;
    const auto made = BatchesOf(entry, config);
    Check(made->GetRoleTransform() && made->GetRoleTransform()->statistics == "per_bin" && made->GetNumBatches() == 1,
          "the run's Normalize and Drop last are the batcher's");

    // The speaker pin wired (TOFIX251 251.13, Q2): each speaker's rows are in
    // one part here, so Validation and Test have speakers the Train rows lack.
    RecordingsRun speaking = Run(Mel());
    speaking.wired.push_back(cyxwiz::kSpeechSpeakerField);
    const std::string unseen = ThrownBy([&] { (void)RecordingsOf(entry, speaking)->PrepareFittedSteps({}, true); });
    Check(Has(unseen, "speaker") && Has(unseen, "Train"), "a wired speaker pin with speakers the Train rows lack is refused: " + unseen);
}

}  // namespace

int main() {
    if (!cyxwiz::test::BeginOracleTest("test_sounds_beside_texts")) return 1;
    const fs::path root = fs::temp_directory_path() /
                          ("cyxwiz_sounds_beside_texts_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(root);
    cyxwiz::SetProjectCacheRoot(root / "project");
    cyxwiz::TypesOfData::Instance().SetReader(cyxwiz::kSoundType, cyxwiz::MakeSoundReader);  // as the data registry does, which is not linked here
    try {
        TestFields(root);
        TestLongRowsRoundedUp(root);
        TestOrderAndResume(root);
        TestUploads(root);
        TestNormalize(root);
        TestStepsGiven(root);
        TestPitch(root);
        TestColumns(root);
        TestRefusals(root);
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
