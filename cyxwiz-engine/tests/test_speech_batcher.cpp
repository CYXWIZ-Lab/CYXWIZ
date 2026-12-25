// The paired speech batcher (TOFIX251 251.12): recordings with their
// transcripts as named batch fields (text, speaker, durations, audio), each
// padded at the end to the batch's longest row with its own lengths, and the
// batch's one-input parts (data, labels, lengths) left empty. Checked row by
// row against what the parts give on their own: the text ids are
// EncodeSpeechText's in the vocabulary fitted on the Train rows, [PAD] after
// them; the speaker ids are the Train rows' map's, -1 for a speaker they do
// not have; the durations are the column's fitted to the row's own frames in
// the prepared set (which are the frames counted from the recording), 0
// after them; the audio is the prepared set's Mel frames, as they are or
// scaled per bin by statistics fitted on the Train rows only, 0 after each
// row's own frames.
//
// The order: the split with each speaker's rows in one part, Train shuffled
// from the epoch's seed alone, a resumed epoch skipped by place (no row read)
// and then as the straight run. The fitted steps in order (vocabulary,
// speaker map, per-bin statistics), given back to a batcher that may not fit,
// and refused when missing or of another case. Refused by name: an entry that
// is not paired, a clip mode other than Whole, no feature node, the Audio
// Augmentation, Normalize per clip, durations more than 2 frames off (the
// first rows by line), with a Monotonic Alignment in the graph a row with
// fewer Mel frames than characters (A7, the first by line; TOFIX251
// 251.16a), and with the speaker pin wired, Validation or Test
// speakers the Train rows lack (Compile's words and counts). Without a
// speaker or a durations column the batch has no such field.
//
// With pitch (TOFIX251 251.20b): the two fields on the audio's frames, scaled
// by the voiced frames of the Train rows, each speaker's or the whole set's,
// an unseen speaker by the whole set's; a pitch file of its own, so the Mel's
// key does not move and a run without pitch makes and reads none.
// Runs on the device CYXWIZ_TEST_ARRAYFIRE_BACKEND asks for.

#include "audio_file_test_util.h"
#include "oracle/oracle_test.h"

#include "../src/core/audio_clip_policy.h"
#include "../src/core/audio_manifest.h"
#include "../src/core/data_registry.h"
#include "../src/core/fitted_step.h"
#include "../src/core/paired_speech_text.h"
#include "../src/core/prepared_audio_set.h"
#include "../src/core/project_cache_dir.h"
#include "../src/core/speech_batcher.h"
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
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using Entry = cyxwiz::DataRegistry::AudioDatasetEntry;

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
    mel.spec.n_mels = 16;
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
    cyxwiz::AudioDurationsCount count;  // what the column's numbers count
    int per_frame = 1;                  // of them in a Mel frame
    double sounding = 1.0;              // the part of each recording that sounds; the rest is silence
    size_t times = 1;                   // each text this many times over, and four times this many samples past 1
};

// Twelve tones at 8 kHz of 0.25 to 0.8 s with their texts, four speakers
// (row r has speaker r % 4), in a pipe file with a header.
Entry WriteSet(const fs::path& folder, const SetShape& shape) {
    fs::create_directories(folder);
    std::ofstream out(folder / "metadata.csv", std::ios::binary);
    out << "file|text" << (shape.speakers ? "|speaker" : "") << (shape.durations ? "|durations" : "") << "\n";
    for (size_t r = 0; r < kTexts.size(); ++r) {
        const std::string name = "wavs/r" + std::to_string(r) + ".wav";
        std::vector<float> sound = cyxwiz::test::Tone(Samples(r) * (shape.times > 1 ? 4 * shape.times : 1), ToneHz(r), kRate,
                                                      0.1 + 0.05 * static_cast<double>(r % 5));
        std::fill(sound.begin() + static_cast<std::ptrdiff_t>(shape.sounding * static_cast<double>(sound.size())), sound.end(), 0.0f);
        cyxwiz::test::WriteAudio(folder / name, cyxwiz::test::kWav, kRate, sound);
        out << name << '|';
        for (size_t i = 0; i < shape.times; ++i) out << kTexts[r];
        if (shape.speakers) out << '|' << kSpeakers[r % kSpeakers.size()];
        if (shape.durations) {
            const auto found = shape.off.find(r);
            const int off = found != shape.off.end() ? found->second : r == 1 ? -1 : r == 2 ? 2 : 0;
            std::vector<int32_t> cell = Durations(r, off);
            for (int32_t& d : cell) d *= shape.per_frame;
            out << '|' << cyxwiz::SpeechDurationsText(cell);
        }
        out << "\n";
    }
    out.close();
    Entry entry;
    entry.paired = true;
    entry.labeled_subdirs = false;
    entry.csv_path = folder / "metadata.csv";
    entry.folder_path = folder;
    entry.target_sr = kRate;
    entry.clip_mode = cyxwiz::AudioClipMode::Whole;
    entry.durations_mode = shape.durations ? cyxwiz::AudioDurationsMode::Column : cyxwiz::AudioDurationsMode::Align;
    entry.durations_count = shape.count;
    if (shape.speakers) entry.group_col = "speaker";
    cyxwiz::LoadAudioManifest(entry);
    return entry;
}

const cyxwiz::SampleSplitSettings kSplit{0.5f, 0.25f, 0.25f, false, 5};

cyxwiz::RoleTransform Normalize(const std::string& statistics) {
    cyxwiz::RoleTransform transform;
    transform.normalize = !statistics.empty();
    transform.statistics = statistics.empty() ? "same" : statistics;
    return transform;
}

std::vector<std::string> Kinds(const std::vector<cyxwiz::FittedStep>& steps) {
    std::vector<std::string> kinds;
    for (const auto& step : steps) kinds.push_back(step.kind);
    return kinds;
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

// Every field of `b` against what its rows give on their own; `scale`: the
// per-bin statistics the audio was scaled by (null: as prepared). Returns the
// first fault, empty when there is none.
std::string Fault(const cyxwiz::Batch& b, cyxwiz::SpeechBatcher& batcher, const Entry& entry,
                  const cyxwiz::AudioBinStatistics* scale) {
    const cyxwiz::AudioManifest& manifest = *entry.manifest;
    const size_t n = b.size;
    if (n == 0 || b.row_ids.size() != n) return "no rows";
    if (!b.data.Shape().empty() || !b.labels.Shape().empty() || b.HasLengths()) return "the one-input parts are not empty";
    std::vector<std::string> expected = {cyxwiz::kSpeechTextField};
    if (batcher.HasSpeakers()) expected.push_back(cyxwiz::kSpeechSpeakerField);
    if (batcher.HasDurations()) expected.push_back(cyxwiz::kSpeechDurationsField);
    expected.push_back(cyxwiz::kSpeechAudioField);
    if (batcher.PitchScale()) {
        expected.push_back(cyxwiz::kSpeechPitchField);
        expected.push_back(cyxwiz::kSpeechVoicedField);
    }
    if (Names(b) != expected) return "the fields are not text, speaker, durations, audio, pitch, voiced in order";

    const auto* text = b.FindField(cyxwiz::kSpeechTextField);
    const auto* audio = b.FindField(cyxwiz::kSpeechAudioField);
    std::vector<size_t> rows(b.row_ids.begin(), b.row_ids.end());
    const auto ids = cyxwiz::EncodeSpeechText(manifest, rows, *batcher.Vocabulary(), nullptr);
    size_t width = 0;
    for (size_t i = 0; i < n; ++i) width = std::max<size_t>(width, static_cast<size_t>(ids.offsets[i + 1] - ids.offsets[i]));
    size_t longest_text = 0;
    const auto usable = manifest.UsableRows();
    const auto all = cyxwiz::EncodeSpeechText(manifest, usable, *batcher.Vocabulary(), nullptr);
    for (size_t i = 0; i < usable.size(); ++i)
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
    if (batcher.HasSpeakers()) {
        const auto* speaker = b.FindField(cyxwiz::kSpeechSpeakerField);
        if (speaker->values.Shape() != std::vector<size_t>({n}) || speaker->HasLengths() ||
            speaker->values.GetDataType() != cyxwiz::DataType::Int64)
            return "speaker is not Int64 [rows] without lengths";
        const auto want = cyxwiz::SpeakerIds(manifest, rows, batcher.Speakers());
        const auto got = Read<int64_t>(speaker->values);
        for (size_t i = 0; i < n; ++i)
            if (got[i] != want[i]) return "row " + std::to_string(rows[i]) + ": speaker id";
    }

    const cyxwiz::PreparedAudioSet& set = *batcher.PreparedSet();
    const size_t bins = batcher.FeatureShape().bins;
    std::vector<int32_t> own_frames(n);
    size_t frames = 0;
    for (size_t i = 0; i < n; ++i) {
        own_frames[i] = set.Length(static_cast<size_t>(set.RowOf(rows[i])));
        frames = std::max<size_t>(frames, static_cast<size_t>(own_frames[i]));
    }
    size_t longest_frames = 0;
    for (size_t i = 0; i < set.Count(); ++i) longest_frames = std::max<size_t>(longest_frames, static_cast<size_t>(set.Length(i)));
    frames = Width(frames, longest_frames, 32, 256);
    if (batcher.HasDurations()) {
        const auto* durations = b.FindField(cyxwiz::kSpeechDurationsField);
        if (durations->values.Shape() != std::vector<size_t>({n, width}) ||
            durations->values.GetDataType() != cyxwiz::DataType::Int32 || Read<int32_t>(durations->lengths) != text_lengths)
            return "durations are not Int32 [rows, longest text] with the text's lengths";
        const auto got = Read<int32_t>(durations->values);
        for (size_t i = 0; i < n; ++i) {
            const auto want = cyxwiz::FitSpeechDurations(
                cyxwiz::SpeechDurationsToMelFrames(manifest.rows[rows[i]].durations, entry.durations_count, Mel().spec.HopLength(),
                                                   entry.target_sr),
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
        const float* stored = set.Values(static_cast<size_t>(set.RowOf(rows[i])));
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
    if (batcher.PitchScale()) {
        const auto* pitch = b.FindField(cyxwiz::kSpeechPitchField);
        const auto* voiced = b.FindField(cyxwiz::kSpeechVoicedField);
        for (const auto* field : {pitch, voiced})
            if (field->values.Shape() != std::vector<size_t>({n, frames, 1}) ||
                field->values.GetDataType() != cyxwiz::DataType::Float32 || Read<int32_t>(field->lengths) != own_frames)
                return field->name + " is not Float32 [rows, the audio's frames, 1] with the audio's lengths";
        const auto z = Read<float>(pitch->values), has = Read<float>(voiced->values);
        const cyxwiz::PreparedAudioSet& hertz = *batcher.PreparedPitch();
        const auto speaker = cyxwiz::SpeakerIds(manifest, rows, batcher.Speakers());
        for (size_t i = 0; i < n; ++i) {
            const float* stored = hertz.Values(static_cast<size_t>(hertz.RowOf(rows[i])));
            const auto& scaled_by = batcher.PitchScale()->Of(speaker[i]);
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

Pass Drain(cyxwiz::SpeechBatcher& batcher, const Entry& entry, const cyxwiz::AudioBinStatistics* scale = nullptr) {
    Pass pass;
    while (!batcher.IsEpochComplete()) {
        const cyxwiz::Batch b = batcher.GetNextBatch();
        if (b.size == 0) break;
        if (pass.fault.empty()) pass.fault = Fault(b, batcher, entry, scale);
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
    const Entry entry = WriteSet(root / "fields", {});
    cyxwiz::SpeechBatcher batcher(entry, Mel(), 4, kSplit, true, 7);
    batcher.SetRoleTransform(Normalize(""));
    const auto steps = batcher.PrepareFittedSteps({}, true);
    Check(Kinds(steps) == std::vector<std::string>({cyxwiz::kTextCharacters, cyxwiz::kSpeakerMap}),
          "the steps: the character vocabulary, then the speaker map");
    Check(batcher.SamplesIn(cyxwiz::BatcherPhase::Train) == 6 && batcher.SamplesIn(cyxwiz::BatcherPhase::Val) == 3 &&
              batcher.SamplesIn(cyxwiz::BatcherPhase::Test) == 3,
          "the split keeps each speaker's three rows in one part: 6 / 3 / 3");
    bool lowered = true;
    for (const auto& token : batcher.Vocabulary()->tokens) lowered = lowered && token != "T" && token != "H";
    Check(lowered && batcher.Vocabulary()->lowercase, "the vocabulary is of the lowered texts");
    // Fitted on the Train rows only: a Validation row has a character they lack.
    const auto& train_rows = batcher.Part(cyxwiz::BatcherPhase::Train);
    cyxwiz::SpeechUnknownCharacters unknown;
    (void)cyxwiz::EncodeSpeechText(*entry.manifest, batcher.Part(cyxwiz::BatcherPhase::Val), *batcher.Vocabulary(), &unknown);
    Check(batcher.Vocabulary()->tokens ==
                  cyxwiz::CharacterVocabularyOf(cyxwiz::FitCharacterVocabulary(*entry.manifest, train_rows, true, {})).tokens &&
              !unknown.empty(),
          "the vocabulary is the Train rows' (a Validation row has a character they lack)");

    batcher.SetPhase(cyxwiz::BatcherPhase::Train);
    batcher.BeginEpoch(3);
    const Pass train = Drain(batcher, entry);
    const auto& part = batcher.Part(cyxwiz::BatcherPhase::Train);
    Check(train.fault.empty(), "every Train batch's fields are its rows' (" + train.fault + ")");
    Check(train.rows.size() == 2 && train.rows[0].size() == 4 && RowsOf(train) == std::set<int64_t>(part.begin(), part.end()) &&
              train.last == std::vector<bool>({false, true}),
          "two batches, every Train row once, the last one marked last");

    // Validation: speakers the Train rows do not have read as -1.
    batcher.SetPhase(cyxwiz::BatcherPhase::Val);
    batcher.Reset();
    const cyxwiz::Batch val = batcher.GetNextBatch();
    const auto speakers = Read<int64_t>(val.FindField(cyxwiz::kSpeechSpeakerField)->values);
    Check(Fault(val, batcher, entry, nullptr).empty() && val.size == 3 &&
              std::all_of(speakers.begin(), speakers.end(), [](int64_t s) { return s == -1; }),
          "a Validation speaker the Train rows do not have is -1");

    // The frames the durations are held against are the frames counted from
    // the recording: the prepared set's own frames are FrameCount's.
    const cyxwiz::PreparedAudioSet& set = *batcher.PreparedSet();
    const auto spec = cyxwiz::AudioFeatureSpecOf(Mel(), kRate);
    bool same = true;
    for (const size_t row : entry.manifest->UsableRows())
        same = same && set.Length(static_cast<size_t>(set.RowOf(row))) ==
                           cyxwiz::audio::FrameCount(spec, cyxwiz::RecordingSamples(entry.manifest->rows[row], kRate));
    Check(same, "each row's frames in the set are the frames counted from its recording");

    // By number, as Validation reads them.
    const auto picked = batcher.GetSourceSamples({5, 0});
    Check(picked && picked->row_ids == std::vector<int64_t>({5, 0}) && Fault(*picked, batcher, entry, nullptr).empty(),
          "rows by number, in the order asked");
    Check(Has(ThrownBy([&] { (void)batcher.GetSourceSamples({12}); }), "outside the 12 recordings"),
          "a row past the set is refused");
    Check(batcher.SourceSamplePart(part[0]) == cyxwiz::BatcherPhase::Train && batcher.SourceSampleName(3) == "r3.wav",
          "a row's part and name");
}

// Long recordings and texts: a few batch widths, not one per length; every
// row's own steps and values as before, zeros after them.
void TestLongRowsRoundedUp(const fs::path& root) {
    SetShape shape;
    shape.durations = false;
    shape.times = 9;
    const Entry entry = WriteSet(root / "long", shape);
    cyxwiz::SpeechBatcher batcher(entry, Mel(), 2, kSplit, true, 3);
    batcher.PrepareData();
    (void)batcher.PrepareFittedSteps({}, true);
    std::set<size_t> frames, characters;
    std::string fault;
    size_t rounded = 0;
    for (const cyxwiz::BatcherPhase phase : {cyxwiz::BatcherPhase::Train, cyxwiz::BatcherPhase::Val, cyxwiz::BatcherPhase::Test}) {
        batcher.SetPhase(phase);
        batcher.Reset();
        while (!batcher.IsEpochComplete()) {
            const cyxwiz::Batch b = batcher.GetNextBatch();
            if (fault.empty()) fault = Fault(b, batcher, entry, nullptr);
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
    for (size_t i = 0; i < batcher.PreparedSet()->Count(); ++i)
        longest = std::max(longest, static_cast<size_t>(batcher.PreparedSet()->Length(i)));
    bool few = *frames.rbegin() <= longest;
    for (const size_t f : frames) few = few && (f % 32 == 0 || f == longest);
    for (const size_t c : characters) few = few && (c % 16 == 0 || c == *characters.rbegin());
    Check(few, "long rows: the widths are multiples, never past the set's longest recording");
}

void TestOrderAndResume(const fs::path& root) {
    std::cout << "the order from the epoch's seed; a resumed epoch\n";
    const Entry entry = WriteSet(root / "order", {});
    const auto make = [&] {
        auto b = std::make_unique<cyxwiz::SpeechBatcher>(entry, Mel(), 4, kSplit, true, 7);
        b->SetRoleTransform(Normalize(""));
        b->PrepareFittedSteps({}, true);
        b->SetPhase(cyxwiz::BatcherPhase::Train);
        return b;
    };
    auto straight = make();
    straight->BeginEpoch(11);
    const Pass first = Drain(*straight, entry);
    straight->BeginEpoch(12);
    (void)Drain(*straight, entry);
    straight->BeginEpoch(11);
    const Pass again = Drain(*straight, entry);
    Check(first == again && !first.rows.empty(), "the same epoch seed gives the same batches, value for value");

    auto resumed = make();
    resumed->BeginEpoch(11);
    resumed->SkipBatches(1);
    const bool read = resumed->PreparedSet() != nullptr;
    const Pass rest = Drain(*resumed, entry);
    Check(!read, "the skipped batch is passed by place: no recording read");
    Check(rest.rows.size() + 1 == first.rows.size() && std::equal(rest.rows.begin(), rest.rows.end(), first.rows.begin() + 1) &&
              std::equal(rest.text.begin(), rest.text.end(), first.text.begin() + 1) &&
              std::equal(rest.audio.begin(), rest.audio.end(), first.audio.begin() + 1),
          "the rest of the epoch is the straight run's, value for value");

    auto dropped = make();
    dropped->SetDropLast(true);
    dropped->BeginEpoch(11);
    const Pass whole_batches = Drain(*dropped, entry);
    Check(whole_batches.rows.size() == 1 && dropped->GetNumBatches() == 1, "drop-last leaves the Train remainder out");
}

// What a Train epoch uploads, by the batcher's name: the text ids and the
// durations once per batch each (copied on the host, one upload), the
// speakers and the text lengths too; nothing under another batcher's name.
void TestUploads(const fs::path& root) {
    std::cout << "a batch's uploads\n";
    const Entry entry = WriteSet(root / "uploads", {});
    cyxwiz::SpeechBatcher batcher(entry, Mel(), 4, kSplit, true, 7);
    batcher.SetRoleTransform(Normalize(""));
    batcher.PrepareFittedSteps({}, true);
    batcher.PrepareData();
    auto& trace = cyxwiz::TrainingTraceCollector::Instance();
    trace.StartRun("speech batcher uploads");
    batcher.SetPhase(cyxwiz::BatcherPhase::Train);
    batcher.BeginEpoch(3);
    const Pass train = Drain(batcher, entry);
    std::map<std::string, uint64_t> events;
    std::string others;
    for (const auto& group : trace.Snapshot().host_upload_groups) {
        if (group.category != "SpeechBatcher") others += " " + group.category + "/" + group.operation;
        else events[group.operation] += group.event_count;
    }
    trace.FinishRun("completed");
    const uint64_t batches = train.rows.size();
    Check(batches == 2 && others.empty(), "every upload is the speech batcher's (others:" + others + ")");
    Check(events["text ids"] == batches && events["durations"] == batches && events["text lengths"] == batches &&
              events["speaker ids"] == batches,
          "the text ids, durations, text lengths and speakers go up once per batch each");
}

void TestNormalize(const fs::path& root) {
    std::cout << "Normalize: per bin on the Train rows' real frames, same, per clip refused\n";
    const Entry entry = WriteSet(root / "normalize", {});
    cyxwiz::SpeechBatcher batcher(entry, Mel(), 4, kSplit, true, 7);
    batcher.SetRoleTransform(Normalize("per_bin"));
    const auto steps = batcher.PrepareFittedSteps({}, true);
    Check(Kinds(steps) == std::vector<std::string>({cyxwiz::kTextCharacters, cyxwiz::kSpeakerMap, cyxwiz::kAudioBinStatistics}),
          "the steps: vocabulary, speaker map, per-bin statistics");
    const cyxwiz::AudioBinStatistics statistics = cyxwiz::AudioBinStatisticsOf(steps.back());
    // Fitted on the Train rows' own frames only, here in double.
    const cyxwiz::PreparedAudioSet& set = *batcher.PreparedSet();
    const size_t bins = batcher.FeatureShape().bins;
    std::vector<double> sum(bins, 0.0);
    double count = 0.0;
    for (const size_t row : batcher.Part(cyxwiz::BatcherPhase::Train)) {
        const auto position = static_cast<size_t>(set.RowOf(row));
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
    const Pass train = Drain(batcher, entry, &statistics);
    Check(train.fault.empty(), "the audio is scaled per bin, 0 after each row's own frames (" + train.fault + ")");

    cyxwiz::SpeechBatcher same(entry, Mel(), 4, kSplit, true, 7);
    Check(ThrownBy([&] { same.SetRoleTransform(Normalize("same")); }).empty(), "Normalize Same is read");
    const std::string per_clip = ThrownBy([&] { same.SetRoleTransform(Normalize("per_clip")); });
    Check(Has(per_clip, "Normalize Per clip is not read for paired speech") && Has(per_clip, "Use Per bin or Same"),
          "Normalize Per clip is refused, saying what to use: " + per_clip);
}

void TestStepsGiven(const fs::path& root) {
    std::cout << "the fitted steps, given back\n";
    const Entry entry = WriteSet(root / "steps", {});
    cyxwiz::SpeechBatcher trained(entry, Mel(), 4, kSplit, true, 7);
    trained.SetRoleTransform(Normalize("per_bin"));
    const auto steps = trained.PrepareFittedSteps({}, true);

    cyxwiz::SpeechBatcher tested(entry, Mel(), 4, kSplit, true, 7);
    tested.SetRoleTransform(Normalize("per_bin"));
    const auto taken = tested.PrepareFittedSteps(steps, false);
    Check(Kinds(taken) == Kinds(steps) && tested.Vocabulary()->tokens == trained.Vocabulary()->tokens &&
              tested.Speakers() == trained.Speakers(),
          "a batcher that may not fit reads the steps given");

    cyxwiz::SpeechBatcher bare(entry, Mel(), 4, kSplit, true, 7);
    const std::string missing = ThrownBy([&] { (void)bare.PrepareFittedSteps({}, false); });
    Check(Has(missing, "character vocabulary was not kept with it: train again"), "without them it refuses: " + missing);

    Entry upper = entry;
    upper.lowercase = false;
    cyxwiz::SpeechBatcher other_case(upper, Mel(), 4, kSplit, true, 7);
    const std::string changed = ThrownBy([&] { (void)other_case.PrepareFittedSteps(steps, false); });
    Check(!changed.empty() && changed == cyxwiz::SpeechLowercaseChange(*trained.Vocabulary(), false),
          "texts read in another case than the vocabulary's are refused: " + changed);

    const std::string unprepared =
        ThrownBy([&] { cyxwiz::SpeechBatcher b(entry, Mel(), 4, kSplit, true, 7); (void)b.GetNextBatch(); });
    Check(Has(unprepared, "the character vocabulary was not prepared before the first batch"),
          "a batch before the steps is refused: " + unprepared);
}

// ln Hz of the voiced frames of `rows`, in double.
cyxwiz::PitchStatistics::Part VoicedPart(const cyxwiz::PreparedAudioSet& hertz, const std::vector<size_t>& rows) {
    std::vector<double> logs;
    for (const size_t row : rows) {
        const auto position = static_cast<size_t>(hertz.RowOf(row));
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
    const Entry entry = WriteSet(root / "pitch", shape);

    // A run without pitch first: its Mel file, and nothing else.
    cyxwiz::SpeechBatcher plain(entry, Mel(), 4, kSplit, true, 7);
    (void)plain.PrepareFittedSteps({}, true);
    plain.PrepareData();
    const auto files = [] {
        std::set<std::string> names;
        for (const auto& file : fs::directory_iterator(cyxwiz::ProjectCacheDir("audio")))
            if (file.path().extension() == ".arrow") names.insert(file.path().filename().string());
        return names;
    };
    const auto before = files();
    Check(!plain.PreparedPitch() && !plain.PitchScale(), "without pitch none is measured");

    cyxwiz::SpeechBatcher batcher(entry, MelAndPitch(), 4, kSplit, true, 7);
    const auto steps = batcher.PrepareFittedSteps({}, true);
    batcher.PrepareData();
    Check(Kinds(steps) == std::vector<std::string>({cyxwiz::kTextCharacters, cyxwiz::kSpeakerMap, cyxwiz::kAudioPitchStatistics}),
          "the steps: vocabulary, speaker map, pitch statistics");
    const cyxwiz::PreparedAudioSet& hertz = *batcher.PreparedPitch();
    Check(files().size() == before.size() + 1 && batcher.PreparedSet()->Key() == plain.PreparedSet()->Key(),
          "pitch is one more file, and the Mel's is the one the run without pitch made");

    // The pitch itself: each row's tone where it sounds, none in the silence.
    std::string wrong;
    for (const size_t row : entry.manifest->UsableRows()) {
        const auto at = static_cast<size_t>(hertz.RowOf(row));
        const int32_t own = hertz.Length(at);
        const float middle = hertz.Values(at)[own * 3 / 10], end = hertz.Values(at)[own * 9 / 10];
        if (own != batcher.PreparedSet()->Length(static_cast<size_t>(batcher.PreparedSet()->RowOf(row))) ||
            std::abs(middle - ToneHz(row)) > 0.02 * ToneHz(row) || end != 0.0f)
            wrong += " " + std::to_string(row) + ":" + std::to_string(middle) + "/" + std::to_string(end);
    }
    Check(wrong.empty(), "every row's tone is its pitch, the silence after it has none (wrong:" + wrong + ")");

    // The statistics: the Train rows' voiced frames, here in double.
    const auto& train = batcher.Part(cyxwiz::BatcherPhase::Train);
    const auto& scale = *batcher.PitchScale();
    const auto ids = cyxwiz::SpeakerIds(*entry.manifest, train, batcher.Speakers());
    bool each = scale.speakers.size() == batcher.Speakers().size() && scale.speakers.size() == 2;
    for (size_t s = 0; each && s < scale.speakers.size(); ++s) {
        std::vector<size_t> own;
        for (size_t i = 0; i < train.size(); ++i)
            if (ids[i] == static_cast<int32_t>(s)) own.push_back(train[i]);
        each = Near(scale.speakers[s], VoicedPart(hertz, own));
    }
    Check(each, "each Train speaker's mean and std are over their own voiced frames");
    const auto whole = VoicedPart(hertz, train);
    Check(Near(scale.whole, whole) && !Near(scale.whole, VoicedPart(hertz, entry.manifest->UsableRows())),
          "the whole set's are over the Train rows' voiced frames only");
    Check(cyxwiz::PitchStatisticsOf(steps.back()).speakers == scale.speakers &&
              cyxwiz::PitchStatisticsOf(steps.back()).whole == scale.whole,
          "the step holds them");

    // Every batch, the unseen Validation speakers by the whole set's.
    std::string fault;
    for (const auto phase : {cyxwiz::BatcherPhase::Train, cyxwiz::BatcherPhase::Val, cyxwiz::BatcherPhase::Test}) {
        batcher.SetPhase(phase);
        batcher.Reset();
        const Pass pass = Drain(batcher, entry);
        if (fault.empty()) fault = pass.fault;
    }
    Check(fault.empty() && scale.Of(-1) == scale.whole, "every batch's pitch and voiced are its rows' (" + fault + ")");

    // Another threshold: another pitch file, the same Mel; the first again: read, not measured.
    auto strict = MelAndPitch();
    strict.pitch->spec.threshold = 0.2f;
    cyxwiz::SpeechBatcher other(entry, strict, 4, kSplit, true, 7);
    other.PrepareData();
    cyxwiz::SpeechBatcher again(entry, MelAndPitch(), 4, kSplit, true, 7);
    again.PrepareData();
    Check(other.PreparedPitch()->Key() != hertz.Key() && other.PreparedSet()->Key() == plain.PreparedSet()->Key() &&
              again.PreparedPitch()->Key() == hertz.Key() && files().size() == before.size() + 2,
          "another threshold is another pitch file and the same Mel file");
    std::set<std::string> keys{hertz.Key(), other.PreparedPitch()->Key()};
    for (const bool lowest : {true, false}) {
        auto range = MelAndPitch();
        (lowest ? range.pitch->spec.f_min : range.pitch->spec.f_max) = lowest ? 220.0f : 1900.0f;
        cyxwiz::SpeechBatcher ranged(entry, range, 4, kSplit, true, 7);
        ranged.PrepareData();
        keys.insert(ranged.PreparedPitch()->Key());
    }
    Check(keys.size() == 4, "so is another lowest or highest pitch (" + std::to_string(keys.size()) + " files of 4)");

    // The model's own scale, given back.
    cyxwiz::SpeechBatcher tested(entry, MelAndPitch(), 4, kSplit, true, 7);
    (void)tested.PrepareFittedSteps(steps, false);
    Check(tested.PitchScale()->speakers == scale.speakers, "a batcher that may not fit reads the scale given");
    const std::vector<cyxwiz::FittedStep> without(steps.begin(), steps.end() - 1);
    cyxwiz::SpeechBatcher bare(entry, MelAndPitch(), 4, kSplit, true, 7);
    const std::string missing = ThrownBy([&] { (void)bare.PrepareFittedSteps(without, false); });
    Check(Has(missing, "pitch scale was not kept with it: train again"), "without it, it refuses: " + missing);
    cyxwiz::SpeechBatcher together(entry, MelAndPitch(false), 4, kSplit, true, 7);
    const std::string mixed = ThrownBy([&] { (void)together.PrepareFittedSteps(steps, false); });
    Check(Has(mixed, "is for 2 speakers, and this run scales the whole set"), "another scaling is refused: " + mixed);
    (void)together.PrepareFittedSteps({}, true);
    Check(together.PitchScale()->speakers.empty() && Near(together.PitchScale()->whole, whole),
          "Whole set: one mean and std for every speaker");

    // Long recordings: the audio's rounded-up width, not the longest row's.
    SetShape lengthy = shape;
    lengthy.durations = false;
    lengthy.times = 9;
    const Entry long_rows = WriteSet(root / "pitch_long", lengthy);
    cyxwiz::SpeechBatcher rounded(long_rows, MelAndPitch(), 2, kSplit, true, 3);
    (void)rounded.PrepareFittedSteps({}, true);
    rounded.SetPhase(cyxwiz::BatcherPhase::Train);
    rounded.Reset();
    const Pass wide = Drain(rounded, long_rows);
    Check(wide.fault.empty(), "long recordings: pitch and voiced are as wide as the audio (" + wide.fault + ")");

    SetShape silent;
    silent.sounding = 0.0;
    const Entry mute = WriteSet(root / "pitch_silent", silent);
    cyxwiz::SpeechBatcher nothing(mute, MelAndPitch(), 4, kSplit, true, 7);
    const std::string none = ThrownBy([&] { (void)nothing.PrepareFittedSteps({}, true); });
    Check(none == "No Train recording has a voiced frame between 250 and 2000 Hz: check the pitch range.",
          "no voiced frame in the Train rows refuses the run: " + none);
}

void TestColumns(const fs::path& root) {
    std::cout << "without a speaker or durations column; durations further off\n";
    SetShape plain;
    plain.speakers = false;
    plain.durations = false;
    const Entry entry = WriteSet(root / "plain", plain);
    cyxwiz::SpeechBatcher batcher(entry, Mel(), 4, {0.5f, 0.25f, 0.25f, false, 5}, true, 7);
    batcher.SetRoleTransform(Normalize(""));
    const auto steps = batcher.PrepareFittedSteps({}, true);
    batcher.SetPhase(cyxwiz::BatcherPhase::Train);
    batcher.BeginEpoch(3);
    const cyxwiz::Batch b = batcher.GetNextBatch();
    Check(Kinds(steps) == std::vector<std::string>({cyxwiz::kTextCharacters}) &&
              Names(b) == std::vector<std::string>({cyxwiz::kSpeechTextField, cyxwiz::kSpeechAudioField}) &&
              Fault(b, batcher, entry, nullptr).empty(),
          "no speaker column, durations aligned: text and audio only, no speaker map");

    // A Monotonic Alignment in the graph (A7, TOFIX251 251.16a): a recording
    // with fewer Mel frames than characters is refused before the first
    // step, the first such row by line; without an aligner, or with a frame
    // for every character, every row is read.
    cyxwiz::AudioPreprocessingConfig coarse = Mel();
    coarse.spec.n_fft = 512;
    coarse.spec.hop_length = 512;
    const int64_t coarse_frames = cyxwiz::audio::FrameCount(coarse.spec, static_cast<int64_t>(Samples(0)));
    cyxwiz::SpeechBatcher aligned(entry, coarse, 4, kSplit, true, 7);
    aligned.SetAligned(true);
    const std::string too_few = ThrownBy([&] { aligned.PrepareData(); });
    Check(coarse_frames < 7 &&
              too_few == "line 2 ('wavs/r0.wav') has 7 characters and " + std::to_string(coarse_frames) +
                             " Mel frames: Align gives every character at least one frame, so a recording needs at "
                             "least as many frames as characters. Use a smaller hop length on the Mel node, or leave "
                             "the row out.",
          "A7: with an aligner, a row with fewer frames than characters is refused by line: " + too_few);
    // The factory sets it for a graph with a Monotonic Alignment layer.
    cyxwiz::TrainingConfiguration aligner_run;
    aligner_run.audio_preprocessing = coarse;
    cyxwiz::CompiledLayer aligner_layer;
    aligner_layer.type = ::gui::NodeType::MonotonicAlignment;
    aligner_run.layers.push_back(aligner_layer);
    const auto from_factory = cyxwiz::MakeSpeechTrainingBatcher(entry, aligner_run, 4, kSplit);
    Check(ThrownBy([&] { from_factory->PrepareData(); }) == too_few,
          "A7: the factory refuses the same row for a graph with a Monotonic Alignment");
    cyxwiz::SpeechBatcher unaligned(entry, coarse, 4, kSplit, true, 7);
    Check(ThrownBy([&] { unaligned.PrepareData(); }).empty(), "A7: without an aligner the same rows are read");
    cyxwiz::SpeechBatcher enough(entry, Mel(), 4, kSplit, true, 7);
    enough.SetAligned(true);
    Check(ThrownBy([&] { enough.PrepareData(); }).empty(), "A7: with a frame for every character every row is read");

    SetShape off;
    off.off = {{4, 3}, {7, -3}};
    const Entry shifted = WriteSet(root / "off", off);
    cyxwiz::SpeechBatcher refused(shifted, Mel(), 4, kSplit, true, 7);
    const std::string why = ThrownBy([&] { refused.PrepareData(); });
    Check(Has(why, "2 recordings have durations more than 2 frames from their Mel frames (hop 64 samples at 8000 Hz)") &&
              Has(why, "line 6 ('wavs/r4.wav'): " + std::to_string(Frames(4) + 3) + " frames of durations for " +
                           std::to_string(Frames(4))) &&
              Has(why, "line 9 ('wavs/r7.wav')"),
          "durations 3 frames off refuse the run, naming the rows by line: " + why);

    // The same durations counted otherwise (a Mel frame is 64 samples at
    // 8000 Hz, 8 ms): every batch carries the same frames (TOFIX251 251.16b).
    const auto batches = [](const Entry& set) {
        cyxwiz::SpeechBatcher batcher(set, Mel(), 4, kSplit, true, 7);
        batcher.PrepareData();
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
    ms.count.unit = cyxwiz::AudioDurationsUnit::Milliseconds;
    ms.per_frame = 8;
    frames.count = {cyxwiz::AudioDurationsUnit::Frames, 32, 8000};
    frames.per_frame = 2;
    const Entry in_ms = WriteSet(root / "in_ms", ms);
    Check(as_mel.size() >= 3 && batches(in_ms) == as_mel, "milliseconds: the same durations in every batch as Mel frames");
    Check(batches(WriteSet(root / "in_frames", frames)) == as_mel, "frames of another hop: the same durations in every batch");
    Entry misread = in_ms;
    misread.durations_count = {};
    Check(Has(ThrownBy([&] { (void)batches(misread); }), "12 recordings have durations more than 2 frames"),
          "milliseconds read as Mel frames refuse the run");
}

void TestRefusals(const fs::path& root) {
    std::cout << "refused by name\n";
    const Entry entry = WriteSet(root / "refusals", {});
    const auto refusal = [&](const Entry& e, const cyxwiz::AudioPreprocessingConfig& config) {
        return ThrownBy([&] { cyxwiz::SpeechBatcher b(e, config, 4, kSplit, true, 7); });
    };
    Entry not_paired = entry;
    not_paired.paired = false;
    Check(Has(refusal(not_paired, Mel()), "not paired speech"), "an entry that is not paired speech");
    Entry head = entry;
    head.clip_mode = cyxwiz::AudioClipMode::Head;
    Check(Has(refusal(head, Mel()), "read as whole recordings, and this entry's clip mode is head"), "a clip mode other than Whole");
    cyxwiz::AudioPreprocessingConfig waveform;
    Check(Has(refusal(entry, waveform), "link the Data Loader's audio pin to a Mel Spectrogram (or another feature node)"),
          "no feature node");
    cyxwiz::AudioPreprocessingConfig augmented = Mel();
    augmented.has_augmentation = true;
    Check(Has(refusal(entry, augmented), "the Audio Augmentation is not read for paired speech"), "the Audio Augmentation");
    Check(refusal(entry, Mel()).empty(), "and the entry as the Data Input writes it is read");

    // The factory: the run's settings, Normalize from its graph.
    cyxwiz::TrainingConfiguration config;
    config.audio_preprocessing = Mel();
    config.drop_last = true;
    config.preprocessing.has_normalization = true;
    config.preprocessing.norm_statistics = "per_clip";
    Check(Has(ThrownBy([&] { (void)cyxwiz::MakeSpeechTrainingBatcher(entry, config, 4, kSplit); }), "Per clip"),
          "the factory refuses the run's Normalize per clip");
    config.preprocessing.norm_statistics = "per_bin";
    const auto made = cyxwiz::MakeSpeechTrainingBatcher(entry, config, 4, kSplit);
    Check(made && made->GetRoleTransform() && made->GetRoleTransform()->statistics == "per_bin" &&
              made->GetNumBatches() == 1,
          "the factory gives the run's Normalize and drop-last");

    // The speaker pin wired (TOFIX251 251.13, Q2): each speaker's rows are in
    // one part here, so Validation and Test have speakers the Train rows lack.
    // Fitting the map refuses them in Compile's words, with Compile's counts.
    cyxwiz::TrainingConfiguration speaking;
    speaking.audio_preprocessing = Mel();
    cyxwiz::CompiledFieldPin speaker;
    speaker.name = cyxwiz::kSpeechSpeakerField;
    speaker.role = cyxwiz::FieldRole::Target;
    speaking.fields = {speaker};
    const auto facts = cyxwiz::PairedSpeechSetFactsOf(*entry.manifest, kSplit, entry.lowercase, "Speech");
    const std::string expected = cyxwiz::UnseenSpeakersRefusal(facts.unseen_validation, facts.unseen_test);
    const std::string unseen =
        ThrownBy([&] { (void)cyxwiz::MakeSpeechTrainingBatcher(entry, speaking, 4, kSplit)->PrepareFittedSteps({}, true); });
    Check(!expected.empty() && unseen == expected,
          "a wired speaker pin with unseen speakers is refused when the map is fitted, as Compile counts them: " +
              unseen);
    speaking.fields[0].role = cyxwiz::FieldRole::Unwired;
    Check(ThrownBy([&] { (void)cyxwiz::MakeSpeechTrainingBatcher(entry, speaking, 4, kSplit)->PrepareFittedSteps({}, true); })
              .empty(),
          "the speaker pin unwired: the same rows are read, the unseen speakers as -1");
}

}  // namespace

int main() {
    if (!cyxwiz::test::BeginOracleTest("test_speech_batcher")) return 1;
    const fs::path root = fs::temp_directory_path() /
                          ("cyxwiz_speech_batcher_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(root);
    cyxwiz::SetProjectCacheRoot(root / "project");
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
