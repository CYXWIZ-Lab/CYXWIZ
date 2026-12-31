// The Voice Activity node (TOFIX251 251.21b): the silence taken out of every
// recording when it is prepared, before a clip is cut from it.
// Checked here: every setting read and refused by its name; its one place in
// the graph, refused elsewhere by name; the prepared set holds what
// cyxwiz::audio's VoiceActivity and TrimSilence leave of each recording alone,
// the clip cut from that, as features and as waveforms; a recording with
// nothing above its background is kept whole and said; the counts are read back
// with the set and shown in Properties; a graph without the node keeps the key
// of its set, and each setting changes it; a Conv1D section that a trimmed
// recording is too short for is refused before the first batch; a paired speech
// set is trimmed with its pitch, and refused when a column gives its durations;
// a checkpoint's record gives the settings back and names what changed; clips
// whose sound begins after the clip length train with it and not without.
// Runs on the device CYXWIZ_TEST_ARRAYFIRE_BACKEND asks for, Strict.

#include "audio_graph_test_util.h"
#include "paired_speech_graph_test_util.h"
#include "role_transform_test_util.h"

#include "../src/core/audio_clip_policy.h"
#include "../src/core/audio_dataset_batcher.h"
#include "../src/core/audio_features.h"
#include "../src/core/audio_input_presentation.h"
#include "../src/core/audio_preparation.h"
#include "../src/core/node_metadata_registry.h"
#include "../src/core/paired_speech_text.h"
#include "../src/core/prepared_audio_set.h"
#include "../src/core/project_cache_dir.h"
#include "../src/core/properties_presentation.h"
#include "../src/core/recordings_batcher.h"
#include "../src/gui/loaders/data_loader.h"

#include <cyxwiz/audio_dsp.h>

#include <arrayfire.h>
#include <spdlog/sinks/base_sink.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <tuple>
#include <vector>

using namespace cyxwiz::test::audio_graph;
namespace audio = cyxwiz::audio;
namespace paired = cyxwiz::test::paired_graph;

namespace {

int failures = 0;

void Check(bool condition, const std::string& message) {
    std::printf("  %s %s\n", condition ? "ok  " : "FAIL", message.c_str());
    std::fflush(stdout);
    if (!condition) ++failures;
}

const char* const kDataset = "audio_voice_activity";
const char* const kSpeech = "speech";  // the paired graphs' set
constexpr const char* kNode = "Voice Activity";

class WarningLines : public spdlog::sinks::base_sink<std::mutex> {
public:
    std::string text;

protected:
    void sink_it_(const spdlog::details::log_msg& msg) override {
        if (msg.level == spdlog::level::warn) text += std::string(msg.payload.data(), msg.payload.size()) + "\n";
    }
    void flush_() override {}
};

// The warnings logged while `body` runs.
std::string WarningsOf(const std::function<void()>& body) {
    auto lines = std::make_shared<WarningLines>();
    auto& sinks = spdlog::default_logger()->sinks();
    sinks.push_back(lines);
    body();
    sinks.erase(std::remove(sinks.begin(), sinks.end(), lines), sinks.end());
    return lines->text;
}

// Even noise of the test's own, the same on every machine.
std::vector<float> Noise(size_t samples, uint32_t seed, double level = 0.01) {
    std::vector<float> out(samples);
    uint32_t state = seed * 2654435761u + 1u;
    for (auto& v : out) {
        state = state * 1664525u + 1013904223u;
        v = static_cast<float>(level * (static_cast<double>(state >> 8) / 8388608.0 - 1.0));
    }
    return out;
}

void AddTone(std::vector<float>& sound, size_t first, size_t samples, double hz) {
    const std::vector<float> tone = cyxwiz::test::Tone(samples, hz, kRate);
    for (size_t i = 0; i < samples && first + i < sound.size(); ++i) sound[first + i] += tone[i];
}

// Three classes of tones over a faint noise: the sound begins after 0.4 s, past
// the clip length of 0.25 s, stops for 0.4 s and comes back once. One recording
// (the last) is noise alone; the first has one sound of 0.1 s.
constexpr size_t kRecordings = 24;

Entry WriteQuietStarts(const fs::path& folder) {
    const double hz[kClasses] = {300.0, 900.0, 2100.0};
    for (size_t i = 0; i < kRecordings; ++i) {
        const double tone = hz[i % kClasses] * (1.0 + 0.004 * static_cast<double>(i));
        const size_t first = 3200 + 40 * i;
        std::vector<float> sound = Noise(first + 7200 + 60 * i, static_cast<uint32_t>(i) + 1);
        if (i + 1 < kRecordings) AddTone(sound, first, i == 0 ? 800 : 1600, tone);
        if (i > 0 && i + 1 < kRecordings) AddTone(sound, first + 1600 + 3200, 1200, tone);
        cyxwiz::test::WriteAudio(folder / std::string(1, static_cast<char>('a' + i % kClasses)) /
                                     ("c" + std::string(i < 10 ? "0" : "") + std::to_string(i) + ".wav"),
                                 cyxwiz::test::kWav, kRate, sound);
    }
    Entry entry;
    entry.folder_path = folder;
    entry.target_sr = kRate;
    entry.max_duration = kSeconds;
    cyxwiz::LoadAudioManifest(entry);
    return entry;
}

// `type` between `after`'s first output and the node named `before`.
int Insert(Graph& g, int after, const std::string& before, T type, const std::string& name, const Params& params = {}) {
    const int added = g.Add(type, name, params);
    const int target = std::find_if(g.nodes.begin(), g.nodes.end(), [&](const auto& n) { return n.name == before; })->id;
    for (auto& link : g.links)
        if (link.from_node == after && link.to_node == target) {
            link.from_node = added;
            link.from_pin = g.Node(added).outputs.at(0).id;
        }
    g.Link(after, added);
    return added;
}

int Named(const Graph& g, const std::string& name) {
    return std::find_if(g.nodes.begin(), g.nodes.end(), [&](const auto& n) { return n.name == name; })->id;
}

Graph MelGraph(const Params& settings, const Layers& layers = {{T::Flatten, {}}, {T::Dense, kScores}}) {
    Graph g = AudioGraph(kDataset, layers);
    Insert(g, Named(g, "Loader"), "Features", T::VoiceActivity, kNode, settings);
    return g;
}

cyxwiz::AudioVoiceActivity Settings(const Params& settings = {}) {
    ::gui::MLNode node;
    node.type = T::VoiceActivity;
    node.parameters = settings;
    cyxwiz::AudioPreprocessingConfig config;
    if (const std::string wrong = cyxwiz::ReadVoiceActivityNode(node, config); !wrong.empty())
        throw std::runtime_error(wrong);
    return *config.voice_activity;
}

void TestSettings() {
    std::cout << "the settings\n";
    const auto a = Settings();
    Check(a.trim == audio::SilenceTrim::Ends && a.spec.threshold == 0.4f && a.spec.hold_ms == 100.0f &&
              a.spec.shortest_ms == 60.0f && a.spec.range_db == 60.0f,
          "a node without settings: the ends, 0.4, 100 ms, 60 ms, 60 dB");
    Params fresh;
    if (const auto* metadata = cyxwiz::NodeMetadataRegistry::Instance().GetMetadata(T::VoiceActivity))
        for (const auto& param : metadata->parameters) fresh[param.name] = param.default_value;
    const auto b = Settings(fresh);
    Check(fresh.size() == 5 && b.trim == a.trim && b.spec.threshold == a.spec.threshold && b.spec.hold_ms == a.spec.hold_ms &&
              b.spec.shortest_ms == a.spec.shortest_ms && b.spec.range_db == a.spec.range_db,
          "a new node's settings are the ones an absent setting means");
    const auto c = Settings({{"remove", "all"}, {"threshold", "1.5"}, {"hold_ms", "20"}, {"shortest_ms", "30"}, {"range_db", "40"}});
    Check(c.trim == audio::SilenceTrim::All && c.spec.threshold == 1.5f && c.spec.hold_ms == 20.0f &&
              c.spec.shortest_ms == 30.0f && c.spec.range_db == 40.0f,
          "each setting is read");
    for (const auto& [name, value] : Params{{"remove", "middle"}, {"threshold", "0"}, {"hold_ms", "-1"},
                                            {"shortest_ms", "60001"}, {"range_db", "0.5"}}) {
        const auto config = Compile(MelGraph({{name, value}}));
        Check(!config.is_valid && Has(ErrorsOf(config), std::string("[") + kNode + "]") && Has(ErrorsOf(config), name),
              name + " " + value + " is refused: " + ErrorsOf(config));
    }
}

void TestPlace() {
    std::cout << "its place in the graph\n";
    const auto good = Compile(MelGraph({{"remove", "all"}}));
    Check(good.is_valid && good.audio_preprocessing.voice_activity &&
              good.audio_preprocessing.voice_activity->trim == audio::SilenceTrim::All &&
              good.input_shape == std::vector<size_t>({kFrames, kMels}),
          "between the Data Loader and the feature node: " + ErrorsOf(good));
    const auto refused = [](const Graph& g, const std::string& on, const std::string& words) {
        const std::string errors = ErrorsOf(Compile(g));
        Check(Has(errors, "[" + on + "]") && Has(errors, words), words + ": " + errors);
    };
    {
        Graph g = AudioGraph(kDataset, {{T::Flatten, {}}, {T::Dense, kScores}});
        Insert(g, Named(g, "Features"), "Scaling", T::VoiceActivity, kNode);
        refused(g, kNode, "comes after 'Features'");
    }
    {
        Graph g = AudioGraph(kDataset, {{T::Flatten, {}}, {T::Dense, kScores}});
        const int augment = Insert(g, Named(g, "Loader"), "Features", T::AudioAugmentation, "Augment");
        Insert(g, augment, "Features", T::VoiceActivity, kNode);
        refused(g, kNode, "comes after 'Augment'");
    }
    {
        Graph g = MelGraph({});
        Insert(g, Named(g, kNode), "Features", T::VoiceActivity, "Second");
        refused(g, "Second", "another Voice Activity node, 'Voice Activity'");
    }
    {
        // One nothing reads, first or last in the graph's order: that is all it is told.
        Graph g = MelGraph({});
        const int stray = g.Add(T::VoiceActivity, "Stray", {{"remove", "all"}});
        g.Link(Named(g, "Loader"), stray);
        for (int i = 0; i < 2; ++i) {
            const auto config = Compile(g);
            const std::string errors = ErrorsOf(config);
            Check(Has(errors, "on node 'Stray' has no outgoing connection") && !Has(errors, "another Voice Activity") &&
                      config.audio_preprocessing.voice_activity &&
                      config.audio_preprocessing.voice_activity->trim == audio::SilenceTrim::Ends,
                  "a Voice Activity nothing reads is not the second one: " + errors);
            std::swap(g.nodes.front(), g.nodes.back());
        }
    }
    {
        // A second branch that reads the recordings past it.
        Graph g = WaveformGraph(kDataset, {{T::Conv1D, {{"filters", "4"}, {"kernel_size", "64"}, {"stride", "32"}, {"padding", "valid"}}},
                                           {T::GlobalAvgPool, {}},
                                           {T::Dense, kScores}},
                                {{T::VoiceActivity, {}}});
        const int other = g.Add(T::MelSpectrogram, "Past it");
        g.Link(Named(g, "Loader"), other);
        refused(g, "Past it", "reads the recordings before 'Step 1'");
    }
    const auto raw = Compile(WaveformGraph(kDataset, {{T::Conv1D, {{"filters", "4"}, {"kernel_size", "64"}, {"stride", "32"}, {"padding", "valid"}}},
                                                      {T::GlobalAvgPool, {}},
                                                      {T::Dense, kScores}},
                                           {{T::VoiceActivity, {}}, {T::AudioAugmentation, {{"freq_mask_probability", "0"},
                                                                                             {"time_mask_probability", "0"}}}}));
    Check(raw.is_valid && raw.audio_preprocessing.voice_activity && !raw.audio_preprocessing.has_feature_node,
          "before the raw waveform's model, and before an Audio Augmentation: " + ErrorsOf(raw));
}

cyxwiz::PreparedAudioSpec SpecOf(const Entry& entry, const cyxwiz::AudioPreprocessingConfig& features,
                                 cyxwiz::PreparedAudioKind kind) {
    cyxwiz::PreparedAudioSpec spec;
    spec.kind = kind;
    spec.sample_rate = entry.target_sr;
    spec.clip_mode = entry.clip_mode;
    spec.clip_samples = cyxwiz::AudioSetClipSamples(entry);
    spec.features = features;
    return spec;
}

std::shared_ptr<const cyxwiz::PreparedAudioSet> Prepared(const Entry& entry, const cyxwiz::AudioPreprocessingConfig& features,
                                                         cyxwiz::PreparedAudioKind kind, bool* from_cache = nullptr) {
    auto result = cyxwiz::PrepareAudioSet(entry, SpecOf(entry, features, kind), 2);
    if (!result.set) throw std::runtime_error("no prepared set: " + result.error);
    if (from_cache) *from_cache = result.from_cache;
    return result.set;
}

struct Trimmed {
    std::vector<float> samples;
    bool nothing = false;  // nothing stood out: the recording as it is
};

// One recording alone through the library, the frames written out here: 25 ms
// through a Hann window every 10 ms of 8 kHz.
Trimmed Alone(const std::vector<float>& recording, const cyxwiz::AudioVoiceActivity& settings) {
    audio::AudioFeatureSpec frames;
    frames.sample_rate = kRate;
    frames.n_fft = 256;
    frames.win_length = 200;
    frames.hop_length = 80;
    const af::array wave(static_cast<dim_t>(recording.size()), recording.data());
    const int own = static_cast<int>(recording.size());
    const af::array length(1, &own);
    af::array kept;
    const af::array left = audio::TrimSilence(wave, length, audio::VoiceActivity(wave, length, frames, settings.spec), frames,
                                              settings.trim, kept);
    int samples = 0;
    kept.host(&samples);
    Trimmed out;
    if (samples == 0) return {recording, true};
    std::vector<float> all(recording.size());
    left.host(all.data());
    out.samples.assign(all.begin(), all.begin() + samples);
    return out;
}

void TestPrepared(const Entry& entry) {
    std::cout << "the prepared set against each recording alone\n";
    using Kind = cyxwiz::PreparedAudioKind;
    cyxwiz::AudioPreprocessingConfig plain = Compile(AudioGraph(kDataset, {{T::Flatten, {}}, {T::Dense, kScores}})).audio_preprocessing;
    const auto whole = Prepared(entry, plain, Kind::Waveform);
    std::vector<std::vector<float>> recordings;
    for (size_t i = 0; i < whole->Count(); ++i) recordings.emplace_back(whole->Values(i), whole->Values(i) + whole->Length(i));
    Check(!whole->Activity() && recordings.size() == kRecordings, "without the node the recordings are whole");

    for (const char* remove : {"ends", "all"}) {
        cyxwiz::AudioPreprocessingConfig with = plain;
        with.voice_activity = Settings({{"remove", remove}});
        std::vector<Trimmed> alone;
        cyxwiz::PreparedAudioActivity counted;
        for (const auto& recording : recordings) {
            alone.push_back(Alone(recording, *with.voice_activity));
            counted.recorded += static_cast<int64_t>(recording.size());
            counted.kept += static_cast<int64_t>(alone.back().samples.size());
            counted.kept_whole += alone.back().nothing ? 1 : 0;
        }
        const auto waves = Prepared(entry, with, Kind::Waveform);
        bool same = waves->Count() == alone.size();
        for (size_t i = 0; same && i < alone.size(); ++i)
            same = std::vector<float>(waves->Values(i), waves->Values(i) + waves->Length(i)) == alone[i].samples;
        Check(same, std::string(remove) + ": the waveforms kept are each recording's own, sample for sample");
        const auto& said = waves->Activity();
        Check(said && said->sample_rate == kRate && said->recorded == counted.recorded && said->kept == counted.kept &&
                  said->kept_whole == counted.kept_whole && counted.kept_whole == 1 && counted.kept * 10 < counted.recorded * 9,
              std::string(remove) + ": the set says what it kept (" + (said ? cyxwiz::VoiceActivityKeptText(*said) : "nothing") + ")");

        // Head cuts the clip from what is left.
        const auto features = Prepared(entry, with, Kind::Features);
        double farthest = 0.0;
        bool lengths = features->Count() == alone.size() && features->Activity() && features->Activity()->kept == counted.kept;
        const auto cap = static_cast<size_t>(cyxwiz::AudioSetClipSamples(entry));
        for (size_t i = 0; lengths && i < alone.size(); ++i) {
            std::vector<float> clip(cap, 0.0f);
            const size_t own = std::min(cap, alone[i].samples.size());
            std::copy_n(alone[i].samples.begin(), own, clip.begin());
            std::vector<int32_t> frames;
            const af::array expected = cyxwiz::ComputeAudioFeatures(cyxwiz::Tensor({1, cap}, clip.data()),
                                                                    {static_cast<int32_t>(own)}, kRate, with, frames);
            std::vector<float> wanted(static_cast<size_t>(expected.elements()));
            expected.as(f32).host(wanted.data());
            lengths = features->Length(i) == frames.at(0);
            for (size_t v = 0; v < static_cast<size_t>(frames[0]) * kMels; ++v)
                farthest = std::max(farthest, std::fabs(static_cast<double>(wanted[v]) - features->Values(i)[v]));
        }
        char text[48];
        std::snprintf(text, sizeof(text), " (farthest %.1e dB)", farthest);
        Check(lengths && farthest < 2e-2, std::string(remove) + ": Head's features are those of the start of what is left" + text);
        bool cached = false;
        const auto again = Prepared(entry, with, Kind::Features, &cached);
        Check(cached && again->Activity() && again->Activity()->kept == counted.kept && again->Activity()->kept_whole == 1,
              std::string(remove) + ": read back from the cache, it says the same");
    }

    // The batcher's words, and a clip no augmentation changed is the same from
    // the waveforms as from the features.
    auto config = Compile(MelGraph({}));
    std::shared_ptr<cyxwiz::AudioDatasetBatcher> once, each;
    const std::string warned = WarningsOf([&] {
        once = cyxwiz::MakeAudioTrainingBatcher(entry, config, 4, cyxwiz::AudioTrainingSplit(config));
        once->PrepareData();
    });
    Check(Has(warned, "1 clip had nothing above its background. It was kept whole."), "the Console warns of the noise: " + warned);
    config.audio_preprocessing.has_augmentation = true;
    config.audio_preprocessing.augmentation = {};
    config.audio_preprocessing.augmentation.gain_probability = 1.0f;
    each = cyxwiz::MakeAudioTrainingBatcher(entry, config, 4, cyxwiz::AudioTrainingSplit(config));
    each->PrepareData();
    double farthest = each->PreparedSet()->Kind() == Kind::Waveform && once->PreparedSet()->Kind() == Kind::Features ? 0.0 : INFINITY;
    for (size_t row = 0; row < entry.manifest->rows.size(); ++row) {
        const auto a = once->GetSourceSamples({row}), b = each->GetSourceSamples({row});
        if (!a || !b || a->data.NumElements() != b->data.NumElements()) { farthest = INFINITY; break; }
        const float *x = a->data.ReadData<float>(), *y = b->data.ReadData<float>();
        for (size_t i = 0; i < a->data.NumElements(); ++i) farthest = std::max(farthest, std::fabs(static_cast<double>(x[i]) - y[i]));
    }
    Check(farthest < 2e-2, "the clip cut from the waveform set is the features set's (farthest " + std::to_string(farthest) + ")");
}

void TestKeys(const Entry& entry) {
    std::cout << "the prepared set's key\n";
    cyxwiz::AudioPreprocessingConfig features = Compile(AudioGraph(kDataset, {{T::Flatten, {}}, {T::Dense, kScores}})).audio_preprocessing;
    for (const auto kind : {cyxwiz::PreparedAudioKind::Features, cyxwiz::PreparedAudioKind::Waveform}) {
        const auto key = [&](const cyxwiz::AudioPreprocessingConfig& c) {
            return cyxwiz::PreparedAudioSetKey(entry, SpecOf(entry, c, kind), "arrayfire_cpu:test");
        };
        std::set<std::string> keys{key(features)};
        for (const Params& settings : std::vector<Params>{{}, {{"remove", "all"}}, {{"threshold", "0.5"}}, {{"hold_ms", "50"}},
                                                          {{"shortest_ms", "20"}}, {{"range_db", "50"}}}) {
            auto with = features;
            with.voice_activity = Settings(settings);
            keys.insert(key(with));
        }
        Check(keys.size() == 7, std::string(cyxwiz::PreparedAudioKindWord(kind)) + ": the node and each of its settings is another set (" +
                                    std::to_string(keys.size()) + " keys of 7)");
    }
}

void TestShortest(const Entry& head) {
    std::cout << "Whole clip: a recording too short once its silence is out\n";
    Entry entry = head;
    entry.clip_mode = cyxwiz::AudioClipMode::Whole;
    cyxwiz::DataRegistry::Instance().RegisterAudioDataset(kDataset, entry);
    const auto prepare = [&](const Params& settings, const std::string& kernel) {
        const auto config = Compile(MelGraph(settings, {{T::Conv1D, {{"filters", "4"}, {"kernel_size", kernel}, {"padding", "valid"}}},
                                                        {T::GlobalAvgPool, {}},
                                                        {T::Dense, kScores}}));
        if (!config.is_valid) return "compile: " + ErrorsOf(config);
        try {
            cyxwiz::MakeAudioTrainingBatcher(entry, config, 4, cyxwiz::AudioTrainingSplit(config))->PrepareData();
        } catch (const std::exception& e) {
            return std::string(e.what());
        }
        return std::string();
    };
    // The first recording is 10400 samples, 82 frames; its sound of 0.1 s and
    // the hold on both sides leave about 0.3 s, 20 frames.
    const std::string refusal = prepare({}, "40");
    Check(Has(refusal, "without its silence") && Has(refusal, "'Layer 1' leaves the shortest recording"),
          "a kernel of 40 frames is refused once they are known: " + refusal);
    const std::string runs = prepare({}, "5");
    Check(runs.empty(), "a kernel of 5 frames runs " + runs);
    cyxwiz::DataRegistry::Instance().RegisterAudioDataset(kDataset, head);
}

const cyxwiz::properties_view::SettingGroup* Group(const cyxwiz::properties_view::View& view, const std::string& name) {
    for (const auto& group : view.groups)
        if (group.name == name) return &group;
    return nullptr;
}

void TestProperties(const Entry& entry) {
    std::cout << "Properties\n";
    const Graph graphs[] = {MelGraph({{"threshold", "0.45"}}), MelGraph({})};
    const auto view = [](const Graph& g) {
        cyxwiz::properties_view::Inputs in;
        in.node = &*std::find_if(g.nodes.begin(), g.nodes.end(), [](const auto& n) { return n.type == T::VoiceActivity; });
        in.metadata = cyxwiz::NodeMetadataRegistry::Instance().GetMetadata(T::VoiceActivity);
        in.nodes = &g.nodes;
        in.links = &g.links;
        return cyxwiz::properties_view::Build(in);
    };
    const auto before = view(graphs[0]);
    const auto* silence = Group(before, "Silence");
    std::string labels;
    if (silence)
        for (const auto& row : silence->rows) labels += row.label + ", ";
    Check(before.groups.size() == 1 && labels == "Remove, Threshold, Hold (ms), Shortest sound (ms), Range (dB), ",
          "its settings, and no result before a run: " + labels);
    const uint64_t serial = cyxwiz::KnownVoiceActivitySerial();
    auto config = Compile(graphs[0]).audio_preprocessing;
    const auto set = Prepared(entry, config, cyxwiz::PreparedAudioKind::Features);
    const auto after = view(graphs[0]);
    const auto* result = Group(after, "Result");
    using Tone = cyxwiz::properties_view::GroupNote::Tone;
    Check(cyxwiz::KnownVoiceActivitySerial() == serial + 1 && result && after.groups.back().name == "Result" &&
              result->rows.empty() && result->notes.size() == 2 && result->notes[0].tone == Tone::Fact &&
              result->notes[0].text == cyxwiz::VoiceActivityKeptText(*set->Activity()) && result->notes[1].tone == Tone::Muted &&
              result->notes[1].text == "1 clip had nothing above its background. It was kept whole.",
          "the result once a set is prepared: " + (result && !result->notes.empty() ? result->notes[0].text : std::string("none")));
    cyxwiz::PreparedAudioActivity hours;
    hours.sample_rate = 16000;
    hours.recorded = int64_t{16000} * (6 * 3600 + 36 * 60);
    hours.kept = int64_t{16000} * (5 * 3600 + 40 * 60);
    hours.kept_whole = 3;
    Check(cyxwiz::VoiceActivityKeptText(hours) == "Kept 5 h 40 min of 6 h 36 min (86 %)." &&
              cyxwiz::VoiceActivityKeptWholeText(hours) == "3 clips had nothing above their background. They were kept whole.",
          cyxwiz::VoiceActivityKeptText(hours) + " " + cyxwiz::VoiceActivityKeptWholeText(hours));
    hours.kept_whole = 0;
    Check(cyxwiz::VoiceActivityKeptWholeText(hours).empty(), "no second line when every clip had a sound");
    const auto rows = cyxwiz::audio_input_view::WhatItDoes(
        *std::find_if(graphs[1].nodes.begin(), graphs[1].nodes.end(), [](const auto& n) { return n.type == T::VoiceActivity; }), nullptr);
    Check(!rows.empty(), "What it does has words for it");
}

void TestRecord() {
    std::cout << "a checkpoint's record\n";
    const auto record = [](const Graph& g) { return *cyxwiz::RunAudioPreparation(Compile(g)); };
    const auto none = record(AudioGraph(kDataset, {{T::Flatten, {}}, {T::Dense, kScores}}));
    const auto with = record(MelGraph({}));
    Check(!cyxwiz::AudioPreparationToJson(none).contains("voice_activity"), "a graph without the node records what it did before it");
    Check(Has(cyxwiz::AudioPreparationChange(none, with), "now takes silence out") &&
              Has(cyxwiz::AudioPreparationChange(with, none), "no Voice Activity node"),
          "the node added and taken away: " + cyxwiz::AudioPreparationChange(none, with));
    std::string missed, lost;
    for (const auto& [name, value, named] :
         {std::tuple{"remove", "all", "Voice Activity's part removed is now all silence; the model trained with the silence at the ends"},
          std::tuple{"threshold", "0.5", "Voice Activity's threshold is now 0.5; the model trained with 0.4"},
          std::tuple{"hold_ms", "50", "Voice Activity's hold is now 50 ms; the model trained with 100 ms"},
          std::tuple{"shortest_ms", "20", "Voice Activity's shortest sound is now 20 ms; the model trained with 60 ms"},
          std::tuple{"range_db", "50", "Voice Activity's range is now 50 dB; the model trained with 60 dB"}}) {
        const auto now = record(MelGraph({{name, value}}));
        const std::string change = cyxwiz::AudioPreparationChange(with, now);
        if (!Has(change, named)) missed += std::string(name) + " (" + change + ") ";
        if (!cyxwiz::AudioPreparationChange(now, cyxwiz::AudioPreparationFromJson(cyxwiz::AudioPreparationToJson(now))).empty())
            lost += std::string(name) + " ";
    }
    Check(missed.empty(), "every setting by its name " + missed);
    Check(lost.empty(), "every setting reads back from the file as it was " + lost);
}

// Eight recordings with their text, of two speakers, silent at both ends.
Entry WriteSpeech(const fs::path& folder) {
    fs::create_directories(folder / "wavs");
    std::ofstream out(folder / "metadata.csv", std::ios::binary);
    out << "file|text|speaker\n";
    for (size_t i = 0; i < 8; ++i) {
        std::vector<float> sound = Noise(9600, 100 + static_cast<uint32_t>(i));
        AddTone(sound, 3200, 3200 + 80 * i, 200.0 + 20.0 * static_cast<double>(i));
        const std::string name = "wavs/s" + std::to_string(i) + ".wav";
        cyxwiz::test::WriteAudio(folder / name, cyxwiz::test::kWav, kRate, sound);
        out << name << "|say " << static_cast<char>('a' + i) << "|" << (i % 2 ? "ann" : "bob") << "\n";
    }
    out.close();
    Entry entry;
    entry.paired = true;
    entry.labeled_subdirs = false;
    entry.csv_path = folder / "metadata.csv";
    entry.folder_path = folder;
    entry.target_sr = kRate;
    entry.clip_mode = cyxwiz::AudioClipMode::Whole;
    cyxwiz::LoadAudioManifest(entry);
    return entry;
}

// A Voice Activity between the audio pin and all that read it.
int TrimAudio(paired::Graph& g) {
    const int pin = g.PinId(g.loader, "audio", false), node = g.Add(T::VoiceActivity, kNode);
    for (auto& link : g.links)
        if (link.from_pin == pin) {
            link.from_node = node;
            link.from_pin = g.Node(node).outputs.at(0).id;
        }
    g.Field("audio", node);
    return node;
}

void TestPaired(const Entry& entry) {
    std::cout << "paired speech\n";
    paired::Aligner a = paired::AlignerGraph();
    paired::AddSpeaker(a.g, a.embedding);
    paired::AddPitch(a.g, a.decoder);
    TrimAudio(a.g);
    const auto config = paired::Compile(a.g);
    Check(!config.HasErrors() && config.audio_preprocessing.voice_activity && config.audio_preprocessing.pitch,
          "the aligner and pitch graph with the silence out: " + paired::ErrorsOf(config));
    if (!config.HasErrors()) {
        auto batcher = cyxwiz::MakeRecordingsBatcher(entry, config, 4, cyxwiz::AudioTrainingSplit(config));
        batcher->PrepareData();
        batcher->PrepareFittedSteps({}, true);
        const auto* set = batcher->PreparedSet();
        const auto* pitch = batcher->PreparedPitch();
        bool same = set && pitch && set->Count() == 8 && pitch->Count() == 8;
        // 9600 samples are 76 frames; the sound and its hold about 40.
        for (size_t i = 0; same && i < 8; ++i) same = set->Length(i) == pitch->Length(i) && set->Length(i) < 60;
        const cyxwiz::Batch batch = batcher->GetNextBatch();
        Check(same && batch.size == 4, "the pitch is measured on the frames that are left");
    }

    // A reader of the audio pin past the node.
    paired::Aligner past = paired::AlignerGraph();
    TrimAudio(past.g);
    paired::AddPitch(past.g, past.decoder);  // on the audio pin itself
    Check(Has(paired::ErrorsOf(paired::Compile(past.g)), "'Pitch' reads the recordings before 'Voice Activity'"),
          "a Pitch past the node: " + paired::ErrorsOf(paired::Compile(past.g)));

    // A model that does not read the audio: the frames are the trimmed ones.
    paired::Graph text = paired::PairedBase();
    const int embedding = text.Add(T::Embedding, "Text embedding", {{"num_embeddings", "64"}, {"embedding_dim", "8"}});
    const int pool = text.Add(T::GlobalAvgPool, "Pool"), scores = text.Add(T::Dense, "Scores", {{"units", "2"}});
    const int mel = text.Add(T::MelSpectrogram, "Mel", {{"n_fft", "256"}, {"hop_length", "128"}, {"n_mels", "12"}});
    text.Field("text", embedding);
    text.Link(embedding, pool);
    text.Link(pool, scores);
    text.Link(scores, text.loss, 0, 0);
    text.Field("speaker", text.loss, 1);
    text.Field("audio", mel);
    TrimAudio(text);
    const auto unread = paired::Compile(text);
    Check(!unread.HasErrors() && unread.audio_preprocessing.voice_activity && unread.audio_preprocessing.has_feature_node,
          "a Mel the model does not read, behind the node: " + paired::ErrorsOf(unread));

    // Durations from a column count the whole recordings.
    paired::SpeechFrames column = paired::SpeechFramesGraph();
    TrimAudio(column.g);
    Check(Has(paired::ErrorsOf(paired::Compile(column.g)), cyxwiz::kSpeechSilenceDurationsRefusal),
          "durations from a column are refused by Compile: " + paired::ErrorsOf(paired::Compile(column.g)));
    Entry counted = entry;
    counted.durations_mode = cyxwiz::AudioDurationsMode::Column;
    std::string refusal;
    try {
        (void)cyxwiz::MakeRecordingsBatcher(counted, config, 4, cyxwiz::AudioTrainingSplit(config));
    } catch (const std::exception& e) {
        refusal = e.what();
    }
    Check(refusal == cyxwiz::kSpeechSilenceDurationsRefusal, "and by the batcher: " + refusal);
}

void TestTrains(const Entry& entry, const fs::path& root) {
    std::cout << "sounds that begin after the clip length\n";
    const auto run = [&](const Graph& g, const std::string& folder) {
        auto config = Compile(g);
        config.epochs = 12;
        return Train(entry, config, root / folder);
    };
    const auto with = run(MelGraph({}), "train_with");
    const auto without = run(AudioGraph(kDataset, {{T::Flatten, {}}, {T::Dense, kScores}}), "train_without");
    const auto text = [](const Trained& t) {
        return std::to_string(t.metrics.val_accuracy) + (t.error.empty() ? "" : " " + t.error);
    };
    Check(with.error.empty() && with.metrics.is_complete && with.metrics.val_accuracy > 0.8f,
          "with the node the three tones are told apart (validation accuracy " + text(with) + ")");
    Check(without.error.empty() && without.metrics.is_complete && without.metrics.val_accuracy < 0.8f,
          "without it every clip is the noise before them (validation accuracy " + text(without) + ")");
}

}  // namespace

int main() {
    if (!cyxwiz::test::BeginTrainingOracleTest("test_audio_voice_activity")) return 1;
    const fs::path root = fs::temp_directory_path() /
                          ("cyxwiz_voice_activity_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    (void)cyxwiz::loaders::All();  // the loaders install the compiler's dataset hooks
    if (!cyxwiz::NodeMetadataRegistry::Instance().IsInitialized()) cyxwiz::NodeMetadataRegistry::Instance().Initialize();
    try {
        cyxwiz::SetProjectCacheRoot(root / "project");
        const Entry entry = WriteQuietStarts(root / "tones");
        const Entry speech = WriteSpeech(root / "speech");
        cyxwiz::DataRegistry::Instance().RegisterAudioDataset(kDataset, entry);
        cyxwiz::DataRegistry::Instance().RegisterAudioDataset(kSpeech, speech);
        TestSettings();
        TestPlace();
        TestPrepared(entry);
        TestKeys(entry);
        TestShortest(entry);
        TestProperties(entry);
        TestRecord();
        TestPaired(speech);
        TestTrains(entry, root);
        cyxwiz::DataRegistry::Instance().UnregisterAudioDataset(kDataset);
        cyxwiz::DataRegistry::Instance().UnregisterAudioDataset(kSpeech);
    } catch (const std::exception& e) {
        Check(false, std::string("threw: ") + e.what());
    }
    const std::string device = cyxwiz::test::TrainingDeviceProblem();
    Check(device.empty(), "every run stayed on the test device " + device);
    std::error_code ignored;
    fs::remove_all(root, ignored);
    std::printf("%s (%d failure%s)\n", failures == 0 ? "PASS" : "FAIL", failures, failures == 1 ? "" : "s");
    return failures == 0 ? 0 : 1;
}
