// Even Out the Level: each recording brought to one level when the set is
// prepared, before a clip is cut from it.
// Checked here: the gain itself, against its definition and each clip alone;
// every setting read, and refused by its name; its places in the graph, before
// and after a Voice Activity, refused elsewhere by name; the prepared set holds
// what cyxwiz::audio's EvenLevel makes of each recording, in the graph's order
// of the two steps; a graph without the node keeps the key and the samples of
// its set, and each setting changes the key; Explore > Samples plays the same
// sound; the mean and spread a Normalize measures follow the step before it; a
// checkpoint's record gives the settings back and names what changed; quiet and
// loud recordings of one class train to the same answer.
// Runs on the device CYXWIZ_TEST_ARRAYFIRE_BACKEND asks for, Strict.

#include "audio_graph_test_util.h"

#include "../src/core/audio_clip_policy.h"
#include "../src/core/audio_dataset_batcher.h"
#include "../src/core/audio_features.h"
#include "../src/core/audio_input_presentation.h"
#include "../src/core/audio_preparation.h"
#include "../src/core/heard_clip.h"
#include "../src/core/node_metadata_registry.h"
#include "../src/core/path_text.h"
#include "../src/core/prepared_audio_reader.h"
#include "../src/core/prepared_audio_set.h"
#include "../src/core/project_cache_dir.h"
#include "../src/core/recording_steps.h"
#include "../src/gui/loaders/data_loader.h"

#include <cyxwiz/audio_dsp.h>

#include <arrayfire.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <memory>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

using namespace cyxwiz::test::audio_graph;
namespace audio = cyxwiz::audio;
using Kind = cyxwiz::PreparedAudioKind;

namespace {

int failures = 0;

void Check(bool condition, const std::string& message) {
    std::printf("  %s %s\n", condition ? "ok  " : "FAIL", message.c_str());
    std::fflush(stdout);
    if (!condition) ++failures;
}

const char* const kDataset = "even_level";
constexpr const char* kNode = "Even Out the Level";
const Layers kSmall = {{T::Flatten, {}}, {T::Dense, kScores}};

double Rms(const std::vector<float>& sound) {
    double sum = 0.0;
    for (const float v : sound) sum += static_cast<double>(v) * v;
    return sound.empty() ? 0.0 : std::sqrt(sum / static_cast<double>(sound.size()));
}
double Peak(const std::vector<float>& sound) {
    double most = 0.0;
    for (const float v : sound) most = std::max(most, std::fabs(static_cast<double>(v)));
    return most;
}
double Db(double amplitude) { return 20.0 * std::log10(amplitude); }
double Factor(double db) { return std::pow(10.0, db / 20.0); }

// The definition, in float64.
double GainOf(const std::vector<float>& sound, const audio::LevelSpec& level) {
    const double rms = Rms(sound), peak = Peak(sound);
    if (rms <= 0.0) return 1.0;
    return std::min({Factor(level.target_db) / rms, Factor(level.peak_db) / peak, Factor(level.most_gain_db)});
}

std::vector<float> Scaled(std::vector<float> sound, double by) {
    for (float& v : sound) v = static_cast<float>(v * by);
    return sound;
}

std::vector<float> Even(const std::vector<float>& sound, const audio::LevelSpec& level, float* gain = nullptr) {
    const int own = static_cast<int>(sound.size());
    af::array gains;
    const af::array out = audio::EvenLevel(af::array(static_cast<dim_t>(sound.size()), sound.data()), af::array(1, &own), level, &gains);
    std::vector<float> host(sound.size());
    out.host(host.data());
    if (gain) gains.host(gain);
    return host;
}

double Furthest(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return INFINITY;
    double most = 0.0;
    for (size_t i = 0; i < a.size(); ++i) most = std::max(most, std::fabs(static_cast<double>(a[i]) - b[i]));
    return most;
}

void TestGain() {
    std::cout << "the gain\n";
    const audio::LevelSpec level;
    const std::vector<float> tone = cyxwiz::test::Tone(8000, 440.0, kRate, 0.3);
    std::vector<float> click(8000, 0.0005f);
    click[4000] = 0.5f;
    const std::vector<float> faint = Scaled(tone, 1e-5);
    const std::vector<std::vector<float>> clips = {Scaled(tone, 0.01), Scaled(tone, 3.0), click, faint, std::vector<float>(8000, 0.0f)};
    const char* const what[] = {"a quiet sound is raised to the level", "a loud one is lowered to it",
                                "a loud click holds its recording below the level: no sample passes the peak limit",
                                "a very faint one is raised by the most gain and no more", "digital silence stays as it is"};
    const double levels[] = {-23.0, -23.0, NAN, NAN, NAN};
    for (size_t i = 0; i < clips.size(); ++i) {
        float gain = 0.0f;
        const auto out = Even(clips[i], level, &gain);
        const double wanted = GainOf(clips[i], level);
        const bool right = std::fabs(gain / wanted - 1.0) < 1e-5 && Furthest(out, Scaled(clips[i], wanted)) < 1e-6 &&
                           Peak(out) <= Factor(level.peak_db) * (1.0 + 1e-6) &&
                           (std::isnan(levels[i]) || std::fabs(Db(Rms(out)) - levels[i]) < 1e-3);
        Check(right, std::string(what[i]) + ": x" + std::to_string(gain));
    }

    // Together, padded to the longest: each as alone, and nothing after its end.
    std::vector<std::vector<float>> lengths = {std::vector<float>(clips[0].begin(), clips[0].begin() + 5000), clips[1],
                                               std::vector<float>(clips[1].begin(), clips[1].begin() + 1)};
    std::vector<float> block(8000 * 3, 0.7f);  // what follows a clip is not read
    std::vector<int> own;
    for (size_t c = 0; c < 3; ++c) {
        std::copy(lengths[c].begin(), lengths[c].end(), block.begin() + static_cast<std::ptrdiff_t>(8000 * c));
        own.push_back(static_cast<int>(lengths[c].size()));
    }
    std::vector<float> together(block.size());
    audio::EvenLevel(af::array(8000, 3, block.data()), af::array(3, own.data()), level).host(together.data());
    double farthest = 0.0, after = 0.0;
    for (size_t c = 0; c < 3; ++c) {
        const auto alone = Even(lengths[c], level);
        for (size_t i = 0; i < 8000; ++i) {
            const float v = together[8000 * c + i];
            if (i < alone.size()) farthest = std::max(farthest, std::fabs(static_cast<double>(v) - alone[i]));
            else after = std::max(after, std::fabs(static_cast<double>(v)));
        }
    }
    Check(farthest < 1e-6 && after == 0.0, "a batch gives each clip its own gain, by its own samples (farthest " + std::to_string(farthest) + ")");

    // Ten minutes: the level of a long recording is not lost in a float sum.
    std::vector<float> lengthy(static_cast<size_t>(kRate) * 600);
    for (size_t i = 0; i < lengthy.size(); ++i) lengthy[i] = (i < 8000 ? 0.4f : 0.002f) * static_cast<float>(std::sin(0.3 * static_cast<double>(i)));
    float gain = 0.0f;
    Even(lengthy, level, &gain);
    Check(std::fabs(gain / GainOf(lengthy, level) - 1.0) < 1e-4, "ten minutes: x" + std::to_string(gain));

    for (const auto& [spec, word] : {std::pair{audio::LevelSpec{1.0f}, "the level"}, std::pair{audio::LevelSpec{-20.0f, 3.0f}, "the peak limit"},
                                     std::pair{audio::LevelSpec{-10.0f, -12.0f}, "must not be below the level"},
                                     std::pair{audio::LevelSpec{-20.0f, -1.0f, -3.0f}, "the most"}})
        Check(Has(audio::ValidateLevel(spec), word), "refused: " + audio::ValidateLevel(spec));
}

// Three tones; every second recording is about 30 dB softer. Half of each is a
// faint noise, so a Voice Activity has something to take out.
constexpr size_t kRecordings = 24;

Entry WriteUneven(const fs::path& folder) {
    const double hz[kClasses] = {300.0, 900.0, 2100.0};
    for (size_t i = 0; i < kRecordings; ++i) {
        std::vector<float> sound(1500 + 40 * i, 0.0f);
        const auto tone = cyxwiz::test::Tone(1600, hz[i % kClasses] * (1.0 + 0.004 * static_cast<double>(i)), kRate, 0.4);
        sound.insert(sound.end(), tone.begin(), tone.end());
        uint32_t state = static_cast<uint32_t>(i) * 2654435761u + 1u;
        for (float& v : sound) {
            state = state * 1664525u + 1013904223u;
            v += static_cast<float>(0.002 * (static_cast<double>(state >> 8) / 8388608.0 - 1.0));
        }
        cyxwiz::test::WriteAudio(folder / std::string(1, static_cast<char>('a' + i % kClasses)) /
                                     ("c" + std::string(i < 10 ? "0" : "") + std::to_string(i) + ".wav"),
                                 cyxwiz::test::kWav, kRate, Scaled(sound, i % 2 ? 0.03 : 1.0));
    }
    Entry entry;
    entry.folder_path = folder;
    entry.target_sr = kRate;
    entry.max_duration = 1.0f;
    cyxwiz::LoadAudioManifest(entry);
    return entry;
}

int Named(const Graph& g, const std::string& name) {
    return std::find_if(g.nodes.begin(), g.nodes.end(), [&](const auto& n) { return n.name == name; })->id;
}

// `type` between the node named `after` and the node named `before`.
int Insert(Graph& g, const std::string& after, const std::string& before, T type, const std::string& name, const Params& params = {}) {
    const int from = Named(g, after), target = Named(g, before), added = g.Add(type, name, params);
    for (auto& link : g.links)
        if (link.from_node == from && link.to_node == target) {
            link.from_node = added;
            link.from_pin = g.Node(added).outputs.at(0).id;
        }
    g.Link(from, added);
    return added;
}

Graph Plain(const std::string& statistics = "per_clip") { return AudioGraph(kDataset, kSmall, {}, T::MelSpectrogram, statistics); }
Graph Levelled(const Params& settings = {}, const std::string& statistics = "per_clip") {
    Graph g = Plain(statistics);
    Insert(g, "Loader", "Features", T::EvenLevel, kNode, settings);
    return g;
}

void TestSettings() {
    std::cout << "the settings\n";
    const auto plain = Compile(Plain());
    Check(plain.is_valid && !plain.audio_preprocessing.level, "no node, no step: " + ErrorsOf(plain));
    const auto made = Compile(Levelled());
    const auto& level = made.audio_preprocessing.level;
    Check(made.is_valid && level && level->spec.target_db == -23.0f && level->spec.peak_db == -1.0f &&
              level->spec.most_gain_db == 40.0f && !level->after_voice_activity && made.input_shape == plain.input_shape,
          "a new node: -23 dB, no sample above -1 dB, at most 40 dB louder: " + ErrorsOf(made));
    Graph bare = Levelled();
    bare.Node(Named(bare, kNode)).parameters.clear();
    const auto absent = Compile(bare);
    Check(absent.is_valid && absent.audio_preprocessing.level->spec.target_db == -23.0f &&
              absent.audio_preprocessing.level->spec.most_gain_db == 40.0f,
          "a node without settings is the same");
    const auto set = Compile(Levelled({{"level_db", "-18"}, {"peak_db", "-3"}, {"most_gain_db", "20"}}));
    Check(set.is_valid && set.audio_preprocessing.level->spec.target_db == -18.0f && set.audio_preprocessing.level->spec.peak_db == -3.0f &&
              set.audio_preprocessing.level->spec.most_gain_db == 20.0f,
          "each setting is read");
    for (const auto& [name, value] : {std::pair{"level_db", "3"}, std::pair{"level_db", "loud"}, std::pair{"peak_db", "-30"},
                                      std::pair{"most_gain_db", "-1"}}) {
        const auto config = Compile(Levelled({{name, value}}));
        Check(!config.is_valid && Has(ErrorsOf(config), std::string("[") + kNode + "]"), std::string(name) + " " + value + " is refused: " + ErrorsOf(config));
    }
    const Graph g = Levelled({{"level_db", "-18"}});
    const auto rows = cyxwiz::audio_input_view::WhatItDoes(
        *std::find_if(g.nodes.begin(), g.nodes.end(), [](const auto& n) { return n.type == T::EvenLevel; }), nullptr);
    Check(!rows.empty(), "What it does has words for it");
}

void TestPlace() {
    std::cout << "its place in the graph\n";
    Graph after = Plain();
    Insert(after, "Loader", "Features", T::VoiceActivity, "Voice Activity");
    Insert(after, "Voice Activity", "Features", T::EvenLevel, kNode);
    Graph before = Plain();
    Insert(before, "Loader", "Features", T::EvenLevel, kNode);
    Insert(before, kNode, "Features", T::VoiceActivity, "Voice Activity");
    const auto a = Compile(after), b = Compile(before);
    Check(a.is_valid && a.audio_preprocessing.voice_activity && a.audio_preprocessing.level->after_voice_activity,
          "after a Voice Activity: " + ErrorsOf(a));
    Check(b.is_valid && b.audio_preprocessing.voice_activity && !b.audio_preprocessing.level->after_voice_activity,
          "before one: " + ErrorsOf(b));
    const auto refused = [](const Graph& g, const std::string& on, const std::string& words) {
        const std::string errors = ErrorsOf(Compile(g));
        Check(Has(errors, "[" + on + "]") && Has(errors, words), words + ": " + errors);
    };
    {
        Graph g = Plain();
        Insert(g, "Features", "Scaling", T::EvenLevel, kNode);
        refused(g, kNode, "comes after 'Features'");
    }
    {
        Graph g = Plain();
        Insert(g, "Loader", "Features", T::AudioAugmentation, "Augment");
        Insert(g, "Augment", "Features", T::EvenLevel, kNode);
        refused(g, kNode, "comes after 'Augment'");
    }
    {
        Graph g = Levelled();
        Insert(g, kNode, "Features", T::EvenLevel, "Second");
        refused(g, "Second", std::string("'") + kNode + "'");
    }
    const auto raw = Compile(WaveformGraph(kDataset, {{T::Conv1D, {{"filters", "4"}, {"kernel_size", "64"}, {"stride", "32"}, {"padding", "valid"}}},
                                                      {T::GlobalAvgPool, {}},
                                                      {T::Dense, kScores}},
                                           {{T::EvenLevel, {}}}));
    Check(raw.is_valid && raw.audio_preprocessing.level && !raw.audio_preprocessing.has_feature_node,
          "before a model of the raw waveform: " + ErrorsOf(raw));
}

cyxwiz::PreparedAudioSpec SpecOf(const Entry& entry, const cyxwiz::AudioPreprocessingConfig& features, Kind kind) {
    cyxwiz::PreparedAudioSpec spec;
    spec.kind = kind;
    spec.sample_rate = entry.target_sr;
    spec.clip_mode = entry.clip_mode;
    spec.clip_samples = cyxwiz::AudioSetClipSamples(entry);
    spec.features = features;
    return spec;
}

std::shared_ptr<const cyxwiz::PreparedAudioSet> Prepared(const Entry& entry, const cyxwiz::AudioPreprocessingConfig& features, Kind kind,
                                                         bool* from_cache = nullptr) {
    auto result = cyxwiz::PrepareAudioSet(entry, SpecOf(entry, features, kind), 2);
    if (!result.set) throw std::runtime_error("no prepared set: " + result.error);
    if (from_cache) *from_cache = result.from_cache;
    return result.set;
}

std::vector<std::vector<float>> Sounds(const cyxwiz::PreparedAudioSet& set) {
    std::vector<std::vector<float>> out;
    for (size_t i = 0; i < set.Count(); ++i) out.emplace_back(set.Values(i), set.Values(i) + set.Stored(i));
    return out;
}

void TestPrepared(const Entry& entry) {
    std::cout << "the prepared set against each recording alone\n";
    const auto plain = Compile(Plain()).audio_preprocessing;
    const auto whole = Sounds(*Prepared(entry, plain, Kind::Waveform));
    const auto level = Compile(Levelled()).audio_preprocessing;
    const auto even = Sounds(*Prepared(entry, level, Kind::Waveform));
    double farthest = 0.0, widest = 0.0;
    for (size_t i = 0; i < whole.size(); ++i) {
        farthest = std::max(farthest, Furthest(even[i], Scaled(whole[i], GainOf(whole[i], level.level->spec))));
        widest = std::max(widest, std::fabs(Db(Rms(even[i])) + 23.0));
    }
    Check(even.size() == kRecordings && farthest < 1e-6 && widest < 1e-2,
          "every recording is at -23 dB and otherwise the same (farthest " + std::to_string(farthest) + ")");
    bool cached = false;
    Check(Sounds(*Prepared(entry, level, Kind::Waveform, &cached)) == even && cached, "read back from the cache, it is the same");

    // The order the graph has the two steps in.
    cyxwiz::AudioPreprocessingConfig silence = plain;
    silence.voice_activity = cyxwiz::AudioVoiceActivity{};
    const auto trimmed = Sounds(*Prepared(entry, silence, Kind::Waveform));
    cyxwiz::AudioPreprocessingConfig last = silence, first = silence;
    last.level = cyxwiz::AudioLevel{{}, true};
    first.level = cyxwiz::AudioLevel{{}, false};
    const auto after = Sounds(*Prepared(entry, last, Kind::Waveform)), before = Sounds(*Prepared(entry, first, Kind::Waveform));
    double off = 0.0, softest = INFINITY;
    for (size_t i = 0; i < trimmed.size(); ++i) {
        off = std::max(off, Furthest(after[i], Scaled(trimmed[i], GainOf(trimmed[i], last.level->spec))));
        softest = std::min(softest, Db(Rms(before[i])));
    }
    Check(off < 1e-6, "after a Voice Activity: the sound that is left is at the level (farthest " + std::to_string(off) + ")");
    Check(softest > -22.5, "before one: the recording with its silence was, so the sound is louder (" + std::to_string(softest) + " dB)");

    // What the page plays is what the set holds.
    double heard = 0.0;
    for (const size_t row : {size_t{0}, size_t{1}, kRecordings - 1}) {
        const auto clip = cyxwiz::HearClip(entry, last, row);
        heard = clip.sound.samples ? std::max(heard, Furthest(*clip.sound.samples, after[row])) : INFINITY;
        if (row == 1) Check(Has(clip.what, " dB louder."), "and it says how much louder: " + clip.what);
    }
    Check(heard < 1e-6, "Explore > Samples plays the prepared set's samples");

    // Every clip of a batch, from the features set and from the waveforms.
    auto config = Compile(Levelled());
    auto once = cyxwiz::MakeAudioTrainingBatcher(entry, config, 4, cyxwiz::AudioTrainingSplit(config));
    once->PrepareData();
    config.audio_preprocessing.has_augmentation = true;
    config.audio_preprocessing.augmentation = {};
    config.audio_preprocessing.augmentation.gain_probability = 1.0f;
    auto each = cyxwiz::MakeAudioTrainingBatcher(entry, config, 4, cyxwiz::AudioTrainingSplit(config));
    each->PrepareData();
    double apart = 0.0;
    for (size_t row = 0; row < kRecordings; ++row) {
        const auto a = once->GetSourceSamples({row}), b = each->GetSourceSamples({row});
        if (!a || !b || a->data.NumElements() != b->data.NumElements()) { apart = INFINITY; break; }
        const float *x = a->data.ReadData<float>(), *y = b->data.ReadData<float>();
        for (size_t i = 0; i < a->data.NumElements(); ++i) apart = std::max(apart, std::fabs(static_cast<double>(x[i]) - y[i]));
    }
    Check(apart < 2e-2, "a clip's features are the same from both kinds of set (farthest " + std::to_string(apart) + ")");
}

// Every way to cut a clip once: the features are those of a set whose files were
// at the level, and cut, from the start.
void TestClips(const Entry& entry, const fs::path& root) {
    std::cout << "clips of every kind\n";
    const auto plain = Compile(Plain()).audio_preprocessing, level = Compile(Levelled()).audio_preprocessing;
    const auto whole = Sounds(*Prepared(entry, plain, Kind::Waveform));
    Entry cut = entry;
    cut.max_duration = 0.21f;
    const int64_t cap = cyxwiz::AudioSetClipSamples(cut);
    for (const auto mode : {cyxwiz::AudioClipMode::Head, cyxwiz::AudioClipMode::Centre, cyxwiz::AudioClipMode::Whole}) {
        cut.clip_mode = mode;
        const std::string word = cyxwiz::kAudioClipModeWords[static_cast<size_t>(mode)];
        Entry made = cut;
        made.folder_path = root / ("cut_" + word);
        for (size_t i = 0; i < kRecordings; ++i) {
            const auto window = cyxwiz::AudioClipWindowOf(mode, static_cast<int64_t>(whole[i].size()), cap, false, 0, static_cast<int64_t>(i));
            const std::vector<float> even = Scaled(whole[i], GainOf(whole[i], level.level->spec));
            cyxwiz::test::WriteAudio(made.folder_path / cyxwiz::PathFromText(entry.manifest->rows[i].path), SF_FORMAT_WAV | SF_FORMAT_FLOAT, kRate,
                                     {even.begin() + window.first, even.begin() + window.first + window.samples});
        }
        cyxwiz::LoadAudioManifest(made);
        const auto a = Sounds(*Prepared(cut, level, Kind::Features)), b = Sounds(*Prepared(made, plain, Kind::Features));
        double apart = a.size() == b.size() && a.size() == kRecordings ? 0.0 : INFINITY;
        for (size_t i = 0; i < std::min(a.size(), b.size()); ++i) apart = std::max(apart, Furthest(a[i], b[i]));
        Check(apart < 2e-2, word + ": the features of the clips cut from it (farthest " + std::to_string(apart) + " dB)");
    }
}

// The level is of what is decoded: 8 and 24 bit files, and channels that are
// mixed to one, at another rate too.
void TestFiles(const fs::path& root) {
    std::cout << "files of other formats\n";
    struct File {
        const char* name;
        int format, rate, channels;
        double loud;
    };
    const File files[] = {{"8bit", SF_FORMAT_WAV | SF_FORMAT_PCM_U8, kRate, 1, 0.3},   {"24bit", SF_FORMAT_WAV | SF_FORMAT_PCM_24, kRate, 1, 0.0003},
                          {"float", SF_FORMAT_WAV | SF_FORMAT_FLOAT, kRate, 1, 1.4},   {"stereo", SF_FORMAT_WAV | SF_FORMAT_PCM_16, kRate, 2, 0.02},
                          {"eight", SF_FORMAT_WAV | SF_FORMAT_PCM_24, kRate, 8, 0.05}, {"44k", SF_FORMAT_WAV | SF_FORMAT_PCM_24, 44100, 2, 0.01},
                          {"full", SF_FORMAT_WAV | SF_FORMAT_PCM_16, kRate, 1, 1.0}};
    for (const File& file : files) {
        const auto tone = cyxwiz::test::Tone(static_cast<size_t>(file.rate) / 2, 440.0, file.rate, file.loud);
        std::vector<float> samples;
        for (const float v : tone)
            for (int c = 0; c < file.channels; ++c) samples.push_back(c == 0 ? v : v * 0.5f);
        cyxwiz::test::WriteAudio(root / "formats/a" / (std::string(file.name) + ".wav"), file.format, file.rate, samples, file.channels);
    }
    Entry entry;
    entry.folder_path = root / "formats";
    entry.target_sr = kRate;
    entry.clip_mode = cyxwiz::AudioClipMode::Whole;
    cyxwiz::LoadAudioManifest(entry);
    const auto plain = Compile(Plain()).audio_preprocessing, level = Compile(Levelled()).audio_preprocessing;
    const auto before = Sounds(*Prepared(entry, plain, Kind::Waveform)), after = Sounds(*Prepared(entry, level, Kind::Waveform));
    double apart = before.size() == std::size(files) ? 0.0 : INFINITY;
    std::string levels;
    for (size_t i = 0; i < before.size(); ++i) {
        apart = std::max(apart, Furthest(after[i], Scaled(before[i], GainOf(before[i], level.level->spec))));
        char text[80];
        std::snprintf(text, sizeof(text), " %s %.2f dB", entry.manifest->rows[i].path.c_str(), Db(Rms(after[i])));
        levels += text;
    }
    Check(apart < 1e-6, "each at the level of what is decoded (farthest " + std::to_string(apart) + "):" + levels);
}

void TestKeys(const Entry& entry) {
    std::cout << "the prepared set's key\n";
    const auto plain = Compile(Plain()).audio_preprocessing;
    const auto key = [&](const cyxwiz::AudioPreprocessingConfig& c) {
        return cyxwiz::PreparedAudioSetKey(entry, SpecOf(entry, c, Kind::Features), "arrayfire_cpu:test");
    };
    std::set<std::string> keys{key(plain)};
    for (const Params& settings : std::vector<Params>{{}, {{"level_db", "-20"}}, {{"peak_db", "-2"}}, {{"most_gain_db", "30"}}})
        keys.insert(key(Compile(Levelled(settings)).audio_preprocessing));
    cyxwiz::AudioPreprocessingConfig both = plain;
    both.voice_activity = cyxwiz::AudioVoiceActivity{};
    keys.insert(key(both));
    for (const bool after : {false, true}) {
        both.level = cyxwiz::AudioLevel{{}, after};
        keys.insert(key(both));
    }
    Check(keys.size() == 8, "the node, each setting and its side of a Voice Activity is another set (" + std::to_string(keys.size()) + " keys of 8)");
    Check(cyxwiz::RecordingStepsText(plain, kRate).empty(), "a graph without the steps adds nothing to its key");
}

// What a run's own reader reads after the setting changed.
void TestReader(const Entry& entry) {
    std::cout << "a run's reader\n";
    const auto read = [&](const Params& settings, size_t& decoded) {
        auto features = Compile(Levelled(settings)).audio_preprocessing;
        features.has_feature_node = false;  // the clips as they are
        cyxwiz::PreparedAudioReader reader(entry, features, 4, "test");
        reader.PrepareData();
        decoded = reader.DecodedRecordings();
        std::vector<int32_t> own;
        const std::vector<size_t> rows{0, 1, kRecordings - 1};
        const af::array clips = af::flat(reader.ClipFeatures(rows.data(), rows.size(), {}, own));
        std::vector<float> values(static_cast<size_t>(clips.elements()));
        clips.as(f32).host(values.data());
        return std::pair{reader.PreparedSet()->Path().filename().string(), values};
    };
    size_t first = 0, changed = 0, again = 0, back = 0;
    const auto a = read({{"level_db", "-27"}}, first), b = read({{"level_db", "-31"}}, changed);
    const auto c = read({{"level_db", "-31"}}, again), d = read({{"level_db", "-27"}}, back);
    Check(first == kRecordings && changed == kRecordings && a.first != b.first,
          "a changed level makes a new prepared set (" + std::to_string(changed) + " recordings prepared again)");
    Check(again == 0 && back == 0 && c.first == b.first && d.first == a.first && c.second == b.second && d.second == a.second,
          "the same level reads the set it made, also after another one was made");
    const double apart = Furthest(b.second, Scaled(a.second, Factor(-4.0)));
    Check(Peak(a.second) > 0.0 && apart < 1e-6, "its clips are 4 dB softer and otherwise the same (farthest " + std::to_string(apart) + ")");
}

// Per bin statistics are measured on the training recordings when the run starts.
void TestStatistics(const Entry& entry) {
    std::cout << "Normalize after a step that changed\n";
    const auto fitted = [&](const Params& settings) {
        const auto config = Compile(Levelled(settings, "per_bin"));
        if (!config.is_valid) throw std::runtime_error(ErrorsOf(config));
        const Trained run = Train(entry, [&] { auto c = config; c.epochs = 1; return c; }(), fs::temp_directory_path() / "cyxwiz_even_level_fit");
        if (!run.error.empty() || !run.run) throw std::runtime_error("no run: " + run.error);
        const auto* step = cyxwiz::FindFittedStep(run.run->config.fitted_steps, cyxwiz::kAudioBinStatistics);
        return step ? cyxwiz::AudioBinStatisticsOf(*step).mean : std::vector<double>{};
    };
    const auto a = fitted({{"level_db", "-23"}}), b = fitted({{"level_db", "-33"}});
    const bool moved = !a.empty() && a.size() == b.size();
    double least = INFINITY, most = 0.0;
    for (size_t i = 0; moved && i < a.size(); ++i) {
        const double shift = a[i] - b[i];
        least = std::min(least, shift);
        most = std::max(most, shift);
    }
    // The mel bands are in dB: 10 dB softer recordings, 10 dB lower means.
    Check(moved && least > 9.0 && most < 11.0,
          "10 dB softer recordings: every band's mean is 10 dB lower (" + std::to_string(least) + " to " + std::to_string(most) + ", " +
              std::to_string(a.size()) + " bands)");
}

void TestRecord() {
    std::cout << "a checkpoint's record\n";
    const auto record = [](const Graph& g) { return *cyxwiz::RunAudioPreparation(Compile(g)); };
    const auto none = record(Plain()), with = record(Levelled());
    Check(!cyxwiz::AudioPreparationToJson(none).contains("level"), "a graph without the node records what it did before it");
    Check(!cyxwiz::AudioPreparationChange(none, with).empty() && !cyxwiz::AudioPreparationChange(with, none).empty() &&
              cyxwiz::AudioPreparationChange(with, with).empty(),
          "the node added: " + cyxwiz::AudioPreparationChange(none, with) + " | taken away: " + cyxwiz::AudioPreparationChange(with, none));
    for (const auto& [name, value] : {std::pair{"level_db", "-20"}, std::pair{"peak_db", "-2"}, std::pair{"most_gain_db", "30"}}) {
        const auto now = record(Levelled({{name, value}}));
        const std::string change = cyxwiz::AudioPreparationChange(with, now);
        Check(!change.empty() && cyxwiz::AudioPreparationChange(now, cyxwiz::AudioPreparationFromJson(cyxwiz::AudioPreparationToJson(now))).empty(),
              std::string(name) + " is named and read back: " + change);
    }
}

void TestTrains(const Entry& entry, const fs::path& root) {
    std::cout << "a run\n";
    auto config = Compile(Levelled());
    config.epochs = 12;
    const auto run = Train(entry, config, root / "train");
    Check(run.error.empty() && run.metrics.is_complete && run.metrics.val_accuracy > 0.8f,
          "the three tones are told apart (validation accuracy " + std::to_string(run.metrics.val_accuracy) + " " + run.error + ")");
}

}  // namespace

int main() {
    if (!cyxwiz::test::BeginTrainingOracleTest("test_even_level")) return 1;
    const fs::path root = fs::temp_directory_path() /
                          ("cyxwiz_even_level_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    (void)cyxwiz::loaders::All();  // the loaders install the compiler's dataset hooks
    if (!cyxwiz::NodeMetadataRegistry::Instance().IsInitialized()) cyxwiz::NodeMetadataRegistry::Instance().Initialize();
    try {
        cyxwiz::SetProjectCacheRoot(root / "project");
        const Entry entry = WriteUneven(root / "tones");
        cyxwiz::DataRegistry::Instance().RegisterAudioDataset(kDataset, entry);
        TestGain();
        TestSettings();
        TestPlace();
        TestPrepared(entry);
        TestClips(entry, root);
        TestFiles(root);
        TestKeys(entry);
        TestReader(entry);
        TestStatistics(entry);
        TestRecord();
        TestTrains(entry, root);
        cyxwiz::DataRegistry::Instance().UnregisterAudioDataset(kDataset);
    } catch (const std::exception& e) {
        Check(false, std::string("threw: ") + e.what());
    }
    const std::string device = cyxwiz::test::TrainingDeviceProblem();
    Check(device.empty(), "every run stayed on the test device " + device);
    std::error_code ignored;
    fs::remove_all(root, ignored);
    fs::remove_all(fs::temp_directory_path() / "cyxwiz_even_level_fit", ignored);
    std::printf(failures == 0 ? "[PASS] even out the level\n" : "[FAIL] %d check(s)\n", failures);
    return failures == 0 ? 0 : 1;
}
