// The Audio Augmentation's Noise and Rooms pins and its made rooms (TOFIX251
// 251.21a): recorded noise and a room's echo on the Train clips.
// Checked here: a graph saved before the pins, one with the new settings at
// their defaults and one whose recorded noise is set to never train the same
// weights, bit for bit, and their batches are what the node's two waveform
// steps gave before the pins, written out here; every new draw reads its own
// uniform number; the recordings come at the run's sample rate, a short noise
// repeated and a long one taken round its end; the steps run in the order gain,
// echo, recorded noise, Gaussian noise, each as its library function; a clip's
// result does not depend on its batch; Validation clips are unchanged; the
// compile's rules, each with its words; a recordings Data Input that comes
// first is not taken for the run's data; what Properties shows with the pins
// connected, not connected and with made rooms; a model trains with each.
// Runs on the device CYXWIZ_TEST_ARRAYFIRE_BACKEND asks for, Strict.

#include "audio_graph_test_util.h"

#include "../src/core/audio_augmentation.h"
#include "../src/core/audio_dataset_batcher.h"
#include "../src/core/audio_features.h"
#include "../src/core/audio_input_presentation.h"
#include "../src/core/graph_topology_utils.h"
#include "../src/core/node_metadata_registry.h"
#include "../src/core/prepared_audio_reader.h"
#include "../src/core/project_cache_dir.h"
#include "../src/core/properties_presentation.h"
#include "../src/gui/loaders/data_loader.h"

#include <cyxwiz/audio_dsp.h>

#include <arrayfire.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <tuple>
#include <vector>

using namespace cyxwiz::test::audio_graph;
namespace audio = cyxwiz::audio;

namespace {

int failures = 0;

void Check(bool condition, const std::string& message) {
    std::printf("  %s %s\n", condition ? "ok  " : "FAIL", message.c_str());
    std::fflush(stdout);
    if (!condition) ++failures;
}

const char* const kDataset = "augmented_clips";
const char* const kNoises = "noises";
const char* const kRooms = "rooms";
constexpr const char* kNode = "Augment";
constexpr float kNever = std::numeric_limits<float>::infinity();

// Even noise of the test's own, the same on every machine.
std::vector<float> Hiss(size_t samples, uint32_t seed, double level) {
    std::vector<float> out(samples);
    uint32_t state = seed * 2654435761u + 1u;
    for (auto& v : out) {
        state = state * 1664525u + 1013904223u;
        v = static_cast<float>(level * (static_cast<double>(state >> 8) / 8388608.0 - 1.0));
    }
    return out;
}

// At twice the run's rate: 0.05 s (shorter than a clip), 0.5 s and 1 s of hiss.
constexpr int kRecordedRate = 2 * kRate;
const std::vector<size_t> kNoiseSamples = {800, 8000, 16000};

Entry Loaded(const fs::path& folder) {
    Entry entry;
    entry.folder_path = folder;
    entry.target_sr = 44100;     // what the Data Input asks for does not matter: the run's rate does
    entry.max_duration = 0.1f;   // nor its clip length: the recordings are read whole
    cyxwiz::LoadAudioManifest(entry);
    return entry;
}

Entry WriteNoises(const fs::path& folder) {
    for (size_t i = 0; i < kNoiseSamples.size(); ++i)
        cyxwiz::test::WriteAudio(folder / "all" / ("n" + std::to_string(i) + ".wav"), cyxwiz::test::kWav, kRecordedRate,
                                 Hiss(kNoiseSamples[i], static_cast<uint32_t>(i) + 1, 0.3));
    return Loaded(folder);
}

// Two rooms: a click, then hiss that dies away within 0.1 s and 0.2 s.
Entry WriteRooms(const fs::path& folder) {
    for (size_t i = 0; i < 2; ++i) {
        const double last = 0.1 * static_cast<double>(i + 1) * kRecordedRate;
        std::vector<float> room = Hiss(static_cast<size_t>(last), static_cast<uint32_t>(i) + 50, 0.2);
        for (size_t s = 0; s < room.size(); ++s)
            room[s] *= static_cast<float>(std::pow(10.0, -3.0 * static_cast<double>(s) / last));
        room[20] = 0.9f;
        cyxwiz::test::WriteAudio(folder / "all" / ("r" + std::to_string(i) + ".wav"), cyxwiz::test::kWav, kRecordedRate, room);
    }
    return Loaded(folder);
}

int Named(const Graph& g, const std::string& name) {
    return std::find_if(g.nodes.begin(), g.nodes.end(), [&](const auto& n) { return n.name == name; })->id;
}

const Layers kHead = {{T::Flatten, {}}, {T::Dense, kScores}};
const std::vector<std::string> kNewSettings = {
    "recorded_noise_probability", "recorded_snr_min_db", "recorded_snr_max_db", "rooms",         "room_probability",
    "echo_min_s",                 "echo_max_s",          "direct_min_db",       "direct_max_db"};

// The audio graph with an Audio Augmentation between the Data Loader and the
// feature node.
Graph Augmented(const Params& settings = {}) {
    Graph g = AudioGraph(kDataset, kHead);
    const int loader = Named(g, "Loader"), features = Named(g, "Features");
    const int node = g.Add(T::AudioAugmentation, kNode, settings);
    for (auto& link : g.links)
        if (link.from_node == loader && link.to_node == features) {
            link.from_node = node;
            link.from_pin = g.Node(node).outputs.at(0).id;
        }
    g.Link(loader, node);
    return g;
}

// The raw waveform after the same node, which has no bins or frames to mask.
Graph AugmentedWaveform(Params settings = {}) {
    settings.insert({{"freq_mask_probability", "0"}, {"time_mask_probability", "0"}});
    return WaveformGraph(kDataset, kHead, {{T::AudioAugmentation, settings}});
}

// A Data Input of its own wired to the pin; `first`: the first node of the graph.
int Wire(Graph& g, const char* pin, const std::string& dataset, const std::string& name, bool first = false) {
    const int input = g.Add(T::DataInput, name, {{"file_category", "audio"}, {"dataset_name", dataset},
                                                 {"data_loaded", "true"}, {"configured", "true"}});
    const auto node = std::find_if(g.nodes.begin(), g.nodes.end(), [](const auto& n) { return n.type == T::AudioAugmentation; });
    const auto at = std::find_if(node->inputs.begin(), node->inputs.end(), [&](const auto& p) { return p.name == pin; });
    const int to = node->id;
    g.Link(input, to, 0, static_cast<size_t>(at - node->inputs.begin()));
    if (first) std::rotate(g.nodes.begin(), g.nodes.end() - 1, g.nodes.end());
    return input;
}

std::vector<float> Host(const af::array& a) {
    std::vector<float> out(static_cast<size_t>(a.elements()));
    if (!out.empty()) a.as(f32).host(out.data());
    return out;
}

bool SameBits(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
}

double Apart(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return std::numeric_limits<double>::infinity();
    double most = 0.0;
    for (size_t i = 0; i < a.size(); ++i) most = std::max(most, std::fabs(static_cast<double>(a[i]) - b[i]));
    return most;
}

struct Clips {
    std::vector<float> values;  // clip after clip, samples (or frames x bins) a clip
    std::vector<int32_t> own;
    std::vector<int64_t> rows;
    size_t steps = 0;
};

Clips Read(const cyxwiz::Batch& batch) {
    Clips out;
    const float* values = batch.data.ReadData<float>();
    out.values.assign(values, values + batch.data.NumElements());
    const int32_t* own = batch.lengths.ReadData<int32_t>();
    out.own.assign(own, own + batch.size);
    out.rows.assign(batch.row_ids.begin(), batch.row_ids.end());
    out.steps = batch.data.Shape().at(1);
    return out;
}

constexpr uint64_t kEpochSeed = 11;

// The run's training batcher at the start of the epoch of kEpochSeed.
std::shared_ptr<cyxwiz::AudioDatasetBatcher> TrainBatcher(const Entry& entry, cyxwiz::TrainingConfiguration config,
                                                          int batch_size = 4) {
    config.dataloader_seed = 7;
    std::shared_ptr<const cyxwiz::LabelPolicy> labels;
    auto batcher = cyxwiz::MakeAudioTrainingBatcher(entry, config, batch_size, cyxwiz::AudioTrainingSplit(config), &labels);
    (void)cyxwiz::ReadAugmentationRecordings(*batcher, config);
    batcher->PrepareFittedSteps({}, true);
    batcher->SetPhase(cyxwiz::BatcherPhase::Train);
    batcher->BeginEpoch(kEpochSeed);
    return batcher;
}

// AudioEpochOrder's round for the run seed 7 and kEpochSeed.
constexpr uint64_t kRound = (static_cast<uint64_t>(7u ^ 0x9E3779B9u) << 32) | kEpochSeed;

// Gain and Gaussian noise as the node ran them before it had other steps on
// the waveforms: uniform numbers 0 to 3 of the clip's key, the noise's own key.
af::array AsItWas(const af::array& waves, const std::vector<int32_t>& own, const std::vector<int64_t>& rows, uint64_t round,
                  const cyxwiz::AudioAugmentationSpec& spec) {
    const auto clips = static_cast<dim_t>(rows.size());
    std::vector<float> gain(rows.size(), 0.0f), snr(rows.size(), kNever);
    std::vector<unsigned long long> keys(rows.size(), 0);
    bool any_gain = false, any_noise = false;
    for (size_t c = 0; c < rows.size(); ++c) {
        const uint64_t key = audio::CounterHash(audio::CounterHash(round ^ 0x41554731ull) ^ static_cast<uint64_t>(rows[c]));
        if (audio::CounterUniform(key, 0) < spec.gain_probability)
            gain[c] = spec.gain_min_db + (spec.gain_max_db - spec.gain_min_db) * audio::CounterUniform(key, 1);
        if (audio::CounterUniform(key, 2) < spec.noise_probability) {
            snr[c] = spec.snr_min_db + (spec.snr_max_db - spec.snr_min_db) * audio::CounterUniform(key, 3);
            keys[c] = audio::CounterHash(key ^ 0x4E4F495345ull);
            any_noise = true;
        }
        any_gain = any_gain || gain[c] != 0.0f;
    }
    af::array out = waves;
    if (any_gain) out = audio::Gain(out, af::array(clips, gain.data()));
    if (any_noise)
        out = audio::AddNoise(out, audio::CounterNormal(waves.dims(0), af::array(clips, keys.data())),
                              af::array(clips, snr.data()), af::array(clips, own.data()));
    return out;
}

af::array Waves(const Clips& clips) {
    return af::array(static_cast<dim_t>(clips.steps), static_cast<dim_t>(clips.own.size()), clips.values.data());
}

void TestAsBefore(const Entry& entry, const fs::path& root) {
    std::cout << "a graph without the new settings\n";
    // As saved before the pins: none of the new settings in the node.
    const auto saved_before = [](Graph g) {
        for (auto& node : g.nodes)
            if (node.type == T::AudioAugmentation)
                for (const auto& name : kNewSettings) node.parameters.erase(name);
        return g;
    };
    Graph never = Augmented({{"recorded_noise_probability", "0"}, {"room_probability", "0"}});
    Wire(never, cyxwiz::kNoisePin, kNoises, "Noise recordings", true);
    Wire(never, cyxwiz::kRoomsPin, kRooms, "Room recordings");
    Graph never_wave = AugmentedWaveform({{"recorded_noise_probability", "0"}, {"room_probability", "0"}});
    Wire(never_wave, cyxwiz::kNoisePin, kNoises, "Noise recordings", true);

    // The raw waveform's batches against the two steps written out above.
    auto plain = TrainBatcher(entry, Compile(WaveformGraph(kDataset, kHead)));
    const Clips clips = Read(plain->GetNextBatch());
    std::string differ;
    std::vector<float> expected;
    for (const auto& [name, graph] : {std::pair<std::string, Graph>{"saved before the pins", saved_before(AugmentedWaveform())},
                                      {"with the new settings at their defaults", AugmentedWaveform()},
                                      {"with recordings wired and never used", never_wave}}) {
        const auto config = Compile(graph);
        const Clips got = Read(TrainBatcher(entry, config)->GetNextBatch());
        expected = Host(AsItWas(Waves(clips), clips.own, clips.rows, kRound, config.audio_preprocessing.augmentation));
        if (!config.is_valid || got.rows != clips.rows || got.own != clips.own || !SameBits(got.values, expected))
            differ += name + " " + ErrorsOf(config) + "; ";
    }
    Check(differ.empty() && !SameBits(expected, clips.values),
          "a batch is, bit for bit, gain then Gaussian noise as the node ran them before: " + differ);

    // And a whole run: the features, Normalize, the masks and the weights.
    const auto weights = [&](const Graph& g, const std::string& folder) {
        const auto trained = Train(entry, Compile(g), root / folder);
        std::vector<float> out;
        if (!trained.error.empty() || !trained.model) return out;
        for (const auto& [name, tensor] : trained.model->GetParameters()) {
            const float* values = tensor.ReadData<float>();
            out.insert(out.end(), values, values + tensor.NumElements());
        }
        return out;
    };
    const auto before = weights(saved_before(Augmented()), "saved_before");
    const auto now = weights(Augmented(), "defaults");
    const auto unused = weights(never, "never");
    const auto other = weights(Augmented({{"gain_probability", "0"}}), "no_gain");
    Check(!before.empty() && SameBits(before, now), "it trains the same weights with the new settings at their defaults");
    Check(!before.empty() && SameBits(before, unused), "and with recordings wired to both pins and never used");
    Check(!other.empty() && !SameBits(before, other), "(a run without the gain trains others)");
}

void TestDraws() {
    std::cout << "the draws\n";
    cyxwiz::AudioAugmentationSpec spec;
    spec.noise_dataset = kNoises;
    spec.rooms_dataset = kRooms;
    spec.recorded_snr_min_db = -3.0f;
    spec.recorded_snr_max_db = 9.0f;
    cyxwiz::AudioAugmentationSpec made = spec;
    made.rooms = cyxwiz::AudioRooms::Made;
    const auto between = [](float low, float high, float u) { return low + (high - low) * u; };
    size_t wrong = 0, noises = 0, echoes = 0;
    for (int64_t row = 0; row < 200; ++row) {
        const uint64_t key = cyxwiz::AudioAugmentationKey(kRound, row);
        const auto u = [&](uint64_t index) { return audio::CounterUniform(key, index); };
        const auto a = cyxwiz::DrawAudioWaveform(spec, kRound, row), b = cyxwiz::DrawAudioWaveform(made, kRound, row);
        const bool noise = u(6) < 0.5f, echo = u(10) < 0.5f;
        noises += noise;
        echoes += echo;
        const bool noise_right = noise ? a.recorded_snr_db == between(-3.0f, 9.0f, u(7)) && a.recording == u(8) && a.start == u(9)
                                       : a.recorded_snr_db == kNever;
        const bool room_right = a.echo == echo && b.echo == echo &&
                                (!echo || (a.room == u(11) && b.echo_s == between(0.2f, 0.8f, u(11)) &&
                                           b.direct_db == between(0.0f, 12.0f, u(12)) &&
                                           b.room_key == audio::CounterHash(key ^ 0x524F4F4D31ull)));
        const bool old_right = a.gain_db == (u(0) < 0.5f ? between(-6.0f, 6.0f, u(1)) : 0.0f) &&
                               a.snr_db == (u(2) < 0.5f ? between(10.0f, 30.0f, u(3)) : kNever);
        wrong += !(noise_right && room_right && old_right);
    }
    Check(wrong == 0 && noises > 60 && noises < 140 && echoes > 60 && echoes < 140,
          "each reads its own uniform number, 6 to 12, and leaves 0 to 3 to the gain and the noise (" +
              std::to_string(wrong) + " of 200 clips differ)");
    spec.noise_dataset.clear();
    spec.rooms_dataset.clear();
    bool off = !spec.RecordedNoise() && !spec.Room();
    for (int64_t row = 0; row < 50; ++row) {
        const auto draws = cyxwiz::DrawAudioWaveform(spec, kRound, row);
        off = off && !draws.echo && draws.recorded_snr_db == kNever;
    }
    Check(off, "nothing is drawn for a pin with nothing connected");
}

// The recordings as the node reads them.
std::shared_ptr<cyxwiz::AugmentationRecordings> Recordings(const Entry& entry, const char* what) {
    auto recordings = std::make_shared<cyxwiz::AugmentationRecordings>(entry, kRate, what, "test");
    recordings->PrepareData();
    return recordings;
}

void TestRecordings(const Entry& noises, const Entry& rooms) {
    std::cout << "the recordings\n";
    const auto noise = Recordings(noises, "noise");
    std::vector<std::vector<float>> whole;
    double apart = 0.0;
    for (size_t i = 0; i < noise->Count(); ++i) {
        whole.push_back(Host(noise->Whole({static_cast<int64_t>(i)})));
        const std::vector<float> written = Hiss(kNoiseSamples[i], static_cast<uint32_t>(i) + 1, 0.3);
        apart = std::max(apart, Apart(whole[i], Host(audio::Resample(af::array(static_cast<dim_t>(written.size()), written.data()),
                                                                     kRecordedRate, kRate))));
    }
    Check(noise->Count() == 3 && noise->Samples(0) == 400 && noise->Samples(2) == 8000 && apart < 2e-4,
          "whole and at the run's sample rate, whatever their Data Input asks for (at most " + std::to_string(apart) + " apart)");
    // A noise shorter than the clip is repeated, a longer one goes round its
    // end, one that fits is cut; -1 is silence.
    const std::vector<int64_t> which = {0, 1, -1, 2, 2}, starts = {390, 3000, 0, 100, 7999};
    constexpr int64_t kSamples = 2000;
    std::vector<float> expected;
    for (size_t c = 0; c < which.size(); ++c)
        for (int64_t s = 0; s < kSamples; ++s)
            expected.push_back(which[c] < 0 ? 0.0f
                                            : whole[static_cast<size_t>(which[c])][static_cast<size_t>(
                                                  (starts[c] + s) % noise->Samples(static_cast<size_t>(which[c])))]);
    // By value: the device's silence is a sample times 0, which can be -0.
    Check(Host(noise->Pieces(which, starts, kSamples)) == expected,
          "a piece starts where it was drawn and goes on at the recording's beginning");
    const auto room = Recordings(rooms, "room");
    const auto both = Host(room->Whole({1, -1, 0}));
    const size_t longest = static_cast<size_t>(room->Samples(1)), shorter = static_cast<size_t>(room->Samples(0));
    const bool placed = both.size() == 3 * longest && shorter < longest &&
                        std::all_of(both.begin() + static_cast<long>(longest), both.begin() + static_cast<long>(2 * longest),
                                    [](float v) { return v == 0.0f; }) &&
                        std::all_of(both.begin() + static_cast<long>(2 * longest + shorter), both.end(),
                                    [](float v) { return v == 0.0f; }) &&
                        *std::max_element(both.begin() + static_cast<long>(2 * longest), both.end()) > 0.3f;
    Check(placed, "rooms come whole, 0 after the shorter one and for a clip without one");
}

// What the node should make of `clips`, from the library's functions.
std::vector<float> InOrder(const Clips& clips, const cyxwiz::AudioAugmentationSpec& spec, cyxwiz::AugmentationRecordings* noise,
                           cyxwiz::AugmentationRecordings* rooms) {
    const auto count = static_cast<dim_t>(clips.rows.size());
    std::vector<float> gain, recorded, snr;
    std::vector<unsigned long long> keys;
    std::vector<int64_t> which_noise, starts, which_room;
    std::vector<audio::MadeRoom> made;
    const auto pick = [](float u, int64_t n) { return static_cast<int64_t>(static_cast<double>(u) * static_cast<double>(n)); };
    for (const int64_t row : clips.rows) {
        const auto draws = cyxwiz::DrawAudioWaveform(spec, kRound, row);
        gain.push_back(draws.gain_db);
        recorded.push_back(draws.recorded_snr_db);
        snr.push_back(draws.snr_db);
        keys.push_back(draws.noise_key);
        if (noise) {
            which_noise.push_back(pick(draws.recording, static_cast<int64_t>(noise->Count())));
            starts.push_back(pick(draws.start, noise->Samples(static_cast<size_t>(which_noise.back()))));
        }
        if (rooms) which_room.push_back(pick(draws.room, static_cast<int64_t>(rooms->Count())));
        made.push_back({draws.echo_s, draws.direct_db, draws.room_key});
    }
    const af::array own(count, clips.own.data());
    af::array out = audio::Gain(Waves(clips), af::array(count, gain.data()));
    out = audio::AddRoomEcho(out, rooms ? rooms->Whole(which_room)
                                        : audio::MakeRoomResponses(static_cast<int64_t>(std::ceil(double(spec.echo_max_s) * kRate)) + 1,
                                                                   kRate, made),
                             own);
    if (noise)
        out = audio::AddNoise(out, noise->Pieces(which_noise, starts, static_cast<int64_t>(clips.steps)),
                              af::array(count, recorded.data()), own);
    return Host(audio::AddNoise(out, audio::CounterNormal(static_cast<int64_t>(clips.steps), af::array(count, keys.data())),
                                af::array(count, snr.data()), own));
}

const Params kAlways = {{"gain_probability", "1"}, {"noise_probability", "1"}, {"recorded_noise_probability", "1"},
                        {"room_probability", "1"}, {"freq_mask_probability", "0"}, {"time_mask_probability", "0"}};

Params With(Params params, const Params& more) {
    for (const auto& [key, value] : more) params[key] = value;
    return params;
}

void TestSteps(const Entry& entry, const Entry& noises, const Entry& rooms) {
    std::cout << "the steps on a batch\n";
    auto plain = TrainBatcher(entry, Compile(WaveformGraph(kDataset, kHead)));
    const Clips clips = Read(plain->GetNextBatch());
    const auto noise = Recordings(noises, "noise"), room = Recordings(rooms, "room");
    for (const bool made : {false, true}) {
        const std::string name = made ? "made rooms" : "recorded rooms";
        Graph g = AugmentedWaveform(With(kAlways, {{"rooms", made ? "made" : "recorded"}, {"echo_max_s", "0.3"}}));
        Wire(g, cyxwiz::kNoisePin, kNoises, "Noise recordings");
        if (!made) Wire(g, cyxwiz::kRoomsPin, kRooms, "Room recordings");
        const auto config = Compile(g);
        const auto& spec = config.audio_preprocessing.augmentation;
        Check(config.is_valid && spec.RecordedNoise() && spec.Room() && spec.noise_dataset == kNoises &&
                  spec.rooms_dataset == (made ? "" : kRooms),
              name + ": the pins' data reaches the run: " + ErrorsOf(config));
        auto batcher = TrainBatcher(entry, config);
        const Clips got = Read(batcher->GetNextBatch());
        const auto expected = InOrder(clips, spec, noise.get(), made ? nullptr : room.get());
        Check(got.rows == clips.rows && got.own == clips.own && Apart(got.values, expected) < 1e-6 &&
                  Apart(got.values, clips.values) > 0.01,
              name + ": gain, echo, recorded noise, then Gaussian noise (" + std::to_string(Apart(got.values, expected)) + " apart)");
        bool silent_after = true;
        for (size_t c = 0; c < got.own.size(); ++c)
            for (size_t s = static_cast<size_t>(got.own[c]); s < got.steps; ++s)
                silent_after = silent_after && got.values[c * got.steps + s] == 0.0f;
        Check(silent_after, name + ": nothing sounds after a clip's own end");
        // Each clip alone in its batch gets what it got among four.
        auto alone = TrainBatcher(entry, config, 1);
        double most = 0.0;
        for (size_t c = 0; c < got.rows.size(); ++c) {
            const Clips one = Read(alone->GetNextBatch());
            const std::vector<float> among(got.values.begin() + static_cast<long>(c * got.steps),
                                           got.values.begin() + static_cast<long>((c + 1) * got.steps));
            most = std::max(most, one.rows.at(0) == got.rows[c] ? Apart(one.values, among) : kNever);
        }
        Check(most < 1e-5, name + ": a clip's sound does not depend on the clips beside it (" + std::to_string(most) + ")");
        // Validation reads each clip as it is.
        const auto validation = [](cyxwiz::AudioDatasetBatcher& from) {
            from.SetPhase(cyxwiz::BatcherPhase::Val);
            from.Reset();
            return Read(from.GetNextBatch()).values;
        };
        Check(SameBits(validation(*batcher), validation(*plain)), name + ": Validation clips are unchanged");
    }
    // A batcher whose recordings were not read says so.
    Graph g = AugmentedWaveform(kAlways);
    Wire(g, cyxwiz::kNoisePin, kNoises, "Noise recordings");
    auto config = Compile(g);
    std::shared_ptr<const cyxwiz::LabelPolicy> labels;
    auto forgotten = cyxwiz::MakeAudioTrainingBatcher(entry, config, 4, cyxwiz::AudioTrainingSplit(config), &labels);
    std::string refusal;
    forgotten->Reset();
    try {
        (void)forgotten->GetNextBatch();
    } catch (const std::exception& e) {
        refusal = e.what();
    }
    Check(Has(refusal, "noise recordings were not loaded"), "recordings that were not read are refused: " + refusal);
    const auto files = cyxwiz::ReadAugmentationRecordings(*forgotten, config);
    Check(files.size() == 1 && files.count(kNoises) && files.at(kNoises) == noises.manifest->fingerprint,
          "the run records which noise files it read");
    config.audio_preprocessing.augmentation.noise_dataset = "gone";
    refusal.clear();
    try {
        (void)cyxwiz::ReadAugmentationRecordings(*forgotten, config);
    } catch (const std::exception& e) {
        refusal = e.what();
    }
    Check(Has(refusal, "'gone', wired to the Audio Augmentation's Noise pin") && Has(refusal, "select Apply"),
          "and a set that is no longer loaded by its name: " + refusal);
}

std::string WarningsOf(const cyxwiz::TrainingConfiguration& config) {
    std::string text;
    for (const auto& issue : config.issues)
        if (issue.level == cyxwiz::IssueLevel::Warning) text += "[" + issue.node_name + "] " + issue.message + "; ";
    return text;
}

void TestCompile(const fs::path& root) {
    std::cout << "the compile's rules\n";
    const auto refused = [](const Graph& g, const std::string& on, const std::string& words) {
        const auto config = Compile(g);
        const std::string errors = ErrorsOf(config);
        Check(!config.is_valid && Has(errors, "[" + on + "]") && Has(errors, words), words + ": " + errors);
    };
    for (const auto& [name, value, words] :
         {std::tuple{"echo_min_s", "0", "echo_min_s must be above 0, not '0'"},
          std::tuple{"echo_max_s", "11", "echo_max_s must be at most 10, not '11'"},
          std::tuple{"recorded_snr_min_db", "26", "recorded_snr_min_db must be at most recorded_snr_max_db (25), not '26'"},
          std::tuple{"direct_min_db", "13", "direct_min_db must be at most direct_max_db (12), not '13'"},
          std::tuple{"direct_min_db", "-101", "direct_min_db must be at least -100, not '-101'"},
          std::tuple{"rooms", "cellar", "rooms must be recorded or made, not 'cellar'"}})
        refused(Augmented({{name, value}}), kNode, words);

    Graph first = Augmented({{"gain_probability", "0"}, {"noise_probability", "0"}});
    Wire(first, cyxwiz::kRoomsPin, kRooms, "Room recordings", true);
    const int noise_input = Wire(first, cyxwiz::kNoisePin, kNoises, "Noise recordings", true);
    const auto config = Compile(first);
    Check(config.is_valid && config.dataset_name == kDataset && config.audio_preprocessing.augmentation.noise_dataset == kNoises &&
              config.audio_preprocessing.augmentation.rooms_dataset == kRooms &&
              config.audio_preprocessing.augmentation.OnWaveforms() && config.output_size == kClasses,
          "recordings listed before the run's data are not taken for it: '" + config.dataset_name + "' " + ErrorsOf(config));
    const auto* data = cyxwiz::FindTrainingDataInput(first.nodes, first.links);
    Check(data && data->name == "Data Input", "nor by the node the run's data is looked up from");
    cyxwiz::AudioPreprocessingConfig feature;
    using After = cyxwiz::audio_input_view::FeatureAfterInput;
    Check(cyxwiz::audio_input_view::FindFeatureAfterInput(first.nodes, first.links, noise_input, feature) == After::Recordings &&
              cyxwiz::audio_input_view::FindFeatureAfterInput(first.nodes, first.links, Named(first, "Data Input"), feature) ==
                  After::Feature,
          "its Data Input speaks of no model reading them");
    for (auto& node : first.nodes)
        if (node.type == T::DataInput) node.parameters["folder_path"] = "somewhere";
    auto to_load = cyxwiz::CollectDataInputsToLoad(first.nodes, first.links, [](const std::string&) { return false; });
    std::sort(to_load.begin(), to_load.end());
    std::vector<int> inputs = {noise_input, Named(first, "Room recordings"), Named(first, "Data Input")};
    std::sort(inputs.begin(), inputs.end());
    Check(to_load == inputs, "Train loads the recordings of a reopened project too");

    Graph through = Augmented();
    const int recordings = Wire(through, cyxwiz::kNoisePin, kNoises, "Noise recordings");
    const int split = through.Add(T::DataSplit, "Noise split");
    through.links.back().from_node = split;
    through.links.back().from_pin = through.Node(split).outputs.at(0).id;
    through.Link(recordings, split);
    refused(through, kNode, "its Noise pin reads 'Noise split', and it takes a Data Input directly");

    Graph shared = Augmented();
    shared.Link(Named(shared, "Data Input"), Named(shared, kNode), 0, 1);
    refused(shared, kNode, "its Noise pin reads 'Data Input', which gives the run its clips too");

    Graph same = Augmented();
    Wire(same, cyxwiz::kNoisePin, kDataset, "Noise recordings");
    refused(same, "Noise recordings", "holds the same recordings as 'Data Input', the run's clips");

    // Loaded with No labels: what the pins read, and no clips of a run.
    {
        auto& registry = cyxwiz::DataRegistry::Instance();
        const auto labeled = registry.CopyAudioDatasetEntry(kNoises);
        Entry unlabeled;
        unlabeled.folder_path = labeled->folder_path;
        unlabeled.labeled_subdirs = false;
        unlabeled.target_sr = labeled->target_sr;
        cyxwiz::LoadAudioManifest(unlabeled);
        registry.RegisterAudioDataset("unlabeled_noises", unlabeled);
        Graph reads = Augmented();
        Wire(reads, cyxwiz::kNoisePin, "unlabeled_noises", "Noise recordings");
        const auto compiled = Compile(reads);
        Check(compiled.is_valid && compiled.audio_preprocessing.augmentation.noise_dataset == "unlabeled_noises" &&
                  unlabeled.manifest->rows.size() == labeled->manifest->rows.size(),
              "recordings without labels on the Noise pin: " + ErrorsOf(compiled));
        Graph clips = Augmented();
        clips.Node(Named(clips, "Data Input")).parameters["dataset_name"] = "unlabeled_noises";
        refused(clips, "Data Input", "was loaded with No labels, which is for the Noise and Rooms pins");
        registry.UnregisterAudioDataset("unlabeled_noises");
    }

    Graph two = Augmented();
    Wire(two, cyxwiz::kRoomsPin, kRooms, "Room recordings");
    Wire(two, cyxwiz::kRoomsPin, kNoises, "More rooms");
    refused(two, kNode, "its Rooms pin reads one Data Input, and 'More rooms' is wired to it too");

    Graph missing = Augmented();
    Wire(missing, cyxwiz::kNoisePin, "not_loaded", "Noise recordings");
    refused(missing, "Noise recordings", "Data is not loaded - open the node and click Apply");

    Graph unread = Augmented({{"rooms", "made"}});
    Wire(unread, cyxwiz::kRoomsPin, kRooms, "Room recordings");
    const auto warned = Compile(unread);
    Check(warned.is_valid && warned.audio_preprocessing.augmentation.rooms_dataset.empty() &&
              Has(WarningsOf(warned), "its Rooms setting is Made by the Engine, so those recordings are not read"),
          "rooms wired and not read: a warning: " + WarningsOf(warned) + ErrorsOf(warned));

    // A room recording longer than 2^20 samples at the run's rate (131 s at 8 kHz).
    cyxwiz::test::WriteAudio(root / "long" / "all" / "hall.wav", cyxwiz::test::kWav, 1000, Hiss(140000, 3, 0.1));
    cyxwiz::DataRegistry::Instance().RegisterAudioDataset("long_room", Loaded(root / "long"));
    Graph long_room = Augmented();
    Wire(long_room, cyxwiz::kRoomsPin, "long_room", "Room recordings");
    refused(long_room, "Room recordings", "is 140 s long, and a room recording");
    // The reader asks again: the run may be at another rate than the one compiled.
    const auto read_as = [&](const char* what) -> std::string {
        try {
            cyxwiz::AugmentationRecordings(Loaded(root / "long"), kRate, what, "test");
        } catch (const std::exception& e) {
            return e.what();
        }
        return {};
    };
    Check(Has(read_as("room"), "is 140 s long, and a room recording") && read_as("noise").empty(),
          "the reader refuses it as a room, not as a noise: " + read_as("room") + read_as("noise"));
    cyxwiz::DataRegistry::Instance().UnregisterAudioDataset("long_room");
}

using cyxwiz::properties_view::GroupNote;

const cyxwiz::properties_view::SettingGroup* Group(const cyxwiz::properties_view::View& view, const std::string& name) {
    for (const auto& group : view.groups)
        if (group.name == name) return &group;
    return nullptr;
}

std::string Labels(const cyxwiz::properties_view::SettingGroup* group) {
    std::string text;
    if (group)
        for (const auto& row : group->rows) text += row.label + ", ";
    return text;
}

bool OneNote(const cyxwiz::properties_view::SettingGroup* group, GroupNote::Tone tone, size_t before, const std::string& text) {
    return group && group->notes.size() == 1 && group->notes[0].tone == tone && group->notes[0].before_row == before &&
           group->notes[0].text == text;
}

void TestProperties() {
    std::cout << "Properties\n";
    const auto view = [](const Graph& g) {
        cyxwiz::properties_view::Inputs in;
        in.node = &*std::find_if(g.nodes.begin(), g.nodes.end(), [](const auto& n) { return n.type == T::AudioAugmentation; });
        in.metadata = cyxwiz::NodeMetadataRegistry::Instance().GetMetadata(T::AudioAugmentation);
        in.nodes = &g.nodes;
        in.links = &g.links;
        return cyxwiz::properties_view::Build(in);
    };
    const auto names = [](const cyxwiz::properties_view::View& v) {
        std::string text;
        for (const auto& group : v.groups) text += group.name + ", ";
        return text;
    };
    const std::string order = "Clips, Gain, Gaussian noise, Recorded noise, Room, Frequency masks, Time masks, ";
    Graph wired = Augmented();
    Wire(wired, cyxwiz::kNoisePin, kNoises, "Noise recordings");
    Wire(wired, cyxwiz::kRoomsPin, kRooms, "Room recordings");
    const auto connected = view(wired);
    Check(names(connected) == order, "its groups: " + names(connected));
    Check(OneNote(Group(connected, "Recorded noise"), GroupNote::Tone::Muted, 0,
                  "Reads 3 noise recordings from Noise recordings.") &&
              Labels(Group(connected, "Recorded noise")) == "Probability, SNR min (dB), SNR max (dB), ",
          "the noise pin connected: " + Labels(Group(connected, "Recorded noise")));
    Check(OneNote(Group(connected, "Room"), GroupNote::Tone::Muted, 1, "Reads 2 room recordings from Room recordings.") &&
              Labels(Group(connected, "Room")) == "Rooms, Probability, ",
          "the rooms pin connected: " + Labels(Group(connected, "Room")));
    const Graph bare = Augmented();
    const auto off = view(bare);
    Check(names(off) == order, "the groups keep their places with nothing connected: " + names(off));
    Check(OneNote(Group(off, "Recorded noise"), GroupNote::Tone::Warning, 0,
                  "Off: nothing is connected to the Noise pin. Connect a Data Input with a folder of noise recordings to "
                  "use it.") &&
              Labels(Group(off, "Recorded noise")).empty(),
          "the noise pin with nothing");
    Check(OneNote(Group(off, "Room"), GroupNote::Tone::Warning, 1,
                  "Off: nothing is connected to the Rooms pin. Connect a Data Input with room recordings, or choose Made "
                  "by the Engine.") &&
              Labels(Group(off, "Room")) == "Rooms, ",
          "the rooms pin with nothing");
    const Graph engine = Augmented({{"rooms", "made"}});
    const auto made = view(engine);
    Check(Group(made, "Room") && Group(made, "Room")->notes.empty() &&
              Labels(Group(made, "Room")) == "Rooms, Probability, Echo length min (s), Echo length max (s), "
                                             "Direct sound min (dB), Direct sound max (dB), ",
          "rooms made by the Engine: " + Labels(Group(made, "Room")));
    // What it does: from the last compile, which knows the pins.
    const auto compiled = Compile(wired);
    std::string words;
    for (const auto& row : cyxwiz::audio_input_view::WhatItDoes(wired.Node(Named(wired, kNode)), &compiled))
        words += row.label + ": " + row.value + "\n";
    Check(Has(words, "recorded rooms (p 0.5), recorded noise at 5 to 25 dB SNR (p 0.5), Gaussian noise at 10 to 30 dB SNR"),
          "What it does names the steps in their order: " + words);
}

void TestTrains(const Entry& entry, const fs::path& root) {
    std::cout << "training\n";
    Graph recorded = Augmented({{"recorded_snr_min_db", "10"}});
    Wire(recorded, cyxwiz::kNoisePin, kNoises, "Noise recordings", true);
    Wire(recorded, cyxwiz::kRoomsPin, kRooms, "Room recordings", true);
    const Graph made = Augmented({{"rooms", "made"}, {"echo_max_s", "0.3"}});
    for (const auto& [name, graph] : {std::pair<std::string, Graph>{"recorded noise and rooms", recorded}, {"made rooms", made}}) {
        auto config = Compile(graph);
        config.epochs = 12;
        const auto trained = Train(entry, config, root / ("train_" + name.substr(0, 4)));
        Check(trained.error.empty() && trained.metrics.is_complete && trained.metrics.val_accuracy > 0.6f,
              "the three tones are told apart with " + name + " (validation accuracy " +
                  std::to_string(trained.metrics.val_accuracy) + ") " + trained.error);
    }
}

}  // namespace

int main() {
    if (!cyxwiz::test::BeginTrainingOracleTest("test_audio_augmentation_recordings")) return 1;
    const fs::path root = fs::temp_directory_path() /
                          ("cyxwiz_augmentation_recordings_" +
                           std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    (void)cyxwiz::loaders::All();  // the loaders install the compiler's dataset hooks
    if (!cyxwiz::NodeMetadataRegistry::Instance().IsInitialized()) cyxwiz::NodeMetadataRegistry::Instance().Initialize();
    auto& registry = cyxwiz::DataRegistry::Instance();
    try {
        cyxwiz::SetProjectCacheRoot(root / "project");
        const Entry entry = WriteClips(root / "tones"), noises = WriteNoises(root / "noises"), rooms = WriteRooms(root / "rooms");
        registry.RegisterAudioDataset(kDataset, entry);
        registry.RegisterAudioDataset(kNoises, noises);
        registry.RegisterAudioDataset(kRooms, rooms);
        TestDraws();
        TestRecordings(noises, rooms);
        TestSteps(entry, noises, rooms);
        TestAsBefore(entry, root);
        TestCompile(root);
        TestProperties();
        TestTrains(entry, root);
        for (const char* name : {kDataset, kNoises, kRooms}) registry.UnregisterAudioDataset(name);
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
