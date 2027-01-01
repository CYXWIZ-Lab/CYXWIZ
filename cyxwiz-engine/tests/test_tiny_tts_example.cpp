// The text to speech examples on examples/datasets/tiny_speech do what their
// README says, on the device CYXWIZ_TEST_ARRAYFIRE_BACKEND asks for (TOFIX251
// 251.20, 251.20b). Compiled twice: test_tiny_tts_example is
// examples/cyxgraph/speech/tiny_tts.cyxgraph and, with CYXWIZ_TINY_TTS_PITCH,
// test_tiny_tts_pitch_example is tiny_tts_pitch.cyxgraph, the same with the
// recordings' pitch.
//
//   - The corpus: 360 recordings under 3 MB; each row's durations add up to
//     its recording's Mel frames exactly; every character's sound is where the
//     durations column says and has the pitch its speaker gives it. This also
//     holds the measuring below to sounds whose pitch is known. (Once: in
//     test_tiny_tts_example.)
//   - The committed graph compiles on it with nothing to report.
//   - Against PyTorch (fixtures/<example>_pytorch.json, from
//     computation_truth/reference/generate_tiny_tts_fixtures.py): the
//     committed graph trained 20 steps from the same weights through the
//     Engine's own data path (WAV files, split, vocabulary, Mel, Normalize, the
//     pitch and each speaker's scale of it, shuffled batches over an epoch's
//     end), against the graph's PyTorch export fed by the same steps written in
//     Python: the running loss at every step, every parameter after step 1,
//     and all but 2% of them after steps 10 and 20.
//   - Trained as committed: the held-out losses of Run Test below the bounds;
//     the model speaks texts that are not in the corpus from its run's folder,
//     and each character has its own pitch, hiss or silence. With pitch, it
//     speaks them 4 semitones up too: other samples, every character as long.
//     How far the tones move is printed and not held: in this corpus the letter
//     fixes the tone, so the model has no reason to follow the pitch.
//
//   test_<example>_example                      the checks
//   test_<example>_example --write-export DIR   the graph's PyTorch export, for
//                                               the generator
//   test_<example>_example --seeds 1 2 3        trains with each seed and prints
//                                               the figures the bounds come from

#include "oracle/train_oracle_support.h"
#include "oracle/training_oracle_test.h"

#include "../src/core/audio_features.h"
#include "../src/core/audio_manifest.h"
#include "../src/core/code_export.h"
#include "../src/core/data_registry.h"
#include "../src/core/graph_compiler.h"
#include "../src/core/graph_document.h"
#include "../src/core/media_training_recipe.h"
#include "../src/core/paired_speech_text.h"
#include "../src/core/project_cache_dir.h"
#include "../src/core/sequence_length_readers.h"
#include "../src/core/speak_model.h"
#include "../src/core/test_executor.h"
#include "../src/core/training_executor.h"
#include "../src/core/weight_file.h"
#include "../src/gui/loaders/data_loader.h"

#include <nlohmann/json.hpp>

#include "../src/core/smoke_run_executor.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef CYXWIZ_SOURCE_ROOT
#error "CYXWIZ_SOURCE_ROOT must name the repository root"
#endif

namespace fs = std::filesystem;
using json = nlohmann::json;
using cyxwiz::test::Compare;
using cyxwiz::test::Difference;
using Entry = cyxwiz::DataRegistry::AudioDatasetEntry;

namespace {

int failures = 0;

void Check(bool condition, const std::string& message) {
    std::printf("  %s %s\n", condition ? "ok  " : "FAIL", message.c_str());
    std::fflush(stdout);
    if (!condition) ++failures;
}

#ifdef CYXWIZ_TINY_TTS_PITCH
constexpr bool kReadsPitch = true;
const std::string kExample = "tiny_tts_pitch";
#else
constexpr bool kReadsPitch = false;
const std::string kExample = "tiny_tts";
#endif
constexpr size_t kLosses = kReadsPitch ? 3 : 2;

const fs::path kRoot = CYXWIZ_SOURCE_ROOT;
const fs::path kGraph = kRoot / "examples" / "cyxgraph" / "speech" / (kExample + ".cyxgraph");
const fs::path kFixtures = kRoot / "cyxwiz-engine" / "tests" / "computation_truth" / "fixtures";
constexpr int kRate = 8000;
constexpr int kHop = 128;

// Run Test's bounds on the 36 held-out recordings (see the seeds in README.md
// beside the graph).
constexpr float kMelBound = 0.33f;
constexpr float kDurationsBound = kReadsPitch ? 0.006f : 0.004f;
constexpr float kPitchBound = 0.9f;  // one answer for every character gives 0.99
constexpr size_t kFramesRight = kReadsPitch ? 80 : 90;  // percent of the characters
constexpr size_t kFramesOff = kReadsPitch ? 1 : 0;      // characters off by more than one frame, at most

// --- What the corpus is made of (make_tiny_speech.py) --------------------

const std::map<char, double> kTones = {{'a', 400}, {'e', 480}, {'i', 576},  {'o', 691},
                                       {'u', 829}, {'l', 995}, {'m', 1194}, {'n', 1433}};
const std::map<char, std::pair<double, double>> kHisses = {{'s', {2800, 3700}}, {'f', {1700, 2500}}};
const std::map<char, int> kFrames = {{'a', 6}, {'e', 6}, {'i', 5}, {'o', 6}, {'u', 5}, {'l', 4},
                                     {'m', 4}, {'n', 4}, {'s', 5}, {'f', 4}, {' ', 3}};
const std::map<std::string, double> kPitch = {{"low", 0.8}, {"mid", 1.0}, {"high", 1.25}};  // the speed too

int FramesOf(char c, const std::string& speaker) {
    return static_cast<int>(kFrames.at(c) / kPitch.at(speaker) + 0.5);
}

// --- Measuring a sound ----------------------------------------------------

// The loudest frequency of a piece of sound, 200 Hz and up (a Hann window, a
// 2 Hz grid), and its root mean square.
struct Heard {
    double hz = 0.0, level = 0.0;
};

Heard Listen(const float* samples, size_t count) {
    constexpr double kPi = 3.14159265358979323846;
    Heard heard;
    double best = -1.0, squares = 0.0;
    std::vector<double> windowed(count);
    for (size_t i = 0; i < count; ++i) {
        squares += static_cast<double>(samples[i]) * samples[i];
        windowed[i] = samples[i] * (0.5 - 0.5 * std::cos(2.0 * kPi * (i + 0.5) / static_cast<double>(count)));
    }
    heard.level = count ? std::sqrt(squares / static_cast<double>(count)) : 0.0;
    for (double hz = 200.0; hz < 3990.0; hz += 2.0) {
        const double turn = 2.0 * std::cos(2.0 * kPi * hz / kRate);
        double s1 = 0.0, s2 = 0.0;  // Goertzel
        for (const double x : windowed) {
            const double s0 = x + turn * s1 - s2;
            s2 = s1;
            s1 = s0;
        }
        const double power = s1 * s1 + s2 * s2 - turn * s1 * s2;
        if (power > best) {
            best = power;
            heard.hz = hz;
        }
    }
    return heard;
}

// The speaker's tone nearest to a frequency (in ratio).
char NearestTone(double hz, double pitch) {
    char nearest = '?';
    double off = 1e9;
    for (const auto& [c, tone] : kTones)
        if (const double d = std::fabs(std::log(hz / (tone * pitch))); d < off) {
            off = d;
            nearest = c;
        }
    return nearest;
}

const double kHalfStep = std::log(1.2) / 2.0;  // 9.5% up, 8.7% down

struct Pitches {
    size_t right = 0, characters = 0;
    double worst_tone = 0.0;  // of the right ones, |heard / its pitch - 1|
    std::string wrong;        // "e as n (1434 Hz)"
};

// Each character of a sound against what the corpus makes of it: a tone within
// half a step of its own pitch (one step is 1.2 times), a hiss inside its
// band (200 Hz either side), a space at under a twentieth of the loudest
// character. The sound's first and last 64 samples of a character are left
// out: the Mel frames there hold two characters.
void Measure(const std::vector<float>& sound, const std::string& text, const std::vector<int32_t>& frames,
             const std::string& speaker, Pitches& out) {
    const double pitch = kPitch.at(speaker);
    std::vector<Heard> heard;
    double loudest = 0.0;
    size_t start = 0;
    for (size_t k = 0; k < text.size(); ++k) {
        const size_t end = start + static_cast<size_t>(frames[k]);
        const size_t from = start * kHop, to = std::min(end * kHop - kHop, sound.size());
        heard.push_back(to > from ? Listen(sound.data() + from, to - from) : Heard{});
        loudest = std::max(loudest, heard.back().level);
        start = end;
    }
    for (size_t k = 0; k < text.size(); ++k) {
        const char c = text[k];
        const Heard& h = heard[k];
        bool right = false;
        std::string as;
        if (c == ' ') {
            right = h.level < loudest / 20.0;
            as = "level " + std::to_string(h.level);
        } else if (const auto hiss = kHisses.find(c); hiss != kHisses.end()) {
            right = h.hz > hiss->second.first - 200.0 && h.hz < hiss->second.second + 200.0 && h.level > loudest / 20.0;
            as = std::to_string(static_cast<int>(h.hz)) + " Hz";
        } else {
            const double off = std::fabs(std::log(h.hz / (kTones.at(c) * pitch)));
            right = off < kHalfStep && h.level > loudest / 20.0;
            as = std::string(1, NearestTone(h.hz, pitch)) + " (" + std::to_string(static_cast<int>(h.hz)) + " Hz)";
            if (right) out.worst_tone = std::max(out.worst_tone, std::fabs(h.hz / (kTones.at(c) * pitch) - 1.0));
        }
        ++out.characters;
        if (right)
            ++out.right;
        else
            out.wrong += " '" + std::string(1, c) + "' of \"" + text + "\" (" + speaker + ") as " + as + ";";
    }
}

std::string Said(const Pitches& p) {
    char line[96];
    std::snprintf(line, sizeof(line), "%zu of %zu characters, tones within %.1f%%", p.right, p.characters,
                  100.0 * p.worst_tone);
    return line + (p.wrong.empty() ? std::string() : ", wrong:" + p.wrong);
}

// --- The graph and its set ------------------------------------------------

struct Example {
    cyxwiz::GraphDocument graph;
    std::string text;  // the file's
    Entry entry;
    std::string dataset;
};

std::string Parameter(const gui::MLNode& node, const std::string& key) {
    const auto it = node.parameters.find(key);
    return it == node.parameters.end() ? std::string() : it->second;
}

// The committed graph, and its Data Input's set loaded and registered as the
// Studio's loader does.
Example Open() {
    Example example;
    example.text = cyxwiz::test::ReadText(kGraph);
    std::string error;
    if (!cyxwiz::ParseGraphDocument(example.text, example.graph, error))
        throw std::runtime_error("the example does not load: " + error);
    for (auto& node : example.graph.nodes) {
        if (node.type != gui::NodeType::DataInput) continue;
        const fs::path file = Parameter(node, "file_path");
        Check(file.is_relative() && fs::exists(kRoot / file), "the Data Input names a file of the repository");
        Entry& entry = example.entry;
        entry.paired = true;
        entry.labeled_subdirs = false;
        entry.csv_path = kRoot / file;
        entry.folder_path = entry.csv_path.parent_path();
        entry.target_sr = std::stoi(Parameter(node, "sample_rate"));
        entry.clip_mode = cyxwiz::AudioClipMode::Whole;
        Check(cyxwiz::ReadAudioDurationsMode(Parameter(node, "audio_durations"), entry.durations_mode),
              "its durations are read from the file's column");
        example.dataset = Parameter(node, "dataset_name");
        node.parameters["data_loaded"] = "true";
        node.parameters["configured"] = "true";
    }
    cyxwiz::LoadAudioManifest(example.entry);
    cyxwiz::DataRegistry::Instance().RegisterAudioDataset(example.dataset, example.entry);
    return example;
}

struct Row {
    std::string file, text, speaker;
    std::vector<int32_t> durations;
};

std::vector<Row> ReadRows(const fs::path& csv) {
    std::vector<Row> rows;
    std::istringstream in(cyxwiz::test::ReadText(csv));
    std::string line;
    std::getline(in, line);  // the header
    while (std::getline(in, line)) {
        std::istringstream cells(line);
        Row row;
        std::string durations;
        std::getline(cells, row.file, ',');
        std::getline(cells, row.text, ',');
        std::getline(cells, row.speaker, ',');
        std::getline(cells, durations, ',');
        std::istringstream numbers(durations);
        for (int32_t n; numbers >> n;) row.durations.push_back(n);
        rows.push_back(std::move(row));
    }
    return rows;
}

// The 16-bit samples behind the 44-byte header Python's wave module writes.
std::vector<float> ReadWav(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    const std::string bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    std::vector<float> samples;
    for (size_t i = 44; i + 1 < bytes.size(); i += 2)
        samples.push_back(static_cast<int16_t>(static_cast<uint8_t>(bytes[i]) |
                                               static_cast<uint8_t>(bytes[i + 1]) << 8) / 32768.0f);
    return samples;
}

void TestCorpus(const Example& example) {
    std::cout << "the corpus\n";
    const fs::path folder = example.entry.folder_path;
    const std::vector<Row> rows = ReadRows(example.entry.csv_path);
    uintmax_t bytes = fs::file_size(example.entry.csv_path);
    cyxwiz::audio::AudioFeatureSpec mel;
    mel.sample_rate = kRate;
    mel.n_fft = 256;
    mel.hop_length = kHop;
    size_t exact = 0, as_made = 0;
    std::set<std::string> texts;
    std::map<std::string, size_t> by_speaker;
    Pitches pitches;
    for (const Row& row : rows) {
        bytes += fs::file_size(folder / row.file);
        const std::vector<float> sound = ReadWav(folder / row.file);
        int64_t sum = 0;
        bool made = row.durations.size() == row.text.size();
        for (size_t k = 0; k < row.durations.size(); ++k) {
            sum += row.durations[k];
            made = made && row.durations[k] == FramesOf(row.text[k], row.speaker);
        }
        exact += sum == cyxwiz::audio::FrameCount(mel, static_cast<int64_t>(sound.size()));
        as_made += made;
        texts.insert(row.text);
        ++by_speaker[row.speaker];
        if (made) Measure(sound, row.text, row.durations, row.speaker, pitches);
    }
    Check(rows.size() == 360 && example.entry.num_samples == 360 && texts.size() == 360 && by_speaker.size() == 3 &&
              by_speaker["low"] == 120 && by_speaker["mid"] == 120 && by_speaker["high"] == 120,
          "360 recordings, 120 of each of three speakers, no text twice, every one usable");
    Check(bytes < 3'000'000, "under 3 MB (" + std::to_string(bytes) + " bytes)");
    Check(exact == rows.size() && as_made == rows.size(),
          "every row's durations add up to its recording's Mel frames, with nothing left over (" +
              std::to_string(exact) + ")");
    Check(pitches.right == pitches.characters && pitches.worst_tone < 0.02,
          "every character's sound is where its durations say, at its pitch: " + Said(pitches));
}

// The compiled graph; every issue but an Info is a failure.
cyxwiz::TrainingConfiguration CompileExample(const Example& example) {
    const auto config = cyxwiz::GraphCompiler{}.Compile(example.graph.nodes, example.graph.links, false);
    std::string issues;
    for (const auto& issue : config.issues)
        if (issue.level != cyxwiz::IssueLevel::Info) issues += "[" + issue.node_name + "] " + issue.message + "; ";
    Check(config.is_valid && issues.empty() && config.losses.size() == kLosses,
          "the graph compiles, " + std::to_string(kLosses) + " losses, nothing to report " + issues);
    return config;
}

cyxwiz::GraphCodeExport ExportOf(const Example& example) {
    cyxwiz::CodeExportOptions options;
    options.timestamp = false;
    const auto config = cyxwiz::GraphCompiler{}.Compile(example.graph.nodes, example.graph.links, true,
                                                        cyxwiz::GraphCompiler::Purpose::ModelImport);
    options.output_activation_left_out_node_id = config.output_activation_left_out_node_id;
    cyxwiz::AddSequenceLengthsToExport(config, options);
    return cyxwiz::ExportGraphCode(example.graph.nodes, example.graph.links, cyxwiz::CodeFramework::PyTorch, options);
}

// --- Against PyTorch ------------------------------------------------------

// The most of a later step's parameters that may be out of tolerance. By then
// rounding alone makes a few values jump, others on each device: PyTorch from
// weights moved by 3e-6 has up to 0.5% of them out, at a learning rate 1% too
// large 42% or more.
constexpr double kJumps = 0.02;

// Trains `config` for the fixture's steps, held to it at each.
struct Trajectory {
    std::string problem;
    size_t steps = 0, values = 0;
    std::vector<int> held{};  // the steps whose parameters were compared
    Difference worst{};       // of the running losses and the parameters after step 1
    double jumped = 0.0;      // the largest share of a later step's parameters out of tolerance
};

// Where PyTorch itself moves a value by rounding alone (a ReLU input beside 0),
// `values` brought closer to `expected` by 1.5 times that move; the others as
// they are, so they keep the whole tolerance and no more.
std::vector<float> LessReach(std::vector<float> values, const std::vector<float>& expected,
                             const std::vector<float>& reach, double sensitive, double atol, double rtol) {
    for (size_t i = 0; i < values.size(); ++i) {
        if (reach[i] <= sensitive * (atol + rtol * std::abs(expected[i]))) continue;
        const double off = static_cast<double>(values[i]) - expected[i];
        values[i] = static_cast<float>(expected[i] + std::copysign(std::max(0.0, std::abs(off) - 1.5 * reach[i]), off));
    }
    return values;
}

Trajectory TrainBeside(const Example& example, const cyxwiz::TrainingConfiguration& config, const json& fixture,
                       bool print) {
    Trajectory out;
    const auto losses = fixture.at("running_losses").get<std::vector<float>>();
    const double atol = fixture.at("tolerance").at("atol"), rtol = fixture.at("tolerance").at("rtol");
    const double sensitive = fixture.at("nudged").at("sensitive");
    // Values no gradient reaches (an attention's key bias): only rounding
    // moves them, at most the learning rate a step on either side.
    const double noise_atol = 2.0 * static_cast<double>(config.learning_rate) * static_cast<double>(losses.size());
    cyxwiz::test::PinTrainingDevice();
    const auto recipe = cyxwiz::AudioTrainingRecipe(example.entry);
    if (!recipe) return {recipe.error};
    auto executor = recipe.make(config, config.batch_size, out.problem);
    if (!executor) return out;
    const auto in_engine_layout = [&](const std::string& file, cyxwiz::IExecutableModel& model) {
        cyxwiz::weight_file::WeightFile weights;
        std::string error;
        if (!cyxwiz::weight_file::Read(kFixtures / kExample / file, weights, error)) out.problem += error;
        const auto report =
            cyxwiz::weight_match::Match(weights, cyxwiz::WeightSlots(model, executor->GetModuleProvenance()));
        if (report.fresh > 0) out.problem += report.Summary();
        std::map<std::string, std::vector<float>> values;
        for (const auto& tensor : report.tensors) values[tensor.key] = tensor.values;
        return values;
    };
    std::map<std::string, std::vector<float>> noise;
    executor->Train(config.epochs, config.batch_size, [&](int, int, int, float loss, float) {
        if (out.steps >= losses.size()) return;
        const std::string at = "step " + std::to_string(out.steps + 1);
        Difference here, moved;
        size_t compared = 0;
        Compare({loss}, {losses[out.steps]}, atol, rtol, at + " running loss", here);
        ++out.steps;
        const std::string file = "step" + std::to_string(out.steps) + ".pth";
        if (cyxwiz::IExecutableModel* model = executor->GetExecutableModel();
            model && fs::exists(kFixtures / kExample / file)) {
            if (noise.empty()) noise = in_engine_layout("noise.pth", *model);
            const auto expected = in_engine_layout(file, *model);
            const auto reach = in_engine_layout("reach" + std::to_string(out.steps) + ".pth", *model);
            const auto parameters = model->GetParameters();
            if (expected.size() != parameters.size()) out.problem += at + ": not every parameter is in the fixture";
            for (const auto& [key, tensor] : parameters) {
                if (!expected.count(key)) continue;
                const float* data = tensor.ReadData<float>();
                Compare(LessReach(std::vector<float>(data, data + tensor.NumElements()), expected.at(key),
                                  reach.at(key), sensitive, atol, rtol),
                        expected.at(key), atol, rtol, at + " " + key, out.steps == 1 ? here : moved, &noise[key],
                        noise_atol);
                compared += tensor.NumElements();
            }
            out.values += compared;
            out.jumped = std::max(out.jumped, static_cast<double>(moved.over) / static_cast<double>(compared));
            out.held.push_back(static_cast<int>(out.steps));
        }
        if (print)
            std::printf("    %s: loss %.6f (torch %.6f), worst %.3f tolerances at %s%s\n", at.c_str(), loss,
                        losses[out.steps - 1], here.excess, here.where.c_str(),
                        moved.where.empty() ? ""
                                            : (", " + std::to_string(moved.over) + " parameters out, worst " +
                                               std::to_string(moved.excess) + " at " + moved.where)
                                                  .c_str());
        if (here.excess > out.worst.excess) out.worst = here;
    });
    const auto metrics = executor->GetMetrics();
    if (metrics.terminal_status != "completed") out.problem += metrics.terminal_status + ": " + metrics.terminal_reason;
    return out;
}

void TestAgainstPyTorch(const Example& example, const fs::path& work) {
    std::cout << "20 steps against PyTorch\n";
    std::ifstream in(kFixtures / (kExample + "_pytorch.json"));
    const json fixture = json::parse(in);
    const auto exported = ExportOf(example);
    const std::string committed = cyxwiz::test::ReadText(kFixtures / kExample / "export.py");
    Check(exported.code == committed && fixture.at("export_sha256") == cyxwiz::test::Sha256Text(committed),
          "the graph's PyTorch export is the one the fixture was made from (else: --write-export, then the generator)");
    Check(fixture.at("corpus_sha256") == cyxwiz::test::Sha256Text(cyxwiz::test::ReadText(example.entry.csv_path)),
          "and the corpus is the one it was made from");
    // The parameter nodes take the export's module names, so the weights find them.
    Example named = example;
    for (const auto& module : exported.modules)
        for (auto& node : named.graph.nodes)
            if (node.id == module.node_id) node.name = module.name;
    auto config = CompileExample(named);
    config.epochs = 2;  // 18 batches each: the 20 steps cross an epoch's end
    config.log_interval = 1;
    config.num_workers = 0;
    config.save_best_checkpoint = false;
    config.early_stopping_patience = 0;
    config.checkpoint_dir = (work / "checkpoints").string();
    config.initialize_from_weights_file = (kFixtures / kExample / "init.pth").string();
    const Trajectory run = TrainBeside(named, config, fixture, true);
    Check(run.problem.empty() && run.steps == 20 && run.held == std::vector<int>{1, 10, 20} && run.values > 100'000,
          "20 steps compared, and " + std::to_string(run.values) + " parameter values at steps 1, 10 and 20 " +
              run.problem);
    Check(run.worst.excess <= 1.0,
          "every loss and every parameter after step 1 within tolerance (worst " +
              std::to_string(run.worst.excess) + " tolerances, " + std::to_string(run.worst.abs) + " at " +
              run.worst.where + ")");
    Check(run.jumped <= kJumps, "after steps 10 and 20 at most " + std::to_string(100.0 * kJumps) +
                                    "% of the parameters are not (" + std::to_string(100.0 * run.jumped) + "%)");
    config.learning_rate *= 1.1f;
    const Trajectory miss = TrainBeside(named, config, fixture, false);
    Check(miss.jumped > 10.0 * kJumps, "a learning rate 1.1 times as large misses (" +
                                           std::to_string(100.0 * miss.jumped) + "% of the parameters out)");
}

// --- Trained and speaking ---------------------------------------------------

// None is in the corpus; together they hold every character. The first is the
// README's.
const std::vector<std::string> kUnheard = {"fen so mil", "la us no", "sul e fam", "ni ma sol", "ef lu on"};
// Unlike the corpus's texts, so measured by --seeds and not checked: over twice
// the longest (11 characters), and a run of vowels.
const std::string kLong = "sala fomi nule sufe lano mina";
const std::string kScale = "aeioulmn";

struct Trained {
    std::string problem;
    float first_validation = 0.0f;
    size_t epochs = 0;
    float mel = 0.0f, durations = 0.0f, pitch = 0.0f;  // Run Test's losses
    size_t tested = 0;
    Pitches pitches{}, slow{}, of_scale{}, of_long{};  // slow: at half the speed
    size_t slow_right = 0;                             // characters lasting twice as long there, give or take a frame
    size_t frames_right = 0, frames_off_by_more = 0;  // characters whose spoken frames are the corpus's
    // Spoken 4 semitones up: texts whose sound changed and whose characters last
    // as long, and how far each tone moved, in semitones.
    size_t moved_texts = 0, as_long = 0;
    std::vector<double> moved{};
    double seconds = 0.0;
};

// How far each tone of `text` lies above itself in another sound of it.
void Moved(const cyxwiz::SpokenAudio& from, const cyxwiz::SpokenAudio& to, const std::string& text,
           std::vector<double>& semitones) {
    if (from.frames_per_character != to.frames_per_character) return;
    const size_t samples = std::min(from.samples.size(), to.samples.size());
    size_t start = 0;
    for (size_t k = 0; k < text.size(); ++k) {
        const size_t end = start + static_cast<size_t>(from.frames_per_character[k]);
        const size_t first = start * kHop, last = std::min(end * kHop - kHop, samples);
        start = end;
        if (!kTones.count(text[k]) || last <= first) continue;
        semitones.push_back(12.0 * std::log2(Listen(to.samples.data() + first, last - first).hz /
                                             Listen(from.samples.data() + first, last - first).hz));
    }
    std::sort(semitones.begin(), semitones.end());
}

// The committed graph trained as it is (with `seed`, when 0 or above, in place
// of its seeds), tested, and heard from its run's folder.
Trained TrainAndSpeak(const Example& example, cyxwiz::TrainingConfiguration config, const fs::path& run, int seed) {
    Trained out;
    if (seed >= 0) config.model_seed = config.dataloader_seed = seed;
    config.checkpoint_dir = (run / "checkpoints").string();
    cyxwiz::test::PinTrainingDevice();
    const auto recipe = cyxwiz::AudioTrainingRecipe(example.entry);
    if (!recipe) return {recipe.error};
    const auto start = std::chrono::steady_clock::now();
    auto executor = recipe.make(config, config.batch_size, out.problem);
    if (!executor) return out;
    executor->SetRunFolder(run);
    cyxwiz::RunIdentity identity;
    identity.run_id = kExample;
    identity.graph_json = example.text;
    executor->EnableResumeCheckpoints(identity);
    executor->Train(config.epochs, config.batch_size);
    out.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    const auto metrics = executor->GetMetrics();
    // Some seeds of the pitch graph stop early: its best epoch is what is tested and heard.
    if ((metrics.terminal_status != "completed" && metrics.terminal_status != "early_stopped") ||
        metrics.val_loss_history.empty())
        return {metrics.terminal_status + ": " + metrics.terminal_reason};
    out.first_validation = metrics.val_loss_history.front();
    out.epochs = metrics.val_loss_history.size();

    cyxwiz::TestExecutor tester(config, recipe.make_test);
    tester.SetTrainedRun(cyxwiz::TrainedRun{executor->GetConfig(), executor->GetLabelPolicy()});
    tester.SetModel(std::shared_ptr<cyxwiz::IExecutableModel>(executor->ReleaseModel()));
    tester.Test(config.batch_size);
    const auto tested = tester.GetMetrics();
    out.tested = static_cast<size_t>(tested.total_samples);
    if (tested.loss_parts.size() != kLosses) return {"Run Test gives " + std::to_string(tested.loss_parts.size()) + " losses"};
    for (const auto& part : tested.loss_parts)
        (part.weight == 1.0f                      ? out.mel
         : part.label.rfind("Pitch loss", 0) == 0 ? out.pitch
                                                  : out.durations) = part.loss;

    const auto model = cyxwiz::SpeakModel::Load(run);
    if (model->About().predicts_pitch != kReadsPitch) return {"Speak does not see whether the model predicts a pitch"};
    for (const auto& [speaker, pitch] : kPitch) {
        for (const auto& [text, heard] : {std::pair{&kScale, &out.of_scale}, std::pair{&kLong, &out.of_long}}) {
            const auto spoken = model->Speak(*text, speaker, model->About().start);
            Measure(spoken.samples, *text, spoken.frames_per_character, speaker, *heard);
        }
        for (const std::string& text : kUnheard) {
            const auto spoken = model->Speak(text, speaker, model->About().start);
            if (spoken.frames_per_character.size() != text.size()) return {"Speak gives no frames per character"};
            if (spoken.sample_rate != kRate) return {"spoken at " + std::to_string(spoken.sample_rate) + " Hz"};
            for (size_t k = 0; k < text.size(); ++k) {
                const int off = std::abs(spoken.frames_per_character[k] - FramesOf(text[k], speaker));
                out.frames_right += off == 0;
                out.frames_off_by_more += off > 1;
            }
            Measure(spoken.samples, text, spoken.frames_per_character, speaker, out.pitches);
            auto half = model->About().start;
            half.speed = 0.5f;
            const auto drawn = model->Speak(text, speaker, half);
            Measure(drawn.samples, text, drawn.frames_per_character, speaker, out.slow);
            for (size_t k = 0; k < text.size(); ++k)
                out.slow_right += std::abs(drawn.frames_per_character[k] - 2 * spoken.frames_per_character[k]) <= 1;
            if (!kReadsPitch) continue;
            auto higher = model->About().start;
            higher.pitch_semitones = 4.0f;
            const auto raised = model->Speak(text, speaker, higher);
            out.moved_texts += raised.samples != spoken.samples;
            out.as_long += raised.frames_per_character == spoken.frames_per_character;
            Moved(spoken, raised, text, out.moved);
        }
    }
    return out;
}

void Print(const Trained& t, int seed) {
    std::printf("    seed %d, %zu epochs: held-out Mel L1 %.4f, durations %.5f; first validation %.4f; spoken: %s; frames right "
                "%zu of %zu, off by more than one %zu; at half speed: %s, lasting twice as long %zu; the scale: %s; "
                "the long text: %s; %.0f s %s\n",
                seed, t.epochs, t.mel, t.durations, t.first_validation, Said(t.pitches).c_str(), t.frames_right,
                t.pitches.characters, t.frames_off_by_more, Said(t.slow).c_str(), t.slow_right,
                Said(t.of_scale).c_str(), Said(t.of_long).c_str(), t.seconds, t.problem.c_str());
    if (!t.moved.empty())
        std::printf("      held-out pitch %.4f; 4 semitones up, the %zu tones move by %.2f to %.2f semitones, half of them "
                    "by at most %.2f\n",
                    t.pitch, t.moved.size(), t.moved.front(), t.moved.back(), t.moved[t.moved.size() / 2]);
    std::fflush(stdout);
}

void TestTrainedAndSpeaking(const Example& example, const fs::path& run) {
    std::cout << "trained as committed, then speaking\n";
    std::set<std::string> corpus;
    for (const Row& row : ReadRows(example.entry.csv_path)) corpus.insert(row.text);
    Check(std::none_of(kUnheard.begin(), kUnheard.end(), [&](const auto& text) { return corpus.count(text) > 0; }),
          "the texts to speak are not in the corpus");
    const auto config = CompileExample(example);
    const Trained t = TrainAndSpeak(example, config, run, -1);
    Print(t, config.model_seed);
    Check(t.problem.empty() && t.tested == 36, "it trains, and Run Test reads its 36 test recordings " + t.problem);
    if (!t.problem.empty()) return;
    Check(t.mel < kMelBound && t.first_validation > kMelBound,
          "the held-out Mel loss " + std::to_string(t.mel) + " is under " + std::to_string(kMelBound) +
              ", which one epoch is not (" + std::to_string(t.first_validation) + ")");
    Check(t.durations < kDurationsBound, "the held-out durations loss " + std::to_string(t.durations) + " is under " +
                                             std::to_string(kDurationsBound));
    if (kReadsPitch) {
        const size_t texts = kUnheard.size() * kPitch.size();
        Check(t.pitch > 0.0f && t.pitch < kPitchBound,
              "the held-out pitch loss " + std::to_string(t.pitch) + " is under " + std::to_string(kPitchBound));
        Check(t.moved_texts == texts && t.as_long == texts,
              "4 semitones up each of the " + std::to_string(texts) + " texts is another sound (" +
                  std::to_string(t.moved_texts) + "), every character as long (" + std::to_string(t.as_long) + ")");
    }
    Check(t.frames_off_by_more <= kFramesOff && t.frames_right * 100 >= t.pitches.characters * kFramesRight,
          "characters last as long as the corpus's: " + std::to_string(t.frames_right) + " of " +
              std::to_string(t.pitches.characters) + " to the frame, " +
              std::to_string(t.frames_off_by_more) + " off by more than one (at most " + std::to_string(kFramesOff) + ")");
    Check(t.pitches.right == t.pitches.characters, "every character spoken has its own sound: " + Said(t.pitches));
    Check(t.slow.right == t.slow.characters && t.slow_right == t.slow.characters,
          "at half the speed each lasts twice as long (" + std::to_string(t.slow_right) + "), at the same pitch: " +
              Said(t.slow));
}

}  // namespace

int main(int argc, char** argv) {
    const std::vector<std::string> arguments(argv + 1, argv + argc);
    if (!cyxwiz::test::BeginTrainingOracleTest(("test_" + kExample + "_example").c_str())) return 1;
    const auto start = std::chrono::steady_clock::now();
    const fs::path work =
        fs::temp_directory_path() / ("cyxwiz_" + kExample + "_" + std::to_string(start.time_since_epoch().count()));
    fs::create_directories(work);
    cyxwiz::SetProjectCacheRoot(work / "project");
    (void)cyxwiz::loaders::All();  // the loaders install the compiler's dataset hooks
    try {
        const Example example = Open();
        if (arguments.size() == 1 && arguments.front() == "--smoke") {
            auto config = CompileExample(example);
            config.dataset_name = config.dataset_roles.train.dataset_name = example.dataset;
            const auto result = cyxwiz::SmokeRunExecutor{}.Run(
                config, example.graph.nodes, example.graph.links, "paired-speech", 1);
            Check(result.success && result.batches_seen == 1, "speech Smoke Run: " + result.summary);
            const auto& recipe = result.traces.at(0).payload.at("recipe");
            Check(recipe.at("kind") == "Paired inputs" && recipe.at("fields").size() >= 3 &&
                  result.traces.at(1).payload.at("objectives").size() == kLosses, "all speech fields and heads");
            std::cout << "Paired Smoke passed: " << result.summary << "\n";
            return 0;
        }
        if (arguments.size() == 2 && arguments[0] == "--write-export") {
            fs::create_directories(arguments[1]);
            const auto exported = ExportOf(example);
            json modules;  // the export's module -> its node
            for (const auto& module : exported.modules)
                for (const auto& node : example.graph.nodes)
                    if (node.id == module.node_id) modules[module.name] = node.name;
            std::ofstream(fs::path(arguments[1]) / "export.py", std::ios::binary) << exported.code;
            std::ofstream(fs::path(arguments[1]) / "modules.json", std::ios::binary) << modules.dump(1) << "\n";
        } else if (!arguments.empty() && arguments[0] == "--seeds") {
            const auto config = CompileExample(example);
            for (size_t i = 1; i < arguments.size(); ++i)
                Print(TrainAndSpeak(example, config, work / arguments[i], std::stoi(arguments[i])),
                      std::stoi(arguments[i]));
        } else {
            if constexpr (!kReadsPitch) TestCorpus(example);
            TestAgainstPyTorch(example, work / "beside_torch");
            TestTrainedAndSpeaking(example, work / "run");
            const std::string device = cyxwiz::test::TrainingDeviceProblem();
            Check(device.empty(), "every run stayed on the test device " + device);
        }
    } catch (const std::exception& e) {
        Check(false, std::string("threw: ") + e.what());
    }
    cyxwiz::SetProjectCacheRoot({});
    std::error_code ec;
    fs::remove_all(work, ec);
    std::cout << (failures ? "FAILED: " + std::to_string(failures) + " checks\n" : std::string("all checks passed\n"));
    return failures ? 1 : 0;
}
