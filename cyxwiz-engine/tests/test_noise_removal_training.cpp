// A model that takes noise out of recordings, through the Engine's own path
// (TOFIX251 251.21d): WAV files loaded with No labels, the prepared set, the
// split, the batches' three parts, the graph, the two losses and the SI-SDR
// gain.
//
//   - The parts: `clean` is the recording at the draw's gain and nothing else,
//     `sound` that with the draw's noise, each clip with its own length, and the
//     features are the Spectrogram of `sound`, scaled by statistics of the
//     recordings unchanged. Validation and Test clips are changed too: the same
//     way in every epoch and whatever the run's seed; a Train clip anew each
//     epoch.
//   - Training: 16 voices of 0.25 s for 6 epochs of 4 steps. A PyTorch model of
//     these layers on such recordings gains 5.4 to 5.6 dB on the held-out clips
//     from there on; here at least 3. The gain the run reports is the one
//     counted by hand from the model's sounds, in validation and in Run Test.
//   - Stopped inside epoch 3 or after epoch 2 and resumed, it ends the same, bit
//     for bit on the CPU, the gains of every epoch with it.
//   - Whole recordings of several lengths train too.
//   - A checkpoint holds all that cleaning one recording needs, of another
//     length than the clips it learnt from; and the window Clean a Recording,
//     given the run's checkpoint, saves that very sound as a WAV file.
//   - The graph saved and read back compiles to the same run.
//   - What the Properties panel says of its nodes: the settings in their groups,
//     the notes under them and the "What it does" rows.
// Runs on the device CYXWIZ_TEST_ARRAYFIRE_BACKEND asks for, Strict.

#include "audio_graph_test_util.h"
#include "noise_removal_graph_test_util.h"

#include "../src/core/audio_augmentation.h"
#include "../src/core/audio_dataset_batcher.h"
#include "../src/core/audio_input_presentation.h"
#include "../src/core/audio_normalize.h"
#include "../src/core/async_task_manager.h"
#include "../src/core/clean_presentation.h"
#include "../src/core/clean_session.h"
#include "../src/core/compiled_node_presentation.h"
#include "../src/core/fitted_step.h"
#include "../src/core/graph_compiler_dataset_hooks.h"
#include "../src/core/graph_document.h"
#include "../src/core/loaded_model.h"
#include "../src/core/model_builder.h"
#include "../src/core/node_metadata_registry.h"
#include "../src/core/noise_removal.h"
#include "../src/core/project_cache_dir.h"
#include "../src/core/properties_presentation.h"
#include "../src/core/sound_gain.h"
#include "../src/core/test_executor.h"
#include "../src/core/training_checkpoint.h"
#include "../src/core/training_pass.h"
#include "../src/gui/graph_file.h"
#include "../src/gui/loaders/data_loader.h"

#include <cyxwiz/audio_dsp.h>
#include <cyxwiz/audio_processing.h>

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
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;
namespace audio = cyxwiz::audio;
namespace noisy = cyxwiz::test::noise_graph;
using cyxwiz::test::audio_graph::Entry;
using cyxwiz::test::audio_graph::Train;
using cyxwiz::test::audio_graph::Trained;
using noisy::NoiseRemoval;
using noisy::NoiseRemovalGraph;
using noisy::Params;
using noisy::With;

namespace {

int failures = 0;

void Check(bool condition, const std::string& message) {
    std::printf("  %s %s\n", condition ? "ok  " : "FAIL", message.c_str());
    std::fflush(stdout);
    if (!condition) ++failures;
}

const char* const kDataset = "recordings";
constexpr size_t kClips = 32, kTrain = 16;
constexpr size_t kShortClip = 2;  // this one is shorter than the clip length
constexpr int kEpochs = 6;

// Voice i: a fundamental of its own between 200 and 572 Hz with two overtones,
// swelling four times a second.
std::vector<float> Voice(size_t i, size_t samples) {
    const double hz = 200.0 + 12.0 * static_cast<double>(i * 7 % kClips);
    std::vector<float> out(samples);
    for (size_t s = 0; s < samples; ++s) {
        const double t = static_cast<double>(s) / noisy::kRate, turn = 6.283185307179586 * t;
        const double tones = 0.2 * std::sin(turn * hz) + 0.1 * std::sin(2 * turn * hz) + 0.05 * std::sin(3 * turn * hz);
        out[s] = static_cast<float>(tones * (0.6 + 0.4 * std::sin(4 * turn + static_cast<double>(i))));
    }
    return out;
}

size_t Samples(size_t i) { return i == kShortClip ? 1500 : noisy::kSamples; }

// The voices as one folder without classes, as recordings of clean speech come.
Entry WriteVoices(const fs::path& folder) {
    for (size_t i = 0; i < kClips; ++i) {
        const std::string number = std::to_string(i);
        cyxwiz::test::WriteAudio(folder / ("voice" + std::string(2 - number.size(), '0') + number + ".wav"),
                                 cyxwiz::test::kWav, noisy::kRate, Voice(i, Samples(i)));
    }
    Entry entry;
    entry.folder_path = folder;
    entry.labeled_subdirs = false;
    entry.target_sr = noisy::kRate;
    entry.max_duration = noisy::kSeconds;
    cyxwiz::LoadAudioManifest(entry);
    return entry;
}

double Apart(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return std::numeric_limits<double>::infinity();
    double most = 0.0;
    for (size_t i = 0; i < a.size(); ++i) most = std::max(most, std::fabs(static_cast<double>(a[i]) - b[i]));
    return most;
}

std::vector<float> Host(const af::array& a) {
    std::vector<float> out(static_cast<size_t>(a.elements()));
    if (!out.empty()) a.as(f32).host(out.data());
    return out;
}

// A part of a batch on the host: clip after clip.
struct Part {
    std::vector<float> values;
    std::vector<int32_t> own;
    std::vector<size_t> shape;

    std::vector<float> Clip(size_t c) const {
        const size_t each = shape.at(1) * shape.at(2);
        return {values.begin() + static_cast<long>(c * each), values.begin() + static_cast<long>((c + 1) * each)};
    }
};

Part Read(const cyxwiz::Batch& batch, const char* name) {
    const cyxwiz::BatchField* field = batch.FindField(name);
    if (!field || !field->HasLengths()) throw std::runtime_error(std::string("no part ") + name + " with lengths");
    Part out;
    const float* values = field->values.ReadData<float>();
    out.values.assign(values, values + field->values.NumElements());
    const int32_t* own = field->lengths.ReadData<int32_t>();
    out.own.assign(own, own + batch.size);
    out.shape = field->values.Shape();
    return out;
}

std::shared_ptr<cyxwiz::AudioDatasetBatcher> Batcher(const Entry& entry, cyxwiz::TrainingConfiguration config,
                                                     int run_seed = 7) {
    config.dataloader_seed = run_seed;
    std::shared_ptr<const cyxwiz::LabelPolicy> labels;
    auto batcher = cyxwiz::MakeAudioTrainingBatcher(entry, config, 4, cyxwiz::AudioTrainingSplit(config), &labels);
    (void)cyxwiz::ReadAugmentationRecordings(*batcher, config);
    batcher->PrepareFittedSteps({}, true);
    return batcher;
}

cyxwiz::Batch FirstOf(cyxwiz::AudioDatasetBatcher& batcher, cyxwiz::BatcherPhase phase, uint64_t epoch) {
    batcher.SetPhase(phase);
    batcher.BeginEpoch(epoch);
    return batcher.GetNextBatch();
}

// AudioEpochOrder's round for the run seed 7.
uint64_t RoundOf(uint64_t epoch) { return (static_cast<uint64_t>(7u ^ 0x9E3779B9u) << 32) | epoch; }

void TestParts(const Entry& entry) {
    std::cout << "the batch's parts\n";
    const auto config = noisy::Compile(NoiseRemovalGraph({{"gain_probability", "1"}}).g);
    Check(config.is_valid, "the graph compiles on recordings loaded with No labels: " + noisy::ErrorsOf(config));
    const auto& spec = config.audio_preprocessing.augmentation;
    auto batcher = Batcher(entry, config);

    const auto expect = [&](const cyxwiz::Batch& batch, uint64_t round, const std::string& name) {
        const Part heard = Read(batch, "sound"), clean = Read(batch, "clean"), features = Read(batch, "audio");
        const size_t clips = batch.size;
        Check(batch.data.Shape().empty() && batch.labels.Shape().empty() && batch.fields.size() == 3 &&
                  heard.shape == std::vector<size_t>{clips, noisy::kSamples, 1} && clean.shape == heard.shape &&
                  features.shape == std::vector<size_t>{clips, noisy::kFrames, noisy::kBins},
              name + ": three parts and no labels");
        std::vector<float> gains, snrs, scaled;
        std::vector<unsigned long long> keys;
        bool own = true;
        for (size_t c = 0; c < clips; ++c) {
            const auto row = static_cast<size_t>(batch.row_ids[c]);
            const auto draws = cyxwiz::DrawAudioWaveform(spec, round, batch.row_ids[c]);
            gains.push_back(draws.gain_db);
            snrs.push_back(draws.snr_db);
            keys.push_back(draws.noise_key);
            own = own && heard.own[c] == static_cast<int32_t>(Samples(row)) && clean.own[c] == heard.own[c];
            std::vector<float> voice = Voice(row, Samples(row));
            voice.resize(noisy::kSamples, 0.0f);
            const float gain = std::pow(10.0f, draws.gain_db / 20.0f);
            for (const float v : voice) scaled.push_back(v * gain);
        }
        Check(own, name + ": each clip with its own samples");
        // The files hold 16 bits a sample.
        Check(Apart(clean.values, scaled) < 1e-4, name + ": clean is the recording at the draw's gain, and nothing else (" +
                                                      std::to_string(Apart(clean.values, scaled)) + " apart)");
        const auto count = static_cast<dim_t>(clips);
        const auto samples = static_cast<dim_t>(noisy::kSamples);
        const af::array added = audio::AddNoise(af::array(samples, count, clean.values.data()),
                                                audio::CounterNormal(samples, af::array(count, keys.data())),
                                                af::array(count, snrs.data()), af::array(count, heard.own.data()));
        Check(Apart(heard.values, Host(added)) < 1e-6 && Apart(heard.values, clean.values) > 0.01,
              name + ": sound is clean with the draw's noise (" + std::to_string(Apart(heard.values, Host(added))) + " apart)");
        // What the model reads is the Spectrogram of that sound, each clip's
        // own samples alone, and 0 after its frames.
        const auto steps = batcher->PrepareFittedSteps({}, true);
        const cyxwiz::FittedStep* fitted = cyxwiz::FindFittedStep(steps, cyxwiz::kAudioBinStatistics);
        if (!fitted) {
            Check(false, name + ": Normalize kept its statistics");
            return;
        }
        audio::AudioFeatureSpec frames = config.audio_preprocessing.spec;
        frames.sample_rate = noisy::kRate;
        af::array mean, std_dev;
        cyxwiz::AudioBinValues(cyxwiz::AudioBinStatisticsOf(*fitted), mean, std_dev);
        std::vector<float> read;
        for (size_t c = 0; c < clips; ++c) {
            const std::vector<float> sound = heard.Clip(c);
            const std::vector<float> clip =
                Host(cyxwiz::NormalizeAudio(audio::Spectrogram(af::array(heard.own[c], sound.data()), frames), mean, std_dev));
            read.insert(read.end(), clip.begin(), clip.end());
            read.resize((c + 1) * noisy::kFrames * noisy::kBins, 0.0f);
        }
        Check(Apart(features.values, read) < 1e-3, name + ": the features are the Spectrogram of that sound, scaled (" +
                                                       std::to_string(Apart(features.values, read)) + " apart)");
    };
    const cyxwiz::Batch train = FirstOf(*batcher, cyxwiz::BatcherPhase::Train, 11);
    expect(train, RoundOf(11), "Train");
    const cyxwiz::Batch validation = FirstOf(*batcher, cyxwiz::BatcherPhase::Val, 11);
    expect(validation, cyxwiz::kHeldOutAugmentationRound, "Validation");
    const cyxwiz::Batch test = FirstOf(*batcher, cyxwiz::BatcherPhase::Test, 11);
    expect(test, cyxwiz::kHeldOutAugmentationRound, "Test");

    // The next epoch, and a run of another seed.
    const auto same = [](const cyxwiz::Batch& a, const cyxwiz::Batch& b) {
        return a.row_ids == b.row_ids && Read(a, "sound").values == Read(b, "sound").values &&
               Read(a, "audio").values == Read(b, "audio").values;
    };
    auto other = Batcher(entry, config, 8);
    Check(same(validation, FirstOf(*batcher, cyxwiz::BatcherPhase::Val, 12)) &&
              same(test, FirstOf(*batcher, cyxwiz::BatcherPhase::Test, 12)),
          "a Validation or Test clip sounds the same every epoch");
    Check(same(validation, FirstOf(*other, cyxwiz::BatcherPhase::Val, 11)) &&
              same(test, FirstOf(*other, cyxwiz::BatcherPhase::Test, 11)),
          "and in a run of another seed");
    const cyxwiz::Batch next = FirstOf(*batcher, cyxwiz::BatcherPhase::Train, 12);
    Check(train.row_ids == next.row_ids && !same(train, next), "a Train clip is drawn anew each epoch");

    // The statistics are of the recordings unchanged, whatever is added to them.
    const auto quiet = Batcher(entry, noisy::Compile(NoiseRemovalGraph({{"gain_probability", "0"},
                                                                       {"noise_probability", "0"}}).g));
    const auto loud_steps = batcher->PrepareFittedSteps({}, true), quiet_steps = quiet->PrepareFittedSteps({}, true);
    const auto* loud = cyxwiz::FindFittedStep(loud_steps, cyxwiz::kAudioBinStatistics);
    const auto* still = cyxwiz::FindFittedStep(quiet_steps, cyxwiz::kAudioBinStatistics);
    double apart = std::numeric_limits<double>::infinity();
    if (loud && still) {
        const auto a = cyxwiz::AudioBinStatisticsOf(*loud), b = cyxwiz::AudioBinStatisticsOf(*still);
        apart = a.mean.size() == b.mean.size() && a.frames == b.frames ? 0.0 : apart;
        for (size_t bin = 0; bin < std::min(a.mean.size(), b.mean.size()); ++bin)
            apart = std::max({apart, std::fabs(a.mean[bin] - b.mean[bin]), std::fabs(a.std[bin] - b.std[bin])});
    }
    Check(loud && loud->fitted_on == kTrain && apart < 1e-6,
          "Normalize's statistics are of the 16 Train recordings unchanged");

    // Applies to: Train leaves the held-out clips as recorded.
    const auto only_train = Batcher(entry, noisy::Compile(NoiseRemovalGraph({{"applies_to", "train"}}).g));
    const cyxwiz::Batch as_recorded = FirstOf(*only_train, cyxwiz::BatcherPhase::Val, 11);
    Check(Read(as_recorded, "sound").values == Read(as_recorded, "clean").values,
          "Applies to Train: a Validation clip is as recorded");
}

// 10 log10(|a s|^2 / |e - a s|^2) over a clip's own samples, in float64.
double SiSdr(const std::vector<float>& e, const std::vector<float>& s, int32_t own) {
    double es = 0.0, ss = 0.0;
    for (int32_t i = 0; i < own; ++i) {
        es += static_cast<double>(e[i]) * s[i];
        ss += static_cast<double>(s[i]) * s[i];
    }
    const double a = es / (ss + 1e-8);
    double kept = 0.0, rest = 0.0;
    for (int32_t i = 0; i < own; ++i) {
        kept += a * s[i] * a * s[i];
        rest += (e[i] - a * s[i]) * (e[i] - a * s[i]);
    }
    return 10.0 * std::log10((kept + 1e-8) / (rest + 1e-8));
}

// A model that reads the samples themselves, each clip scaled by a Normalize:
// the gain compares the sounds before that.
void TestWaveformGain(const Entry& entry) {
    std::cout << "the gain of a model that reads the samples\n";
    const auto gain_of = [&](const noisy::Params& augment, double& before) {
        const auto config = noisy::Compile(noisy::WaveformGraph(augment).g);
        Check(config.is_valid, "it compiles: " + noisy::ErrorsOf(config));
        auto batcher = Batcher(entry, config);
        const cyxwiz::Batch batch = FirstOf(*batcher, cyxwiz::BatcherPhase::Val, 1);
        const Part heard = Read(batch, "sound"), clean = Read(batch, "clean"), read = Read(batch, "audio");
        Check(Apart(read.values, heard.values) > 0.1, "the model reads the clips scaled");
        before = 0.0;
        for (size_t c = 0; c < batch.size; ++c)
            before += SiSdr(heard.Clip(c), clean.Clip(c), heard.own[c]) / static_cast<double>(batch.size);
        cyxwiz::SoundGain gain(config);
        gain.Add(batch.FindField("sound")->values, batch);
        return std::pair{gain.Value("test"), batch.size};
    };
    double before = 0.0;
    const auto [noise, clips] = gain_of({}, before);
    Check(noise.value && std::fabs(*noise.value) < 1e-4 && noise.Figure("before_db") &&
              std::fabs(noise.Figure("before_db")->value - before) < 1e-3 && noise.Count("clips") == clips,
          "before the model is the noisy sound's own SI-SDR (" +
              std::to_string(noise.Figure("before_db") ? noise.Figure("before_db")->value : 0.0) + " dB, by hand " +
              std::to_string(before) + "), and that sound given back gains nothing");
    const auto [none, all] = gain_of({{"noise_probability", "0.0001"}}, before);
    Check(!none.value && none.Count("clips") == 0 && none.Count("clips_left_out") == all,
          "clips the draw added nothing to are left out, scaled or not");
}

std::vector<float> CleanedBy(cyxwiz::IExecutableModel& model, const cyxwiz::TrainingConfiguration& config,
                             const cyxwiz::Batch& batch) {
    cyxwiz::TrainingStepInput step;
    step.batch = &batch;
    step.size = batch.size;
    const cyxwiz::Tensor made = cyxwiz::ForwardStep(model, config, step);
    const float* values = made.ReadData<float>();
    return {values, values + made.NumElements()};
}

// Before and after the model, by hand, over every batch of `phase`.
std::pair<double, double> ByHand(const Trained& trained, cyxwiz::AudioDatasetBatcher& batcher, cyxwiz::BatcherPhase phase) {
    trained.model->SetTraining(false);
    batcher.SetPhase(phase);
    batcher.Reset();
    double before = 0.0, after = 0.0;
    size_t clips = 0;
    for (size_t left = batcher.GetNumBatches(); left > 0; --left) {
        const cyxwiz::Batch batch = batcher.GetNextBatch();
        const Part heard = Read(batch, "sound"), clean = Read(batch, "clean");
        Part cleaned = clean;
        cleaned.values = CleanedBy(*trained.model, trained.run->config, batch);
        for (size_t c = 0; c < batch.size; ++c, ++clips) {
            before += SiSdr(heard.Clip(c), clean.Clip(c), clean.own[c]);
            after += SiSdr(cleaned.Clip(c), clean.Clip(c), clean.own[c]);
        }
    }
    return {before / static_cast<double>(clips), after / static_cast<double>(clips)};
}

double Figure(const cyxwiz::RunMeasureValue& value, const std::string& key) {
    for (const auto& figure : value.figures)
        if (figure.key == key) return figure.value;
    return std::numeric_limits<double>::quiet_NaN();
}

std::map<std::string, std::vector<float>> Weights(const Trained& trained) {
    std::map<std::string, std::vector<float>> out;
    if (trained.model)
        for (const auto& [name, tensor] : trained.model->GetParameters()) {
            const float* values = tensor.ReadData<float>();
            out[name].assign(values, values + tensor.NumElements());
        }
    return out;
}

bool Same(const std::vector<float>& resumed, const std::vector<float>& straight) {
    const bool exact = cyxwiz::test::TrainingTestDevice().name == "cpu";
    return resumed.size() == straight.size() &&
           std::equal(resumed.begin(), resumed.end(), straight.begin(), [exact](float a, float b) {
               return exact ? a == b : std::fabs(a - b) <= 1e-6 + 1e-5 * std::fabs(b);
           });
}

NoiseRemoval TrainedGraph() {
    NoiseRemoval n = NoiseRemovalGraph();
    n.g.Node(n.gru).parameters["hidden_size"] = "16";
    n.g.Node(n.loader).parameters["epochs"] = std::to_string(kEpochs);
    n.g.Node(n.loader).parameters["shuffle"] = "true";
    return n;
}

std::string GraphText(const NoiseRemoval& n) {
    cyxwiz::GraphDocument document;
    document.nodes = n.g.nodes;
    document.links = n.g.links;
    return ::gui::GraphFileText(document);
}

// The run, its checkpoints every 2 steps in `folder`.
Trained Straight(const Entry& entry, const NoiseRemoval& n, const fs::path& folder) {
    auto config = noisy::Compile(n.g);
    config.save_best_checkpoint = false;  // the last weights, not a restored best
    return Train(entry, config, folder, [&](cyxwiz::TrainingExecutor& executor) {
        cyxwiz::RunIdentity identity;
        identity.run_id = "noise-removal";
        identity.graph_json = GraphText(n);
        executor.SetRunFolder(folder);
        executor.EnableResumeCheckpoints(identity, 1000, 2);
    });
}

void TestTrains(const Entry& entry, const Trained& run) {
    std::cout << "training\n";
    const auto& m = run.metrics;
    Check(run.error.empty() && m.is_complete && m.loss_history.size() == kEpochs &&
              m.loss_history.back() < m.loss_history.front() - 2.0f,
          "the loss falls (" + (m.loss_history.empty() ? std::string("none") : std::to_string(m.loss_history.front()) + " to " +
                                                                                  std::to_string(m.loss_history.back())) +
              ") " + run.error);
    Check(m.measure && m.measure->key == cyxwiz::kSiSdrGainKey && m.measure_history.size() == kEpochs &&
              m.val_measure_history.size() == kEpochs && m.val_measure.value && *m.val_measure.value > 3.0,
          "it is judged by the SI-SDR gain, at least 3 dB on clips it never heard: " + m.val_measure.text);
    if (!run.model || !run.run || !m.val_measure.value) return;
    const float best = *std::max_element(m.val_measure_history.begin(), m.val_measure_history.end());
    Check(m.best_val_measure && *m.best_val_measure == best && m.best_measure_epoch >= 1 &&
              m.val_measure_history[static_cast<size_t>(m.best_measure_epoch - 1)] == best,
          "the best epoch is the one of the highest gain (" + std::to_string(m.best_measure_epoch) + ")");
    // The last epoch's validation saw the weights the run ended with.
    auto batcher = Batcher(entry, run.run->config);
    const auto [before, after] = ByHand(run, *batcher, cyxwiz::BatcherPhase::Val);
    Check(std::fabs(Figure(m.val_measure, "before_db") - before) < 1e-2 &&
              std::fabs(Figure(m.val_measure, "after_db") - after) < 1e-2 &&
              std::fabs(*m.val_measure.value - (after - before)) < 1e-2 && Figure(m.val_measure, "clips") == 8.0,
          "counted by hand: " + std::to_string(before) + " dB before the model, " + std::to_string(after) + " after");

    cyxwiz::TestExecutor tester(run.run->config, cyxwiz::AudioTrainingRecipe(entry).make_test);
    tester.SetModel(run.model);
    tester.SetTrainedRun(*run.run);
    tester.Test(4);
    const auto tested = tester.GetMetrics();
    const auto [test_before, test_after] = ByHand(run, *batcher, cyxwiz::BatcherPhase::Test);
    Check(tested.is_complete && tested.total_samples == 8 && std::isfinite(tested.test_loss) && tested.measure &&
              tested.measure->key == cyxwiz::kSiSdrGainKey && tested.test_measure.value &&
              std::fabs(*tested.test_measure.value - (test_after - test_before)) < 1e-2 &&
              std::fabs(Figure(tested.test_measure, "before_db") - test_before) < 1e-2,
          "Run Test on the 8 test clips: " + tested.test_measure.text + ", by hand " +
              std::to_string(test_after - test_before));
    Check(tested.rows_note == cyxwiz::kTestSoundsNotKept && tested.predictions.empty(),
          "and says that the cleaned clips are not kept: " + tested.rows_note);
}

void TestResume(const Entry& entry, const NoiseRemoval& n, const Trained& straight, const fs::path& work) {
    std::cout << "stopped and resumed\n";
    // The one at the end of epoch 2, and the first inside epoch 3.
    std::string inside, boundary;
    for (const auto& item : fs::directory_iterator(work / "straight")) {
        const std::string name = item.path().filename().string();
        if (name == cyxwiz::TrainingResumeCheckpointName(3, 0)) boundary = name;
        else if (name.rfind("resume-0003-", 0) == 0 && (inside.empty() || name < inside)) inside = name;
    }
    Check(!inside.empty() && !boundary.empty(), "the run kept a checkpoint inside epoch 3 and one after epoch 2");
    const auto weights = Weights(straight);
    auto config = noisy::Compile(n.g);
    config.save_best_checkpoint = false;
    for (const std::string& name : {inside, boundary}) {
        if (name.empty()) continue;
        const fs::path folder = work / ("from-" + name);
        fs::create_directories(folder);
        fs::copy(work / "straight" / name, folder / name, fs::copy_options::recursive);
        const Trained resumed = Train(entry, config, folder, [&](cyxwiz::TrainingExecutor& executor) {
            executor.SetResumeFrom(folder / name);
        });
        size_t differ = 0;
        const auto got = Weights(resumed);
        for (const auto& [parameter, values] : weights) {
            const auto found = got.find(parameter);
            differ += found == got.end() || !Same(found->second, values);
        }
        Check(resumed.error.empty() && resumed.metrics.resume_exact && !weights.empty() && differ == 0,
              "from " + name + " it ends with the straight run's weights (" + std::to_string(differ) + " of " +
                  std::to_string(weights.size()) + " differ) " + resumed.error + resumed.metrics.resume_not_exact_reason);
        Check(Same(resumed.metrics.measure_history, straight.metrics.measure_history) &&
                  Same(resumed.metrics.val_measure_history, straight.metrics.val_measure_history) &&
                  Same(resumed.metrics.loss_history, straight.metrics.loss_history),
              "and with its gains and losses, the clips of the epoch it stopped in counted once");
    }
}

// Cleaning one recording from a checkpoint, with no dataset loaded: the graph,
// the frames, Normalize's statistics and the weights are all in it.
void TestCleansOne(const fs::path& run_folder) {
    std::cout << "one recording through a checkpoint\n";
    std::string error = "the run kept none";
    const auto last = cyxwiz::FindRunCheckpoint(run_folder, cyxwiz::RunCheckpoint::LatestResume);
    const auto checkpoint = last ? cyxwiz::OpenChosenCheckpoint(*last, error) : std::nullopt;
    if (!checkpoint) throw std::runtime_error("the last checkpoint does not open: " + error);
    // The checkpoint says what clips the graph was compiled for.
    const auto& made = checkpoint->Preparation().audio;
    if (!made) throw std::runtime_error("it holds no record of the features");
    cyxwiz::GraphAudioClips clips;
    clips.sample_rate = made->spec.sample_rate;
    clips.samples = made->clip_samples;
    const cyxwiz::ClipsOfUnnamedDataset as_trained(clips);
    cyxwiz::TrainingConfiguration config;
    const bool compiled = cyxwiz::CompileStoredGraph(checkpoint->Identity().graph_json, config, error);
    Check(compiled && config.FieldNamed("sound") && config.FieldNamed("audio"),
          "its graph compiles without the recordings: " + error);
    if (!compiled) return;
    auto built = cyxwiz::BuildExecutableFromConfig(config, checkpoint->Preparation().label_policy.get());
    if (!built.ok() || !built.model) throw std::runtime_error("it does not build: " + built.error_message);
    Check(checkpoint->LoadModel(*built.model, error), "its weights load: " + error);
    built.model->SetTraining(false);

    // 0.4 s of a voice it never heard, under noise of its own.
    const auto& preparation = checkpoint->Preparation();
    const cyxwiz::FittedStep* fitted = cyxwiz::FindFittedStep(preparation.fitted_steps, cyxwiz::kAudioBinStatistics);
    if (!preparation.audio || !fitted) throw std::runtime_error("it holds no record of the features");
    constexpr dim_t kLong = 3200;
    const std::vector<float> clean = Voice(5, static_cast<size_t>(kLong));
    const unsigned long long key = 12345;
    const float snr = 2.0f;
    const auto own = static_cast<int32_t>(kLong);
    const af::array wave = audio::AddNoise(af::array(kLong, 1, clean.data()), audio::CounterNormal(kLong, af::array(1, &key)),
                                           af::array(1, &snr), af::array(1, &own));
    const auto& spec = preparation.audio->spec;
    af::array mean, std_dev;
    cyxwiz::AudioBinValues(cyxwiz::AudioBinStatisticsOf(*fitted), mean, std_dev);
    const af::array features = cyxwiz::NormalizeAudio(audio::Spectrogram(wave, spec), mean, std_dev);
    const auto frames = static_cast<int32_t>(features.dims(1));
    cyxwiz::Batch batch;
    batch.size = 1;
    batch.fields.push_back({"audio",
                            cyxwiz::Tensor::FromRowMajorFlatArray(af::flat(features),
                                                                  {1, static_cast<size_t>(frames), noisy::kBins}),
                            cyxwiz::Tensor({1}, &frames, cyxwiz::DataType::Int32)});
    batch.fields.push_back({"sound", cyxwiz::Tensor::FromRowMajorFlatArray(af::flat(wave), {1, static_cast<size_t>(kLong), 1}),
                            cyxwiz::Tensor({1}, &own, cyxwiz::DataType::Int32)});
    const std::vector<float> cleaned = CleanedBy(*built.model, config, batch);
    const double before = SiSdr(Host(wave), clean, own), after = SiSdr(cleaned, clean, own);
    Check(cleaned.size() == static_cast<size_t>(kLong) && after - before > 3.0,
          "a longer recording comes out as long as it went in and " + std::to_string(after - before) + " dB closer to its "
          "clean voice");

    // The same through the window's own path: files in, a file out.
    const fs::path files = run_folder / "window";
    constexpr int kFloatWav = SF_FORMAT_WAV | SF_FORMAT_FLOAT;
    cyxwiz::test::WriteAudio(files / "noisy.wav", kFloatWav, noisy::kRate, Host(wave));
    cyxwiz::test::WriteAudio(files / "clean.wav", kFloatWav, noisy::kRate, clean);
    cyxwiz::CleanSession session;
    const auto over = [&session] {
        while (session.Now().job != cyxwiz::CleanSession::Job::None)
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        return session.Now();
    };
    const std::string loading = session.Load(*last);
    const auto loaded = over();
    Check(loading.empty() && loaded.facts && loaded.facts->sample_rate == noisy::kRate && loaded.facts->any_length,
          "the window loads the run's checkpoint " + loading + loaded.load_error);
    const std::string cleaning = session.Clean(files / "noisy.wav", {0.0f, files / "clean.wav"});
    const auto done = over();
    Check(cleaning.empty() && done.result, "and cleans the recording " + cleaning + done.run_error);
    if (!done.result) return;
    Check(Apart(*done.result->after, cleaned) < 1e-5,
          "its sound is the one above (" + std::to_string(Apart(*done.result->after, cleaned)) + " apart)");
    const auto& with = done.result->comparison;
    Check(with && with->before_db && with->after_db && std::fabs(*with->before_db - before) < 1e-2 &&
              std::fabs(*with->after_db - after) < 1e-2,
          "with the same gain against the clean recording");
    const fs::path saved = files / cyxwiz::clean::SuggestedName(files / "noisy.wav");
    const auto written =
        cyxwiz::AudioProcessing::WriteAudioFile(saved, *done.result->after, done.result->recording->sample_rate);
    const auto read = cyxwiz::AudioProcessing::ReadAudio(saved);
    Check(written.valid && read.sample_rate == noisy::kRate && Apart(read.samples, cleaned) < 1e-4,
          "saved as " + saved.filename().string() + " it is that sound");
}

// Whole recordings: each clip with its own samples and frames through the GRU,
// the mask, both losses and the gain.
void TestWholeRecordings(const fs::path& work) {
    std::cout << "whole recordings\n";
    auto& registry = cyxwiz::DataRegistry::Instance();
    Entry entry;
    for (size_t i = 0; i < 16; ++i)
        cyxwiz::test::WriteAudio(work / "whole" / ("w" + std::to_string(10 + i) + ".wav"), cyxwiz::test::kWav, noisy::kRate,
                                 Voice(i, 1100 + 170 * (i % 5)));
    entry.folder_path = work / "whole";
    entry.labeled_subdirs = false;
    entry.target_sr = noisy::kRate;
    entry.clip_mode = cyxwiz::AudioClipMode::Whole;
    cyxwiz::LoadAudioManifest(entry);
    registry.RegisterAudioDataset("whole", entry);
    auto config = noisy::Compile(NoiseRemovalGraph({}, {}, "whole").g);
    Check(config.is_valid, "the graph compiles on them: " + noisy::ErrorsOf(config));
    config.epochs = 4;
    config.save_best_checkpoint = false;
    const Trained run = Train(entry, config, work / "whole_run");
    Check(run.error.empty() && run.metrics.is_complete && run.metrics.loss_history.back() < run.metrics.loss_history.front(),
          "and trains " + run.error);
    if (run.model && run.run && run.metrics.val_measure.value) {
        auto batcher = Batcher(entry, run.run->config);
        const auto [before, after] = ByHand(run, *batcher, cyxwiz::BatcherPhase::Val);
        Check(std::fabs(*run.metrics.val_measure.value - (after - before)) < 1e-2,
              "each clip counted over its own samples (" + run.metrics.val_measure.text + ", by hand " +
                  std::to_string(after - before) + ")");
    } else {
        Check(false, "it has a gain on its validation clips");
    }
    registry.UnregisterAudioDataset("whole");
}

// What a saved project holds of the graph gives the same run.
void TestSavedGraph() {
    std::cout << "the saved graph\n";
    NoiseRemoval n = NoiseRemovalGraph({{"snr_min_db", "-5"}});
    n.g.Node(n.stft).parameters["long_window_ms"] = "40";
    cyxwiz::GraphDocument read;
    std::string error;
    const bool parsed = cyxwiz::ParseGraphDocument(GraphText(n), read, error);
    Check(parsed && read.nodes.size() == n.g.nodes.size() && read.links.size() == n.g.links.size(),
          "it is read back whole " + error);
    for (const int id : {n.mask, n.si_sdr, n.stft, n.augment}) {
        const auto node = std::find_if(read.nodes.begin(), read.nodes.end(), [id](const auto& other) { return other.id == id; });
        Check(node != read.nodes.end() && node->type == n.g.Node(id).type && node->parameters == n.g.Node(id).parameters,
              "'" + n.g.Node(id).name + "' keeps its type and its settings");
    }
    const auto before = noisy::Compile(n.g);
    const auto after = cyxwiz::GraphCompiler{}.Compile(read.nodes, read.links, false);
    Check(after.is_valid && after.fields.size() == before.fields.size() && after.layers.size() == before.layers.size() &&
              after.losses.size() == 2 && after.losses[1].params == before.losses[1].params &&
              after.audio_preprocessing.augmentation.applies_to == cyxwiz::AudioAppliesTo::AllParts &&
              after.audio_preprocessing.augmentation.snr_min_db == -5.0f,
          "and compiles to the same run: " + noisy::ErrorsOf(after));
}

// A node's Properties as text: each group, and in it the rows' names and the
// notes in brackets, in the order they are drawn.
std::string Properties(const noisy::Graph& g, int id) {
    const auto& node = *std::find_if(g.nodes.begin(), g.nodes.end(), [id](const auto& n) { return n.id == id; });
    cyxwiz::properties_view::Inputs in;
    in.node = &node;
    in.metadata = cyxwiz::NodeMetadataRegistry::Instance().GetMetadata(node.type);
    in.nodes = &g.nodes;
    in.links = &g.links;
    std::string text;
    for (const auto& group : cyxwiz::properties_view::Build(in).groups) {
        text += group.name + ":";
        for (size_t row = 0; row <= group.rows.size(); ++row) {
            for (const auto& note : group.notes)
                if (note.before_row == row) text += " [" + note.text + "]";
            if (row < group.rows.size()) text += " " + group.rows[row].label + ";";
        }
        text += "\n";
    }
    return text;
}

std::string WhatItDoes(const noisy::Graph& g, int id, const cyxwiz::TrainingConfiguration* compiled = nullptr) {
    const auto& node = *std::find_if(g.nodes.begin(), g.nodes.end(), [id](const auto& n) { return n.id == id; });
    std::string text;
    for (const auto& row : cyxwiz::audio_input_view::WhatItDoes(node, compiled, &g.nodes, &g.links))
        text += row.label + ": " + row.value + "\n";
    return text;
}

void CheckText(const std::string& what, const std::string& text, const std::string& expected) {
    Check(text == expected, what + (text == expected ? "" : ":\n" + text + "expected:\n" + expected));
}

bool Has(const std::string& text, const std::string& words) { return text.find(words) != std::string::npos; }

void TestProperties() {
    std::cout << "Properties\n";
    NoiseRemoval n = NoiseRemovalGraph();
    const std::string spectrum_id = std::to_string(n.spectrogram);
    CheckText("Apply Mask, Magnitude", Properties(n.g, n.mask),
              "Mask: Kind; [One value for each frequency: 65 a frame. The last layer before it: 65 units and a Sigmoid.]\n");
    CheckText("what Apply Mask does", WhatItDoes(n.g, n.mask),
              "Computes: The Spectrogram of the Sound, times the mask, turned back into sound of the same length.\n"
              "Frames: N FFT 128, window 128, hop 32, from Spectrum #" + spectrum_id + ". Change them there.\n"
              "Runs on: The run's training device, in Train, Validation, Test and Clean a Recording.\n");
    CheckText("SI-SDR Loss", Properties(n.g, n.si_sdr), "Loss: Weight; Remove each clip's mean first;\n");
    CheckText("what SI-SDR Loss does", WhatItDoes(n.g, n.si_sdr),
              "Computes: How far the clean sound stands above everything else in the prediction, in dB, for each clip. "
              "Lower is better, so -12 means 12 dB.\n"
              "Level: It does not see how loud the prediction is. Add a Multi-Resolution STFT Loss with it, or the level "
              "can drift.\n"
              "Silence: A silent clean clip counts 0.\n");
    CheckText("Multi-Resolution STFT Loss at the recordings' rate", Properties(n.g, n.stft),
              "Loss: Weight; Shape of the spectrum; Log magnitude;\n"
              "Resolutions: [Short] Window (ms); Hop (ms); [Middle] Window (ms); Hop (ms); [Long] Window (ms); Hop (ms); "
              "[At 8000 Hz: FFT 128, 256 and 512. In milliseconds, so they fit any sample rate.]\n");

    const std::string both = Properties(n.g, n.augment), train_only = Properties(NoiseRemovalGraph({{"applies_to", "train"}}).g, n.augment);
    Check(Has(both, "Clips: Applies to; [A Validation or Test clip gets the same noise, room and level every time, so one "
                    "epoch can be compared with the next and one model with another.]\nGain:"),
          "Applies to on all three parts comes first, with what the held-out clips get: " + both);
    Check(Has(train_only, "Clips: Applies to; [Validation and Test clips stay as recorded. This is right for a model that only "
                          "has to understand noisy sound.]\n"),
          "and on Train that they stay as recorded: " + train_only);
    const auto compiled = noisy::Compile(n.g);
    const std::string changed = WhatItDoes(n.g, n.augment, &compiled);
    Check(Has(changed, "A Validation or Test clip has one draw for every epoch and run.") &&
              Has(changed, "Runs in: Train, Validation, Test and Run Test."),
          "what the Audio Augmentation does then: " + changed);
    cyxwiz::CompiledNodeInputs inputs;
    inputs.config = &compiled;
    inputs.state = cyxwiz::LiveCompileState::Compiled;
    std::string card;
    for (const auto& [label, value] : cyxwiz::BuildCompiledNodeCard(n.g.nodes, n.g.links, n.stft, inputs).details)
        card += label + ": " + value + "\n";
    CheckText("a loss's card after Compile", card,
              "Weight: 0.5 (the total is each loss times its weight)\n"
              "Reduction: mean over the clips, each over its own samples\n"
              "Target: The clean clips: what enters 'Noise'\n"
              "Prediction: 'Cleaned sound', [2000, 1] a sample\n");

    n.g.Node(n.mask).parameters[cyxwiz::kMaskKindParameter] = "complex";
    CheckText("Apply Mask, Complex", Properties(n.g, n.mask),
              "Mask: Kind; [Two values for each frequency: 130 a frame. It can also mend the phase, and needs a stronger "
              "model.]\n");
    noisy::Rewire(n.g, n.mask, 0, -1);
    CheckText("Apply Mask without a mask", Properties(n.g, n.mask),
              "Mask: Kind; [The mask is made from a Spectrogram: wire the Mask pin from the last layer after one.]\n");
    Check(Has(WhatItDoes(n.g, n.mask), "Frames: From the Spectrogram the mask was made from: none is wired yet."),
          "and what it does then");
}

}  // namespace

int main() {
    if (!cyxwiz::test::BeginTrainingOracleTest("test_noise_removal_training")) return 1;
    const fs::path work = fs::temp_directory_path() /
                          ("cyxwiz_noise_removal_" +
                           std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    (void)cyxwiz::loaders::All();  // the loaders install the compiler's dataset hooks
    if (!cyxwiz::NodeMetadataRegistry::Instance().IsInitialized()) cyxwiz::NodeMetadataRegistry::Instance().Initialize();
    auto& registry = cyxwiz::DataRegistry::Instance();
    try {
        cyxwiz::SetProjectCacheRoot(work / "project");
        const Entry entry = WriteVoices(work / "voices");
        registry.RegisterAudioDataset(kDataset, entry);
        TestParts(entry);
        TestWaveformGain(entry);
        const NoiseRemoval n = TrainedGraph();
        const Trained straight = Straight(entry, n, work / "straight");
        TestTrains(entry, straight);
        TestResume(entry, n, straight, work);
        TestSavedGraph();
        TestProperties();
        TestWholeRecordings(work);
        registry.UnregisterAudioDataset(kDataset);
        TestCleansOne(work / "straight");
    } catch (const std::exception& e) {
        Check(false, std::string("threw: ") + e.what());
    }
    const std::string device = cyxwiz::test::TrainingDeviceProblem();
    Check(device.empty(), "every run stayed on the test device " + device);
    cyxwiz::AsyncTaskManager::Instance().Shutdown();
    cyxwiz::SetProjectCacheRoot({});
    std::error_code ignored;
    fs::remove_all(work, ignored);
    std::printf("%s (%d failure%s)\n", failures == 0 ? "PASS" : "FAIL", failures, failures == 1 ? "" : "s");
    return failures == 0 ? 0 : 1;
}
