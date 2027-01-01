// A voice model whose feed-forward parts hold Conv1D, against PyTorch (TOFIX251
// 251.20a): VoiceGraph of paired_speech_graph_test_util.h (Transformer Encoder,
// Conv1D 'same' pairs with a residual Add and Layer Norm on the characters and
// on the frames, the aligner, its prior loss, a Conv1D duration head, the Mel
// loss), compiled and built as the Engine does.
//
// fixtures/speech_conv_pytorch.json (generate_speech_conv_fixtures.py): torch
// runs each recording alone, so its side holds no padding; the Engine runs the
// padded batch, with rows shorter than the kernels. Compared over 10 steps: each
// loss and the aligner's durations at every step, every gradient of the first,
// every parameter after steps 1, 5 and 10; then the trained model speaks from a
// checkpoint, a batch of one by its predicted durations: each character's frames
// and the Mel. A learning rate 1.1 times as large must miss.
//
// fixtures/speech_pitch_pytorch.json (generate_speech_pitch_fixtures.py): the
// same model with the recordings' pitch (AddPitch, TOFIX251 251.20b), 20 steps:
// also each character's average, which is the pitch loss's target, at every
// step. Frames marked unvoiced hold 40, so an average that counts them misses.
// The trained model then speaks with the pitch its own head predicts, as it is
// and moved by 4, -7 and 12 semitones, each in its speaker's own scale: a shift
// by another std, or one the Conv1D does not read, misses.
//
// Also, for both: what the padding holds (real characters, large frames, loud
// voiced pitch) changes nothing in a step.

#include "oracle/training_oracle_test.h"
#include "paired_speech_graph_test_util.h"
#include "speak_checkpoint_test_util.h"

#include "../src/core/audio_manifest.h"
#include "../src/core/dataset_batcher.h"
#include "../src/core/graph_compiler_dataset_hooks.h"
#include "../src/core/model_builder.h"
#include "../src/core/paired_speech_text.h"
#include "../src/core/pitch_statistics.h"
#include "../src/core/speak_model.h"
#include "../src/core/training_pass.h"

#include <cyxwiz/optimizers/sgd.h>
#include <cyxwiz/sequential.h>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef CYXWIZ_SOURCE_ROOT
#error "CYXWIZ_SOURCE_ROOT must name the repository root"
#endif

namespace fs = std::filesystem;
using json = nlohmann::json;
using namespace cyxwiz::test::paired_graph;

namespace {

int failures = 0;

void Check(bool condition, const std::string& message) {
    std::printf("  %s %s\n", condition ? "ok  " : "FAIL", message.c_str());
    std::fflush(stdout);
    if (!condition) ++failures;
}

// The Mel a model speaks against PyTorch's, relative to its largest value.
constexpr double kMelTolerance = 1e-5;

// A loaded paired set for the compile: three speakers, and texts of the
// fixture's characters.
void Install() {
    auto manifest = std::make_shared<cyxwiz::AudioManifest>();
    manifest->paired = true;
    manifest->fingerprint = "speech conv training";
    manifest->columns = {"file", "text", "speaker", "durations"};
    const char* const texts[8] = {"the cat sat", "a cold day", "we lost it", "hello there",
                                  "red coast",   "shy bear",   "old tree",   "toy boat"};
    for (size_t i = 0; i < 8; ++i) {
        cyxwiz::AudioManifestRow row;
        row.path = "clip" + std::to_string(i) + ".wav";
        row.sample_rate = 8000;
        row.channels = 1;
        row.frames = 5000;
        row.rms = 0.1;
        row.text = texts[i];
        row.speaker = std::vector<std::string>{"ann", "bob", "cid"}[i % 3];
        row.line = i + 2;
        manifest->rows.push_back(row);
    }
    cyxwiz::GraphCompilerDatasetHooks hooks;
    hooks.is_dataset_registered = [](const std::string&) { return true; };
    hooks.labels_from_structure = [](const std::string& category) -> std::optional<bool> {
        return category == "paired_speech";
    };
    hooks.preprocessing_domain = [](const std::string& category) -> std::optional<cyxwiz::PreprocessingDomain> {
        if (category == "paired_speech") return cyxwiz::PreprocessingDomain::Audio;
        return std::nullopt;
    };
    cyxwiz::SetGraphCompilerDatasetHooks(hooks);
    cyxwiz::GraphDatasetCatalog catalog;
    catalog.is_kind = [](const std::string&, cyxwiz::GraphDatasetKind kind) {
        return kind == cyxwiz::GraphDatasetKind::Audio;
    };
    std::shared_ptr<const cyxwiz::AudioManifest> shared = manifest;
    catalog.audio_clips = [shared](const std::string&) -> std::optional<cyxwiz::GraphAudioClips> {
        return cyxwiz::GraphAudioClips{8000, 5000, cyxwiz::AudioClipMode::Whole, 5000, shared};
    };
    cyxwiz::SetGraphDatasetCatalog(catalog);
}

// The fixture's rows as a recordings batcher gives them, padded to the longest;
// what follows a row's own characters and frames is `pad_id` and `pad_frame`.
cyxwiz::Batch BatchOf(const json& rows, int64_t pad_id = cyxwiz::kSpeechTextPadId, float pad_frame = 0.0f) {
    const size_t n = rows.size(), bins = rows.at(0).at("audio").at("shape").at(1).get<size_t>();
    size_t width = 0, frames = 0;
    for (const json& row : rows) {
        width = std::max(width, row.at("text").size());
        frames = std::max(frames, row.at("audio").at("shape").at(0).get<size_t>());
    }
    std::vector<int64_t> text(n * width, pad_id), speaker(n);
    std::vector<float> audio(n * frames * bins, pad_frame);
    const bool pitched = rows.at(0).contains("pitch");
    std::vector<float> pitch(n * frames, pad_frame), voiced(n * frames, pad_frame == 0.0f ? 0.0f : 1.0f);
    std::vector<int32_t> text_lengths(n), audio_lengths(n);
    for (size_t b = 0; b < n; ++b) {
        const auto ids = rows[b].at("text").get<std::vector<int64_t>>();
        const auto values = rows[b].at("audio").at("values").get<std::vector<float>>();
        std::copy(ids.begin(), ids.end(), text.begin() + static_cast<std::ptrdiff_t>(b * width));
        std::copy(values.begin(), values.end(), audio.begin() + static_cast<std::ptrdiff_t>(b * frames * bins));
        if (pitched)
            for (const auto& [name, into] : {std::pair{"pitch", &pitch}, std::pair{"voiced", &voiced}}) {
                const auto own = rows[b].at(name).get<std::vector<float>>();
                std::copy(own.begin(), own.end(), into->begin() + static_cast<std::ptrdiff_t>(b * frames));
            }
        speaker[b] = rows[b].at("speaker").get<int64_t>();
        text_lengths[b] = static_cast<int32_t>(ids.size());
        audio_lengths[b] = static_cast<int32_t>(values.size() / bins);
    }
    const auto lengths = [n](const std::vector<int32_t>& v) { return cyxwiz::Tensor({n}, v.data(), cyxwiz::DataType::Int32); };
    cyxwiz::Batch batch;
    batch.fields.push_back({cyxwiz::kSpeechTextField, cyxwiz::Tensor({n, width}, text.data(), cyxwiz::DataType::Int64),
                            lengths(text_lengths)});
    batch.fields.push_back({cyxwiz::kSpeechSpeakerField, cyxwiz::Tensor({n}, speaker.data(), cyxwiz::DataType::Int64),
                            cyxwiz::Tensor()});
    batch.fields.push_back({cyxwiz::kSpeechAudioField, cyxwiz::Tensor({n, frames, bins}, audio.data()),
                            lengths(audio_lengths)});
    if (pitched) {
        batch.fields.push_back({cyxwiz::kSpeechPitchField, cyxwiz::Tensor({n, frames, 1}, pitch.data()), lengths(audio_lengths)});
        batch.fields.push_back({cyxwiz::kSpeechVoicedField, cyxwiz::Tensor({n, frames, 1}, voiced.data()), lengths(audio_lengths)});
    }
    batch.size = n;
    return batch;
}

// `steps` batches, the fixture's in turn.
class InTurn final : public cyxwiz::IBatcher {
public:
    InTurn(std::vector<cyxwiz::Batch> batches, size_t steps) : batches_(std::move(batches)), steps_(steps) {}
    cyxwiz::Batch GetNextBatch() override {
        if (next_ >= steps_) return cyxwiz::Batch{};
        cyxwiz::Batch batch = batches_[next_ % batches_.size()];
        batch.last = ++next_ >= steps_;
        return batch;
    }
    void Reset() override { next_ = 0; }
    bool IsEpochComplete() const override { return next_ >= steps_; }
    size_t GetNumBatches() const override { return steps_; }
    size_t GetNumSamples() const override { return steps_ * batches_.front().size; }
    void SetPhase(cyxwiz::BatcherPhase) override { next_ = 0; }
    bool HasPhase(cyxwiz::BatcherPhase phase) const override { return phase == cyxwiz::BatcherPhase::Train; }
    void SetRoleTransform(const cyxwiz::RoleTransform&) override {}
    void SetFlatten(bool) override {}

private:
    std::vector<cyxwiz::Batch> batches_;
    size_t steps_ = 0, next_ = 0;
};

std::vector<float> Host(const cyxwiz::Tensor& tensor) {
    const float* data = tensor.ReadData<float>();
    return std::vector<float>(data, data + tensor.NumElements());
}

std::vector<int32_t> Ints(const cyxwiz::Tensor& tensor) {
    const int32_t* data = tensor.ReadData<int32_t>();
    return std::vector<int32_t>(data, data + tensor.NumElements());
}

size_t LossIndex(const cyxwiz::TrainingConfiguration& config, int node_id) {
    for (size_t i = 0; i < config.losses.size(); ++i)
        if (config.losses[i].node_id == node_id) return i;
    throw std::runtime_error("a loss of the graph is not in the run");
}

// "layer3.weight" as the fixture names it: "Text embedding/weight".
std::string FixtureName(const cyxwiz::TrainingConfiguration& config, const std::string& name) {
    const size_t dot = name.find('.');
    return config.layers.at(std::stoul(name.substr(5, dot - 5))).name + "/" + name.substr(dot + 1);
}

// The voice graph with one row a character for the reference's 19 tokens.
Aligner ReferenceVoiceGraph() {
    Aligner a = VoiceGraph();
    a.g.Node(a.embedding).parameters["num_embeddings"] = "19";
    return a;
}

struct Voice {
    Aligner graph = ReferenceVoiceGraph();
    cyxwiz::TrainingConfiguration config;
    std::vector<size_t> losses;  // Mel, prior, duration (and pitch): indices in config.losses

    explicit Voice(bool pitched) {
        const int pitch_loss = pitched ? AddPitch(graph.g, graph.decoder).loss : -1;
        config = Compile(graph.g);
        if (config.HasErrors()) throw std::runtime_error("the voice graph does not compile: " + ErrorsOf(config));
        for (const int node : {graph.g.loss, graph.prior_loss, graph.duration_loss}) losses.push_back(LossIndex(config, node));
        if (pitched) losses.push_back(LossIndex(config, pitch_loss));
    }
    cyxwiz::BuiltExecutableModel Build(const json& parameters) const {
        auto built = cyxwiz::BuildExecutableFromConfig(config);
        if (!built.ok()) throw std::runtime_error("the voice graph does not build: " + built.error_message);
        auto values = built.model->GetParameters();
        if (values.size() != parameters.size()) throw std::runtime_error("the model has other parameters than the fixture");
        for (auto& [name, value] : values) {
            const json& given = parameters.at(FixtureName(config, name));
            const auto shape = given.at("shape").get<std::vector<size_t>>();
            if (value.Shape() != shape) throw std::runtime_error(FixtureName(config, name) + " has another shape");
            value = cyxwiz::Tensor(shape, given.at("values").get<std::vector<float>>().data());
        }
        built.model->SetParameters(values);
        built.model->SetTraining(true);
        return built;
    }
};

struct Tolerance {
    double atol = 0.0, rtol = 0.0;
    double Off(double ours, double theirs) const {
        const double off = std::fabs(ours - theirs) / (atol + rtol * std::fabs(theirs));
        return std::isnan(off) ? INFINITY : off;
    }
    // The worst of the named values, in tolerances, and where; every one of
    // `expected` must be there.
    double Worst(const cyxwiz::TrainingConfiguration& config, const std::map<std::string, cyxwiz::Tensor>& ours,
                 const json& expected, std::string& where) const {
        if (ours.size() != expected.size()) {
            where = std::to_string(ours.size()) + " values for " + std::to_string(expected.size());
            return INFINITY;
        }
        double worst = 0.0;
        for (const auto& [name, tensor] : ours) {
            const std::string key = FixtureName(config, name);
            const auto theirs = expected.at(key).at("values").get<std::vector<double>>();
            const auto values = Host(tensor);
            double off = values.size() == theirs.size() ? 0.0 : INFINITY;
            for (size_t i = 0; i < values.size() && i < theirs.size(); ++i) off = std::max(off, Off(values[i], theirs[i]));
            if (off > worst) {
                worst = off;
                where = key;
            }
        }
        return worst;
    }
};

// Trains the fixture's steps; the most tolerances off after the last one.
double Train(const Voice& voice, const json& fixture, double learning_rate, bool compare) {
    const auto& config = voice.config;
    const Tolerance tolerance{fixture.at("tolerance").at("atol").get<double>(), fixture.at("tolerance").at("rtol").get<double>()};
    auto built = voice.Build(fixture.at("parameters"));
    cyxwiz::IExecutableModel& model = *built.model;
    const cyxwiz::RunObjective objective(config, *built.loss, nullptr);
    cyxwiz::SGDOptimizer optimizer(learning_rate, fixture.at("optimizer").at("momentum").get<double>());
    std::vector<cyxwiz::Batch> rows;
    for (const json& batch : fixture.at("batches")) rows.push_back(BatchOf(batch));
    const json &losses = fixture.at("losses"), &durations = fixture.at("durations");
    InTurn batcher(rows, losses.size());
    cyxwiz::TrainingPassBatches batches(batcher, config);

    double loss_off = 0.0, average_off = 0.0, last = INFINITY;
    bool same_durations = true;
    std::string where;
    cyxwiz::TrainingStepInput step;
    for (size_t s = 0; s < losses.size() && batches.Next(step); ++s) {
        cyxwiz::Tensor first = cyxwiz::ForwardStep(model, config, step);
        batches.ReadMadeTargets(model, step);
        const auto predictions = objective.Predictions(model, std::move(first));
        for (size_t k = 0; k < voice.losses.size(); ++k) {
            const size_t i = voice.losses[k];
            const float loss = cyxwiz::StepLossForward(objective.LossAt(i), predictions.at(i), step.ForLoss(i)).ReadData<float>()[0];
            loss_off = std::max(loss_off, tolerance.Off(loss, losses[s][k].get<double>()));
        }
        const auto& made = config.losses.at(voice.losses[2]).target_made_by;
        const cyxwiz::Tensor aligned = model.OutputOf(made.node_id, made.pin_id);
        const auto found = Ints(aligned);
        const size_t width = aligned.Shape().at(1);
        for (size_t b = 0; b < step.size; ++b) {
            auto expected = durations[s].at(b).get<std::vector<int32_t>>();
            expected.resize(width, 0);
            same_durations = same_durations && std::equal(expected.begin(), expected.end(), found.begin() + static_cast<std::ptrdiff_t>(b * width));
        }
        if (voice.losses.size() > 3) {
            const auto& average = config.losses.at(voice.losses[3]).target_made_by;
            const auto values = Host(model.OutputOf(average.node_id, average.pin_id));
            if (values.size() != step.size * width) throw std::runtime_error("the averages are not one per character");
            for (size_t b = 0; b < step.size; ++b) {
                auto expected = fixture.at("averages")[s].at(b).get<std::vector<double>>();
                expected.resize(width, 0.0);
                for (size_t t = 0; t < width; ++t)
                    average_off = std::max(average_off, tolerance.Off(values[b * width + t], expected[t]));
            }
        }
        objective.Backward(model, predictions, step);
        if (compare && s == 0) {
            const double off = tolerance.Worst(config, model.GetGradients(), fixture.at("parameter_gradients"), where);
            Check(off <= 1.0, "every gradient of the first step (" + std::to_string(off) + " tolerances " + where + ")");
        }
        model.UpdateParameters(&optimizer);
        const auto held = fixture.at("held").find(std::to_string(s + 1));
        if (held == fixture.at("held").end()) continue;
        last = tolerance.Worst(config, model.GetParameters(), *held, where);
        if (compare)
            Check(last <= 1.0, "every parameter after step " + std::to_string(s + 1) + " (" + std::to_string(last) +
                                   " tolerances " + where + ")");
    }
    if (compare) {
        Check(loss_off <= 1.0, "each of the " + std::to_string(voice.losses.size()) + " losses at every step (" +
                                   std::to_string(loss_off) + " tolerances)");
        Check(same_durations, "the aligner's durations at every step");
        if (voice.losses.size() > 3)
            Check(average_off <= 1.0, "each character's average pitch at every step (" + std::to_string(average_off) +
                                          " tolerances)");
    }
    return last;
}

// One step on the first batch with this padding: every loss and gradient.
std::vector<float> StepWithPadding(const Voice& voice, const json& fixture, int64_t pad_id, float pad_frame) {
    auto built = voice.Build(fixture.at("parameters"));
    const cyxwiz::RunObjective objective(voice.config, *built.loss, nullptr);
    InTurn batcher({BatchOf(fixture.at("batches").at(0), pad_id, pad_frame)}, 1);
    cyxwiz::TrainingPassBatches batches(batcher, voice.config);
    cyxwiz::TrainingStepInput step;
    if (!batches.Next(step)) throw std::runtime_error("no batch");
    cyxwiz::Tensor first = cyxwiz::ForwardStep(*built.model, voice.config, step);
    batches.ReadMadeTargets(*built.model, step);
    const auto predictions = objective.Predictions(*built.model, std::move(first));
    std::vector<float> all;
    for (size_t i = 0; i < predictions.size(); ++i)
        all.push_back(cyxwiz::StepLossForward(objective.LossAt(i), predictions[i], step.ForLoss(i)).ReadData<float>()[0]);
    objective.Backward(*built.model, predictions, step);
    for (const auto& [name, gradient] : built.model->GetGradients()) {
        const auto values = Host(gradient);
        all.insert(all.end(), values.begin(), values.end());
    }
    return all;
}

void CheckSpeak(const Voice& voice, const json& fixture, const fs::path& root) {
    // The checkpoint alone: no loaded set stands behind it.
    cyxwiz::SetGraphCompilerDatasetHooks({});
    cyxwiz::SetGraphDatasetCatalog({});
    cyxwiz::test::speak_checkpoint::Made made(voice.graph.g, fixture.at("tokens").get<std::vector<std::string>>());
    if (fixture.contains("pitch_scale")) {
        const auto part = [](const json& j) { return cyxwiz::PitchStatistics::Part{j.at(0).get<double>(), j.at(1).get<double>(), j.at(2).get<size_t>()}; };
        cyxwiz::PitchStatistics scale{part(fixture.at("pitch_scale").at("whole")), {}};
        for (const json& speaker : fixture.at("pitch_scale").at("speakers")) scale.speakers.push_back(part(speaker));
        made.Drop(cyxwiz::kAudioPitchStatistics);
        made.state.preparation.fitted_steps.push_back(cyxwiz::PitchStatisticsStep(scale, "", 8));
    }
    const json& trained = fixture.at("held").at(std::to_string(fixture.at("losses").size()));
    made.weights = [&](std::map<std::string, cyxwiz::Tensor>& all) {
        if (all.size() != trained.size()) throw std::runtime_error("the checkpoint has other parameters than the fixture");
        for (auto& [name, value] : all) {
            const size_t dot = name.find('.');
            value = cyxwiz::Tensor(value.Shape(), trained.at(name.substr(0, dot) + "/" + name.substr(dot + 1)).at("values")
                                                      .get<std::vector<float>>().data());
        }
    };
    const auto model = cyxwiz::SpeakModel::Load(made.Save(root));
    for (const json& c : fixture.at("spoken")) {
        cyxwiz::SpeakOptions options;
        options.speed = c.at("speed").get<float>();
        options.pitch_semitones = c.value("semitones", 0.0f);
        options.griffin_lim_steps = 1;
        const auto spoken = model->Speak(c.at("text").get<std::string>(), c.at("speaker").get<std::string>(), options);
        const auto expected = c.at("mel").at("values").get<std::vector<double>>();
        double off = spoken.mel.size() == expected.size() ? 0.0 : INFINITY, largest = 0.0;
        for (size_t i = 0; i < expected.size() && i < spoken.mel.size(); ++i) {
            off = std::max(off, std::fabs(spoken.mel[i] - expected[i]));
            largest = std::max(largest, std::fabs(expected[i]));
        }
        Check(spoken.frames_per_character == c.at("frames").get<std::vector<int32_t>>() && off <= kMelTolerance * largest,
              "it speaks '" + c.at("text").get<std::string>() + "', " + c.at("name").get<std::string>() + ": " +
                  std::to_string(spoken.frames) + " frames, the Mel off by " + std::to_string(1e6 * off / largest) + "e-6");
    }
}

// A model against its fixture: the steps, a rate that must miss, the padding.
void CheckTraining(const Voice& voice, const json& fixture) {
    const double rate = fixture.at("optimizer").at("learning_rate").get<double>();
    (void)Train(voice, fixture, rate, true);
    Check(Train(voice, fixture, 1.1 * rate, false) > 1.0, "a learning rate 1.1 times as large misses");
    const auto plain = StepWithPadding(voice, fixture, cyxwiz::kSpeechTextPadId, 0.0f);
    const auto filled = StepWithPadding(voice, fixture, 7, 1000.0f);
    double worst = plain.empty() || plain.size() != filled.size() ? INFINITY : 0.0;
    for (size_t i = 0; i < plain.size() && i < filled.size(); ++i) {
        const double off = std::fabs(static_cast<double>(plain[i]) - filled[i]) / (1.0 + std::fabs(plain[i]));
        worst = std::isnan(off) ? INFINITY : std::max(worst, off);
    }
    Check(worst <= 1e-6, "characters and large frames in the padding change no loss and no gradient (" +
                             std::to_string(worst * 1e6) + "e-6)");
}

json Fixture(const std::string& name) {
    std::ifstream file(fs::path(CYXWIZ_SOURCE_ROOT) / "cyxwiz-engine/tests/computation_truth/fixtures" /
                       (name + "_pytorch.json"));
    if (!file.good()) throw std::runtime_error("no PyTorch fixture (generate_" + name + "_fixtures.py writes it)");
    return json::parse(file);
}

}  // namespace

int main() {
    if (!cyxwiz::test::BeginTrainingOracleTest("test_speech_conv_training")) return 1;
    const auto start = std::chrono::steady_clock::now();
    const fs::path root = fs::temp_directory_path() / ("cyxwiz_speech_conv_" + std::to_string(start.time_since_epoch().count()));
    fs::create_directories(root);
    try {
        const json fixture = Fixture("speech_conv");
        Install();
        const Voice voice(false);
        CheckTraining(voice, fixture);
        std::cout << "with the recordings' pitch\n";
        const json pitch_fixture = Fixture("speech_pitch");
        const Voice pitched(true);
        CheckTraining(pitched, pitch_fixture);
        // Last: it takes the loaded set away.
        CheckSpeak(voice, fixture, root);
        CheckSpeak(pitched, pitch_fixture, root);
    } catch (const std::exception& e) {
        Check(false, std::string("threw: ") + e.what());
    }
    std::error_code ignored;
    fs::remove_all(root, ignored);
    const auto ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start).count();
    std::printf("test_speech_conv_training: %lld ms\n", static_cast<long long>(ms));
    std::cout << (failures ? "FAILED: " + std::to_string(failures) + " checks\n" : std::string("all checks passed\n"));
    return failures ? 1 : 0;
}
