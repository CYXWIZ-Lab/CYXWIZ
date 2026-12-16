// The Length Regulator on the graph runtime (TOFIX251 251.16, design
// tofix251_s16 sections 5 to 7): text -> Embedding -> Length Regulator
// (Durations from the durations pin, Predicted durations unwired) ->
// Transformer Encoder -> Time Distributed 12 -> L1 Loss on the audio through
// a Mel Spectrogram, compiled and built as the Engine builds it, fed batches
// made here (the parts a speech batcher gives).
//
// Checked: the regulator's made lengths are the audio part's lengths when
// the durations sum to them; a row's real frames give the same output and
// the same encoder and embedding gradients alone and beside a longer row (the
// padded frames change nothing real); the encoder after the regulator reads
// the made lengths, not the audio part's (a row whose recording is longer
// than its durations gives what it gives with a matching one, and the frames
// are the recording's); the unwired Predicted pin runs as an empty input;
// the regulator reads its token lengths on its own route, so a Speak-shaped
// forward (Durations empty) gives each character max(1, round(e^p - 1))
// frames and its padded characters none. And a graph without a regulator
// keeps its routes: its lengths domains are exactly its parts'.
// Prints "test device:" (CYXWIZ_TEST_ARRAYFIRE_BACKEND).
#include "paired_speech_graph_test_util.h"
#include "computation_truth/test_device_selection.h"

#include "../src/core/audio_manifest.h"
#include "../src/core/dataset_batcher.h"
#include "../src/core/graph_compiler.h"
#include "../src/core/graph_compiler_dataset_hooks.h"
#include "../src/core/model_builder.h"
#include "../src/core/paired_speech_text.h"
#include "../src/core/sequence_length_readers.h"
#include "../src/core/training_pass.h"

#include <cyxwiz/sequence_lengths.h>
#include <cyxwiz/sequential.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <vector>

using namespace cyxwiz::test::paired_graph;

namespace {

int failures = 0;

void Check(bool condition, const std::string& message) {
    if (!condition) {
        ++failures;
        std::cout << "  FAIL: " << message << "\n";
    }
}

constexpr size_t kBins = 12;
constexpr size_t kWidth = 8;

const char* const kTexts[8] = {"the cat sat", "a dog ran", "we sing", "hello there",
                               "red sky",     "blue sea",  "old tree", "my hat"};

void Install() {
    auto manifest = std::make_shared<cyxwiz::AudioManifest>();
    manifest->paired = true;
    manifest->fingerprint = "length regulator graph";
    for (size_t i = 0; i < 8; ++i) {
        cyxwiz::AudioManifestRow row;
        row.path = "clip" + std::to_string(i) + ".wav";
        row.sample_rate = 8000;
        row.channels = 1;
        row.frames = 1500 + 30 * static_cast<int64_t>(i);
        row.rms = 0.1;
        row.text = kTexts[i];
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
        return cyxwiz::GraphAudioClips{8000, 1710, cyxwiz::AudioClipMode::Whole, 1500, shared};
    };
    cyxwiz::SetGraphDatasetCatalog(catalog);
}

// The speech graph with a Transformer Encoder ('Frames encoder', 2 heads, no
// dropout) between the regulator and the frames head.
SpeechFrames EncoderGraph() {
    SpeechFrames s = SpeechFramesGraph(kWidth, kBins, false);
    auto& g = s.g;
    g.links.erase(std::remove_if(g.links.begin(), g.links.end(),
                                 [&](const ::gui::NodeLink& l) {
                                     return l.from_node == s.regulator && l.to_node == s.frames_head;
                                 }),
                  g.links.end());
    const int encoder = g.Add(T::TransformerEncoder, "Frames encoder",
                              {{"d_model", std::to_string(kWidth)}, {"num_heads", "2"}, {"dim_feedforward", "16"},
                               {"dropout", "0"}});
    g.Link(s.regulator, encoder);
    g.Link(encoder, s.frames_head);
    return s;
}

struct Row {
    std::vector<int64_t> ids;
    std::vector<int32_t> durations;
    int32_t audio_frames = 0;
};

// The parts a speech batcher gives: the text and the durations padded to the
// longest text, the audio [rows, longest recording, bins] (zeros: only its
// lengths are read here), each with its rows' lengths.
cyxwiz::Batch MakeBatch(const std::vector<Row>& rows) {
    const size_t n = rows.size();
    size_t width = 0, frames = 0;
    for (const Row& row : rows) {
        width = std::max(width, row.ids.size());
        frames = std::max(frames, static_cast<size_t>(row.audio_frames));
    }
    std::vector<int64_t> text(n * width, cyxwiz::kSpeechTextPadId);
    std::vector<int32_t> durations(n * width, 0), text_lengths(n), audio_lengths(n);
    for (size_t b = 0; b < n; ++b) {
        std::copy(rows[b].ids.begin(), rows[b].ids.end(), text.begin() + b * width);
        std::copy(rows[b].durations.begin(), rows[b].durations.end(), durations.begin() + b * width);
        text_lengths[b] = static_cast<int32_t>(rows[b].ids.size());
        audio_lengths[b] = rows[b].audio_frames;
    }
    const std::vector<float> audio(n * frames * kBins, 0.0f);
    const cyxwiz::Tensor text_lengths_tensor({n}, text_lengths.data(), cyxwiz::DataType::Int32);
    cyxwiz::Batch batch;
    batch.fields.push_back({cyxwiz::kSpeechTextField, cyxwiz::Tensor({n, width}, text.data(), cyxwiz::DataType::Int64),
                            text_lengths_tensor});
    batch.fields.push_back({cyxwiz::kSpeechDurationsField,
                            cyxwiz::Tensor({n, width}, durations.data(), cyxwiz::DataType::Int32),
                            text_lengths_tensor});
    batch.fields.push_back({cyxwiz::kSpeechAudioField,
                            cyxwiz::Tensor({n, frames, kBins}, audio.data(), cyxwiz::DataType::Float32),
                            cyxwiz::Tensor({n}, audio_lengths.data(), cyxwiz::DataType::Int32)});
    batch.size = n;
    return batch;
}

cyxwiz::Tensor Forward(cyxwiz::IExecutableModel& model, const cyxwiz::TrainingConfiguration& config,
                       const cyxwiz::Batch& batch) {
    cyxwiz::TrainingStepInput step;
    step.batch = &batch;
    step.size = batch.size;
    return cyxwiz::ForwardStep(model, config, step);
}

std::vector<float> Floats(const cyxwiz::Tensor& tensor) {
    const float* data = tensor.ReadData<float>();
    return std::vector<float>(data, data + tensor.NumElements());
}

std::vector<int32_t> Ints(const cyxwiz::Tensor& tensor) {
    const int32_t* data = tensor.ReadData<int32_t>();
    return std::vector<int32_t>(data, data + tensor.NumElements());
}

// Row 0's first `frames` frames of two outputs [rows, frames, bins] agree.
bool SameRealFrames(const cyxwiz::Tensor& a, const cyxwiz::Tensor& b, size_t frames, double bound) {
    if (a.Shape().size() != 3 || b.Shape().size() != 3) return false;
    const auto fa = Floats(a), fb = Floats(b);
    const size_t ta = a.Shape()[1], tb = b.Shape()[1], bins = a.Shape()[2];
    if (ta < frames || tb < frames || b.Shape()[2] != bins) return false;
    for (size_t t = 0; t < frames; ++t)
        for (size_t c = 0; c < bins; ++c)
            if (std::abs(fa[t * bins + c] - fb[t * bins + c]) > bound) return false;
    return true;
}

// Ones on row 0's first `frames` frames, zeros elsewhere: [rows, frames, bins].
cyxwiz::Tensor RowZeroGradient(const std::vector<size_t>& shape, size_t frames) {
    std::vector<float> grad(shape[0] * shape[1] * shape[2], 0.0f);
    for (size_t t = 0; t < frames; ++t)
        for (size_t c = 0; c < shape[2]; ++c) grad[t * shape[2] + c] = 1.0f;
    return cyxwiz::Tensor(shape, grad.data(), cyxwiz::DataType::Float32);
}

size_t LayerIndex(const cyxwiz::TrainingConfiguration& config, T type) {
    for (size_t i = 0; i < config.layers.size(); ++i)
        if (config.layers[i].type == type) return i;
    return config.layers.size();
}

const Row kShort{{3, 9, 14}, {2, 1, 3}, 6};
const Row kLong{{5, 7, 11, 2}, {3, 2, 2, 3}, 10};

void CheckTraining() {
    std::cout << "the regulator in a graph\n";
    const SpeechFrames s = EncoderGraph();
    const cyxwiz::TrainingConfiguration config = Compile(s.g);
    Check(!config.HasErrors(), "it compiles: " + ErrorsOf(config));
    if (config.HasErrors()) return;
    const size_t regulator = LayerIndex(config, T::LengthRegulator);
    const size_t encoder = LayerIndex(config, T::TransformerEncoder);
    const size_t embedding = LayerIndex(config, T::Embedding);
    Check(regulator < config.layers.size() && encoder < config.layers.size() && embedding < config.layers.size(),
          "the regulator, the encoder and the embedding are layers");
    if (regulator >= config.layers.size() || encoder >= config.layers.size()) return;
    const auto made_by = cyxwiz::LayersMadeSequenceLengthsBy(config);
    Check(made_by[encoder] == regulator, "the encoder reads the regulator's made lengths");
    const auto audio = cyxwiz::FieldIndex(config, cyxwiz::kSpeechAudioField);
    Check(audio && cyxwiz::IsLengthsField(config, *audio), "the audio part's lengths are given (the frame count)");

    auto first = cyxwiz::BuildExecutableFromConfig(config);
    auto second = cyxwiz::BuildExecutableFromConfig(config);
    Check(first.ok() && second.ok(), "it builds: " + first.error_message + second.error_message);
    if (!first.ok() || !second.ok()) return;
    cyxwiz::IExecutableModel& alone_model = *first.model;
    cyxwiz::IExecutableModel& pair_model = *second.model;
    pair_model.SetParameters(alone_model.GetParameters());
    alone_model.SetTraining(true);
    pair_model.SetTraining(true);
    auto* module = dynamic_cast<cyxwiz::LengthRegulatorModule*>(alone_model.LayerModule(regulator));
    auto* pair_module = dynamic_cast<cyxwiz::LengthRegulatorModule*>(pair_model.LayerModule(regulator));
    Check(module && pair_module, "the regulator's module is a LengthRegulatorModule");
    if (!module || !pair_module) return;

    // Alone and beside a longer row: the same real frames and gradients.
    const cyxwiz::Batch alone = MakeBatch({kShort});
    const cyxwiz::Batch pair = MakeBatch({kShort, kLong});
    const cyxwiz::Tensor alone_out = Forward(alone_model, config, alone);
    const cyxwiz::Tensor pair_out = Forward(pair_model, config, pair);
    Check(alone_out.Shape() == std::vector<size_t>{1, 6, kBins} && pair_out.Shape() == std::vector<size_t>{2, 10, kBins},
          "the frames are the recordings' (6 alone, 10 beside the longer row)");
    const auto made = pair_module->MadeSequenceLengths();
    Check(made && Ints(made->Lengths()) == std::vector<int32_t>{6, 10},
          "the made lengths are the audio part's lengths (each row's durations' sum)");
    Check(SameRealFrames(alone_out, pair_out, 6, 1e-5), "row 0's real frames: the same output alone and beside a "
                                                         "longer row (the encoder masks the padded frames)");
    alone_model.Backward(RowZeroGradient(alone_out.Shape(), 6));
    pair_model.Backward(RowZeroGradient(pair_out.Shape(), 6));
    const auto alone_grads = alone_model.GetGradients();
    const auto pair_grads = pair_model.GetGradients();
    size_t compared = 0;
    for (const size_t layer : {encoder, embedding}) {
        const std::string prefix = "layer" + std::to_string(layer) + ".";
        for (const auto& [key, grad] : alone_grads) {
            if (key.rfind(prefix, 0) != 0) continue;
            const auto other = pair_grads.find(key);
            if (other == pair_grads.end() || other->second.Shape() != grad.Shape()) {
                Check(false, "a gradient of " + key + " in both runs");
                continue;
            }
            const auto a = Floats(grad), b = Floats(other->second);
            double worst = 0.0;
            for (size_t i = 0; i < a.size(); ++i) worst = std::max(worst, static_cast<double>(std::abs(a[i] - b[i])));
            Check(worst <= 1e-5, key + ": the same gradient alone and beside a longer row (" + std::to_string(worst) +
                                     ")");
            ++compared;
        }
    }
    Check(compared > 0, "the encoder's and the embedding's gradients compared");

    // A recording longer than its durations: the frames are the recording's,
    // and the encoder reads the made lengths (the durations'), not the audio
    // part's.
    Row longer = kShort;
    longer.audio_frames = 8;
    const cyxwiz::Tensor longer_out = Forward(alone_model, config, MakeBatch({longer}));
    Check(longer_out.Shape() == std::vector<size_t>{1, 8, kBins}, "the frames are the recording's 8");
    const auto made_longer = module->MadeSequenceLengths();
    Check(made_longer && Ints(made_longer->Lengths()) == std::vector<int32_t>{6}, "its made length is its durations' 6");
    Check(SameRealFrames(alone_out, longer_out, 6, 1e-5),
          "its real frames give what they give with a matching recording (the made lengths reach the encoder)");

    // Speak-shaped: Durations empty, the token lengths on the regulator's own
    // route.
    const auto text = cyxwiz::FieldIndex(config, cyxwiz::kSpeechTextField);
    Check(text.has_value(), "the text part is bound");
    if (!text) return;
    const std::vector<int32_t> lengths = {3, 4};
    alone_model.SetSequenceLengths(*text, std::make_shared<const cyxwiz::SequenceLengths>(
                                              cyxwiz::Tensor({2}, lengths.data(), cyxwiz::DataType::Int32), 4));
    const std::vector<float> predicted = {std::log1p(2.0f), std::log1p(1.0f), std::log1p(3.0f), std::log1p(50.0f),
                                          std::log1p(3.0f), std::log1p(2.0f), std::log1p(2.0f), std::log1p(3.0f)};
    const cyxwiz::Tensor encodings = cyxwiz::Tensor::RandomSeeded({2, 4, kWidth}, 5);
    const cyxwiz::Tensor frames = module->ForwardInputs(
        {encodings, cyxwiz::Tensor(), cyxwiz::Tensor({2, 4}, predicted.data(), cyxwiz::DataType::Float32)});
    const auto spoken = module->MadeSequenceLengths();
    Check(spoken && Ints(spoken->Lengths()) == std::vector<int32_t>{6, 10},
          "Speak: each character max(1, round(e^p - 1)) frames, the padded one none (6 and 10)");
    Check(frames.Shape() == std::vector<size_t>{2, 10, kWidth}, "Speak: as many frames as the longest row's");
}

// A graph without a regulator: its lengths domains are exactly its parts'.
void CheckRoutesWithoutRegulator() {
    std::cout << "a graph without a regulator\n";
    Graph g = PairedBase({{"audio_durations", "column"}}, "speech", {}, {}, T::MSELoss);
    g.Node(g.loss).parameters["targets"] = "log1p";
    const int embedding = g.Add(T::Embedding, "Text embedding", {{"num_embeddings", "64"}, {"embedding_dim", "8"}});
    const int encoder =
        g.Add(T::TransformerEncoder, "Encoder", {{"d_model", "8"}, {"num_heads", "2"}, {"dim_feedforward", "16"}});
    const int head = g.Add(T::TimeDistributed, "Head", {{"units", "1"}});
    g.Field("text", embedding);
    g.Link(embedding, encoder);
    g.Link(encoder, head);
    g.Link(head, g.loss, 0, 0);
    g.Field("durations", g.loss, 1);
    // The durations are counted in the Mel's frames (its output unread).
    g.Field("audio", g.Add(T::MelSpectrogram, "Mel", {{"n_fft", "256"}, {"hop_length", "128"}, {"n_mels", "12"}}));
    const auto config = Compile(g);
    Check(!config.HasErrors(), "it compiles: " + ErrorsOf(config));
    const auto fields = cyxwiz::FieldsReachingLayers(config);
    const auto domains = cyxwiz::DomainsReachingLayers(config);
    bool same = fields.size() == domains.size();
    for (size_t i = 0; same && i < fields.size(); ++i) {
        same = fields[i].size() == domains[i].size();
        for (size_t k = 0; same && k < fields[i].size(); ++k)
            same = domains[i][k].field == fields[i][k] && !domains[i][k].made_by;
    }
    Check(same, "its lengths domains are its parts'");
    const auto made_by = cyxwiz::LayersMadeSequenceLengthsBy(config);
    Check(std::none_of(made_by.begin(), made_by.end(), [](const auto& m) { return m.has_value(); }),
          "no layer reads made lengths");
    for (size_t f = 0; f < config.fields.size(); ++f)
        Check(cyxwiz::IsLengthsField(config, f) == cyxwiz::IsPaddedInputField(config.fields[f]),
              "the step gives the '" + config.fields[f].name + "' lengths as before");
}

}  // namespace

int main() {
    std::cout << "test_length_regulator_graph_training\n";
    if (!cyxwiz::test::SelectTestDeviceFromEnvironment()) return 1;
    Install();
    try {
        CheckTraining();
        CheckRoutesWithoutRegulator();
    } catch (const std::exception& error) {
        Check(false, std::string("threw: ") + error.what());
    }
    std::cout << (failures == 0 ? "PASS" : "FAIL") << " (" << failures << " failures)\n";
    return failures == 0 ? 0 : 1;
}
