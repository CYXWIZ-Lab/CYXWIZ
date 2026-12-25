#pragma once

// The noise removal graph (TOFIX251 251.21d), for the tests that compile,
// export, train and resume it. Training core only, as the paired graphs beside
// it: a test that links nothing else can use it.

#include "paired_speech_graph_test_util.h"

#include "../src/core/audio_manifest.h"
#include "../src/core/graph_compiler_dataset_hooks.h"

#include <algorithm>
#include <memory>
#include <optional>
#include <string>
#include <utility>

namespace cyxwiz::test::noise_graph {

using paired_graph::Compile;
using paired_graph::ErrorsOf;
using paired_graph::Graph;
using paired_graph::Params;
using paired_graph::T;

// Clips of 0.25 s at 8000 Hz read by a Spectrogram of n_fft 128 and hop 32:
// 2000 samples, 63 frames of 65 frequencies.
constexpr int kRate = 8000, kFft = 128, kHop = 32;
constexpr float kSeconds = 0.25f;
constexpr size_t kSamples = 2000, kFrames = 63, kBins = 65;

struct NoiseRemoval {
    Graph g;
    int data = -1, split = -1, loader = -1, augment = -1, spectrogram = -1, scale = -1;
    int gru = -1, head = -1, sigmoid = -1, mask = -1, si_sdr = -1, stft = -1, adam = -1;
};

inline Params With(Params params, const Params& more) {
    for (const auto& [key, value] : more) params[key] = value;
    return params;
}

// Data Input -> Data Split (50 / 25 / 25, file order) -> Data Loader (batches of
// 4 in that order, 2 epochs) -> Audio Augmentation ('Noise': a gain, Gaussian noise on every
// clip, no masks, on all three parts) -> Spectrogram ('Spectrum', log) ->
// Normalize ('Scaling', per bin) -> GRU 8 ('GRU') -> Time Distributed 65
// ('Bins') -> Sigmoid -> Apply Mask ('Cleaned sound'), its Sound from the
// Audio Augmentation -> SI-SDR Loss ('SI-SDR') and Multi-Resolution STFT Loss
// ('STFT', weight 0.5), the Targets of both from the Data Loader -> Adam.
// `augment` and `spectrum` add to or replace those nodes' settings.
inline NoiseRemoval NoiseRemovalGraph(const Params& augment = {}, const Params& spectrum = {},
                                      const std::string& dataset = "recordings") {
    NoiseRemoval n;
    Graph& g = n.g;
    n.data = g.Add(T::DataInput, "Recordings", {{"file_category", "audio"}, {"dataset_name", dataset},
                                                {"data_loaded", "true"}, {"configured", "true"}});
    n.split = g.Add(T::DataSplit, "Split", {{"train_ratio", "0.5"}, {"val_ratio", "0.25"}, {"test_ratio", "0.25"},
                                            {"shuffle", "false"}, {"stratified", "false"}});
    n.loader = g.Add(T::DataLoader, "Loader", {{"batch_size", "4"}, {"epochs", "2"}, {"shuffle", "false"}});
    n.augment = g.Add(T::AudioAugmentation, "Noise",
                      With({{"applies_to", "all"}, {"noise_probability", "1"}, {"snr_min_db", "0"}, {"snr_max_db", "5"},
                            {"freq_mask_probability", "0"}, {"time_mask_probability", "0"}},
                           augment));
    n.spectrogram = g.Add(T::Spectrogram, "Spectrum",
                          With({{"n_fft", std::to_string(kFft)}, {"win_length", std::to_string(kFft)},
                                {"hop_length", std::to_string(kHop)}, {"scale", "log"}},
                               spectrum));
    n.scale = g.Add(T::Normalize, "Scaling", {{"statistics", "per_bin"}});
    n.gru = g.Add(T::GRU, "GRU", {{"hidden_size", "8"}, {"return_sequences", "true"}});
    n.head = g.Add(T::TimeDistributed, "Bins", {{"units", std::to_string(kBins)}});
    n.sigmoid = g.Add(T::Sigmoid, "Sigmoid");
    n.mask = g.Add(T::ApplyMask, "Cleaned sound");
    n.si_sdr = g.Add(T::SISDRLoss, "SI-SDR");
    n.stft = g.Add(T::MultiResolutionStftLoss, "STFT", {{"loss_weight", "0.5"}});
    n.adam = g.Add(T::Adam, "Adam", {{"learning_rate", "0.01"}});
    g.Link(n.data, n.split);
    g.Link(n.split, n.loader);
    g.Link(n.loader, n.augment);
    g.Link(n.augment, n.spectrogram);
    g.Link(n.spectrogram, n.scale);
    g.Link(n.scale, n.gru);
    g.Link(n.gru, n.head);
    g.Link(n.head, n.sigmoid);
    g.Link(n.sigmoid, n.mask, 0, 0);
    g.Link(n.augment, n.mask, 0, 1);
    for (const int loss : {n.si_sdr, n.stft}) {
        g.Link(n.mask, loss, 0, 0);
        g.Link(n.loader, loss, 0, 1);
        g.Link(loss, n.adam);
    }
    return n;
}

// The wire into input `at` of `node`, moved to come from `from`; `from` -1
// takes it away.
inline void Rewire(Graph& g, int node, size_t at, int from, size_t from_pin = 0) {
    const int pin = g.Node(node).inputs.at(at).id;
    std::erase_if(g.links, [pin](const ::gui::NodeLink& link) { return link.to_pin == pin; });
    if (from >= 0) g.Link(from, node, from_pin, at);
}

// Takes a node and every wire of it away.
inline void Remove(Graph& g, int node) {
    std::erase_if(g.links, [node](const ::gui::NodeLink& l) { return l.from_node == node || l.to_node == node; });
    std::erase_if(g.nodes, [node](const ::gui::MLNode& n) { return n.id == node; });
}

// The same graph for a model that reads the samples themselves and gives them:
// 'Noise' -> Normalize ('Scaling', per clip) -> GRU -> Time Distributed 1 ->
// SI-SDR Loss; no Spectrogram, no Apply Mask.
inline NoiseRemoval WaveformGraph(const Params& augment = {}) {
    NoiseRemoval n = NoiseRemovalGraph(augment);
    for (int* node : {&n.spectrogram, &n.sigmoid, &n.mask, &n.stft}) {
        Remove(n.g, *node);
        *node = -1;
    }
    n.g.Node(n.scale).parameters["statistics"] = "per_clip";
    n.g.Node(n.head).parameters["units"] = "1";
    n.g.Link(n.augment, n.scale);
    n.g.Link(n.head, n.si_sdr, 0, 0);
    return n;
}

// For a test without the Engine's loaders: a loaded audio set of 16 recordings
// at 8000 Hz, read in clips of `samples`; with `shortest`, whole, from that
// length to `samples`.
inline void InstallRecordings(int64_t samples = static_cast<int64_t>(kSamples), int64_t shortest = 0) {
    auto manifest = std::make_shared<cyxwiz::AudioManifest>();
    manifest->fingerprint = "recordings " + std::to_string(samples) + " " + std::to_string(shortest);
    manifest->class_names = {"audio"};  // loaded with No labels, as such a set mostly is
    for (size_t i = 0; i < 16; ++i) {
        cyxwiz::AudioManifestRow row;
        row.path = "clip" + std::to_string(i) + ".wav";
        row.sample_rate = kRate;
        row.channels = 1;
        row.frames = shortest > 0 && i == 0 ? shortest : samples;
        row.rms = 0.1;
        row.label = 0;
        row.line = i + 2;
        manifest->rows.push_back(row);
    }
    cyxwiz::GraphCompilerDatasetHooks hooks;
    hooks.is_dataset_registered = [](const std::string&) { return true; };
    hooks.labels_from_structure = [](const std::string& category) -> std::optional<bool> {
        return category == "audio" || category == "paired_speech";
    };
    hooks.preprocessing_domain = [](const std::string& category) -> std::optional<cyxwiz::PreprocessingDomain> {
        if (category == "audio" || category == "paired_speech") return cyxwiz::PreprocessingDomain::Audio;
        return std::nullopt;
    };
    cyxwiz::SetGraphCompilerDatasetHooks(hooks);
    cyxwiz::GraphDatasetCatalog catalog;
    catalog.is_kind = [](const std::string&, cyxwiz::GraphDatasetKind kind) {
        return kind == cyxwiz::GraphDatasetKind::Audio;
    };
    std::shared_ptr<const cyxwiz::AudioManifest> shared = manifest;
    const auto mode = shortest > 0 ? cyxwiz::AudioClipMode::Whole : cyxwiz::AudioClipMode::Head;
    catalog.audio_clips = [=](const std::string&) -> std::optional<cyxwiz::GraphAudioClips> {
        return cyxwiz::GraphAudioClips{kRate, samples, mode, shortest, shared, /*unlabeled=*/true};
    };
    cyxwiz::SetGraphDatasetCatalog(catalog);
}

}  // namespace cyxwiz::test::noise_graph
