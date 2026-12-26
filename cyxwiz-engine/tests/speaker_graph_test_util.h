#pragma once

// A graph that tells people apart (TOFIX251 251.21e), for the tests that
// compile and train one: recordings of made voices, a folder per person, and
//
//   Data Input -> Data Split (whole classes) -> Data Loader -> Mel Spectrogram
//   -> Normalize -> Conv1D -> ReLU -> Attentive Pool -> Dense "Voice" -> Cosine
//   Dense "People" -> Angular Margin Loss -> Adam, and Pair Metrics on "Voice".

#include "audio_graph_test_util.h"
#include "paired_speech_graph_test_util.h"

#include "../src/core/audio_clip_mode.h"
#include "../src/core/speaker_layers.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

namespace cyxwiz::test::speaker_graph {

namespace fs = std::filesystem;
using T = ::gui::NodeType;
using audio_graph::Entry;
using audio_graph::Graph;
using audio_graph::Params;

inline constexpr int kRate = 8000;

// "p00", "p01", ...
inline std::string PersonName(size_t person) {
    return std::string("p") + static_cast<char>('0' + person / 10) + static_cast<char>('0' + person % 10);
}

// One recording of a voice: its own pitch and overtones, a little breath, and a
// pitch, a level and a length of the recording's own.
inline std::vector<float> VoiceSamples(size_t person, size_t recording) {
    std::mt19937 random(static_cast<uint32_t>(1000 * person + recording + 1));
    const auto drawn = [&random] { return 2.0 * static_cast<double>(random()) / 4294967296.0 - 1.0; };
    const double pitch = 170.0 * std::pow(1.12, static_cast<double>(person)) * (1.0 + 0.01 * drawn());
    const double second = 0.2 + 0.6 * static_cast<double>(person * 5 % 7) / 6.0, level = 0.25 + 0.05 * drawn();
    const size_t samples = 1600 + 150 * ((3 * recording + person) % 9);
    std::vector<float> out(samples);
    for (size_t i = 0; i < samples; ++i) {
        const double t = 6.283185307179586 * pitch * static_cast<double>(i) / kRate;
        out[i] = static_cast<float>(level * (std::sin(t) + second * std::sin(2.0 * t) + 0.3 * std::sin(3.0 * t)) + 0.01 * drawn());
    }
    return out;
}

// `people` folders of `each` recordings. Clips of a quarter of a second, or
// each recording whole.
inline Entry WriteVoices(const fs::path& folder, size_t people, size_t each, bool whole = false) {
    for (size_t p = 0; p < people; ++p)
        for (size_t r = 0; r < each; ++r)
            WriteAudio(folder / PersonName(p) / ("r" + std::to_string(r) + ".wav"), kWav, kRate, VoiceSamples(p, r));
    Entry entry;
    entry.folder_path = folder;
    entry.target_sr = kRate;
    entry.max_duration = 0.25f;
    if (whole) entry.clip_mode = AudioClipMode::Whole;
    LoadAudioManifest(entry);
    return entry;
}

struct Settings {
    Params split{}, pool{}, cosine{}, margin{}, pairs{};
    bool pair_metrics = true;
};

struct SpeakerGraph {
    Graph g;
    int data = 0, split = 0, loader = 0, conv = 0, pool = 0, voice = 0, people = 0, loss = 0, adam = 0, pairs = 0;

    explicit SpeakerGraph(const std::string& dataset, const Settings& settings = {}) {
        data = g.Add(T::DataInput, "Recordings", {{"file_category", "audio"}, {"dataset_name", dataset},
                                                  {"data_loaded", "true"}, {"configured", "true"}});
        Params parts = {{"train_ratio", "0.5"}, {"val_ratio", "0.25"}, {"test_ratio", "0.25"},
                        {kSplitPartsOfParameter, kSplitPartsOfClasses}};
        for (const auto& [key, value] : settings.split) parts[key] = value;
        split = g.Add(T::DataSplit, "Split", parts);
        loader = g.Add(T::DataLoader, "Loader", {{"batch_size", "6"}, {"epochs", "4"}});
        const int mel = g.Add(T::MelSpectrogram, "Mel", {{"n_fft", "256"}, {"hop_length", "128"}, {"n_mels", "20"}});
        const int scaling = g.Add(T::Normalize, "Scaling", {{"statistics", "per_clip"}});
        conv = g.Add(T::Conv1D, "Conv", {{"filters", "16"}, {"kernel_size", "3"}, {"padding", "same"}});
        const int relu = g.Add(T::ReLU, "ReLU");
        Params attention = {{kAttentionSizeParameter, "8"}};
        for (const auto& [key, value] : settings.pool) attention[key] = value;
        pool = g.Add(T::AttentivePool, "Pool", attention);
        voice = g.Add(T::Dense, "Voice", {{"units", "8"}});
        people = g.Add(T::CosineDense, "People", settings.cosine);
        loss = g.Add(T::AngularMarginLoss, "Margin", settings.margin);
        adam = g.Add(T::Adam, "Adam", {{"learning_rate", "0.01"}});
        g.Link(data, split);
        g.Link(split, loader);
        int last = loader;
        for (const int next : {mel, scaling, conv, relu, pool, voice, people, loss}) {
            g.Link(last, next);
            last = next;
        }
        g.Link(loader, loss, 1, 1);
        g.Link(loss, adam);
        if (settings.pair_metrics) pairs = AddBeside(T::PairMetrics, "Pairs", voice, settings.pairs);
    }
    // A side node that reads `layer` and the labels.
    int AddBeside(T type, const std::string& name, int layer, const Params& settings = {}) {
        const int node = g.Add(type, name, settings);
        g.Link(layer, node);
        if (g.Node(node).inputs.size() > 1) g.Link(loader, node, 1, 1);
        return node;
    }
    void Unlink(int to, size_t to_pin = 0) {
        const int pin = g.Node(to).inputs.at(to_pin).id;
        std::erase_if(g.links, [&](const ::gui::NodeLink& link) { return link.to_node == to && link.to_pin == pin; });
    }
    // `from` feeds `to` in place of what fed it.
    void Relink(int from, int to, size_t to_pin = 0) {
        Unlink(to, to_pin);
        g.Link(from, to, 0, to_pin);
        for (size_t i = 0; i < g.links.size(); ++i) g.links[i].id = static_cast<int>(i) + 1;
    }
    std::string Saved() const {
        paired_graph::Graph same;
        same.nodes = g.nodes;
        same.links = g.links;
        return paired_graph::SavedGraphJson(same);
    }
};

}  // namespace cyxwiz::test::speaker_graph
