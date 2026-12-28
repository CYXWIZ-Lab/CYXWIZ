#pragma once

// A noise removal model's checkpoint made without training: the graph of
// noise_removal_graph_test_util.h with its first weights and the records a run
// keeps, for the tests that load it and clean with it.

#include "noise_removal_graph_test_util.h"

#include "../src/core/audio_preparation.h"
#include "../src/core/fitted_step.h"
#include "../src/core/loaded_model.h"
#include "../src/core/model_builder.h"
#include "../src/core/training_checkpoint.h"

#include <cyxwiz/optimizer.h>

#include <arrayfire.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

namespace cyxwiz::test::clean_checkpoint {

using noise_graph::Graph;
using noise_graph::kBins;
using noise_graph::kFrames;
using noise_graph::kRate;
using noise_graph::kSamples;
using noise_graph::NoiseRemoval;
using noise_graph::T;

// Without the GRU: every frame's mask from that frame alone, so nothing the
// model does reaches further than a frame.
inline NoiseRemoval FrameByFrameGraph() {
    NoiseRemoval n = noise_graph::NoiseRemovalGraph();
    noise_graph::Remove(n.g, n.gru);
    noise_graph::Rewire(n.g, n.head, 0, n.scale);
    return n;
}

// All frames of a clip at once: Flatten -> Dense 8 -> Dense -> Reshape. It
// takes clips of kSamples only.
inline NoiseRemoval FixedLengthGraph() {
    NoiseRemoval n = noise_graph::NoiseRemovalGraph();
    noise_graph::Remove(n.g, n.gru);
    noise_graph::Remove(n.g, n.head);
    const int flat = n.g.Add(T::Flatten, "Flat");
    const int few = n.g.Add(T::Dense, "Few", {{"units", "8"}});
    const int all = n.g.Add(T::Dense, "All frames", {{"units", std::to_string(kFrames * kBins)}});
    const int rows = n.g.Add(T::Reshape, "Rows", {{"shape", std::to_string(kFrames) + "," + std::to_string(kBins)}});
    n.g.Link(n.scale, flat);
    n.g.Link(flat, few);
    n.g.Link(few, all);
    n.g.Link(all, rows);
    n.g.Link(rows, n.sigmoid);
    return n;
}

struct Made {
    Graph g;
    TrainingConfiguration config;
    TrainingCheckpointState state;

    // `clips`: what the run was trained on (their rate, length and mode).
    explicit Made(const Graph& graph, const GraphAudioClips& clips = {kRate, static_cast<int64_t>(kSamples)}) : g(graph) {
        state.identity.run_id = "made";
        state.identity.graph_json = paired_graph::SavedGraphJson(g);
        const ClipsOfUnnamedDataset as_these(clips);
        std::string why;
        if (!CompileStoredGraph(state.identity.graph_json, config, why))
            throw std::runtime_error("the made graph: " + why);
        state.preparation.audio = RunAudioPreparation(config);
        RoleTransform transform;
        transform.normalize = config.preprocessing.has_normalization;
        transform.statistics = config.preprocessing.norm_statistics;
        transform.norm_mean = config.preprocessing.norm_mean;
        transform.norm_std = config.preprocessing.norm_std;
        state.preparation.role_transform = transform;
        if (transform.normalize && transform.statistics == "per_bin") {
            AudioBinStatistics statistics;
            statistics.frames = 1000;
            for (size_t bin = 0; bin < config.input_shape.back(); ++bin) {
                statistics.mean.push_back(-6.0 - 0.05 * static_cast<double>(bin));
                statistics.std.push_back(2.0 + 0.02 * static_cast<double>(bin));
            }
            state.preparation.fitted_steps = {AudioBinStatisticsStep(statistics, "Scaling", 16)};
        }
    }

    // Every checkpoint of one graph has the same first weights.
    std::filesystem::path Save(const std::filesystem::path& folder) const {
        af::setSeed(7);
        const auto built = BuildExecutableFromConfig(config);
        if (!built.ok()) throw std::runtime_error("the made graph does not build: " + built.error_message);
        static int next = 0;
        const std::filesystem::path checkpoint = folder / ("made" + std::to_string(next++));
        std::string error;
        if (!SaveTrainingCheckpoint(checkpoint, CheckpointKind::Best, *built.model, *built.optimizer, state, error))
            throw std::runtime_error("the made checkpoint is not saved: " + error);
        return checkpoint;
    }
};

// The sound the tests clean: a voice of a few tones that comes and goes, and
// the same under noise.
inline std::vector<float> Voice(size_t samples, int rate = kRate) {
    std::vector<float> out(samples);
    for (size_t s = 0; s < samples; ++s) {
        const double t = static_cast<double>(s) / rate, turn = 6.283185307179586 * t;
        const double tones = 0.2 * std::sin(turn * 260.0) + 0.1 * std::sin(turn * 520.0) + 0.05 * std::sin(turn * 780.0);
        out[s] = static_cast<float>(tones * (0.55 + 0.45 * std::sin(turn * 0.7)));
    }
    return out;
}
inline std::vector<float> Noisy(const std::vector<float>& voice, float level = 0.08f, uint32_t seed = 1) {
    std::vector<float> out = voice;
    for (float& value : out) {
        seed = seed * 1664525u + 1013904223u;  // a plain congruential draw: the same everywhere
        value += level * (static_cast<float>(seed >> 8) / 8388608.0f - 1.0f);
    }
    return out;
}

}  // namespace cyxwiz::test::clean_checkpoint
