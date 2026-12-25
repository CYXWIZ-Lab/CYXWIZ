#pragma once

// A speaker model's checkpoint made without training: the graph of
// speaker_graph_test_util.h with its first weights and the records a run
// keeps, for the tests that load it and compare voices with it.

#include "speaker_graph_test_util.h"

#include "../src/core/audio_preparation.h"
#include "../src/core/label_policy.h"
#include "../src/core/loaded_model.h"
#include "../src/core/model_builder.h"
#include "../src/core/model_graph_compile.h"
#include "../src/core/pair_scores.h"
#include "../src/core/training_checkpoint.h"

#include <cyxwiz/optimizer.h>

#include <arrayfire.h>

#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace cyxwiz::test::speaker_checkpoint {

using speaker_graph::kRate;
using speaker_graph::Settings;
using speaker_graph::SpeakerGraph;
using T = speaker_graph::T;

inline constexpr size_t kPeople = 6;  // in Train

struct Made {
    TrainingConfiguration config;
    TrainingCheckpointState state;

    explicit Made(const SpeakerGraph& graph, AudioClipMode mode = AudioClipMode::Head) {
        state.identity.run_id = "made";
        state.identity.graph_json = graph.Saved();
        GraphAudioClips clips;
        clips.sample_rate = kRate;
        clips.samples = kRate / 4;
        clips.clip_mode = mode;
        const ClipsOfUnnamedDataset as_these(clips);
        std::string why;
        if (!CompileStoredGraph(WithCountedClasses(state.identity.graph_json, kPeople), config, why))
            throw std::runtime_error("the made graph: " + why);
        state.preparation.audio = RunAudioPreparation(config);
        RoleTransform transform;
        transform.normalize = config.preprocessing.has_normalization;
        transform.statistics = config.preprocessing.norm_statistics;
        state.preparation.role_transform = transform;
        auto labels = std::make_shared<LabelPolicy>();
        labels->mode = LabelMode::ClassIndex;
        labels->num_classes = kPeople;
        state.preparation.label_policy = labels;
    }

    // Every checkpoint of one graph has the same first weights.
    std::filesystem::path Save(const std::filesystem::path& folder) const {
        af::setSeed(7);
        const auto built = BuildExecutableFromConfig(config, state.preparation.label_policy.get());
        if (!built.ok()) throw std::runtime_error("the made graph does not build: " + built.error_message);
        static int next = 0;
        const std::filesystem::path checkpoint = folder / ("made_speakers" + std::to_string(next++));
        std::string error;
        if (!SaveTrainingCheckpoint(checkpoint, CheckpointKind::Best, *built.model, *built.optimizer, state, error))
            throw std::runtime_error("the made checkpoint is not saved: " + error);
        return checkpoint;
    }
};

// A Pair Metrics that gives the equal error rate over every pair.
inline Settings EveryPair(bool cosine = true) {
    Settings settings;
    settings.pairs = {{kPairsParameter, kPairsAll}, {kCompareParameter, cosine ? kCompareCosine : kCompareDistance}};
    return settings;
}

// The scores of a kept Test: the pairs of two people in the steps that are less
// alike, those of one person in the others, four steps with both.
inline PairScores TestScores(bool cosine = true) {
    PairScores s;
    s.cosine = cosine;
    s.people = true;
    s.rows = 240;
    s.classes = 6;
    s.equal_error_rate = 0.098;
    s.threshold = cosine ? 0.37 : 1.2;
    s.min_detection_cost = 0.61;
    s.from = cosine ? -0.4 : 0.0;
    s.to = cosine ? 1.0 : 2.0;
    s.same.assign(kPairScoreSteps, 0);
    s.other.assign(kPairScoreSteps, 0);
    // 22 steps each, most pairs in the middle ones.
    for (size_t i = 0; i < 22; ++i) {
        const uint64_t n = 10 * (i < 11 ? i + 1 : 22 - i);
        s.other[cosine ? i : kPairScoreSteps - 1 - i] = 5 * n;
        s.same[cosine ? kPairScoreSteps - 1 - i : i] = n;
        s.other_pairs += 5 * n;
        s.same_pairs += n;
    }
    return s;
}

}  // namespace cyxwiz::test::speaker_checkpoint
