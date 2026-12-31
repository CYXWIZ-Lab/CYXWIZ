#pragma once

// A trained speech model's checkpoint made without training: a paired speech
// graph (paired_speech_graph_test_util.h) with its first weights and the
// records a run keeps, for the tests that load it and speak.

#include "paired_speech_graph_test_util.h"

#include "../src/core/audio_features.h"
#include "../src/core/audio_preparation.h"
#include "../src/core/fitted_step.h"
#include "../src/core/model_builder.h"
#include "../src/core/paired_speech_text.h"
#include "../src/core/part_reader.h"
#include "../src/core/pitch_statistics.h"
#include "../src/core/training_checkpoint.h"

#include <cyxwiz/optimizer.h>

#include <filesystem>
#include <functional>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace cyxwiz::test::speak_checkpoint {

inline constexpr int kRate = 8000;
inline const std::vector<std::string> kSpeakers = {"ann", "bob", "cid"};
inline const std::vector<std::string> kTokens = {"[PAD]", "[UNK]", "[BOS]", "[EOS]", " ", "a", "b", "c", "t"};

// The pitch scale a made checkpoint keeps: each speaker another spread, and
// 'cid' never heard voiced (the whole set's scales them).
inline const PitchStatistics kPitchScale = {{5.1, 0.35, 900}, {{5.3, 0.125, 400}, {4.8, 0.2, 500}, {0.0, 1.0, 0}}};

// A checkpoint of `g` as a run would keep it: the graph, the Mel's record, the
// vocabulary and the speakers, with a Pitch node its record and scale, and
// the model's first weights.
struct Made {
    paired_graph::Graph g;
    TrainingCheckpointState state;
    std::function<void(std::map<std::string, Tensor>&)> weights;  // by node name and parameter

    explicit Made(paired_graph::Graph graph, const std::vector<std::string>& tokens = kTokens) : g(std::move(graph)) {
        state.identity.run_id = "made";
        state.identity.graph_json = paired_graph::SavedGraphJson(g);
        AudioPreparation audio;
        audio.feature = AudioFeatureType::MelSpectrogram;
        for (const auto& node : g.nodes)
            if (node.type == ::gui::NodeType::MelSpectrogram) {
                AudioPreprocessingConfig mel;
                ReadAudioFeatureNode(node, mel);
                audio.spec = AudioFeatureSpecOf(mel, kRate);
            } else if (node.type == ::gui::NodeType::Pitch) {
                ReadPitchNode(node, audio.pitch.emplace());
            }
        audio.clip = "whole";
        state.preparation.audio = audio;
        state.preparation.role_transform = RoleTransform{};
        state.preparation.fitted_steps = {
            {kTextCharacters, "text", 8, {{"version", {1.0}}, {"lowercase", {1.0}}}, {{"tokens", tokens}}},
            {kCategoryValues, "speaker", 8, {}, {{"values", kSpeakers}}}};
        if (audio.pitch) {
            state.preparation.fitted_steps.push_back({kCategoryValues, "pitch", 8, {}, {{"values", kSpeakers}}});
            state.preparation.fitted_steps.push_back(PitchStatisticsStep(kPitchScale, "pitch", 8));
        }
    }
    // Every value of a node's parameter.
    void Fill(const std::string& parameter, float value) {
        const auto before = weights;
        weights = [before, parameter, value](std::map<std::string, Tensor>& all) {
            if (before) before(all);
            Tensor& t = all.at(parameter);
            const std::vector<float> values(t.NumElements(), value);
            t = Tensor(t.Shape(), values.data());
        };
    }
    void Drop(const std::string& kind) {
        std::erase_if(state.preparation.fitted_steps, [&](const auto& step) { return step.kind == kind; });
    }

    std::filesystem::path Save(const std::filesystem::path& folder) const {
        const auto config =
            GraphCompiler{}.Compile(g.nodes, g.links, true, GraphCompiler::Purpose::ModelImport);
        auto built = BuildExecutableFromConfig(config);
        if (!built.ok()) throw std::runtime_error("the made graph does not build: " + built.error_message);
        if (weights) {
            std::map<std::string, Tensor> named, back;
            std::map<std::string, std::string> names;
            for (const auto& [name, tensor] : built.model->GetParameters()) {
                const size_t dot = name.find('.');
                const std::string by_node =
                    config.layers.at(std::stoul(name.substr(5, dot - 5))).name + name.substr(dot);
                names[by_node] = name;
                named[by_node] = tensor;
            }
            weights(named);
            for (const auto& [by_node, tensor] : named) back[names.at(by_node)] = tensor;
            built.model->SetParameters(back);
        }
        static int next = 0;
        const std::filesystem::path checkpoint = folder / ("made" + std::to_string(next++));
        std::string error;
        if (!SaveTrainingCheckpoint(checkpoint, CheckpointKind::Best, *built.model, *built.optimizer,
                                            state, error))
            throw std::runtime_error("the made checkpoint is not saved: " + error);
        return checkpoint;
    }
};

}  // namespace cyxwiz::test::speak_checkpoint
