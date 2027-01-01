#pragma once

// The part of a speech model that speaks: the ancestors of its Mel output in
// the compiled plan, without the links that only a recording gives: the
// Durations of each Length Regulator that has Predicted durations, and the
// Values, Weights and Durations of each Duration Average that has a Predicted.
// Not a second graph: the same modules and the same weights. What only trains
// (the aligner, its prior, the measured pitch, the losses, the audio side) is
// not an ancestor and falls away.

#include "graph_compiler.h"

#include <cstddef>
#include <string>
#include <vector>

namespace cyxwiz {

struct SpeakPlan {
    CompiledGraphPlan plan;          // the plan's part to run: one head, the Mel output's loss
    std::string mel_output;          // the node that gives the Mel, by name
    std::vector<size_t> regulators;  // its Length Regulators, in config.layers, in run order
    std::vector<size_t> averages;    // its Duration Averages (the pitch), as `regulators`; may be empty
    std::string text, speaker;       // the parts it reads, by name
    bool reads_speaker = false;
};

// An output of the model that a loss trains against the recordings (the audio
// part), past any Output node.
struct TrainedMelOutput {
    int node_id = -1;
    int pin_id = -1;
    bool aligner_prior = false;  // it only trains a Monotonic Alignment and is never spoken
};
std::vector<TrainedMelOutput> TrainedMelOutputs(const TrainingConfiguration& config);

// Why a run without recordings and their text cannot speak.
inline constexpr const char* kNotTrainedOnSpeech =
    "it was not trained on speech. Speak needs a model trained on recordings with their text (a table with a Sound "
    "and a Text column)";

// The Speak part of `config`, a compiled speech graph. Throws
// std::runtime_error with what to change when the graph cannot speak.
SpeakPlan BuildSpeakPlan(const TrainingConfiguration& config);

}  // namespace cyxwiz
