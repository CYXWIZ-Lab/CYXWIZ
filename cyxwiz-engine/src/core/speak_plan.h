#pragma once

// The part of a speech model that speaks: the ancestors of its Mel output in
// the compiled plan, with the Durations link of each Length Regulator that has
// Predicted durations left out. Not a second graph: the same modules and the
// same weights. What only trains (the aligner, its prior, the losses, the audio
// side) is not an ancestor and falls away.

#include "graph_compiler.h"

#include <cstddef>
#include <string>
#include <vector>

namespace cyxwiz {

struct SpeakPlan {
    CompiledGraphPlan plan;          // the plan's part to run: one head, the Mel output's loss
    std::string mel_output;          // the node that gives the Mel, by name
    std::vector<size_t> regulators;  // its Length Regulators, in config.layers, in run order
    bool reads_speaker = false;
};

// The Speak part of `config`, a compiled speech graph. Throws
// std::runtime_error with what to change when the graph cannot speak.
SpeakPlan BuildSpeakPlan(const TrainingConfiguration& config);

}  // namespace cyxwiz
