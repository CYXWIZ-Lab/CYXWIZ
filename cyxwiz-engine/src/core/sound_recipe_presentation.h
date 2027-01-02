#pragma once

// The Recipe (recipe_presentation.h) of a graph that trains on recordings, in
// the order a run does it: the steps on whole recordings once (recording_steps.h:
// a Voice Activity, an Even Out the Level), the features once or with each
// batch, an Audio Augmentation on training clips only, Normalize last. Built
// from the graph and its compile. Pure data.

#include "graph_model.h"
#include "prepared_audio_set.h"  // PreparedAudioActivity
#include "recipe_presentation.h"

#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace cyxwiz {
struct SoundIndex;
struct SoundSteps;
}

namespace cyxwiz::sound_recipe {

struct Input {
    const TrainingConfiguration* config = nullptr;  // the graph's last compile; may be null
    const std::vector<gui::MLNode>* nodes = nullptr;
    const std::vector<gui::NodeLink>* links = nullptr;
    std::string dataset;
    // The Data Loader's pin that gives the recordings of a table's column: the
    // steps are those behind it. Empty: the graph trains on a set of recordings.
    std::string pin;
    // What the graph's Voice Activity left, once a set was prepared with it.
    std::optional<PreparedAudioActivity> activity;
};

// Whether the graph's recipe is one of recordings: a Data Input of recordings
// feeds its training. Not a table's, which has steps of its own besides.
bool IsSoundGraph(const std::vector<gui::MLNode>& nodes, const TrainingConfiguration* config);

std::shared_ptr<const recipe::Steps> StepsOf(const Input& in);

// The graph's Voice Activity and Even Out the Level, in the order they run;
// `of_pin`: those behind one pin of the Data Loader alone.
std::vector<const gui::MLNode*> RecordingStepNodes(const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links,
                                                   const cyxwiz::SoundSteps* of_pin = nullptr);

// `config` with the steps on whole recordings up to and including node
// `node_id` alone: what that step makes of a recording.
AudioPreprocessingConfig ThroughStep(const AudioPreprocessingConfig& config, const std::vector<const gui::MLNode*>& steps,
                                     int node_id);

// What "Fix in Prepare" proposes for a finding (a key of SoundChecks()), with
// `count` recordings found. No additions and nothing present: no step helps.
recipe::Proposal ProposalFor(const std::string& check, size_t count, const recipe::Recipe& recipe,
                             const std::vector<gui::MLNode>& nodes);

// The recordings worth hearing the steps on: the quietest one and the one with
// the most silence, where they are quiet or long enough to be found, then the
// first. Rows of the index, each once.
struct Pick {
    size_t row = 0;
    std::string label;  // "3, lucas": its first two groups, else its name
};
std::vector<Pick> PicksOf(const SoundIndex& index);
std::string LabelOf(const SoundIndex& index, size_t row);

// "1.31 s, -30.8 dB"; "1.31 s, silent".
std::string LengthAndLevel(double seconds, double rms);

// Why recording `row` sounds as it does after the steps, in a sentence or two.
// `kept_seconds`: its length after them.
std::string WhyText(const SoundIndex& index, size_t row, const AudioPreprocessingConfig& steps, double kept_seconds);

}  // namespace cyxwiz::sound_recipe
