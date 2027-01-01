#pragma once

// What a graph does to sounds before its model reads them, at Compile: the steps
// on whole recordings (a Voice Activity, an Even Out the Level), then the
// feature node, then Normalize. Of an audio set those are the run's one chain of
// nodes; each Sound pin of a Data Loader has a chain of its own, which ends as
// LoaderPins::sounds.

#include "graph_compiler.h"

#include <functional>
#include <unordered_set>
#include <vector>

namespace cyxwiz {

// The link into `node`'s input `input`; null: not wired.
const gui::NodeLink* LinkInto(const gui::MLNode& node, size_t input, const std::vector<gui::NodeLink>& links);

// `link`, or when it comes from a step on whole recordings the link into that:
// where the recordings themselves come from.
const gui::NodeLink* PastRecordingSteps(const gui::NodeLink* link, const std::vector<gui::MLNode>& nodes,
                                        const std::vector<gui::NodeLink>& links);

// The feature nodes that read what the output pin `pin` gives, in link order
// (TOFIX251 251.14, Q15 R1). The steps on whole recordings between them are
// passed over: they give the same recordings.
std::vector<const gui::MLNode*> FeatureNodesAfter(int pin, const std::vector<gui::MLNode>& nodes,
                                                  const std::vector<gui::NodeLink>& links);
// Those of all pins of type Sound that `source` saves (a Data Loader). One the
// model does not read gives the frames that other pins count in; its output can
// stay unlinked.
std::vector<const gui::MLNode*> FeatureNodesOnSoundPins(const gui::MLNode& source, const std::vector<gui::MLNode>& nodes,
                                                        const std::vector<gui::NodeLink>& links);

// The steps on whole recordings that `feature` reads through, the first on the
// recordings first.
std::vector<const gui::MLNode*> RecordingStepsBefore(const gui::MLNode& feature, const std::vector<gui::MLNode>& nodes,
                                                     const std::vector<gui::NodeLink>& links);

// `sound.level->after_voice_activity`, when `node` is the Even Out the Level:
// whether it reads what a Voice Activity left.
void NoteLevelPlace(const gui::MLNode& node, const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links,
                    AudioPreprocessingConfig& sound);

// A run's order on an audio set is fixed (TOFIX251 251.10d, B1): the steps on
// whole recordings, the Audio Augmentation's steps on the waveforms, the feature
// node, Normalize on its features, then the masks. A node in another place is
// refused by name, saying where it goes.
void CheckAudioNodeOrder(TrainingConfiguration& config, const std::vector<gui::MLNode>& nodes,
                         const std::vector<gui::NodeLink>& links, const std::unordered_set<int>& training_path_ids);

// The same chain behind the pin `pin` of sounds of `loader`, which leaves by the
// output `pin_id`: into config.loader_pins.sounds, when a feature node reads the
// pin. `training_path_ids` are the nodes a run uses (empty: all); `read_step`
// reads one node's settings. What is wrong with the chain is an issue of `config`.
void ReadSoundSteps(const DataPin& pin, int pin_id, const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links,
                    const gui::MLNode& loader, const std::unordered_set<int>& training_path_ids,
                    const std::function<void(const gui::MLNode& step, TrainingConfiguration& into)>& read_step,
                    TrainingConfiguration& config);

}  // namespace cyxwiz
