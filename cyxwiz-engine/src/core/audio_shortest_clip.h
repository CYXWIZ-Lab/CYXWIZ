#pragma once

// Whole clip mode with a Conv1D section on the clips (TOFIX251 251.10d audit
// 1): each clip keeps its own steps through the section's windows, the shapes
// take the longest recording, and the shortest must keep a step through every
// window. A clip left with none pools to 0, and a batch of such clips alone (a
// last batch, batch size 1, Local Debug, a wired Validation or Test set)
// cannot run at all. One walk for every set that a run reads: Compile asks it
// for the training dataset and for each dataset wired to the Data Split, and
// the audio recipe asks it again for a wired set that was loaded or replaced
// after the compile. Token rows keep their rule (a row shorter than the
// windows pools to 0).

#include "graph_compiler.h"
#include "sequence_conv_section.h"

#include <cstdint>
#include <optional>
#include <string>

namespace cyxwiz {

// The recordings of one audio set, in samples at its rate.
struct AudioSetLengths {
    int sample_rate = 0;
    int64_t shortest = 0;  // the shortest usable recording (0: not known)
    int64_t longest = 0;   // the longest usable recording
};

// The first layer of the section that leaves the set's shortest recording no
// step, and the refusal to give on it.
struct ShortClipRefusal {
    size_t layer = 0;  // index into config.layers
    std::string message;
};

// The refusal for `lengths` through `section`, or nothing when the shortest
// recording keeps a step (or the run is not Whole clip audio with a section on
// the clips). A recording's steps at the section's input are its frames (one
// under the feature node's minimum is padded to it, as the batches pad it) or
// its samples. `set` names the dataset and its part in the message, as
// "'digits' (the training dataset)" or "'digits_val' (wired as validation)".
std::optional<ShortClipRefusal> RefuseShortestClip(const TrainingConfiguration& config,
                                                   const SequenceConvSection& section, const AudioSetLengths& lengths,
                                                   const std::string& set);

// The same for a compiled configuration, its section resolved again (nothing
// when it has none or the section is refused: Compile reports that).
std::optional<ShortClipRefusal> RefuseShortestClip(const TrainingConfiguration& config, const AudioSetLengths& lengths,
                                                   const std::string& set);

}  // namespace cyxwiz
