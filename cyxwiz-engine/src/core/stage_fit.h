#pragma once

// What can be said of a layer stack before it is cut into stages for several
// machines: where it may be cut, and which parts this machine has the memory for.
// With that from every machine of a job, its cut can be chosen for them.

#include "model_memory_estimate.h"

#include <cstddef>
#include <functional>
#include <string>
#include <vector>

namespace cyxwiz {

struct TrainingConfiguration;

// A compiled layer before which the model may be cut.
struct StageCut {
    size_t layer = 0;
    size_t elements_per_row = 0;  // of the output that crosses there; its gradient comes back in the same size
    // What a batch is cut by when this is the job's last cut (PiecesOfBatch): the
    // number asked for, or 1 when a part before it cannot work in pieces.
    size_t pieces = 1;

    bool operator==(const StageCut&) const = default;
};

// Every such layer, in order. Empty, with why in `error`, when there is none: what
// ModelStage::StageProblem says of the first.
std::vector<StageCut> StageCutsOf(const TrainingConfiguration& config, size_t pieces, std::string& error);

// The parts of the model that fit, by where they begin: [0] at the model's first
// layer, [i] at cuts[i - 1].
struct StageFit {
    struct From {
        // The cut up to which every part from here fits: the part that ends at it and
        // all the shorter ones. The first layer itself when not even the shortest does.
        size_t up_to = 0;
        bool to_the_end = false;  // the part from here to the model's last layer fits

        bool operator==(const From&) const = default;
    };
    std::vector<From> from;

    bool operator==(const StageFit&) const = default;
};

// whole: every layer of `config` (ReadModelLayers without a stage). fits: this
// machine's answer to a part's estimate. A longer part is not asked about once one
// has not fitted: the memory grows with the part, except for small steps down where
// the optimizer changes its way of stepping and where the last stage, which
// keeps no inputs, begins. So no part is said to fit that was not asked about.
StageFit FindStageFit(const TrainingConfiguration& config, const ModelLayers& whole, const std::vector<StageCut>& cuts,
                      size_t pieces, const std::function<bool(const ModelMemoryEstimate&)>& fits);

}  // namespace cyxwiz
