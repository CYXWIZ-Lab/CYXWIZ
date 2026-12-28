#pragma once

// The path of a sequence along the edges of a graph that branches (TOFIX251
// 251.20a): for every layer, whether its input is a sequence's steps, whose
// steps they are, and what the 1-D windows (Conv1D, Max / Avg Pool 1D) between
// that sequence and the layer make of its length. Two layers side by side each
// have their own path, so nothing is read from the order of config.layers. A
// chain has paths, from layer to layer, when its 1-D layers form no Conv1D
// section (RunsOnSequencePaths in sequence_conv_section.h).

#include "graph_compiler.h"

#include <cyxwiz/sequence_lengths.h>

#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace cyxwiz {

// The steps left of a row of L steps after some windows, in closed form:
// floor((L + add) / stride) from `shortest` steps on, 0 below it. It is
// SequenceLengthAfterWindow of each window in turn. Two paths keep the same
// steps of every row exactly when their rules are equal.
struct SequenceLengthRule {
    int64_t add = 0;
    int64_t stride = 1;
    int64_t shortest = 1;  // the shortest row that keeps a step

    // This rule with one more window after it. Throws std::invalid_argument
    // for invalid window dimensions or a composed rule outside int64.
    SequenceLengthRule After(const SequenceWindow& window) const;
    size_t StepsOf(size_t length) const;
    bool KeepsEveryLength() const { return *this == SequenceLengthRule{}; }
    bool operator==(const SequenceLengthRule&) const = default;
};

// A window on a path and its layer (index into config.layers).
struct SequencePathWindow {
    SequenceWindow window;
    size_t layer = 0;
};

// What reaches one input, or leaves one node.
struct SequencePath {
    bool steps = false;       // [N, steps, features], one vector a step
    // The steps last came from a Conv1D or a 1-D pool (through activations,
    // Dropout, Batch Norm and merges): Flatten writes them channel by channel
    // and Batch Norm normalises each channel, as torch does on [N, C, L].
    bool conv_steps = false;
    // Whose steps the first sample axis is: the output pin of the part they
    // began at (a source with named parts; a Length Regulator's frames count
    // as their part's), kModelInput for the model's one input. Empty: the
    // axis is no sequence's.
    std::optional<int> origin;
    static constexpr int kModelInput = -1;
    size_t longest = 0;       // that sequence's longest row; 0 while it is not known
    SequenceLengthRule rule;  // from that sequence's length to the steps here
    // The windows of the rule, in order. One that keeps every length (padding
    // 'same', stride 1) is left out: it changes nothing a reader masks by.
    std::vector<SequencePathWindow> windows;

    // `windows` as a module's SetLengthWindows takes them.
    std::vector<SequenceWindow> LengthWindows() const;
};

// Two inputs of a merge that begin at the same sequence and keep different
// steps of it. Equal step counts at the longest row are no proof: a kernel 3,
// stride 2, padding 1 beside a pool of 2, stride 2 gives 4 and 4 steps of 8,
// and 4 and 3 of 7.
struct SequenceMergeDifference {
    int merge_node = -1;
    SequencePath first, second;
    int first_node = -1, second_node = -1;  // the nodes that feed the merge
    size_t length = 0;  // a row length where they differ, the longest there is
};

struct SequencePaths {
    std::vector<SequencePath> inputs;       // what reaches each layer (its first input)
    std::map<int, SequencePath> outputs;    // what leaves each plan node, by its id
    std::vector<SequenceMergeDifference> differences;
    std::optional<size_t> invalid_window;  // first layer whose length rule cannot be represented
};

// Follows the compiled plan's edges in its run order, or a chain's layers.
// Pure. `inputs` holds empty paths for a chain that does not run on them, and
// for a graph without a plan.
SequencePaths ResolveSequencePaths(const TrainingConfiguration& config);

// The refusal of such a merge, naming both layers and the steps they keep.
std::string SequenceMergeRefusal(const TrainingConfiguration& config, const SequenceMergeDifference& difference);

// The sample shape an edge of the plan carries, where the compiler recorded
// it; nullptr otherwise.
const std::vector<size_t>* CompiledEdgeShape(const TrainingConfiguration& config, const CompiledGraphEdge& edge);

}  // namespace cyxwiz
