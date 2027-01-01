#pragma once

// Local Debug's picked sample (TOFIX178 6.0b): item N of the graph's data,
// made by the batcher training builds for that data kind and prepared the way
// validation sees it (fixed steps, Normalize, the label form; no random
// augmentation), with the Data Split part it falls in.

#include "graph_compiler.h"
#include "graph_model.h"
#include "materialization_cache.h"
#include "training_input_preparation.h"

#include <cyxwiz/tensor.h>

#include <cstddef>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace cyxwiz {

namespace debug_prep { struct History; }
struct LabelPolicy;  // label_policy.h

struct Batch;

// Observed when Local Debug builds the same Arrow batchers as training.
// The partition counts cover the prepared table, not the trace preview window.
struct DebugTableSplit {
    int node_id = -1;
    int source_node_id = -1;
    size_t selected_index = 0;
    size_t train = 0;
    size_t validation = 0;
    size_t test = 0;
    std::string selected_part;
};

// Dimensions of the actual pipeline result used by the Arrow batcher. Never
// keep another table alive or replay a query against a preview of the input.
struct DebugPreparedTable {
    int node_id;
    int source_node_id;
    size_t selected_index;
    size_t rows;
    size_t columns;
};

struct DebugSample {
    std::optional<DebugPreparedTable> prepared_table;
    std::optional<DebugTableSplit> table_split;
    std::shared_ptr<const Batch> named_sample;
    Tensor features;
    Tensor labels;
    // "row 120 of reviews, validation"; empty when unavailable.
    std::string description;
    // Each item's name in its source ("cat.10599.jpg"; empty when it has
    // none) and the classes in label order (empty when unknown).
    std::vector<std::string> item_names;
    // Each item's number in its source, in batch order.
    std::vector<size_t> item_indices;
    std::vector<std::string> class_names;
    // The run's label policy of this data, as training makes it from the
    // Train part (its class weights reach the Local Debug step's loss); null
    // when the data reads no class label.
    std::shared_ptr<const LabelPolicy> label_policy;
    // Why the picked item cannot run (Local Debug then runs a synthetic sample
    // and says so); empty when it can.
    std::string unavailable;

    bool ok() const { return unavailable.empty(); }
};

inline constexpr size_t kDebugComparisonRows = 32;

struct DebugSampleRequest {
    bool capture_reference = false;  // layer capture only, never gallery sampling
    size_t index = 0;
    // Items index .. index + count - 1 as one batch (a layer capture's
    // "batch of 8", TOFIX178 6.1c); the picked item alone when the data ends
    // before them.
    size_t count = 1;
    // Spread the `count` items evenly over the whole data from `index`
    // (every total / count-th item; Top images, TOFIX178 6.3e) instead of
    // consecutive ones.
    bool spread = false;
    const std::vector<gui::MLNode>* nodes = nullptr;
    const std::vector<gui::NodeLink>* links = nullptr;
    // The project folders and prepared-data cache Train uses, for the data
    // steps before the Data Split.
    StepRunRoots roots;
    MaterializationCacheConfig cache_config;
    // Polled while the data is prepared (true stops).
    std::function<bool()> stop;
    debug_prep::History* preparation = nullptr;  // optional, owned by the debugger run
};

struct TrainingBatcherSet;
TrainingBatcherSet BuildDebugTableBatchers(TrainingConfiguration& config, int batch_size);

// Resolve the graph's prepared input and target for both Smoke and Local.
// Returns the reason if preparation failed. The caller owns a debug-only config.
std::string PrepareDebugTable(TrainingConfiguration& config, const DebugSampleRequest& request,
                              int* prepared_node = nullptr);

// `config` is reconciled to the data the sample comes from as Train
// reconciles it (label column, target, input width), so the model Local Debug
// builds from it reads the sample.
DebugSample MakeDebugSample(TrainingConfiguration& config, const DebugSampleRequest& request);

}  // namespace cyxwiz
