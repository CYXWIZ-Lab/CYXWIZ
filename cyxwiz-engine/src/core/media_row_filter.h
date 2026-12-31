#pragma once

// The Row Filters of a graph that trains on recordings or pictures. There is
// no table to filter: a condition is about the set's index, which has a row for
// every file (its length, level, speaker, width ...), and the files it does not
// keep are in no part of the split. The Data Input stays what trains, and what
// was prepared of the set stays as it is: another condition prepares nothing
// again. As a Quality Analyzer leaves pictures out.

#include "data_registry.h"
#include "graph_model.h"

#include <optional>
#include <string>
#include <vector>

namespace cyxwiz {

struct GraphAudioClips;
struct TrainingConfiguration;

// Whether `node` reads a Data Input's recordings or pictures, through nothing
// but steps that leave files out: then it is one of them.
bool ReadsMediaFiles(const gui::MLNode& node, const std::vector<gui::MLNode>& nodes,
                     const std::vector<gui::NodeLink>& links);

// The Row Filters on the way from a Data Input to `reader`'s input `pin_id`,
// the Data Input's first; none when another step is on the way.
std::vector<const gui::MLNode*> MediaRowFiltersInto(const gui::MLNode& reader, int pin_id,
                                                    const std::vector<gui::MLNode>& nodes,
                                                    const std::vector<gui::NodeLink>& links);

// Runs `filters` on the index of config.dataset_name: config.row_filters says
// what each did, and what they leave out is added to config.excluded_files.
// What is wrong becomes an issue of its node.
void CompileMediaRowFilters(const std::vector<const gui::MLNode*>& filters, TrainingConfiguration& config);

// The clips of config.dataset_name as a run of `config` reads them; nothing when
// it leaves none out, or the set is not one of recordings.
std::optional<GraphAudioClips> ClipsWithoutExcludedFiles(const TrainingConfiguration& config);

// `files` with `more`, each once.
void AddExcludedFiles(std::vector<std::string>& files, const std::vector<std::string>& more);

// The recordings a run of `config` reads: the ones it leaves out cannot be
// used, as if the set had said so. Rows, classes and fingerprint stay, so row
// numbers and the prepared set do too. `entry` itself when none are left out or
// it is not the set the run trains on.
DataRegistry::AudioDatasetEntry WithoutExcludedFiles(DataRegistry::AudioDatasetEntry entry, const std::string& dataset,
                                                     const TrainingConfiguration& config);

}  // namespace cyxwiz
