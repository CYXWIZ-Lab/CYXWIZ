#pragma once

// What the open graph makes of the recordings of a data set, for the pages of
// Data Studio: those of a loaded set, or those that a column of a table names
// (sound_index_service.h), which a pin of its Data Loader gives.

#include "graph_compiler.h"
#include "sample_gallery_presentation.h"

#include <cstddef>
#include <optional>
#include <string>
#include <unordered_set>
#include <vector>

namespace cyxwiz {

struct SoundIndex;

struct GraphSounds {
    // What is done to them before the model or a loss reads them, in the
    // configuration asked about; null: the graph does not read them.
    const AudioPreprocessingConfig* features = nullptr;
    bool scaled = false;  // by the graph's Normalize
    std::string pin;      // of the Data Loader that gives them; empty: a set's, or not read
};
// `column`: of a table, the one that names them (SoundColumnOf); empty: a set.
GraphSounds SoundsOfGraph(const TrainingConfiguration& config, const std::string& dataset, const std::string& column);

// The column whose sounds' steps are shown, of a table: `indexed` when the graph
// reads it, else the first that gives sounds. Empty: no pin of the graph does.
std::string SoundColumnToShow(const TrainingConfiguration& config, const std::string& indexed);

// What of `config` the parts below follow from: another key, other parts. Empty
// when the graph does not read the recordings.
std::string SoundPartsKey(const TrainingConfiguration& config, const std::string& dataset, const std::string& column);

// The part of the graph's split each recording of the index of `dataset` is in,
// as a category of Explore > Samples; of a table's, the rows that name it: a
// recording in rows of several parts says so. None when the graph does not read
// them, or steps before the Data Split make its rows, which only a run does.
// `left_out` gets the recordings that a step of the graph leaves out of them.
std::optional<samples::Category> PartsOfSounds(const TrainingConfiguration& config, const std::string& dataset, const SoundIndex& index,
                                               std::unordered_set<size_t>* left_out = nullptr);

// The recordings that a run measures Normalize's values on: those that the
// Train rows of the table `dataset` name, ascending. Throws when the table
// cannot be divided.
std::vector<size_t> TrainSoundsOfTable(const TrainingConfiguration& config, const std::string& dataset, const SoundIndex& index);

}  // namespace cyxwiz
