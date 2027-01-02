#include "graph_sounds.h"

#include "arrow_dataset.h"
#include "graph_compiler_dataset_hooks.h"
#include "run_pins.h"
#include "sample_parts.h"
#include "sound_index.h"
#include "sound_reader.h"  // kNoName
#include "training_batcher_setup.h"

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace cyxwiz {

namespace {

// The pin that gives the sounds of `column`; null: none that is read does.
const DataPin* PinOfColumn(const TrainingConfiguration& config, const std::string& column) {
    for (const DataPin& pin : config.loader_pins.pins)
        if (!pin.columns.empty() && pin.columns.front() == column && config.loader_pins.SoundsOf(pin.name)) return &pin;
    return nullptr;
}

// Each recording's parts, a bit each: of the rows of the table that name it.
std::vector<uint8_t> PartsNaming(const TrainingConfiguration& config, const std::string& dataset, const SoundIndex& index) {
    const auto loaded = GraphArrowDataset(dataset);
    const auto table = loaded ? loaded->GetArrowTable() : nullptr;
    if (!table || !index.file_of_row || index.file_of_row->size() != static_cast<size_t>(table->num_rows()))
        throw std::runtime_error("the table '" + dataset + "' is not loaded, or was loaded again");
    const std::vector<int8_t> of_row = RunRowParts(config, table, config.dataset_roles.train.label_column);
    std::vector<uint8_t> parts(index.Count(), 0);
    for (size_t row = 0; row < of_row.size(); ++row) {
        const uint32_t file = (*index.file_of_row)[row];
        if (of_row[row] >= 0 && of_row[row] <= 2 && file < parts.size() && index.manifest->rows[file].Usable())
            parts[file] |= static_cast<uint8_t>(1u << of_row[row]);
    }
    return parts;
}

}  // namespace

GraphSounds SoundsOfGraph(const TrainingConfiguration& config, const std::string& dataset, const std::string& column) {
    GraphSounds sounds;
    if (column.empty()) {
        if (config.loader_pins.sounds.empty() && !PartsKey(config, dataset).empty()) {
            sounds.features = &config.audio_preprocessing;
            sounds.scaled = config.preprocessing.has_normalization;
        }
        return sounds;
    }
    if (config.loader_pins.set_name != dataset) return sounds;
    if (const DataPin* pin = PinOfColumn(config, column)) {
        sounds.features = &config.loader_pins.SoundsOf(pin->name)->features;
        sounds.pin = pin->name;
        sounds.scaled = config.preprocessing.has_normalization && config.preprocessing.norm_part == pin->name;
    }
    return sounds;
}

std::string SoundColumnToShow(const TrainingConfiguration& config, const std::string& indexed) {
    if (PinOfColumn(config, indexed)) return indexed;
    for (const DataPin& pin : config.loader_pins.pins)
        if (!pin.columns.empty() && config.loader_pins.SoundsOf(pin.name)) return pin.columns.front();
    return {};
}

std::string SoundPartsKey(const TrainingConfiguration& config, const std::string& dataset, const std::string& column) {
    if (!SoundsOfGraph(config, dataset, column).features) return {};
    if (column.empty()) return PartsKey(config, dataset);
    if (config.training_data_needs_pipeline_run) return "after the steps";
    // What RunRowParts divides the rows by, and the losses whose reading of the
    // label says how Stratified shares it.
    const SplitPartitionOptions split = SharedSplitOptions(config, config.dataset_roles.train.label_column, "Data Studio");
    std::string key = PartsKey(config, config.dataset_name) + '\n' + split.label_column + '\n' + split.stratify_column + '\n' + split.group_column;
    for (const CompiledLoss& loss : config.losses)
        key += '\n' + loss.target_part + (loss.continuous ? " numbers " : " classes ") + std::to_string(static_cast<int>(loss.type));
    return key;
}

std::optional<samples::Category> PartsOfSounds(const TrainingConfiguration& config, const std::string& dataset, const SoundIndex& index,
                                               std::unordered_set<size_t>* left_out) {
    if (left_out) left_out->clear();
    const AudioManifest& manifest = *index.manifest;
    if (!SoundsOfGraph(config, dataset, index.column).features) return std::nullopt;
    if (!index.column.empty()) {
        if (config.training_data_needs_pipeline_run) return std::nullopt;
        std::vector<uint8_t> naming;
        try {
            naming = PartsNaming(config, dataset, index);
        } catch (const std::exception&) {
            return std::nullopt;  // Compile and Train say why
        }
        samples::Category parts;
        parts.name = "part";
        parts.values = {"train", "validation", "test"};
        parts.of_row.reserve(naming.size());
        for (const uint8_t of : naming) parts.of_row.push_back(of == 0 ? -1 : of == 1 ? 0 : of == 2 ? 1 : of == 4 ? 2 : 3);
        if (std::find(parts.of_row.begin(), parts.of_row.end(), 3) != parts.of_row.end()) parts.values.push_back("several parts");
        return parts;
    }
    std::vector<size_t> usable = manifest.UsableRows();
    if (dataset == config.dataset_name && !config.excluded_files.empty()) {
        const std::unordered_set<std::string> files(config.excluded_files.begin(), config.excluded_files.end());
        std::erase_if(usable, [&](size_t row) {
            const bool out = files.contains(manifest.rows[row].path);
            if (out && left_out) left_out->insert(row);
            return out;
        });
    }
    return PartsOfSamples(config, dataset, usable, manifest.Labels(), manifest.Groups());
}

std::vector<size_t> TrainSoundsOfTable(const TrainingConfiguration& config, const std::string& dataset, const SoundIndex& index) {
    const std::vector<uint8_t> naming = PartsNaming(config, dataset, index);
    std::vector<size_t> train;
    for (size_t file = 0; file < naming.size(); ++file)
        if (naming[file] & 1u) train.push_back(file);
    return train;
}

}  // namespace cyxwiz
