#pragma once

// What exported code does with the Data Loader's settings of loader_settings.h
// and class balancing. A whole training script (a CSV, recordings) reads every
// Train row once an epoch in plain batches, so it refuses a graph that asks for
// other rows; every other setting that is on is named at the top of the code.

#include "run_notes.h"

#include <nlohmann/json.hpp>

#include <map>
#include <string>

namespace cyxwiz {

// Why a training script cannot make the batches of a Data Loader with these
// `parameters`; "" when it can.
inline std::string ExportedBatchesRefusal(const std::map<std::string, std::string>& parameters) {
    std::string error;
    const LoaderSettings settings = ReadLoaderSettings(parameters, error);
    if (!error.empty()) return "Data Loader: " + error + ".";
    const char* setting = SettingThatChoosesRows(settings);
    if (!setting && settings.batches_per_epoch > 0) setting = "Batches an epoch";
    return setting ? "An exported script reads every Train row once an epoch, and the Data Loader's " + std::string(setting) +
                         " asks for something else. Turn it off, or train in Studio."
                   : std::string();
}

// The settings the code does not apply, as a line of comment; "" when there is none.
inline std::string LoaderSettingsComment(const std::map<std::string, std::string>& parameters) {
    std::string error;
    auto on = ChangedLoaderSettings(ReadLoaderSettings(parameters, error));
    // On in every new Data Loader, and only about how much of a batch is filler.
    on.erase(loader_keys::kSimilarLengths);
    for (const char* key : {"balance_classes", "weighted_sampler", "oversample", "undersample"})
        if (const auto it = parameters.find(key); it != parameters.end() && it->second == "true") on[key] = "true";
    std::string line;
    // Quoted: a column's name can hold anything, a new line too.
    for (const auto& [name, value] : on)
        line += (line.empty() ? "" : ", ") + name + " = " +
                nlohmann::json(value).dump(-1, ' ', true, nlohmann::json::error_handler_t::replace);
    return line.empty() ? line : "# Settings of the graph's Data Loader that this code does not apply: " + line + "\n";
}

}  // namespace cyxwiz
