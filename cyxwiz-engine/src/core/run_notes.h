#pragma once

// What a run says about itself beside its figures, in the words the console,
// the Dashboard, the run's record and the dialogs share.

#include "loader_sample.h"
#include "loader_settings.h"

#include <map>
#include <string>

namespace cyxwiz {

// The settings that are not at their default, by their names in a graph file
// (ReadLoaderSettings gives them back).
std::map<std::string, std::string> ChangedLoaderSettings(const LoaderSettings& settings);

// The first setting that is on and chooses which rows make a batch, by its name
// on screen; null when each Train row comes once an epoch, batch_size a batch.
const char* SettingThatChoosesRows(const LoaderSettings& settings);

// Why the scores of a run with these settings are not its model's ("A try on
// 10% of the Train rows. ..."); "" for a run that reads every Train row.
std::string TryRunNote(const LoaderSettings& settings);

// How long the model waited for its batches (`share` of the training time, 0
// to 1) and, when that costs time, what would make them sooner: `made` is how
// the run's last batch was made, `can_be_ahead` whether Prefetch acts on this
// data, `most_workers` what this computer allows (GetDefaultNumWorkers).
// Below 0 (not measured): "".
std::string DataWaitWords(double share, const LoaderSample& made, bool can_be_ahead, int most_workers);

}  // namespace cyxwiz
