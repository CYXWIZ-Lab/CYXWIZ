#pragma once

// What a Data Loader says about its rows and batches beyond batch_size,
// shuffle, seed, drop_last and class balancing: one place for the names of
// the settings, their limits and their words, for every type of data. Each is
// off in its default, and a saved graph that lacks a setting trains as before,
// row for row.

#include <map>
#include <string>

namespace cyxwiz {

struct LoaderSettings {
    // The Train rows a run reads. Share: the same rows every epoch, drawn from
    // the loader's seed (by class when the classes are known). OneBatch: one
    // batch of rows, again and again, the check that a model can learn at all.
    // Validation and Test keep their rows.
    enum class Rows { All, Share, OneBatch };
    Rows rows = Rows::All;
    double rows_share = 0.1;  // of the Train rows, above 0 and at most 1; read with Rows::Share

    // Rows of about the same length share a batch (sounds, texts, number
    // lists), so less of it is filler. Changes nothing for rows of one size.
    bool similar_lengths = false;
    // A number column: how often a row is drawn, against the others (0 never).
    // The epoch keeps its length. Empty: none.
    std::string weight_column;
    // So many rows of each class in a batch, for losses that compare rows of a
    // class; batch_size / rows_per_class classes a batch. 0: as they come.
    int rows_per_class = 0;
    // Each row this many times in a batch, changed differently by the graph's
    // random steps; batch_size counts the rows, not the views.
    int views_per_row = 1;

    // Length: a batch takes rows until its padded length (rows x the longest)
    // would pass batch_length, counted in the longest part's own unit (seconds
    // of sound, tokens of text), and never more than batch_size rows.
    enum class CountBy { Rows, Length };
    CountBy batch_by = CountBy::Rows;
    double batch_length = 0.0;

    int batches_per_epoch = 0;      // 0: every row once
    int validation_batch_size = 0;  // Validation and Test; 0: batch_size
    int stop_after_steps = 0;       // optimizer steps of the run; 0: no limit
    int stop_after_minutes = 0;     // training time of the run; 0: no limit

    int ValidationBatchSize(int batch_size) const { return validation_batch_size > 0 ? validation_batch_size : batch_size; }
    // A setting that changes which rows make a batch is on (the others only
    // say how many batches are read).
    bool ChangesBatches() const {
        return rows != Rows::All || similar_lengths || !weight_column.empty() || rows_per_class > 0 || views_per_row > 1 ||
               batch_by == CountBy::Length;
    }
    bool operator==(const LoaderSettings&) const = default;
};

// The settings' names in a graph file.
namespace loader_keys {
inline constexpr const char* kRowsToUse = "rows_to_use";  // all | share | one_batch
inline constexpr const char* kRowsShare = "rows_share";
inline constexpr const char* kSimilarLengths = "similar_lengths";
inline constexpr const char* kWeightColumn = "weight_column";
inline constexpr const char* kRowsPerClass = "rows_per_class";
inline constexpr const char* kViewsPerRow = "views_per_row";
inline constexpr const char* kBatchBy = "batch_by";  // rows | length
inline constexpr const char* kBatchLength = "batch_length";
inline constexpr const char* kBatchesPerEpoch = "batches_per_epoch";
inline constexpr const char* kValidationBatchSize = "validation_batch_size";
inline constexpr const char* kStopAfterSteps = "stop_after_steps";
inline constexpr const char* kStopAfterMinutes = "stop_after_minutes";
}  // namespace loader_keys

// A setting's name on the screen ("Stop after steps"), or the key of another.
std::string LoaderSettingName(const std::string& key);

// The settings of a Data Loader's `parameters`; a missing one keeps its
// default. `error` names the first value that is not one (and is empty
// otherwise): the caller refuses the graph, never a run on a setting read as
// something else.
LoaderSettings ReadLoaderSettings(const std::map<std::string, std::string>& parameters, std::string& error);

// Two settings that cannot both hold, in a sentence, or "": class balancing
// with a weight column (both say how often a row is drawn), a weight column
// or balancing with rows per class, a batch by length without a length, rows
// per class that do not fit the batch.
std::string LoaderSettingsConflict(const LoaderSettings& settings, bool balances_classes, int batch_size);

}  // namespace cyxwiz
