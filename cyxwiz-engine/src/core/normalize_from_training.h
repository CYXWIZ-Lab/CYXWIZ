#pragma once

// Normalize from the training rows (TOFIX253 Part B, IMG-05): at the start of
// every run the mean and std are measured on the Train part of the Data Split
// only, the same values go to validation and test, and they are kept with the
// trained model (its checkpoints, as one of the run's fitted steps, and the
// .cyxmodel), so Run Test and a supplied test file (from the checkpoint) reuse
// them, and a resume or a warm start takes its checkpoint's; serving a
// .cyxmodel with them is TOFIX188's. A new run measures again.
//
//   images  - from the prepared images (Resize and the fixed steps done), as
//             Data Studio's Channel statistics measure them: one value or one
//             per channel (never per column: Compile refuses it);
//   tables  - from the Train rows as validation sees them before Normalize:
//             one value over every feature value, or one per feature column
//             (Each column, gap 20 of TOFIX270: columns in other units do not
//             share one scale; a constant column keeps std 1, as
//             scikit-learn's StandardScaler does).
// Audio has its own Train statistics (Per bin, fitted_step.h): Compile
// refuses this choice on audio, whose padding would count.

#include "fitted_step.h"
#include "graph_compiler.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <functional>
#include <string>
#include <vector>

namespace arrow {
class Table;
}  // namespace arrow

namespace cyxwiz {

class IBatcher;
class ParquetBackedDataset;

// The muted note under Per in Properties.
extern const char* const kNormalizeFromTrainingNote;

// The refusal for audio: its own statistics are fitted on the Train clips'
// real frames (Per bin); measured here, every clip's padding would count.
extern const char* const kNormalizeTrainingNotForAudio;

// Compile's refusal of Per: Each column on data that is not a table (`data`:
// "images", "text", ...); `images` adds Each channel to what to choose.
std::string NormalizeEachColumnNeedsTableWords(const std::string& data, bool images);

// One value on a table whose columns' spreads differ more than this (the
// largest column std over the smallest, constant columns left out: two orders
// of magnitude) gets a note that points to Each column
// (GraphPreprocessingConfig::norm_scale_note).
inline constexpr double kNormalizeColumnSpreadRatio = 100.0;

// One feature column of a table over the values read: their mean and
// population std, the smallest and largest, whether every one is a whole
// number, and how many there were.
struct ColumnSpread {
    double mean = 0.0, std = 0.0, low = 0.0, high = 0.0;
    bool whole = true;
    double count = 0.0;
};

// Columns of one kind (owner 2026-12-19, TOFIX270 gap 20 A): feature
// columns that share one range, such as an image kept as a table, one
// column per pixel. At least kOneKindMinColumns feature columns, and every
// one lies within 0..1, or every one holds whole numbers from 0 to 255. One
// mean and std fits them all; Each column would give a column that is almost
// always the same (a border pixel) a tiny std, so a rare value there becomes
// very large. A new Normalize on such a table stays at One value, and the
// spread note stays quiet. All or nothing: one other column (an id without
// a role) makes the table Mixed. Fewer columns are never one kind: a small
// table of whole numbers (an age beside 0/1 flags) is columns in other
// units.
enum class ColumnsKind { Mixed, UnitRange, Bytes };
inline constexpr size_t kOneKindMinColumns = 16;
ColumnsKind ColumnsOfOneKind(const std::vector<ColumnSpread>& columns);

// What to say about a table's feature columns, the same at the run start
// (the Train rows) and at Compile (a sample of the table): with One value,
// that the spreads differ past kNormalizeColumnSpreadRatio (constant columns
// left out; never on columns of one kind); with Each column (`per_column`),
// on columns of one kind, that One value fits them. "" when there is nothing
// to say. `names` name the columns ("column N" past them).
std::string NormalizeColumnsNote(const std::vector<ColumnSpread>& columns, const std::vector<std::string>& names,
                                 bool per_column);

// Compile's look at a table's feature columns before training (owner
// 2026-12-19, TOFIX270 gap 20 B): at most kColumnSampleValues values, rows
// spread evenly over the table (every k-th row), missing values skipped.
// Kept per dataset and feature columns while the table is loaded (a few at
// most): the same table and columns are not read again (by Compile, or by
// the new-node default: TableColumnSampleOf).
inline constexpr size_t kColumnSampleValues = 1000000;
// A table on disk (SampleParquetColumns): the sample's rows in at most this
// many slices spread evenly over the whole file, fewer (never under 4) when
// more would decompress more than kColumnSampleBytes.
inline constexpr int kColumnSampleSlices = 16;
inline constexpr int64_t kColumnSampleBytes = int64_t{64} << 20;
struct TableColumnSample {
    std::vector<std::string> names;
    std::vector<ColumnSpread> columns;
    size_t rows = 0;  // rows read
    size_t of = 0;    // rows in the table
};

// What a profile of a whole table measured for one column (Data Studio's
// Profile): `numeric` false for a column it gave no numbers for; `integer`
// for a whole-number type, so its values are whole; `std` the sample std
// (n - 1); `count` the values that are not missing.
struct ProfiledColumnFacts {
    std::string name;
    bool numeric = false, integer = false;
    double low = 0.0, high = 0.0, mean = 0.0, std = 0.0;
    size_t count = 0;
};
// Keeps a profile of `dataset` for the column check, tied to the table it was
// taken of (GraphTableIdentity when the profile started): the samplers below
// use it, rather than reading the rows, while that table is still loaded.
// It is used only when it settles the check: every feature column profiled
// as numbers with a finite range, mean and std, and the values' wholeness
// known where it matters (a decimal column within 0..255 leaves it unknown
// unless every column lies within 0..1); otherwise the rows are read.
void KeepProfiledColumns(const std::string& dataset, const std::weak_ptr<const void>& table,
                         std::vector<ProfiledColumnFacts> columns, size_t rows);

// Counts what the column check can read without a graph edit: a profile
// kept (KeepProfiledColumns) or a table a run of the steps before the Data
// Split made (KeepTrainingInputTable, held_training_input.h), each when it
// changes; and the samples, profiles and run tables of tables no longer
// held anywhere, which the generation drops when asked for (a table
// unloaded, or replaced by applying its Data Input again). The canvas's
// background compile mixes it into its revision, so its notes follow.
uint64_t ColumnCheckSourcesGeneration();
void ColumnCheckSourcesChanged();
// nullptr without a table, without columns, or when a column is not numbers.
std::shared_ptr<const TableColumnSample> SampleTableColumns(const std::string& dataset,
                                                            const std::shared_ptr<arrow::Table>& table,
                                                            const std::vector<std::string>& features);
// The same look at a table on disk (Parquet): at most kColumnSampleValues
// values, in up to kColumnSampleSlices slices of rows spread evenly over the
// whole file (ParquetBackedDataset::ReadSpreadValues: only the pages that
// hold a slice are decompressed); each column's lowest and highest value
// from the file's row-group statistics when it has them, so a rare value
// outside the rows read still counts. Kept as SampleTableColumns keeps its
// samples. With read_file false (the GUI thread), only a profile or a sample
// kept before: nullptr rather than reading the file.
std::shared_ptr<const TableColumnSample> SampleParquetColumns(const std::string& dataset,
                                                              const std::shared_ptr<ParquetBackedDataset>& file,
                                                              const std::vector<std::string>& features,
                                                              bool read_file = true);

// Whether the data can be measured from its training rows: the one check
// Compile and the run start share. Images and tables (in memory or on disk)
// can; audio, sparse features and sequence (token) batches cannot. "" when
// nothing says it cannot (data not loaded yet, batches that cannot be read
// back: the run start finds out from its batcher); else the refusal in words.
std::string NormalizeMeasureRefusal(DatasetStorageKind train_storage, bool sequence_batches, bool sparse_features);
// The refusal when the data cannot be measured, `why` in brackets.
std::string NormalizeCannotMeasureWords(const std::string& why);

// Measures the statistics on the Train part of `train` into `pre`
// (norm_mean / norm_std, or norm_channel_mean / norm_channel_std per channel
// or per column, the columns' names in norm_channel_names) and records what
// they were measured on; One value on a table whose columns' spreads differ
// past kNormalizeColumnSpreadRatio also sets norm_scale_note. False with
// `error` when the batcher cannot reach its Train items, the values do not
// vary (one value, each channel), or Each column meets batches that are not
// rows of feature columns.
bool MeasureNormalizationOnTrain(IBatcher& train, GraphPreprocessingConfig& pre, std::string& error);

// Gives a batcher the statistics in `pre` through its role transform (the one
// it reads with, Normalize's values replaced; set again before its first
// batch): one per channel to an image batcher, or one per column to a table
// batcher, when there are, else the one pair. Throws when the batcher has no
// role transform yet, or (a table batcher) the columns do not match its own.
void ApplyNormalization(const GraphPreprocessingConfig& pre, IBatcher& batcher);

// The measured statistics as kept with the model (checkpoint metadata,
// .cyxmodel); "" when `pre` holds none measured.
std::string NormalizationJson(const GraphPreprocessingConfig& pre);
// Puts statistics kept with a model back into `pre` (Normalize from the
// training rows, measured). False with `error` when the text is not such
// statistics.
bool RestoreNormalization(const std::string& json, GraphPreprocessingConfig& pre, std::string* error = nullptr);

// The measured statistics as the run's fitted step (kNormalizeTrainingStatistics),
// kept with its checkpoints; nullopt when `pre` holds none measured.
std::optional<FittedStep> NormalizationStep(const GraphPreprocessingConfig& pre);
// Puts such a step back into `pre`. False with `error` when it is not one.
bool RestoreNormalization(const FittedStep& step, GraphPreprocessingConfig& pre, std::string* error = nullptr);

// Run Test (a supplied test file too) takes the values the model was trained
// with (`trained`, kept with it) into `config`, never measuring again. "" when
// ready; why not when `config` measures from the training rows and the model
// kept no measured values.
std::string TakeTrainedNormalization(const GraphPreprocessingConfig& trained, GraphPreprocessingConfig& config);

// What Properties shows for a Normalize node that measures from the training
// rows: the values the last run used, or the card before the first run.
// Properties lists this many of the last run's rows; a table with more
// columns says how many more and opens the rest in a scrolled list.
inline constexpr size_t kNormalizeRunRowsShown = 12;
struct NormalizeRunView {
    bool measured = false;
    std::vector<std::array<std::string, 3>> rows;  // channel or column, mean, std ("All values" for one pair)
    std::string more;    // "and 772 more columns" past kNormalizeRunRowsShown rows; "" when all are listed
    std::string footer;  // "from 20,000 training images of 25,000 · run of 2026-12-10 14:02"
    std::string note;    // the run's norm_scale_note (One value on columns of other spreads)
    std::string card;    // before the first run
};
// `last_run`: the active model's preprocessing (null when none); `node_id`:
// the Normalize node shown; `images`: it sits on images (the card says how
// long measuring takes).
NormalizeRunView BuildNormalizeRunView(const GraphPreprocessingConfig* last_run, int node_id, bool images);

}  // namespace cyxwiz
