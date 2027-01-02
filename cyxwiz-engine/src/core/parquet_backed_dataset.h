#pragma once

#include <arrow/api.h>
#include <arrow/io/api.h>
#include <parquet/arrow/reader.h>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>
#include "csv_ingestion_options.h"

namespace cyxwiz {

/**
 * ParquetBackedDataset - Disk-backed tabular dataset for larger-than-RAM use.
 *
 * Wraps a Parquet file on disk and reads it lazily via memory-mapped I/O.
 * Row groups are fetched on demand (not materialized up front), so the
 * in-memory footprint is bounded by the OS page cache, not the file size.
 * Used by ArrowDatasetBatcher's streaming training path for datasets that
 * won't fit in RAM.
 *
 * Intentionally a separate class from ArrowDataset so the two loading
 * strategies stay explicit at call sites. Both types are registered in
 * DataRegistry and the batcher picks which one it needs to read from.
 *
 * Typical flow:
 *   1. Caller picks a Parquet file path (either a user-chosen file or the
 *      output of CsvToParquet when a CSV is too big to fit in RAM).
 *   2. Open() creates a MemoryMappedFile on it and builds a FileReader.
 *   3. Training time: batcher calls ReadRowGroup(i) for each row group
 *      in a shuffled order, iterating within each one.
 */
class ParquetBackedDataset {
public:
    /**
     * Open an existing Parquet file.
     * Returns nullptr on failure (bad path, corrupt file, missing module).
     */
    static std::shared_ptr<ParquetBackedDataset> Open(const std::string& path,
                                                        const std::string& name);

    /**
     * Compute the canonical cache path for a given CSV file. The result is
     * stable per-CSV-path: the same absolute CSV path always maps to the
     * same cache file, different CSVs map to different files. Creates any
     * missing parent directories.
     *
     * Layout: <system_temp>/cyxwiz/cache/<basename>_<pathhash>.parquet
     */
    static std::string GetCacheFilePath(
        const std::string& csv_path,
        const std::string& parser_signature = {},
        const std::string& cache_directory = {});

    /**
     * Return the cache directory path used by GetCacheFilePath. Exposed so
     * cache hygiene code (PruneCache) and diagnostics can locate the dir
     * without duplicating the layout logic.
     */
    static std::string GetCacheDir();

    /**
     * Walk the cache directory and remove cache files that:
     *   - have mtime older than max_age_days (mtime-based expiry), OR
     *   - exceed the total size cap (LRU eviction by mtime, oldest first).
     *
     * Files that fail to delete (e.g. Windows mmap-locked) are silently
     * skipped — the next prune will retry. Safe to call from a worker
     * thread; uses only filesystem operations.
     *
     * Defaults: 10 GB total cap, 30-day mtime expiry. The defaults are
     * deliberately generous for ML datasets and conservative on age, so
     * users don't get surprise cache wipes between sessions.
     */
    static void PruneCache(size_t max_total_bytes = 10ULL * 1024 * 1024 * 1024,
                            int max_age_days = 30);

    // A temporary name next to `path`, unique to this thread and moment
    // (<path>.tmp.<thread>.<ticks>): two loads writing the same cache file at
    // once each write their own and rename it into place. PruneCache removes
    // the ones a crash left behind.
    static std::string UniqueTempPath(const std::string& path);

    /**
     * Check whether an existing cache file is still valid for a given CSV
     * source. Returns true if the cache exists and its mtime is >= the
     * CSV's mtime. Returns false if the cache is missing or stale.
     */
    static bool IsCacheFresh(const std::string& csv_path, const std::string& cache_path);

    /**
     * Stream a CSV file through to a Parquet cache. Memory usage stays
     * bounded to one CSV batch at a time (via arrow::csv::StreamingReader),
     * so this can convert files much larger than available RAM.
     *
     * Uses Snappy compression by default — fast to encode/decode and
     * typically 3-5x smaller than the source CSV on numeric data.
     *
     * Returns true on success. On failure, the output file is left in an
     * indeterminate state and the caller should delete it if they need
     * a clean re-run.
     */
    static bool ConvertCsvToParquet(const std::string& csv_path,
                                     const std::string& parquet_path,
                                     bool has_header = true,
                                     char delimiter = ',',
                                     int skip_rows = 0,
                                     int64_t max_rows = 0,
                                     const std::vector<std::string>& missing_value_tokens =
                                         DefaultTabularMissingValueTokens(),
                                     const std::vector<std::string>& selected_columns = {},
                                     char decimal_point = '.',
                                     bool use_threads = true,
                                     const CsvProgressCallback& progress_callback = {},
                                     char quote_char = '"',
                                     const CsvSourceObserver* source_observer = nullptr,
                                     const std::vector<std::string>& as_written = {},
                                     std::string* problem = nullptr);  // CsvProblemText, on failure

    /**
     * Read a single row group as an in-memory Arrow Table.
     * The batcher calls this lazily and discards the result after draining.
     */
    std::shared_ptr<arrow::Table> ReadRowGroup(int row_group_idx) const;

    /**
     * Read a subset of row groups and concatenate. Useful for batch-level
     * prefetch where one logical batch straddles row group boundaries.
     */
    std::shared_ptr<arrow::Table> ReadRowGroups(const std::vector<int>& indices) const;

    // One whole column (e.g. the label column for its class vocabulary);
    // nullptr when missing or unreadable.
    std::shared_ptr<arrow::ChunkedArray> ReadColumn(const std::string& name) const;

    // One column of one row group (a pass over a column a row group at a
    // time); nullptr when missing or unreadable.
    std::shared_ptr<arrow::ChunkedArray> ReadRowGroupColumn(int row_group_idx, const std::string& name) const;

    // Up to max_values distinct values of a column as text, in the order
    // met; reads a row group at a time and stops once it has them.
    std::vector<std::string> FirstDistinctValues(const std::string& name, size_t max_values) const;

    // The whole table (an admitted step's input, TOFIX154).
    std::shared_ptr<arrow::Table> ReadAll() const;

    // About max_rows rows from row groups spread evenly over the file (a
    // plot of a table on disk): fast, and it spans the whole file.
    std::shared_ptr<arrow::Table> ReadSpreadRowGroups(int64_t max_rows) const;

    // About max_rows rows of `columns` in up to max_slices slices spread
    // evenly over the whole file, the last one ending at its last row, read
    // through the Parquet column readers on a reader of their own (this
    // dataset's reader and its lock are not used). A page that holds no
    // slice is passed over without being decompressed. Fewer slices when
    // more would decompress more than max_bytes, estimated from the column
    // chunks' sizes (pages of at most 1 MiB), but never fewer than 4 (or
    // max_slices): a wide file then decompresses what 4 slices cost.
    // visit(column, value) gets every value that is not empty, in file
    // order. Returns the rows read, or -1 when a column is not a top-level
    // column of plain numbers (integers, floats, half floats, booleans; not
    // decimals, texts or nested) or the file cannot be read.
    int64_t ReadSpreadValues(const std::vector<std::string>& columns, int64_t max_rows, int max_slices,
                             int64_t max_bytes, const std::function<void(size_t, double)>& visit) const;

    // Each of `columns`' lowest and highest value over the whole file, from
    // the row-group statistics the writer stored: no data is read, in one
    // pass over the metadata read at Open, without the reader's lock.
    // known[c] is 0 when a row group where the column has values holds no
    // finite min / max for it, or the column is not a top-level column of
    // plain numbers (decimals, texts, nested); a group where it is empty in
    // every row adds nothing.
    void ColumnRanges(const std::vector<std::string>& columns, std::vector<double>& low, std::vector<double>& high,
                      std::vector<uint8_t>& known) const;

    // Write the selected columns of a Parquet file to another Parquet file,
    // one row group at a time (Data Input's column selection on a file that
    // stays on disk). Writes to a UniqueTempPath and renames on success.
    static bool WriteColumnProjection(const std::string& source_path,
                                      const std::string& output_path,
                                      const std::vector<std::string>& columns,
                                      std::string& error);

    // Metadata accessors - mirror ArrowDataset's shape where it makes sense,
    // so call sites that only need row/col/schema info can treat the two
    // types interchangeably via templates or small wrappers.
    const std::string& GetName() const { return name_; }
    const std::string& GetFilePath() const { return file_path_; }
    int64_t GetNumRows() const { return num_rows_; }
    int64_t GetNumColumns() const { return num_columns_; }
    std::vector<std::string> GetColumnNames() const;
    std::shared_ptr<arrow::Schema> GetSchema() const { return schema_; }

    // Row group metadata used by the batcher for shuffling.
    int GetNumRowGroups() const { return static_cast<int>(row_group_ends_.size()); }
    int64_t GetRowGroupSize(int row_group_idx) const;
    int64_t GetRowGroupFirstRow(int row_group_idx) const;
    int RowGroupForRow(int64_t row) const;  // -1 for a row outside the file

    // Approximate memory usage - returns the file size on disk. Actual RAM
    // depends on which pages the OS has cached at any given moment, which
    // is the whole point of the mmap approach. This is the worst-case.
    size_t GetMemoryUsage() const { return file_size_; }
    size_t GetFileSizeBytes() const { return file_size_; }

    // About the size of the table in memory (TOFIX154): the row groups'
    // uncompressed sizes from the file metadata.
    uint64_t GetInMemoryBytesEstimate() const { return uncompressed_bytes_; }
    // Empty cells of a column, summed from the file's row-group statistics
    // (no data is read); -1 when a row group has no null count for it.
    // NaN values are not counted: the statistics do not hold them.
    int64_t NullCount(const std::string& column) const;
    // A row group whose statistics show one value of the column (min equals
    // max): a label column sorted by class (TOFIX242 2.1d). False when the
    // file has no statistics for it.
    bool RowGroupHoldsOneValue(int row_group_idx, const std::string& column) const;

private:
    ParquetBackedDataset(const std::string& name, const std::string& path);

    std::string name_;
    std::string file_path_;

    // The memory-mapped file handle keeps the mapping alive for the lifetime
    // of the dataset. Arrow's FileReader reads through this mapping.
    std::shared_ptr<arrow::io::MemoryMappedFile> mmap_file_;
    std::unique_ptr<parquet::arrow::FileReader> reader_;
    // The file's metadata, read once at Open and never changed: read without
    // the lock (ReadSpreadValues opens its own reader on it).
    std::shared_ptr<parquet::FileMetaData> metadata_;
    // One FileReader is not safe for two threads; sibling branches and a
    // prefetching batcher can read one table at once.
    mutable std::mutex reader_mutex_;

    std::shared_ptr<arrow::Schema> schema_;
    int64_t num_rows_ = 0;
    int64_t num_columns_ = 0;
    size_t file_size_ = 0;
    uint64_t uncompressed_bytes_ = 0;

    // Exclusive row ends give both the size and the starting row in constant time.
    std::vector<int64_t> row_group_ends_;
    std::vector<std::pair<std::string, int64_t>> null_counts_;  // per leaf column, -1 = unknown
    std::vector<std::pair<std::string, std::vector<uint8_t>>> one_value_groups_;  // per leaf column, per group
};

// Adds the distinct values of `column` (as text, nulls skipped) to `seen`,
// in the order met, until it holds max_values.
void AppendDistinctValues(const arrow::ChunkedArray& column, std::vector<std::string>& seen, size_t max_values);

} // namespace cyxwiz
