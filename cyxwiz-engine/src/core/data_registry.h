#pragma once

#include <string>
#include <vector>
#include "audio_clip_mode.h"
#include "csv_ingestion_options.h"
#include <map>
#include <memory>
#include <mutex>
#include <filesystem>
#include <functional>
#include <optional>
#include <chrono>
#include <cstdint>

#include "dataset_base.h"
#include "loaded_data_report.h"

// Forward declarations for Arrow
namespace arrow {
    class Schema;
    class Table;
    class RecordBatchReader;
}

// Forward declarations for annotations
namespace cyxwiz {
    class AnnotationManager;
    class ArrowDataset;
    class SparseFeatureDataset;
}

namespace cyxwiz {

// Forward declarations
class DatasetHandle;
struct AudioManifest;
struct DatasetCatalogItem;

/** Immutable snapshot used by debugger and Properties-panel consumers. */
struct SparseFeatureDatasetInfo {
    std::string name;
    int64_t num_rows = 0;
    int64_t num_features = 0;
    int64_t nnz = 0;
    double density = 0.0;
    uint64_t feature_storage_bytes = 0;
    uint64_t label_storage_bytes = 0;
    uint64_t estimated_host_memory_bytes = 0;
    uint64_t dense_feature_bytes = 0;
    size_t feature_name_count = 0;
    bool has_labels = false;
    std::string label_name;
    std::string label_type;
    int64_t label_null_count = 0;
};

/**
 * Memory statistics for monitoring
 */
// One tabular dataset, wherever it lives (TOFIX154): an in-memory Arrow table
// or a Parquet file read row group by row group. bytes is the table's size in
// memory (for a file, the estimate from its metadata).
struct TableRef {
    enum class Kind { Memory, Parquet };
    std::string name;
    Kind kind = Kind::Memory;
    int64_t rows = 0;
    int64_t columns = 0;
    uint64_t bytes = 0;
    std::string path;     // the Parquet file ("" in memory)
    int row_groups = 0;
};

struct MemoryStats {
    size_t total_allocated = 0;          // Total bytes allocated by all datasets
    size_t total_cached = 0;             // Bytes currently in cache
    size_t peak_usage = 0;               // Peak memory usage
    size_t memory_limit = 0;             // Configured memory limit
    size_t datasets_count = 0;           // Number of loaded datasets

    // Cache statistics
    size_t cache_hits = 0;
    size_t cache_misses = 0;
    size_t cache_evictions = 0;

    // Texture memory
    size_t texture_memory = 0;
    size_t texture_count = 0;

    // Helper methods
    float GetCacheHitRate() const {
        size_t total = cache_hits + cache_misses;
        return total > 0 ? static_cast<float>(cache_hits) / total * 100.0f : 0.0f;
    }

    float GetUsagePercent() const {
        return memory_limit > 0 ? static_cast<float>(total_allocated) / memory_limit * 100.0f : 0.0f;
    }

    std::string FormatBytes(size_t bytes) const {
        const char* units[] = {"B", "KB", "MB", "GB"};
        int unit_index = 0;
        double size = static_cast<double>(bytes);
        while (size >= 1024.0 && unit_index < 3) {
            size /= 1024.0;
            unit_index++;
        }
        char buffer[32];
        snprintf(buffer, sizeof(buffer), "%.2f %s", size, units[unit_index]);
        return buffer;
    }
};

// DatasetInfo moved to dataset_types.h

// SplitConfig moved to dataset_types.h

/**
 * Streaming configuration for large datasets
 */
struct StreamingConfig {
    bool enabled = false;
    size_t buffer_size = 1000;         // Number of samples to prefetch
    size_t chunk_size = 100;           // Samples per chunk
    bool shuffle_buffer = true;
    int prefetch_threads = 2;
};

/**
 * Custom dataset configuration
 * Supports loading from various file formats with user-defined schema
 */
struct CustomConfig {
    std::string data_path;             // Path to data file or directory
    std::string labels_path;           // Optional separate labels file
    std::string format;                // File format: "json", "npy", "npz", "binary", "text", "folder"

    // Schema configuration
    std::string data_key;              // JSON/NPZ key for data (e.g., "images", "X", "features")
    std::string labels_key;            // JSON/NPZ key for labels (e.g., "labels", "y", "targets")
    std::vector<size_t> shape;         // Expected shape per sample (e.g., {28, 28, 1} for images)
    size_t num_classes = 0;            // Number of classes (0 = auto-detect)
    std::vector<std::string> class_names; // Optional class names

    // Data type and normalization
    std::string dtype = "float32";     // Data type: "float32", "float64", "uint8", "int32"
    bool normalize = true;             // Normalize to [0, 1] range
    float scale = 1.0f;                // Scale factor (e.g., 1/255 for images)

    // For text/folder formats
    std::string delimiter = ",";       // Delimiter for text files
    bool has_header = false;           // First row is header
    int label_column = -1;             // Label column index (-1 = last column)
};

/**
 * Handle to a loaded dataset
 * Provides safe access to dataset data
 */
class DatasetHandle {
public:
    DatasetHandle() = default;
    DatasetHandle(std::shared_ptr<Dataset> dataset, const std::string& name);

    // Validity check
    bool IsValid() const { return dataset_ != nullptr; }
    explicit operator bool() const { return IsValid(); }

    // Info access
    DatasetInfo GetInfo() const;
    std::string GetName() const { return name_; }

    // Data access
    size_t Size() const;
    size_t Size(DatasetSplit split) const;
    std::pair<std::vector<float>, int> GetSample(size_t index) const;
    std::pair<std::vector<std::vector<float>>, std::vector<int>>
        GetBatch(const std::vector<size_t>& indices) const;

    // Split access
    const std::vector<size_t>& GetTrainIndices() const;
    const std::vector<size_t>& GetValIndices() const;
    const std::vector<size_t>& GetTestIndices() const;
    const std::vector<size_t>& GetSplitIndices(DatasetSplit split) const;

    // Apply split configuration
    void ApplySplit(const SplitConfig& config);

    // Access underlying dataset for type-specific operations (preview)
    Dataset* GetUnderlyingDataset() const { return dataset_.get(); }

private:
    std::shared_ptr<Dataset> dataset_;
    std::string name_;
};

/**
 * DataRegistry - Singleton managing all loaded datasets
 *
 * Central registry for dataset management. Provides:
 * - Dataset loading and unloading
 * - Preview generation (lightweight)
 * - Memory management
 * - Dataset discovery
 */

// What an export wrote: its rows, the file's size and SHA-256 (hashed as it
// was written) and the table's schema (DataRegistry::ExportTableCSV / Parquet,
// the JSON export; the lineage reads it).
struct TabularExport {
    int64_t rows = 0;
    uint64_t bytes = 0;
    std::string sha256;
    std::shared_ptr<arrow::Schema> schema;
};

class DataRegistry {
public:
    // Singleton access
    static DataRegistry& Instance();

    // Prevent copying
    DataRegistry(const DataRegistry&) = delete;
    DataRegistry& operator=(const DataRegistry&) = delete;

    // Dataset loading
    DatasetHandle LoadDataset(const std::string& path, const std::string& name = "");
    DatasetHandle LoadMNIST(const std::string& path, const std::string& name = "mnist");
    DatasetHandle LoadCIFAR10(const std::string& path, const std::string& name = "cifar10");
    DatasetHandle LoadCSV(const std::string& path, const std::string& name = "");
    DatasetHandle LoadTSV(const std::string& path, const std::string& name = "");
    DatasetHandle LoadJSON(const std::string& path, const std::string& name = "");
    DatasetHandle LoadTXT(const std::string& path, const std::string& name = "");
    DatasetHandle LoadImageFolder(const std::string& path, const std::string& name = "");
    DatasetHandle LoadImageCSV(const std::string& image_folder, const std::string& csv_path,
                                const std::string& name = "", int target_width = 224, int target_height = 224,
                                size_t cache_size = 100);
    DatasetHandle LoadCustom(const CustomConfig& config, const std::string& name = "");

    // Streaming dataset loading
    DatasetHandle LoadStreamingDataset(const std::string& path, const StreamingConfig& config, const std::string& name = "");

    // Apache Arrow columnar data support (Data Studio foundation)
    std::shared_ptr<class ArrowDataset> LoadArrowTable(const std::string& path, const std::string& name = "");
    std::shared_ptr<class ArrowDataset> RegisterArrowTable(std::shared_ptr<arrow::Table> table, const std::string& name);
    // Puts an in-memory table's rows in ascending order of `column` (missing
    // values last), keeping its name and source file: a time series in time
    // order. False with `error` when the table is not in memory or lacks it.
    bool SortArrowTableByColumn(const std::string& name, const std::string& column, std::string& error);
    // A reservation for the current registration (including absence). Copies
    // share validity; any writer of this name invalidates all outstanding copies.
    class TabularPublicationToken {
    public:
        TabularPublicationToken() = default;

    private:
        friend class DataRegistry;
        std::string name_;
        std::shared_ptr<const void> token_;
    };
    // Empty names throw std::invalid_argument; default tokens are invalid.
    TabularPublicationToken CaptureTabularPublication(const std::string& name);
    // Exclusively owned worker-to-UI handoff. Dropping it before commit leaves
    // the registry unchanged. After commit it retains displaced backing until
    // destruction; release it on a thread suitable for reclaiming that backing.
    class PreparedArrowPublication {
    public:
        PreparedArrowPublication();
        ~PreparedArrowPublication();
        PreparedArrowPublication(PreparedArrowPublication&&) noexcept;
        PreparedArrowPublication& operator=(PreparedArrowPublication&&) noexcept;
        PreparedArrowPublication(const PreparedArrowPublication&) = delete;
        PreparedArrowPublication& operator=(const PreparedArrowPublication&) = delete;
        // Explicit, at most once, outside the registry mutex. Call after node
        // state is committed. Destruction never invokes callbacks.
        void Notify() noexcept;

    private:
        friend class DataRegistry;
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };
    // Worker-side validation, path normalization, metadata and node allocation.
    // No registry mutation or token consumption. Candidate name, table pointer
    // and buffers must stay immutable through publication and while registered.
    // Audit remains caller-owned.
    static std::unique_ptr<PreparedArrowPublication> PrepareArrowTablePublication(
        const TabularPublicationToken& token,
        std::shared_ptr<class ArrowDataset> candidate,
        const std::string& source_path, std::string& error);
    // Commit without table scans, filesystem I/O or notification. Rechecks
    // ownership/category under the mutex; callback copying precedes mutation.
    // Caller checks node/project/selection ownership, commits here, swaps its
    // prebuilt node state without throwing, then calls prepared.Notify().
    bool TryPublishPreparedArrowTable(PreparedArrowPublication& prepared,
                                      std::string& error);
    // Prepare and audit the ArrowDataset privately before calling. The caller
    // must keep its name, table pointer and buffers immutable during publication
    // and while registered. ValidateFull and path normalization run outside the
    // mutex; this is a worker-side boundary, not a render-frame operation.
    // Only absent/Arrow/Parquet slots can be replaced. Source paths are recorded
    // by name only: selection-based sources must not reuse filename-only lookup.
    // A successful commit consumes the token, even if its callback throws.
    bool TryPublishArrowTable(const TabularPublicationToken& token,
                              std::shared_ptr<class ArrowDataset> candidate,
                              const std::string& source_path, std::string& error);
    std::shared_ptr<class ArrowDataset> GetArrowDataset(const std::string& name);
    bool IsArrowDataset(const std::string& name) const;

    // Immutable host-side CSR datasets produced by sparse text materializers.
    // These remain separate from the general Tensor contract and are converted
    // to the selected ArrayFire backend only at the batch/model boundary.
    bool RegisterSparseFeatureDataset(
        std::shared_ptr<const SparseFeatureDataset> dataset);
    std::shared_ptr<const SparseFeatureDataset> GetSparseFeatureDataset(
        const std::string& name) const;
    bool IsSparseFeatureDataset(const std::string& name) const;
    std::optional<SparseFeatureDatasetInfo> InspectSparseFeatureDataset(
        const std::string& name) const;
    std::vector<SparseFeatureDatasetInfo> ListSparseFeatureDatasets() const;
    bool UnregisterSparseFeatureDataset(const std::string& name);
    size_t ClearAllSparseFeatureDatasets();

    // Disk-backed Parquet dataset support — used automatically for files that
    // are larger than available RAM. See LoadTabularCSV below for the
    // dispatcher that picks between in-memory Arrow and disk-backed Parquet.
    // The backing file is a Snappy-compressed Parquet written to the active
    // project's ingestion cache, with a temp-directory fallback outside a
    // project (see ParquetBackedDataset::GetCacheFilePath).
    std::shared_ptr<class ParquetBackedDataset> GetParquetBackedDataset(const std::string& name) const;
    bool IsParquetBackedDataset(const std::string& name) const;
    std::optional<std::string> FindTabularDatasetBySourcePath(const std::string& path) const;
    std::optional<std::string> GetTabularSourcePath(const std::string& name) const;
    // True when the files of a loaded set are not those it was read from (an
    // edited CSV, a file added to a class folder), so the Data Input's Apply
    // reads them again although no setting changed. Recordings: the check a
    // run makes (AudioManifestChange). Tables, text and images: their size and
    // write time, or the folders' write times, against those at the load (a
    // picture rewritten in place is not seen). A source that is gone counts as
    // changed. False for a set with no file, and for one published from HDF5,
    // whose file the dialog checks itself.
    bool DatasetSourceChanged(const std::string& name) const;
    void RegisterParquetBacked(const std::string& name,
                               std::shared_ptr<class ParquetBackedDataset> dataset);

    // Remove a tabular dataset by name from both the Arrow and Parquet maps.
    // Used by LoadTabularCSV when the user re-loads the same CSV to make
    // sure stale entries don't linger in the other map and confuse dispatch
    // (e.g., MainWindow::StartTrainingFromGraph checks IsArrowDataset first
    // and would otherwise route to a stale Arrow entry from a previous load).
    // No-op for names that don't exist in either map.
    void UnregisterTabularDataset(const std::string& name);

    // Restore a previously captured tabular registration after a replacement
    // fails its post-load audit. Exactly one backend pointer should be set.
    void RestoreTabularDataset(
        const std::string& name,
        std::shared_ptr<class ArrowDataset> arrow_dataset,
        std::shared_ptr<class ParquetBackedDataset> parquet_dataset,
        const std::string& source_path);

    // Wipe every tabular dataset (both in-memory Arrow and disk-backed
    // Parquet maps). Used by project lifecycle events: close project,
    // open project, new project. Without this, datasets loaded in one
    // project linger in the registry forever and can collide with
    // datasets in the next project under the same auto-generated name.
    void ClearAllTabularDatasets();

    // --- Image dataset registry (Phase 1) ---
    // Stores lightweight metadata about image dataset location + layout.
    // The actual ImageFolderDataset / ImageCSVDataset is constructed at
    // training start by ImageDatasetBatcher with the target size from the
    // graph's Resize node. Separate from the tabular Arrow/Parquet maps.
    struct ImageDatasetEntry {
        std::string folder_path;
        std::string labels_csv;
        int layout = 0;                 // 0=ClassSubdirs, 1=FlatWithCSV
        size_t num_images = 0;
        size_t num_classes = 0;
        std::vector<std::string> class_names;    // as the labels give them, in class-index order
        std::vector<std::string> display_names;  // typed on the Data Input ("" keeps the class name)
        // What screens and the index call each class.
        std::vector<std::string> ShownClassNames() const {
            std::vector<std::string> shown = class_names;
            for (size_t i = 0; i < shown.size() && i < display_names.size(); ++i)
                if (!display_names[i].empty()) shown[i] = display_names[i];
            return shown;
        }
    };
    void RegisterImageDataset(const std::string& name, const ImageDatasetEntry& entry);
    // Renames the classes on screen (not the labels, so no prepared set is
    // rebuilt); false when the dataset is not loaded.
    bool SetImageClassDisplayNames(const std::string& name, const std::vector<std::string>& display_names);
    bool IsImageDataset(const std::string& name) const;
    const ImageDatasetEntry* GetImageDatasetEntry(const std::string& name) const;
    // A copy taken under the registry's lock, for code off the UI thread (the
    // live compile): the pointer above can change or go while it is read.
    std::optional<ImageDatasetEntry> CopyImageDatasetEntry(const std::string& name) const;
    void UnregisterImageDataset(const std::string& name);
    // The index table of an image or audio dataset (one row per file,
    // TOFIX178 1.3e), built by BuildImageIndexInBackground or
    // BuildSoundIndexInBackground and dropped with the dataset.
    static std::string ImageIndexName(const std::string& dataset) { return dataset + "_index"; }

    // --- Audio dataset registry (Phase 2) ---
    // Same lightweight-metadata pattern as images: only the loading
    // settings and the manifest of the recordings. AudioDatasetBatcher decodes
    // them per batch at training time and makes the features of the graph's
    // Spectrogram / MelSpectrogram / MFCC node.
    struct AudioDatasetEntry {
        std::filesystem::path folder_path;
        bool labeled_subdirs = true;     // false = labels from csv_path, or none (Unlabeled)
        // Not empty: these recordings alone, wherever they are, in this order,
        // without labels (a model that hears a few files); nothing is listed.
        std::vector<std::filesystem::path> files;

        // FlatWithCSV mode: when csv_path is non-empty, the dataset reads
        // labels from this CSV file instead of folder structure. The two
        // column names are optional — empty strings trigger auto-detection
        // by header name (filename/file/path/id and label/class/category).
        std::filesystem::path csv_path;
        std::string filename_col;
        std::string label_col;
        // The CSV's group column (a speaker, a recording session): the rows
        // with one value stay in one part of the split (sample_split.h). Empty:
        // none (never guessed from the header). A row with an empty cell
        // cannot be used (TOFIX251 251.11).
        std::string group_col;

        // Paired speech (TOFIX251 251.11): csv_path is a CSV / TSV / pipe
        // file of recordings with their transcripts (filename_col: the audio
        // column), folder_path its folder, which the rows' paths are relative
        // to. Read whole (clip_mode Whole); no classes. Empty column names
        // are found by name (text / transcript ..., speaker / speaker_id /
        // voice); a text column is required.
        bool paired = false;
        std::string text_col;
        std::string speaker_col;
        std::string durations_col;           // read in mode Column
        AudioDurationsMode durations_mode = AudioDurationsMode::Align;
        AudioDurationsCount durations_count;  // what the column's numbers count (mode Column)
        bool lowercase = true;               // the transcripts' case is lowered at the fit
        char delimiter = '\0';               // '\0': the header line's most common of , ; tab |
        bool has_header = true;              // false: columns are "column 1", "column 2", ...
        char quote = '"';                    // '\0': quotes are ordinary text

        int target_sr = 16000;           // resample to this rate (mono)
        float max_duration = 5.0f;       // seconds: the length cap of Head, Centre and Random
        AudioClipMode clip_mode = AudioClipMode::Head;  // audio_clip_policy.h

        // Filled by LoadAudioManifest (audio_manifest.h): one row per
        // recording, the usable ones and the classes. Training reads only
        // an entry that has it.
        std::shared_ptr<const AudioManifest> manifest;
        size_t num_samples = 0;  // usable recordings
        size_t num_classes = 0;
        std::vector<std::string> class_names;

        // Loaded with no labels: one class, 'audio', that says nothing.
        bool Unlabeled() const { return !paired && !labeled_subdirs && csv_path.empty(); }
    };
    void RegisterAudioDataset(const std::string& name, const AudioDatasetEntry& entry);
    bool IsAudioDataset(const std::string& name) const;
    // The entry as it is now: a copy taken under the registry's lock, since a
    // load on another thread may replace or remove it (TOFIX251 251.6).
    std::optional<AudioDatasetEntry> CopyAudioDatasetEntry(const std::string& name) const;
    void UnregisterAudioDataset(const std::string& name);

    // --- Text dataset registry (Phase 3) ---
    // Metadata for a raw text dataset. The texts and labels themselves are
    // registered as an Arrow table under the same name; tokenizing happens
    // only in the Text Tokenizer node, which materializes its own table.
    struct TextDatasetEntry {
        std::string source_path;         // CSV / JSON / TXT / folder
        std::string text_column;         // CSV column holding the text
        std::string label_column;        // CSV column holding the label (empty = no labels)
        bool has_labels = true;

        // Filled when the Data Input loads the dataset
        size_t num_samples = 0;
        size_t num_classes = 0;
        std::vector<std::string> class_names;
    };
    void RegisterTextDataset(const std::string& name, const TextDatasetEntry& entry);
    bool IsTextDataset(const std::string& name) const;
    const TextDatasetEntry* GetTextDatasetEntry(const std::string& name) const;
    void UnregisterTextDataset(const std::string& name);

    // Which backing store a successful LoadTabularCSV call ended up using.
    enum class TabularLoadBackend {
        Failed,      // load failed; nothing is registered
        InMemory,    // ArrowDataset registered in arrow_datasets_
        DiskBacked   // ParquetBackedDataset registered in parquet_backed_datasets_
    };

    /**
     * High-level CSV loader with automatic in-memory vs disk-backed dispatch.
     *
     * Compares the source file size to the data budget's result threshold
     * (TOFIX154 D1/D2: a quarter of the budget). Up to it, uses LoadCSVToArrow
     * (in-memory Arrow table); above it (or with force_disk_backed) converts
     * the CSV to a Snappy Parquet ingestion cache and opens that via
     * memory-mapped reads.
     *
     * The force_disk_backed flag is the Advanced-tab escape hatch: users can
     * force the disk-backed path even for small datasets (for testing, or to
     * simulate the experience on limited hardware).
     *
     * Returns the backend that was used so the caller (DataInput dialog, etc.)
     * can show an honest status line. On success the dataset is queryable via
     * the matching GetArrowDataset / GetParquetBackedDataset accessor.
     */
    TabularLoadBackend LoadTabularCSV(const std::string& path,
                                       const std::string& name,
                                       bool has_header = true,
                                       char delimiter = ',',
                                       int skip_rows = 0,
                                       int64_t max_rows = 0,
                                       bool force_disk_backed = false,
                                       const std::vector<std::string>& missing_value_tokens =
                                           DefaultTabularMissingValueTokens(),
                                       const std::vector<std::string>& selected_columns = {},
                                       char decimal_point = '.',
                                       bool use_threads = true,
                                       const CsvProgressCallback& progress_callback = {},
                                       std::string* load_status = nullptr,
                                       const std::string& cache_directory = {},
                                       char quote_char = '"',
                                       const std::vector<std::string>& as_written = {});  // TabularConvertOptions

    /**
     * Parquet loader with the same dispatch as LoadTabularCSV (TOFIX154): a
     * table up to the data budget's result threshold is read into memory; a
     * larger one (or force_disk_backed) is opened in place, never converted.
     * With selected columns, a large file's projection is written once to
     * the ingestion cache, one row group at a time.
     */
    TabularLoadBackend LoadTabularParquet(const std::string& path,
                                          const std::string& name,
                                          bool force_disk_backed = false,
                                          const std::vector<std::string>& selected_columns = {},
                                          std::string* load_status = nullptr,
                                          const std::string& cache_directory = {});

    /**
     * A file in a format the Engine reads through someone else (a plugin's
     * dataset format, data_input_external_formats.h; TOFIX181). The opener
     * returns the format's batches; the Engine installs it at startup.
     */
    using ExternalReaderOpener = std::function<bool(const std::string& format, const std::string& path,
                                                    std::shared_ptr<arrow::RecordBatchReader>& reader,
                                                    std::string& error)>;
    void SetExternalReaderOpener(ExternalReaderOpener opener);

    /**
     * Loads a file of an external format: its batches are streamed once into
     * a Parquet file of the ingestion cache (refreshed when the file is newer,
     * or the format's version changes), which then loads like LoadTabularParquet
     * (in memory up to the data budget, on disk beyond). On failure the status
     * holds the reason.
     */
    TabularLoadBackend LoadTabularExternal(const std::string& format,
                                           const std::string& path,
                                           const std::string& name,
                                           bool force_disk_backed = false,
                                           const std::vector<std::string>& selected_columns = {},
                                           std::string* load_status = nullptr,
                                           const std::string& cache_directory = {},
                                           const std::function<bool()>& should_cancel = {});

    // The dataset under this name, in memory or on disk (nullopt if neither).
    std::optional<TableRef> GetTableRef(const std::string& name) const;

    // Its first max_rows rows (a grid, a preview), in memory or on disk: a
    // table on disk reads only the row groups it needs; 0 rows gives just the
    // columns. Null when the name is not a table.
    std::shared_ptr<arrow::Table> ReadTablePreview(const std::string& name, int64_t max_rows);

    // Arrow format-specific loaders (for DataInput node)
    //
    // LoadCSVToArrow auto-detects the Arrow CSV block size. Batch callers may
    // use a source-sized block for the single-chunk batcher fast path;
    // interactive callers can disable nested parsing and use bounded streaming
    // blocks so rendering retains CPU and peak input buffering stays bounded.
    // Integer columns are downcast to their natural width after ingestion.
    //
    // max_rows: if > 0, stop the CSV streaming reader after the first
    // max_rows data rows. Useful for training on a bounded subset without
    // parsing or materializing the complete source. 0 means "load all rows".
    std::shared_ptr<class ArrowDataset> LoadCSVToArrow(const std::string& path, const std::string& name,
                                                        bool has_header = true, char delimiter = ',', int skip_rows = 0,
                                                        int64_t max_rows = 0,
                                                        const std::vector<std::string>& missing_value_tokens =
                                                            DefaultTabularMissingValueTokens(),
                                                        const std::vector<std::string>& selected_columns = {},
                                                        char decimal_point = '.',
                                                        bool use_threads = true,
                                                        const CsvProgressCallback& progress_callback = {},
                                                        char quote_char = '"',
                                                        const std::vector<std::string>& as_written = {});
    std::shared_ptr<class ArrowDataset> LoadParquetToArrow(const std::string& path, const std::string& name);
    std::shared_ptr<class ArrowDataset> LoadJSONToArrow(const std::string& path, const std::string& name, bool json_lines = false);
    std::shared_ptr<class ArrowDataset> LoadMLDatasetToArrow(const std::string& ml_type, const std::string& name);

    // Arrow export methods (for DataOutput node)
    // The table under `name`, in memory or on disk, a piece at a time: the
    // in-memory table, or one row group of a table on disk, so a reader needs
    // memory for a row group, not the table (TOFIX157). False with `error`
    // when the name is not a table, a row group cannot be read, or `visit`
    // returns false (it sets `error` then).
    bool VisitTablePieces(const std::string& name,
                          const std::function<bool(const std::shared_ptr<arrow::Table>&, std::string&)>& visit,
                          std::shared_ptr<arrow::Schema>* schema, std::string& error);
    // VisitTablePieces for a file the user gets: without the pipeline run's
    // own row partition ("__partition__", TOFIX178 S0-g2), which is not data.
    bool VisitExportedPieces(const std::string& name,
                             const std::function<bool(const std::shared_ptr<arrow::Table>&, std::string&)>& visit,
                             std::shared_ptr<arrow::Schema>* schema, std::string& error);
    // Writes the table under `name` (in memory or on disk) a piece at a time:
    // CSV with a header and commas; Parquet with Snappy and row groups of up
    // to 1,048,576 rows. `written` gets what was written.
    bool ExportTableCSV(const std::string& name, const std::string& output_path, TabularExport* written = nullptr);
    bool ExportTableParquet(const std::string& name, const std::string& output_path, TabularExport* written = nullptr);

    // Dataset unloading
    void UnloadDataset(const std::string& name);
    void UnloadAll();

    // Dataset access
    DatasetHandle GetDataset(const std::string& name);
    bool HasDataset(const std::string& name) const;
    std::vector<DatasetInfo> ListDatasets() const;
    std::vector<std::string> GetDatasetNames() const;
    // Every entry of every map, read under the registry lock (cheap: names,
    // sizes, identities). The dataset catalog (dataset_catalog.h) builds its
    // list and change events from this; other code should ask the catalog.
    std::vector<DatasetCatalogItem> CatalogItems() const;

    // Type detection
    static DatasetType DetectType(const std::string& path);
    static std::string TypeToString(DatasetType type);

    // Memory management
    // The legacy Dataset map only (what TrimMemory can evict); every loaded
    // dataset is LoadedData().
    size_t GetTotalMemoryUsage() const;
    void SetMemoryLimit(size_t bytes);
    size_t GetMemoryLimit() const { return memory_limit_; }
    // total_allocated and datasets_count cover every loaded dataset
    // (LoadedData), each shared buffer once.
    MemoryStats GetMemoryStats() const;
    // Every dataset held, its memory (shared buffers counted once) and disk,
    // and the Arrow pool (TOFIX160 P1).
    LoadedDataReport LoadedData() const;
    // True for a file a loaded dataset reads (a Parquet table on disk, a
    // source file): cache cleanup never removes those (TOFIX160 P7). The set
    // is taken now; call again for a later state.
    std::function<bool(const std::filesystem::path&)> FileInUse() const;
    void ResetCacheStats();

    // Memory optimization
    void TrimMemory(size_t target_bytes = 0);  // Evict least-used datasets until under limit
    void EvictOldest();                         // Evict the least recently used dataset
    bool IsMemoryPressure() const;              // Check if approaching memory limit
    void EnableAutoEviction(bool enable) { auto_eviction_enabled_ = enable; }
    bool IsAutoEvictionEnabled() const { return auto_eviction_enabled_; }

    // Memory pressure callback (called when over limit)
    using MemoryPressureCallback = std::function<void(size_t current, size_t limit)>;
    void SetOnMemoryPressure(MemoryPressureCallback callback) {
        std::lock_guard<std::mutex> lock(mutex_);
        on_memory_pressure_.swap(callback);
    }

    // Callbacks
    using DatasetLoadedCallback = std::function<void(const std::string& name, const DatasetInfo& info)>;
    using DatasetUnloadedCallback = std::function<void(const std::string& name)>;
    using LoadProgressCallback = std::function<void(float progress, const std::string& status)>;

    void SetOnDatasetLoaded(DatasetLoadedCallback callback) {
        std::lock_guard<std::mutex> lock(mutex_);
        on_loaded_.swap(callback);
    }
    void SetOnDatasetUnloaded(DatasetUnloadedCallback callback) {
        std::lock_guard<std::mutex> lock(mutex_);
        on_unloaded_.swap(callback);
    }
    void SetOnLoadProgress(LoadProgressCallback callback) {
        std::lock_guard<std::mutex> lock(mutex_);
        on_progress_.swap(callback);
    }

    // Dataset configuration export/import
    bool ExportConfig(const std::string& name, const std::string& filepath) const;
    bool ExportConfig(const std::string& name, const std::string& filepath, const SplitConfig& split) const;
    bool ImportConfig(const std::string& filepath, std::string& out_name);
    bool ImportConfig(const std::string& filepath, std::string& out_name, SplitConfig& out_split);
    static std::string SerializeConfig(const DatasetInfo& info, const SplitConfig& split);
    static bool DeserializeConfig(const std::string& json_str, DatasetInfo& info, SplitConfig& split);

    // Dataset versioning
    struct DatasetVersion {
        std::string version_id;
        std::string timestamp;
        std::string description;
        size_t num_samples;
        std::string checksum;
    };
    std::vector<DatasetVersion> GetVersionHistory(const std::string& name) const;
    bool SaveVersion(const std::string& name, const std::string& description = "");

    // Annotation management (for labeling and export)
    AnnotationManager& GetAnnotationManager();
    const AnnotationManager& GetAnnotationManager() const;

private:
    DataRegistry() = default;

    void InvalidateTabularPublicationUnlocked(const std::string& name) {
        tabular_publication_tokens_.erase(name);
    }
    static std::string NormalizeTabularSourcePath(const std::string& path);
    void RememberTabularSourcePathUnlocked(const std::string& name, const std::string& path);
    void ForgetTabularSourcePathUnlocked(const std::string& name);
    DatasetLoadedCallback GetDatasetLoadedCallback() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return on_loaded_;
    }
    LoadProgressCallback GetLoadProgressCallback() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return on_progress_;
    }

    // Generate unique name if not provided
    std::string GenerateUniqueName(const std::string& base_name);

    // Dataset storage
    LoadedDataReport LoadedDataUnlocked() const;  // mutex_ held
    std::map<std::string, std::shared_ptr<Dataset>> datasets_;

    // Arrow dataset storage (separate for Data Studio columnar data)
    std::map<std::string, std::shared_ptr<class ArrowDataset>> arrow_datasets_;
    // How each table LoadTabularCSV / LoadTabularParquet put in memory was
    // loaded: the source file (path, size, time) and every option that
    // changes the table. A second load of the same thing under another name
    // shares that table instead of reading the file again (TOFIX157: Apply
    // and a pipeline run each held their own copy of a Data Input). Weak:
    // the entry counts only while that very dataset is still registered.
    struct TabularLoad {
        std::string key;
        std::weak_ptr<class ArrowDataset> dataset;
    };
    std::map<std::string, TabularLoad> tabular_loads_;
    // The key of a load of `path` with these options; empty when the file
    // cannot be read (nothing is shared then).
    static std::string TabularLoadKey(const std::string& path, const std::string& options);
    // Registers `name` over the table of a dataset loaded with this key and
    // returns it (the same dataset when `name` is that one); null when none
    // is. `shared_from` gets the name it shares with.
    std::shared_ptr<class ArrowDataset> ShareLoadedTableUnlocked(const std::string& key, const std::string& name,
                                                                 const std::string& source_path,
                                                                 std::string* shared_from);
    void RecordTabularLoadUnlocked(const std::string& name, const std::string& key,
                                   const std::shared_ptr<class ArrowDataset>& dataset);
    // Weak reservations avoid revisions/tombstones and cannot retain datasets.
    std::map<std::string, std::weak_ptr<const void>> tabular_publication_tokens_;

    // Disk-backed Parquet datasets — populated by LoadTabularCSV when a file
    // is too large to fit comfortably in RAM. Lookups by name fall through
    // to this map when not found in arrow_datasets_.
    std::map<std::string, std::shared_ptr<class ParquetBackedDataset>> parquet_backed_datasets_;

    // Narrow host CSR ownership for sparse text features. The pointed-to
    // datasets are immutable, so readers may safely retain a shared snapshot
    // after the registry lock is released.
    std::map<std::string, std::shared_ptr<const SparseFeatureDataset>>
        sparse_feature_datasets_;

    // Provenance index for registered tabular datasets. Lets UI callers
    // resolve a selected source/cache path to the registered dataset name
    // without invoking legacy file-path preview/loading code.
    std::map<std::string, std::string> tabular_source_paths_by_name_;
    std::map<std::string, std::string> tabular_dataset_by_source_path_;
    // What the files of each table, text and image set were when it was loaded
    // (DatasetSourceChanged). Empty text: a rolled back set, whose file is
    // another by now or could not be read.
    std::map<std::string, std::string> source_stamps_;

    // Image dataset entries (Phase 1) — lightweight metadata, not loaded
    // datasets. The actual pixel-loading dataset is constructed at
    // training start by ImageDatasetBatcher.
    std::map<std::string, ImageDatasetEntry> image_dataset_entries_;

    // Audio dataset entries (Phase 2) — same pattern as images: the clips
    // are listed and decoded by AudioDatasetBatcher.
    std::map<std::string, AudioDatasetEntry> audio_dataset_entries_;

    // Text dataset entries (Phase 3) — metadata beside the raw Arrow table.
    std::map<std::string, TextDatasetEntry> text_dataset_entries_;

    mutable std::mutex mutex_;
    ExternalReaderOpener external_opener_;  // guarded by mutex_

    // Memory management
    size_t memory_limit_ = 4ULL * 1024 * 1024 * 1024;  // 4GB default
    mutable size_t peak_usage_ = 0;
    bool auto_eviction_enabled_ = false;
    float memory_pressure_threshold_ = 0.9f;  // 90% triggers pressure warning

    // LRU tracking - maps dataset name to last access time
    mutable std::map<std::string, std::chrono::steady_clock::time_point> last_access_times_;

    // Global cache statistics
    mutable size_t total_cache_hits_ = 0;
    mutable size_t total_cache_misses_ = 0;
    mutable size_t total_cache_evictions_ = 0;

    // Callbacks
    DatasetLoadedCallback on_loaded_;
    DatasetUnloadedCallback on_unloaded_;
    LoadProgressCallback on_progress_;
    MemoryPressureCallback on_memory_pressure_;

    // Name generation
    int name_counter_ = 0;

    // Version history storage (in-memory, could be persisted)
    std::map<std::string, std::vector<DatasetVersion>> version_history_;

    // Annotation manager
    mutable std::unique_ptr<AnnotationManager> annotation_manager_;
};

} // namespace cyxwiz
