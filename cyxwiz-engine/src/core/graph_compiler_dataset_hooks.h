#pragma once

// What the graph compiler needs to know about the host's dataset loaders,
// without depending on them (TOFIX118 P2: the compiler is part of the
// GUI-free training core). The Engine installs hooks backed by its loader
// registry (gui/loaders/data_loader.cpp); hosts without loaders keep the
// defaults: no dataset is registered, and categories carry no loader facts.

#include "audio_clip_mode.h"
#include "dataset_partitions.h"
#include "image_split_counts.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace cyxwiz {

enum class PreprocessingDomain;
class ArrowDataset;
class ParquetBackedDataset;
class SparseFeatureDataset;
struct AudioManifest;

struct GraphCompilerDatasetHooks {
    // True when a loaded dataset of this name is held by some loader.
    std::function<bool(const std::string& dataset_name)> is_dataset_registered;
    // For a Data Input file_category: labels come from the file structure
    // (image folders, audio/text layouts) rather than a label column.
    std::function<std::optional<bool>(const std::string& file_category)> labels_from_structure;
    // For a Data Input file_category: the preprocessing domain its loader uses.
    std::function<std::optional<PreprocessingDomain>(const std::string& file_category)> preprocessing_domain;
};

void SetGraphCompilerDatasetHooks(GraphCompilerDatasetHooks hooks);
const GraphCompilerDatasetHooks& GetGraphCompilerDatasetHooks();

// Convenience wrappers with the defaults applied.
bool GraphDatasetIsRegistered(const std::string& dataset_name);
bool GraphCategoryLabelsFromStructure(const std::string& file_category);
std::optional<PreprocessingDomain> GraphCategoryPreprocessingDomain(const std::string& file_category);


// The datasets a graph can name, as the compiler sees them (resolving label
// columns, schemas, row counts, token-window metadata). The Engine installs a
// catalog over its DataRegistry (data_registry_core.cpp); a Server Node
// installs one over the files a job brought. Empty by default.
enum class GraphDatasetKind { Sparse, Image, Audio, Text };

struct GraphTextDatasetInfo {
    size_t num_samples = 0;
};

// A Quality Analyzer's verdict on an image dataset (TOFIX140): the files
// training leaves out, or why there is no usable analysis.
struct GraphImageQualityResult {
    std::string error;  // empty when usable
    size_t total = 0;
    size_t rejected = 0;
    std::vector<std::string> excluded;
};

// What Row Filters keep of a set of recordings or pictures (media_row_filter.h).
struct GraphRowFilterResult {
    struct Step {
        std::string error;    // why its condition cannot be used; empty: it can
        size_t read = 0;      // the rows the conditions before it kept
        size_t left_out = 0;  // of these
    };
    std::string no_index;                      // why there is nothing to filter by; empty: there is
    std::vector<Step> steps;                   // one a condition
    std::vector<std::string> left_out;         // the files' paths as the set lists them
    std::vector<std::string> emptied_classes;  // had rows, and have none now
};

// The clips of an audio dataset, as training reads them: every one `samples`
// samples at `sample_rate`; in Whole clip mode each its own length, from
// `shortest` to `samples`.
struct GraphAudioClips {
    int sample_rate = 0;
    int64_t samples = 0;  // the length cap, or in Whole clip mode the longest recording
    AudioClipMode clip_mode = AudioClipMode::Head;
    int64_t shortest = 0;  // the shortest usable recording (0: not known)
    // Its rows as loaded: the split's groups (a labels CSV's group column).
    std::shared_ptr<const AudioManifest> manifest{};
    bool unlabeled = false;  // loaded with no labels: noises or rooms, no clips of a run
};

struct GraphDatasetCatalog {
    std::function<std::shared_ptr<ArrowDataset>(const std::string& name)> arrow_dataset;
    std::function<std::shared_ptr<ParquetBackedDataset>(const std::string& name)> parquet_dataset;
    std::function<std::shared_ptr<const SparseFeatureDataset>(const std::string& name)> sparse_dataset;
    std::function<bool(const std::string& name, GraphDatasetKind kind)> is_kind;
    std::function<std::optional<GraphTextDatasetInfo>(const std::string& name)> text_info;
    std::function<std::optional<GraphAudioClips>(const std::string& name)> audio_clips;
    // The file a tabular dataset was loaded from (source fingerprinting).
    std::function<std::optional<std::string>(const std::string& name)> source_path;
    // Where a file is that a graph names: one of the open project is saved
    // relative to it. Unset: as the graph says.
    std::function<std::string(const std::string& saved)> saved_path;
    // What backs a dataset (the Engine answers from its dataset catalog);
    // unset: the compiler works it out from the lookups above.
    std::function<DatasetStorageKind(const std::string& name)> storage_kind;
    // The Quality Analyzer verdict for an image dataset decoded at width x
    // height, judged with the node's parameters (image_quality_analysis.cpp).
    std::function<GraphImageQualityResult(const std::string& name, int width, int height,
                                          const std::map<std::string, std::string>& parameters)> image_quality;
    // How an image dataset splits into train / validation / test with these
    // settings, leaving out `excluded` (image_split_counts.cpp; TOFIX178 1.5).
    std::function<ImageSplitCounts(const std::string& name, const SampleSplitSettings& split,
                                   const std::vector<std::string>& excluded)> image_split;
    // The rows of a set's index that every one of the conditions keeps
    // (media_row_filter_index.cpp).
    std::function<GraphRowFilterResult(const std::string& name, const std::vector<std::string>& conditions)> row_filter;
};

void SetGraphDatasetCatalog(GraphDatasetCatalog catalog);
GraphDatasetCatalog GetGraphDatasetCatalog();

std::shared_ptr<ArrowDataset> GraphArrowDataset(const std::string& name);
std::shared_ptr<ParquetBackedDataset> GraphParquetDataset(const std::string& name);
// What holds a loaded table's rows now: its in-memory Arrow table, else its
// Parquet file on disk; nullptr when none. A dataset reloaded or replaced
// holds new ones, so this tells whether facts taken from a table (a column
// sample, a profile, a step's result) are still about the table loaded.
std::shared_ptr<const void> GraphTableIdentity(const std::string& name);
std::shared_ptr<const SparseFeatureDataset> GraphSparseDataset(const std::string& name);
bool GraphDatasetIsKind(const std::string& name, GraphDatasetKind kind);
std::optional<GraphTextDatasetInfo> GraphTextDatasetInfoFor(const std::string& name);
std::optional<GraphAudioClips> GraphAudioClipsOf(const std::string& name);
// While it lives, a graph compiled on this thread that names no data set reads
// clips like these: a model's stored graph, whose layers' sizes follow from
// the clips it was trained on (its checkpoint records them).
class ClipsOfUnnamedDataset {
public:
    explicit ClipsOfUnnamedDataset(GraphAudioClips clips);
    ~ClipsOfUnnamedDataset();
    ClipsOfUnnamedDataset(const ClipsOfUnnamedDataset&) = delete;
    ClipsOfUnnamedDataset& operator=(const ClipsOfUnnamedDataset&) = delete;

private:
    std::optional<GraphAudioClips> before_;
};
// While it lives, a graph compiled on this thread reads clips like these when
// it asks for the data set `name`: the set without what the graph leaves out.
class ClipsOfFilteredDataset {
public:
    ClipsOfFilteredDataset(std::string name, GraphAudioClips clips);
    ~ClipsOfFilteredDataset();
    ClipsOfFilteredDataset(const ClipsOfFilteredDataset&) = delete;
    ClipsOfFilteredDataset& operator=(const ClipsOfFilteredDataset&) = delete;

private:
    std::optional<std::pair<std::string, GraphAudioClips>> before_;
};
std::optional<std::string> GraphDatasetSourcePath(const std::string& name);
// The folder of the file the table `name` was loaded from, where the files its
// cells name are looked for; `file`, the Data Input's, when the catalog does
// not know the table's. Empty: neither is known.
std::string GraphTableFolder(const std::string& name, const std::string& file);
// The catalog's answer; nullopt when the installed catalog has no storage_kind.
std::optional<DatasetStorageKind> GraphDatasetStorageKind(const std::string& name);
// An image dataset's split as training makes it; nullopt when this host
// cannot count it (no registry).
std::optional<ImageSplitCounts> GraphImageSplit(const std::string& name, const SampleSplitSettings& split,
                                                const std::vector<std::string>& excluded);
// The catalog's verdict; nullopt when this host cannot judge image quality.
std::optional<GraphImageQualityResult> GraphImageQuality(const std::string& name, int width, int height,
                                                         const std::map<std::string, std::string>& parameters);
// The catalog's answer; nullopt when this host keeps no index.
std::optional<GraphRowFilterResult> GraphRowFilter(const std::string& name, const std::vector<std::string>& conditions);

}  // namespace cyxwiz
