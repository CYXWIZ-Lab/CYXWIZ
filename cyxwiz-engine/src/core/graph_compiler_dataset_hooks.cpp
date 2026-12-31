#include "graph_compiler_dataset_hooks.h"

#include "graph_compiler.h"
#include "arrow_dataset.h"
#include "graph_node_factory.h"
#include "parquet_backed_dataset.h"
#include "sparse_feature_dataset.h"

#include <utility>

namespace cyxwiz {

namespace {
GraphCompilerDatasetHooks& Hooks() {
    static GraphCompilerDatasetHooks hooks;
    return hooks;
}

// Recordings with their text: audio, and what the losses read comes with it.
// True of the category itself, so a host without loaders knows it too (a
// speech model is read back from its checkpoint alone).
bool IsPairedSpeechCategory(const std::string& file_category) {
    return file_category == ::gui::kPairedSpeechBatchParts;
}
}  // namespace

void SetGraphCompilerDatasetHooks(GraphCompilerDatasetHooks hooks) { Hooks() = std::move(hooks); }

const GraphCompilerDatasetHooks& GetGraphCompilerDatasetHooks() { return Hooks(); }

bool GraphDatasetIsRegistered(const std::string& dataset_name) {
    const auto& hooks = Hooks();
    return !dataset_name.empty() && hooks.is_dataset_registered && hooks.is_dataset_registered(dataset_name);
}

bool GraphCategoryLabelsFromStructure(const std::string& file_category) {
    const auto& hooks = Hooks();
    if (!hooks.labels_from_structure) return IsPairedSpeechCategory(file_category);
    return hooks.labels_from_structure(file_category).value_or(false);
}

std::optional<PreprocessingDomain> GraphCategoryPreprocessingDomain(const std::string& file_category) {
    const auto& hooks = Hooks();
    if (!hooks.preprocessing_domain)
        return IsPairedSpeechCategory(file_category) ? std::optional(PreprocessingDomain::Audio) : std::nullopt;
    return hooks.preprocessing_domain(file_category);
}

namespace {
GraphDatasetCatalog& Catalog() {
    static GraphDatasetCatalog catalog;
    return catalog;
}
}  // namespace

void SetGraphDatasetCatalog(GraphDatasetCatalog catalog) { Catalog() = std::move(catalog); }

GraphDatasetCatalog GetGraphDatasetCatalog() { return Catalog(); }

std::shared_ptr<ArrowDataset> GraphArrowDataset(const std::string& name) {
    const auto& catalog = Catalog();
    return (!name.empty() && catalog.arrow_dataset) ? catalog.arrow_dataset(name) : nullptr;
}

std::shared_ptr<ParquetBackedDataset> GraphParquetDataset(const std::string& name) {
    const auto& catalog = Catalog();
    return (!name.empty() && catalog.parquet_dataset) ? catalog.parquet_dataset(name) : nullptr;
}

std::shared_ptr<const void> GraphTableIdentity(const std::string& name) {
    if (const auto dataset = GraphArrowDataset(name))
        if (auto table = dataset->GetArrowTable()) return table;
    return GraphParquetDataset(name);
}

std::shared_ptr<const SparseFeatureDataset> GraphSparseDataset(const std::string& name) {
    const auto& catalog = Catalog();
    return (!name.empty() && catalog.sparse_dataset) ? catalog.sparse_dataset(name) : nullptr;
}

bool GraphDatasetIsKind(const std::string& name, GraphDatasetKind kind) {
    const auto& catalog = Catalog();
    return !name.empty() && catalog.is_kind && catalog.is_kind(name, kind);
}

std::optional<GraphTextDatasetInfo> GraphTextDatasetInfoFor(const std::string& name) {
    const auto& catalog = Catalog();
    if (name.empty() || !catalog.text_info) return std::nullopt;
    return catalog.text_info(name);
}

std::optional<DatasetStorageKind> GraphDatasetStorageKind(const std::string& name) {
    const auto& catalog = Catalog();
    if (name.empty() || !catalog.storage_kind) return std::nullopt;
    return catalog.storage_kind(name);
}

std::optional<GraphImageQualityResult> GraphImageQuality(const std::string& name, int width, int height,
                                                         const std::map<std::string, std::string>& parameters) {
    const auto& catalog = Catalog();
    if (!catalog.image_quality) return std::nullopt;
    return catalog.image_quality(name, width, height, parameters);
}

std::optional<ImageSplitCounts> GraphImageSplit(const std::string& name, const SampleSplitSettings& split,
                                                const std::vector<std::string>& excluded) {
    const auto& catalog = Catalog();
    if (name.empty() || !catalog.image_split) return std::nullopt;
    return catalog.image_split(name, split, excluded);
}

std::optional<GraphRowFilterResult> GraphRowFilter(const std::string& name, const std::vector<std::string>& conditions) {
    const auto& catalog = Catalog();
    if (name.empty() || !catalog.row_filter) return std::nullopt;
    return catalog.row_filter(name, conditions);
}

namespace {
thread_local std::optional<GraphAudioClips> unnamed_clips;
thread_local std::optional<std::pair<std::string, GraphAudioClips>> filtered_clips;
}  // namespace

ClipsOfUnnamedDataset::ClipsOfUnnamedDataset(GraphAudioClips clips)
    : before_(std::exchange(unnamed_clips, std::move(clips))) {}
ClipsOfUnnamedDataset::~ClipsOfUnnamedDataset() { unnamed_clips = std::move(before_); }

ClipsOfFilteredDataset::ClipsOfFilteredDataset(std::string name, GraphAudioClips clips)
    : before_(std::exchange(filtered_clips, std::pair{std::move(name), std::move(clips)})) {}
ClipsOfFilteredDataset::~ClipsOfFilteredDataset() { filtered_clips = std::move(before_); }

std::optional<GraphAudioClips> GraphAudioClipsOf(const std::string& name) {
    if (name.empty()) return unnamed_clips;
    if (filtered_clips && filtered_clips->first == name) return filtered_clips->second;
    const auto& catalog = Catalog();
    return catalog.audio_clips ? catalog.audio_clips(name) : std::nullopt;
}

std::optional<std::string> GraphDatasetSourcePath(const std::string& name) {
    const auto& catalog = Catalog();
    if (name.empty() || !catalog.source_path) return std::nullopt;
    return catalog.source_path(name);
}

}  // namespace cyxwiz
